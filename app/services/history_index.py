"""Maintenance and read-only candidate selection for the optional SQLite history index."""

from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import CancelledError
from dataclasses import dataclass, field
from enum import Enum
from threading import Event

from sqlalchemy import Connection, Engine, column, table, text
from sqlalchemy.orm import Query

from app.models.database.chat_session import ChatSession
from app.schemas.conversation_search import RecallParams
from app.security import storage_key
from app.security.crypto import DecryptionError
from app.services.history_filter import VERSION, build_filter, may_match, open_filter, seal_filter


class Cache(Enum):
    FILTER = "history_filter"
    SEMANTIC = "history_semantic"

    @property
    def purpose(self) -> str:
        return f"{self.value}.payload"


_BATCH = 32

# Keep filter reads bounded independently of the transcript budget.
FILTER_LIMIT = 50_000
_READ_BATCH = 512
_FILTERS = table(
    "history_filter",
    column("chat_id"),
    column("workspace_id"),
    column("generation"),
    column("version"),
    column("payload"),
)

# Changes through raw SQL, media and other writers must invalidate in the same
# transaction. INSERT also covers SQLite REPLACE with recursive triggers off.
_INVALIDATIONS = {
    "chat": (
        "chat_session",
        "chat_session_id, chat_history, user_id, memory_enabled, memory_mode, folder_id, local_only_taint",
        "chat_id = {row}.chat_session_id",
    ),
    "folder": (
        "memory_folder",
        "folder_id, user_id",
        "chat_id IN (SELECT chat_session_id FROM chat_session WHERE folder_id = {row}.folder_id)",
    ),
    "owner": ("geist_user", "user_id, workspace_key", "workspace_id = {row}.user_id"),
}


def _triggers(cache: Cache) -> Iterator[tuple[str, str]]:
    for name, (table_name, fields, condition) in _INVALIDATIONS.items():
        for action in ("INSERT", "UPDATE", "DELETE"):
            trigger = f"{cache.value}_{name}_{action.lower()}"
            event = f"UPDATE OF {fields}" if action == "UPDATE" else action
            predicate = condition.format(row="NEW" if action == "INSERT" else "OLD")
            if action == "UPDATE":
                predicate += " OR " + condition.format(row="NEW")
            yield (
                trigger,
                (
                    f"CREATE TRIGGER {trigger} AFTER {event} ON {table_name} BEGIN "
                    f"DELETE FROM {cache.value} WHERE {predicate}; END"
                ),
            )


class UnknownIndexSchemaError(RuntimeError):
    pass


def _installed(conn: Connection, cache: Cache = Cache.FILTER) -> bool:
    columns = {row[1] for row in conn.exec_driver_sql(f"PRAGMA table_info({cache.value})")}
    if not columns:
        return False
    if columns != set(_FILTERS.c.keys()):
        raise UnknownIndexSchemaError("Unrecognized history index schema")
    existing = {
        row.name: row.sql
        for row in conn.exec_driver_sql(
            "SELECT name, sql FROM sqlite_master WHERE type = 'trigger'"
        )
    }
    return all(existing.get(name) == ddl for name, ddl in _triggers(cache))


def removed_since_snapshot(conn: Connection, caches: Iterable[Cache]) -> bool:
    """Whether any cache a reader snapshotted was dropped, redefined or lost its triggers."""
    for cache in caches:
        try:
            if not _installed(conn, cache):
                return True
        except UnknownIndexSchemaError:
            return True
    return False


def _configure(engine: Engine, cache: Cache, *, clear: bool) -> None:
    if engine.dialect.name != "sqlite":
        raise ValueError("History indexing requires local SQLite")
    with engine.begin() as conn:
        # SQLite's legacy driver does not automatically begin transactions for DDL.
        conn.exec_driver_sql("BEGIN IMMEDIATE")
        if _installed(conn, cache) and not clear:
            return
        triggers = dict(_triggers(cache))
        # A missing invalidator means even apparently valid entries could be stale.
        for name in triggers:
            conn.exec_driver_sql(f"DROP TRIGGER IF EXISTS {name}")
        conn.exec_driver_sql(f"DROP TABLE IF EXISTS {cache.value}")
        if clear:
            return
        conn.exec_driver_sql(f"""
            CREATE TABLE {cache.value} (
                chat_id INTEGER PRIMARY KEY REFERENCES chat_session(chat_session_id) ON DELETE CASCADE,
                workspace_id INTEGER NOT NULL,
                generation BLOB NOT NULL,
                version INTEGER NOT NULL,
                payload BLOB
            )
        """)
        for ddl in triggers.values():
            conn.exec_driver_sql(ddl)


def clear_index(engine: Engine, cache: Cache = Cache.FILTER) -> None:
    """Remove derived state and invalidation hooks without needing to unlock history."""
    _configure(engine, cache, clear=True)


# Maintenance only. Recall uses the destination-specific SQL scope instead.
_ELIGIBLE = """
    c.user_id = :workspace AND c.memory_enabled = 1 AND c.local_only_taint = 0
    AND EXISTS (SELECT 1 FROM geist_user WHERE user_id = c.user_id)
    AND ((c.folder_id IS NULL AND c.memory_mode IN ('public', 'private'))
         OR EXISTS (SELECT 1 FROM memory_folder f
                    WHERE f.folder_id = c.folder_id AND f.user_id = c.user_id))
"""


@dataclass
class Progress:
    cursor: int = 0
    built: int = 0
    current: int = 0
    deferred: int = 0


def _key(cache: Cache = Cache.FILTER) -> bytes:
    key = storage_key.get_column_subkey(cache.purpose)
    if key is None:
        raise RuntimeError("History indexing requires an unlocked storage key")
    return key


def _check_cancelled(cancel: Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise CancelledError()


def eligible_count(engine: Engine, workspace: int) -> int:
    with engine.connect() as conn:
        return int(
            conn.execute(
                text(f"SELECT count(*) FROM chat_session c WHERE {_ELIGIBLE}"),
                {"workspace": workspace},
            ).scalar_one()
        )


def build_index(
    engine: Engine,
    workspace: int,
    *,
    after: int = 0,
    cancel: Event | None = None,
    incremental: bool = False,
) -> Iterator[Progress]:
    """Yield committed batches. Restart from zero to repair gaps behind a saved cursor."""

    def seal(history: str, key: bytes, workspace: int, chat: int, generation: bytes) -> bytes:
        return seal_filter(build_filter(history), key, workspace, chat, generation)

    return maintain_index(
        engine,
        workspace,
        cache=Cache.FILTER,
        target_version=VERSION,
        batch_size=_BATCH,
        open_payload=open_filter,
        seal=seal,
        after=after,
        cancel=cancel,
        incremental=incremental,
    )


def maintain_index(
    engine: Engine,
    workspace: int,
    *,
    cache: Cache,
    target_version: int,
    batch_size: int,
    open_payload: Callable[[bytes | None, bytes, int, int, bytes, int], bytes | None],
    seal: Callable[[str, bytes, int, int, bytes], bytes],
    after: int,
    cancel: Event | None,
    incremental: bool,
) -> Iterator[Progress]:
    """Share eligibility and generation-guarded publication across disposable caches."""
    # Triggers delete changed entries. Background sweeps can skip intact blobs
    # after a full verification on startup, explicit rebuild or key change.
    missing = "AND (h.payload IS NULL OR h.version != :version)" if incremental else ""
    page = text(f"""
        SELECT c.chat_session_id, h.generation, h.version, h.payload
        FROM chat_session c LEFT JOIN {cache.value} h
            ON h.chat_id = c.chat_session_id AND h.workspace_id = c.user_id
        WHERE {_ELIGIBLE} AND c.chat_session_id > :cursor {missing}
        ORDER BY c.chat_session_id LIMIT :limit
    """)
    reserve = text(f"""
        INSERT OR REPLACE INTO {cache.value}(chat_id, workspace_id, generation, version)
        SELECT c.chat_session_id, c.user_id, randomblob(16), :version FROM chat_session c
        WHERE {_ELIGIBLE} AND c.chat_session_id = :chat
    """)
    read = text(f"""
        SELECT h.generation, c.chat_history
        FROM chat_session c JOIN {cache.value} h
            ON h.chat_id = c.chat_session_id AND h.workspace_id = c.user_id
        WHERE {_ELIGIBLE} AND c.chat_session_id = :chat AND h.payload IS NULL
    """).columns(chat_history=ChatSession.chat_history.type)
    publish = text(f"""
        UPDATE {cache.value} SET payload = :payload
        WHERE chat_id = :chat AND workspace_id = :workspace AND generation = :generation
            AND version = :version AND payload IS NULL
            AND EXISTS (SELECT 1 FROM chat_session c WHERE {_ELIGIBLE} AND c.chat_session_id = :chat)
    """)

    _check_cancelled(cancel)
    key = _key(cache)
    _configure(engine, cache, clear=False)
    while True:
        _check_cancelled(cancel)
        if _key(cache) != key:
            raise RuntimeError("Storage key changed during history indexing")
        with engine.connect() as conn:
            rows = conn.execute(
                page,
                {
                    "workspace": workspace,
                    "cursor": after,
                    "limit": batch_size,
                    "version": target_version,
                },
            ).all()
        if not rows:
            return
        progress = Progress(cursor=rows[-1][0])
        pending = []
        for chat, generation, version, payload in rows:
            if open_payload(payload, key, workspace, chat, generation, version) is None:
                pending.append({"workspace": workspace, "chat": chat, "version": target_version})
            else:
                progress.current += 1
        if pending:
            _check_cancelled(cancel)
            with engine.begin() as conn:
                conn.execute(reserve, pending)

            # Decrypt one source at a time, outside write transactions. An edit or
            # revocation removes the generation, so stale work cannot recreate it.
            ready = []
            for params in pending:
                _check_cancelled(cancel)
                try:
                    with engine.connect() as conn:
                        row = conn.execute(read, params).first()
                    if row is None:
                        continue
                    generation, history = row
                    sealed = seal(history, key, workspace, params["chat"], generation)
                except (ValueError, TypeError, RecursionError):
                    # Unreadable histories remain unknown and can be retried.
                    continue
                ready.append(dict(params, generation=generation, payload=sealed))

            _check_cancelled(cancel)
            if _key(cache) != key:
                raise RuntimeError("Storage key changed during history indexing")
            if ready:
                with engine.begin() as conn:
                    progress.built = conn.execute(publish, ready).rowcount
            progress.deferred = len(pending) - progress.built
        after = progress.cursor
        yield progress


@dataclass(frozen=True)
class IndexSnapshot:
    version: int
    key: bytes = field(repr=False)
    cache: Cache = Cache.FILTER

    def current(self, conn: Connection) -> bool:
        return self.checked_version(conn) == self.version

    def checked_version(self, conn: Connection) -> int:
        """Read on the same SQLite connection without accepting a new key."""
        if storage_key.get_column_subkey(self.cache.purpose) != self.key:
            raise DecryptionError("History key changed during search")
        return int(conn.exec_driver_sql("PRAGMA data_version").scalar_one())


def read_snapshot(conn: Connection, cache: Cache = Cache.FILTER) -> IndexSnapshot | None:
    """Check invalidation coverage without installing, repairing or writing the cache."""
    if conn.dialect.name != "sqlite":
        return None
    version = conn.exec_driver_sql("PRAGMA data_version").scalar_one()
    if not _installed(conn, cache):
        return None
    key = storage_key.get_column_subkey(cache.purpose)
    return IndexSnapshot(version, key, cache) if key else None


@dataclass
class CandidateWindow:
    chat_ids: list[int] = field(default_factory=list)
    covered: int = 0
    before_chat_id: int | None = None


def select_candidates(
    rows: Query[ChatSession],
    workspace: int,
    snapshot: IndexSnapshot | None,
    params: RecallParams,
    limit: int,
    cancel: Event | None,
) -> CandidateWindow | None:
    """Only a trusted negative can remove a chat from the scoped transcript scan."""
    f = _FILTERS.c
    chat_id = ChatSession.chat_session_id
    if snapshot is None:
        # With only a semantic index, every eligible chat still needs lexical verification.
        if params.before_chat_id is not None:
            rows = rows.filter(chat_id < params.before_chat_id)
        ids = rows.with_entities(chat_id).order_by(chat_id.desc()).limit(limit + 1).all()
        selected = [chat for (chat,) in ids[:limit]]
        return CandidateWindow(
            chat_ids=selected,
            covered=len(selected),
            before_chat_id=selected[-1] if selected and len(ids) > limit else None,
        )
    # Keep missing rows in scope and apply permissions before loading any payload.
    query = (
        rows.outerjoin(_FILTERS, (f.chat_id == chat_id) & (f.workspace_id == ChatSession.user_id))
        .with_entities(chat_id, f.generation, f.version, f.payload)
        .order_by(chat_id.desc())
    )
    result = CandidateWindow()
    cursor = params.before_chat_id
    while True:
        _check_cancelled(cancel)
        batch = query.filter(chat_id < cursor) if cursor is not None else query
        count = min(_READ_BATCH, FILTER_LIMIT - result.covered)
        page = batch.limit(count).all()
        # Release the SQLite cursor and check for changes before decrypting the batch.
        if not snapshot.current(rows.session.connection()):
            return None
        for chat, generation, version, payload in page:
            _check_cancelled(cancel)
            bits = open_filter(payload, snapshot.key, workspace, chat, generation, version)
            if may_match(bits, params.query, phrase=params.match == "phrase"):
                if len(result.chat_ids) == limit:
                    result.before_chat_id = cursor
                    return result
                result.chat_ids.append(chat)
            result.covered += 1
            cursor = chat
        if len(page) < count:
            return result
        if result.covered == FILTER_LIMIT and cursor is not None:
            older = rows.filter(chat_id < cursor).with_entities(chat_id)
            if older.first() is not None:
                result.before_chat_id = cursor
            return result
