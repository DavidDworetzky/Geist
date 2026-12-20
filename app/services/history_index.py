"""Explicit maintenance of a disposable, SQLite-local encrypted recall cache."""

from collections.abc import Iterator
from concurrent.futures import CancelledError
from dataclasses import dataclass
from threading import Event

from sqlalchemy import Engine, text

from app.models.database.chat_session import ChatSession
from app.security import storage_key
from app.services.history_filter import VERSION, build_filter, open_filter, seal_filter


_PURPOSE = "history_filter.payload"
_BATCH = 32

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


def _triggers() -> Iterator[tuple[str, str]]:
    for name, (table, fields, condition) in _INVALIDATIONS.items():
        for action in ("INSERT", "UPDATE", "DELETE"):
            trigger = f"history_filter_{name}_{action.lower()}"
            event = f"UPDATE OF {fields}" if action == "UPDATE" else action
            predicate = condition.format(row="NEW" if action == "INSERT" else "OLD")
            if action == "UPDATE":
                predicate += " OR " + condition.format(row="NEW")
            yield (
                trigger,
                (
                    f"CREATE TRIGGER {trigger} AFTER {event} ON {table} BEGIN "
                    f"DELETE FROM history_filter WHERE {predicate}; END"
                ),
            )


def _configure(engine: Engine, *, clear: bool) -> None:
    if engine.dialect.name != "sqlite":
        raise ValueError("History indexing requires local SQLite")
    with engine.begin() as conn:
        # SQLite's legacy driver does not automatically begin transactions for DDL.
        conn.exec_driver_sql("BEGIN IMMEDIATE")
        existing = {
            row.name: row.sql
            for row in conn.exec_driver_sql(
                "SELECT name, sql FROM sqlite_master WHERE type = 'trigger'"
            )
        }
        columns = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(history_filter)")}
        if columns and columns != {"chat_id", "workspace_id", "generation", "version", "payload"}:
            raise RuntimeError("Unrecognized history filter schema")
        triggers = dict(_triggers())
        if (
            not clear
            and columns
            and all(existing.get(name) == ddl for name, ddl in triggers.items())
        ):
            return
        # A missing invalidator means even apparently valid entries could be stale.
        for name in triggers:
            conn.exec_driver_sql(f"DROP TRIGGER IF EXISTS {name}")
        conn.exec_driver_sql("DROP TABLE IF EXISTS history_filter")
        if clear:
            return
        conn.exec_driver_sql("""
            CREATE TABLE history_filter (
                chat_id INTEGER PRIMARY KEY REFERENCES chat_session(chat_session_id) ON DELETE CASCADE,
                workspace_id INTEGER NOT NULL,
                generation BLOB NOT NULL,
                version INTEGER NOT NULL,
                payload BLOB
            )
        """)
        for ddl in triggers.values():
            conn.exec_driver_sql(ddl)


def clear_index(engine: Engine) -> None:
    """Remove derived state and invalidation hooks without needing to unlock history."""
    _configure(engine, clear=True)


# Maintenance only. A later query must also enforce destination-specific recall scope.
_ELIGIBLE = """
    c.user_id = :workspace AND c.memory_enabled = 1 AND c.local_only_taint = 0
    AND EXISTS (SELECT 1 FROM geist_user WHERE user_id = c.user_id)
    AND ((c.folder_id IS NULL AND c.memory_mode IN ('public', 'private'))
         OR EXISTS (SELECT 1 FROM memory_folder f
                    WHERE f.folder_id = c.folder_id AND f.user_id = c.user_id))
"""
_PAGE = text(f"""
    SELECT c.chat_session_id, h.generation, h.version, h.payload
    FROM chat_session c LEFT JOIN history_filter h
        ON h.chat_id = c.chat_session_id AND h.workspace_id = c.user_id
    WHERE {_ELIGIBLE} AND c.chat_session_id > :cursor
    ORDER BY c.chat_session_id LIMIT :limit
""")
_RESERVE = text(f"""
    INSERT OR REPLACE INTO history_filter(chat_id, workspace_id, generation, version)
    SELECT c.chat_session_id, c.user_id, randomblob(16), :version FROM chat_session c
    WHERE {_ELIGIBLE} AND c.chat_session_id = :chat
""")
_READ = text(f"""
    SELECT h.generation, c.chat_history
    FROM chat_session c JOIN history_filter h
        ON h.chat_id = c.chat_session_id AND h.workspace_id = c.user_id
    WHERE {_ELIGIBLE} AND c.chat_session_id = :chat AND h.payload IS NULL
""").columns(chat_history=ChatSession.chat_history.type)
_PUBLISH = text(f"""
    UPDATE history_filter SET payload = :payload
    WHERE chat_id = :chat AND workspace_id = :workspace AND generation = :generation
        AND version = :version AND payload IS NULL
        AND EXISTS (SELECT 1 FROM chat_session c WHERE {_ELIGIBLE} AND c.chat_session_id = :chat)
""")


@dataclass
class Progress:
    cursor: int = 0
    built: int = 0
    current: int = 0
    deferred: int = 0


def _key() -> bytes:
    key = storage_key.get_column_subkey(_PURPOSE)
    if key is None:
        raise RuntimeError("History indexing requires an unlocked storage key")
    return key


def _check_cancelled(cancel: Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise CancelledError()


def build_index(
    engine: Engine,
    workspace: int,
    *,
    after: int = 0,
    cancel: Event | None = None,
) -> Iterator[Progress]:
    """Yield committed batches. Restart from zero to repair gaps behind a saved cursor."""
    _check_cancelled(cancel)
    key = _key()
    _configure(engine, clear=False)
    while True:
        _check_cancelled(cancel)
        if _key() != key:
            raise RuntimeError("Storage key changed during history indexing")
        with engine.connect() as conn:
            rows = conn.execute(
                _PAGE, {"workspace": workspace, "cursor": after, "limit": _BATCH}
            ).all()
        if not rows:
            return
        progress = Progress(cursor=rows[-1][0])
        pending = []
        for chat, generation, version, payload in rows:
            if open_filter(payload, key, workspace, chat, generation, version) is None:
                pending.append({"workspace": workspace, "chat": chat, "version": VERSION})
            else:
                progress.current += 1
        if pending:
            _check_cancelled(cancel)
            with engine.begin() as conn:
                conn.execute(_RESERVE, pending)

            # Decrypt one source at a time, outside write transactions. An edit or
            # revocation removes the generation, so stale work cannot recreate it.
            ready = []
            for params in pending:
                _check_cancelled(cancel)
                try:
                    with engine.connect() as conn:
                        row = conn.execute(_READ, params).first()
                    if row is None:
                        continue
                    generation, history = row
                    bits = build_filter(history)
                except (ValueError, TypeError, RecursionError):
                    # Unreadable histories remain unknown and can be retried.
                    continue
                sealed = seal_filter(bits, key, workspace, params["chat"], generation)
                ready.append(dict(params, generation=generation, payload=sealed))

            _check_cancelled(cancel)
            if _key() != key:
                raise RuntimeError("Storage key changed during history indexing")
            if ready:
                with engine.begin() as conn:
                    progress.built = conn.execute(_PUBLISH, ready).rowcount
            progress.deferred = len(pending) - progress.built
        after = progress.cursor
        yield progress
