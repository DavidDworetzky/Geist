import hashlib
import sqlite3
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from sqlalchemy import func
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified
from sqlalchemy.orm.exc import StaleDataError

from app.models.database.chat_session import ChatSession
from app.models.database.database import SessionLocal
from app.models.database.memory import MemoryEmbedding, MemoryFolder, MemoryRecord
from app.schemas.memory_sync import (
    MemorySyncApplyRequest,
    MemorySyncApplyResponse,
    MemorySyncEntityBinding,
    MemorySyncFolderSnapshot,
    MemorySyncFolderUpsert,
    MemorySyncRecordSnapshot,
    MemorySyncRecordUpsert,
    MemorySyncSnapshotResponse,
)
from app.security.crypto import TEXT_ENVELOPE_PREFIX, DecryptionError, is_encrypted_text
from app.security.storage_key import get_storage_key_status
from app.services.embedding_service import (
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL_ID,
    embed_text,
    pack_vector,
)


class MemorySyncStorageKeyError(Exception):
    pass


class MemorySyncConflictError(Exception):
    pass


@dataclass(frozen=True)
class _PreparedMemory:
    item: MemorySyncRecordUpsert
    content: str
    content_hash: str
    normalized: str
    vector: bytes


@contextmanager
def _transaction(*, write: bool) -> Iterator[Session]:
    try:
        with SessionLocal.begin() as session:
            # Python's SQLite driver otherwise defers BEGIN until the first write.
            if session.get_bind().dialect.name == "sqlite":
                session.connection().exec_driver_sql("BEGIN IMMEDIATE" if write else "BEGIN")
            yield session
    except DecryptionError as error:
        raise MemorySyncStorageKeyError("Unable to decrypt workspace memories") from error
    except (IntegrityError, StaleDataError) as error:
        raise MemorySyncConflictError("Workspace changed during sync") from error
    except OperationalError as error:
        if _is_sqlite_lock_contention(error):
            raise MemorySyncConflictError("Workspace is busy; retry the sync") from error
        raise


def _is_sqlite_lock_contention(error: OperationalError) -> bool:
    code = getattr(error.orig, "sqlite_errorcode", None)
    if isinstance(code, int):
        # Extended result codes keep the primary code in the low byte.
        return (code & 0xFF) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
    return isinstance(error.orig, sqlite3.OperationalError) and "locked" in str(error.orig)


def _next_updated_at(previous: datetime | None) -> datetime:
    now = datetime.utcnow()
    if previous is not None and now <= previous:
        return previous + timedelta(microseconds=1)
    return now


def _utc(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _plaintext(content: str | None) -> str:
    if content is None or is_encrypted_text(content.lstrip()):
        raise MemorySyncStorageKeyError("Unable to decrypt workspace memories")
    return content


def _probe_encrypted_storage(session: Session, workspace_id: int) -> None:
    """Cheap O(1) fail-closed decrypt check against one encrypted row if any exist."""
    row = (
        session.query(MemoryRecord.content)
        .filter(
            MemoryRecord.user_id == workspace_id,
            MemoryRecord.scope.in_(("user", "folder")),
            func.substr(func.ltrim(MemoryRecord.content), 1, len(TEXT_ENVELOPE_PREFIX))
            == TEXT_ENVELOPE_PREFIX,
        )
        .limit(1)
        .first()
    )
    if row is not None:
        _plaintext(row[0])


def _snapshot_etag(session: Session, workspace_id: int, storage_encrypted: bool) -> str:
    """Compute a lightweight metadata ETag without decrypting memory payloads."""
    folder_stats = (
        session.query(
            func.count(MemoryFolder.folder_id),
            func.coalesce(func.sum(MemoryFolder.revision), 0),
            func.max(MemoryFolder.folder_id),
            func.max(MemoryFolder.updated_at),
        )
        .filter(MemoryFolder.user_id == workspace_id)
        .one()
    )
    memory_stats = (
        session.query(
            func.count(MemoryRecord.memory_id),
            func.max(MemoryRecord.memory_id),
            func.max(MemoryRecord.updated_at),
        )
        .filter(
            MemoryRecord.user_id == workspace_id,
            MemoryRecord.scope.in_(("user", "folder")),
        )
        .one()
    )
    active_count = (
        session.query(func.count(MemoryRecord.memory_id))
        .filter(
            MemoryRecord.user_id == workspace_id,
            MemoryRecord.scope.in_(("user", "folder")),
            MemoryRecord.active.is_(True),
        )
        .scalar()
        or 0
    )
    raw_token = "|".join(
        [
            str(workspace_id),
            "1" if storage_encrypted else "0",
            str(folder_stats[0]),
            str(folder_stats[1]),
            str(folder_stats[2] or 0),
            _utc(folder_stats[3]) if folder_stats[3] else "",
            str(memory_stats[0]),
            str(active_count),
            str(memory_stats[1] or 0),
            _utc(memory_stats[2]) if memory_stats[2] else "",
        ]
    )
    digest = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()[:32]
    return f'"{digest}"'


def export_memory_sync_snapshot_with_etag(
    workspace_id: int, *, if_none_match: str | None = None
) -> tuple[MemorySyncSnapshotResponse | None, str]:
    with _transaction(write=False) as session:
        storage_encrypted = get_storage_key_status().enabled
        etag = _snapshot_etag(session, workspace_id, storage_encrypted)
        if if_none_match is not None and _etag_matches(if_none_match, etag):
            _probe_encrypted_storage(session, workspace_id)
            return None, etag
        folders = session.query(
            MemoryFolder.folder_id,
            MemoryFolder.name,
            MemoryFolder.color,
            MemoryFolder.revision,
            MemoryFolder.created_at,
            MemoryFolder.updated_at,
        ).filter_by(user_id=workspace_id)
        memories = session.query(
            MemoryRecord.memory_id,
            MemoryRecord.scope,
            MemoryRecord.record_type,
            MemoryRecord.content,
            MemoryRecord.folder_id,
            MemoryRecord.importance,
            MemoryRecord.confidence,
            MemoryRecord.active,
            MemoryRecord.created_at,
            MemoryRecord.updated_at,
        ).filter(MemoryRecord.user_id == workspace_id, MemoryRecord.scope.in_(("user", "folder")))
        snapshot = MemorySyncSnapshotResponse(
            workspace_id=workspace_id,
            storage_encrypted=storage_encrypted,
            folders=[
                MemorySyncFolderSnapshot(
                    local_folder_id=row.folder_id,
                    name=row.name,
                    color=row.color,
                    revision=row.revision,
                    created_at=_utc(row.created_at),
                    updated_at=_utc(row.updated_at),
                )
                for row in folders.order_by(MemoryFolder.folder_id)
            ],
            memories=[
                MemorySyncRecordSnapshot(
                    local_memory_id=row.memory_id,
                    scope=row.scope,
                    record_type=row.record_type,
                    content=_plaintext(row.content),
                    local_folder_id=row.folder_id,
                    importance=row.importance,
                    confidence=row.confidence,
                    active=row.active,
                    created_at=_utc(row.created_at),
                    updated_at=_utc(row.updated_at),
                )
                for row in memories.order_by(MemoryRecord.memory_id)
            ],
        )
        return snapshot, etag


def export_memory_sync_snapshot(workspace_id: int) -> MemorySyncSnapshotResponse:
    snapshot, _ = export_memory_sync_snapshot_with_etag(workspace_id)
    assert snapshot is not None
    return snapshot


def _etag_matches(header_value: str, etag: str) -> bool:
    for candidate in header_value.split(","):
        trimmed = candidate.strip()
        if trimmed.startswith("W/"):
            trimmed = trimmed[2:].strip()
        if trimmed == etag:
            return True
    return False


def _folder_names(item: MemorySyncFolderUpsert) -> Iterator[str]:
    clean = " ".join(item.name.split())
    yield clean
    suffix_id = item.entity_id.replace("-", "")[:8]
    for attempt in range(1, 10_000):
        suffix = f" ({suffix_id})" if attempt == 1 else f" ({suffix_id}-{attempt})"
        yield clean[: 120 - len(suffix)].rstrip() + suffix
    raise MemorySyncConflictError("Unable to allocate a unique folder name")


def _upsert_folders(
    session: Session,
    workspace_id: int,
    batch: MemorySyncApplyRequest,
    result: MemorySyncApplyResponse,
) -> tuple[dict[str, int], dict[int, MemoryFolder]]:
    folders = session.query(MemoryFolder).filter_by(user_id=workspace_id)
    by_id: dict[int, MemoryFolder] = {
        row.folder_id: row for row in folders if row.folder_id is not None
    }
    by_name = {row.name: row for row in by_id.values()}
    bound = set(batch.bound_local_folder_ids)
    bound.update(item.local_folder_id for item in batch.folders if item.local_folder_id is not None)
    # Folders deleted later in this batch must not be recovered as live bindings.
    bound.update(batch.delete_folder_ids)
    bindings: dict[str, int] = {}
    for item in batch.folders:
        row = by_id.get(item.local_folder_id) if item.local_folder_id is not None else None
        if item.local_folder_id is not None and row is None:
            raise MemorySyncConflictError("Mapped folder no longer exists")
        for name in _folder_names(item):
            existing = by_name.get(name)
            if existing is None or existing is row:
                if row is None:
                    row = MemoryFolder(user_id=workspace_id, name=name, color=item.color)
                    session.add(row)
                    session.flush()
                    if row.folder_id is not None:
                        by_id[row.folder_id] = row
                    by_name[name] = row
                    result.inserted_folders += 1
                elif row.name != name or row.color != item.color:
                    del by_name[row.name]
                    row.name = name
                    row.color = item.color
                    row.revision = (row.revision or 0) + 1
                    row.updated_at = _next_updated_at(row.updated_at)
                    session.flush()
                    by_name[name] = row
                    result.updated_folders += 1
                break
            if (
                row is None
                and batch.recover_unbound_mappings
                and existing.folder_id not in bound
                and existing.color == item.color
            ):
                row = existing
                break
        if row is None or row.folder_id is None:
            raise MemorySyncConflictError("Unable to resolve folder")
        bound.add(row.folder_id)
        bindings[item.entity_id] = row.folder_id
        result.folder_bindings.append(
            MemorySyncEntityBinding(entity_id=item.entity_id, local_id=row.folder_id)
        )
    return bindings, by_id


def _resolve_folder(
    item: MemorySyncRecordUpsert,
    bindings: dict[str, int],
    folders_by_id: dict[int, MemoryFolder],
) -> int | None:
    if item.scope == "user":
        return None
    mapped = bindings.get(item.folder_entity_id) if item.folder_entity_id else None
    if mapped is not None:
        if item.local_folder_id not in (None, mapped):
            raise MemorySyncConflictError("Inconsistent folder references")
        return mapped
    if item.local_folder_id is None or item.local_folder_id not in folders_by_id:
        raise MemorySyncConflictError("Referenced folder does not exist")
    return item.local_folder_id


def _normalize(text_value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text_value).casefold().split())


def _prepare_memories(memories: list[MemorySyncRecordUpsert]) -> list[_PreparedMemory]:
    """Compute hashes, normalized keys, and embeddings before acquiring the DB write lock."""
    prepared: list[_PreparedMemory] = []
    for item in memories:
        content = item.content.strip()
        prepared.append(
            _PreparedMemory(
                item=item,
                content=content,
                content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
                normalized=_normalize(content),
                vector=pack_vector(embed_text(content)),
            )
        )
    return prepared


def _legacy_plaintext_ids(session: Session, workspace_id: int) -> set[int]:
    """Return IDs of rows whose stored content is not yet an encrypted envelope."""
    rows = session.query(MemoryRecord.memory_id).filter(
        MemoryRecord.user_id == workspace_id,
        MemoryRecord.scope.in_(("user", "folder")),
        func.substr(MemoryRecord.content, 1, len(TEXT_ENVELOPE_PREFIX)) != TEXT_ENVELOPE_PREFIX,
    )
    return {row.memory_id for row in rows}


def _save_record(
    session: Session,
    row: MemoryRecord,
    prepared: _PreparedMemory,
    folder_id: int | None,
    embeddings: dict[int, MemoryEmbedding],
    legacy_plaintext_ids: set[int],
) -> bool:
    """Persist changes and return True when the DB row or embedding was actually mutated."""
    item = prepared.item
    existing_embedding = embeddings.get(row.memory_id) if row.memory_id is not None else None
    embedding_current = (
        existing_embedding is not None
        and existing_embedding.model_id == EMBEDDING_MODEL_ID
        and existing_embedding.dimensions == EMBEDDING_DIMENSIONS
        and existing_embedding.content_hash == prepared.content_hash
    )
    fields_unchanged = (
        row.memory_id is not None
        and row.scope == item.scope
        and row.record_type == item.record_type
        and row.folder_id == folder_id
        and row.content == prepared.content
        and row.content_hash == prepared.content_hash
        and row.importance == item.importance
        and row.confidence == item.confidence
        and row.active == item.active
    )
    needs_reencrypt = row.memory_id is not None and row.memory_id in legacy_plaintext_ids
    if fields_unchanged and embedding_current and not needs_reencrypt:
        return False

    if not fields_unchanged or needs_reencrypt:
        row.scope = item.scope
        row.record_type = item.record_type
        row.folder_id = folder_id
        row.content = prepared.content
        if needs_reencrypt:
            flag_modified(row, "content")
            legacy_plaintext_ids.discard(row.memory_id)
        row.content_hash = prepared.content_hash
        row.importance = cast(Any, item.importance)
        row.confidence = cast(Any, item.confidence)
        row.active = item.active
        row.updated_at = _next_updated_at(row.updated_at)
        session.add(row)
        if row.memory_id is None:
            session.flush()

    if not embedding_current:
        if existing_embedding is None:
            embedding = MemoryEmbedding(
                memory_id=row.memory_id,
                model_id=EMBEDDING_MODEL_ID,
                dimensions=EMBEDDING_DIMENSIONS,
                vector=prepared.vector,
                content_hash=prepared.content_hash,
            )
            session.add(embedding)
            if row.memory_id is not None:
                embeddings[row.memory_id] = embedding
        else:
            existing_embedding.model_id = EMBEDDING_MODEL_ID
            existing_embedding.dimensions = EMBEDDING_DIMENSIONS
            existing_embedding.vector = prepared.vector
            existing_embedding.content_hash = prepared.content_hash
    return True


def _candidate_index(
    session: Session,
    workspace_id: int,
    item: MemorySyncRecordUpsert,
    folder_id: int | None,
    pending_delete_ids: list[int],
) -> dict[str, list[MemoryRecord]]:
    candidates = session.query(MemoryRecord).filter_by(
        user_id=workspace_id,
        scope=item.scope,
        record_type=item.record_type,
        folder_id=folder_id,
    )
    if pending_delete_ids:
        # A new mapping must not bind to a row this batch deactivates afterwards.
        candidates = candidates.filter(MemoryRecord.memory_id.not_in(pending_delete_ids))
    candidates = candidates.order_by(MemoryRecord.memory_id).all()
    index: dict[str, list[MemoryRecord]] = {}
    for candidate in candidates:
        normalized = _normalize(_plaintext(candidate.content))
        index.setdefault(normalized, []).append(candidate)
    return index


def _upsert_memories(
    session: Session,
    workspace_id: int,
    batch: MemorySyncApplyRequest,
    prepared_memories: list[_PreparedMemory],
    folders: dict[str, int],
    folders_by_id: dict[int, MemoryFolder],
    result: MemorySyncApplyResponse,
    legacy_plaintext_ids: set[int],
) -> None:
    bound = set(batch.bound_local_memory_ids)
    claimed = set(bound)
    records = session.query(MemoryRecord).filter_by(user_id=workspace_id)
    mapped_ids = {
        prepared.item.local_memory_id
        for prepared in prepared_memories
        if prepared.item.local_memory_id is not None
    }
    mapped: dict[int, MemoryRecord] = {}
    if mapped_ids:
        existing = records.filter(
            MemoryRecord.memory_id.in_(mapped_ids), MemoryRecord.scope.in_(("user", "folder"))
        )
        mapped = {row.memory_id: row for row in existing if row.memory_id is not None}
    embeddings: dict[int, MemoryEmbedding] = {}
    if mapped_ids:
        for emb in session.query(MemoryEmbedding).filter(MemoryEmbedding.memory_id.in_(mapped_ids)):
            if emb.memory_id is not None:
                embeddings[emb.memory_id] = emb
    claimed.update(mapped_ids)
    groups: dict[tuple[str | None, str | None, int | None], dict[str, list[MemoryRecord]]] = {}
    for prepared in prepared_memories:
        item = prepared.item
        folder_id = _resolve_folder(item, folders, folders_by_id)
        new_matches: list[MemoryRecord] | None = None
        if item.local_memory_id is not None:
            row = mapped.get(item.local_memory_id)
            if row is None:
                raise MemorySyncConflictError("Mapped memory no longer exists")
            _plaintext(row.content)
            groups.pop((row.scope, row.record_type, row.folder_id), None)
            groups.pop((item.scope, item.record_type, folder_id), None)
            mutated = _save_record(
                session, row, prepared, folder_id, embeddings, legacy_plaintext_ids
            )
            if mutated:
                result.updated_memories += 1
        else:
            key = (item.scope, item.record_type, folder_id)
            if key not in groups:
                groups[key] = _candidate_index(
                    session, workspace_id, item, folder_id, batch.delete_memory_ids
                )
                candidate_ids = [
                    rec.memory_id
                    for recs in groups[key].values()
                    for rec in recs
                    if rec.memory_id not in embeddings
                ]
                if candidate_ids:
                    for emb in session.query(MemoryEmbedding).filter(
                        MemoryEmbedding.memory_id.in_(candidate_ids)
                    ):
                        if emb.memory_id is not None:
                            embeddings[emb.memory_id] = emb
            matches = groups[key].setdefault(prepared.normalized, [])
            duplicate = next(
                (
                    candidate
                    for candidate in matches
                    if not item.conflict_of
                    or (batch.recover_unbound_mappings and candidate.memory_id not in claimed)
                ),
                None,
            )
            if duplicate is None:
                row = MemoryRecord(user_id=workspace_id)
                new_matches = matches
            else:
                row = duplicate
                if duplicate.memory_id in bound:
                    result.replaced_memory_local_ids.append(duplicate.memory_id)
                    bound.remove(duplicate.memory_id)
            _save_record(session, row, prepared, folder_id, embeddings, legacy_plaintext_ids)
            # Pitchblend counts a new mapping as an insert even when it reuses a row.
            result.inserted_memories += 1
        if row.memory_id is None:
            raise MemorySyncConflictError("Unable to resolve memory")
        if new_matches is not None:
            new_matches.append(row)
        claimed.add(row.memory_id)
        result.memory_bindings.append(
            MemorySyncEntityBinding(entity_id=item.entity_id, local_id=row.memory_id)
        )
    session.flush()


def _delete_folders(
    session: Session, workspace_id: int, folder_ids: list[int], result: MemorySyncApplyResponse
) -> None:
    for local_id in dict.fromkeys(folder_ids):
        folder = (
            session.query(MemoryFolder).filter_by(user_id=workspace_id, folder_id=local_id).first()
        )
        if folder is None:
            continue
        children = session.query(MemoryRecord).filter_by(
            user_id=workspace_id, scope="folder", folder_id=local_id
        )
        ids = [
            row.memory_id
            for row in children.with_entities(MemoryRecord.memory_id).order_by(
                MemoryRecord.memory_id
            )
        ]
        session.query(ChatSession).filter_by(user_id=workspace_id, folder_id=local_id).update(
            {"folder_id": None, "memory_mode": "private"}, synchronize_session=False
        )
        if ids:
            session.query(MemoryEmbedding).filter(MemoryEmbedding.memory_id.in_(ids)).delete(
                synchronize_session=False
            )
        children.delete(synchronize_session=False)
        session.delete(folder)
        result.removed_child_memory_local_ids.extend(ids)
        result.deleted_folder_local_ids.append(local_id)
        result.deleted_folders += 1


def apply_memory_sync_batch(
    workspace_id: int, batch: MemorySyncApplyRequest
) -> MemorySyncApplyResponse:
    result = MemorySyncApplyResponse(
        inserted_folders=0,
        updated_folders=0,
        deleted_folders=0,
        inserted_memories=0,
        updated_memories=0,
        deactivated_memories=0,
        folder_bindings=[],
        memory_bindings=[],
        replaced_memory_local_ids=[],
        deleted_folder_local_ids=[],
        removed_child_memory_local_ids=[],
    )
    # Pure CPU work (hashing, NFKC casefolding, embeddings) runs outside the write lock.
    prepared_memories = _prepare_memories(batch.memories)
    storage_encrypted = get_storage_key_status().enabled
    with _transaction(write=True) as session:
        _probe_encrypted_storage(session, workspace_id)
        records = session.query(MemoryRecord).filter(
            MemoryRecord.user_id == workspace_id, MemoryRecord.scope.in_(("user", "folder"))
        )
        legacy_plaintext_ids = (
            _legacy_plaintext_ids(session, workspace_id)
            if storage_encrypted and batch.memories
            else set()
        )
        folders, folders_by_id = _upsert_folders(session, workspace_id, batch, result)
        _upsert_memories(
            session,
            workspace_id,
            batch,
            prepared_memories,
            folders,
            folders_by_id,
            result,
            legacy_plaintext_ids,
        )
        if batch.delete_memory_ids:
            result.deactivated_memories = records.filter(
                MemoryRecord.memory_id.in_(batch.delete_memory_ids),
                MemoryRecord.active.is_(True),
            ).update({"active": False, "updated_at": datetime.utcnow()}, synchronize_session=False)
        _delete_folders(session, workspace_id, batch.delete_folder_ids, result)
    return result
