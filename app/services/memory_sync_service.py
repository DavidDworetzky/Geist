import hashlib
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, cast

from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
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


def _utc(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _plaintext(content: str | None) -> str:
    if content is None or is_encrypted_text(content.lstrip()):
        raise MemorySyncStorageKeyError("Unable to decrypt workspace memories")
    return content


def export_memory_sync_snapshot(workspace_id: int) -> MemorySyncSnapshotResponse:
    with _transaction(write=False) as session:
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
        return MemorySyncSnapshotResponse(
            workspace_id=workspace_id,
            storage_encrypted=get_storage_key_status().enabled,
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
) -> dict[str, int]:
    folders = session.query(MemoryFolder).filter_by(user_id=workspace_id)
    by_id = {row.folder_id: row for row in folders}
    by_name = {row.name: row for row in by_id.values()}
    bound = set(batch.bound_local_folder_ids)
    bound.update(item.local_folder_id for item in batch.folders if item.local_folder_id is not None)
    bindings = {}
    for item in batch.folders:
        row = by_id.get(item.local_folder_id)
        if item.local_folder_id is not None and row is None:
            raise MemorySyncConflictError("Mapped folder no longer exists")
        for name in _folder_names(item):
            existing = by_name.get(name)
            if existing is None or existing is row:
                if row is None:
                    row = MemoryFolder(user_id=workspace_id, name=name, color=item.color)
                    session.add(row)
                    result.inserted_folders += 1
                else:
                    del by_name[row.name]
                    row.name = name
                    row.color = item.color
                    row.revision = (row.revision or 0) + 1
                    result.updated_folders += 1
                session.flush()
                by_name[name] = row
                break
            if (
                row is None
                and batch.recover_unbound_mappings
                and existing.folder_id not in bound
                and existing.color == item.color
            ):
                row = existing
                result.updated_folders += 1
                break
        if row is None or row.folder_id is None:
            raise MemorySyncConflictError("Unable to resolve folder")
        bound.add(row.folder_id)
        bindings[item.entity_id] = row.folder_id
        result.folder_bindings.append(
            MemorySyncEntityBinding(entity_id=item.entity_id, local_id=row.folder_id)
        )
    return bindings


def _resolve_folder(
    session: Session, workspace_id: int, item: MemorySyncRecordUpsert, bindings: dict[str, int]
) -> int | None:
    if item.scope == "user":
        return None
    mapped = bindings.get(item.folder_entity_id) if item.folder_entity_id else None
    if mapped is not None:
        if item.local_folder_id not in (None, mapped):
            raise MemorySyncConflictError("Inconsistent folder references")
        return mapped
    folder = (
        session.query(MemoryFolder)
        .filter_by(user_id=workspace_id, folder_id=item.local_folder_id)
        .first()
    )
    if folder is None:
        raise MemorySyncConflictError("Referenced folder does not exist")
    return folder.folder_id


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _save_record(
    session: Session, row: MemoryRecord, item: MemorySyncRecordUpsert, folder_id: int | None
) -> None:
    content = item.content.strip()
    row.scope = item.scope
    row.record_type = item.record_type
    row.folder_id = folder_id
    row.content = content
    # Rebind unchanged legacy plaintext when encryption has since been enabled.
    if row.memory_id is not None:
        flag_modified(row, "content")
    row.content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    row.importance = cast(Any, item.importance)
    row.confidence = cast(Any, item.confidence)
    row.active = item.active
    row.updated_at = datetime.utcnow()
    session.add(row)
    session.flush()
    session.merge(
        MemoryEmbedding(
            memory_id=row.memory_id,
            model_id=EMBEDDING_MODEL_ID,
            dimensions=EMBEDDING_DIMENSIONS,
            vector=pack_vector(embed_text(content)),
            content_hash=row.content_hash,
        )
    )
    session.flush()


def _candidate_index(
    session: Session, workspace_id: int, item: MemorySyncRecordUpsert, folder_id: int | None
) -> dict[str, list[int]]:
    candidates = (
        session.query(MemoryRecord.memory_id, MemoryRecord.content)
        .filter_by(
            user_id=workspace_id,
            scope=item.scope,
            record_type=item.record_type,
            folder_id=folder_id,
        )
        .order_by(MemoryRecord.memory_id)
    )
    index: dict[str, list[int]] = {}
    for candidate in candidates:
        normalized = _normalize(_plaintext(candidate.content))
        index.setdefault(normalized, []).append(candidate.memory_id)
    return index


def _upsert_memories(
    session: Session,
    workspace_id: int,
    batch: MemorySyncApplyRequest,
    folders: dict[str, int],
    result: MemorySyncApplyResponse,
) -> None:
    bound = set(batch.bound_local_memory_ids)
    claimed = set(bound)
    records = session.query(MemoryRecord).filter_by(user_id=workspace_id)
    # Resolve mappings before new inserts can reuse a missing local ID.
    mapped_ids = {
        item.local_memory_id for item in batch.memories if item.local_memory_id is not None
    }
    mapped = {}
    if mapped_ids:
        existing = records.filter(
            MemoryRecord.memory_id.in_(mapped_ids), MemoryRecord.scope.in_(("user", "folder"))
        )
        mapped = {row.memory_id: row for row in existing}
    claimed.update(mapped_ids)
    groups: dict[tuple[str | None, str | None, int | None], dict[str, list[int]]] = {}
    for item in batch.memories:
        folder_id = _resolve_folder(session, workspace_id, item, folders)
        new_matches = None
        if item.local_memory_id is not None:
            row = mapped.get(item.local_memory_id)
            if row is None:
                raise MemorySyncConflictError("Mapped memory no longer exists")
            _plaintext(row.content)
            groups.pop((row.scope, row.record_type, row.folder_id), None)
            groups.pop((item.scope, item.record_type, folder_id), None)
            result.updated_memories += 1
        else:
            key = (item.scope, item.record_type, folder_id)
            if key not in groups:
                groups[key] = _candidate_index(session, workspace_id, item, folder_id)
            matches = groups[key].setdefault(_normalize(item.content), [])
            duplicate = next(
                (
                    local_id
                    for local_id in matches
                    if not item.conflict_of
                    or (batch.recover_unbound_mappings and local_id not in claimed)
                ),
                None,
            )
            if duplicate is None:
                row = MemoryRecord(user_id=workspace_id)
                new_matches = matches
            else:
                row = records.filter_by(memory_id=duplicate).one()
                if duplicate in bound:
                    result.replaced_memory_local_ids.append(duplicate)
                    bound.remove(duplicate)
            # Pitchblend counts a new mapping as an insert even when it reuses a row.
            result.inserted_memories += 1
        _save_record(session, row, item, folder_id)
        if row.memory_id is None:
            raise MemorySyncConflictError("Unable to resolve memory")
        if new_matches is not None:
            new_matches.append(row.memory_id)
        claimed.add(row.memory_id)
        result.memory_bindings.append(
            MemorySyncEntityBinding(entity_id=item.entity_id, local_id=row.memory_id)
        )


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
    with _transaction(write=True) as session:
        records = session.query(MemoryRecord).filter(
            MemoryRecord.user_id == workspace_id, MemoryRecord.scope.in_(("user", "folder"))
        )
        # Even delete-only batches must fail closed when encrypted data is unreadable.
        encrypted = records.with_entities(MemoryRecord.content).filter(
            func.substr(MemoryRecord.content, 1, len(TEXT_ENVELOPE_PREFIX)) == TEXT_ENVELOPE_PREFIX
        )
        for (content,) in encrypted.yield_per(128):
            _plaintext(content)
        folders = _upsert_folders(session, workspace_id, batch, result)
        _upsert_memories(session, workspace_id, batch, folders, result)
        if batch.delete_memory_ids:
            result.deactivated_memories = records.filter(
                MemoryRecord.memory_id.in_(batch.delete_memory_ids)
            ).update({"active": False, "updated_at": datetime.utcnow()}, synchronize_session=False)
        _delete_folders(session, workspace_id, batch.delete_folder_ids, result)
    return result
