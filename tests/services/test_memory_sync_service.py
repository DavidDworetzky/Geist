import hashlib
import sqlite3
from datetime import datetime

import pytest
from sqlalchemy import event, text
from sqlalchemy.engine import Engine

from app.models.database.chat_session import ChatSession
from app.models.database.database import SessionLocal
from app.models.database.memory import MemoryEmbedding, MemoryRecord
from app.schemas.memory_sync import MemorySyncApplyRequest, MemorySyncApplyResponse
from app.services.embedding_service import (
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL_ID,
    embed_text,
    pack_vector,
)
from app.services.memory_sync_service import (
    MemorySyncConflictError,
    MemorySyncStorageKeyError,
    apply_memory_sync_batch,
    export_memory_sync_snapshot,
)
from tests.fixtures.memory_sync import memory, set_key
from tests.fixtures.memory_sync import sync_database as sync_database


pytestmark = pytest.mark.usefixtures("sync_db")
FOLDER = {"entity_id": "abcdef12-3456", "name": " Study  notes ", "color": "violet"}


def apply(**fields: object) -> MemorySyncApplyResponse:
    return apply_memory_sync_batch(7, MemorySyncApplyRequest.model_validate(fields))


def check_embedding(local_id: int, content: str) -> None:
    with SessionLocal() as session:
        row = session.get(MemoryRecord, local_id)
        embedding = session.get(MemoryEmbedding, local_id)
        assert (
            row.content_hash
            == embedding.content_hash
            == hashlib.sha256(content.encode()).hexdigest()
        )
        assert embedding.vector == pack_vector(embed_text(content))
        assert embedding.dimensions == EMBEDDING_DIMENSIONS
        assert embedding.model_id == EMBEDDING_MODEL_ID


def test_round_trip_deactivation_and_folder_removal() -> None:
    result = apply(
        folders=[FOLDER],
        memories=[
            memory("profile", "  Straße  West "),
            memory("child", scope="folder", folder_entity_id=FOLDER["entity_id"]),
        ],
    )
    assert (result.inserted_folders, result.inserted_memories) == (1, 2)
    folder = result.folder_bindings[0].local_id
    profile, child = [binding.local_id for binding in result.memory_bindings]
    snapshot = export_memory_sync_snapshot(7)
    assert not snapshot.storage_encrypted
    assert snapshot.folders[0].name == "Study notes"
    assert snapshot.folders[0].color == FOLDER["color"]
    assert [(m.local_memory_id, m.local_folder_id, m.active) for m in snapshot.memories] == [
        (profile, None, True),
        (child, folder, True),
    ]
    for row in [*snapshot.folders, *snapshot.memories]:
        assert datetime.fromisoformat(row.created_at).utcoffset().total_seconds() == 0
        assert datetime.fromisoformat(row.updated_at).utcoffset().total_seconds() == 0
    for local_id in (profile, child):
        check_embedding(local_id, "Straße  West")
    with SessionLocal.begin() as session:
        session.add(ChatSession(chat_session_id=33, user_id=7, folder_id=folder))
    result = apply(delete_memory_ids=[profile, 999], delete_folder_ids=[folder, 999])
    assert result.deactivated_memories == result.deleted_folders == 1
    assert result.deleted_folder_local_ids == [folder]
    assert result.removed_child_memory_local_ids == [child]
    snapshot = export_memory_sync_snapshot(7)
    assert not snapshot.folders
    assert len(snapshot.memories) == 1 and not snapshot.memories[0].active
    with SessionLocal() as session:
        chat = session.get(ChatSession, 33)
        assert chat.folder_id is None and chat.memory_mode == "private"
        assert session.get(MemoryEmbedding, child) is None


def test_folder_collision_replay_and_revision() -> None:
    name = "x" * 120
    first = FOLDER | {"name": name, "entity_id": "original"}
    other = FOLDER | {"name": name}
    last = other | {"entity_id": "abcdef12-9876"}
    initial = apply(folders=[first, other, last], recover_unbound_mappings=True)
    ids = [binding.local_id for binding in initial.folder_bindings]
    assert [f.name for f in export_memory_sync_snapshot(7).folders] == [
        name,
        name[:109] + " (abcdef12)",
        name[:107] + " (abcdef12-2)",
    ]
    recovered = apply(folders=[last], bound_local_folder_ids=ids[:2], recover_unbound_mappings=True)
    assert recovered.updated_folders == recovered.inserted_folders == 0
    assert recovered.folder_bindings[0].local_id == ids[2]
    assert export_memory_sync_snapshot(7).folders[-1].revision == 0
    apply(folders=[last | {"local_folder_id": ids[2], "color": "blue"}])
    folder = export_memory_sync_snapshot(7).folders[-1]
    assert folder.revision == 1 and folder.color == "blue"


@pytest.mark.parametrize("encrypted", [False, True])
def test_dedup_update_and_embedding(
    sync_db: Engine, monkeypatch: pytest.MonkeyPatch, encrypted: bool
) -> None:
    if encrypted:
        set_key(monkeypatch, "a" * 32)
    local_id = apply(memories=[memory("a")]).memory_bindings[0].local_id

    def check_stored(value: str) -> None:
        with sync_db.connect() as connection:
            raw = connection.execute(text("SELECT content FROM memory_record")).scalar_one()
            assert raw.startswith("enc:v1:") is encrypted
            if encrypted:
                assert value not in raw
        snapshot = export_memory_sync_snapshot(7)
        assert snapshot.storage_encrypted is encrypted
        assert [m.content for m in snapshot.memories] == [value]
        check_embedding(local_id, value)

    check_stored("Straße  West")
    result = apply(memories=[memory("b", "ＳTRASSE west")], bound_local_memory_ids=[local_id])
    assert result.replaced_memory_local_ids == [local_id]
    assert result.memory_bindings[0].local_id == local_id
    assert result.inserted_memories == 1
    check_stored("ＳTRASSE west")
    result = apply(memories=[memory("b", "new content", local_memory_id=local_id)])
    assert result.updated_memories == 1 and not result.replaced_memory_local_ids
    check_stored("new content")


def test_conflicts_remain_distinct_and_recover_only_unbound_rows() -> None:
    copy = memory("b", conflict_of="a")
    result = apply(memories=[memory("a"), copy], recover_unbound_mappings=True)
    first, second = [binding.local_id for binding in result.memory_bindings]
    assert first != second
    replay = apply(memories=[copy], bound_local_memory_ids=[first], recover_unbound_mappings=True)
    assert replay.memory_bindings[0].local_id == second
    assert not replay.replaced_memory_local_ids
    assert apply(memories=[copy]).memory_bindings[0].local_id not in (first, second)


@pytest.mark.parametrize(
    "bad",
    [
        {"local_memory_id": 1},
        {"local_memory_id": 999},
        {"scope": "folder", "folder_entity_id": "missing"},
    ],
)
def test_new_mappings_skip_rows_deleted_in_same_batch() -> None:
    folder_id = apply(folders=[FOLDER]).folder_bindings[0].local_id
    stale = apply(memories=[memory("a")]).memory_bindings[0].local_id
    result = apply(
        folders=[FOLDER | {"entity_id": "replacement"}],
        memories=[memory("b")],
        delete_memory_ids=[stale],
        delete_folder_ids=[folder_id],
        recover_unbound_mappings=True,
    )
    fresh = result.memory_bindings[0].local_id
    assert fresh != stale and result.inserted_memories == 1
    assert result.deactivated_memories == 1
    assert result.folder_bindings[0].local_id != folder_id
    assert result.deleted_folder_local_ids == [folder_id]
    snapshot = export_memory_sync_snapshot(7)
    assert [(f.local_folder_id, f.name) for f in snapshot.folders] == [
        (result.folder_bindings[0].local_id, "Study notes (replacem)")
    ]
    assert [(m.local_memory_id, m.active) for m in snapshot.memories] == [
        (stale, False),
        (fresh, True),
    ]


def test_sqlite_lock_contention_is_a_conflict(sync_db: Engine) -> None:
    @event.listens_for(sync_db, "connect")
    def fail_fast(dbapi_connection: sqlite3.Connection, _record: object) -> None:
        dbapi_connection.execute("PRAGMA busy_timeout = 0")

    sync_db.dispose()
    blocker = sqlite3.connect(str(sync_db.url.database), isolation_level=None)
    try:
        blocker.execute("BEGIN IMMEDIATE")
        with pytest.raises(MemorySyncConflictError, match="busy"):
            apply(memories=[memory("a")])
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()
    assert apply(memories=[memory("a")]).inserted_memories == 1


def test_late_conflict_rolls_back_all_writes(bad: dict) -> None:
    with pytest.raises(MemorySyncConflictError):
        apply(folders=[FOLDER], memories=[memory("a"), memory("b", **bad)])
    assert not export_memory_sync_snapshot(7).folders
    assert not export_memory_sync_snapshot(7).memories
    with SessionLocal() as session:
        assert not session.query(MemoryEmbedding).count()


def test_other_workspaces_and_chat_scope_are_excluded() -> None:
    apply_memory_sync_batch(8, MemorySyncApplyRequest(folders=[FOLDER], memories=[memory("a")]))
    with SessionLocal.begin() as session:
        session.add(
            MemoryRecord(
                user_id=7,
                scope="chat",
                content="hidden",
                record_type="summary",
                content_hash="hash",
            )
        )
    assert not export_memory_sync_snapshot(7).memories
    assert not export_memory_sync_snapshot(7).folders
    assert not apply(delete_memory_ids=[1, 2], delete_folder_ids=[1]).deactivated_memories
    for fields in (
        {"folders": [FOLDER | {"local_folder_id": 1}]},
        {"memories": [memory("a", scope="folder", local_folder_id=1)]},
        {"memories": [memory("a", local_memory_id=1)]},
        {"memories": [memory("a", local_memory_id=2)]},
    ):
        with pytest.raises(MemorySyncConflictError):
            apply(**fields)
    assert export_memory_sync_snapshot(8).memories[0].active


def test_envelope_returned_by_orm_fails_closed(sync_db: Engine) -> None:
    apply(memories=[memory("a")])
    with sync_db.begin() as connection:
        connection.execute(text("UPDATE memory_record SET content='  enc:v1:malformed'"))
    with pytest.raises(MemorySyncStorageKeyError):
        export_memory_sync_snapshot(7)
    with pytest.raises(MemorySyncStorageKeyError):
        apply(memories=[memory("b")])


def test_unchanged_legacy_text_is_encrypted_on_replay(
    sync_db: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    apply(memories=[memory("legacy")])
    set_key(monkeypatch, "a" * 32)
    apply(memories=[memory("replay")])
    with sync_db.connect() as connection:
        raw = connection.execute(text("SELECT content FROM memory_record")).scalar_one()
        assert raw.startswith("enc:v1:")
    assert export_memory_sync_snapshot(7).memories[0].content == "Straße  West"


def test_malformed_envelope_key_id(sync_db: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    set_key(monkeypatch, "a" * 32)
    apply(memories=[memory("a")])
    with sync_db.begin() as connection:
        connection.execute(text("UPDATE memory_record SET content='enc:v1:é1234567:YQ=='"))
    with pytest.raises(MemorySyncStorageKeyError):
        export_memory_sync_snapshot(7)
    with pytest.raises(MemorySyncStorageKeyError):
        apply(delete_memory_ids=[1])


@pytest.mark.parametrize("encrypted", [False, True])
def test_replaying_identical_batch_is_a_noop(
    sync_db: Engine, monkeypatch: pytest.MonkeyPatch, encrypted: bool
) -> None:
    if encrypted:
        set_key(monkeypatch, "a" * 32)
    initial = apply(
        folders=[FOLDER],
        memories=[
            memory("profile"),
            memory("child", scope="folder", folder_entity_id=FOLDER["entity_id"]),
        ],
    )
    folder_id = initial.folder_bindings[0].local_id
    profile_id, child_id = [b.local_id for b in initial.memory_bindings]
    before_snap = export_memory_sync_snapshot(7)
    with sync_db.connect() as connection:
        raw_before = list(
            connection.execute(
                text("SELECT content FROM memory_record ORDER BY memory_id")
            ).scalars()
        )

    replay = apply(
        folders=[FOLDER | {"local_folder_id": folder_id}],
        memories=[
            memory("profile", local_memory_id=profile_id),
            memory("child", scope="folder", local_folder_id=folder_id, local_memory_id=child_id),
        ],
    )
    assert replay.updated_folders == 0
    assert replay.updated_memories == 0
    assert export_memory_sync_snapshot(7) == before_snap
    with sync_db.connect() as connection:
        raw_after = list(
            connection.execute(
                text("SELECT content FROM memory_record ORDER BY memory_id")
            ).scalars()
        )
    assert raw_after == raw_before
