import json
import secrets
from concurrent.futures import CancelledError
from threading import Event

import pytest
from sqlalchemy import inspect, select

from app import cli
from app.models.database.chat_session import ChatSession
from app.models.database.database_config import DatabaseConfig, create_database_engine
from app.models.database.geist_user import GeistUser
from app.models.database.memory import MemoryFolder
from app.security import crypto, storage_key
from app.services import history_index as index
from app.services.history_filter import VERSION, build_filter, may_match, open_filter


@pytest.fixture
def database(tmp_path, monkeypatch):
    key = secrets.token_bytes(32)
    monkeypatch.setattr(storage_key, "get_storage_master_key", lambda: key)
    engine = create_database_engine(
        DatabaseConfig("sqlite", f"sqlite:///{tmp_path / 'geist.sqlite3'}")
    )
    try:
        with engine.begin() as conn:
            for model in (GeistUser, MemoryFolder, ChatSession):
                model.__table__.create(conn)
            conn.execute(
                GeistUser.__table__.insert(),
                [
                    {"user_id": 1, "workspace_key": "default"},
                    {"user_id": 2, "workspace_key": "other"},
                ],
            )
            conn.execute(
                MemoryFolder.__table__.insert(),
                [{"folder_id": i, "user_id": i, "name": f"notes-{i}"} for i in (1, 2)],
            )
        yield engine
    finally:
        engine.dispose()


def _add(engine, chat=1, message="Blue maple project", **scope):
    with engine.begin() as conn:
        conn.execute(
            ChatSession.__table__.insert(),
            {
                "chat_session_id": chat,
                "user_id": 1,
                "chat_history": json.dumps([{"user": message, "ai": "Release Tuesday"}]),
                **scope,
            },
        )


def _rows(engine):
    with engine.connect() as conn:
        return conn.exec_driver_sql(
            "SELECT chat_id, generation, version, payload FROM history_filter ORDER BY chat_id"
        ).all()


def _read(row):
    chat, generation, version, payload = row
    return open_filter(payload, index._key(), 1, chat, generation, version)


def test_filter_is_conservative_and_only_uses_message_bodies():
    bits = build_filter(
        json.dumps(
            [
                {
                    "user": "Rapid API! HX-417",
                    "ai": "Blue Maple",
                    "instructions": "secret",
                    "transcript": "secret",
                    "artifacts": "secret",
                    "tool_calls": "secret",
                }
            ]
        )
    )
    assert may_match(bits, "api")
    assert may_match(bits, "maple HX-417")
    assert may_match(bits, "blue MAPLE", phrase=True)
    assert not may_match(bits, "maple blue", phrase=True)
    assert not may_match(bits, "secret")
    assert may_match(bits, "hi")
    assert may_match(bits, "Δelta")
    assert may_match(None, "absent")
    for message in ("The Kelvin scale", "x" * 70_000 + "kelvin"):
        assert may_match(build_filter(json.dumps([{"ai": message}])), "kelvin")


def test_local_index_is_scoped_encrypted_and_idempotent(database, tmp_path, capsys):
    _add(database)
    _add(database, 2, memory_mode="private")
    _add(database, 3, memory_mode="private", folder_id=1)
    _add(database, 4, folder_id=2)
    _add(database, 5, local_only_taint=True)
    _add(database, 6, memory_enabled=False)
    _add(database, 7, user_id=2)
    assert not inspect(database).has_table("history_filter")
    cmd = ["history-index", "build", "--data-dir", str(tmp_path)]
    assert cli.main(cmd) == 0
    assert json.loads(capsys.readouterr().out) == {"built": 3, "current": 0, "deferred": 0}
    rows = _rows(database)
    assert [r.chat_id for r in rows] == [1, 2, 3]
    assert len({r.payload for r in rows}) == 3
    assert len({len(r.payload) for r in rows}) == 1
    for row in rows:
        assert crypto.is_encrypted_bytes(row.payload)
        assert b"maple" not in row.payload
        bits = _read(row)
        assert bits and may_match(bits, "maple tuesday") and not may_match(bits, "absent")
    assert list(index.build_index(database, 1)) == [index.Progress(cursor=3, current=3)]
    assert _rows(database) == rows
    assert cli.main(["history-index", "clear", "--data-dir", str(tmp_path)]) == 0
    assert not inspect(database).has_table("history_filter")
    _add(database, 8)
    with database.connect() as conn:
        assert "Blue maple" in conn.scalar(
            select(ChatSession.chat_history).where(ChatSession.chat_session_id == 1)
        )


def test_missing_key_never_creates_cache(database, monkeypatch):
    _add(database)
    monkeypatch.setattr(storage_key, "get_storage_master_key", lambda: None)
    with pytest.raises(RuntimeError, match="unlocked"):
        list(index.build_index(database, 1))
    assert not inspect(database).has_table("history_filter")


def test_payload_binding_and_repair(database):
    _add(database)
    _add(database, 2)
    list(index.build_index(database, 1))
    a, b = _rows(database)
    key = index._key()
    assert open_filter(a.payload, key, 2, 1, a.generation, VERSION) is None
    assert open_filter(a.payload, key, 1, 2, a.generation, VERSION) is None
    assert open_filter(a.payload, key, 1, 1, b.generation, VERSION) is None
    assert open_filter(a.payload, key, 1, 1, a.generation, VERSION + 1) is None
    assert open_filter(a.payload, None, 1, 1, a.generation, VERSION) is None
    assert open_filter(b"plaintext", key, 1, 1, a.generation, VERSION) is None
    with database.begin() as conn:
        conn.exec_driver_sql(
            "UPDATE history_filter SET payload = ? WHERE chat_id = 1", (b.payload,)
        )
        conn.exec_driver_sql("UPDATE history_filter SET version = 0 WHERE chat_id = 2")
    assert all(_read(r) is None for r in _rows(database))
    assert next(index.build_index(database, 1)).built == 2
    assert all(_read(r) for r in _rows(database))


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE chat_session SET chat_history = '[]'",
        "UPDATE chat_session SET user_id = 2",
        "UPDATE chat_session SET memory_enabled = 0",
        "UPDATE chat_session SET local_only_taint = 1",
        "UPDATE chat_session SET memory_mode = 'private'",
        "UPDATE chat_session SET folder_id = NULL",
        "UPDATE memory_folder SET user_id = 2 WHERE folder_id = 1",
        "DELETE FROM chat_session",
        "INSERT OR REPLACE INTO chat_session SELECT * FROM chat_session",
    ],
)
def test_changes_invalidate_transactionally(database, statement):
    _add(database, folder_id=1)
    list(index.build_index(database, 1))
    with database.connect() as conn:
        conn.exec_driver_sql(statement)
        assert not conn.exec_driver_sql("SELECT 1 FROM history_filter").first()
        conn.rollback()
    assert _read(_rows(database)[0])
    with database.begin() as conn:
        conn.exec_driver_sql(statement)
    assert not _rows(database)


def test_stale_worker_cannot_republish_after_replacement(database, monkeypatch):
    _add(database)

    def replace(history):
        with database.begin() as conn:
            conn.exec_driver_sql("DELETE FROM chat_session")
        _add(database, message="New ticket")
        return build_filter(history)

    monkeypatch.setattr(index, "build_filter", replace)
    assert next(index.build_index(database, 1)).deferred == 1
    assert not _rows(database)
    monkeypatch.setattr(index, "build_filter", build_filter)
    assert next(index.build_index(database, 1)).built == 1
    bits = _read(_rows(database)[0])
    assert bits and may_match(bits, "ticket") and not may_match(bits, "maple")


def test_cancel_and_resume(database, monkeypatch):
    monkeypatch.setattr(index, "_BATCH", 1)
    _add(database)
    _add(database, 2)
    cancel = Event()
    worker = index.build_index(database, 1, cancel=cancel)
    first = next(worker)
    cancel.set()
    with pytest.raises(CancelledError):
        next(worker)
    assert len(_rows(database)) == 1
    assert list(index.build_index(database, 1, after=first.cursor)) == [
        index.Progress(cursor=2, built=1)
    ]
    assert len(_rows(database)) == 2


def test_key_rotation_and_recovery(database, monkeypatch):
    _add(database)
    list(index.build_index(database, 1))
    original = _rows(database)[0]
    rotated = secrets.token_bytes(32)
    monkeypatch.setattr(storage_key, "get_storage_master_key", lambda: rotated)
    assert _read(original) is None
    # Source still uses the old key. Never derive an empty filter from a locked chat.
    assert next(index.build_index(database, 1)).deferred == 1
    assert _rows(database)[0].payload is None
    with database.begin() as conn:
        conn.execute(
            ChatSession.__table__.update().values(
                chat_history=json.dumps([{"user": "Rotated source"}])
            )
        )
    assert next(index.build_index(database, 1)).built == 1
    assert _read(_rows(database)[0]) is not None


def test_lock_during_backfill_prevents_publication(database, monkeypatch):
    _add(database)

    def lock(history):
        monkeypatch.setattr(storage_key, "get_storage_master_key", lambda: None)
        return build_filter(history)

    monkeypatch.setattr(index, "build_filter", lock)
    with pytest.raises(RuntimeError, match="unlocked"):
        list(index.build_index(database, 1))
    assert _rows(database)[0].payload is None
    index.clear_index(database)
    assert not inspect(database).has_table("history_filter")


def test_missing_trigger_rebuilds_cache_and_unreadable_rows_stay_unknown(database):
    _add(database)
    _add(database, 2)
    list(index.build_index(database, 1))
    with database.begin() as conn:
        conn.exec_driver_sql("DROP TRIGGER history_filter_chat_update")
        conn.exec_driver_sql(
            "UPDATE chat_session SET chat_history = 'invalid' WHERE chat_session_id = 1"
        )
    result = next(index.build_index(database, 1))
    assert result.built == 1 and result.deferred == 1
    broken, healthy = _rows(database)
    assert _read(broken) is None and _read(healthy)
    with database.begin() as conn:
        conn.exec_driver_sql("UPDATE chat_session SET memory_enabled = 0")
    assert not _rows(database)


def test_interrupted_reservation_is_retryable(database, monkeypatch):
    _add(database)
    cancel = Event()

    def interrupt(history):
        cancel.set()
        return build_filter(history)

    with monkeypatch.context() as patch:
        patch.setattr(index, "build_filter", interrupt)
        with pytest.raises(CancelledError):
            list(index.build_index(database, 1, cancel=cancel))
    assert _rows(database)[0].payload is None
    assert next(index.build_index(database, 1)).built == 1
    assert _read(_rows(database)[0])


def test_cli_rejects_missing_database(tmp_path, capsys):
    assert cli.main(["history-index", "build", "--data-dir", str(tmp_path)]) == 2
    assert "existing local Geist database" in capsys.readouterr().err
    assert not (tmp_path / "geist.sqlite3").exists()


def test_unknown_table_is_never_overwritten(database):
    with database.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE history_filter (other TEXT)")
    with pytest.raises(RuntimeError, match="Unrecognized"):
        list(index.build_index(database, 1))
    with pytest.raises(RuntimeError, match="Unrecognized"):
        index.clear_index(database)
    assert inspect(database).has_table("history_filter")


def test_revoked_during_backfill_cannot_publish(database, monkeypatch):
    _add(database)

    def revoke(history):
        with database.begin() as conn:
            conn.exec_driver_sql("UPDATE chat_session SET local_only_taint = 1")
        return build_filter(history)

    monkeypatch.setattr(index, "build_filter", revoke)
    assert next(index.build_index(database, 1)).deferred == 1
    assert not _rows(database)
    assert not list(index.build_index(database, 1))


def test_cli_does_not_print_or_publish_malformed_history(database, tmp_path, capsys):
    _add(database)
    with database.begin() as conn:
        conn.exec_driver_sql("UPDATE chat_session SET chat_history = 'malformed marker'")
    assert cli.main(["history-index", "build", "--data-dir", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"built": 0, "current": 0, "deferred": 1}
    assert "marker" not in captured.err
    assert _rows(database)[0].payload is None
