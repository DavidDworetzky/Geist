import datetime
import importlib.util
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Column, Integer, MetaData, String, Table, create_engine, text
from sqlalchemy.exc import DatabaseError, IntegrityError
from sqlalchemy.orm import sessionmaker

import app.models.database  # noqa: F401
from app.models.database import database as db_module
from app.models.database.database import Base, Session, configure_database
from app.models.database.database_config import DatabaseConfig
from app.models.database.geist_user import GeistUser
from app.models.database.memory_event import (
    _TRIGGERS_BY_TABLE,
    MemoryEvent,
    MemoryEventKey,
    MemoryEventPayload,
)


def _alembic_config() -> Config:
    config = Config()
    config.set_main_option("script_location", str(Path(__file__).resolve().parents[2] / "migrations"))
    return config


def _build_sqlite_engine(tmp_path: Path, mode: str):
    database_url = f"sqlite:///{tmp_path / f'append_only_{mode}.sqlite3'}"
    if mode == "metadata":
        engine = create_engine(database_url)
        Base.metadata.create_all(engine)
        return engine

    metadata = MetaData()
    Table("geist_user", metadata, Column("user_id", Integer, primary_key=True, autoincrement=True), Column("workspace_key", String))
    setup_engine = create_engine(database_url)
    metadata.create_all(setup_engine)
    setup_engine.dispose()

    original_config = db_module.DATABASE_CONFIG
    configured_engine = configure_database(DatabaseConfig(provider="sqlite", database_url=database_url))
    try:
        config = _alembic_config()
        command.stamp(config, "d2e5f8a1b4c7")
        command.upgrade(config, "head")
    finally:
        Session.remove()
        configured_engine.dispose()
        configure_database(original_config)
    return create_engine(database_url)


def _seed_event_rows(conn, *, user_id: int, event_id: str) -> tuple[int, int]:
    now = datetime.datetime(2026, 12, 2, 12, 0, 0)
    conn.execute(text("INSERT INTO geist_user (user_id, workspace_key) VALUES (:uid, :ws)"), {"uid": user_id, "ws": f"ws-{user_id}"})
    seq = conn.execute(
        text(
            "INSERT INTO memory_event ("
            "event_id, user_id, user_seq, event_type, schema_version, occurred_at, recorded_at, "
            "occurred_at_precision, scope, actor_type, source, trust, privacy_class, "
            "payload_hash, hash_alg, prev_hash, event_hash"
            ") VALUES ("
            ":event_id, :uid, 1, 'chat.turn.recorded', 1, :now, :now, 'exact', 'thread', "
            "'user', 'chat', 'user', 'public', :ph, :hash_alg, :prev, :eh"
            ") RETURNING seq"
        ),
        {
            "event_id": event_id, "uid": user_id, "now": now,
            "ph": "a" * 64, "hash_alg": "sha256:v1", "prev": "0" * 64, "eh": "b" * 64,
        },
    ).scalar_one()
    dek_id = conn.execute(
        text("INSERT INTO memory_event_key (user_id, subject, wrapped_dek, created_at) VALUES (:uid, :subject, :wrapped_dek, :now) RETURNING dek_id"),
        {"uid": user_id, "subject": "thread:1", "wrapped_dek": "enc:v1:stub", "now": now},
    ).scalar_one()
    conn.execute(
        text("INSERT INTO memory_event_payload (seq, dek_id, content_type, payload, payload_size) VALUES (:seq, :dek_id, 'application/json', :payload, 11)"),
        {"seq": seq, "dek_id": dek_id, "payload": '{"ok":true}'},
    )
    conn.execute(
        text("INSERT INTO memory_event_head (user_id, last_user_seq, last_event_hash, updated_at) VALUES (:uid, 1, :eh, :now)"),
        {"uid": user_id, "eh": "b" * 64, "now": now},
    )
    conn.execute(
        text("INSERT INTO memory_projection_checkpoint (projector, user_id, projector_version, last_user_seq, updated_at, status) VALUES ('facts', :uid, 1, 1, :now, 'idle')"),
        {"uid": user_id, "now": now},
    )
    return int(seq), int(dek_id)


def _expect_blocked(conn, sql: str, params: dict, match: str) -> None:
    with pytest.raises((DatabaseError, IntegrityError), match=match), conn.begin_nested():
        conn.execute(text(sql), params)


def _assert_raw_sql_guards(conn, *, user_id: int, seq: int, dek_id: int) -> None:
    now = datetime.datetime(2026, 12, 2, 13, 0, 0)
    later = datetime.datetime(2026, 12, 2, 14, 0, 0)

    _expect_blocked(conn, "UPDATE memory_event SET event_type = 'tampered' WHERE seq = :seq", {"seq": seq}, "append-only")
    _expect_blocked(conn, "DELETE FROM memory_event WHERE seq = :seq", {"seq": seq}, "append-only")

    _expect_blocked(conn, "DELETE FROM memory_event_payload WHERE seq = :seq", {"seq": seq}, "cannot be deleted")
    _expect_blocked(conn, "UPDATE memory_event_payload SET payload = :payload WHERE seq = :seq", {"payload": '{"tampered":1}', "seq": seq}, "one-way purge")
    _expect_blocked(conn, "UPDATE memory_event_payload SET payload = NULL, purged_at = :now, payload_size = 0 WHERE seq = :seq", {"now": now, "seq": seq}, "one-way purge")
    with conn.begin_nested():
        conn.execute(text("UPDATE memory_event_payload SET payload = NULL, purged_at = :now WHERE seq = :seq"), {"now": now, "seq": seq})
    _expect_blocked(conn, "UPDATE memory_event_payload SET purged_at = :later WHERE seq = :seq", {"later": later, "seq": seq}, "one-way purge")

    _expect_blocked(conn, "DELETE FROM memory_event_key WHERE dek_id = :dek_id", {"dek_id": dek_id}, "cannot be deleted")
    _expect_blocked(conn, "UPDATE memory_event_key SET wrapped_dek = 'tampered' WHERE dek_id = :dek_id", {"dek_id": dek_id}, "one-way key shred")
    with conn.begin_nested():
        conn.execute(text("UPDATE memory_event_key SET wrapped_dek = NULL, destroyed_at = :now WHERE dek_id = :dek_id"), {"now": now, "dek_id": dek_id})
    _expect_blocked(conn, "UPDATE memory_event_key SET destroyed_at = :later WHERE dek_id = :dek_id", {"later": later, "dek_id": dek_id}, "one-way key shred")

    with conn.begin_nested():
        conn.execute(text("UPDATE memory_event_head SET last_user_seq = 2 WHERE user_id = :uid"), {"uid": user_id})
        conn.execute(text("UPDATE memory_projection_checkpoint SET last_user_seq = 2, status = 'running' WHERE projector = 'facts' AND user_id = :uid"), {"uid": user_id})


@pytest.mark.parametrize("mode", ["migration", "metadata"])
def test_sqlite_triggers_block_raw_update_and_delete(tmp_path, mode):
    engine = _build_sqlite_engine(tmp_path, mode)
    try:
        with engine.begin() as conn:
            seq, dek_id = _seed_event_rows(conn, user_id=101, event_id=f"01JEV0000000000000000000{mode[:2]}")
            _assert_raw_sql_guards(conn, user_id=101, seq=seq, dek_id=dek_id)
    finally:
        engine.dispose()


def test_orm_append_only_guards_fail_fast(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'orm_guards.sqlite3'}")
    Base.metadata.create_all(engine)
    local_session = sessionmaker(bind=engine)
    now = datetime.datetime(2026, 12, 2, 12, 0, 0)

    try:
        with local_session() as db:
            db.add(GeistUser(user_id=1, workspace_key="ws-orm"))
            ev = MemoryEvent(
                event_id="01JEV000000000000000000099", user_id=1, user_seq=1,
                event_type="chat.turn.recorded", schema_version=1, occurred_at=now, recorded_at=now,
                scope="thread", actor_type="user", source="chat", trust="user", privacy_class="public",
                payload_hash="a" * 64, hash_alg="sha256:v1", prev_hash="0" * 64, event_hash="b" * 64,
            )
            dek = MemoryEventKey(user_id=1, subject="thread:1", wrapped_dek="enc:v1:stub", created_at=now)
            db.add_all([ev, dek])
            db.flush()
            db.add(MemoryEventPayload(seq=ev.seq, dek_id=dek.dek_id, payload='{"ok":true}', payload_size=11))
            db.commit()

            ev.event_type = "tampered"
            with pytest.raises(ValueError, match="append-only"):
                db.flush()
            db.rollback()

            db.delete(db.get(MemoryEvent, ev.seq))
            with pytest.raises(ValueError, match="append-only"):
                db.flush()
            db.rollback()

            p = db.get(MemoryEventPayload, ev.seq)
            p.payload = '{"tampered":true}'
            with pytest.raises(ValueError, match="one-way purge"):
                db.flush()
            db.rollback()

            p = db.get(MemoryEventPayload, ev.seq)
            p.payload = None
            p.purged_at = now
            db.commit()

            k = db.get(MemoryEventKey, dek.dek_id)
            k.wrapped_dek = None
            k.destroyed_at = now
            db.commit()
    finally:
        engine.dispose()


def test_metadata_and_migration_trigger_ddl_stay_in_sync(tmp_path):
    migration_path = (
        Path(__file__).resolve().parents[2]
        / "migrations"
        / "versions"
        / "e3f6a9b2c5d8_add_memory_event_log.py"
    )
    spec = importlib.util.spec_from_file_location("e3f6a9b2c5d8_add_memory_event_log", migration_path)
    assert spec is not None and spec.loader is not None
    migration_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration_module)

    model_pg_ddl = tuple(
        dict.fromkeys(
            statement
            for table_name in ("memory_event", "memory_event_payload", "memory_event_key")
            for statement in _TRIGGERS_BY_TABLE[table_name]["postgresql"]
        )
    )
    assert model_pg_ddl == migration_module._PG_CREATE_TRIGGERS

    metadata_engine = _build_sqlite_engine(tmp_path, "metadata")
    migration_engine = _build_sqlite_engine(tmp_path, "migration")
    query = text(
        "SELECT name, tbl_name, sql FROM sqlite_master "
        "WHERE type = 'trigger' AND name LIKE 'trg_memory_event%' ORDER BY name"
    )
    try:
        with metadata_engine.connect() as conn:
            metadata_triggers = conn.execute(query).fetchall()
        with migration_engine.connect() as conn:
            migration_triggers = conn.execute(query).fetchall()
        assert len(metadata_triggers) == 6
        assert metadata_triggers == migration_triggers
    finally:
        metadata_engine.dispose()
        migration_engine.dispose()


def test_postgresql_triggers_block_update_delete_and_truncate():
    if db_module.DATABASE_PROVIDER != "postgresql":
        pytest.skip("PostgreSQL trigger check runs on postgres backend")
    with db_module.Engine.connect() as conn:
        outer = conn.begin()
        try:
            seq, dek_id = _seed_event_rows(conn, user_id=990011, event_id="01JEV00000000000000000PG01")
            _assert_raw_sql_guards(conn, user_id=990011, seq=seq, dek_id=dek_id)
            _expect_blocked(conn, "TRUNCATE TABLE memory_event CASCADE", {}, "memory_event is append-only")
            _expect_blocked(conn, "TRUNCATE TABLE memory_event_payload", {}, "memory_event_payload is append-only")
            _expect_blocked(conn, "TRUNCATE TABLE memory_event_key CASCADE", {}, "memory_event_key is append-only")
        finally:
            outer.rollback()
