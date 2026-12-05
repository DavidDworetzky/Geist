import datetime
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import (
    Column,
    DateTime,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    inspect,
    text,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

import app.models.database  # noqa: F401
from app.models.database import database as db_module
from app.models.database.chat_session import ChatSession
from app.models.database.database import Base, Session, configure_database
from app.models.database.database_config import DatabaseConfig
from app.models.database.geist_user import GeistUser
from app.models.database.memory_event import (
    MEMORY_EVENT_TABLE_NAMES,
    MemoryEvent,
    MemoryEventHead,
    MemoryEventKey,
    MemoryEventPayload,
    MemoryProjectionCheckpoint,
)


EXPECTED_EVENT_COLUMNS = {
    "seq", "event_id", "user_id", "user_seq", "event_type", "schema_version",
    "occurred_at", "recorded_at", "occurred_at_precision", "scope",
    "chat_session_id", "folder_id", "turn_index", "run_id", "actor_type",
    "actor_id", "source", "trust", "privacy_class", "correlation_id",
    "causation_id", "idempotency_key", "payload_hash", "hash_alg",
    "prev_hash", "event_hash",
}
EXPECTED_EVENT_INDEXES = {
    "ix_memory_event_user_type_seq", "ix_memory_event_user_chat_seq",
    "ix_memory_event_user_folder_seq", "ix_memory_event_run_id", "ix_memory_event_correlation_id",
}
EXPECTED_SQLITE_TRIGGERS = {
    "trg_memory_event_no_update", "trg_memory_event_no_delete",
    "trg_memory_event_payload_no_delete", "trg_memory_event_payload_purge_only_update",
    "trg_memory_event_key_no_delete", "trg_memory_event_key_shred_only_update",
}


def _alembic_config() -> Config:
    config = Config()
    config.set_main_option("script_location", str(Path(__file__).resolve().parents[2] / "migrations"))
    return config


def _create_base_tables(database_url: str) -> None:
    metadata = MetaData()
    Table("geist_user", metadata, Column("user_id", Integer, primary_key=True, autoincrement=True), Column("workspace_key", String))
    Table("chat_session", metadata, Column("chat_session_id", Integer, primary_key=True, autoincrement=True), Column("user_id", Integer), Column("update_date", DateTime))
    engine = create_engine(database_url)
    metadata.create_all(engine)
    engine.dispose()


def _sample_event(**overrides) -> MemoryEvent:
    now = datetime.datetime(2026, 12, 2, 12, 0, 0)
    values = {
        "event_id": "01JEV000000000000000000001", "user_id": 1, "user_seq": 1,
        "event_type": "chat.turn.recorded", "schema_version": 1,
        "occurred_at": now, "recorded_at": now, "occurred_at_precision": "exact",
        "scope": "thread", "chat_session_id": 10, "folder_id": None, "turn_index": 0,
        "run_id": "run-1", "actor_type": "user", "actor_id": "user-1", "source": "chat",
        "trust": "user", "privacy_class": "public", "correlation_id": "run-1",
        "causation_id": None, "idempotency_key": None, "payload_hash": "a" * 64,
        "hash_alg": "sha256:v1", "prev_hash": "0" * 64, "event_hash": "b" * 64,
    }
    values.update(overrides)
    return MemoryEvent(**values)


def test_memory_event_models_registered_in_metadata():
    assert MEMORY_EVENT_TABLE_NAMES.issubset(Base.metadata.tables.keys())


def test_memory_event_migration_upgrade_and_downgrade(tmp_path):
    original_config = db_module.DATABASE_CONFIG
    database_url = f"sqlite:///{tmp_path / 'event_log_migration.sqlite3'}"
    _create_base_tables(database_url)
    configured_engine = configure_database(DatabaseConfig(provider="sqlite", database_url=database_url))
    config = _alembic_config()

    try:
        command.stamp(config, "d2e5f8a1b4c7")
        command.upgrade(config, "head")

        engine = create_engine(database_url)
        inspector = inspect(engine)
        assert MEMORY_EVENT_TABLE_NAMES.issubset(inspector.get_table_names())
        assert EXPECTED_EVENT_COLUMNS.issubset({c["name"] for c in inspector.get_columns("memory_event")})
        assert EXPECTED_EVENT_INDEXES.issubset({i["name"] for i in inspector.get_indexes("memory_event")})
        unique_cols = {
            tuple(uc["column_names"]) for uc in inspector.get_unique_constraints("memory_event")
        }
        assert {
            ("event_id",),
            ("user_id", "user_seq"),
            ("user_id", "idempotency_key"),
        }.issubset(unique_cols)
        key_indexes = {idx["name"]: idx for idx in inspector.get_indexes("memory_event_key")}
        active_dek_idx = key_indexes["uq_memory_event_key_active_subject"]
        assert bool(active_dek_idx["unique"]) is True
        assert active_dek_idx["column_names"] == ["user_id", "subject"]
        fks = inspector.get_foreign_keys("memory_event")
        assert [fk["referred_table"] for fk in fks] == ["geist_user"]
        assert fks[0].get("options", {}).get("ondelete") != "CASCADE"

        with engine.connect() as conn:
            table_sql = conn.execute(
                text("SELECT sql FROM sqlite_master WHERE type='table' AND name='memory_event'")
            ).scalar_one()
            assert "AUTOINCREMENT" in table_sql.upper()
            active_dek_sql = conn.execute(
                text(
                    "SELECT sql FROM sqlite_master "
                    "WHERE type='index' AND name='uq_memory_event_key_active_subject'"
                )
            ).scalar_one()
            assert "WHERE destroyed_at IS NULL" in active_dek_sql
            triggers = {r[0] for r in conn.execute(text("SELECT name FROM sqlite_master WHERE type='trigger'"))}
            assert EXPECTED_SQLITE_TRIGGERS.issubset(triggers)
        engine.dispose()

        command.downgrade(config, "d2e5f8a1b4c7")
        engine = create_engine(database_url)
        assert MEMORY_EVENT_TABLE_NAMES.isdisjoint(inspect(engine).get_table_names())
        with engine.connect() as conn:
            remaining = {r[0] for r in conn.execute(text("SELECT name FROM sqlite_master WHERE type='trigger'"))}
            assert EXPECTED_SQLITE_TRIGGERS.isdisjoint(remaining)
        engine.dispose()
    finally:
        Session.remove()
        configured_engine.dispose()
        configure_database(original_config)


@pytest.mark.parametrize("mode", ["metadata", "migration"])
def test_memory_event_constraints_and_companion_tables(tmp_path, mode):
    database_url = f"sqlite:///{tmp_path / f'constraints_{mode}.sqlite3'}"
    if mode == "metadata":
        engine = create_engine(database_url)
        Base.metadata.create_all(engine)
    else:
        setup_engine = create_engine(database_url)
        non_event_tables = [
            table for table in Base.metadata.sorted_tables if table.name not in MEMORY_EVENT_TABLE_NAMES
        ]
        Base.metadata.create_all(setup_engine, tables=non_event_tables)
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
        engine = create_engine(database_url)

    local_session = sessionmaker(bind=engine)
    now = datetime.datetime(2026, 12, 2, 12, 0, 0)

    try:
        with local_session() as db:
            db.add_all([GeistUser(user_id=1, workspace_key="ws-1"), GeistUser(user_id=2, workspace_key="ws-2")])
            chat = ChatSession(chat_session_id=10, user_id=1, chat_history="[]", create_date=now, update_date=now)
            db.add(chat)
            db.commit()

            # Multiple NULL idempotency_key rows for the same user do not collide.
            ev1 = _sample_event(event_id="01JEV000000000000000000001", user_id=1, user_seq=1)
            ev2 = _sample_event(event_id="01JEV000000000000000000002", user_id=1, user_seq=2)
            ev3 = _sample_event(event_id="01JEV000000000000000000003", user_id=2, user_seq=1, idempotency_key="turn:1")
            db.add_all([ev1, ev2, ev3])
            db.flush()

            dek = MemoryEventKey(user_id=1, subject="thread:10", wrapped_dek="enc:v1:stub", created_at=now)
            db.add(dek)
            db.flush()
            db.add(MemoryEventPayload(seq=ev1.seq, dek_id=dek.dek_id, payload='{"synthetic":true}', payload_size=18))
            db.add(MemoryEventHead(user_id=1, last_user_seq=2, last_event_hash="b" * 64, updated_at=now))
            db.add(MemoryProjectionCheckpoint(projector="facts", user_id=1, projector_version=1, last_user_seq=2, updated_at=now, status="idle"))
            db.commit()

            # Deleting a chat session must not cascade-delete events referencing it.
            db.delete(chat)
            db.commit()
            assert db.query(MemoryEvent).filter_by(chat_session_id=10).count() == 3

            for bad_event in (
                _sample_event(event_id="01JEV000000000000000000004", user_id=1, user_seq=1),
                _sample_event(event_id="01JEV000000000000000000001", user_id=1, user_seq=3),
                _sample_event(event_id="01JEV000000000000000000005", user_id=2, user_seq=2, idempotency_key="turn:1"),
            ):
                with pytest.raises(IntegrityError):
                    db.add(bad_event)
                    db.commit()
                db.rollback()

            # Only one active DEK allowed per (user_id, subject); shredding allows a replacement.
            with pytest.raises(IntegrityError):
                db.add(MemoryEventKey(user_id=1, subject="thread:10", wrapped_dek="enc:v1:dup", created_at=now))
                db.commit()
            db.rollback()

            existing_dek = db.query(MemoryEventKey).filter_by(user_id=1, subject="thread:10").one()
            existing_dek.wrapped_dek = None
            existing_dek.destroyed_at = now
            db.commit()

            replacement = MemoryEventKey(user_id=1, subject="thread:10", wrapped_dek="enc:v1:new", created_at=now)
            db.add(replacement)
            db.commit()
            assert replacement.dek_id != existing_dek.dek_id
    finally:
        engine.dispose()
