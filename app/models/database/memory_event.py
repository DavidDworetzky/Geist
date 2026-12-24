import datetime

from sqlalchemy import (
    BigInteger,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    event,
    inspect,
    text,
)
from sqlalchemy.engine import Connection

from app.models.database.database import Base


EVENT_SEQ_TYPE = BigInteger().with_variant(Integer, "sqlite")
MEMORY_EVENT_TABLE_NAMES = frozenset({
    "memory_event", "memory_event_key", "memory_event_payload",
    "memory_event_head", "memory_projection_checkpoint",
})


class MemoryEvent(Base):
    """Append-only memory event envelope ordered per user by ``user_seq``."""

    __tablename__ = "memory_event"

    seq = Column(EVENT_SEQ_TYPE, primary_key=True, autoincrement=True)
    event_id = Column(String(26), nullable=False)
    user_id = Column(Integer, ForeignKey("geist_user.user_id"), nullable=False)
    user_seq = Column(BigInteger, nullable=False)
    event_type = Column(String(64), nullable=False)
    schema_version = Column(Integer, nullable=False, default=1)
    occurred_at = Column(DateTime, nullable=False, default=datetime.datetime.utcnow)
    recorded_at = Column(DateTime, nullable=False, default=datetime.datetime.utcnow)
    occurred_at_precision = Column(String(8), nullable=False, default="exact", server_default="exact")
    scope = Column(String(20), nullable=False)
    chat_session_id = Column(Integer, nullable=True)
    folder_id = Column(Integer, nullable=True)
    turn_index = Column(Integer, nullable=True)
    run_id = Column(String(64), nullable=True)
    actor_type = Column(String(16), nullable=False)
    actor_id = Column(String(128), nullable=True)
    source = Column(String(24), nullable=False)
    trust = Column(String(16), nullable=False)
    privacy_class = Column(String(16), nullable=False)
    correlation_id = Column(String(64), nullable=True)
    causation_id = Column(String(26), nullable=True)
    idempotency_key = Column(String(160), nullable=True)
    payload_hash = Column(String(64), nullable=False)
    hash_alg = Column(String(24), nullable=False)
    prev_hash = Column(String(64), nullable=False)
    event_hash = Column(String(64), nullable=False)

    __table_args__ = (
        UniqueConstraint("event_id", name="uq_memory_event_event_id"),
        UniqueConstraint("user_id", "user_seq", name="uq_memory_event_user_seq"),
        UniqueConstraint("user_id", "idempotency_key", name="uq_memory_event_user_idempotency"),
        Index("ix_memory_event_user_type_seq", "user_id", "event_type", "user_seq"),
        Index("ix_memory_event_user_chat_seq", "user_id", "chat_session_id", "user_seq"),
        Index("ix_memory_event_user_folder_seq", "user_id", "folder_id", "user_seq"),
        Index("ix_memory_event_run_id", "run_id"),
        Index("ix_memory_event_correlation_id", "correlation_id"),
        {"sqlite_autoincrement": True},
    )


class MemoryEventKey(Base):
    """Per-subject data encryption key metadata supporting crypto-shredding."""

    __tablename__ = "memory_event_key"

    dek_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("geist_user.user_id"), nullable=False)
    subject = Column(String(128), nullable=False)
    wrapped_dek = Column(Text, nullable=True)
    created_at = Column(DateTime, nullable=False, default=datetime.datetime.utcnow)
    destroyed_at = Column(DateTime, nullable=True)

    __table_args__ = (
        Index("ix_memory_event_key_user_subject", "user_id", "subject"),
        Index(
            "uq_memory_event_key_active_subject", "user_id", "subject", unique=True,
            sqlite_where=text("destroyed_at IS NULL"), postgresql_where=text("destroyed_at IS NULL"),
        ),
    )


class MemoryEventPayload(Base):
    """Encrypted or plaintext payload stored separately from the immutable envelope."""

    __tablename__ = "memory_event_payload"

    seq = Column(EVENT_SEQ_TYPE, ForeignKey("memory_event.seq"), primary_key=True, autoincrement=False)
    dek_id = Column(Integer, ForeignKey("memory_event_key.dek_id"), nullable=True, index=True)
    content_type = Column(String(64), nullable=False, default="application/json", server_default="application/json")
    payload = Column(Text, nullable=True)
    payload_size = Column(Integer, nullable=False)
    purged_at = Column(DateTime, nullable=True)


class MemoryEventHead(Base):
    """Per-user mutable chain head serializing gapless ``user_seq`` assignment."""

    __tablename__ = "memory_event_head"

    user_id = Column(Integer, ForeignKey("geist_user.user_id"), primary_key=True, autoincrement=False)
    last_user_seq = Column(BigInteger, nullable=False, default=0)
    last_event_hash = Column(String(64), nullable=False)
    updated_at = Column(DateTime, nullable=False, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)


class MemoryProjectionCheckpoint(Base):
    """Per-projector replay checkpoint cursor for derived memory views."""

    __tablename__ = "memory_projection_checkpoint"

    projector = Column(String(64), primary_key=True)
    user_id = Column(Integer, ForeignKey("geist_user.user_id"), primary_key=True)
    projector_version = Column(Integer, nullable=False, default=1)
    last_user_seq = Column(BigInteger, nullable=False, default=0)
    updated_at = Column(DateTime, nullable=False, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)
    status = Column(String(24), nullable=False, default="idle")


_PG_BLOCK_MUTATION_FN = (
    "CREATE OR REPLACE FUNCTION memory_event_block_mutation() RETURNS trigger AS $$ "
    "BEGIN RAISE EXCEPTION USING MESSAGE = TG_TABLE_NAME || ' is append-only'; END; $$ LANGUAGE plpgsql"
)

_TRIGGERS_BY_TABLE: dict[str, dict[str, tuple[str, ...]]] = {
    "memory_event": {
        "sqlite": (
            "CREATE TRIGGER IF NOT EXISTS trg_memory_event_no_update BEFORE UPDATE ON memory_event "
            "BEGIN SELECT RAISE(ABORT, 'memory_event is append-only'); END",
            "CREATE TRIGGER IF NOT EXISTS trg_memory_event_no_delete BEFORE DELETE ON memory_event "
            "BEGIN SELECT RAISE(ABORT, 'memory_event is append-only'); END",
        ),
        "postgresql": (
            _PG_BLOCK_MUTATION_FN,
            "DROP TRIGGER IF EXISTS trg_memory_event_no_update_or_delete ON memory_event",
            "CREATE TRIGGER trg_memory_event_no_update_or_delete BEFORE UPDATE OR DELETE ON memory_event "
            "FOR EACH ROW EXECUTE FUNCTION memory_event_block_mutation()",
            "DROP TRIGGER IF EXISTS trg_memory_event_no_truncate ON memory_event",
            "CREATE TRIGGER trg_memory_event_no_truncate BEFORE TRUNCATE ON memory_event "
            "FOR EACH STATEMENT EXECUTE FUNCTION memory_event_block_mutation()",
            "REVOKE UPDATE, DELETE, TRUNCATE ON memory_event FROM PUBLIC",
        ),
    },
    "memory_event_payload": {
        "sqlite": (
            "CREATE TRIGGER IF NOT EXISTS trg_memory_event_payload_no_delete BEFORE DELETE ON memory_event_payload "
            "BEGIN SELECT RAISE(ABORT, 'memory_event_payload rows cannot be deleted'); END",
            "CREATE TRIGGER IF NOT EXISTS trg_memory_event_payload_purge_only_update BEFORE UPDATE ON memory_event_payload "
            "WHEN NOT (OLD.purged_at IS NULL AND NEW.payload IS NULL AND NEW.purged_at IS NOT NULL "
            "AND NEW.seq = OLD.seq AND NEW.dek_id IS OLD.dek_id AND NEW.content_type IS OLD.content_type "
            "AND NEW.payload_size IS OLD.payload_size) "
            "BEGIN SELECT RAISE(ABORT, 'memory_event_payload only allows one-way purge updates'); END",
        ),
        "postgresql": (
            _PG_BLOCK_MUTATION_FN,
            "CREATE OR REPLACE FUNCTION memory_event_payload_guard_mutation() RETURNS trigger AS $$ BEGIN "
            "IF TG_OP = 'DELETE' THEN RAISE EXCEPTION 'memory_event_payload rows cannot be deleted'; END IF; "
            "IF NOT (OLD.purged_at IS NULL AND NEW.payload IS NULL AND NEW.purged_at IS NOT NULL "
            "AND NEW.seq = OLD.seq AND NEW.dek_id IS NOT DISTINCT FROM OLD.dek_id "
            "AND NEW.content_type IS NOT DISTINCT FROM OLD.content_type "
            "AND NEW.payload_size IS NOT DISTINCT FROM OLD.payload_size) THEN "
            "RAISE EXCEPTION 'memory_event_payload only allows one-way purge updates'; END IF; "
            "RETURN NEW; END; $$ LANGUAGE plpgsql",
            "DROP TRIGGER IF EXISTS trg_memory_event_payload_guard ON memory_event_payload",
            "CREATE TRIGGER trg_memory_event_payload_guard BEFORE UPDATE OR DELETE ON memory_event_payload "
            "FOR EACH ROW EXECUTE FUNCTION memory_event_payload_guard_mutation()",
            "DROP TRIGGER IF EXISTS trg_memory_event_payload_no_truncate ON memory_event_payload",
            "CREATE TRIGGER trg_memory_event_payload_no_truncate BEFORE TRUNCATE ON memory_event_payload "
            "FOR EACH STATEMENT EXECUTE FUNCTION memory_event_block_mutation()",
        ),
    },
    "memory_event_key": {
        "sqlite": (
            "CREATE TRIGGER IF NOT EXISTS trg_memory_event_key_no_delete BEFORE DELETE ON memory_event_key "
            "BEGIN SELECT RAISE(ABORT, 'memory_event_key rows cannot be deleted'); END",
            "CREATE TRIGGER IF NOT EXISTS trg_memory_event_key_shred_only_update BEFORE UPDATE ON memory_event_key "
            "WHEN NOT (OLD.destroyed_at IS NULL AND NEW.wrapped_dek IS NULL AND NEW.destroyed_at IS NOT NULL "
            "AND NEW.dek_id = OLD.dek_id AND NEW.user_id = OLD.user_id AND NEW.subject = OLD.subject "
            "AND NEW.created_at IS OLD.created_at) "
            "BEGIN SELECT RAISE(ABORT, 'memory_event_key only allows one-way key shred updates'); END",
        ),
        "postgresql": (
            _PG_BLOCK_MUTATION_FN,
            "CREATE OR REPLACE FUNCTION memory_event_key_guard_mutation() RETURNS trigger AS $$ BEGIN "
            "IF TG_OP = 'DELETE' THEN RAISE EXCEPTION 'memory_event_key rows cannot be deleted'; END IF; "
            "IF NOT (OLD.destroyed_at IS NULL AND NEW.wrapped_dek IS NULL AND NEW.destroyed_at IS NOT NULL "
            "AND NEW.dek_id = OLD.dek_id AND NEW.user_id = OLD.user_id AND NEW.subject = OLD.subject "
            "AND NEW.created_at IS NOT DISTINCT FROM OLD.created_at) THEN "
            "RAISE EXCEPTION 'memory_event_key only allows one-way key shred updates'; END IF; "
            "RETURN NEW; END; $$ LANGUAGE plpgsql",
            "DROP TRIGGER IF EXISTS trg_memory_event_key_guard ON memory_event_key",
            "CREATE TRIGGER trg_memory_event_key_guard BEFORE UPDATE OR DELETE ON memory_event_key "
            "FOR EACH ROW EXECUTE FUNCTION memory_event_key_guard_mutation()",
            "DROP TRIGGER IF EXISTS trg_memory_event_key_no_truncate ON memory_event_key",
            "CREATE TRIGGER trg_memory_event_key_no_truncate BEFORE TRUNCATE ON memory_event_key "
            "FOR EACH STATEMENT EXECUTE FUNCTION memory_event_block_mutation()",
        ),
    },
}


def _install_table_triggers(target, connection: Connection, **_kwargs) -> None:
    """Install dialect-specific append-only triggers after table creation."""
    for statement in _TRIGGERS_BY_TABLE.get(target.name, {}).get(connection.dialect.name, ()):
        connection.execute(text(statement))


for _guarded_table in (MemoryEvent.__table__, MemoryEventKey.__table__, MemoryEventPayload.__table__):
    event.listen(_guarded_table, "after_create", _install_table_triggers)


def _guard_one_way_orm_update(
    target: object, *, cleared_col: str, timestamp_col: str,
    immutable_cols: tuple[str, ...], error_message: str,
) -> None:
    """Allow an ORM update only when it transitions a single nullable field to cleared once."""
    state = inspect(target)
    ts_history = state.attrs[timestamp_col].history
    already_set = (
        ts_history.deleted[0] is not None
        if ts_history.has_changes() and ts_history.deleted
        else getattr(target, timestamp_col) is not None
    )
    immutable_changed = any(state.attrs[col].history.has_changes() for col in immutable_cols)
    if already_set or immutable_changed or getattr(target, cleared_col) is not None or getattr(target, timestamp_col) is None:
        raise ValueError(error_message)


@event.listens_for(MemoryEvent, "before_update")
@event.listens_for(MemoryEvent, "before_delete")
def _block_memory_event_orm_mutation(_mapper, _connection, _target) -> None:
    raise ValueError("memory_event is append-only")


@event.listens_for(MemoryEventPayload, "before_delete")
def _block_memory_event_payload_orm_delete(_mapper, _connection, _target) -> None:
    raise ValueError("memory_event_payload rows cannot be deleted")


@event.listens_for(MemoryEventPayload, "before_update")
def _guard_memory_event_payload_orm_update(_mapper, _connection, target: MemoryEventPayload) -> None:
    _guard_one_way_orm_update(
        target, cleared_col="payload", timestamp_col="purged_at",
        immutable_cols=("seq", "dek_id", "content_type", "payload_size"),
        error_message="memory_event_payload only allows one-way purge updates",
    )


@event.listens_for(MemoryEventKey, "before_delete")
def _block_memory_event_key_orm_delete(_mapper, _connection, _target) -> None:
    raise ValueError("memory_event_key rows cannot be deleted")


@event.listens_for(MemoryEventKey, "before_update")
def _guard_memory_event_key_orm_update(_mapper, _connection, target: MemoryEventKey) -> None:
    _guard_one_way_orm_update(
        target, cleared_col="wrapped_dek", timestamp_col="destroyed_at",
        immutable_cols=("dek_id", "user_id", "subject", "created_at"),
        error_message="memory_event_key only allows one-way key shred updates",
    )
