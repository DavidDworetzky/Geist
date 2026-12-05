"""Add immutable memory event-log tables and append-only triggers.

Revision ID: e3f6a9b2c5d8
Revises: d2e5f8a1b4c7
Create Date: 2026-12-02 23:15:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op


revision: str = "e3f6a9b2c5d8"
down_revision: str | Sequence[str] | None = "d2e5f8a1b4c7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_EVENT_SEQ_TYPE = sa.BigInteger().with_variant(sa.Integer(), "sqlite")

_SQLITE_CREATE_TRIGGERS = (
    "CREATE TRIGGER IF NOT EXISTS trg_memory_event_no_update BEFORE UPDATE ON memory_event "
    "BEGIN SELECT RAISE(ABORT, 'memory_event is append-only'); END",
    "CREATE TRIGGER IF NOT EXISTS trg_memory_event_no_delete BEFORE DELETE ON memory_event "
    "BEGIN SELECT RAISE(ABORT, 'memory_event is append-only'); END",
    "CREATE TRIGGER IF NOT EXISTS trg_memory_event_payload_no_delete BEFORE DELETE ON memory_event_payload "
    "BEGIN SELECT RAISE(ABORT, 'memory_event_payload rows cannot be deleted'); END",
    "CREATE TRIGGER IF NOT EXISTS trg_memory_event_payload_purge_only_update BEFORE UPDATE ON memory_event_payload "
    "WHEN NOT (OLD.purged_at IS NULL AND NEW.payload IS NULL AND NEW.purged_at IS NOT NULL "
    "AND NEW.seq = OLD.seq AND NEW.dek_id IS OLD.dek_id AND NEW.content_type IS OLD.content_type "
    "AND NEW.payload_size IS OLD.payload_size) "
    "BEGIN SELECT RAISE(ABORT, 'memory_event_payload only allows one-way purge updates'); END",
    "CREATE TRIGGER IF NOT EXISTS trg_memory_event_key_no_delete BEFORE DELETE ON memory_event_key "
    "BEGIN SELECT RAISE(ABORT, 'memory_event_key rows cannot be deleted'); END",
    "CREATE TRIGGER IF NOT EXISTS trg_memory_event_key_shred_only_update BEFORE UPDATE ON memory_event_key "
    "WHEN NOT (OLD.destroyed_at IS NULL AND NEW.wrapped_dek IS NULL AND NEW.destroyed_at IS NOT NULL "
    "AND NEW.dek_id = OLD.dek_id AND NEW.user_id = OLD.user_id AND NEW.subject = OLD.subject "
    "AND NEW.created_at IS OLD.created_at) "
    "BEGIN SELECT RAISE(ABORT, 'memory_event_key only allows one-way key shred updates'); END",
)

_SQLITE_DROP_TRIGGERS = (
    "DROP TRIGGER IF EXISTS trg_memory_event_key_shred_only_update",
    "DROP TRIGGER IF EXISTS trg_memory_event_key_no_delete",
    "DROP TRIGGER IF EXISTS trg_memory_event_payload_purge_only_update",
    "DROP TRIGGER IF EXISTS trg_memory_event_payload_no_delete",
    "DROP TRIGGER IF EXISTS trg_memory_event_no_delete",
    "DROP TRIGGER IF EXISTS trg_memory_event_no_update",
)

_PG_CREATE_TRIGGERS = (
    "CREATE OR REPLACE FUNCTION memory_event_block_mutation() RETURNS trigger AS $$ "
    "BEGIN RAISE EXCEPTION USING MESSAGE = TG_TABLE_NAME || ' is append-only'; END; $$ LANGUAGE plpgsql",
    "DROP TRIGGER IF EXISTS trg_memory_event_no_update_or_delete ON memory_event",
    "CREATE TRIGGER trg_memory_event_no_update_or_delete BEFORE UPDATE OR DELETE ON memory_event "
    "FOR EACH ROW EXECUTE FUNCTION memory_event_block_mutation()",
    "DROP TRIGGER IF EXISTS trg_memory_event_no_truncate ON memory_event",
    "CREATE TRIGGER trg_memory_event_no_truncate BEFORE TRUNCATE ON memory_event "
    "FOR EACH STATEMENT EXECUTE FUNCTION memory_event_block_mutation()",
    "REVOKE UPDATE, DELETE, TRUNCATE ON memory_event FROM PUBLIC",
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
)


def upgrade() -> None:
    bind = op.get_bind()
    existing_tables = set(sa.inspect(bind).get_table_names())

    if "memory_event" not in existing_tables:
        op.create_table(
            "memory_event",
            sa.Column("seq", _EVENT_SEQ_TYPE, autoincrement=True, nullable=False),
            sa.Column("event_id", sa.String(length=26), nullable=False),
            sa.Column("user_id", sa.Integer(), nullable=False),
            sa.Column("user_seq", sa.BigInteger(), nullable=False),
            sa.Column("event_type", sa.String(length=64), nullable=False),
            sa.Column("schema_version", sa.Integer(), nullable=False),
            sa.Column("occurred_at", sa.DateTime(), nullable=False),
            sa.Column("recorded_at", sa.DateTime(), nullable=False),
            sa.Column("occurred_at_precision", sa.String(length=8), nullable=False, server_default="exact"),
            sa.Column("scope", sa.String(length=20), nullable=False),
            sa.Column("chat_session_id", sa.Integer(), nullable=True),
            sa.Column("folder_id", sa.Integer(), nullable=True),
            sa.Column("turn_index", sa.Integer(), nullable=True),
            sa.Column("run_id", sa.String(length=64), nullable=True),
            sa.Column("actor_type", sa.String(length=16), nullable=False),
            sa.Column("actor_id", sa.String(length=128), nullable=True),
            sa.Column("source", sa.String(length=24), nullable=False),
            sa.Column("trust", sa.String(length=16), nullable=False),
            sa.Column("privacy_class", sa.String(length=16), nullable=False),
            sa.Column("correlation_id", sa.String(length=64), nullable=True),
            sa.Column("causation_id", sa.String(length=26), nullable=True),
            sa.Column("idempotency_key", sa.String(length=160), nullable=True),
            sa.Column("payload_hash", sa.String(length=64), nullable=False),
            sa.Column("hash_alg", sa.String(length=24), nullable=False),
            sa.Column("prev_hash", sa.String(length=64), nullable=False),
            sa.Column("event_hash", sa.String(length=64), nullable=False),
            sa.ForeignKeyConstraint(["user_id"], ["geist_user.user_id"]),
            sa.PrimaryKeyConstraint("seq"),
            sa.UniqueConstraint("event_id", name="uq_memory_event_event_id"),
            sa.UniqueConstraint("user_id", "user_seq", name="uq_memory_event_user_seq"),
            sa.UniqueConstraint("user_id", "idempotency_key", name="uq_memory_event_user_idempotency"),
            sqlite_autoincrement=True,
        )
        for idx_name, cols in (
            ("ix_memory_event_user_type_seq", ["user_id", "event_type", "user_seq"]),
            ("ix_memory_event_user_chat_seq", ["user_id", "chat_session_id", "user_seq"]),
            ("ix_memory_event_user_folder_seq", ["user_id", "folder_id", "user_seq"]),
            ("ix_memory_event_run_id", ["run_id"]),
            ("ix_memory_event_correlation_id", ["correlation_id"]),
        ):
            op.create_index(idx_name, "memory_event", cols)

    if "memory_event_key" not in existing_tables:
        op.create_table(
            "memory_event_key",
            sa.Column("dek_id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("user_id", sa.Integer(), nullable=False),
            sa.Column("subject", sa.String(length=128), nullable=False),
            sa.Column("wrapped_dek", sa.Text(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.Column("destroyed_at", sa.DateTime(), nullable=True),
            sa.ForeignKeyConstraint(["user_id"], ["geist_user.user_id"]),
            sa.PrimaryKeyConstraint("dek_id"),
        )
        op.create_index("ix_memory_event_key_user_subject", "memory_event_key", ["user_id", "subject"])
        op.create_index(
            "uq_memory_event_key_active_subject",
            "memory_event_key",
            ["user_id", "subject"],
            unique=True,
            sqlite_where=sa.text("destroyed_at IS NULL"),
            postgresql_where=sa.text("destroyed_at IS NULL"),
        )

    if "memory_event_payload" not in existing_tables:
        op.create_table(
            "memory_event_payload",
            sa.Column("seq", _EVENT_SEQ_TYPE, autoincrement=False, nullable=False),
            sa.Column("dek_id", sa.Integer(), nullable=True),
            sa.Column("content_type", sa.String(length=64), nullable=False, server_default="application/json"),
            sa.Column("payload", sa.Text(), nullable=True),
            sa.Column("payload_size", sa.Integer(), nullable=False),
            sa.Column("purged_at", sa.DateTime(), nullable=True),
            sa.ForeignKeyConstraint(["seq"], ["memory_event.seq"]),
            sa.ForeignKeyConstraint(["dek_id"], ["memory_event_key.dek_id"]),
            sa.PrimaryKeyConstraint("seq"),
        )
        op.create_index("ix_memory_event_payload_dek_id", "memory_event_payload", ["dek_id"])

    if "memory_event_head" not in existing_tables:
        op.create_table(
            "memory_event_head",
            sa.Column("user_id", sa.Integer(), autoincrement=False, nullable=False),
            sa.Column("last_user_seq", sa.BigInteger(), nullable=False),
            sa.Column("last_event_hash", sa.String(length=64), nullable=False),
            sa.Column("updated_at", sa.DateTime(), nullable=False),
            sa.ForeignKeyConstraint(["user_id"], ["geist_user.user_id"]),
            sa.PrimaryKeyConstraint("user_id"),
        )

    if "memory_projection_checkpoint" not in existing_tables:
        op.create_table(
            "memory_projection_checkpoint",
            sa.Column("projector", sa.String(length=64), nullable=False),
            sa.Column("user_id", sa.Integer(), nullable=False),
            sa.Column("projector_version", sa.Integer(), nullable=False),
            sa.Column("last_user_seq", sa.BigInteger(), nullable=False),
            sa.Column("updated_at", sa.DateTime(), nullable=False),
            sa.Column("status", sa.String(length=24), nullable=False),
            sa.ForeignKeyConstraint(["user_id"], ["geist_user.user_id"]),
            sa.PrimaryKeyConstraint("projector", "user_id"),
        )

    dialect = bind.dialect.name
    if dialect == "sqlite":
        for statement in _SQLITE_CREATE_TRIGGERS:
            op.execute(statement)
    elif dialect == "postgresql":
        for statement in _PG_CREATE_TRIGGERS:
            op.execute(statement)


def downgrade() -> None:
    bind = op.get_bind()
    dialect = bind.dialect.name
    existing_tables = set(sa.inspect(bind).get_table_names())

    if dialect == "sqlite":
        for statement in _SQLITE_DROP_TRIGGERS:
            op.execute(statement)
    elif dialect == "postgresql":
        for tbl, stmt in (
            ("memory_event_key", "DROP TRIGGER IF EXISTS trg_memory_event_key_no_truncate ON memory_event_key"),
            ("memory_event_key", "DROP TRIGGER IF EXISTS trg_memory_event_key_guard ON memory_event_key"),
            ("memory_event_payload", "DROP TRIGGER IF EXISTS trg_memory_event_payload_no_truncate ON memory_event_payload"),
            ("memory_event_payload", "DROP TRIGGER IF EXISTS trg_memory_event_payload_guard ON memory_event_payload"),
            ("memory_event", "DROP TRIGGER IF EXISTS trg_memory_event_no_truncate ON memory_event"),
            ("memory_event", "DROP TRIGGER IF EXISTS trg_memory_event_no_update_or_delete ON memory_event"),
        ):
            if tbl in existing_tables:
                op.execute(stmt)
        op.execute("DROP FUNCTION IF EXISTS memory_event_key_guard_mutation()")
        op.execute("DROP FUNCTION IF EXISTS memory_event_payload_guard_mutation()")
        op.execute("DROP FUNCTION IF EXISTS memory_event_block_mutation()")

    for table_name in ("memory_projection_checkpoint", "memory_event_head", "memory_event_payload", "memory_event_key", "memory_event"):
        if table_name in existing_tables:
            op.drop_table(table_name)
