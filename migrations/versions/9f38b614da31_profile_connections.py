"""Add local paired channels, signed event sources and their replay ledgers."""

import sqlalchemy as sa
from alembic import op


revision = "9f38b614da31"
down_revision = "f8d2b3c4a516"
branch_labels = None
depends_on = None


def _owner():
    return sa.Column(
        "user_id",
        sa.Integer(),
        sa.ForeignKey("geist_user.user_id", ondelete="CASCADE"),
        nullable=False,
    )


def upgrade():
    inspect = sa.inspect(op.get_bind())
    if not inspect.has_table("channel_pair"):
        op.create_table(
            "channel_pair",
            sa.Column("pair_id", sa.String(32), primary_key=True),
            _owner(),
            sa.Column("provider", sa.String(32), nullable=False),
            sa.Column("account", sa.String(64), nullable=False),
            sa.Column("name", sa.String(64), nullable=False),
            sa.Column("credential", sa.String(32), nullable=False),
            sa.Column("challenge", sa.String(64)),
            sa.Column("expires_at", sa.BigInteger(), nullable=False),
            sa.Column("destination", sa.Text()),
            sa.Column("paired_at", sa.BigInteger()),
            sa.Column("cursor", sa.BigInteger()),
            sa.Column("last_poll", sa.BigInteger()),
            sa.Column(
                "chat_id",
                sa.Integer(),
                sa.ForeignKey("chat_session.chat_session_id", ondelete="SET NULL"),
            ),
            sa.UniqueConstraint("provider", "account", name="uq_channel_bot"),
            sa.UniqueConstraint("user_id", name="uq_channel_owner"),
        )
    if not inspect.has_table("channel_receipt"):
        op.create_table(
            "channel_receipt",
            sa.Column("receipt_id", sa.String(64), primary_key=True),
            _owner(),
            sa.Column("pair_id", sa.String(32), nullable=False),
            sa.Column("direction", sa.String(8), nullable=False),
            sa.Column("status", sa.String(16), nullable=False),
            sa.Column("turn_hash", sa.String(64)),
            sa.Column("created_at", sa.DateTime(), nullable=False),
        )
        op.create_index("ix_channel_owner_time", "channel_receipt", ["user_id", "created_at"])
    if not inspect.has_table("event_source"):
        op.create_table(
            "event_source",
            sa.Column("source_id", sa.String(32), primary_key=True),
            _owner(),
            sa.Column("credential", sa.String(32), nullable=False),
            sa.Column("sender", sa.String(64), nullable=False),
            sa.Column("event_type", sa.String(64), nullable=False),
            sa.Column(
                "routine_id",
                sa.Integer(),
                sa.ForeignKey("agent_routine.routine_id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("binding", sa.String(64), nullable=False),
        )
        op.create_index("ix_event_source_owner", "event_source", ["user_id"])
    if not inspect.has_table("routine_event"):
        op.create_table(
            "routine_event",
            sa.Column("receipt_id", sa.String(32), primary_key=True),
            sa.Column(
                "source_id",
                sa.String(32),
                sa.ForeignKey("event_source.source_id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("event_id", sa.String(64), nullable=False),
            sa.Column("received_at", sa.DateTime(), nullable=False),
            sa.Column("status", sa.String(16), nullable=False),
            sa.Column("run_id", sa.Integer()),
            sa.UniqueConstraint("source_id", "event_id", name="uq_routine_event_identity"),
        )
        op.create_index("ix_routine_event_due", "routine_event", ["status", "received_at"])


def downgrade():
    for name in ("routine_event", "event_source", "channel_receipt", "channel_pair"):
        op.drop_table(name)
