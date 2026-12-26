"""Per-session branching, context controls and bounded background prompts."""

import sqlalchemy as sa
from alembic import op


revision = "b1f0ac4e9213"
down_revision = "f2b710d86aca"
branch_labels = None
depends_on = None


def _owner():
    return sa.Column(
        "user_id",
        sa.Integer(),
        sa.ForeignKey("geist_user.user_id", ondelete="CASCADE"),
        nullable=False,
    )


def _chat(primary=False):
    return sa.Column(
        "chat_id",
        sa.Integer(),
        sa.ForeignKey("chat_session.chat_session_id", ondelete="CASCADE"),
        nullable=False,
        primary_key=primary,
    )


def upgrade():
    inspect = sa.inspect(op.get_bind())
    if not inspect.has_table("session_control"):
        op.create_table(
            "session_control",
            _chat(primary=True),
            _owner(),
            sa.Column(
                "parent_id",
                sa.Integer(),
                sa.ForeignKey("chat_session.chat_session_id", ondelete="SET NULL"),
            ),
            sa.Column("parent_turn", sa.Integer()),
            sa.Column("parent_turn_id", sa.String(32)),
            sa.Column("branch_mode", sa.String(12)),
            sa.Column("budget", sa.Integer()),
            sa.Column("keep_recent", sa.Integer()),
            sa.Column("excluded", sa.JSON(), nullable=False),
            sa.Column("pending_run", sa.String(80)),
            sa.Column("pending_kind", sa.String(12)),
            sa.Column("pending_goal", sa.String(64)),
            sa.Column("blocked_goal", sa.String(64)),
        )
    if not inspect.has_table("queued_turn"):
        op.create_table(
            "queued_turn",
            sa.Column("item_id", sa.String(32), primary_key=True),
            _owner(),
            _chat(),
            sa.Column("position", sa.Integer(), nullable=False),
            sa.Column("prompt", sa.Text(), nullable=False),
            sa.Column("destination", sa.String(64), nullable=False),
            sa.Column("status", sa.String(16), nullable=False),
            sa.Column("reason", sa.String(32)),
            sa.Column("run_id", sa.String(80)),
            sa.Column("interval_seconds", sa.Integer()),
            sa.Column("completed", sa.Integer(), nullable=False),
            sa.Column("retries", sa.Integer(), nullable=False),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.Column("updated_at", sa.DateTime(), nullable=False),
            sa.Column("due_at", sa.DateTime(), nullable=False),
            sa.Column("expires_at", sa.DateTime(), nullable=False),
        )
        op.create_index("ix_queued_turn_session", "queued_turn", ["user_id", "chat_id", "position"])
        op.create_index("ix_queued_turn_due", "queued_turn", ["status", "due_at"])


def downgrade():
    op.drop_table("queued_turn")
    op.drop_table("session_control")
