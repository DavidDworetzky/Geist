"""Add profile- and chat-scoped project controls."""

import sqlalchemy as sa
from alembic import op


revision = "f2b710d86aca"
down_revision = "9f38b614da31"
branch_labels = None
depends_on = None


def _owner(primary_key: bool) -> tuple[sa.Column, ...]:
    return (
        sa.Column(
            "workspace_id",
            sa.Integer(),
            sa.ForeignKey("geist_user.user_id", ondelete="CASCADE"),
            primary_key=primary_key,
            nullable=False,
        ),
        sa.Column(
            "chat_id",
            sa.Integer(),
            sa.ForeignKey("chat_session.chat_session_id", ondelete="CASCADE"),
            primary_key=primary_key,
            nullable=False,
        ),
        sa.Column("root_key", sa.String(64), primary_key=primary_key, nullable=False),
    )


def upgrade() -> None:
    inspect = sa.inspect(op.get_bind())
    if not inspect.has_table("project_preferences"):
        op.create_table(
            "project_preferences",
            *_owner(True),
            sa.Column("settings", sa.Text(), nullable=False),
        )
    if not inspect.has_table("project_checkpoint"):
        op.create_table(
            "project_checkpoint",
            sa.Column("checkpoint_id", sa.String(32), primary_key=True),
            *_owner(False),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.Column("snapshot", sa.Text(), nullable=False),
        )
        op.create_index(
            "ix_project_history",
            "project_checkpoint",
            ["workspace_id", "chat_id", "root_key", "created_at"],
        )


def downgrade() -> None:
    op.drop_table("project_checkpoint")
    op.drop_table("project_preferences")
