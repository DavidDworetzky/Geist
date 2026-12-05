"""Add cron scheduling, model selection, and run history to agent routines.

Revision ID: e3f6a9b2c5d8
Revises: d2e5f8a1b4c7
Create Date: 2026-12-05 22:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op


revision: str = "e3f6a9b2c5d8"
down_revision: str | Sequence[str] | None = "d2e5f8a1b4c7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    routine_cols = {col["name"] for col in inspector.get_columns("agent_routine")}
    if "cron_expression" not in routine_cols:
        op.add_column(
            "agent_routine",
            sa.Column("cron_expression", sa.String(length=100), nullable=True),
        )
    if "timezone" not in routine_cols:
        op.add_column(
            "agent_routine",
            sa.Column(
                "timezone",
                sa.String(length=100),
                nullable=False,
                server_default="UTC",
            ),
        )
    if "agent_type" not in routine_cols:
        op.add_column(
            "agent_routine",
            sa.Column("agent_type", sa.String(length=32), nullable=True),
        )
    if "model" not in routine_cols:
        op.add_column(
            "agent_routine",
            sa.Column("model", sa.String(length=255), nullable=True),
        )

    existing_tables = set(inspector.get_table_names())
    if "agent_routine_run" not in existing_tables:
        op.create_table(
            "agent_routine_run",
            sa.Column("run_id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column(
                "routine_id",
                sa.Integer(),
                sa.ForeignKey("agent_routine.routine_id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column(
                "user_id",
                sa.Integer(),
                sa.ForeignKey("geist_user.user_id"),
                nullable=False,
            ),
            sa.Column(
                "trigger_type",
                sa.String(length=16),
                nullable=False,
                server_default="schedule",
            ),
            sa.Column("scheduled_for", sa.DateTime(), nullable=False),
            sa.Column("started_at", sa.DateTime(), nullable=False),
            sa.Column("finished_at", sa.DateTime(), nullable=True),
            sa.Column(
                "status",
                sa.String(length=32),
                nullable=False,
                server_default="running",
            ),
            sa.Column("error", sa.String(length=500), nullable=True),
            sa.Column(
                "chat_id",
                sa.Integer(),
                sa.ForeignKey("chat_session.chat_session_id", ondelete="SET NULL"),
                nullable=True,
            ),
            sa.UniqueConstraint(
                "routine_id",
                "scheduled_for",
                name="uq_agent_routine_run_occurrence",
            ),
        )
        op.create_index("ix_agent_routine_run_routine_id", "agent_routine_run", ["routine_id"])
        op.create_index("ix_agent_routine_run_user_id", "agent_routine_run", ["user_id"])
        op.create_index(
            "ix_agent_routine_run_routine_started",
            "agent_routine_run",
            ["routine_id", "started_at"],
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    if "agent_routine_run" in set(inspector.get_table_names()):
        op.drop_table("agent_routine_run")

    routine_cols = {col["name"] for col in inspector.get_columns("agent_routine")}
    for column_name in ("model", "agent_type", "timezone", "cron_expression"):
        if column_name in routine_cols:
            op.drop_column("agent_routine", column_name)
