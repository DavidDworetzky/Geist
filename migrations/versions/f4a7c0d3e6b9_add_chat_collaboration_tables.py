"""Add chat_participant and chat_artifact tables for collaborative sessions.

Revision ID: f4a7c0d3e6b9
Revises: d2e5f8a1b4c7
Create Date: 2026-12-05 18:45:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op


revision: str = "f4a7c0d3e6b9"
down_revision: str | Sequence[str] | None = "d2e5f8a1b4c7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    if "chat_participant" not in existing_tables:
        op.create_table(
            "chat_participant",
            sa.Column("participant_id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column(
                "chat_session_id",
                sa.Integer(),
                sa.ForeignKey("chat_session.chat_session_id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("pitchblend_sub", sa.String(length=255), nullable=False),
            sa.Column("display_name", sa.String(length=255), nullable=False),
            sa.Column(
                "role",
                sa.String(length=32),
                nullable=False,
                server_default="collaborator",
            ),
            sa.Column("added_by_sub", sa.String(length=255), nullable=True),
            sa.Column("added_at", sa.DateTime(), nullable=False),
            sa.Column("revoked_at", sa.DateTime(), nullable=True),
            sa.UniqueConstraint(
                "chat_session_id",
                "pitchblend_sub",
                name="uq_chat_participant_chat_sub",
            ),
        )
        op.create_index(
            "ix_chat_participant_chat_session_id",
            "chat_participant",
            ["chat_session_id"],
        )
        op.create_index(
            "ix_chat_participant_pitchblend_sub",
            "chat_participant",
            ["pitchblend_sub"],
        )
        op.create_index(
            "ix_chat_participant_revoked_at",
            "chat_participant",
            ["revoked_at"],
        )
        op.create_index(
            "ix_chat_participant_chat_revoked",
            "chat_participant",
            ["chat_session_id", "revoked_at"],
        )

    if "chat_artifact" not in existing_tables:
        op.create_table(
            "chat_artifact",
            sa.Column("chat_artifact_id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("artifact_id", sa.String(length=64), nullable=False),
            sa.Column(
                "chat_session_id",
                sa.Integer(),
                sa.ForeignKey("chat_session.chat_session_id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("title", sa.String(length=255), nullable=False),
            sa.Column("kind", sa.String(length=64), nullable=False, server_default="markdown"),
            sa.Column(
                "mime_type",
                sa.String(length=128),
                nullable=False,
                server_default="text/markdown",
            ),
            sa.Column("content_text", sa.Text(), nullable=False, server_default=""),
            sa.Column("version", sa.Integer(), nullable=False, server_default="1"),
            sa.Column("created_by_sub", sa.String(length=255), nullable=True),
            sa.Column("created_by_name", sa.String(length=255), nullable=True),
            sa.Column("updated_by_sub", sa.String(length=255), nullable=True),
            sa.Column("updated_by_name", sa.String(length=255), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.Column("updated_at", sa.DateTime(), nullable=False),
            sa.Column("deleted_at", sa.DateTime(), nullable=True),
        )
        op.create_index(
            "ix_chat_artifact_artifact_id",
            "chat_artifact",
            ["artifact_id"],
            unique=True,
        )
        op.create_index(
            "ix_chat_artifact_chat_session_id",
            "chat_artifact",
            ["chat_session_id"],
        )
        op.create_index(
            "ix_chat_artifact_deleted_at",
            "chat_artifact",
            ["deleted_at"],
        )
        op.create_index(
            "ix_chat_artifact_chat_deleted",
            "chat_artifact",
            ["chat_session_id", "deleted_at"],
        )
        op.create_index(
            "ix_chat_artifact_chat_updated",
            "chat_artifact",
            ["chat_session_id", "updated_at"],
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    if "chat_artifact" in existing_tables:
        op.drop_table("chat_artifact")
    if "chat_participant" in existing_tables:
        op.drop_table("chat_participant")
