"""Add workspace privacy_mode and chat_session local_only_taint columns.

Revision ID: d2e5f8a1b4c7
Revises: c1d4e7f0a2b5
Create Date: 2026-11-28 21:45:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op


revision: str = "d2e5f8a1b4c7"
down_revision: str | Sequence[str] | None = "c1d4e7f0a2b5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    user_settings_cols = {col["name"] for col in inspector.get_columns("user_settings")}
    if "privacy_mode" not in user_settings_cols:
        op.add_column(
            "user_settings",
            sa.Column(
                "privacy_mode",
                sa.String(length=20),
                nullable=False,
                server_default="standard",
            ),
        )
    chat_session_cols = {col["name"] for col in inspector.get_columns("chat_session")}
    if "local_only_taint" not in chat_session_cols:
        op.add_column(
            "chat_session",
            sa.Column(
                "local_only_taint",
                sa.Boolean(),
                nullable=False,
                server_default="0",
            ),
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    chat_session_cols = {col["name"] for col in inspector.get_columns("chat_session")}
    if "local_only_taint" in chat_session_cols:
        op.drop_column("chat_session", "local_only_taint")
    user_settings_cols = {col["name"] for col in inspector.get_columns("user_settings")}
    if "privacy_mode" in user_settings_cols:
        op.drop_column("user_settings", "privacy_mode")
