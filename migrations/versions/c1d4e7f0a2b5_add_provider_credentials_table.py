"""Add non-secret provider credential metadata table.

Revision ID: c1d4e7f0a2b5
Revises: b9d2e4f6a8c0
Create Date: 2026-11-28 21:30:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op


revision: str = "c1d4e7f0a2b5"
down_revision: str | Sequence[str] | None = "b9d2e4f6a8c0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    existing_tables = set(sa.inspect(bind).get_table_names())
    if "provider_credential" in existing_tables:
        return
    op.create_table(
        "provider_credential",
        sa.Column("credential_id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("workspace_id", sa.Integer(), nullable=False),
        sa.Column("provider_id", sa.String(length=64), nullable=False),
        sa.Column("credential_ref", sa.String(length=64), nullable=False),
        sa.Column("key_hint", sa.String(length=16), nullable=True),
        sa.Column("storage_backend", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["workspace_id"], ["geist_user.user_id"]),
        sa.PrimaryKeyConstraint("credential_id"),
        sa.UniqueConstraint("credential_ref"),
        sa.UniqueConstraint(
            "workspace_id",
            "provider_id",
            name="uq_provider_credential_workspace_provider",
        ),
    )
    op.create_index(
        "ix_provider_credential_workspace_id",
        "provider_credential",
        ["workspace_id"],
        unique=False,
    )
    op.create_index(
        "ix_provider_credential_provider_id",
        "provider_credential",
        ["provider_id"],
        unique=False,
    )


def downgrade() -> None:
    bind = op.get_bind()
    existing_tables = set(sa.inspect(bind).get_table_names())
    if "provider_credential" not in existing_tables:
        return
    op.drop_index("ix_provider_credential_provider_id", table_name="provider_credential")
    op.drop_index("ix_provider_credential_workspace_id", table_name="provider_credential")
    op.drop_table("provider_credential")
