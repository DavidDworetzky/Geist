"""Track verified memory sources without guessing provenance for existing facts."""

import sqlalchemy as sa
from alembic import op


revision = "c9f42a1e80bd"
down_revision = "e4816b7a3c20"
branch_labels = None
depends_on = None


def upgrade() -> None:
    columns = {col["name"] for col in sa.inspect(op.get_bind()).get_columns("memory_record")}
    if "source_message_id" not in columns:
        op.add_column("memory_record", sa.Column("source_message_id", sa.String(64)))
    if "user_edited" not in columns:
        op.add_column(
            "memory_record",
            sa.Column("user_edited", sa.Boolean(), nullable=False, server_default=sa.false()),
        )


def downgrade() -> None:
    op.drop_column("memory_record", "user_edited")
    op.drop_column("memory_record", "source_message_id")
