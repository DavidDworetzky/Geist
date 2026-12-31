"""Independent media defaults and durable local generation queue."""

import sqlalchemy as sa
from alembic import op


revision = "e4816b7a3c20"
down_revision = "b5d7f9a1c3e6"


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    columns = {column["name"] for column in inspector.get_columns("user_settings")}
    for name in ("image_model", "video_model"):
        if name in columns:
            continue
        op.add_column("user_settings", sa.Column(name, sa.String(), nullable=True))
    if inspector.has_table("media_job"):
        return
    op.create_table(
        "media_job",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column(
            "user_id", sa.Integer(), sa.ForeignKey("geist_user.user_id"), nullable=False, index=True
        ),
        sa.Column("request_key", sa.String(64), nullable=False),
        sa.Column("request_hash", sa.String(64), nullable=False),
        sa.Column("model", sa.String(), nullable=False),
        sa.Column("recipe", sa.Text(), nullable=False),
        sa.Column("chat_id", sa.Integer()),
        sa.Column("run_id", sa.String()),
        sa.Column("status", sa.String(), nullable=False, index=True),
        sa.Column("created", sa.DateTime(), nullable=False),
        sa.Column("error", sa.String()),
        sa.Column("size", sa.Integer()),
        sa.UniqueConstraint("user_id", "request_key", name="uq_media_submission"),
    )


def downgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if inspector.has_table("media_job"):
        op.drop_table("media_job")
    columns = {column["name"] for column in inspector.get_columns("user_settings")}
    columns_to_drop = [name for name in ("image_model", "video_model") if name in columns]
    if columns_to_drop:
        with op.batch_alter_table("user_settings") as batch_op:
            for name in columns_to_drop:
                batch_op.drop_column(name)
