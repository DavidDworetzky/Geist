"""Store chat-owned images separately from the transcript."""

import sqlalchemy as sa
from alembic import op


revision = "4d3ac1958b02"
down_revision = "a7c4e9b1d3f5"
branch_labels = None
depends_on = None


def upgrade():
    # Initial schema creation already uses current SQLAlchemy metadata.
    if sa.inspect(op.get_bind()).has_table("chat_image"):
        return
    op.create_table(
        "chat_image",
        sa.Column("image_id", sa.String(32), primary_key=True),
        sa.Column("user_id", sa.Integer, sa.ForeignKey("geist_user.user_id"), nullable=False),
        sa.Column(
            "chat_id",
            sa.Integer,
            sa.ForeignKey("chat_session.chat_session_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("turn_id", sa.String(32), nullable=False),
        sa.Column("media_type", sa.String(16), nullable=False),
        sa.Column("content", sa.LargeBinary, nullable=False),
        sa.Column("grants", sa.Text, nullable=False),
    )
    op.create_index("ix_chat_image_chat_id", "chat_image", ["chat_id"])


def downgrade():
    op.drop_table("chat_image")
