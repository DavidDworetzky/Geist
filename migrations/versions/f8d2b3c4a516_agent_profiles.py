"""Add named local agent profiles underneath the operator workspace."""

from alembic import op
import sqlalchemy as sa


revision = "f8d2b3c4a516"
down_revision = "65e195a70b4c"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if not sa.inspect(op.get_bind()).has_table("agent_profile"):
        op.create_table(
            "agent_profile",
            sa.Column("profile_key", sa.String(32), primary_key=True),
            sa.Column(
                "parent_id", sa.Integer(), sa.ForeignKey("geist_user.user_id"), nullable=False
            ),
            sa.Column(
                "owner_id",
                sa.Integer(),
                sa.ForeignKey("geist_user.user_id"),
                nullable=False,
                unique=True,
            ),
            sa.Column("name", sa.Text(), nullable=False),
            sa.Column("name_key", sa.String(64), nullable=False),
            sa.UniqueConstraint("parent_id", "name_key", name="uq_agent_profile_name"),
        )


def downgrade() -> None:
    if sa.inspect(op.get_bind()).has_table("agent_profile"):
        op.drop_table("agent_profile")
