"""Add explicit skill retention choices and opt-in local review data."""

import sqlalchemy as sa
from alembic import op


revision = "c7fae091db74"
down_revision = "b1f0ac4e9213"
branch_labels = None
depends_on = None


def _workspace():
    return sa.Column(
        "workspace_id",
        sa.Integer(),
        sa.ForeignKey("skill_curation_settings.workspace_id", ondelete="CASCADE"),
        nullable=False,
    )


def upgrade():
    inspector = sa.inspect(op.get_bind())
    present = {column["name"] for column in inspector.get_columns("user_skill")}
    if "pinned" not in present:
        op.add_column(
            "user_skill", sa.Column("pinned", sa.Boolean(), nullable=False, server_default="0")
        )
    if "archived_at" not in present:
        op.add_column("user_skill", sa.Column("archived_at", sa.DateTime()))
    if not inspector.has_table("skill_curation_settings"):
        op.create_table(
            "skill_curation_settings",
            sa.Column(
                "workspace_id",
                sa.Integer(),
                sa.ForeignKey("geist_user.user_id", ondelete="CASCADE"),
                primary_key=True,
            ),
            sa.Column("enabled_at", sa.DateTime(), nullable=False),
            sa.Column("next_review_at", sa.DateTime(), nullable=False),
            sa.Column("last_review_at", sa.DateTime()),
        )
        op.create_index("ix_curation_next", "skill_curation_settings", ["next_review_at"])
    if not inspector.has_table("skill_usage"):
        op.create_table(
            "skill_usage",
            sa.Column(
                "skill_id",
                sa.String(32),
                sa.ForeignKey("user_skill.skill_id", ondelete="CASCADE"),
                primary_key=True,
            ),
            _workspace(),
            sa.Column("use_count", sa.Integer(), nullable=False),
            sa.Column("last_used_at", sa.DateTime()),
            sa.Column("last_reviewed_at", sa.DateTime()),
            sa.Column("dismissed_revision", sa.Integer()),
        )
        op.create_index("ix_skill_usage_owner", "skill_usage", ["workspace_id", "last_reviewed_at"])
    if not inspector.has_table("skill_proposal"):
        op.create_table(
            "skill_proposal",
            sa.Column("proposal_id", sa.String(32), primary_key=True),
            _workspace(),
            sa.Column(
                "skill_id",
                sa.String(32),
                sa.ForeignKey("user_skill.skill_id", ondelete="CASCADE"),
                nullable=False,
                unique=True,
            ),
            sa.Column("base_revision", sa.Integer(), nullable=False),
            sa.Column("kind", sa.String(16), nullable=False),
            sa.Column("instructions", sa.Text()),
            sa.Column("created_at", sa.DateTime(), nullable=False),
        )
        op.create_index("ix_skill_proposal_owner", "skill_proposal", ["workspace_id"])


def downgrade():
    op.drop_table("skill_proposal")
    op.drop_table("skill_usage")
    op.drop_table("skill_curation_settings")
    op.drop_column("user_skill", "archived_at")
    op.drop_column("user_skill", "pinned")
