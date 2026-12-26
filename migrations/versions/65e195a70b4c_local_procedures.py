"""Add versioned skills, bounded routines, page versions, deliveries and usage."""

import sqlalchemy as sa
from alembic import op


revision = "65e195a70b4c"
down_revision = "4d3ac1958b02"
branch_labels = None
depends_on = None


def _routine_columns():
    return {
        "agent_routine": (
            sa.Column("source_revision", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("run_at", sa.DateTime()),
            sa.Column("repeat_count", sa.Integer()),
            sa.Column("scheduled_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("missed_policy", sa.String(8), nullable=False, server_default="latest"),
            sa.Column("scheduled_resume_at", sa.DateTime()),
            sa.Column("approval_status", sa.String(16), nullable=False, server_default="approved"),
            sa.Column("skill_id", sa.String(32)),
            sa.Column("skill_revision", sa.Integer()),
            sa.Column("max_turns", sa.Integer(), nullable=False, server_default="8"),
            sa.Column("max_tool_calls", sa.Integer(), nullable=False, server_default="8"),
            sa.Column("timeout_seconds", sa.Integer(), nullable=False, server_default="300"),
            sa.Column("allowed_tools", sa.JSON(none_as_null=True)),
            sa.Column("access_policy", sa.Text()),
            sa.Column("page_url", sa.Text()),
        ),
        "agent_routine_run": (
            sa.Column("page_status", sa.String(16)),
            sa.Column("source_revision", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("deadline_at", sa.DateTime()),
            sa.Column("skill_id", sa.String(32)),
            sa.Column("skill_revision", sa.Integer()),
            sa.Column("missed_from", sa.DateTime()),
            sa.Column("missed_through", sa.DateTime()),
        ),
    }


def _owner(name="user_id"):
    return sa.Column(
        name, sa.Integer(), sa.ForeignKey("geist_user.user_id", ondelete="CASCADE"), nullable=False
    )


def upgrade():
    inspect = sa.inspect(op.get_bind())
    for table, columns in _routine_columns().items():
        present = {c["name"] for c in inspect.get_columns(table)}
        for column in columns:
            if column.name not in present:
                op.add_column(table, column)
    if "predecessor_routine_id" not in {c["name"] for c in inspect.get_columns("agent_routine")}:
        # SQLite supports an inline nullable reference. Rebuilding the parent
        # with batch_alter_table can otherwise cascade-delete existing runs.
        op.execute(
            "ALTER TABLE agent_routine ADD COLUMN predecessor_routine_id INTEGER REFERENCES agent_routine(routine_id) ON DELETE RESTRICT"
        )

    if (
        op.get_bind().dialect.name == "sqlite"
        and not inspect.has_table("routine_delivery")
        and not inspect.has_table("page_version")
    ):
        # The run ID is a cancel target. Do this before adding any tables
        # referencing it so rebuilding the old leaf cannot cascade to receipts.
        with op.batch_alter_table(
            "agent_routine_run", recreate="always", table_kwargs={"sqlite_autoincrement": True}
        ):
            pass

    if not inspect.has_table("user_skill"):
        op.create_table(
            "user_skill",
            sa.Column("skill_id", sa.String(32), primary_key=True),
            _owner("workspace_id"),
            sa.Column("name", sa.Text(), nullable=False),
            sa.Column("name_key", sa.String(64), nullable=False),
            sa.Column("current_revision", sa.Integer(), nullable=False),
            sa.Column("enabled", sa.Boolean(), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.UniqueConstraint("workspace_id", "name_key", name="uq_user_skill_name"),
        )
    if not inspect.has_table("user_skill_revision"):
        op.create_table(
            "user_skill_revision",
            sa.Column(
                "skill_id",
                sa.String(32),
                sa.ForeignKey("user_skill.skill_id", ondelete="CASCADE"),
                primary_key=True,
            ),
            sa.Column("revision", sa.Integer(), primary_key=True),
            sa.Column("origin", sa.String(16), nullable=False),
            sa.Column("instructions", sa.Text(), nullable=False),
            sa.Column("restored_from", sa.Integer()),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        )
    if not inspect.has_table("user_skill_source"):
        op.create_table(
            "user_skill_source",
            sa.Column("skill_id", sa.String(32), primary_key=True),
            sa.Column("revision", sa.Integer(), primary_key=True),
            sa.Column(
                "chat_id",
                sa.Integer(),
                sa.ForeignKey("chat_session.chat_session_id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("source_ids", sa.Text(), nullable=False),
            sa.ForeignKeyConstraint(
                ["skill_id", "revision"],
                ["user_skill_revision.skill_id", "user_skill_revision.revision"],
                ondelete="CASCADE",
            ),
        )
        op.create_index("ix_user_skill_source_chat_id", "user_skill_source", ["chat_id"])

    if not inspect.has_table("page_version"):
        op.create_table(
            "page_version",
            sa.Column(
                "run_id",
                sa.Integer(),
                sa.ForeignKey("agent_routine_run.run_id", ondelete="CASCADE"),
                primary_key=True,
                autoincrement=False,
            ),
            sa.Column(
                "routine_id",
                sa.Integer(),
                sa.ForeignKey("agent_routine.routine_id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("user_id", sa.Integer(), sa.ForeignKey("geist_user.user_id"), nullable=False),
            sa.Column("source_url", sa.String(), nullable=False),
            sa.Column("retrieved_at", sa.DateTime(), nullable=False),
            sa.Column("byte_count", sa.Integer(), nullable=False),
            sa.Column("digest", sa.String(64), nullable=False),
            sa.Column("page_text", sa.String(), nullable=False),
            sa.Column("is_baseline", sa.Boolean(), nullable=False),
        )
        op.create_index("ix_page_version_history", "page_version", ["routine_id", "run_id"])

    if not inspect.has_table("routine_delivery"):
        op.create_table(
            "routine_delivery",
            sa.Column("delivery_id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("reference", sa.String(32), nullable=False, unique=True),
            _owner(),
            sa.Column(
                "run_id",
                sa.Integer(),
                sa.ForeignKey("agent_routine_run.run_id", ondelete="CASCADE"),
                nullable=False,
                unique=True,
            ),
            sa.Column("kind", sa.String(16), nullable=False),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.Column("read_at", sa.DateTime()),
            sa.Column("notification", sa.String(16), nullable=False),
            sa.Column("attempt", sa.Integer(), nullable=False),
            sqlite_autoincrement=True,
        )
        op.create_index(
            "ix_delivery_workspace_time", "routine_delivery", ["user_id", "delivery_id"]
        )
    if not inspect.has_table("run_usage"):
        op.create_table(
            "run_usage",
            sa.Column("run_id", sa.String(64), primary_key=True),
            _owner(),
            sa.Column("routine_id", sa.Integer()),
            sa.Column("occurrence_id", sa.Integer()),
            sa.Column("model", sa.String(255)),
            sa.Column("started_at", sa.DateTime(), nullable=False),
            sa.Column("duration_ms", sa.BigInteger(), nullable=False),
            sa.Column("outcome", sa.String(24), nullable=False),
            sa.Column("stop_reason", sa.String(32)),
            sa.Column("turns", sa.Integer(), nullable=False),
            sa.Column("tools", sa.Integer(), nullable=False),
            sa.Column("input_tokens", sa.BigInteger()),
            sa.Column("output_tokens", sa.BigInteger()),
            sa.Column("cost_microusd", sa.BigInteger()),
        )
        op.create_index("ix_run_usage_workspace_time", "run_usage", ["user_id", "started_at"])


def downgrade():
    for table in (
        "run_usage",
        "routine_delivery",
        "page_version",
        "user_skill_source",
        "user_skill_revision",
        "user_skill",
    ):
        op.drop_table(table)
    if op.get_bind().dialect.name == "sqlite":
        # SQLite metadata installs can store the self-reference as a separate table constraint.
        with op.batch_alter_table("agent_routine") as batch:
            batch.drop_column("predecessor_routine_id")
    else:
        op.drop_column("agent_routine", "predecessor_routine_id")
    for table, columns in _routine_columns().items():
        for column in columns:
            op.drop_column(table, column.name)
