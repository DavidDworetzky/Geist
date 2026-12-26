import importlib
import sqlite3

import pytest
from alembic import command
from alembic.migration import MigrationContext
from sqlalchemy import Column, Integer, MetaData, String, Table, create_engine, text

from app.database_upgrade import (
    LEGACY_AGENTIC_REVISION,
    _alembic_config,
    _backup_sqlite_database,
    _classify_legacy_schema,
    _validate_legacy_schema,
    upgrade_database,
)
from app.models.database.database import (
    DATABASE_CONFIG,
    Base,
    Session,
    configure_database,
)
from app.models.database.database_config import DatabaseConfig


def test_sqlite_backup_is_consistent_and_replaced_atomically(tmp_path):
    database_path = tmp_path / "geist.sqlite3"
    engine = create_engine(f"sqlite:///{database_path}")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE sample (id INTEGER PRIMARY KEY, value TEXT)"))
        connection.execute(text("INSERT INTO sample (value) VALUES ('preserved')"))

    backup_path = _backup_sqlite_database(f"sqlite:///{database_path}", engine)

    assert backup_path == tmp_path / "geist.sqlite3.pre-upgrade.bak"
    assert backup_path.is_file()
    with sqlite3.connect(backup_path) as connection:
        assert connection.execute("SELECT value FROM sample").fetchone() == ("preserved",)
    assert list(tmp_path.glob("*.backup.tmp")) == []


def test_legacy_schema_validation_accepts_matching_metadata():
    metadata = MetaData()
    Table(
        "sample",
        metadata,
        Column("id", Integer, primary_key=True),
        Column("value", String),
    )
    engine = create_engine("sqlite:///:memory:")
    metadata.create_all(engine)

    _validate_legacy_schema(metadata, engine)


@pytest.mark.parametrize("versioned", [False, True])
def test_memory_preference_migrates_off_and_persists_without_changing_model(tmp_path, versioned):
    from app.models.database.geist_user import GeistUser
    from app.models.database.user_settings import (
        UserSettings,
        get_user_settings,
        update_user_settings,
    )

    original = DATABASE_CONFIG
    engine = configure_database(
        DatabaseConfig(provider="sqlite", database_url=f"sqlite:///{tmp_path / 'memory.sqlite3'}")
    )
    importlib.import_module("app.models.database")
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE mcp_oauth_connection"))
    try:
        with engine.begin() as connection:
            connection.execute(
                GeistUser.__table__.insert().values(
                    user_id=51, username="memory-test", workspace_key="local"
                )
            )
            connection.execute(
                UserSettings.__table__.insert().values(
                    user_id=51, default_local_model="preserved/model"
                )
            )
            connection.execute(text("ALTER TABLE user_settings DROP COLUMN llama_allow_system_ram"))
        if versioned:
            command.stamp(_alembic_config(), "f6a9b1c3d5e7")
        upgrade_database()
        assert get_user_settings(51).llama_allow_system_ram is False
        assert (
            update_user_settings(51, {"llama_allow_system_ram": True}).llama_allow_system_ram
            is True
        )
        assert get_user_settings(51).default_local_model == "preserved/model"
        upgrade_database()
        assert get_user_settings(51).llama_allow_system_ram is True
    finally:
        configure_database(original)


def test_legacy_schema_validation_refuses_to_stamp_missing_columns():
    expected_metadata = MetaData()
    Table(
        "sample",
        expected_metadata,
        Column("id", Integer, primary_key=True),
        Column("required_value", String),
    )
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE sample (id INTEGER PRIMARY KEY)"))

    with pytest.raises(RuntimeError, match="missing columns required_value"):
        _validate_legacy_schema(expected_metadata, engine)


def test_unversioned_pre_artifact_schema_is_adopted_at_previous_revision():
    expected_metadata = MetaData()
    Table(
        "user_settings",
        expected_metadata,
        Column("user_settings_id", Integer, primary_key=True),
        Column("default_local_artifact_id", String),
        Column("llama_backend", String),
        Column("llama_gpu_device_ids", String),
    )
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        connection.execute(
            text("CREATE TABLE user_settings (user_settings_id INTEGER PRIMARY KEY)")
        )

    assert _classify_legacy_schema(expected_metadata, engine) == "pre_local_artifact"


def test_unversioned_schema_with_any_additional_gap_is_rejected():
    expected_metadata = MetaData()
    Table(
        "user_settings",
        expected_metadata,
        Column("user_settings_id", Integer, primary_key=True),
        Column("default_local_artifact_id", String),
        Column("llama_backend", String),
        Column("llama_gpu_device_ids", String),
        Column("another_required_column", String),
    )
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        connection.execute(
            text("CREATE TABLE user_settings (user_settings_id INTEGER PRIMARY KEY)")
        )

    with pytest.raises(RuntimeError, match="another_required_column"):
        _classify_legacy_schema(expected_metadata, engine)


def test_unversioned_pre_compute_schema_is_adopted_at_previous_head():
    expected_metadata = MetaData()
    Table(
        "user_settings",
        expected_metadata,
        Column("user_settings_id", Integer, primary_key=True),
        Column("default_local_artifact_id", String),
        Column("llama_backend", String),
        Column("llama_gpu_device_ids", String),
    )
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        connection.execute(
            text(
                "CREATE TABLE user_settings ("
                "user_settings_id INTEGER PRIMARY KEY, "
                "default_local_artifact_id TEXT)"
            )
        )

    assert _classify_legacy_schema(expected_metadata, engine) == "pre_llama_compute"


@pytest.mark.parametrize(
    ("removed_columns", "expected_kind"),
    [
        ({("geist_user", "workspace_key")}, "pre_workspace"),
        (
            {
                ("geist_user", "workspace_key"),
                ("user_settings", "default_local_artifact_id"),
            },
            "pre_local_artifact_and_workspace",
        ),
    ],
)
def test_real_metadata_recognizes_supported_pre_workspace_schemas(removed_columns, expected_kind):
    importlib.import_module("app.models.database")
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE mcp_oauth_connection"))

    with engine.begin() as connection:
        connection.execute(text("DROP TABLE mcp_server"))
        if ("geist_user", "workspace_key") in removed_columns:
            connection.execute(text("DROP INDEX ix_geist_user_workspace_key"))
            connection.execute(text("ALTER TABLE geist_user DROP COLUMN workspace_key"))
        if ("user_settings", "default_local_artifact_id") in removed_columns:
            connection.execute(
                text("ALTER TABLE user_settings DROP COLUMN default_local_artifact_id")
            )

    assert _classify_legacy_schema(Base.metadata, engine) == expected_kind


def test_real_metadata_recognizes_pre_mcp_schema():
    importlib.import_module("app.models.database")
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE mcp_oauth_connection"))

    with engine.begin() as connection:
        connection.execute(text("DROP TABLE mcp_server"))

    assert _classify_legacy_schema(Base.metadata, engine) == "pre_mcp"


@pytest.mark.parametrize("missing_permissions", [False, True])
@pytest.mark.parametrize("missing_mcp", [False, True])
def test_upgrade_adopts_pre_mcp_schema(tmp_path, missing_permissions, missing_mcp):
    original_config = DATABASE_CONFIG
    engine = configure_database(
        DatabaseConfig(
            provider="sqlite",
            database_url=f"sqlite:///{tmp_path / 'pre-mcp.sqlite3'}",
        )
    )
    importlib.import_module("app.models.database")
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE mcp_oauth_connection"))
    try:
        with engine.begin() as connection:
            if missing_mcp:
                connection.execute(text("DROP TABLE mcp_server"))
            if missing_permissions:
                connection.execute(text("ALTER TABLE user_settings DROP COLUMN agent_permissions"))

        upgrade_database()

        with engine.connect() as connection:
            assert set(MigrationContext.configure(connection).get_current_heads()) == {
                "9f38b614da31"
            }
            assert connection.execute(text("SELECT COUNT(*) FROM mcp_server")).scalar_one() == 0
    finally:
        Session.remove()
        engine.dispose()
        configure_database(original_config)


def test_versioned_compute_parent_upgrade_adds_permissions(tmp_path):
    original_config = DATABASE_CONFIG
    engine = configure_database(
        DatabaseConfig(
            provider="sqlite", database_url=f"sqlite:///{tmp_path / 'versioned-parent.sqlite3'}"
        )
    )
    importlib.import_module("app.models.database")
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE mcp_oauth_connection"))
    try:
        with engine.begin() as connection:
            connection.execute(text("ALTER TABLE user_settings DROP COLUMN agent_permissions"))
            connection.execute(text("ALTER TABLE user_settings DROP COLUMN agentic_mode_enabled"))
            connection.execute(text("DROP TABLE agent_goal"))
            connection.execute(text("DROP TABLE page_version"))
            connection.execute(text("DROP TABLE routine_delivery"))
            connection.execute(text("DROP TABLE agent_routine_run"))
            connection.execute(text("DROP TABLE agent_routine"))
        config = _alembic_config()
        command.stamp(config, "b2c5d7e9f1a3")
        upgrade_database()
        with engine.connect() as connection:
            assert set(MigrationContext.configure(connection).get_current_heads()) == {
                "9f38b614da31"
            }
            connection.execute(text("SELECT agent_permissions FROM user_settings"))
    finally:
        Session.remove()
        engine.dispose()
        configure_database(original_config)


def test_upgrade_adopts_combined_unversioned_legacy_schema(tmp_path):
    original_config = DATABASE_CONFIG
    engine = configure_database(
        DatabaseConfig(
            provider="sqlite",
            database_url=f"sqlite:///{tmp_path / 'legacy.sqlite3'}",
        )
    )
    importlib.import_module("app.models.database")
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE mcp_oauth_connection"))
    try:
        with engine.begin() as connection:
            connection.execute(text("ALTER TABLE user_settings DROP COLUMN llama_backend"))
            connection.execute(text("ALTER TABLE user_settings DROP COLUMN llama_gpu_device_ids"))
            connection.execute(text("DROP TABLE mcp_server"))
            connection.execute(text("DROP TABLE media_job"))
            connection.execute(text("ALTER TABLE user_settings DROP COLUMN image_model"))
            connection.execute(text("ALTER TABLE user_settings DROP COLUMN video_model"))
            connection.execute(text("ALTER TABLE memory_record DROP COLUMN source_message_id"))
            connection.execute(text("ALTER TABLE memory_record DROP COLUMN user_edited"))
            connection.execute(text("DROP INDEX ix_geist_user_workspace_key"))
            connection.execute(text("ALTER TABLE geist_user DROP COLUMN workspace_key"))
            connection.execute(
                text("ALTER TABLE user_settings DROP COLUMN default_local_artifact_id")
            )
            connection.execute(
                text(
                    "INSERT INTO geist_user "
                    "(user_id, username, name, email, password) "
                    "VALUES (52, 'custom-owner', 'Custom Workspace', "
                    "'custom@example.com', 'legacy-value')"
                )
            )

        upgrade_database()

        with engine.connect() as connection:
            assert set(MigrationContext.configure(connection).get_current_heads()) == {
                "9f38b614da31"
            }
            assert connection.execute(text("SELECT COUNT(*) FROM mcp_server")).scalar_one() == 0
            assert connection.execute(text("SELECT COUNT(*) FROM media_job")).scalar_one() == 0
            connection.execute(text("SELECT image_model, video_model FROM user_settings"))
            connection.execute(text("SELECT source_message_id, user_edited FROM memory_record"))
            row = connection.execute(
                text(
                    "SELECT user_id, workspace_key, email, password "
                    "FROM geist_user WHERE user_id = 52"
                )
            ).one()
            assert row == (52, "default", None, None)
    finally:
        Session.remove()
        engine.dispose()
        configure_database(original_config)


def test_one_off_migration_preserves_existing_disabled_routine(tmp_path):
    original_config = DATABASE_CONFIG
    engine = configure_database(
        DatabaseConfig(
            provider="sqlite", database_url=f"sqlite:///{tmp_path / 'routine-migration.sqlite3'}"
        )
    )
    importlib.import_module("app.models.database")
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE mcp_oauth_connection"))
    try:
        with engine.begin() as connection:
            connection.execute(
                text("INSERT INTO geist_user (user_id, workspace_key) VALUES (1, 'default')")
            )
            connection.execute(text("ALTER TABLE agent_routine DROP COLUMN run_once_requested"))
            connection.execute(
                text(
                    "INSERT INTO agent_routine (user_id, name, prompt, interval_minutes, enabled, next_run_at) VALUES (1, 'Existing', 'Keep this prompt', 60, 0, '2026-01-01 00:00:00')"
                )
            )
        config = _alembic_config()
        command.stamp(config, ["d4e7f9a1b3c5", LEGACY_AGENTIC_REVISION])
        command.upgrade(config, "head")
        with engine.connect() as connection:
            assert connection.execute(
                text(
                    "SELECT name, prompt, enabled, next_run_at, run_once_requested FROM agent_routine"
                )
            ).one() == ("Existing", "Keep this prompt", 0, "2026-01-01 00:00:00", 0)
            assert set(MigrationContext.configure(connection).get_current_heads()) == {
                "9f38b614da31"
            }
    finally:
        Session.remove()
        engine.dispose()
        configure_database(original_config)


def test_routine_outcome_upgrade_preserves_existing_schedule(tmp_path):
    original_config = DATABASE_CONFIG
    engine = configure_database(
        DatabaseConfig(provider="sqlite", database_url=f"sqlite:///{tmp_path / 'outcomes.sqlite3'}")
    )
    importlib.import_module("app.models.database")
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE mcp_oauth_connection"))
    try:
        with engine.begin() as connection:
            connection.execute(text("ALTER TABLE agent_routine DROP COLUMN last_status"))
            connection.execute(text("ALTER TABLE agent_routine DROP COLUMN last_error"))
            connection.execute(
                text("INSERT INTO geist_user (user_id, workspace_key) VALUES (1, 'default')")
            )
            connection.execute(
                text(
                    "INSERT INTO agent_routine (user_id, name, prompt, interval_minutes, "
                    "enabled, next_run_at, run_once_requested) VALUES "
                    "(1, 'Existing', 'Keep this prompt', 60, 0, '2026-01-01 00:00:00', 1)"
                )
            )
        config = _alembic_config()
        command.stamp(config, ["e5f8a0b2c4d6", LEGACY_AGENTIC_REVISION])
        command.upgrade(config, "head")
        with engine.connect() as connection:
            assert connection.execute(
                text(
                    "SELECT name, prompt, enabled, next_run_at, run_once_requested, "
                    "last_status, last_error FROM agent_routine"
                )
            ).one() == ("Existing", "Keep this prompt", 0, "2026-01-01 00:00:00", 1, None, None)
    finally:
        Session.remove()
        engine.dispose()
        configure_database(original_config)


def test_bare_alembic_upgrade_seeds_default_workspace(tmp_path):
    original_config = DATABASE_CONFIG
    engine = configure_database(
        DatabaseConfig(
            provider="sqlite",
            database_url=f"sqlite:///{tmp_path / 'bare-migration.sqlite3'}",
        )
    )
    importlib.import_module("app.models.database")
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE mcp_oauth_connection"))
    try:
        with engine.begin() as connection:
            connection.execute(text("ALTER TABLE user_settings DROP COLUMN llama_backend"))
            connection.execute(text("ALTER TABLE user_settings DROP COLUMN llama_gpu_device_ids"))
            connection.execute(text("ALTER TABLE user_settings DROP COLUMN agent_permissions"))
            connection.execute(text("DROP TABLE mcp_server"))
            connection.execute(text("DROP INDEX ix_geist_user_workspace_key"))
            connection.execute(text("ALTER TABLE geist_user DROP COLUMN workspace_key"))

        alembic_config = _alembic_config()
        # This fixture already contains the complete agentic sibling branch.
        command.stamp(alembic_config, LEGACY_AGENTIC_REVISION)
        command.upgrade(alembic_config, "head")

        with engine.connect() as connection:
            row = connection.execute(
                text("SELECT workspace_key, username, name, email, password " "FROM geist_user")
            ).one()
            assert row == ("default", None, "Local Workspace", None, None)
            assert set(MigrationContext.configure(connection).get_current_heads()) == {
                "9f38b614da31"
            }
            assert connection.execute(text("SELECT COUNT(*) FROM mcp_server")).scalar_one() == 0
    finally:
        Session.remove()
        engine.dispose()
        configure_database(original_config)


def test_upgrade_adopts_workspace_schema_missing_only_local_artifact(tmp_path):
    original_config = DATABASE_CONFIG
    engine = configure_database(
        DatabaseConfig(
            provider="sqlite",
            database_url=f"sqlite:///{tmp_path / 'branch-legacy.sqlite3'}",
        )
    )
    importlib.import_module("app.models.database")
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE mcp_oauth_connection"))
    try:
        with engine.begin() as connection:
            connection.execute(text("DROP TABLE mcp_server"))
            connection.execute(
                text("ALTER TABLE user_settings DROP COLUMN default_local_artifact_id")
            )

        upgrade_database()

        with engine.connect() as connection:
            assert set(MigrationContext.configure(connection).get_current_heads()) == {
                "9f38b614da31"
            }
            columns = {
                row[1] for row in connection.execute(text("PRAGMA table_info(user_settings)"))
            }
            assert "default_local_artifact_id" in columns
            assert (
                connection.execute(
                    text("SELECT COUNT(*) FROM geist_user WHERE workspace_key = 'default'")
                ).scalar_one()
                == 1
            )
            assert connection.execute(text("SELECT COUNT(*) FROM mcp_server")).scalar_one() == 0
    finally:
        Session.remove()
        engine.dispose()
        configure_database(original_config)


@pytest.fixture
def legacy_database(tmp_path):
    from app.models.database import database

    original_config = database.DATABASE_CONFIG
    path = tmp_path / "legacy.sqlite3"
    engine = configure_database(DatabaseConfig(provider="sqlite", database_url=f"sqlite:///{path}"))
    importlib.import_module("app.models.database")
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE mcp_oauth_connection"))
    try:
        yield path, engine
    finally:
        Session.remove()
        engine.dispose()
        configure_database(original_config)


@pytest.mark.parametrize("missing_artifact", [False, True])
@pytest.mark.parametrize("missing_compute", [False, True])
@pytest.mark.parametrize("main_schema", ["current", "pre_mcp", "pre_workspace"])
def test_legacy_adoption_preserves_data_and_backup(
    legacy_database, missing_artifact, missing_compute, main_schema
):
    from sqlalchemy import inspect

    from app.models.database.agent_goal import AgentGoal
    from app.models.database.geist_user import GeistUser
    from app.models.database.user_settings import UserSettings

    path, engine = legacy_database
    with engine.begin() as connection:
        connection.execute(GeistUser.__table__.insert().values(user_id=52, workspace_key="default"))
        connection.execute(
            UserSettings.__table__.insert().values(
                user_id=52,
                default_local_model="preserved-model",
                agentic_mode_enabled=False,
                agent_permissions={"mode": "require_approval"},
                llama_backend="gpu",
                llama_gpu_device_ids=["gpu-0"],
                default_local_artifact_id="preserved-artifact",
            )
        )
        connection.execute(
            AgentGoal.__table__.insert().values(
                goal_id="preserved-goal",
                user_id=52,
                run_id="preserved-run",
                objective="Preserve my work",
                max_turns=12,
                checkpoint_json='{"turns_used": 3}',
            )
        )
        if missing_artifact:
            connection.execute(
                text("ALTER TABLE user_settings DROP COLUMN default_local_artifact_id")
            )
        if missing_compute:
            connection.execute(text("ALTER TABLE user_settings DROP COLUMN llama_backend"))
            connection.execute(text("ALTER TABLE user_settings DROP COLUMN llama_gpu_device_ids"))
        if main_schema != "current":
            connection.execute(text("DROP TABLE mcp_server"))
        if main_schema == "pre_workspace":
            connection.execute(text("DROP INDEX ix_geist_user_workspace_key"))
            connection.execute(text("ALTER TABLE geist_user DROP COLUMN workspace_key"))

    with sqlite3.connect(path) as connection:
        original_dump = list(connection.iterdump())

    upgrade_database()

    _validate_legacy_schema(Base.metadata, engine)
    with engine.connect() as connection:
        assert MigrationContext.configure(connection).get_current_heads() == ("9f38b614da31",)
        assert connection.execute(text("SELECT user_id, workspace_key FROM geist_user")).one() == (
            52,
            "default",
        )
        settings = connection.execute(UserSettings.__table__.select()).mappings().one()
        assert settings["default_local_model"] == "preserved-model"
        assert settings["agentic_mode_enabled"] is False
        assert settings["agent_permissions"] == {"mode": "require_approval"}
        assert settings["llama_backend"] == (None if missing_compute else "gpu")
        assert settings["llama_gpu_device_ids"] == ([] if missing_compute else ["gpu-0"])
        assert settings["default_local_artifact_id"] == (
            None if missing_artifact else "preserved-artifact"
        )
        goal = connection.execute(AgentGoal.__table__.select()).mappings().one()
        assert goal["objective"] == "Preserve my work"
        assert goal["max_turns"] == 12
        assert goal["checkpoint_json"] == '{"turns_used": 3}'
        budget_column = next(
            column
            for column in inspect(connection).get_columns("agent_goal")
            if column["name"] == "max_turns"
        )
        assert budget_column["default"].strip("'\"") == "48"

    backup_path = path.with_suffix(".sqlite3.pre-upgrade.bak")
    with sqlite3.connect(backup_path) as connection:
        assert list(connection.iterdump()) == original_dump
    backup_bytes = backup_path.read_bytes()
    upgrade_database()
    assert backup_path.read_bytes() == backup_bytes
    with engine.connect() as connection:
        assert connection.execute(text("SELECT COUNT(*) FROM geist_user")).scalar_one() == 1
        assert connection.execute(text("SELECT COUNT(*) FROM agent_goal")).scalar_one() == 1


def test_upgrade_preserves_routine_runs_and_keeps_monitor_reference(legacy_database):
    from app.models.database.geist_user import GeistUser

    _, engine = legacy_database
    Base.metadata.create_all(engine)
    config = _alembic_config()
    command.stamp(config, "head")
    command.downgrade(config, "4d3ac1958b02")
    with engine.begin() as connection:
        connection.execute(GeistUser.__table__.insert().values(user_id=52, username="operator"))
        connection.execute(text(
            "INSERT INTO agent_routine (routine_id,user_id,name,prompt,interval_minutes,enabled,run_once_requested) "
            "VALUES (41,52,'Existing','Keep me',60,1,0)"
        ))
        connection.execute(text(
            "INSERT INTO agent_routine_run (run_id,routine_id,user_id,scheduled_for,started_at,status) "
            "VALUES (11,41,52,CURRENT_TIMESTAMP,CURRENT_TIMESTAMP,'succeeded')"
        ))
    upgrade_database()
    upgrade_database()
    with engine.connect() as connection:
        assert connection.execute(text(
            "SELECT prompt,scheduled_count,approval_status,max_turns FROM agent_routine WHERE routine_id=41"
        )).one() == ("Keep me", 0, "approved", 8)
        assert connection.execute(text(
            "SELECT status,skill_revision FROM agent_routine_run WHERE run_id=11"
        )).one() == ("succeeded", None)
        assert not connection.execute(text("PRAGMA foreign_key_check")).all()
        assert any(row[3]=="predecessor_routine_id" and row[6]=="RESTRICT"
                   for row in connection.execute(text("PRAGMA foreign_key_list(agent_routine)")))


def test_adopts_complete_unversioned_pre_media_database(legacy_database):
    _, engine = legacy_database
    Base.metadata.create_all(engine)
    config = _alembic_config()
    command.stamp(config, "head")
    command.downgrade(config, "b5d7f9a1c3e6")
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE alembic_version"))
    assert _classify_legacy_schema(Base.metadata, engine) == "pre_routine_run_history"
    upgrade_database()
    with engine.connect() as connection:
        connection.execute(text("SELECT id FROM media_job"))
        connection.execute(text("SELECT image_model, video_model FROM user_settings"))
        connection.execute(text("SELECT source_message_id, user_edited FROM memory_record"))
        connection.execute(text("SELECT run_id FROM agent_routine_run"))
        connection.execute(
            text("SELECT cron_expression, timezone, agent_type, model FROM agent_routine")
        )


def test_unversioned_pre_routine_run_history_schema_not_classified_as_current(legacy_database):
    _, engine = legacy_database
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE agent_routine_run"))
        for column in ("cron_expression", "timezone", "agent_type", "model"):
            connection.execute(text(f"ALTER TABLE agent_routine DROP COLUMN {column}"))

    assert _classify_legacy_schema(Base.metadata, engine) == "pre_routine_run_history"
    with pytest.raises(RuntimeError, match="agent_routine_run"):
        _validate_legacy_schema(Base.metadata, engine)

    upgrade_database()
    _validate_legacy_schema(Base.metadata, engine)
    with engine.connect() as connection:
        assert set(MigrationContext.configure(connection).get_current_heads()) == {"9f38b614da31"}
        assert connection.execute(text("SELECT COUNT(*) FROM agent_routine_run")).scalar_one() == 0


def test_unversioned_partial_routine_run_history_gap_is_rejected(legacy_database):
    _, engine = legacy_database
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE agent_routine_run"))

    with pytest.raises(RuntimeError, match="agent_routine_run"):
        _classify_legacy_schema(Base.metadata, engine)


@pytest.mark.parametrize("unsupported_gap", ["llama_backend", "agent_goal", "media_job"])
def test_legacy_adoption_rejects_unrecognized_gaps_without_mutating(
    legacy_database, unsupported_gap
):
    path, engine = legacy_database
    with engine.begin() as connection:
        connection.execute(text("ALTER TABLE user_settings DROP COLUMN default_local_artifact_id"))
        if unsupported_gap in {"agent_goal", "media_job"}:
            connection.execute(text(f"DROP TABLE {unsupported_gap}"))
        else:
            connection.execute(text(f"ALTER TABLE user_settings DROP COLUMN {unsupported_gap}"))
    with sqlite3.connect(path) as connection:
        original_dump = list(connection.iterdump())

    with pytest.raises(RuntimeError, match=unsupported_gap):
        upgrade_database()

    with sqlite3.connect(path) as connection:
        assert list(connection.iterdump()) == original_dump
    with sqlite3.connect(path.with_suffix(".sqlite3.pre-upgrade.bak")) as connection:
        assert list(connection.iterdump()) == original_dump


def test_legacy_adoption_aborts_before_writes_if_backup_fails(legacy_database, monkeypatch):
    path, engine = legacy_database
    with engine.begin() as connection:
        connection.execute(text("ALTER TABLE user_settings DROP COLUMN default_local_artifact_id"))
    with sqlite3.connect(path) as connection:
        original_dump = list(connection.iterdump())

    def fail_backup(*args):
        raise OSError("Backup destination unavailable")

    monkeypatch.setattr("app.database_upgrade._backup_sqlite_database", fail_backup)
    with pytest.raises(OSError, match="Backup destination unavailable"):
        upgrade_database()
    with sqlite3.connect(path) as connection:
        assert list(connection.iterdump()) == original_dump


@pytest.mark.parametrize("versioned", [False, True])
def test_upgrade_adds_oauth_table_and_preserves_mcp_configuration(tmp_path, versioned):
    original_config = DATABASE_CONFIG
    engine = configure_database(
        DatabaseConfig(
            provider="sqlite",
            database_url=f"sqlite:///{tmp_path / 'oauth-upgrade.sqlite3'}",
        )
    )
    importlib.import_module("app.models.database")
    Base.metadata.create_all(engine)
    try:
        with engine.begin() as connection:
            connection.execute(text("DROP TABLE mcp_oauth_connection"))
            connection.execute(
                text(
                    "INSERT INTO geist_user (user_id, workspace_key, name) VALUES (1, 'default', 'Workspace')"
                )
            )
            connection.execute(
                text(
                    "INSERT INTO mcp_server (mcp_server_id, workspace_id, name, transport, url, enabled, timeout_seconds) VALUES (5, 1, 'gmail', 'http', 'https://gmailmcp.googleapis.com/mcp/v1', 0, 30)"
                )
            )
        if versioned:
            command.stamp(_alembic_config(), "b9c2d4e6f8a0")
        else:
            assert _classify_legacy_schema(Base.metadata, engine) == "pre_oauth"
        upgrade_database()
        with engine.connect() as connection:
            assert (
                connection.execute(
                    text("SELECT name FROM mcp_server WHERE mcp_server_id = 5")
                ).scalar_one()
                == "gmail"
            )
            assert (
                connection.execute(text("SELECT COUNT(*) FROM mcp_oauth_connection")).scalar_one()
                == 0
            )
    finally:
        Session.remove()
        engine.dispose()
        configure_database(original_config)


@pytest.mark.parametrize("versioned", [False, True])
def test_upgrade_preserves_existing_oauth_connection(legacy_database, versioned):
    from app.models.database.mcp_oauth import McpOAuthConnection

    _, engine = legacy_database
    McpOAuthConnection.__table__.create(engine)
    with engine.begin() as connection:
        connection.execute(
            text("INSERT INTO geist_user (user_id, workspace_key) VALUES (1, 'default')")
        )
        connection.execute(
            text(
                "INSERT INTO mcp_server (mcp_server_id, workspace_id, name, transport, url, enabled, timeout_seconds) "
                "VALUES (5, 1, 'gmail', 'http', 'https://gmailmcp.googleapis.com/mcp/v1', 0, 30)"
            )
        )
        connection.execute(
            McpOAuthConnection.__table__.insert().values(
                mcp_server_id=5,
                provider="google",
                endpoint="https://gmailmcp.googleapis.com/mcp/v1",
                client_id="test-client",
                credential_id="a" * 32,
            )
        )
        if versioned:
            # Reproduce this PR's original schema before the main branch merge.
            connection.execute(text("DROP TABLE agent_goal"))
            connection.execute(text("DROP TABLE page_version"))
            connection.execute(text("DROP TABLE routine_delivery"))
            connection.execute(text("DROP TABLE agent_routine_run"))
            connection.execute(text("DROP TABLE agent_routine"))
            for column in (
                "llama_backend",
                "llama_gpu_device_ids",
                "agent_permissions",
                "agentic_mode_enabled",
                "llama_allow_system_ram",
            ):
                connection.execute(text(f"ALTER TABLE user_settings DROP COLUMN {column}"))
        else:
            connection.execute(
                text("ALTER TABLE user_settings DROP COLUMN default_local_artifact_id")
            )
    if versioned:
        command.stamp(_alembic_config(), "d8f0a2b4c6e8")

    upgrade_database()
    upgrade_database()

    _validate_legacy_schema(Base.metadata, engine)
    with engine.connect() as connection:
        assert MigrationContext.configure(connection).get_current_heads() == ("9f38b614da31",)
        assert connection.execute(
            text("SELECT provider, client_id, credential_id FROM mcp_oauth_connection")
        ).one() == ("google", "test-client", "a" * 32)


def test_routine_cron_and_run_history_upgrade_preserves_existing_routines(tmp_path):
    original_config = DATABASE_CONFIG
    engine = configure_database(
        DatabaseConfig(
            provider="sqlite",
            database_url=f"sqlite:///{tmp_path / 'routine-cron-upgrade.sqlite3'}",
        )
    )
    importlib.import_module("app.models.database")
    Base.metadata.create_all(engine)
    try:
        with engine.begin() as connection:
            connection.execute(text("DROP TABLE agent_routine_run"))
            for column in ("cron_expression", "timezone", "agent_type", "model"):
                connection.execute(text(f"ALTER TABLE agent_routine DROP COLUMN {column}"))
            connection.execute(
                text("INSERT INTO geist_user (user_id, workspace_key) VALUES (1, 'default')")
            )
            connection.execute(
                text(
                    "INSERT INTO agent_routine "
                    "(user_id, name, prompt, interval_minutes, enabled, run_once_requested) "
                    "VALUES (1, 'Legacy interval', 'Keep working', 30, 1, 0)"
                )
            )
        config = _alembic_config()
        command.stamp(config, "c9f42a1e80bd")
        command.upgrade(config, "head")

        with engine.connect() as connection:
            assert set(MigrationContext.configure(connection).get_current_heads()) == {
                "9f38b614da31"
            }
            assert connection.execute(
                text(
                    "SELECT name, prompt, interval_minutes, cron_expression, timezone, "
                    "agent_type, model FROM agent_routine"
                )
            ).one() == ("Legacy interval", "Keep working", 30, None, "UTC", None, None)
            assert (
                connection.execute(text("SELECT COUNT(*) FROM agent_routine_run")).scalar_one() == 0
            )
    finally:
        Session.remove()
        engine.dispose()
        configure_database(original_config)
