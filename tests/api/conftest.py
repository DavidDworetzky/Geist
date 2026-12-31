import importlib

import pytest
from fastapi.testclient import TestClient

from app.models.database.database import Base, Session, SessionLocal, configure_database
from app.models.database.database_config import DatabaseConfig
from app.models.database.geist_user import GeistUser
from app.services.tool_approvals import ToolApprovalRegistry


@pytest.fixture
def workspace_client(tmp_path, monkeypatch):
    from app import main
    from app.models.database import database

    original = database.DATABASE_CONFIG
    engine = configure_database(
        DatabaseConfig(provider="sqlite", database_url=f"sqlite:///{tmp_path / 'api.sqlite3'}")
    )
    importlib.import_module("app.models.database")
    Base.metadata.create_all(engine)
    with SessionLocal() as session:
        session.add_all(
            [
                GeistUser(user_id=1, workspace_key="default"),
                GeistUser(user_id=2, workspace_key="other"),
            ]
        )
        session.commit()
    monkeypatch.setenv("GEIST_OPERATOR_TOKEN", "test-operator-token-not-secret-123456789")
    monkeypatch.setenv("GEIST_JOB_WORKER_ENABLED", "0")
    monkeypatch.setattr(main, "tool_approval_registry", ToolApprovalRegistry())
    monkeypatch.setattr(main.routine_scheduler, "enabled", False)
    try:
        with TestClient(
            main.create_app(),
            client=("127.0.0.1", 50000),
            headers={"Authorization": "GeistOperator test-operator-token-not-secret-123456789"},
        ) as test_client:
            yield test_client
    finally:
        Session.remove()
        engine.dispose()
        configure_database(original)
