import contextlib

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models.database.database import SessionLocal
from app.models.database.geist_user import ensure_default_workspace
from app.models.database.workflow import Workflow, WorkflowStep
from tests.database.test_job_queue import sqlite_database as sqlite_database


@pytest.fixture
def client(test_workspace):
    """Test client fixture."""
    return TestClient(
        app,
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 50000),
    )


@pytest.fixture
def db_session(request):
    """Database session fixture."""
    request.getfixturevalue("sqlite_database")
    session = SessionLocal()
    try:
        yield session
    finally:
        # Handle any pending rollback
        with contextlib.suppress(Exception):
            session.rollback()

        # Clean up created workflows.
        try:
            session.query(WorkflowStep).delete()
            session.query(Workflow).delete()
            session.commit()
        except Exception:
            session.rollback()
        finally:
            session.close()


@pytest.fixture
def test_workspace(db_session):
    """Return the singleton workspace used by workflow ownership checks."""
    return ensure_default_workspace()


@pytest.fixture
def auth_headers():
    """Loopback requests authenticate without a configured operator token."""
    return {}


def test_create_workflow(client, auth_headers):
    """Test creating a new workflow."""
    workflow_data = {
        "name": "Test Workflow",
        "steps": [
            {
                "step_name": "Test Step",
                "step_description": "Test Description",
                "step_status": "pending",
                "display_x": 100,
                "display_y": 100,
                "command_str": "test_command",
                "step_type": "custom",
            }
        ],
    }

    response = client.post("/api/v1/workflows/", json=workflow_data, headers=auth_headers)
    assert response.status_code == 201
    data = response.json()
    assert data["name"] == workflow_data["name"]
    assert len(data["steps"]) == 1
    assert data["steps"][0]["step_name"] == workflow_data["steps"][0]["step_name"]


def test_list_workflows(client, auth_headers, test_workspace, db_session):
    """Test listing workflows for the workspace."""
    # Create test workflows
    workflow1 = Workflow(name="Workflow 1", user_id=test_workspace.workspace_id)
    workflow2 = Workflow(name="Workflow 2", user_id=test_workspace.workspace_id)
    db_session.add_all([workflow1, workflow2])
    db_session.commit()

    # Debug: Verify workflows were created
    created_workflows = (
        db_session.query(Workflow).filter_by(user_id=test_workspace.workspace_id).all()
    )
    print(f"Created workflows: {[(w.workflow_id, w.name, w.user_id) for w in created_workflows]}")
    print(f"Auth headers: {auth_headers}")
    print(f"Test workspace ID: {test_workspace.workspace_id}")

    response = client.get("/api/v1/workflows/", headers=auth_headers)
    print(f"Response status: {response.status_code}")
    print(f"Response body: {response.text}")

    assert response.status_code == 200
    data = response.json()
    assert len(data) == 2
    assert {w["name"] for w in data} == {"Workflow 1", "Workflow 2"}


def test_get_workflow(client, auth_headers, test_workspace, db_session):
    """Test retrieving a specific workflow."""
    # Create test workflow
    workflow = Workflow(name="Test Workflow", user_id=test_workspace.workspace_id)
    db_session.add(workflow)
    db_session.commit()

    response = client.get(f"/api/v1/workflows/{workflow.workflow_id}", headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "Test Workflow"
    assert data["workflow_id"] == workflow.workflow_id


def test_update_workflow(client, auth_headers, test_workspace, db_session):
    """Test updating a workflow."""
    # Create test workflow
    workflow = Workflow(name="Original Name", user_id=test_workspace.workspace_id)
    db_session.add(workflow)
    db_session.commit()

    update_data = {
        "name": "Updated Name",
        "steps": [
            {
                "step_name": "New Step",
                "step_description": "New Description",
                "step_status": "pending",
                "display_x": 200,
                "display_y": 200,
                "command_str": "new_command",
                "step_type": "custom",
            }
        ],
    }

    response = client.put(
        f"/api/v1/workflows/{workflow.workflow_id}", json=update_data, headers=auth_headers
    )
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "Updated Name"
    assert len(data["steps"]) == 1
    assert data["steps"][0]["step_name"] == "New Step"


def test_delete_workflow(client, auth_headers, test_workspace, db_session):
    """Test deleting a workflow."""
    # Create test workflow
    workflow = Workflow(name="To Delete", user_id=test_workspace.workspace_id)
    db_session.add(workflow)
    db_session.commit()

    response = client.delete(f"/api/v1/workflows/{workflow.workflow_id}", headers=auth_headers)
    assert response.status_code == 204

    # Verify workflow is deleted
    deleted_workflow = (
        db_session.query(Workflow).filter_by(workflow_id=workflow.workflow_id).first()
    )
    assert deleted_workflow is None


def test_get_nonexistent_workflow(client, auth_headers):
    """Test retrieving a non-existent workflow."""
    response = client.get("/api/v1/workflows/99999", headers=auth_headers)
    assert response.status_code == 404


@pytest.mark.parametrize("background", [False, True])
def test_run_matches_persisted_completion_and_rejects_draft(client, db_session, background):
    from app.models.database.job import get_job
    from app.models.database.workflow import WorkflowRun
    from app.services.job_queue import JobWorker

    trigger = {"step_name": "Start", "step_type": "trigger"}
    draft = {"name": "Draft", "steps": [trigger, {"step_name": "Write", "step_type": "llm"}]}
    created = client.post("/api/v1/workflows/", json=draft)
    assert created.status_code == 201
    url = "/api/v1/workflows/" + str(created.json()["workflow_id"])
    blocked = client.post(url + "/run", params={"background": background})
    assert blocked.status_code == 400
    assert "Write (llm)" in blocked.json()["detail"]
    assert db_session.query(WorkflowRun).count() == 0
    assert client.put(url, json={"steps": [trigger]}).status_code == 200
    result = client.post(url + "/run", params={"background": background}).json()
    if background:
        assert result["status"] == "queued"
        assert JobWorker().run_once()
        job = get_job(result["job_id"])
        assert job.status == "succeeded"
        result = job.to_dict()["result"]
    stored = db_session.get(WorkflowRun, result["run_id"])
    assert result["status"] == stored.status == "completed"
    assert stored.completed_at is not None
    assert stored.output_data["step_name"] == "Start"
