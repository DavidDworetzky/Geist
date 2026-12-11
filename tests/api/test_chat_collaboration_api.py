"""API tests for collaborative sharing, any-turn steering, and shared local artifacts."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1.endpoints.chat_collaboration import router as chat_collaboration_router
from app.models.database.chat_session import ChatSession
from app.models.database.database import Base
from app.models.database.geist_user import GeistUser
from app.security import operator
from app.security.middleware import OperatorAuthenticationMiddleware
from app.security.operator import OPERATOR_AUTHENTICATION_SCHEME
from app.services import chat_artifacts, chat_collaboration
from app.services.chat_collaboration import SHARE_TOKEN_SCHEME
from app.services.chat_orchestrator import RunControlRegistry


def _utcnow_naive() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


@pytest.fixture
def collab_api(tmp_path, monkeypatch):
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'collab_api.db'}")
    Base.metadata.create_all(bind=engine)
    session_factory = sa.orm.sessionmaker(bind=engine)
    monkeypatch.setattr(chat_collaboration, "SessionLocal", session_factory)
    monkeypatch.setattr(chat_artifacts, "SessionLocal", session_factory)
    monkeypatch.setenv("GEIST_SHARE_TOKEN_SECRET", "api-test-share-secret-0123456789")
    operator_token = "o" * 43
    monkeypatch.setenv("GEIST_OPERATOR_TOKEN", operator_token)
    monkeypatch.delenv("GEIST_OPERATOR_TOKEN_FILE", raising=False)
    monkeypatch.setattr(
        operator,
        "get_default_workspace",
        lambda: SimpleNamespace(workspace_id=1),
    )

    with session_factory() as session:
        user = GeistUser(username="default", email="default@local", password="")
        session.add(user)
        session.flush()
        chat1 = ChatSession(
            chat_history="[]",
            create_date=_utcnow_naive(),
            update_date=_utcnow_naive(),
            user_id=user.user_id,
        )
        chat2 = ChatSession(
            chat_history="[]",
            create_date=_utcnow_naive(),
            update_date=_utcnow_naive(),
            user_id=user.user_id,
        )
        session.add_all([chat1, chat2])
        session.commit()
        chat1_id = int(chat1.chat_session_id)
        chat2_id = int(chat2.chat_session_id)

    app = FastAPI()
    app.add_middleware(OperatorAuthenticationMiddleware)
    app.include_router(chat_collaboration_router, prefix="/api/v1/chats")
    client = TestClient(
        app,
        headers={"Authorization": f"{OPERATOR_AUTHENTICATION_SCHEME} {operator_token}"},
    )
    return client, chat1_id, chat2_id


def test_owner_and_collaborator_share_and_edit_artifacts(collab_api) -> None:
    client, chat1_id, chat2_id = collab_api

    invite = client.post(
        f"/api/v1/chats/{chat1_id}/participants",
        json={"pitchblend_sub": "pb_alice", "display_name": "Alice"},
    )
    assert invite.status_code == 201
    token = invite.json()["share_token"]
    alice_headers = {"Authorization": f"{SHARE_TOKEN_SCHEME} {token}"}

    # Collaborator cannot invite another participant.
    assert (
        client.post(
            f"/api/v1/chats/{chat1_id}/participants",
            headers=alice_headers,
            json={"pitchblend_sub": "pb_eve", "display_name": "Eve"},
        ).status_code
        == 403
    )

    # Owner creates an artifact; collaborator can read, search, and update it by default.
    created = client.post(
        f"/api/v1/chats/{chat1_id}/artifacts",
        json={"title": "Design Doc", "content": "Initial architecture", "kind": "markdown"},
    )
    assert created.status_code == 201
    artifact_id = created.json()["artifact"]["artifact_id"]

    search = client.get(
        f"/api/v1/chats/{chat1_id}/artifacts/search",
        params={"q": "architecture"},
        headers=alice_headers,
    )
    assert search.status_code == 200
    assert len(search.json()["matches"]) == 1

    patched = client.patch(
        f"/api/v1/chats/{chat1_id}/artifacts/{artifact_id}",
        headers=alice_headers,
        json={"content": "Updated by Alice", "expected_version": 1},
    )
    assert patched.status_code == 200
    assert patched.json()["artifact"]["version"] == 2
    assert patched.json()["artifact"]["updated_by_name"] == "Alice"

    # Stale version returns 409 Conflict.
    stale = client.patch(
        f"/api/v1/chats/{chat1_id}/artifacts/{artifact_id}",
        json={"content": "Stale owner edit", "expected_version": 1},
    )
    assert stale.status_code == 409

    # Collaborator is blocked from chat 2.
    assert (
        client.get(f"/api/v1/chats/{chat2_id}/artifacts", headers=alice_headers).status_code == 403
    )


def test_any_turn_endpoint_steers_active_run_with_author(collab_api, monkeypatch) -> None:
    client, chat1_id, _chat2_id = collab_api
    invite = client.post(
        f"/api/v1/chats/{chat1_id}/participants",
        json={"pitchblend_sub": "pb_alice", "display_name": "Alice"},
    )
    alice_headers = {"Authorization": f"{SHARE_TOKEN_SCHEME} {invite.json()['share_token']}"}

    from app import main as main_module

    controls = RunControlRegistry()
    controls.start(
        "run_active_1",
        workspace_id=1,
        cancellation=threading.Event(),
        chat_id=chat1_id,
    )
    monkeypatch.setattr(main_module, "run_controls", controls)

    response = client.post(
        f"/api/v1/chats/{chat1_id}/turns",
        headers=alice_headers,
        json={"prompt": "Please also update the artifact with rollout steps"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "steered"
    assert body["run_id"] == "run_active_1"
    assert body["instruction"]["author"]["display_name"] == "Alice"
