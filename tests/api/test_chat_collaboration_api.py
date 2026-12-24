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
from app.security.operator import (
    OPERATOR_AUTHENTICATION_SCHEME,
    OperatorCapability,
    OperatorPrincipal,
)
from app.services import chat_artifacts, chat_collaboration
from app.services.chat_collaboration import SHARE_TOKEN_SCHEME
from app.services.chat_events import chat_event_broker
from app.services.chat_orchestrator import ChatStreamEvent, RunControlRegistry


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


def test_owner_and_collaborator_share_and_edit_artifacts(collab_api, monkeypatch) -> None:
    client, chat1_id, chat2_id = collab_api

    # Owner-only role allowlist rejects elevated roles with 422.
    bad_role = client.post(
        f"/api/v1/chats/{chat1_id}/participants",
        json={"pitchblend_sub": "pb_owner_wannabe", "display_name": "Bad", "role": "owner"},
    )
    assert bad_role.status_code == 422

    invite = client.post(
        f"/api/v1/chats/{chat1_id}/participants",
        json={"pitchblend_sub": "pb_alice", "display_name": "Alice"},
    )
    assert invite.status_code == 201
    token = invite.json()["share_token"]
    alice_headers = {"Authorization": f"{SHARE_TOKEN_SCHEME} {token}"}

    # Collaborator cannot invite or revoke participants.
    assert (
        client.post(
            f"/api/v1/chats/{chat1_id}/participants",
            headers=alice_headers,
            json={"pitchblend_sub": "pb_eve", "display_name": "Eve"},
        ).status_code
        == 403
    )
    assert (
        client.delete(
            f"/api/v1/chats/{chat1_id}/participants/pb_alice",
            headers=alice_headers,
        ).status_code
        == 403
    )

    published: list[tuple[int, str, dict]] = []
    original_publish = chat_event_broker.publish

    def _capture_publish(cid: int, event_type: str, payload: dict):
        published.append((cid, event_type, payload))
        return original_publish(cid, event_type, payload)

    monkeypatch.setattr(chat_event_broker, "publish", _capture_publish)

    # Owner creates an artifact; collaborator can read, search, and update it by default.
    created = client.post(
        f"/api/v1/chats/{chat1_id}/artifacts",
        json={"title": "Design Doc", "content": "Initial architecture", "kind": "markdown"},
    )
    assert created.status_code == 201
    artifact_id = created.json()["artifact"]["artifact_id"]

    # artifact_updated SSE event omits decrypted plaintext content.
    created_events = [p for _, et, p in published if et == "artifact_updated" and p.get("action") == "created"]
    assert created_events
    assert "content" not in created_events[-1]["artifact"]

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

    # Empty patch payload is rejected with 422.
    empty_patch = client.patch(
        f"/api/v1/chats/{chat1_id}/artifacts/{artifact_id}",
        headers=alice_headers,
        json={"expected_version": 2},
    )
    assert empty_patch.status_code == 422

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

    # Revoking a participant disconnects their live SSE streams.
    disconnected: list[tuple[int, str]] = []
    monkeypatch.setattr(
        chat_event_broker,
        "disconnect_participant",
        lambda cid, sub: disconnected.append((cid, sub)) or 1,
    )
    revoked = client.delete(f"/api/v1/chats/{chat1_id}/participants/pb_alice")
    assert revoked.status_code == 200
    assert disconnected == [(chat1_id, "pb_alice")]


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


def test_any_turn_endpoint_starts_detached_run_and_guards_concurrent_start(
    collab_api, monkeypatch
) -> None:
    client, chat1_id, _chat2_id = collab_api
    invite = client.post(
        f"/api/v1/chats/{chat1_id}/participants",
        json={"pitchblend_sub": "pb_alice", "display_name": "Alice"},
    )
    alice_headers = {"Authorization": f"{SHARE_TOKEN_SCHEME} {invite.json()['share_token']}"}

    from app import main as main_module

    controls = RunControlRegistry()
    monkeypatch.setattr(main_module, "run_controls", controls)

    observed_kwargs: list[dict] = []

    def fake_stream(params, *, chat_id=None, author=None, shared_chat=None, run_id=None):
        observed_kwargs.append(
            {
                "chat_id": chat_id,
                "author": author,
                "shared_chat": shared_chat,
                "run_id": run_id,
            }
        )
        controls.start(run_id, workspace_id=1, cancellation=threading.Event(), chat_id=chat_id)
        try:
            yield ChatStreamEvent("run_started", {"run_id": run_id, "chat_id": chat_id})
            yield ChatStreamEvent("delta", {"text": "ok"})
            yield ChatStreamEvent("final", {"message": ["ok"], "run_id": run_id})
        finally:
            controls.finish(run_id)

    monkeypatch.setattr(main_module, "stream_chat_events", fake_stream)

    started = client.post(
        f"/api/v1/chats/{chat1_id}/turns",
        headers=alice_headers,
        json={"prompt": "Draft a release plan"},
    )
    assert started.status_code == 200
    body = started.json()
    assert body["mode"] == "started"
    assert body["status"] == "running"
    assert body["shared"] is True
    assert observed_kwargs and body["run_id"] == observed_kwargs[0]["run_id"]

    # If a turn is already reserved/starting, a second concurrent start gets 409 Conflict.
    reserved_id, was_reserved = controls.reserve_or_get_active(chat1_id, workspace_id=1)
    assert was_reserved is True
    try:
        conflict = client.post(
            f"/api/v1/chats/{chat1_id}/turns",
            headers=alice_headers,
            json={"prompt": "Second simultaneous turn"},
        )
        assert conflict.status_code == 409
    finally:
        controls.release_reservation(chat1_id, workspace_id=1, run_id=reserved_id)


def test_run_instruction_authorization_for_chat_scoped_and_limited_operators(
    collab_api, monkeypatch
) -> None:
    client, chat1_id, chat2_id = collab_api
    invite = client.post(
        f"/api/v1/chats/{chat1_id}/participants",
        json={"pitchblend_sub": "pb_alice", "display_name": "Alice"},
    )
    alice_headers = {"Authorization": f"{SHARE_TOKEN_SCHEME} {invite.json()['share_token']}"}

    from app import main as main_module

    controls = RunControlRegistry()
    controls.start("run_chat_1", workspace_id=1, cancellation=threading.Event(), chat_id=chat1_id)
    controls.start("run_chat_2", workspace_id=1, cancellation=threading.Event(), chat_id=chat2_id)
    monkeypatch.setattr(main_module, "run_controls", controls)

    full_app = main_module.create_app()
    full_client = TestClient(full_app)

    # Chat-scoped collaborator can steer an active run in their own chat.
    own_run = full_client.post(
        "/agent/runs/run_chat_1/instructions",
        headers=alice_headers,
        json={"instruction_id": "i1", "text": "Stay focused on chat 1"},
    )
    assert own_run.status_code == 200
    assert own_run.json()["instruction"]["author"]["display_name"] == "Alice"

    # Chat-scoped collaborator gets 403 for runs in another chat or nonexistent runs.
    other_run = full_client.post(
        "/agent/runs/run_chat_2/instructions",
        headers=alice_headers,
        json={"instruction_id": "i2", "text": "Cross-chat steer attempt"},
    )
    assert other_run.status_code == 403

    missing_run = full_client.post(
        "/agent/runs/run_does_not_exist/instructions",
        headers=alice_headers,
        json={"instruction_id": "i3", "text": "Missing run"},
    )
    assert missing_run.status_code == 403

    # Non-scoped operator lacking TOOLS_EXECUTE is still rejected with 403.
    limited_principal = OperatorPrincipal(
        subject="limited-op",
        authentication_method="wrapper-token",
        workspace_id=1,
        is_loopback=False,
        capabilities=frozenset({OperatorCapability.WORKSPACE_READ}),
    )
    full_app.dependency_overrides[main_module.get_operator_principal] = lambda: limited_principal
    monkeypatch.setattr(
        "app.security.middleware.authenticate_operator",
        lambda _conn: limited_principal,
    )
    try:
        denied = full_client.post(
            "/agent/runs/run_chat_1/instructions",
            json={"instruction_id": "i4", "text": "No tool capability"},
        )
        assert denied.status_code == 403
    finally:
        full_app.dependency_overrides.clear()
