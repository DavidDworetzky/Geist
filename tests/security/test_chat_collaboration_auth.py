"""Security and auth-ceiling tests for chat-scoped Pitchblend collaborator tokens."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

from app.models.database.chat_session import ChatSession
from app.models.database.database import Base
from app.models.database.geist_user import GeistUser
from app.security import operator
from app.security.middleware import OperatorAuthenticationMiddleware
from app.security.operator import (
    OperatorCapability,
    get_operator_principal,
    require_chat_access,
    require_workspace_operator,
)
from app.services import chat_collaboration
from app.services.chat_collaboration import (
    SHARE_TOKEN_SCHEME,
    is_chat_shared,
    mint_chat_share_token,
    revoke_chat_participant,
    share_chat_with_participant,
    verify_chat_share_token,
)


def _utcnow_naive() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


@pytest.fixture
def collab_db(tmp_path, monkeypatch):
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'collab_auth.db'}")
    Base.metadata.create_all(bind=engine)
    session_factory = sa.orm.sessionmaker(bind=engine)
    monkeypatch.setattr(chat_collaboration, "SessionLocal", session_factory)
    monkeypatch.setenv("GEIST_SHARE_TOKEN_SECRET", "test-share-secret-value-0123456789")
    monkeypatch.delenv("GEIST_OPERATOR_TOKEN", raising=False)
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
            memory_enabled=True,
        )
        chat2 = ChatSession(
            chat_history="[]",
            create_date=_utcnow_naive(),
            update_date=_utcnow_naive(),
            user_id=user.user_id,
            memory_enabled=True,
        )
        session.add_all([chat1, chat2])
        session.commit()
        return session_factory, int(chat1.chat_session_id), int(chat2.chat_session_id)


def _request(path: str, authorization: str | None = None, client_host: str = "198.51.100.10"):
    headers = []
    if authorization is not None:
        headers.append((b"authorization", authorization.encode("latin-1")))
    return Request(
        {
            "type": "http",
            "method": "GET",
            "scheme": "http",
            "path": path,
            "headers": headers,
            "client": (client_host, 43210),
            "server": ("127.0.0.1", 5001),
        }
    )


def test_share_disables_workspace_memory_and_authenticates_collaborator(collab_db) -> None:
    session_factory, chat1_id, _chat2_id = collab_db
    assert not is_chat_shared(chat1_id)

    participant, token = share_chat_with_participant(
        chat1_id,
        pitchblend_sub="pb_alice",
        display_name="Alice",
        added_by_sub="pb_owner",
    )
    assert participant.role == "collaborator"
    assert is_chat_shared(chat1_id)

    with session_factory() as session:
        stored_chat = (
            session.query(ChatSession)
            .filter(ChatSession.chat_session_id == chat1_id)
            .one()
        )
        assert stored_chat.memory_enabled is False

    principal = get_operator_principal(
        _request(
            f"/api/v1/chats/{chat1_id}/artifacts",
            authorization=f"{SHARE_TOKEN_SCHEME} {token}",
        )
    )
    assert principal.is_chat_scoped is True
    assert principal.is_chat_owner is False
    assert principal.scoped_chat_id == chat1_id
    assert principal.actor_sub == "pb_alice"
    assert principal.actor_name == "Alice"
    assert not principal.has_capability(OperatorCapability.TOOLS_EXECUTE)
    assert not principal.has_capability(OperatorCapability.SETTINGS_WRITE)
    assert principal.can_access_chat(chat1_id)
    assert not principal.can_access_chat(chat1_id + 1)

    with pytest.raises(HTTPException) as exc:
        require_workspace_operator(principal)
    assert exc.value.status_code == 403

    with pytest.raises(HTTPException) as exc2:
        require_chat_access(chat1_id + 1, principal)
    assert exc2.value.status_code == 403


def test_revoked_or_tampered_share_token_fails_closed(collab_db) -> None:
    _session_factory, chat1_id, _chat2_id = collab_db
    participant, token = share_chat_with_participant(
        chat1_id,
        pitchblend_sub="pb_bob",
        display_name="Bob",
    )

    assert verify_chat_share_token(token + "tamper") is None
    with pytest.raises(HTTPException) as exc:
        get_operator_principal(
            _request(
                f"/api/v1/chats/{chat1_id}/events",
                authorization=f"{SHARE_TOKEN_SCHEME} {token}tamper",
                client_host="127.0.0.1",
            )
        )
    assert exc.value.status_code == 401

    assert revoke_chat_participant(chat1_id, pitchblend_sub="pb_bob") is True
    assert is_chat_shared(chat1_id) is False

    with pytest.raises(HTTPException) as revoked_exc:
        get_operator_principal(
            _request(
                f"/api/v1/chats/{chat1_id}/events",
                authorization=f"{SHARE_TOKEN_SCHEME} {token}",
                client_host="127.0.0.1",
            )
        )
    assert revoked_exc.value.status_code == 401

    expired = mint_chat_share_token(
        chat1_id, "pb_bob", participant.participant_id, ttl_seconds=60
    )
    assert verify_chat_share_token(expired) is not None


def test_middleware_enforces_chat_scoped_path_ceiling(collab_db) -> None:
    _session_factory, chat1_id, chat2_id = collab_db
    _participant, token = share_chat_with_participant(
        chat1_id,
        pitchblend_sub="pb_alice",
        display_name="Alice",
    )

    app = FastAPI()
    app.add_middleware(OperatorAuthenticationMiddleware)

    @app.get("/api/v1/chats/{chat_id}/artifacts")
    def artifacts_route(chat_id: int):
        return {"chat_id": chat_id}

    @app.get("/agent/chat_history/{chat_id}")
    def history_route(chat_id: int):
        return {"chat_id": chat_id}

    @app.get("/api/v1/user-settings")
    def settings_route():
        return {"ok": True}

    @app.post("/agent/runs/{run_id}/tool_approval")
    def approval_route(run_id: str):
        return {"run_id": run_id}

    client = TestClient(app)
    headers = {"Authorization": f"{SHARE_TOKEN_SCHEME} {token}"}

    assert client.get(f"/api/v1/chats/{chat1_id}/artifacts", headers=headers).status_code == 200
    assert client.get(f"/agent/chat_history/{chat1_id}", headers=headers).status_code == 200
    assert client.get(f"/api/v1/chats/{chat2_id}/artifacts", headers=headers).status_code == 403
    assert client.get(f"/agent/chat_history/{chat2_id}", headers=headers).status_code == 403
    assert client.get("/api/v1/user-settings", headers=headers).status_code == 403
    assert client.post("/agent/runs/run_1/tool_approval", headers=headers).status_code == 403
