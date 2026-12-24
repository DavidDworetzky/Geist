"""Security and auth-ceiling tests for chat-scoped Pitchblend collaborator tokens."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

from app.models.database.chat_collaboration import ChatParticipant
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
from app.services import chat_collaboration, memory_service
from app.services.chat_collaboration import (
    SHARE_TOKEN_SCHEME,
    _reset_share_signing_key_cache,
    is_chat_shared,
    mint_chat_share_token,
    revoke_chat_participant,
    share_chat_with_participant,
    verify_chat_share_token,
)


def _utcnow_naive() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


@pytest.fixture
def collab_db(tmp_path, monkeypatch):
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'collab_auth.db'}")
    Base.metadata.create_all(bind=engine)
    session_factory = sa.orm.sessionmaker(bind=engine)
    monkeypatch.setattr(chat_collaboration, "SessionLocal", session_factory)
    monkeypatch.setattr(memory_service, "SessionLocal", session_factory)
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
    session_factory, chat1_id, chat2_id = collab_db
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
            session.query(ChatSession).filter(ChatSession.chat_session_id == chat1_id).one()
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
    assert not principal.can_access_chat(chat2_id)

    with pytest.raises(HTTPException) as exc:
        require_workspace_operator(principal)
    assert exc.value.status_code == 403

    with pytest.raises(HTTPException) as exc2:
        require_chat_access(chat2_id, principal)
    assert exc2.value.status_code == 403


def test_revoked_expired_or_tampered_share_token_fails_closed(collab_db) -> None:
    _session_factory, chat1_id, _chat2_id = collab_db
    participant, token = share_chat_with_participant(
        chat1_id,
        pitchblend_sub="pb_bob",
        display_name="Bob",
        ttl_seconds=60,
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

    # Expired tokens must fail verification and authentication.
    past = datetime.now(UTC) - timedelta(seconds=120)
    expired_token = mint_chat_share_token(
        chat1_id,
        "pb_bob",
        participant.participant_id,
        ttl_seconds=60,
        issued_at=past,
    )
    assert verify_chat_share_token(expired_token) is None
    with pytest.raises(HTTPException) as expired_exc:
        get_operator_principal(
            _request(
                f"/api/v1/chats/{chat1_id}/events",
                authorization=f"{SHARE_TOKEN_SCHEME} {expired_token}",
                client_host="127.0.0.1",
            )
        )
    assert expired_exc.value.status_code == 401

    assert revoke_chat_participant(chat1_id, pitchblend_sub="pb_bob") is True
    assert is_chat_shared(chat1_id) is False

    # Existing and freshly minted tokens for a revoked participant must both be rejected.
    for rejected in (
        token,
        mint_chat_share_token(chat1_id, "pb_bob", participant.participant_id, ttl_seconds=60),
    ):
        with pytest.raises(HTTPException) as revoked_exc:
            get_operator_principal(
                _request(
                    f"/api/v1/chats/{chat1_id}/events",
                    authorization=f"{SHARE_TOKEN_SCHEME} {rejected}",
                    client_host="127.0.0.1",
                )
            )
        assert revoked_exc.value.status_code == 401

    # Re-sharing must NOT revive previously issued tokens even though participant_id is reused.
    reshared_participant, new_token = share_chat_with_participant(
        chat1_id,
        pitchblend_sub="pb_bob",
        display_name="Bob",
    )
    assert reshared_participant.participant_id == participant.participant_id
    with pytest.raises(HTTPException) as old_token_exc:
        get_operator_principal(
            _request(
                f"/api/v1/chats/{chat1_id}/events",
                authorization=f"{SHARE_TOKEN_SCHEME} {token}",
                client_host="127.0.0.1",
            )
        )
    assert old_token_exc.value.status_code == 401

    new_principal = get_operator_principal(
        _request(
            f"/api/v1/chats/{chat1_id}/events",
            authorization=f"{SHARE_TOKEN_SCHEME} {new_token}",
        )
    )
    assert new_principal.actor_sub == "pb_bob"
    assert new_principal.scoped_chat_id == chat1_id


def test_owner_role_rejected_and_memory_stays_disabled_while_shared(collab_db) -> None:
    session_factory, chat1_id, chat2_id = collab_db
    with pytest.raises(ValueError, match="Unsupported participant role"):
        share_chat_with_participant(
            chat1_id,
            pitchblend_sub="pb_escalate",
            display_name="Escalate",
            role="owner",
        )

    share_chat_with_participant(
        chat1_id,
        pitchblend_sub="pb_alice",
        display_name="Alice",
    )
    with pytest.raises(ValueError, match="cannot be enabled while a chat is shared"):
        memory_service.update_chat_memory_settings(1, chat1_id, memory_enabled=True)

    # Even if a legacy/manual row with a non-collaborator role exists and memory_enabled was True,
    # memory resolution still forces memory_enabled=False fail-closed.
    with session_factory() as session:
        session.add(
            ChatParticipant(
                chat_session_id=chat2_id,
                pitchblend_sub="pb_legacy",
                display_name="Legacy",
                role="owner",
                added_at=_utcnow_naive(),
            )
        )
        session.commit()

    assert is_chat_shared(chat2_id) is True
    resolved = memory_service.get_chat_memory_settings(1, chat2_id)
    assert resolved is not None
    assert resolved["memory_enabled"] is False
    assert resolved["effective_scope"] == "disabled"


def test_persisted_signing_key_survives_cache_reset_and_operator_rotation(
    collab_db, tmp_path, monkeypatch
) -> None:
    _session_factory, chat1_id, _chat2_id = collab_db
    monkeypatch.delenv("GEIST_SHARE_TOKEN_SECRET", raising=False)
    monkeypatch.delenv("GEIST_SHARE_TOKEN_SECRET_FILE", raising=False)
    monkeypatch.setenv("GEIST_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(chat_collaboration, "get_storage_master_key", lambda: None)
    _reset_share_signing_key_cache()

    try:
        monkeypatch.setenv("GEIST_OPERATOR_TOKEN", "a" * 40)
        _participant, token = share_chat_with_participant(
            chat1_id,
            pitchblend_sub="pb_persist",
            display_name="Persist",
        )
        assert (tmp_path / "data" / "share_token.key").is_file()

        # Simulate process restart and operator token rotation.
        _reset_share_signing_key_cache()
        monkeypatch.setenv("GEIST_OPERATOR_TOKEN", "b" * 40)
        assert verify_chat_share_token(token) is not None
    finally:
        _reset_share_signing_key_cache()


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

    @app.post("/agent/complete_text_stream/{chat_id}")
    def complete_stream_route(chat_id: int):
        return {"chat_id": chat_id}

    @app.post("/agent/runs/{run_id}/instructions")
    def instructions_route(run_id: str):
        return {"run_id": run_id}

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
    assert client.post(f"/agent/complete_text_stream/{chat1_id}", headers=headers).status_code == 403
    assert client.post("/agent/runs/run_1/instructions", headers=headers).status_code == 403
    assert client.get("/api/v1/user-settings", headers=headers).status_code == 403
    assert client.post("/agent/runs/run_1/tool_approval", headers=headers).status_code == 403
