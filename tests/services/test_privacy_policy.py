"""Tests for Strict-ZDR and Local-Only workspace privacy guardrails."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agents.agent_context import AgentContext
from agents.models.tool_calling import ChatMessage, ModelRequestConfig, ToolCall, ToolContext
from agents.online_agent import OnlineAgent
from app.api.v1.endpoints.user_settings import router as user_settings_router
from app.database_upgrade import upgrade_database
from app.models.database.chat_session import get_chat_history, update_chat_history
from app.models.database.database import DATABASE_CONFIG, configure_database
from app.models.database.database_config import DatabaseConfig
from app.models.database.geist_user import ensure_default_workspace
from app.models.user_settings import UserSettingsUpdate
from app.services.privacy_policy import (
    PrivacyPolicyError,
    apply_zdr_payload_policy,
    enforce_online_inference_policy,
    enforce_tool_privacy_policy,
)
from app.services.tool_registry import build_default_tool_registry
from app.services.user_settings_service import UserSettingsService


@pytest.fixture()
def isolated_privacy_db(tmp_path: Path):
    db_path = tmp_path / "privacy.sqlite3"
    original = DATABASE_CONFIG
    configure_database(DatabaseConfig(provider="sqlite", database_url=f"sqlite:///{db_path}"))
    upgrade_database()
    workspace = ensure_default_workspace()
    UserSettingsService.get_or_create_workspace_settings_by_id(workspace.workspace_id)
    try:
        yield workspace.workspace_id
    finally:
        configure_database(original)


def test_local_only_mode_blocks_online_agent_and_never_sends_http_request(
    isolated_privacy_db: int,
) -> None:
    workspace_id = isolated_privacy_db
    updated = UserSettingsService.update_workspace_settings_by_id(
        workspace_id,
        UserSettingsUpdate(privacy_mode="local_only"),
    )
    assert updated is not None
    assert updated.privacy_mode == "local_only"
    assert updated.default_agent_type == "local"

    # Attempting to switch to online mode while in local_only fails with PrivacyPolicyError.
    with pytest.raises(PrivacyPolicyError):
        UserSettingsService.update_workspace_settings_by_id(
            workspace_id,
            UserSettingsUpdate(default_agent_type="online"),
        )

    mock_context = MagicMock(spec=AgentContext)
    agent = OnlineAgent(
        agent_context=mock_context,
        base_url="https://openrouter.ai/api/v1",
        model="openai/gpt-4o-mini",
        api_key="test-key",
    )
    agent.client = MagicMock()
    try:
        with pytest.raises(PrivacyPolicyError, match="Local-Only"):
            agent._make_request({"model": "openai/gpt-4o-mini", "messages": []})
        agent.client.post.assert_not_called()

        with pytest.raises(PrivacyPolicyError, match="Local-Only"):
            list(
                agent.stream_model_turn(
                    [ChatMessage(role="user", content="hello")],
                    [],
                    ModelRequestConfig(),
                )
            )
        agent.client.stream.assert_not_called()
    finally:
        pass


def test_strict_zdr_injects_openrouter_zdr_flags_and_blocks_unverified_providers(
    isolated_privacy_db: int,
) -> None:
    workspace_id = isolated_privacy_db
    UserSettingsService.update_workspace_settings_by_id(
        workspace_id,
        UserSettingsUpdate(privacy_mode="strict_zdr"),
    )

    # OpenRouter payload gets mandatory ZDR + data_collection=deny.
    payload = apply_zdr_payload_policy(
        {"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
        base_url="https://openrouter.ai/api/v1",
    )
    assert payload["provider"] == {"data_collection": "deny", "zdr": True}

    # Unverified hosted providers (OpenAI / Anthropic) are blocked under strict_zdr.
    with pytest.raises(PrivacyPolicyError, match="Strict ZDR"):
        enforce_online_inference_policy("https://api.openai.com/v1")
    with pytest.raises(PrivacyPolicyError, match="Strict ZDR"):
        enforce_online_inference_policy("https://api.anthropic.com/v1/messages")

    # Local loopback endpoints remain allowed even under strict_zdr and local_only.
    assert enforce_online_inference_policy("http://127.0.0.1:8080/v1", privacy_mode="strict_zdr")
    assert enforce_online_inference_policy("http://localhost:11434/v1", privacy_mode="local_only")


def test_online_agent_strict_zdr_dispatches_zdr_provider_object_to_openrouter(
    isolated_privacy_db: int,
) -> None:
    workspace_id = isolated_privacy_db
    UserSettingsService.update_workspace_settings_by_id(
        workspace_id,
        UserSettingsUpdate(privacy_mode="strict_zdr"),
    )
    mock_context = MagicMock(spec=AgentContext)
    agent = OnlineAgent(
        agent_context=mock_context,
        base_url="https://openrouter.ai/api/v1",
        model="openai/gpt-4o-mini",
        api_key="test-key",
    )
    fake_response = MagicMock()
    fake_response.status_code = 200
    fake_response.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
    agent.client = MagicMock()
    agent.client.post.return_value = fake_response

    agent._make_request({"model": "openai/gpt-4o-mini", "messages": []})
    assert agent.client.post.call_count == 1
    sent_json = agent.client.post.call_args.kwargs["json"]
    assert sent_json["provider"] == {"data_collection": "deny", "zdr": True}


def test_local_only_blocks_outbound_cloud_tools_in_registry(isolated_privacy_db: int) -> None:
    workspace_id = isolated_privacy_db
    UserSettingsService.update_workspace_settings_by_id(
        workspace_id,
        UserSettingsUpdate(privacy_mode="local_only"),
    )
    with pytest.raises(PrivacyPolicyError):
        enforce_tool_privacy_policy("web.search")
    with pytest.raises(PrivacyPolicyError):
        enforce_tool_privacy_policy("image.generate", arguments={"backend": "online"})
    # Local image generation backend remains allowed.
    enforce_tool_privacy_policy("image.generate", arguments={"backend": "local"})

    registry = build_default_tool_registry()
    result = registry.execute(
        ToolCall(id="call-1", name="web.search", arguments={"query": "test"}),
        ToolContext(workspace_id=workspace_id, chat_id=1, run_id="run-1"),
    )
    assert result.status == "failed"
    assert result.error == "local_only_blocks_cloud_tool"


def test_chat_session_records_local_only_taint_and_privacy_status_endpoint(
    isolated_privacy_db: int,
) -> None:
    workspace_id = isolated_privacy_db
    UserSettingsService.update_workspace_settings_by_id(
        workspace_id,
        UserSettingsUpdate(privacy_mode="local_only"),
    )
    chat = update_chat_history(
        new_user_message="Local-only sensitive prompt",
        new_ai_message="Local reply",
        user_id=workspace_id,
    )
    history = get_chat_history(int(chat.chat_session_id))
    assert history.local_only_taint is True

    from app.api.utils import get_current_workspace
    from app.models.database.geist_user import get_default_workspace

    app = FastAPI()
    app.include_router(user_settings_router, prefix="/api/v1/user-settings")
    app.dependency_overrides[get_current_workspace] = get_default_workspace
    client = TestClient(app)
    resp = client.get("/api/v1/user-settings/privacy-status")
    assert resp.status_code == 200
    body = resp.json()
    assert body["privacy_mode"] == "local_only"
    assert "at_rest_encryption_enabled" in body
    assert "credential_storage_backend" in body
    assert "openrouter" in body["zdr_enforced_providers"]
