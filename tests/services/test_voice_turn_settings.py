"""Voice turns share the chat's workspace and memory/privacy settings."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

import app.main as main_module
from agents.models.tool_calling import (
    ModelEvent,
    ModelTurn,
    ToolCall,
    ToolDefinition,
    ToolExecutionOutput,
)
from app.api.v1.endpoints import voice as voice_endpoint
from app.models.database import geist_user
from app.services.agent_permissions import AgentPermissions
from app.services.chat_orchestrator import ChatOrchestrator
from app.services.tool_registry import ToolRegistry
from app.services.voice_session import VoiceSessionService


WORKSPACE_ID = 7
PRIVATE_CHAT_ID = 42
PRIVATE_SETTINGS = {"memory_enabled": False, "memory_mode": "private", "folder_id": 5}


class _FakeTTS:
    sample_rate = 24000

    def synthesize_streaming(self, text: str) -> Iterator[bytes]:
        yield b"\x00\x01"

    def close(self) -> None:
        return


class _RecordingVoiceService:
    instances: list[dict[str, Any]] = []

    def __init__(self, **kwargs: Any) -> None:
        _RecordingVoiceService.instances.append(kwargs)
        self.sample_rate = 16000
        self.buffered_samples = 0
        self.audio_buffer: list[np.ndarray] = []
        self.tts = _FakeTTS()

    def add_audio_chunk(self, chunk: bytes) -> None:
        return

    def check_phrase_boundary(self) -> bool:
        return False

    async def transcribe(self, audio: np.ndarray) -> str:
        return "hello"

    async def process_with_agent(self, transcript: str, **kwargs: Any):
        yield {"type": "text_complete", "text": "hi"}

    def cancel_active_turn(self) -> None:
        return

    def reset(self) -> None:
        return

    def close(self) -> None:
        return


@pytest.fixture
def voice_app(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Voice router wired to a non-default workspace with one stored private chat."""
    _RecordingVoiceService.instances = []

    async def fake_get_agent(*args: Any, **kwargs: Any) -> MagicMock:
        return MagicMock()

    def stored_chat_settings(workspace_id: int, chat_id: int) -> dict[str, Any] | None:
        if workspace_id == WORKSPACE_ID and chat_id == PRIVATE_CHAT_ID:
            return dict(PRIVATE_SETTINGS)
        return None

    monkeypatch.setattr(
        geist_user, "get_default_workspace", lambda: SimpleNamespace(workspace_id=WORKSPACE_ID)
    )
    monkeypatch.setattr(main_module, "get_chat_memory_settings", stored_chat_settings)
    monkeypatch.setattr(main_module, "resolved_agentic_mode", lambda params, workspace_id: False)
    monkeypatch.setattr(main_module, "intent_router_enabled", lambda workspace_id: False)
    monkeypatch.setattr(voice_endpoint, "get_agent_for_session", fake_get_agent)
    monkeypatch.setattr(voice_endpoint, "_get_voice_orchestrator", lambda: object())
    monkeypatch.setattr("app.services.voice_session.VoiceSessionService", _RecordingVoiceService)

    app = FastAPI()
    app.include_router(voice_endpoint.router, prefix="/api/v1/voice")
    return TestClient(app)


def _open_stream(client: TestClient, query: str) -> dict[str, Any]:
    with client.websocket_connect(f"/api/v1/voice/stream?{query}") as ws:
        assert ws.receive_json() == {"type": "ready"}
        ws.send_json({"type": "stop"})
        assert ws.receive_json() == {"type": "stopped"}
    return _RecordingVoiceService.instances[-1]


def test_stream_uses_default_workspace_and_stored_private_chat_settings(
    voice_app: TestClient,
) -> None:
    """Stored chat privacy wins over client-supplied public settings."""
    kwargs = _open_stream(
        voice_app,
        f"session_id={PRIVATE_CHAT_ID}&memory_enabled=true&memory_mode=public",
    )

    assert kwargs["workspace_id"] == WORKSPACE_ID
    assert kwargs["memory_enabled"] is False
    assert kwargs["memory_mode"] == "private"
    assert kwargs["folder_id"] == 5
    assert callable(kwargs["system_prompt_builder"])


def test_stream_new_chat_uses_client_settings(voice_app: TestClient) -> None:
    kwargs = _open_stream(voice_app, "session_id=900&memory_enabled=true&memory_mode=public")

    assert kwargs["workspace_id"] == WORKSPACE_ID
    assert kwargs["memory_enabled"] is True
    assert kwargs["memory_mode"] == "public"


def test_stream_new_chat_without_settings_defaults_to_private(voice_app: TestClient) -> None:
    kwargs = _open_stream(voice_app, "session_id=900")

    assert kwargs["memory_enabled"] is False
    assert kwargs["memory_mode"] == "private"
    assert kwargs["folder_id"] is None


def test_upload_uses_default_workspace_and_stored_chat_settings(voice_app: TestClient) -> None:
    response = voice_app.post(
        "/api/v1/voice/upload",
        params={"session_id": PRIVATE_CHAT_ID, "audio_file": "ab"},
    )

    assert response.status_code == 200
    assert response.json()["transcript"] == "hello"
    kwargs = _RecordingVoiceService.instances[-1]
    assert kwargs["workspace_id"] == WORKSPACE_ID
    assert kwargs["memory_enabled"] is False
    assert kwargs["memory_mode"] == "private"


def test_tool_enabled_voice_session_requires_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.services.voice_session.create_stt_adapter", lambda *a, **k: object())
    monkeypatch.setattr("app.services.voice_session.create_tts_provider", lambda *a, **k: _FakeTTS())

    with pytest.raises(ValueError, match="workspace_id"):
        VoiceSessionService(agent=MagicMock(), vad_provider="rms", orchestrator=object())


class _Backend:
    supports_native_tool_calling = True

    def __init__(self) -> None:
        self.requests: list[list[dict[str, Any]]] = []

    def stream_model_turn(self, messages, tools, config):
        self.requests.append([message.to_dict() for message in messages])
        yield ModelEvent.text_delta("Noted.")
        yield ModelEvent.turn_complete(ModelTurn(text="Noted."))


@pytest.mark.asyncio
async def test_private_chat_stays_private_after_voice_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real orchestrated voice turn persists with the chat's private memory settings."""
    monkeypatch.setattr("app.services.voice_session.create_stt_adapter", lambda *a, **k: object())
    monkeypatch.setattr("app.services.voice_session.create_tts_provider", lambda *a, **k: _FakeTTS())
    writes: list[dict[str, Any]] = []
    orchestrator = ChatOrchestrator(
        ToolRegistry(),
        history_loader=lambda _: [],
        history_writer=lambda **kwargs: writes.append(kwargs)
        or SimpleNamespace(chat_session_id=PRIVATE_CHAT_ID),
        permissions_loader=lambda _: AgentPermissions(mode="require_approval"),
    )
    backend = _Backend()
    service = VoiceSessionService(
        agent=backend,
        vad_provider="rms",
        orchestrator=orchestrator,
        workspace_id=WORKSPACE_ID,
        memory_enabled=False,
        memory_mode="private",
        folder_id=5,
        system_prompt_builder=lambda transcript: f"chat prompt for {transcript}",
    )
    try:
        events = [
            event
            async for event in service.process_with_agent(
                transcript="remember my plans", chat_id=PRIVATE_CHAT_ID, system_prompt="ignored"
            )
        ]
    finally:
        service.close()

    assert {"type": "text_complete", "text": "Noted."} in events
    assert len(writes) == 1
    assert writes[0]["memory_enabled"] is False
    assert writes[0]["memory_mode"] == "private"
    assert writes[0]["folder_id"] == 5
    assert writes[0]["user_id"] == WORKSPACE_ID
    assert backend.requests[0][0] == {
        "role": "system",
        "content": "chat prompt for remember my plans",
    }


class _EmailArguments(BaseModel):
    to: str


class _ToolRequestingBackend:
    supports_native_tool_calling = True

    def __init__(self) -> None:
        self.turns = 0

    def stream_model_turn(self, messages, tools, config):
        self.turns += 1
        if self.turns == 1:
            call = ToolCall.create("email.send", {"to": "alice@example.com"})
            yield ModelEvent.turn_complete(ModelTurn(tool_calls=[call], finish_reason="tool_calls"))
            return
        yield ModelEvent.text_delta("I did not send it.")
        yield ModelEvent.turn_complete(ModelTurn(text="I did not send it."))


@pytest.mark.asyncio
async def test_real_orchestrator_tool_call_surfaces_voice_approval_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Approval-gated tools reach the voice client and never run without a decision."""
    monkeypatch.setattr("app.services.voice_session.create_stt_adapter", lambda *a, **k: object())
    monkeypatch.setattr("app.services.voice_session.create_tts_provider", lambda *a, **k: _FakeTTS())
    sent: list[str] = []
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="email.send",
            description="Send an email",
            arguments_model=_EmailArguments,
            handler=lambda context, arguments: sent.append(arguments.to)
            or ToolExecutionOutput(content="sent"),
            side_effect="external_write",
            requires_per_call_approval=True,
        )
    )
    orchestrator = ChatOrchestrator(
        registry,
        history_loader=lambda _: [],
        history_writer=lambda **kwargs: SimpleNamespace(chat_session_id=PRIVATE_CHAT_ID),
        permissions_loader=lambda _: AgentPermissions(mode="require_approval"),
        approval_timeout_seconds=0.05,
    )
    service = VoiceSessionService(
        agent=_ToolRequestingBackend(),
        vad_provider="rms",
        orchestrator=orchestrator,
        workspace_id=WORKSPACE_ID,
    )
    try:
        events = [
            event
            async for event in service.process_with_agent(
                transcript="email alice", chat_id=PRIVATE_CHAT_ID
            )
        ]
    finally:
        service.close()

    approval = next(event for event in events if event["type"] == "tool_approval_required")
    assert approval["run_id"]
    assert approval["tool_call"]["name"] == "email.send"
    assert approval["tool_call"]["arguments"] == {"to": "alice@example.com"}
    assert approval["tool_call"]["status"] == "awaiting_approval"
    assert sent == []
    assert {"type": "text_complete", "text": "I did not send it."} in events
