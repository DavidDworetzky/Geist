"""Tests for Voice Gaps #2–#4 and concurrency caps: tools/approvals, barge-in, i18n, slots."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1.endpoints import voice as voice_endpoint
from app.services import local_live_voice
from app.services.chat_orchestrator import (
    ChatOrchestrator,
    ChatStreamEvent,
    RunControlRegistry,
)
from app.services.tool_registry import ToolRegistry
from app.services.voice_session import VoiceSessionService


class _FakeSTT:
    def __init__(self, transcript: str = "hello") -> None:
        self.transcript = transcript
        self.calls: list[str | None] = []

    def transcribe(self, audio_data, language: str | None = "auto") -> str:
        self.calls.append(language)
        return self.transcript


class _FakeTTS:
    def __init__(self) -> None:
        self.sample_rate = 24000
        self.spoken_segments: list[str] = []

    def synthesize_streaming(self, text: str) -> Iterator[bytes]:
        self.spoken_segments.append(text)
        yield b"\x00\x01" * 4

    def close(self) -> None:
        return


@pytest.mark.asyncio
async def test_voice_session_multilingual_stt_language_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VoiceSessionService passes configured stt_language ('auto' or 'es') instead of hardcoded 'en'."""
    fake_stt = _FakeSTT("buenos dias")
    fake_tts = _FakeTTS()
    monkeypatch.setattr("app.services.voice_session.create_stt_adapter", lambda *a, **k: fake_stt)
    monkeypatch.setattr("app.services.voice_session.create_tts_provider", lambda *a, **k: fake_tts)

    service = VoiceSessionService(
        agent=MagicMock(),
        stt_provider="local_whisper",
        tts_provider="sesame",
        stt_language="es",
        vad_provider="rms",
    )
    try:
        text = await service.transcribe(np.ones(1600, dtype=np.float32))
        assert text == "buenos dias"
        assert fake_stt.calls == ["es"]
    finally:
        service.close()


@pytest.mark.asyncio
async def test_pipeline_voice_orchestrator_tools_exclude_raw_payloads_from_tts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tool calls/results are forwarded as structured events; only assistant prose goes to TTS."""
    fake_stt = _FakeSTT("check the weather")
    fake_tts = _FakeTTS()
    monkeypatch.setattr("app.services.voice_session.create_stt_adapter", lambda *a, **k: fake_stt)
    monkeypatch.setattr("app.services.voice_session.create_tts_provider", lambda *a, **k: fake_tts)

    class FakeOrchestrator:
        def stream(self, **kwargs):
            yield ChatStreamEvent("run_started", {"run_id": "run-1", "chat_id": kwargs["chat_id"]})
            yield ChatStreamEvent(
                "tool_call",
                {
                    "id": "call-1",
                    "name": "weather_lookup",
                    "arguments": {"city": "Austin", "secret_blob": "RAW_JSON_ARG"},
                    "status": "running",
                },
            )
            yield ChatStreamEvent(
                "tool_result",
                {
                    "id": "call-1",
                    "name": "weather_lookup",
                    "output": '{"temp_f": 78, "raw": "NEVER_SPEAK_THIS"}',
                    "status": "succeeded",
                },
            )
            yield ChatStreamEvent("text_delta", {"text": "It is 78 degrees in Austin. "})
            yield ChatStreamEvent("final", {"message": "It is 78 degrees in Austin."})

    service = VoiceSessionService(
        agent=MagicMock(),
        stt_provider="mms",
        tts_provider="sesame",
        vad_provider="rms",
        orchestrator=FakeOrchestrator(),
        enable_tools=True,
        workspace_id=1,
    )
    try:
        events = [
            event
            async for event in service.process_with_agent(
                transcript="check the weather", chat_id=7, system_prompt="sys"
            )
        ]
    finally:
        service.close()

    event_types = [event["type"] for event in events]
    assert "run_started" in event_types
    assert "tool_call" in event_types
    assert "tool_result" in event_types
    assert "audio_chunk" in event_types
    assert "audio_complete" in event_types

    spoken = " ".join(fake_tts.spoken_segments)
    assert "78 degrees in Austin" in spoken
    assert "RAW_JSON_ARG" not in spoken
    assert "NEVER_SPEAK_THIS" not in spoken


@pytest.mark.asyncio
async def test_pipeline_voice_approval_gate_cancels_on_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pending tool approval waits for UI approval and unblocks immediately on cancel_active_turn."""
    fake_stt = _FakeSTT("send email")
    fake_tts = _FakeTTS()
    monkeypatch.setattr("app.services.voice_session.create_stt_adapter", lambda *a, **k: fake_stt)
    monkeypatch.setattr("app.services.voice_session.create_tts_provider", lambda *a, **k: fake_tts)

    approval_reached = threading.Event()
    cancelled_observed = threading.Event()

    class ApprovalBlockingOrchestrator:
        def stream(self, **kwargs):
            cancellation: threading.Event = kwargs["cancellation"]
            yield ChatStreamEvent("run_started", {"run_id": "run-approval", "chat_id": 1})
            yield ChatStreamEvent(
                "tool_call",
                {"id": "call-send", "name": "send_email", "status": "awaiting_approval"},
            )
            approval_reached.set()
            # Simulates approval_registry.wait_for_decision(..., cancellation=cancellation).
            # Verbal speech cannot approve; only UI approval or cancellation unblocks.
            cancellation.wait(timeout=5.0)
            if cancellation.is_set():
                cancelled_observed.set()
                yield ChatStreamEvent("cancelled", {"run_id": "run-approval", "chat_id": 1})

    service = VoiceSessionService(
        agent=MagicMock(),
        stt_provider="mms",
        tts_provider="sesame",
        vad_provider="rms",
        orchestrator=ApprovalBlockingOrchestrator(),
        enable_tools=True,
        workspace_id=1,
    )
    collected: list[dict] = []

    async def consume() -> None:
        async for event in service.process_with_agent(transcript="send email", chat_id=1):
            collected.append(event)

    task = asyncio.create_task(consume())
    try:
        assert await asyncio.to_thread(approval_reached.wait, 2.0) is True
        # Cancel via barge-in / hangup
        service.cancel_active_turn()
        await asyncio.wait_for(task, timeout=2.0)
    finally:
        service.close()

    assert cancelled_observed.is_set()
    assert any(event["type"] == "tool_approval_required" for event in collected)
    assert fake_tts.spoken_segments == []


def test_websocket_barge_in_cancels_inflight_turn_and_accepts_new_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sending {'type': 'barge_in'} cancels active response_task and accepts onset audio immediately."""
    app = FastAPI()
    app.include_router(voice_endpoint.router, prefix="/api/v1/voice")

    turn_started = threading.Event()
    turn_cancelled = threading.Event()
    transcribed_calls = 0

    class FakeVoiceService:
        def __init__(self, **kwargs) -> None:
            self.sample_rate = 16000
            self.buffered_samples = 0
            self.audio_buffer: list[np.ndarray] = []
            self.chunks_received: list[bytes] = []

        def add_audio_chunk(self, chunk: bytes) -> None:
            self.chunks_received.append(chunk)
            arr = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
            self.audio_buffer.append(arr)
            self.buffered_samples += len(arr)

        def check_phrase_boundary(self) -> bool:
            return len(self.chunks_received) >= 1

        def take_audio(self) -> np.ndarray:
            arr = np.concatenate(self.audio_buffer)
            self.audio_buffer.clear()
            self.chunks_received.clear()
            self.buffered_samples = 0
            return arr

        async def transcribe(self, audio: np.ndarray) -> str:
            nonlocal transcribed_calls
            transcribed_calls += 1
            return "first turn" if transcribed_calls == 1 else "second turn after barge in"

        async def process_with_agent(self, transcript: str, **kwargs):
            if transcript == "first turn":
                turn_started.set()
                try:
                    yield {"type": "text_start"}
                    await asyncio.sleep(10)
                except asyncio.CancelledError:
                    turn_cancelled.set()
                    raise
            else:
                yield {"type": "text_start"}
                yield {"type": "text_complete", "text": "Got your interruption"}
                yield {"type": "audio_complete"}

        def cancel_active_turn(self) -> None:
            return

        def reset(self) -> None:
            self.audio_buffer.clear()
            self.chunks_received.clear()
            self.buffered_samples = 0

        def close(self) -> None:
            return

    async def fake_get_agent(*args, **kwargs):
        return MagicMock()

    monkeypatch.setattr(voice_endpoint, "get_default_agent_context", lambda: MagicMock())
    monkeypatch.setattr(voice_endpoint, "get_agent_for_session", fake_get_agent)
    monkeypatch.setattr(voice_endpoint, "_get_voice_orchestrator", lambda: None)
    monkeypatch.setattr("app.services.voice_session.VoiceSessionService", FakeVoiceService)

    pcm_chunk = (np.ones(1600, dtype=np.int16) * 1000).tobytes()
    client = TestClient(app)
    with client.websocket_connect(
        "/api/v1/voice/stream?session_id=1&stt_language=es&enable_tools=false"
    ) as ws:
        assert ws.receive_json() == {"type": "ready"}
        ws.send_bytes(pcm_chunk)
        assert ws.receive_json() == {"type": "processing"}
        assert ws.receive_json() == {"type": "transcript_final", "text": "first turn"}
        assert ws.receive_json() == {"type": "text_start"}
        assert turn_started.wait(timeout=2.0)

        # Trigger barge-in and immediately send the onset PCM frame of the new turn.
        ws.send_json({"type": "barge_in"})
        assert ws.receive_json() == {"type": "barge_in_ack"}
        assert turn_cancelled.is_set()

        ws.send_bytes(pcm_chunk)
        assert ws.receive_json() == {"type": "processing"}
        assert ws.receive_json() == {
            "type": "transcript_final",
            "text": "second turn after barge in",
        }
        assert ws.receive_json() == {"type": "text_start"}
        assert ws.receive_json() == {"type": "text_complete", "text": "Got your interruption"}
        assert ws.receive_json() == {"type": "audio_complete"}
        assert ws.receive_json() == {"type": "done"}


def test_voice_stream_and_upload_concurrency_slot_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Enforces GEIST_MAX_VOICE_STREAM_SESSIONS with WS close 1013 and HTTP 503."""
    monkeypatch.setenv("GEIST_MAX_VOICE_STREAM_SESSIONS", "1")
    app = FastAPI()
    app.include_router(voice_endpoint.router, prefix="/api/v1/voice")
    client = TestClient(app)

    assert voice_endpoint._acquire_voice_stream_slot() is True
    try:
        # HTTP /upload returns 503 when capacity is full.
        response = client.post(
            "/api/v1/voice/upload",
            params={"session_id": 1, "audio_file": "ab"},
        )
        assert response.status_code == 503

        # WebSocket /stream sends error JSON and closes with 1013.
        from starlette.websockets import WebSocketDisconnect

        with client.websocket_connect("/api/v1/voice/stream?session_id=1") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "error"
            assert "Maximum concurrent voice sessions" in msg["message"]
            with pytest.raises(WebSocketDisconnect) as closed:
                ws.receive_json()
            assert closed.value.code == 1013
    finally:
        voice_endpoint._release_voice_stream_slot()


@pytest.mark.asyncio
async def test_get_agent_for_session_builds_context_and_agent_on_same_worker_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Context lookup and workspace agent creation execute in one worker thread, off the loop."""
    loop_thread = threading.get_ident()
    observed: dict[str, int] = {}
    sentinel_context = object()
    sentinel_agent = object()

    def fake_context():
        observed["context"] = threading.get_ident()
        return sentinel_context

    def fake_create(context, overrides):
        assert context is sentinel_context
        observed["create"] = threading.get_ident()
        return sentinel_agent

    monkeypatch.setattr(voice_endpoint, "get_default_agent_context", fake_context)
    monkeypatch.setattr(
        voice_endpoint.UserSettingsService,
        "create_agent_from_default_workspace",
        staticmethod(fake_create),
    )

    agent = await voice_endpoint.get_agent_for_session(agent_type="local")
    assert agent is sentinel_agent
    assert observed["context"] == observed["create"]
    assert observed["context"] != loop_thread


def test_voice_stream_offloads_add_audio_chunk_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Voice WebSocket offloads add_audio_chunk (and neural VAD) off the event loop thread."""
    app = FastAPI()
    app.include_router(voice_endpoint.router, prefix="/api/v1/voice")
    recorded_threads: list[int] = []
    event_loop_threads: list[int] = []

    class ThreadRecordingVoiceService:
        def __init__(self, **kwargs) -> None:
            self.sample_rate = 16000
            self.buffered_samples = 0
            self.audio_buffer: list[np.ndarray] = []

        def add_audio_chunk(self, chunk: bytes) -> None:
            recorded_threads.append(threading.get_ident())

        def check_phrase_boundary(self) -> bool:
            return False

        def cancel_active_turn(self) -> None:
            return

        def reset(self) -> None:
            return

        def close(self) -> None:
            return

    async def fake_get_agent(*args, **kwargs):
        event_loop_threads.append(threading.get_ident())
        return MagicMock()

    monkeypatch.setattr(voice_endpoint, "get_agent_for_session", fake_get_agent)
    monkeypatch.setattr(voice_endpoint, "_get_voice_orchestrator", lambda: None)
    monkeypatch.setattr(
        "app.services.voice_session.VoiceSessionService", ThreadRecordingVoiceService
    )

    client = TestClient(app)
    with client.websocket_connect("/api/v1/voice/stream?session_id=1&enable_tools=false") as ws:
        assert ws.receive_json() == {"type": "ready"}
        ws.send_bytes((np.ones(1600, dtype=np.int16) * 500).tobytes())
        ws.send_json({"type": "stop"})
        assert ws.receive_json() == {"type": "stopped"}

    assert len(recorded_threads) == 1
    assert len(event_loop_threads) == 1
    assert recorded_threads[0] != event_loop_threads[0]


def test_local_live_voice_relay_slot_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Enforces GEIST_MAX_LOCAL_LIVE_VOICE_SESSIONS in local live relay."""
    monkeypatch.setenv("GEIST_MAX_LOCAL_LIVE_VOICE_SESSIONS", "1")
    assert local_live_voice._acquire_relay_slot() is True
    try:
        assert local_live_voice._acquire_relay_slot() is False
    finally:
        local_live_voice._release_relay_slot()
    assert local_live_voice._acquire_relay_slot() is True
    local_live_voice._release_relay_slot()


def test_chat_orchestrator_run_capacity_cap() -> None:
    """ChatOrchestrator yields error with code='run_capacity_reached' when global cap is full."""
    controls = RunControlRegistry(max_concurrent_runs=1)
    controls.start("existing-run", workspace_id=1, chat_id=100, count_toward_capacity=True)
    orchestrator = ChatOrchestrator(ToolRegistry(), run_controls=controls)

    events = list(
        orchestrator.stream(
            backend=MagicMock(supports_native_tool_calling=False),
            prompt="hello",
            workspace_id=1,
            chat_id=200,
            config=MagicMock(),
            system_prompt=None,
            interactive=True,
        )
    )
    assert events[0].event == "error"
    assert events[0].payload["code"] == "run_capacity_reached"
    assert events[1].event == "done"
