import asyncio
import threading
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest
from starlette.websockets import WebSocketState

from app.api.v1.endpoints import voice


class Socket:
    client_state = WebSocketState.CONNECTED

    def __init__(self):
        self.incoming = asyncio.Queue()
        self.outgoing = asyncio.Queue()

    async def accept(self):
        pass

    async def receive(self):
        return await self.incoming.get()

    async def send_json(self, data):
        self.outgoing.put_nowait(data)

    async def send_bytes(self, data):
        self.outgoing.put_nowait({"type": "audio", "audio": data})

    async def close(self, code: int = 1000):
        self.close_code = code
        self.client_state = WebSocketState.DISCONNECTED


@pytest.mark.asyncio
@pytest.mark.parametrize("control", ["stop", "reset"])
async def test_control_is_acknowledged_during_blocking_inference(control):
    entered, release = threading.Event(), threading.Event()

    def synthesize(text):
        entered.set()
        release.wait(5)
        yield b"stale audio"

    agent = Mock()
    agent.stream_complete_text.return_value = iter(["Hello."])
    tts = Mock(sample_rate=24000)
    tts.synthesize_streaming.side_effect = synthesize
    socket = Socket()
    with (
        patch(
            "app.services.voice_session.create_stt_adapter",
            return_value=Mock(transcribe=Mock(return_value="hello")),
        ),
        patch("app.services.voice_session.create_tts_provider", return_value=tts),
        patch.object(voice, "get_agent_for_session", new=AsyncMock(return_value=agent)),
        patch.object(voice, "get_default_agent_context", return_value=Mock()),
    ):
        task = asyncio.create_task(
            voice.voice_stream_websocket(
                socket,
                session_id=1,
                agent_type="local",
                stt_provider="mms",
                stt_model=None,
                stt_language="auto",
                vad_provider="rms",
                enable_tools=False,
                tts_provider="kokoro",
                tts_model=None,
                tts_voice=None,
                tts_language=None,
                tts_instruct=None,
                tts_speed=None,
            )
        )
        try:
            assert (await asyncio.wait_for(socket.outgoing.get(), 2))["type"] == "ready"
            socket.incoming.put_nowait(
                {
                    "type": "websocket.receive",
                    "bytes": np.full(1600, 4000, dtype=np.int16).tobytes(),
                }
            )
            socket.incoming.put_nowait(
                {"type": "websocket.receive", "bytes": np.zeros(12800, dtype=np.int16).tobytes()}
            )
            assert await asyncio.to_thread(entered.wait, 2)
            socket.incoming.put_nowait(
                {"type": "websocket.receive", "text": '{"type":"' + control + '"}'}
            )

            async def acknowledgment():
                while True:
                    message = await socket.outgoing.get()
                    assert message["type"] != "audio"
                    if message["type"] in {"stopped", "reset_complete"}:
                        return message["type"]

            assert await asyncio.wait_for(acknowledgment(), 0.5) == (
                "stopped" if control == "stop" else "reset_complete"
            )
        finally:
            release.set()
            socket.incoming.put_nowait({"type": "websocket.disconnect"})
            await asyncio.wait_for(task, 2)


@pytest.mark.asyncio
async def test_disconnect_during_slow_tts_closes_generator_and_releases_slot(monkeypatch):
    """Client disconnect stops slow TTS work, closes the generator, and frees the session slot."""
    monkeypatch.setenv("GEIST_MAX_VOICE_STREAM_SESSIONS", "1")
    entered = threading.Event()
    release = threading.Event()
    tts_closed = threading.Event()
    produced: list[bytes] = []

    def slow_tts(text):
        try:
            entered.set()
            release.wait(5)
            for idx in range(5):
                chunk = f"chunk-{idx}".encode()
                produced.append(chunk)
                yield chunk
        finally:
            tts_closed.set()

    agent = Mock()
    agent.stream_complete_text.return_value = iter(["Hello."])
    tts = Mock(sample_rate=24000)
    tts.synthesize_streaming.side_effect = slow_tts
    socket = Socket()

    with (
        patch(
            "app.services.voice_session.create_stt_adapter",
            return_value=Mock(transcribe=Mock(return_value="hello")),
        ),
        patch("app.services.voice_session.create_tts_provider", return_value=tts),
        patch.object(voice, "get_agent_for_session", new=AsyncMock(return_value=agent)),
    ):
        task = asyncio.create_task(
            voice.voice_stream_websocket(
                socket,
                session_id=1,
                agent_type="local",
                stt_provider="mms",
                stt_model=None,
                stt_language="auto",
                vad_provider="rms",
                enable_tools=False,
                tts_provider="sesame",
                tts_model=None,
                tts_voice=None,
                tts_language=None,
                tts_instruct=None,
                tts_speed=None,
            )
        )
        try:
            assert (await asyncio.wait_for(socket.outgoing.get(), 2))["type"] == "ready"
            socket.incoming.put_nowait(
                {
                    "type": "websocket.receive",
                    "bytes": np.full(1600, 4000, dtype=np.int16).tobytes(),
                }
            )
            socket.incoming.put_nowait(
                {"type": "websocket.receive", "bytes": np.zeros(12800, dtype=np.int16).tobytes()}
            )
            assert await asyncio.to_thread(entered.wait, 2)

            # Client disconnects mid-TTS; the endpoint should exit promptly and free the slot.
            socket.incoming.put_nowait({"type": "websocket.disconnect"})
            await asyncio.wait_for(task, 1.0)
            assert voice._active_voice_stream_sessions == 0
        finally:
            release.set()

    assert await asyncio.to_thread(tts_closed.wait, 2)
    assert len(produced) <= 1


@pytest.mark.asyncio
async def test_barge_in_during_slow_llm_stops_first_turn_and_runs_second_turn():
    """Barge-in cancels and closes Turn 1's LLM generator so work stops before Turn 2 runs."""
    turn1_entered = threading.Event()
    turn1_release = threading.Event()
    turn1_closed = threading.Event()
    turn1_chunks: list[str] = []
    transcribe_calls = 0

    def fake_transcribe(audio, language=None):
        nonlocal transcribe_calls
        transcribe_calls += 1
        return "first" if transcribe_calls == 1 else "second"

    def fake_stream(prompt, chat_id=None, system_prompt=None):
        if prompt == "first":
            try:
                turn1_chunks.append("start")
                turn1_entered.set()
                yield "Start "
                turn1_release.wait(5)
                for idx in range(10):
                    turn1_chunks.append(f"stale-{idx}")
                    yield f"stale-{idx}. "
            finally:
                turn1_closed.set()
        else:
            yield "Second answer."

    agent = Mock()
    agent.stream_complete_text.side_effect = fake_stream
    tts = Mock(sample_rate=24000)
    tts.synthesize_streaming.side_effect = lambda text: iter([b"pcm"])
    socket = Socket()

    with (
        patch(
            "app.services.voice_session.create_stt_adapter",
            return_value=Mock(transcribe=fake_transcribe),
        ),
        patch("app.services.voice_session.create_tts_provider", return_value=tts),
        patch.object(voice, "get_agent_for_session", new=AsyncMock(return_value=agent)),
    ):
        task = asyncio.create_task(
            voice.voice_stream_websocket(
                socket,
                session_id=1,
                agent_type="local",
                stt_provider="mms",
                stt_model=None,
                stt_language="auto",
                vad_provider="rms",
                enable_tools=False,
                tts_provider="sesame",
                tts_model=None,
                tts_voice=None,
                tts_language=None,
                tts_instruct=None,
                tts_speed=None,
            )
        )
        try:
            assert (await asyncio.wait_for(socket.outgoing.get(), 2))["type"] == "ready"
            speech = np.full(1600, 4000, dtype=np.int16).tobytes()
            silence = np.zeros(12800, dtype=np.int16).tobytes()

            socket.incoming.put_nowait({"type": "websocket.receive", "bytes": speech})
            socket.incoming.put_nowait({"type": "websocket.receive", "bytes": silence})
            assert await asyncio.to_thread(turn1_entered.wait, 2)

            socket.incoming.put_nowait({"type": "websocket.receive", "text": '{"type":"barge_in"}'})
            turn1_release.set()

            while True:
                msg = await asyncio.wait_for(socket.outgoing.get(), 2)
                if msg["type"] == "barge_in_ack":
                    break

            assert await asyncio.to_thread(turn1_closed.wait, 2)
            assert len(turn1_chunks) <= 2

            # Turn 2 runs cleanly on the same session after barge-in.
            socket.incoming.put_nowait({"type": "websocket.receive", "bytes": speech})
            socket.incoming.put_nowait({"type": "websocket.receive", "bytes": silence})
            seen_second_complete = False
            while not seen_second_complete:
                msg = await asyncio.wait_for(socket.outgoing.get(), 2)
                if msg["type"] == "text_complete" and msg["text"] == "Second answer.":
                    seen_second_complete = True
        finally:
            turn1_release.set()
            socket.incoming.put_nowait({"type": "websocket.disconnect"})
            await asyncio.wait_for(task, 2)
