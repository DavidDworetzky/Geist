"""
Unit tests for voice session service.
"""

import asyncio
import threading
from unittest.mock import Mock, patch

import pytest


np = pytest.importorskip("numpy")

from app.services.voice_session import VoiceSessionService, _ready_tts_segments


@pytest.fixture
def mock_agent():
    """Create a mock agent for testing."""
    agent = Mock()
    agent.complete_text = Mock(
        return_value=Mock(choices=[Mock(message=Mock(content="Test response"))])
    )
    agent.stream_complete_text = Mock(return_value=iter(["Test ", "response"]))
    return agent


@pytest.fixture
def mock_stt():
    """Create a mock STT adapter."""
    with patch("app.services.voice_session.create_stt_adapter") as mock_create:
        stt = mock_create.return_value
        stt.transcribe = Mock(return_value="test transcript")
        yield stt


@pytest.fixture
def mock_tts():
    """Create a mock TTS provider."""
    with patch("app.services.voice_session.create_tts_provider") as mock_create:
        tts = Mock()
        tts.sample_rate = 24000
        tts.synthesize_streaming = Mock(return_value=iter([b"audio1", b"audio2"]))
        mock_create.return_value = tts
        yield tts


@pytest.fixture
def voice_service(mock_agent, mock_stt, mock_tts):
    """Create a voice session service for testing."""
    service = VoiceSessionService(agent=mock_agent, stt_provider="mms", tts_provider="sesame")
    yield service
    service.close()
    service._worker.shutdown(wait=True)


class TestVoiceSessionService:
    """Test suite for VoiceSessionService."""

    def test_initialization(self, voice_service):
        """Test service initialization."""
        assert voice_service.sample_rate == 16000
        assert voice_service.vad_threshold == 0.01
        assert len(voice_service.audio_buffer) == 0
        assert voice_service.silence_frames == 0

    def test_calculate_rms(self, voice_service):
        """Test RMS calculation."""
        # Silent audio
        silent = np.zeros(1000)
        rms_silent = voice_service._calculate_rms(silent)
        assert rms_silent == 0.0

        # Loud audio
        loud = np.ones(1000) * 0.5
        rms_loud = voice_service._calculate_rms(loud)
        assert rms_loud == 0.5

    def test_empty_frames_are_ignored_and_preroll_preserves_soft_onset(self, voice_service):
        voice_service.add_audio_chunk(b"")
        assert voice_service.buffered_samples == 0
        quiet = np.full(1024, 100, dtype=np.int16)
        for _ in range(3):
            voice_service.add_audio_chunk(quiet.tobytes())
        voice_service.add_audio_chunk(np.full(1024, 4000, dtype=np.int16).tobytes())
        audio = voice_service.take_audio()
        assert len(audio) == 3072
        assert audio[0] == pytest.approx(100 / 32768)
        assert not voice_service._pre_roll

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [True, False])
    async def test_announces_rate_after_provider_initializes(
        self, voice_service, mock_tts, streaming
    ):
        def synthesize(text):
            mock_tts.sample_rate = 48000
            yield b"pcm"

        mock_tts.synthesize_streaming.side_effect = synthesize
        responses = [
            event async for event in voice_service.process_with_agent("hi", use_streaming=streaming)
        ]
        start = next(i for i, event in enumerate(responses) if event["type"] == "audio_start")
        assert responses[start]["sample_rate"] == 48000
        assert responses[start + 1]["type"] == "audio_chunk"

    @pytest.mark.asyncio
    async def test_announces_audio_format_once_per_turn(self, voice_service, mock_agent, mock_tts):
        mock_agent.stream_complete_text.return_value = iter(
            ["First sentence. ", "Second sentence. ", "Tail"]
        )
        mock_tts.synthesize_streaming.side_effect = lambda text: iter([b"pcm"])
        responses = [event async for event in voice_service.process_with_agent("hi")]
        assert mock_tts.synthesize_streaming.call_count == 3
        assert [r["type"] for r in responses].count("audio_start") == 1
        assert [r["type"] for r in responses].count("audio_chunk") == 3

    def test_detect_speech(self, voice_service):
        """Test VAD (voice activity detection)."""
        # Silent audio
        silent = np.zeros(1000)
        assert not voice_service._detect_speech(silent)

        # Speech audio (above threshold)
        speech = np.ones(1000) * 0.05  # Above 0.01 threshold
        assert voice_service._detect_speech(speech)

    def test_add_audio_chunk(self, voice_service, mock_stt):
        """Test adding audio chunks."""
        # Create PCM audio chunk (16-bit signed int)
        audio_np = np.ones(1600) * 0.1  # 100ms at 16kHz
        audio_int16 = (audio_np * 32768).astype(np.int16)
        audio_bytes = audio_int16.tobytes()

        # Add first chunk
        voice_service.add_audio_chunk(audio_bytes)
        assert len(voice_service.audio_buffer) == 1

        # Add more chunks to trigger STT
        for _ in range(10):
            voice_service.add_audio_chunk(audio_bytes)

        # Audio ingestion must stay cheap; transcription runs on the worker.
        mock_stt.transcribe.assert_not_called()

    def test_phrase_boundary_detection(self, voice_service):
        """Test phrase boundary detection."""
        # Add silent chunks
        silent = np.zeros(1600).astype(np.int16)
        silent_bytes = silent.tobytes()

        assert not voice_service.check_phrase_boundary()
        voice_service.add_audio_chunk(np.full(1600, 4000, dtype=np.int16).tobytes())

        # Add enough silent chunks to trigger boundary
        for _ in range(9):
            voice_service.add_audio_chunk(silent_bytes)

        assert voice_service.check_phrase_boundary()

    @pytest.mark.asyncio
    async def test_get_final_transcript(self, voice_service, mock_stt):
        """Test final transcript extraction."""
        # Add some audio
        audio_np = np.ones(1600) * 0.1
        audio_int16 = (audio_np * 32768).astype(np.int16)
        audio_bytes = audio_int16.tobytes()

        voice_service.add_audio_chunk(audio_bytes)

        # Get final transcript
        transcript = await voice_service.transcribe(voice_service.take_audio())

        assert mock_stt.transcribe.called
        assert transcript == "test transcript"
        assert len(voice_service.audio_buffer) == 0
        assert voice_service.silence_frames == 0

    @pytest.mark.asyncio
    async def test_close_before_response_finalizer(self, voice_service):
        closed = threading.Event()

        def response(*args):
            try:
                yield {"type": "text_start"}
            finally:
                closed.set()

        voice_service._process_with_agent = response
        stream = voice_service.process_with_agent("hello")
        await anext(stream)
        voice_service.close()
        await stream.aclose()
        voice_service._worker.shutdown(wait=True)
        assert closed.is_set()
        assert not voice_service._response_iterators

    @pytest.mark.asyncio
    async def test_process_with_agent_streaming(self, voice_service, mock_agent, mock_tts):
        """Test processing with streaming agent."""
        transcript = "Hello, how are you?"

        responses = []
        async for response in voice_service.process_with_agent(
            transcript=transcript, chat_id=1, use_streaming=True
        ):
            responses.append(response)

        # Check responses
        assert any(r["type"] == "text_start" for r in responses)
        assert any(r["type"] == "text_chunk" for r in responses)
        assert any(r["type"] == "text_complete" for r in responses)
        assert any(r["type"] == "audio_start" for r in responses)
        assert any(r["type"] == "audio_chunk" for r in responses)
        assert any(r["type"] == "audio_complete" for r in responses)

        # Check agent was called
        mock_agent.stream_complete_text.assert_called_once()

    @pytest.mark.asyncio
    async def test_process_with_agent_non_streaming(self, voice_service, mock_agent, mock_tts):
        """Test processing with non-streaming agent."""
        # Make streaming raise NotImplementedError
        mock_agent.stream_complete_text.side_effect = NotImplementedError()

        transcript = "Hello, how are you?"

        responses = []
        async for response in voice_service.process_with_agent(
            transcript=transcript, chat_id=1, use_streaming=True
        ):
            responses.append(response)

        # Should fall back to complete_text
        mock_agent.complete_text.assert_called_once()
        assert any(r["type"] == "text_complete" for r in responses)

    @pytest.mark.asyncio
    async def test_starts_tts_after_first_complete_sentence(
        self, voice_service, mock_agent, mock_tts
    ):
        mock_agent.stream_complete_text.return_value = iter(["First sentence. ", "Second sentence"])

        responses = [
            response
            async for response in voice_service.process_with_agent(
                transcript="test", chat_id=1, use_streaming=True
            )
        ]

        first_audio = next(
            index for index, item in enumerate(responses) if item["type"] == "audio_chunk"
        )
        text_complete = next(
            index for index, item in enumerate(responses) if item["type"] == "text_complete"
        )
        assert first_audio < text_complete
        assert [call.args[0] for call in mock_tts.synthesize_streaming.call_args_list] == [
            "First sentence.",
            "Second sentence",
        ]

    def test_reset(self, voice_service):
        """Test session reset."""
        # Add some state
        audio_np = np.ones(1600) * 0.1
        audio_int16 = (audio_np * 32768).astype(np.int16)
        voice_service.add_audio_chunk(audio_int16.tobytes())
        voice_service.transcript_buffer = "test"
        voice_service.silence_frames = 5

        # Reset
        voice_service.reset()

        assert len(voice_service.audio_buffer) == 0
        assert voice_service.transcript_buffer == ""
        assert voice_service.silence_frames == 0

    @pytest.mark.asyncio
    async def test_error_handling(self, voice_service, mock_agent):
        """Test error handling in agent processing."""
        mock_agent.stream_complete_text.side_effect = Exception("Test error")
        mock_agent.complete_text.side_effect = Exception("Test error")

        responses = []
        async for response in voice_service.process_with_agent(
            transcript="test", use_streaming=True
        ):
            responses.append(response)

        # Should yield error response
        assert any(r["type"] == "error" for r in responses)
        error_response = next(r for r in responses if r["type"] == "error")
        assert "Test error" in error_response["message"]

    @pytest.mark.asyncio
    async def test_missing_local_tts_runtime_returns_contract_error(self, voice_service, mock_tts):
        """Test missing local runtime returns a legible voice contract error."""
        mock_tts.synthesize_streaming.side_effect = RuntimeError(
            "Qwen3 TTS on Apple Silicon requires the optional MLX Audio runtime."
        )

        responses = []
        async for response in voice_service.process_with_agent(
            transcript="test", use_streaming=True
        ):
            responses.append(response)

        error_response = next(r for r in responses if r["type"] == "error")
        assert "requires the optional MLX Audio runtime" in error_response["message"]

    def test_close_releases_tts_provider(self, voice_service, mock_tts):
        mock_tts.close = Mock()

        voice_service.close()
        voice_service._worker.shutdown(wait=True)

        mock_tts.close.assert_called_once_with()


def test_ready_tts_segments_retains_unfinished_tail():
    segments, tail = _ready_tts_segments("One sentence. A partial")

    assert segments == ["One sentence."]
    assert tail == "A partial"


def test_decimal_across_tokens_is_not_split():
    segments, tail = _ready_tts_segments("The value is 3.")
    assert segments == []
    segments, tail = _ready_tts_segments(tail + "14 today.", final=True)
    assert segments == ["The value is 3.14 today."]
    assert tail == ""


@pytest.mark.parametrize("frame_samples", [1024, 1600, 4096])
def test_vad_uses_sample_duration(voice_service, frame_samples):
    silent = np.zeros(frame_samples, dtype=np.int16).tobytes()
    for _ in range(20):
        voice_service.add_audio_chunk(silent)
    assert not voice_service.check_phrase_boundary()
    assert not voice_service.audio_buffer
    voice_service.add_audio_chunk(np.full(frame_samples, 4000, dtype=np.int16).tobytes())
    count = 0
    while not voice_service.check_phrase_boundary():
        voice_service.add_audio_chunk(silent)
        count += 1
    assert 12800 <= count * frame_samples < 12800 + frame_samples


@pytest.mark.asyncio
async def test_cancellation_keeps_event_loop_responsive_and_closes_generator(
    voice_service, mock_tts
):
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()

    def slow_tts(text):
        try:
            entered.set()
            release.wait(5)
            yield b"stale"
        finally:
            closed.set()

    mock_tts.synthesize_streaming.side_effect = slow_tts
    events = []

    async def consume():
        async for event in voice_service.process_with_agent("hello"):
            events.append(event)

    task = asyncio.create_task(consume())
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 0.2)
        assert not any(e["type"] == "audio_chunk" for e in events)
    finally:
        release.set()
    assert await asyncio.to_thread(closed.wait, 2)


class TestVoiceSessionServiceIntegration:
    """Integration tests for voice session workflow."""

    @pytest.mark.asyncio
    async def test_full_audio_to_transcript_flow(self, voice_service, mock_stt):
        """Test full flow from audio to transcript."""
        # Simulate receiving audio chunks
        audio_np = np.ones(1600) * 0.1
        audio_int16 = (audio_np * 32768).astype(np.int16)
        audio_bytes = audio_int16.tobytes()

        # Add speech chunks
        for _ in range(10):
            voice_service.add_audio_chunk(audio_bytes)

        # Add silence to trigger boundary
        silent = np.zeros(1600).astype(np.int16)
        for _ in range(9):
            voice_service.add_audio_chunk(silent.tobytes())

        # Check boundary detected
        assert voice_service.check_phrase_boundary()

        # Get final transcript
        transcript = await voice_service.transcribe(voice_service.take_audio())
        assert transcript == "test transcript"


@pytest.mark.asyncio
async def test_process_with_agent_does_not_block_event_loop(voice_service, mock_agent, mock_tts):
    """Blocking LLM and TTS iterators must run off the asyncio event loop."""
    import time

    def slow_llm(**kwargs):
        time.sleep(0.05)
        yield "Hello "
        time.sleep(0.05)
        yield "world"

    def slow_tts(text):
        time.sleep(0.05)
        yield b"pcm1"

    mock_agent.stream_complete_text.side_effect = slow_llm
    mock_tts.synthesize_streaming.side_effect = slow_tts

    ticks = 0
    done = asyncio.Event()

    async def heartbeat():
        nonlocal ticks
        while not done.is_set():
            ticks += 1
            await asyncio.sleep(0.01)

    task = asyncio.create_task(heartbeat())
    try:
        events = [
            event
            async for event in voice_service.process_with_agent(
                transcript="hi",
                use_streaming=True,
            )
        ]
    finally:
        done.set()
        await task

    assert ticks >= 3
    assert any(
        event["type"] == "text_complete" and event["text"] == "Hello world" for event in events
    )
    assert any(event["type"] == "audio_chunk" and event["audio"] == b"pcm1" for event in events)


@pytest.mark.asyncio
async def test_cancellation_stops_streaming_llm_and_closes_generator(
    voice_service, mock_agent, mock_tts
):
    """Cancelling a streaming turn stops LLM iteration, closes the generator, and skips TTS."""
    first_chunk_emitted = threading.Event()
    llm_closed = threading.Event()
    produced_chunks: list[str] = []

    def slow_llm(**kwargs):
        try:
            produced_chunks.append("chunk-1")
            first_chunk_emitted.set()
            yield "chunk-1 "
            for index in range(2, 20):
                produced_chunks.append(f"chunk-{index}")
                yield f"chunk-{index}. "
        finally:
            llm_closed.set()

    mock_agent.stream_complete_text.side_effect = slow_llm

    stream = voice_service.process_with_agent("hello", use_streaming=True)
    received = []
    try:
        received.append(await anext(stream))  # text_start
        received.append(await anext(stream))  # text_chunk ("chunk-1 ")
        assert first_chunk_emitted.is_set()
        voice_service.cancel_active_turn()
        remaining = [event async for event in stream]
        received.extend(remaining)
    finally:
        await stream.aclose()

    assert await asyncio.to_thread(llm_closed.wait, 2.0)
    assert len(produced_chunks) <= 2
    assert mock_tts.synthesize_streaming.call_count == 0
    assert not any(event["type"] == "audio_chunk" for event in received)


@pytest.mark.asyncio
async def test_cancellation_stops_non_streaming_before_tts(voice_service, mock_agent, mock_tts):
    """Cancelling during blocking complete_text prevents TTS from running afterward."""
    entered = threading.Event()
    release = threading.Event()

    def slow_complete(**kwargs):
        entered.set()
        release.wait(timeout=5.0)
        return Mock(choices=[Mock(message=Mock(content="Should never be spoken."))])

    mock_agent.complete_text.side_effect = slow_complete
    events = []

    async def consume():
        async for event in voice_service.process_with_agent("hello", use_streaming=False):
            events.append(event)

    task = asyncio.create_task(consume())
    try:
        assert await asyncio.to_thread(entered.wait, 2.0)
        voice_service.cancel_active_turn()
        release.set()
        await asyncio.wait_for(task, timeout=2.0)
    finally:
        release.set()

    mock_tts.synthesize_streaming.assert_not_called()
    assert events == []


@pytest.mark.asyncio
async def test_cancellation_stops_multi_chunk_tts_between_chunks(
    voice_service, mock_agent, mock_tts
):
    """Cancelling mid-TTS stops generating further audio chunks and closes the TTS generator."""
    tts_closed = threading.Event()
    produced_chunks: list[bytes] = []

    def multi_chunk_tts(text):
        try:
            for index in range(10):
                chunk = f"pcm-{index}".encode()
                produced_chunks.append(chunk)
                yield chunk
        finally:
            tts_closed.set()

    mock_agent.stream_complete_text.return_value = iter(["Hello."])
    mock_tts.synthesize_streaming.side_effect = multi_chunk_tts

    stream = voice_service.process_with_agent("hello", use_streaming=True)
    audio_events = []
    try:
        async for event in stream:
            if event["type"] == "audio_chunk":
                audio_events.append(event)
                voice_service.cancel_active_turn()
    finally:
        await stream.aclose()

    assert await asyncio.to_thread(tts_closed.wait, 2.0)
    assert len(audio_events) == 1
    assert len(produced_chunks) <= 2


@pytest.mark.asyncio
async def test_process_with_agent_uses_single_worker_thread_for_stream_and_tts(
    voice_service, mock_agent, mock_tts
):
    """LLM/TTS iterators are created, consumed, and closed on the same worker thread."""
    loop_thread = threading.get_ident()
    threads: dict[str, int] = {}

    def llm(**kwargs):
        threads["llm_start"] = threading.get_ident()
        try:
            yield "Hello there."
            threads["llm_after_yield"] = threading.get_ident()
        finally:
            threads["llm_close"] = threading.get_ident()

    def tts(text):
        threads["tts_start"] = threading.get_ident()
        try:
            yield b"pcm1"
            threads["tts_after_yield"] = threading.get_ident()
        finally:
            threads["tts_close"] = threading.get_ident()

    mock_agent.stream_complete_text.side_effect = llm
    mock_tts.synthesize_streaming.side_effect = tts

    events = [event async for event in voice_service.process_with_agent("hi", use_streaming=True)]
    assert any(event["type"] == "audio_complete" for event in events)

    unique_threads = set(threads.values())
    assert len(unique_threads) == 1
    assert next(iter(unique_threads)) != loop_thread
