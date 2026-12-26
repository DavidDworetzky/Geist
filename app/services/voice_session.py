"""
Voice session service for handling real-time audio streaming, STT, VAD,
tool-orchestrated LLM turns, and TTS.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import logging
import re
import threading
from collections import deque
from collections.abc import AsyncGenerator, Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from contextvars import copy_context
from typing import Any

import numpy as np

from agents.base_agent import BaseAgent
from agents.models.tool_calling import ModelRequestConfig
from app.services.stt import create_stt_adapter
from app.services.tts import TTSProvider, create_tts_provider
from app.services.vad import VADProvider, create_vad


logger = logging.getLogger(__name__)
SEGMENT_BOUNDARY = re.compile(r"[.!?](?:[\"')\]]+)?\s+")
MAX_UNPUNCTUATED_SEGMENT = 180


def _event_payload(payload: Any) -> dict[str, Any]:
    """Return an orchestrator event payload as a plain dict, as the chat SSE stream does."""
    if dataclasses.is_dataclass(payload) and not isinstance(payload, type):
        payload = dataclasses.asdict(payload)
    return payload if isinstance(payload, dict) else {}


def _ready_tts_segments(text: str, *, final: bool = False) -> tuple[list[str], str]:
    """Split stable response text without speaking an unfinished phrase."""

    segments: list[str] = []
    remaining = text
    while remaining:
        boundary = SEGMENT_BOUNDARY.search(remaining)
        if boundary:
            segment = remaining[: boundary.end()].strip()
            remaining = remaining[boundary.end() :]
            if segment:
                segments.append(segment)
            continue
        if len(remaining) >= MAX_UNPUNCTUATED_SEGMENT:
            split_at = remaining.rfind(" ", 0, MAX_UNPUNCTUATED_SEGMENT)
            if split_at <= 0:
                split_at = MAX_UNPUNCTUATED_SEGMENT
            segment = remaining[:split_at].strip()
            remaining = remaining[split_at:].lstrip()
            if segment:
                segments.append(segment)
            continue
        break
    if final and remaining.strip():
        segments.append(remaining.strip())
        remaining = ""
    return segments, remaining


class VoiceSessionService:
    """Service for managing voice streaming sessions.

    Handles:
    - Audio buffering and VAD-based phrase segmentation
    - Multilingual speech-to-text transcription
    - Tool-orchestrated (via ``ChatOrchestrator``) or direct LLM completion
    - Text-to-speech synthesis of assistant prose only (never raw tool payloads)
    """

    def __init__(
        self,
        agent: BaseAgent,
        stt_provider: str = "mms",
        tts_provider: str = "sesame",
        sample_rate: int = 16000,
        vad_threshold: float = 0.01,
        silence_duration_ms: int = 800,
        *,
        stt_language: str = "auto",
        vad_provider: str = "auto",
        silero_vad_threshold: float = 0.5,
        orchestrator: Any | None = None,
        workspace_id: int | None = None,
        enable_tools: bool = True,
        memory_enabled: bool = False,
        memory_mode: str = "private",
        folder_id: int | None = None,
        agentic_mode: bool = False,
        enable_intent_router: bool = False,
        system_prompt_builder: Callable[[str], str] | None = None,
        **provider_kwargs: Any,
    ) -> None:
        """Initialize the voice session service.

        Args:
            agent: Agent to use for text completion or tool-orchestrated turns.
            stt_provider: STT provider key (e.g. ``"local_whisper"``, ``"mms"``, ``"whisper"``).
            tts_provider: TTS provider key (e.g. ``"sesame"``, ``"openai"``, ``"kokoro"``).
            sample_rate: Audio sample rate in Hz.
            vad_threshold: RMS energy threshold for RMS VAD / Silero fallback.
            silence_duration_ms: Trailing silence duration triggering a phrase boundary.
            stt_language: Language code (``"auto"`` or ISO-639-1 / ISO-639-3 code).
            vad_provider: VAD provider (``"auto"``, ``"silero"``, or ``"rms"``).
            silero_vad_threshold: Speech probability threshold for Silero VAD.
            orchestrator: Optional ``ChatOrchestrator`` for tool-enabled voice turns.
            workspace_id: Workspace identifier for tool orchestration and approvals.
                Required when tool orchestration is enabled.
            enable_tools: Whether to route turns through ``orchestrator`` when provided.
            memory_enabled: The chat's memory setting for orchestrated turns.
                Defaults to off so an unresolved chat is never stored as memory.
            memory_mode: The chat's memory visibility (``"public"`` or ``"private"``).
            folder_id: The chat's private memory folder, if any.
            agentic_mode: Whether orchestrated turns may run the agentic goal loop.
            enable_intent_router: Whether orchestrated turns use the tool intent router.
            system_prompt_builder: Builds the per-turn system prompt (including memory
                context) from the transcript; overrides ``system_prompt`` when set.
            **provider_kwargs: Additional provider-specific keyword arguments.
        """
        if orchestrator is not None and enable_tools and workspace_id is None:
            raise ValueError("workspace_id is required for tool-enabled voice sessions")
        self.agent = agent
        self.sample_rate = sample_rate
        self.vad_threshold = vad_threshold
        self.silence_duration_ms = silence_duration_ms
        self.stt_language = stt_language or "auto"
        self.orchestrator = orchestrator
        self.workspace_id = workspace_id
        self.enable_tools = enable_tools
        self.memory_enabled = memory_enabled
        self.memory_mode = memory_mode
        self.folder_id = folder_id
        self.agentic_mode = agentic_mode
        self.enable_intent_router = enable_intent_router
        self.system_prompt_builder = system_prompt_builder

        # Resolve fallback language for MMS when stt_language is "auto".
        stt_kwargs = dict(provider_kwargs)
        if "default_language" not in stt_kwargs and provider_kwargs.get("language"):
            stt_kwargs["default_language"] = provider_kwargs["language"]

        # Initialize STT
        self.stt = create_stt_adapter(stt_provider, **stt_kwargs)

        # Initialize TTS
        self.tts: TTSProvider = create_tts_provider(tts_provider, **provider_kwargs)

        # Initialize VAD
        self.vad: VADProvider = create_vad(
            provider=vad_provider,
            rms_threshold=vad_threshold,
            silero_threshold=silero_vad_threshold,
            sample_rate=sample_rate,
        )

        # Audio buffer
        self._audio_lock = threading.Lock()
        self.audio_buffer: deque[np.ndarray] = deque()
        self._pre_roll: deque[np.ndarray] = deque(maxlen=2)
        self.transcript_buffer = ""
        self.silence_frames = 0
        self.silence_samples = 0
        self.buffered_samples = 0
        self.has_speech = False
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice-session")
        self._closed = False
        self._response_iterators: set[Generator[dict[str, Any], None, None]] = set()
        self._cancellation_lock = threading.Lock()
        self._active_cancellation: threading.Event | None = None
        self._active_cancellations: set[threading.Event] = set()
        self._pending_cancellations: deque[threading.Event] = deque()

        self.logger = logging.getLogger(__name__)

    def _calculate_rms(self, audio_chunk: np.ndarray) -> float:
        """Calculate RMS (root mean square) of an audio chunk."""
        return float(np.sqrt(np.mean(audio_chunk**2)))

    def _detect_speech(self, audio_chunk: np.ndarray) -> bool:
        """Detect speech in an audio chunk using the configured VAD provider."""
        return self.vad.is_speech(audio_chunk)

    def add_audio_chunk(self, audio_chunk: bytes) -> str | None:
        """Buffer PCM without running STT inference on the capture/control thread.

        Args:
            audio_chunk: Raw audio bytes (PCM 16-bit signed integer, mono).

        Returns:
            None. The endpoint schedules partial transcription on the worker.
        """
        if not audio_chunk:
            return None
        if len(audio_chunk) % 2:
            raise ValueError("Audio must contain complete PCM16 samples")
        audio_np = np.frombuffer(audio_chunk, dtype=np.int16).astype(np.float32) / 32768.0
        with self._audio_lock:
            if self._detect_speech(audio_np):
                if not self.has_speech:
                    self.audio_buffer.extend(self._pre_roll)
                    self.buffered_samples += sum(len(chunk) for chunk in self._pre_roll)
                    self._pre_roll.clear()
                self.has_speech = True
                self.silence_samples = 0
                self.silence_frames = 0
            else:
                self.silence_samples += len(audio_np)
                self.silence_frames += 1
            if self.has_speech:
                self.audio_buffer.append(audio_np)
                self.buffered_samples += len(audio_np)
            else:
                self._pre_roll.append(audio_np)
        return None

    def check_phrase_boundary(self) -> bool:
        """Check if we've reached a phrase boundary (silence detected).

        Returns:
            True if a phrase boundary was detected.
        """
        with self._audio_lock:
            return self.has_speech and (
                self.silence_samples * 1000 >= self.sample_rate * self.silence_duration_ms
                or self.buffered_samples >= self.sample_rate * 30
            )

    def take_audio(self) -> np.ndarray:
        """Return all buffered audio samples for the current utterance and reset buffer state."""
        with self._audio_lock:
            audio = (
                np.concatenate(list(self.audio_buffer))
                if self.audio_buffer
                else np.array([], dtype=np.float32)
            )
        self.reset()
        return audio

    async def transcribe(self, audio: np.ndarray, *, language: str | None = None) -> str:
        """Transcribe an audio array using the configured STT adapter and language.

        Args:
            audio: Mono float32 samples at ``self.sample_rate``.
            language: Optional per-call language override; defaults to ``self.stt_language``.

        Returns:
            Transcribed text string.
        """
        if not audio.size:
            return ""
        target_language = language if language is not None else self.stt_language
        return str(await self._run(self.stt.transcribe, audio, language=target_language))

    def cancel_active_turn(self) -> None:
        """Signal cooperative cancellation for any in-flight LLM, TTS, or orchestrator turn."""
        with self._cancellation_lock:
            for event in list(self._active_cancellations):
                event.set()
            if self._active_cancellation is not None:
                self._active_cancellation.set()

    def _claim_turn_cancellation(self) -> threading.Event:
        """Claim the cancellation token prepared by ``process_with_agent`` for this turn."""
        with self._cancellation_lock:
            if self._pending_cancellations:
                return self._pending_cancellations.popleft()
            cancellation = threading.Event()
            self._active_cancellations.add(cancellation)
            self._active_cancellation = cancellation
            return cancellation

    async def _run(self, function: Any, *args: Any, **kwargs: Any) -> Any:
        if self._closed:
            raise RuntimeError("Voice session is closed")
        return await asyncio.get_running_loop().run_in_executor(
            self._worker, copy_context().run, functools.partial(function, *args, **kwargs)
        )

    async def process_with_agent(
        self,
        transcript: str,
        chat_id: int | None = None,
        system_prompt: str | None = None,
        use_streaming: bool = True,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Process a user transcript asynchronously and yield response/tool/audio events."""
        # Advance on one dedicated worker thread: keeps blocking LLM/TTS off the
        # event loop, preserves single-thread affinity for generator creation and
        # consumption, and propagates cooperative cancellation + generator close.
        if self._closed:
            raise RuntimeError("Voice session is closed")
        cancellation = threading.Event()
        with self._cancellation_lock:
            self._active_cancellations.add(cancellation)
            self._pending_cancellations.append(cancellation)
            self._active_cancellation = cancellation
        iterator = self._process_with_agent(transcript, chat_id, system_prompt, use_streaming)
        self._response_iterators.add(iterator)
        sentinel = object()
        try:
            while True:
                if cancellation.is_set():
                    return
                event = await self._run(next, iterator, sentinel)
                if event is sentinel or cancellation.is_set():
                    return
                yield event
        finally:
            cancellation.set()
            with self._cancellation_lock:
                self._active_cancellations.discard(cancellation)
                with suppress(ValueError):
                    self._pending_cancellations.remove(cancellation)
                if self._active_cancellation is cancellation:
                    self._active_cancellation = None
            if iterator in self._response_iterators:
                self._response_iterators.remove(iterator)
                if not self._closed:
                    with suppress(RuntimeError):
                        self._worker.submit(iterator.close)

    def _process_with_orchestrator(
        self,
        transcript: str,
        chat_id: int | None,
        system_prompt: str | None,
        *,
        cancellation: threading.Event | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        """Route a spoken turn through ``ChatOrchestrator`` with mandatory UI approval gates.

        Forwards structured tool lifecycle events to the WebSocket client while
        synthesizing only natural-language assistant prose to TTS.
        """
        if cancellation is None:
            cancellation = threading.Event()
            with self._cancellation_lock:
                self._active_cancellations.add(cancellation)
                self._active_cancellation = cancellation

        run_id: str | None = None
        text_started = False
        full_text = ""
        pending_tts_text = ""
        audio_started = False
        emitted_terminal_audio = False

        assert self.orchestrator is not None
        if self.system_prompt_builder is not None:
            system_prompt = self.system_prompt_builder(transcript)
        config = ModelRequestConfig()
        stream = self.orchestrator.stream(
            backend=self.agent,
            prompt=transcript,
            workspace_id=self.workspace_id,
            chat_id=chat_id,
            config=config,
            system_prompt=system_prompt,
            enable_tools=True,
            enable_intent_router=self.enable_intent_router,
            memory_enabled=self.memory_enabled,
            memory_mode=self.memory_mode,
            folder_id=self.folder_id,
            interactive=True,
            agentic_mode=self.agentic_mode,
            cancellation=cancellation,
        )

        try:
            for stream_event in stream:
                if cancellation.is_set():
                    break
                kind = stream_event.event
                payload = _event_payload(stream_event.payload)

                if kind == "run_started":
                    run_id = payload.get("run_id")
                    yield {
                        "type": "run_started",
                        "run_id": run_id,
                        "chat_id": payload.get("chat_id", chat_id),
                    }
                elif kind == "delta":
                    delta = str(payload.get("text") or "")
                    if not delta:
                        continue
                    if not text_started:
                        text_started = True
                        yield {"type": "text_start"}
                    full_text += delta
                    pending_tts_text += delta
                    yield {"type": "text_chunk", "text": delta}
                    segments, pending_tts_text = _ready_tts_segments(pending_tts_text)
                    for segment in segments:
                        if cancellation.is_set():
                            break
                        audio_started = yield from self._synthesize_events(
                            segment, audio_started, cancellation=cancellation
                        )
                        if cancellation.is_set():
                            break
                elif kind == "tool_call":
                    # Never feed raw tool call JSON/arguments into TTS.
                    yield {
                        "type": "tool_call",
                        "run_id": run_id,
                        "tool_call": payload,
                    }
                    if payload.get("status") == "awaiting_approval":
                        yield {
                            "type": "tool_approval_required",
                            "run_id": run_id,
                            "tool_call": payload,
                        }
                elif kind == "tool_result":
                    # Never feed raw tool result payloads into TTS.
                    yield {
                        "type": "tool_result",
                        "run_id": run_id,
                        "tool_call": payload,
                    }
                elif kind == "final":
                    raw_message = payload.get("message")
                    final_text = (
                        "\n".join(raw_message)
                        if isinstance(raw_message, list)
                        else str(raw_message or "")
                    )
                    if not text_started and final_text:
                        text_started = True
                        yield {"type": "text_start"}
                        full_text = final_text
                        pending_tts_text = final_text
                        yield {"type": "text_chunk", "text": final_text}
                    elif final_text and not full_text:
                        full_text = final_text
                        pending_tts_text = final_text
                    if text_started:
                        yield {"type": "text_complete", "text": full_text}
                    tail_segments, pending_tts_text = _ready_tts_segments(
                        pending_tts_text, final=True
                    )
                    for segment in tail_segments:
                        if cancellation.is_set():
                            break
                        audio_started = yield from self._synthesize_events(
                            segment, audio_started, cancellation=cancellation
                        )
                        if cancellation.is_set():
                            break
                    if not cancellation.is_set():
                        emitted_terminal_audio = True
                        yield {"type": "audio_complete"}
                elif kind == "cancelled":
                    yield {
                        "type": "cancelled",
                        "run_id": payload.get("run_id", run_id),
                        "chat_id": payload.get("chat_id", chat_id),
                    }
                elif kind == "error":
                    yield {
                        "type": "error",
                        "message": str(payload.get("message") or "Voice tool run failed"),
                        "code": payload.get("code"),
                    }

            if (
                not emitted_terminal_audio
                and not cancellation.is_set()
                and pending_tts_text.strip()
            ):
                if text_started:
                    yield {"type": "text_complete", "text": full_text}
                tail_segments, _ = _ready_tts_segments(pending_tts_text, final=True)
                for segment in tail_segments:
                    if cancellation.is_set():
                        break
                    audio_started = yield from self._synthesize_events(
                        segment, audio_started, cancellation=cancellation
                    )
                    if cancellation.is_set():
                        break
                if not cancellation.is_set():
                    yield {"type": "audio_complete"}
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()
            with self._cancellation_lock:
                self._active_cancellations.discard(cancellation)
                if self._active_cancellation is cancellation:
                    self._active_cancellation = None

    def _process_with_agent(
        self,
        transcript: str,
        chat_id: int | None = None,
        system_prompt: str | None = None,
        use_streaming: bool = True,
    ) -> Generator[dict[str, Any], None, None]:
        """Process transcript with the orchestrator or agent and yield response events."""
        cancellation = self._claim_turn_cancellation()
        try:
            if cancellation.is_set():
                return

            if self.orchestrator is not None and self.enable_tools:
                yield from self._process_with_orchestrator(
                    transcript=transcript,
                    chat_id=chat_id,
                    system_prompt=system_prompt,
                    cancellation=cancellation,
                )
                return

            # Try streaming if supported and requested
            if use_streaming:
                try:
                    yield {"type": "text_start"}

                    full_text = ""
                    pending_tts_text = ""
                    audio_started = False
                    llm_stream = self.agent.stream_complete_text(
                        prompt=transcript, chat_id=chat_id, system_prompt=system_prompt
                    )
                    try:
                        for chunk in llm_stream:
                            if cancellation.is_set():
                                return
                            full_text += chunk
                            pending_tts_text += chunk
                            yield {"type": "text_chunk", "text": chunk}

                            segments, pending_tts_text = _ready_tts_segments(pending_tts_text)
                            for segment in segments:
                                if cancellation.is_set():
                                    return
                                audio_started = yield from self._synthesize_events(
                                    segment, audio_started, cancellation=cancellation
                                )
                                if cancellation.is_set():
                                    return
                    finally:
                        close = getattr(llm_stream, "close", None)
                        if callable(close):
                            close()

                    if cancellation.is_set():
                        return

                    yield {"type": "text_complete", "text": full_text}

                    tail_segments, _ = _ready_tts_segments(pending_tts_text, final=True)
                    for segment in tail_segments:
                        if cancellation.is_set():
                            return
                        audio_started = yield from self._synthesize_events(
                            segment, audio_started, cancellation=cancellation
                        )
                        if cancellation.is_set():
                            return

                    if not cancellation.is_set():
                        yield {"type": "audio_complete"}

                except NotImplementedError:
                    # Fall back to non-streaming
                    self.logger.info("Streaming not supported, falling back to non-streaming")
                    use_streaming = False

            if not use_streaming:
                if cancellation.is_set():
                    return

                # Non-streaming path
                completion = self.agent.complete_text(
                    prompt=transcript, chat_id=chat_id, system_prompt=system_prompt
                )
                if cancellation.is_set():
                    return

                # Extract text from completion
                if hasattr(completion, "choices") and completion.choices:
                    response_text = completion.choices[0].message.content
                elif hasattr(completion, "messages"):
                    response_text = next(
                        (msg.content for msg in completion.messages if msg.role == "assistant"), ""
                    )
                else:
                    response_text = str(completion)

                yield {"type": "text_start"}
                yield {"type": "text_chunk", "text": response_text}
                yield {"type": "text_complete", "text": response_text}

                # Generate TTS
                yield from self._synthesize_events(response_text, cancellation=cancellation)

                if not cancellation.is_set():
                    yield {"type": "audio_complete"}

        except Exception as error:
            if not cancellation.is_set():
                self.logger.error("Agent processing failed: %s", error)
                yield {"type": "error", "message": str(error)}
        finally:
            with self._cancellation_lock:
                self._active_cancellations.discard(cancellation)
                if self._active_cancellation is cancellation:
                    self._active_cancellation = None

    def _synthesize_events(
        self,
        text: str,
        started: bool = False,
        *,
        cancellation: threading.Event | None = None,
    ) -> Generator[dict[str, Any], None, bool]:
        """Yield PCM events for one segment; announce the format once per turn."""
        if cancellation is not None and cancellation.is_set():
            return started
        stream = self.tts.synthesize_streaming(text)
        try:
            for chunk in stream:
                if cancellation is not None and cancellation.is_set():
                    break
                if not started:
                    # Providers learn the actual rate during initialization.
                    yield {
                        "type": "audio_start",
                        "encoding": "pcm_s16le",
                        "sample_rate": self.tts.sample_rate,
                        "channels": 1,
                    }
                    started = True
                if cancellation is not None and cancellation.is_set():
                    break
                yield {"type": "audio_chunk", "audio": chunk}
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()
        return started

    def reset(self) -> None:
        """Reset audio buffers and VAD state."""
        with self._audio_lock:
            self.audio_buffer.clear()
            self._pre_roll.clear()
            self.transcript_buffer = ""
            self.silence_frames = 0
            self.silence_samples = 0
            self.buffered_samples = 0
            self.has_speech = False
            self.vad.reset()
        self.logger.info("Voice session reset")

    def close(self) -> None:
        """Cancel active turns and release provider resources when the session ends."""
        if self._closed:
            return
        self._closed = True
        self.cancel_active_turn()
        self.reset()
        for iterator in list(self._response_iterators):
            with suppress(RuntimeError):
                self._worker.submit(iterator.close)
        self._response_iterators.clear()
        close = getattr(self.tts, "close", None)
        if callable(close):
            with suppress(RuntimeError):
                self._worker.submit(close)
        self._worker.shutdown(wait=False)
