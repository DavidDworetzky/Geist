"""
Voice chat WebSocket and HTTP endpoints for real-time audio streaming,
multilingual STT, tool-orchestrated turns, barge-in, and concurrency caps.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import threading
from contextlib import aclosing, suppress
from typing import Any, Literal

from fastapi import (
    APIRouter,
    File,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.params import Param
from starlette.concurrency import run_in_threadpool
from starlette.websockets import WebSocketState

from agents.agent_context import AgentContext
from agents.base_agent import BaseAgent
from agents.prompt.prompt import AGENT_PROMPTS
from app.environment import provider_setting
from app.models.live_voice import (
    LiveSessionRequest,
    LiveSessionResponse,
)
from app.models.local_live_voice import LocalLiveVoiceConfig
from app.models.user_settings import AgentConfigRequest
from app.services.agent_context_provider import get_default_agent_context
from app.services.dictation import MAX_DICTATION_BYTES, transcribe_dictation
from app.services.live_voice import LIVE_PROVIDER, create_live_session
from app.services.local_live_voice import (
    local_voice_backend,
    local_voice_provider,
    serve_local_voice,
)
from app.services.user_settings_service import UserSettingsService


logger = logging.getLogger(__name__)
router = APIRouter()

DEFAULT_PROMPT = AGENT_PROMPTS.get("default", "You are a helpful assistant.")
DEFAULT_MAX_VOICE_STREAM_SESSIONS = 2

_voice_stream_lock = threading.Lock()
_active_voice_stream_sessions = 0


def _max_voice_stream_sessions() -> int:
    """Return the configured maximum concurrent pipeline voice sessions."""
    raw = os.getenv("GEIST_MAX_VOICE_STREAM_SESSIONS")
    if raw is None or not raw.strip():
        return DEFAULT_MAX_VOICE_STREAM_SESSIONS
    try:
        return max(1, int(raw))
    except ValueError:
        return DEFAULT_MAX_VOICE_STREAM_SESSIONS


def _acquire_voice_stream_slot() -> bool:
    """Reserve a pipeline voice concurrency slot if capacity remains."""
    global _active_voice_stream_sessions
    with _voice_stream_lock:
        if _active_voice_stream_sessions >= _max_voice_stream_sessions():
            return False
        _active_voice_stream_sessions += 1
        return True


def _release_voice_stream_slot() -> None:
    """Release a previously reserved pipeline voice concurrency slot."""
    global _active_voice_stream_sessions
    with _voice_stream_lock:
        _active_voice_stream_sessions = max(0, _active_voice_stream_sessions - 1)


def _get_voice_orchestrator() -> Any | None:
    """Return the shared ChatOrchestrator when available without circular import."""
    try:
        import app.main as main_module

        return getattr(main_module, "chat_orchestrator", None)
    except Exception:
        logger.debug("ChatOrchestrator unavailable for voice session", exc_info=True)
        return None


def _unwrap_param(value: Any) -> Any:
    """Unwrap FastAPI Query/Param default objects when endpoints are called directly in tests."""
    return value.default if isinstance(value, Param) else value


def _resolve_voice_turn_settings(
    session_id: int,
    memory_enabled: bool | None,
    memory_mode: str | None,
    folder_id: int | None,
) -> dict[str, Any]:
    """Resolve the workspace and chat privacy settings a voice turn must share with chat.

    Stored chat settings win, exactly as for typed chat turns. For a chat that has no
    stored row yet, the client's current settings apply; anything the client omits
    falls back to memory off and private so a voice turn is never less private than
    the chat it belongs to.
    """
    from app.main import (
        chat_system_prompt,
        intent_router_enabled,
        resolved_agentic_mode,
        resolved_memory_settings,
    )
    from app.models.completion import CompleteTextParams
    from app.models.database.geist_user import get_default_workspace
    from app.services.memory_context import build_memory_context

    workspace_id = get_default_workspace().workspace_id
    params = CompleteTextParams(
        prompt="",
        memory_enabled=False if memory_enabled is None else memory_enabled,
        memory_mode=memory_mode or "private",
        folder_id=folder_id,
    )
    resolved_enabled, resolved_mode, resolved_folder = resolved_memory_settings(
        params, session_id, workspace_id
    )

    def system_prompt_builder(transcript: str) -> str:
        memory_context = build_memory_context(
            workspace_id,
            transcript,
            chat_session_id=session_id,
            memory_enabled=resolved_enabled,
            memory_mode=resolved_mode,
            folder_id=resolved_folder,
        )
        return str(chat_system_prompt(True, memory_context))

    return {
        "workspace_id": workspace_id,
        "memory_enabled": resolved_enabled,
        "memory_mode": resolved_mode,
        "folder_id": resolved_folder,
        "agentic_mode": resolved_agentic_mode(params, workspace_id),
        "enable_intent_router": intent_router_enabled(workspace_id),
        "system_prompt_builder": system_prompt_builder,
    }


def _create_voice_agent(
    agent_context: AgentContext | None,
    overrides: AgentConfigRequest,
) -> BaseAgent:
    """Create a voice agent, building default context on the same worker thread."""
    context = agent_context if agent_context is not None else get_default_agent_context()
    return UserSettingsService.create_agent_from_default_workspace(context, overrides)


async def get_agent_for_session(
    agent_type: str,
    agent_context: AgentContext | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
) -> BaseAgent:
    """Get or create an agent for the voice session.

    When ``agent_context`` is omitted, both ``get_default_agent_context()`` and
    ``UserSettingsService.create_agent_from_default_workspace()`` execute in the
    same threadpool worker to avoid cross-thread handoff of ORM/session state.

    Args:
        agent_type: Type of agent (``"online"`` or ``"local"``).
        agent_context: Optional pre-built agent context.
        max_tokens: Optional max tokens override.
        temperature: Optional temperature override.
        top_p: Optional top-p override.

    Returns:
        Configured ``BaseAgent`` instance.
    """
    overrides = AgentConfigRequest(
        agent_type=agent_type.lower() if agent_type else None,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
    )

    return await run_in_threadpool(_create_voice_agent, agent_context, overrides)


def _build_provider_kwargs(
    stt_provider: str,
    tts_provider: str,
    stt_model: str | None = None,
    tts_model: str | None = None,
    tts_voice: str | None = None,
    tts_language: str | None = None,
    tts_instruct: str | None = None,
    tts_speed: float | None = None,
) -> dict[str, Any]:
    """Build provider-specific keyword arguments for STT and TTS providers.

    Args:
        stt_provider: Selected STT provider name.
        tts_provider: Selected TTS provider name.
        stt_model: Optional STT model override.
        tts_model: Optional TTS model override.
        tts_voice: Optional TTS voice override.
        tts_language: Optional TTS language code override.
        tts_instruct: Optional style/instruction prompt for capable providers.
        tts_speed: Optional speech speed multiplier.

    Returns:
        Keyword arguments to pass into ``VoiceSessionService``.
    """
    provider_kwargs: dict[str, Any] = {}

    if stt_provider == "whisper":
        provider_kwargs["whisper_api_key"] = provider_setting("OPENAI_API_KEY")
    if stt_model:
        provider_kwargs["stt_model"] = stt_model

    if tts_provider == "openai":
        provider_kwargs["api_key"] = provider_setting("OPENAI_API_KEY")

    if tts_model:
        provider_kwargs["model"] = tts_model
    if tts_voice:
        provider_kwargs["voice"] = tts_voice
    if tts_language:
        provider_kwargs["language"] = tts_language
    if tts_instruct:
        provider_kwargs["instruct"] = tts_instruct
    if tts_speed is not None:
        provider_kwargs["speed"] = tts_speed

    return provider_kwargs


@router.get("/models")
async def list_voice_models() -> dict[str, Any]:
    """Return supported voice TTS and STT providers and model readiness metadata."""
    from app.services.stt import default_stt_provider, get_supported_stt_providers
    from app.services.voice_catalog import get_supported_tts_providers

    providers = get_supported_tts_providers()
    stt_providers = get_supported_stt_providers()
    local_ready = next(
        (
            provider["provider"]
            for provider in providers
            if provider.get("type") == "local"
            and any(
                model.get("artifact", {}).get("status") == "installed"
                and model.get("artifact", {}).get("runtime_ready") is True
                for model in provider.get("models", [])
            )
        ),
        None,
    )
    return {
        "default_provider": local_ready or "sesame",
        "providers": [*providers, LIVE_PROVIDER, local_voice_provider()],
        "default_stt_provider": default_stt_provider(stt_providers),
        "stt_providers": stt_providers,
    }


@router.post("/live/session", response_model=LiveSessionResponse, status_code=201)
async def live_session(offer: LiveSessionRequest) -> LiveSessionResponse:
    """Create a hosted GPT-Live WebRTC session."""
    return await create_live_session(offer)


@router.get("/live/local", response_model=LocalLiveVoiceConfig)
async def local_voice_config() -> LocalLiveVoiceConfig:
    """Return transport configuration for local live voice."""
    return local_voice_backend().transport


@router.websocket("/live/local")
async def local_live_voice(websocket: WebSocket) -> None:
    """Serve a local live voice WebSocket session."""
    await serve_local_voice(websocket)


@router.post("/transcribe")
async def transcribe_voice(
    audio_file: UploadFile = File(...),
    provider: Literal["mms", "whisper", "local_whisper", "faster_whisper", "parakeet"] = Query(
        "mms"
    ),
    stt_model: str | None = Query(None),
    stt_language: str = Query("auto"),
) -> dict[str, str]:
    """Transcribe a short mono 16 kHz WAV dictation clip."""
    try:
        audio = await audio_file.read(MAX_DICTATION_BYTES + 1)
        if len(audio) > MAX_DICTATION_BYTES:
            raise HTTPException(413, "Dictation is limited to two minutes.")
        text = await run_in_threadpool(
            transcribe_dictation,
            audio,
            provider,
            stt_model=stt_model,
            stt_language=stt_language,
        )
        return {"text": text}
    except HTTPException:
        raise
    except Exception as error:
        logger.warning("Dictation failed (%s)", type(error).__name__)
        raise HTTPException(
            502, "Speech transcription failed. Check the selected provider."
        ) from error
    finally:
        await audio_file.close()


@router.websocket("/stream")
async def voice_stream_websocket(
    websocket: WebSocket,
    session_id: int = Query(..., description="Chat session ID"),
    agent_type: str = Query("online", description="Agent type (online or local)"),
    stt_provider: str = Query(
        "mms",
        description="STT provider (local_whisper, mms, whisper, faster_whisper, or parakeet)",
    ),
    stt_model: str | None = Query(None, description="STT model ID override"),
    stt_language: str = Query("auto", description="STT language code or 'auto'"),
    vad_provider: str = Query("auto", description="VAD provider (auto, silero, or rms)"),
    enable_tools: bool = Query(True, description="Enable tool orchestration for voice turns"),
    tts_provider: str = Query(
        "sesame",
        description=(
            "TTS provider (sesame, openai, kokoro, kokoro_pytorch, qwen3, magpie, or cosyvoice2)"
        ),
    ),
    tts_model: str | None = Query(None, description="TTS model ID override"),
    tts_voice: str | None = Query(None, description="TTS voice override"),
    tts_language: str | None = Query(None, description="TTS language code override"),
    tts_instruct: str | None = Query(None, description="TTS style/instruction prompt"),
    tts_speed: float | None = Query(None, description="TTS speed multiplier"),
    memory_enabled: bool | None = Query(None, description="Chat memory setting"),
    memory_mode: Literal["public", "private"] | None = Query(
        None, description="Chat memory visibility"
    ),
    folder_id: int | None = Query(None, description="Chat private memory folder"),
) -> None:
    """WebSocket endpoint for real-time voice streaming.

    Protocol:
    - Client sends binary audio frames (PCM 16-bit signed int, mono, 16kHz)
    - Client may send JSON control messages:
      - ``{"type": "barge_in"}`` to cancel the active turn and begin a new utterance
      - ``{"type": "reset"}`` to cancel and clear buffers
      - ``{"type": "stop"}`` / ``"close"`` / ``"end"`` to close the session
    - Server sends JSON lifecycle, tool, and transcript events plus binary PCM audio.
    """
    import numpy as np

    from app.services.voice_session import VoiceSessionService

    agent_type = _unwrap_param(agent_type)
    stt_provider = _unwrap_param(stt_provider)
    stt_model = _unwrap_param(stt_model)
    stt_language = _unwrap_param(stt_language)
    vad_provider = _unwrap_param(vad_provider)
    enable_tools = bool(_unwrap_param(enable_tools))
    tts_provider = _unwrap_param(tts_provider)
    tts_model = _unwrap_param(tts_model)
    tts_voice = _unwrap_param(tts_voice)
    tts_language = _unwrap_param(tts_language)
    tts_instruct = _unwrap_param(tts_instruct)
    tts_speed = _unwrap_param(tts_speed)
    memory_enabled = _unwrap_param(memory_enabled)
    memory_mode = _unwrap_param(memory_mode)
    folder_id = _unwrap_param(folder_id)

    logger.info(
        "Voice WebSocket connection attempt: "
        "session_id=%s, agent_type=%s, stt=%s, stt_model=%s, stt_lang=%s, "
        "tts=%s, tts_model=%s, tts_voice=%s, enable_tools=%s",
        session_id,
        agent_type,
        stt_provider,
        stt_model,
        stt_language,
        tts_provider,
        tts_model,
        tts_voice,
        enable_tools,
    )
    await websocket.accept()
    logger.info("Voice WebSocket accepted: session_id=%s, agent_type=%s", session_id, agent_type)

    voice_service: VoiceSessionService | None = None
    stop_requested: bool = False
    response_task: asyncio.Task[Any] | None = None
    partial_task: asyncio.Task[Any] | None = None
    last_partial_samples = 0

    async def cancel_turn() -> None:
        nonlocal response_task, partial_task
        if voice_service is not None:
            voice_service.cancel_active_turn()
        for task in (response_task, partial_task):
            if task is not None:
                task.cancel()
                try:
                    with suppress(asyncio.CancelledError):
                        await task
                except Exception:
                    logger.debug("Voice task ended after connection failure", exc_info=True)
        response_task = partial_task = None

    async def respond(audio: np.ndarray) -> None:
        assert voice_service is not None
        try:
            transcript = await voice_service.transcribe(audio)
            if transcript.strip():
                await websocket.send_json({"type": "transcript_final", "text": transcript})
                async with aclosing(
                    voice_service.process_with_agent(
                        transcript=transcript, chat_id=session_id, system_prompt=DEFAULT_PROMPT
                    )
                ) as responses:
                    async for response in responses:
                        if response["type"] == "audio_chunk":
                            await websocket.send_bytes(response["audio"])
                        else:
                            await websocket.send_json(response)
            await websocket.send_json({"type": "done"})
        except asyncio.CancelledError:
            raise
        except Exception as error:
            await websocket.send_json({"type": "error", "message": str(error)})
            await websocket.send_json({"type": "done"})

    async def transcribe_partial(audio: np.ndarray) -> None:
        assert voice_service is not None
        try:
            transcript = await voice_service.transcribe(audio)
            if transcript:
                await websocket.send_json({"type": "transcript_partial", "text": transcript})
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("Partial STT unavailable", exc_info=True)

    if not _acquire_voice_stream_slot():
        await websocket.send_json(
            {
                "type": "error",
                "message": (
                    "Maximum concurrent voice sessions reached. "
                    "End an active voice session and retry."
                ),
            }
        )
        await websocket.close(code=1013)
        return

    try:
        agent = await get_agent_for_session(agent_type=agent_type)

        provider_kwargs = _build_provider_kwargs(
            stt_provider=stt_provider,
            tts_provider=tts_provider,
            stt_model=stt_model,
            tts_model=tts_model,
            tts_voice=tts_voice,
            tts_language=tts_language,
            tts_instruct=tts_instruct,
            tts_speed=tts_speed,
        )
        turn_settings = await run_in_threadpool(
            _resolve_voice_turn_settings, session_id, memory_enabled, memory_mode, folder_id
        )
        orchestrator = _get_voice_orchestrator() if enable_tools else None
        voice_service = await run_in_threadpool(
            lambda: VoiceSessionService(
                agent=agent,
                stt_provider=stt_provider,
                tts_provider=tts_provider,
                stt_language=stt_language,
                vad_provider=vad_provider,
                orchestrator=orchestrator,
                enable_tools=enable_tools,
                **turn_settings,
                **provider_kwargs,
            )
        )

        await websocket.send_json({"type": "ready"})

        while websocket.client_state == WebSocketState.CONNECTED and not stop_requested:
            try:
                data = await websocket.receive()
                if data["type"] == "websocket.disconnect":
                    break

                # Handle text messages (control)
                if "text" in data:
                    message = json.loads(data["text"])
                    msg_type = message.get("type")
                    if msg_type == "barge_in":
                        await cancel_turn()
                        voice_service.reset()
                        last_partial_samples = 0
                        await websocket.send_json({"type": "barge_in_ack"})
                        continue
                    if msg_type == "reset":
                        await cancel_turn()
                        voice_service.reset()
                        last_partial_samples = 0
                        await websocket.send_json({"type": "reset_complete"})
                        continue
                    if msg_type in {"stop", "close", "end"}:
                        stop_requested = True
                        await cancel_turn()
                        await websocket.send_json({"type": "stopped"})
                        break

                # Handle binary audio
                if "bytes" in data:
                    # Half-duplex guard: ignore audio while a turn is active
                    # unless the client first sent an explicit barge_in control frame.
                    if response_task is not None and not response_task.done():
                        continue
                    audio_chunk = data["bytes"]
                    await run_in_threadpool(voice_service.add_audio_chunk, audio_chunk)
                    if voice_service.check_phrase_boundary():
                        await cancel_turn()
                        audio = voice_service.take_audio()
                        last_partial_samples = 0
                        await websocket.send_json({"type": "processing"})
                        response_task = asyncio.create_task(respond(audio))
                    elif (
                        voice_service.buffered_samples - last_partial_samples
                        >= voice_service.sample_rate
                        and (partial_task is None or partial_task.done())
                    ):
                        last_partial_samples = voice_service.buffered_samples
                        partial_task = asyncio.create_task(
                            transcribe_partial(np.concatenate(list(voice_service.audio_buffer)))
                        )

            except WebSocketDisconnect:
                logger.info("Voice WebSocket disconnected: session_id=%s", session_id)
                break
            except Exception as error:
                logger.error("Error processing voice data: %s", error, exc_info=True)
                await websocket.send_json({"type": "error", "message": str(error)})

    except Exception as error:
        logger.error("Voice WebSocket error: %s", error, exc_info=True)
        try:
            await websocket.send_json({"type": "error", "message": str(error), "fatal": True})
        except Exception as send_error:
            logger.debug("Failed to send error message to WebSocket: %s", send_error)
    finally:
        try:
            await cancel_turn()
            if voice_service:
                voice_service.close()
            try:
                await websocket.close()
            except Exception as close_error:
                logger.debug("Failed to close WebSocket: %s", close_error)
        finally:
            _release_voice_stream_slot()


@router.post("/upload")
async def voice_upload(
    audio_file: bytes,
    session_id: int = Query(...),
    agent_type: str = Query("online"),
    stt_provider: str = Query("mms"),
    stt_model: str | None = Query(None),
    stt_language: str = Query("auto"),
    vad_provider: str = Query("auto"),
    tts_provider: str = Query("sesame"),
    tts_model: str | None = Query(None),
    tts_voice: str | None = Query(None),
    tts_language: str | None = Query(None),
    tts_instruct: str | None = Query(None),
    tts_speed: float | None = Query(None),
    memory_enabled: bool | None = Query(None),
    memory_mode: Literal["public", "private"] | None = Query(None),
    folder_id: int | None = Query(None),
) -> dict[str, Any]:
    """HTTP fallback endpoint for voice interaction."""
    agent_type = _unwrap_param(agent_type)
    stt_provider = _unwrap_param(stt_provider)
    stt_model = _unwrap_param(stt_model)
    stt_language = _unwrap_param(stt_language)
    vad_provider = _unwrap_param(vad_provider)
    tts_provider = _unwrap_param(tts_provider)
    tts_model = _unwrap_param(tts_model)
    tts_voice = _unwrap_param(tts_voice)
    tts_language = _unwrap_param(tts_language)
    tts_instruct = _unwrap_param(tts_instruct)
    tts_speed = _unwrap_param(tts_speed)
    memory_enabled = _unwrap_param(memory_enabled)
    memory_mode = _unwrap_param(memory_mode)
    folder_id = _unwrap_param(folder_id)

    voice_service = None
    if not _acquire_voice_stream_slot():
        raise HTTPException(
            status_code=503,
            detail="Maximum concurrent voice sessions reached. Retry after an active session ends.",
        )

    try:
        import numpy as np

        from app.services.voice_session import VoiceSessionService

        agent = await get_agent_for_session(agent_type=agent_type)

        provider_kwargs = _build_provider_kwargs(
            stt_provider=stt_provider,
            tts_provider=tts_provider,
            stt_model=stt_model,
            tts_model=tts_model,
            tts_voice=tts_voice,
            tts_language=tts_language,
            tts_instruct=tts_instruct,
            tts_speed=tts_speed,
        )

        turn_settings = await run_in_threadpool(
            _resolve_voice_turn_settings, session_id, memory_enabled, memory_mode, folder_id
        )
        voice_service = await run_in_threadpool(
            lambda: VoiceSessionService(
                agent=agent,
                stt_provider=stt_provider,
                tts_provider=tts_provider,
                stt_language=stt_language,
                vad_provider=vad_provider,
                enable_tools=False,
                **turn_settings,
                **provider_kwargs,
            )
        )

        audio_np = np.frombuffer(audio_file, dtype=np.int16).astype(np.float32) / 32768.0
        transcript = await voice_service.transcribe(audio_np)

        full_text = ""
        audio_chunks = []

        async with aclosing(
            voice_service.process_with_agent(
                transcript=transcript,
                chat_id=session_id,
                system_prompt=DEFAULT_PROMPT,
                use_streaming=False,
            )
        ) as responses:
            async for response in responses:
                if response["type"] == "text_complete":
                    full_text = response["text"]
                elif response["type"] == "audio_chunk":
                    audio_chunks.append(response["audio"])

        combined_audio = b"".join(audio_chunks)
        audio_base64 = base64.b64encode(combined_audio).decode()

        return {
            "transcript": transcript,
            "response_text": full_text,
            "audio_base64": audio_base64,
            "sample_rate": voice_service.tts.sample_rate,
        }

    except HTTPException:
        raise
    except Exception as error:
        logger.error("Voice upload error: %s", error, exc_info=True)
        return {"error": str(error)}
    finally:
        try:
            if voice_service is not None:
                voice_service.close()
        finally:
            _release_voice_stream_slot()
