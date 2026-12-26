import asyncio
import dataclasses
import json
import logging
import os
import platform
import threading
from collections.abc import Generator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import anyio
import uvicorn
from dotenv import load_dotenv
from fastapi import APIRouter, Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from adapters.image_generation_adapter import ImageGenerationAdapter
from agents.agent_context import AgentContext
from agents.agent_settings import AgentSettings
from agents.agent_type import AgentType

# Initialize agent architecture registry
from agents.architectures.llama_devices import llama_compute_managed_by_environment
from agents.architectures.registry import register_all_runners
from agents.factory import AgentFactory
from agents.model_catalog import default_local_model_id
from agents.model_load_errors import ModelMemoryError
from agents.model_load_status import model_load_status_registry
from agents.models.agent_completion import AgentCompletion
from agents.models.tool_calling import ChatMessage, ModelRequestConfig, ToolContext
from agents.online_agent import OnlineAgent
from agents.prompt.prompt import AGENT_PROMPTS, TOOL_USE_PROMPT
from app.api.v1.endpoints.activity import router as activity_router
from app.api.v1.endpoints.agent_archives import router as agent_archives_router
from app.api.v1.endpoints.browser_sessions import router as browser_sessions_router
from app.api.v1.endpoints.connections import problem_handler
from app.api.v1.endpoints.connections import router as connections_router
from app.api.v1.endpoints.desktop_work import router as desktop_work_router
from app.api.v1.endpoints.files import router as files_router
from app.api.v1.endpoints.jobs import router as jobs_router
from app.api.v1.endpoints.mcp import router as mcp_router
from app.api.v1.endpoints.media import router as media_router
from app.api.v1.endpoints.memory import router as memory_router
from app.api.v1.endpoints.memory_sync import router as memory_sync_router
from app.api.v1.endpoints.models import router as models_router
from app.api.v1.endpoints.plugins import router as plugins_router
from app.api.v1.endpoints.profiles import router as profiles_router
from app.api.v1.endpoints.provider_credentials import router as provider_credentials_router
from app.api.v1.endpoints.public_pages import router as public_pages_router
from app.api.v1.endpoints.recall import router as recall_router
from app.api.v1.endpoints.reviews import router as reviews_router
from app.api.v1.endpoints.routines import router as routines_router
from app.api.v1.endpoints.security import router as security_router
from app.api.v1.endpoints.sessions import router as sessions_router
from app.api.v1.endpoints.user_settings import router as user_settings_router
from app.api.v1.endpoints.user_skills import router as user_skills_router
from app.api.v1.endpoints.voice import router as voice_router
from app.api.v1.endpoints.workflows import router as workflow_router
from app.api.v1.endpoints.workspace import router as workspace_router
from app.environment import load_environment_dictionary
from app.logging_redaction import install_log_redaction
from app.loopback_security import install_loopback_security
from app.models.completion import (
    CompleteTextParams,
    FileRevertParams,
    InitializeAgentParams,
    RunInstructionParams,
    SideConversationParams,
    ToolApprovalParams,
    ToolToggleParams,
    VisionPreflight,
)
from app.models.database.agent_preset import AgentPreset
from app.models.database.chat_session import (
    ChatSession,
    get_all_chat_history,
    get_chat_history,
    get_paginated_chat_history,
    get_paginated_chat_sessions,
)
from app.models.database.database import SessionLocal
from app.models.database.geist_user import bound_profile, get_default_workspace, profile_scope
from app.models.database.mcp_security_policy import get_or_create_mcp_security_policy
from app.models.database.memory import MemoryFolder
from app.models.user_settings import AgentConfigRequest, AgentFactoryConfig
from app.runtime_config import application_version
from app.schemas.conversation_search import (
    ChatSearchParams,
    CitationPreview,
    CitationRequest,
    SearchPage,
)
from app.schemas.run_options import RunOptions
from app.schemas.user_skill import SkillPin
from app.security.crypto import DecryptionError
from app.security.middleware import OperatorAuthenticationMiddleware
from app.security.operator import (
    OperatorCapability,
    OperatorPrincipal,
    get_operator_principal,
    require_operator_capability,
)
from app.services import chat_vision, media
from app.services.browser_sessions import BrowserSessions, BrowserToolSource
from app.services.chat_orchestrator import (
    ChatOrchestrator,
    ChatStreamEvent,
    RunCapacityError,
    RunControlRegistry,
)
from app.services.connection_runtime import ConnectionRuntime
from app.services.connections.base import ConnectionRequestError
from app.services.conversation_search import resolve_citation, search_chat_messages
from app.services.execution.processes import process_manager
from app.services.goal_runtime import DatabaseGoalStore, GoalRuntimeRegistry
from app.services.job_queue import start_worker, stop_worker
from app.services.mcp_tool_source import get_mcp_tool_source
from app.services.memory_context import build_memory_context
from app.services.memory_scheduler import MEMORY_JOB_KIND  # noqa: F401
from app.services.memory_service import get_chat_memory_settings
from app.services.page_monitor import RoutineSources, prepare_routine_sources
from app.services.plugin_context import (
    build_plugin_skills_context,
    install_plugin_support,
    resolve_user_skills,
)
from app.services.routine_access import check_routine_access
from app.services.routine_scheduler import RoutineExecutionError, RoutineScheduler
from app.services.run_inbox import deliver_local
from app.services.run_usage import save_usage
from app.services.session_context import allow_memory_lookup
from app.services.session_queue import Claim, SessionWorker
from app.services.skill_review import SkillReviewWorker
from app.services.tool_approvals import approval_registry as tool_approval_registry
from app.services.tool_intent_router import ToolIntentRouter
from app.services.tool_registry import build_default_tool_registry
from app.services.user_settings_service import UserSettingsService
from app.services.workspace_root_service import (
    validate_workspace_root,
    workspace_root_registry,
)
from app.static_web import install_spa


# Register all available runners at startup
register_all_runners()

DEFAULT_PROMPT = AGENT_PROMPTS["default"]

load_dotenv()
DEFAULT_API_URL = "https://api.openai.com/v1"
DEFAULT_LOCAL_MODEL = default_local_model_id()
UI_HIDDEN_TOOL_NAMES = frozenset({"adapter.JobStatusAdapter.check_async_tool"})
enhanced_logging = (os.getenv("ENHANCED_LOGGING") or "").strip().lower() in ("true", "1", "yes")

# in memory agent cache
agent_cache = {
    AgentType.LLAMA: None,
    AgentType.GPT4AGENT: None,
    AgentType.HTTPAGENT: None,
    AgentType.LOCALAGENT: None,
}

_LOCAL_AGENT_TYPES = (AgentType.LLAMA, AgentType.LOCALAGENT)
_agent_cache_signatures: dict[AgentType, str | None] = {
    agent_type: None for agent_type in agent_cache
}
_agent_cache_lock = threading.RLock()
_local_agent_creation_lock = threading.Lock()
_local_agent_loading_model_id: str | None = None
_pending_detection_warning: tuple[str, str] | None = None


class LocalModelBusyError(RuntimeError):
    """An existing load owns the local runtime; this is not that load failing."""

    def __init__(self, model_id: str | None):
        super().__init__("Local model is loading or switching; retry when it is ready")
        self.model_id = model_id


# mapping from public AgentType values to the agent factory's "local"/"online" types
AGENT_TYPE_TO_FACTORY_TYPE = {
    AgentType.LLAMA: "local",
    AgentType.LOCALAGENT: "local",
    AgentType.GPT4AGENT: "online",
    AgentType.HTTPAGENT: "online",
}

# constants
api_version = 1.0
default_agent_type = AgentType.LLAMA
run_controls = RunControlRegistry()
goal_runtime_registry = GoalRuntimeRegistry()
_tool_registry = build_default_tool_registry(goal_runtime_registry)
browser_sessions = BrowserSessions()
_tool_registry.add_source(BrowserToolSource(lambda: browser_sessions))
_tool_registry.add_source(get_mcp_tool_source())
install_plugin_support(_tool_registry)
chat_orchestrator = ChatOrchestrator(
    _tool_registry,
    session_controls=True,
    usage_writer=save_usage,
    run_controls=run_controls,
    security_policy_loader=get_or_create_mcp_security_policy,
    orchestration_runs=goal_runtime_registry,
    goal_store=DatabaseGoalStore(),
    intent_router=ToolIntentRouter(),
)

if enhanced_logging:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    logging.getLogger("sqlalchemy.engine").setLevel(logging.INFO)
install_log_redaction()
logger = logging.getLogger(__name__)
_require_tool_operator = require_operator_capability(OperatorCapability.TOOLS_EXECUTE)
_require_tools_manage_operator = require_operator_capability(OperatorCapability.TOOLS_MANAGE)


def get_envs() -> dict[str, str]:
    return load_environment_dictionary()


def _online_signature() -> str:
    from app.online_configuration import revision

    owner = bound_profile()
    return f"{owner.workspace_key}:{revision}" if owner is not None else revision


def get_or_create_agent(agent_type: AgentType):
    if agent_type in _LOCAL_AGENT_TYPES:
        return _get_or_create_local_agent(agent_type)

    with _agent_cache_lock:
        if agent_type in (AgentType.HTTPAGENT, AgentType.GPT4AGENT):
            signature = _online_signature()

            previous = _agent_cache_signatures[agent_type]
            if previous is not None and signature != previous:
                # Active requests retain their agent until completion. OnlineAgent
                # closes its pooled client when the final reference is released.
                agent_cache[agent_type] = None
            _agent_cache_signatures[agent_type] = signature
        if agent_cache[agent_type] is None:
            agent_cache[agent_type] = agent_mappings[agent_type]()
            logger.info("Created new %s agent", agent_type)
        return agent_cache[agent_type]


def release_idle_text_for_media() -> None:
    with _local_agent_creation_lock:
        with _agent_cache_lock:
            stale = _clear_local_agent_cache()
        for agent in stale:
            _phase_out_agent_safely(agent)
        model_load_status_registry.clear()


def _get_or_create_local_agent(agent_type: AgentType):
    with media.text_turn(True):
        return _load_local_agent(agent_type)


def _load_local_agent(agent_type: AgentType):
    global _local_agent_loading_model_id
    reusable_agent = None
    stale_agents: list[Any] = []
    with _agent_cache_lock:
        requested_agent = agent_cache[agent_type]
        requested_signature = _agent_cache_signatures[agent_type]

        # Tests and older integrations sometimes inject an agent directly into
        # the public cache. Preserve that explicit override without claiming it
        # was created from the current persisted settings.
        other_local_agents = [
            agent_cache[local_type]
            for local_type in _LOCAL_AGENT_TYPES
            if local_type != agent_type and agent_cache[local_type] is not None
        ]
        if (
            requested_agent is not None
            and requested_signature is None
            and all(other_agent is requested_agent for other_agent in other_local_agents)
        ):
            return requested_agent

        factory_config = _get_local_agent_factory_config()
        model_id = factory_config.model or DEFAULT_LOCAL_MODEL
        signature = _local_agent_configuration_signature(factory_config)

        local_entries = [
            (cached_agent, _agent_cache_signatures[local_type])
            for local_type in _LOCAL_AGENT_TYPES
            if (cached_agent := agent_cache[local_type]) is not None
        ]
        if local_entries:
            cached_agent = local_entries[0][0]
            if all(
                entry_agent is cached_agent and entry_signature == signature
                for entry_agent, entry_signature in local_entries
            ):
                reusable_agent = cached_agent

        # Do not hold the shared cache lock while a local model waits for an
        # active stream to close. Other model switches fail busy, not queued.
        if reusable_agent is None:
            if media.rendering():
                raise media.MediaBusyError("Wait for local generation before loading a text model.")
            if not _local_agent_creation_lock.acquire(blocking=False):
                raise LocalModelBusyError(_local_agent_loading_model_id)
            try:
                _local_agent_loading_model_id = model_id
                stale_agents = _clear_local_agent_cache()
            except BaseException as error:
                _local_agent_loading_model_id = None
                _local_agent_creation_lock.release()
                model_load_status_registry.mark_failed(model_id, str(error))
                raise

    if reusable_agent is not None:
        signature = _persist_first_use_llama_backend(reusable_agent, factory_config, signature)
        with _agent_cache_lock:
            # Persistence must not resurrect an agent replaced by another request.
            if all(agent_cache[local_type] is reusable_agent for local_type in _LOCAL_AGENT_TYPES):
                _set_local_agent_cache(reusable_agent, signature)
        # Like every cache read, reuse is best-effort: a concurrent model switch
        # can phase the agent out after the lock is released.
        return reusable_agent

    load_error: BaseException | None = None
    try:
        for stale_agent in stale_agents:
            _phase_out_agent_safely(stale_agent)

        new_agent = _create_local_agent(factory_config)
        signature = _persist_first_use_llama_backend(new_agent, factory_config, signature)
        with _agent_cache_lock:
            _set_local_agent_cache(new_agent, signature)
            model_load_status_registry.mark_ready(model_id)
        logger.info(
            "Created local agent for model %s (artifact=%s, runner=%s)",
            factory_config.model,
            factory_config.device_config.get("artifact_id"),
            factory_config.runner_type or "auto",
        )
        return new_agent
    except BaseException as error:
        load_error = error
        raise
    finally:
        with _agent_cache_lock:
            _local_agent_loading_model_id = None
            _local_agent_creation_lock.release()
            if load_error is not None:
                model_load_status_registry.mark_failed(
                    model_id,
                    str(load_error),
                    error_code=load_error.code
                    if isinstance(load_error, ModelMemoryError)
                    else None,
                    can_offload_to_system_ram=(
                        isinstance(load_error, ModelMemoryError)
                        and load_error.can_offload_to_system_ram
                    ),
                )


def _get_local_agent_factory_config() -> AgentFactoryConfig:
    settings = UserSettingsService.get_default_workspace_settings()
    return AgentFactoryConfig.from_user_settings(
        settings,
        AgentConfigRequest(agent_type="local"),
    )


def _persist_first_use_llama_backend(
    agent,
    factory_config: AgentFactoryConfig,
    signature: str,
) -> str:
    global _pending_detection_warning
    if (
        factory_config.device_config.get("llama_backend") != "auto"
        or _llama_selection_managed_by_environment()
    ):
        return signature

    runtime_selection = getattr(agent, "runtime_selection", None)
    selection = runtime_selection() if callable(runtime_selection) else None
    if selection is None:
        return signature

    backend, device_ids = selection
    detection_error_reader = getattr(agent, "runtime_selection_detection_error", None)
    detection_error = detection_error_reader() if callable(detection_error_reader) else None
    if backend == "cpu" and detection_error is not None:
        warning_key = (str(factory_config.model), str(detection_error))
        with _agent_cache_lock:
            should_warn = _pending_detection_warning != warning_key
            _pending_detection_warning = warning_key
        if should_warn:
            logger.warning("First-use compute detection remains pending for %s: %s", *warning_key)
        return signature
    with _agent_cache_lock:
        _pending_detection_warning = None

    try:
        workspace = get_default_workspace()
        persisted = UserSettingsService.persist_detected_llama_backend(
            workspace.workspace_id,
            backend,
            device_ids,
        )
        if persisted is not None and persisted.llama_backend is not None:
            # A user can save a manual choice while automatic startup is in
            # flight. Cache this agent under what it actually loaded; a
            # different persisted choice will force a restart on the next use.
            factory_config.device_config["llama_backend"] = backend
            factory_config.device_config["llama_gpu_device_ids"] = list(device_ids)
            return _local_agent_configuration_signature(factory_config)
    except Exception:
        logger.exception("Unable to persist detected llama.cpp compute backend")
    return signature


def _local_agent_configuration_signature(factory_config: AgentFactoryConfig) -> str:
    return json.dumps(
        {
            "model": factory_config.model or DEFAULT_LOCAL_MODEL,
            "runner_type": factory_config.runner_type,
            "device_config": factory_config.device_config,
            "generation_config": factory_config.generation_config,
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _set_local_agent_cache(agent, signature: str) -> None:
    for local_type in _LOCAL_AGENT_TYPES:
        agent_cache[local_type] = agent
        _agent_cache_signatures[local_type] = signature


def _clear_local_agent_cache() -> list[Any]:
    stale_agents: list[Any] = []
    seen_ids: set[int] = set()
    for local_type in _LOCAL_AGENT_TYPES:
        cached_agent = agent_cache[local_type]
        if cached_agent is not None and id(cached_agent) not in seen_ids:
            stale_agents.append(cached_agent)
            seen_ids.add(id(cached_agent))
        agent_cache[local_type] = None
        _agent_cache_signatures[local_type] = None
    return stale_agents


def _phase_out_agent_safely(agent) -> None:
    try:
        agent.phase_out()
    except Exception:
        logger.exception("Failed to phase out a stale local agent")
        for method_name in ("_cleanup_resources", "terminate_subprocess"):
            cleanup = getattr(agent, method_name, None)
            if not callable(cleanup):
                continue
            try:
                cleanup()
            except Exception:
                logger.exception(
                    "Failed to run %s for a stale local agent",
                    method_name,
                )


def completion_to_response(completion) -> AgentCompletion:
    if isinstance(completion, AgentCompletion):
        return completion
    if completion:
        return AgentCompletion.from_completion(completion)
    raise HTTPException(status_code=500, detail="Failed to generate completions.")


def sse_event(event: str, payload: Any) -> str:
    if dataclasses.is_dataclass(payload):
        payload = dataclasses.asdict(cast(Any, payload))
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def chunk_completion_text(text: str, chunk_size: int = 160):
    for index in range(0, len(text), chunk_size):
        yield text[index : index + chunk_size]


def resolve_agent_type(value) -> AgentType:
    if value is None:
        return default_agent_type
    if isinstance(value, AgentType):
        return value
    return AgentType[str(value).upper()]


def model_request_config(params: CompleteTextParams) -> ModelRequestConfig:
    return ModelRequestConfig(
        max_tokens=params.max_tokens,
        temperature=params.temperature,
        top_p=params.top_p,
        frequency_penalty=params.frequency_penalty,
        presence_penalty=params.presence_penalty,
        stop=params.stop,
    )


def chat_system_prompt(enable_tools: bool, memory_context: str = "") -> str:
    sections = [DEFAULT_PROMPT]
    if enable_tools:
        sections.append(TOOL_USE_PROMPT)
        # Skills are only actionable when the model can call skills.load.
        skills_context = build_plugin_skills_context()
        if skills_context:
            sections.append(skills_context)
    if memory_context:
        sections.append(memory_context)
    return "\n\n".join(sections)


def intent_router_enabled(workspace_id: int) -> bool:
    settings = UserSettingsService.get_or_create_workspace_settings_by_id(workspace_id)
    return settings.ui_preferences.get("intentRouterEnabled") is True


def resolved_memory_settings(
    params: CompleteTextParams,
    chat_id: int | None,
    workspace_id: int,
) -> tuple[bool, str, int | None]:
    if chat_id is not None:
        current = get_chat_memory_settings(workspace_id, chat_id)
        if current is not None:
            return (
                bool(current["memory_enabled"]),
                str(current["memory_mode"]),
                current["folder_id"],
            )
    folder_id = params.folder_id
    memory_mode = params.memory_mode if params.memory_mode in {"public", "private"} else "public"
    if folder_id is not None:
        with SessionLocal() as session:
            owned_folder = (
                session.query(MemoryFolder)
                .filter(
                    MemoryFolder.folder_id == folder_id,
                    MemoryFolder.user_id == workspace_id,
                )
                .first()
            )
        if owned_folder is None:
            raise HTTPException(status_code=422, detail="Memory folder not found")
        memory_mode = "private"
    return params.memory_enabled, memory_mode, folder_id


def resolved_agentic_mode(params: CompleteTextParams, user_id: int) -> bool:
    if params.agentic_mode is not None:
        return params.agentic_mode
    settings = UserSettingsService.get_or_create_workspace_settings_by_id(user_id)
    return bool(settings.agentic_mode_enabled)


def authorize_requested_workspace_root(params: CompleteTextParams, request: Request) -> None:
    """Reject completion requests that bind a host workspace root without TOOLS_MANAGE.

    Runs before any streaming response starts so failures surface as plain HTTP errors.
    """
    principal = get_operator_principal(request)
    params._local_operator = principal.is_local_operator
    if params.skills:
        if (not principal.has_capability(OperatorCapability.WORKSPACE_READ)
                or get_default_workspace().workspace_id != principal.workspace_id):
            raise HTTPException(403, "Workspace access required.")
        try:
            resolve_user_skills(principal.workspace_id, params.skills)
        except ValueError as exc:
            raise HTTPException(422, "Review the selected skills. One is unavailable or the selection is invalid.") from exc
    if params.images or params.image_ids:
        if not principal.has_capability(OperatorCapability.WORKSPACE_WRITE):
            raise HTTPException(403, "Workspace write access required")
        params._vision_operator = principal.subject
        params._attachments = chat_vision.decode_images(params.images, params.image_ids)
    if params.workspace_root is None or not params.workspace_root.strip():
        return
    if not principal.has_capability(OperatorCapability.TOOLS_MANAGE):
        raise HTTPException(status_code=403, detail="Operator capability is required")
    try:
        validate_workspace_root(params.workspace_root)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


def resolved_workspace_root(
    params: CompleteTextParams,
    chat_id: int | None,
    workspace_id: int,
) -> str | None:
    if params.workspace_root is not None and params.workspace_root.strip():
        try:
            validated = validate_workspace_root(params.workspace_root)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        if chat_id is not None:
            workspace_root_registry.set_workspace_root(workspace_id, validated, chat_id=chat_id)
        return validated
    active_root, _source = workspace_root_registry.resolve_workspace_root(
        workspace_id, chat_id=chat_id
    )
    return active_root


def run_chat_completion(
    params: CompleteTextParams,
    chat_id: int | None = None,
    agent=None,
    *,
    operator_capabilities: frozenset[str] = frozenset(),
) -> AgentCompletion:
    with media.text_turn(resolve_agent_type(params.agent_type) in _LOCAL_AGENT_TYPES):
        return _run_chat_completion(
            params, chat_id, agent, operator_capabilities=operator_capabilities
        )


def _chat_restricted(workspace_id: int, chat_id: int | None) -> bool:
    """Check ownership before agent initialization, including text-only follow-ups."""
    from app.models.database.user_settings import UserSettings

    with SessionLocal() as session:
        if chat_id is not None:
            chat = (
                session.query(ChatSession.user_id, ChatSession.local_only_taint)
                .filter_by(chat_session_id=chat_id)
                .first()
            )
            if chat is not None:
                if chat.user_id != workspace_id:
                    raise HTTPException(404, "Chat unavailable")
                if chat.local_only_taint:
                    return True
        return bool(
            session.query(UserSettings.privacy_mode).filter_by(user_id=workspace_id).scalar()
            == "local_only"
        )


def _check_chat_route(restricted: bool, agent_type: AgentType, agent, vision=None) -> None:
    from app.services.privacy_policy import is_local_loopback_endpoint

    local = (
        vision.request.route.grant is None
        if vision is not None
        else agent_type in _LOCAL_AGENT_TYPES
    )
    if restricted and not local and not is_local_loopback_endpoint(
        getattr(agent, "base_url", "") or ""
    ):
        raise HTTPException(403, "This chat is local-only. Choose a local model to continue.")


def _run_chat_completion(
    params: CompleteTextParams,
    chat_id: int | None,
    agent,
    *,
    operator_capabilities: frozenset[str] = frozenset(),
) -> AgentCompletion:
    workspace_id = get_default_workspace().workspace_id
    restricted = _chat_restricted(workspace_id, chat_id)
    agent_type = resolve_agent_type(params.agent_type)
    active_agent = agent or get_active_agent(agent_type)
    vision = chat_vision.authorize(params, workspace_id, chat_id, active_agent)
    _check_chat_route(restricted, agent_type, active_agent, vision)
    agentic_mode = resolved_agentic_mode(params, workspace_id)
    memory_enabled, memory_mode, folder_id = resolved_memory_settings(params, chat_id, workspace_id)
    workspace_root = resolved_workspace_root(params, chat_id, workspace_id)
    memory_context = build_memory_context(
        workspace_id,
        params.prompt,
        chat_session_id=chat_id,
        memory_enabled=memory_enabled and allow_memory_lookup(workspace_id, chat_id),
        memory_mode=memory_mode,
        folder_id=folder_id,
    )
    if not hasattr(active_agent, "stream_model_turn"):
        if params.skills or params.run_options != RunOptions():
            raise HTTPException(422, "Select a chat model that supports skills and run limits.")
        completion = active_agent.complete_text(
            prompt=params.prompt,
            max_tokens=params.max_tokens,
            n=params.n,
            stop=params.stop,
            temperature=params.temperature,
            top_p=params.top_p,
            frequency_penalty=params.frequency_penalty,
            presence_penalty=params.presence_penalty,
            echo=params.echo,
            best_of=params.best_of,
            prompt_tokens=params.prompt_tokens,
            response_format=params.response_format,
            system_prompt=DEFAULT_PROMPT,
            chat_id=chat_id,
        )
        return completion_to_response(completion)
    return chat_orchestrator.complete(
        direct_chat=True,
        backend=active_agent,
        local_only_taint=restricted,
        check_access=lambda: _check_chat_route(
            _chat_restricted(workspace_id, chat_id), agent_type, active_agent, vision
        ),
        vision=vision,
        run_options=params.run_options,
        skill_pins=params.skills,
        task_context=(lambda: resolve_user_skills(workspace_id, params.skills)) if params.skills else None,
        local_operator=params._local_operator,
        prompt=params.prompt,
        workspace_id=workspace_id,
        chat_id=chat_id,
        config=model_request_config(params),
        system_prompt=chat_system_prompt(
            params.enable_tools or agentic_mode,
            memory_context,
        ),
        enable_tools=params.enable_tools,
        agentic_mode=agentic_mode,
        enable_intent_router=intent_router_enabled(workspace_id),
        memory_enabled=memory_enabled,
        memory_mode=memory_mode,
        folder_id=folder_id,
        operator_capabilities=operator_capabilities,
        workspace_root=workspace_root,
    )


def stream_chat_events(
    params: CompleteTextParams,
    chat_id: int | None = None,
    *,
    yield_approval_wait: bool = False,
    operator_capabilities: frozenset[str] = frozenset(),
):
    try:
        with media.text_turn(resolve_agent_type(params.agent_type) in _LOCAL_AGENT_TYPES):
            yield from _stream_chat_events(
                params,
                chat_id,
                yield_approval_wait=yield_approval_wait,
                operator_capabilities=operator_capabilities,
            )
    except media.MediaBusyError:
        yield ChatStreamEvent(
            "error",
            {
                "code": "chat_backend_error",
                "message": "Local media is using the GPU. Wait or cancel generation.",
                "chat_id": chat_id,
            },
        )
        yield ChatStreamEvent("done", {"run_id": None, "chat_id": chat_id})


def _stream_chat_events(
    params: CompleteTextParams,
    chat_id: int | None,
    *,
    yield_approval_wait: bool,
    operator_capabilities: frozenset[str] = frozenset(),
):
    try:
        workspace_id = get_default_workspace().workspace_id
        restricted = _chat_restricted(workspace_id, chat_id)
        agent_type = resolve_agent_type(params.agent_type)
        agent = get_active_agent(agent_type)
        vision = None
        if params.images or params.image_ids:
            vision = chat_vision.authorize(params, workspace_id, chat_id, agent)
        _check_chat_route(restricted, agent_type, agent, vision)
        if hasattr(agent, "stream_model_turn"):
            agentic_mode = resolved_agentic_mode(params, workspace_id)
            memory_enabled, memory_mode, folder_id = resolved_memory_settings(
                params, chat_id, workspace_id
            )
            workspace_root = resolved_workspace_root(params, chat_id, workspace_id)
            memory_context = build_memory_context(
                workspace_id,
                params.prompt,
                chat_session_id=chat_id,
                memory_enabled=memory_enabled and allow_memory_lookup(workspace_id, chat_id),
                memory_mode=memory_mode,
                folder_id=folder_id,
            )
            yield from chat_orchestrator.stream(
                backend=agent,
                local_only_taint=restricted,
                check_access=lambda: _check_chat_route(
                    _chat_restricted(workspace_id, chat_id), agent_type, agent, vision
                ),
                vision=vision,
                run_options=params.run_options,
                skill_pins=params.skills,
                task_context=(lambda: resolve_user_skills(workspace_id, params.skills)) if params.skills else None,
                local_operator=params._local_operator,
                prompt=params.prompt,
                workspace_id=workspace_id,
                chat_id=chat_id,
                config=model_request_config(params),
                system_prompt=chat_system_prompt(
                    params.enable_tools or agentic_mode,
                    memory_context,
                ),
                enable_tools=params.enable_tools,
                agentic_mode=agentic_mode,
                enable_intent_router=intent_router_enabled(workspace_id),
                memory_enabled=memory_enabled,
                memory_mode=memory_mode,
                folder_id=folder_id,
                workspace_root=workspace_root,
                yield_approval_wait=yield_approval_wait,
                operator_capabilities=operator_capabilities,
            )
            return

        if params.skills or params.run_options != RunOptions():
            yield ChatStreamEvent("error", {"code": "unsupported_options", "message": "Select a chat model that supports skills and run limits."})
            yield ChatStreamEvent("done", {"run_id": None, "chat_id": chat_id})
            return

        # Legacy agents retain text-only behavior. Generate once and adapt the
        # authoritative completion into SSE chunks; consuming a legacy text stream
        # and then calling complete_text again can duplicate model work and database
        # persistence.
        completion = agent.complete_text(
            prompt=params.prompt,
            max_tokens=params.max_tokens,
            n=params.n,
            stop=params.stop,
            temperature=params.temperature,
            top_p=params.top_p,
            frequency_penalty=params.frequency_penalty,
            presence_penalty=params.presence_penalty,
            echo=params.echo,
            best_of=params.best_of,
            prompt_tokens=params.prompt_tokens,
            response_format=params.response_format,
            system_prompt=DEFAULT_PROMPT,
            chat_id=chat_id,
        )
        completion_object = completion_to_response(completion)
        for chunk in chunk_completion_text(
            completion_object.message[0] if completion_object.message else ""
        ):
            yield ChatStreamEvent("delta", {"text": chunk})

        yield ChatStreamEvent("final", completion_object)
        yield ChatStreamEvent(
            "done",
            {"run_id": completion_object.run_id, "chat_id": completion_object.chat_id},
        )
    except HTTPException as error:
        yield ChatStreamEvent("error", {
            "code": "chat_unavailable",
            "message": error.detail if error.status_code in {403, 404} else "Check chat settings.",
            "chat_id": chat_id,
        })
        yield ChatStreamEvent("done", {"run_id": None, "chat_id": chat_id})
        return
    except Exception as error:
        logger.exception("Chat stream failed before a terminal event")
        yield ChatStreamEvent(
            "error",
            {
                "code": "chat_backend_error",
                "message": str(error)
                if isinstance(error, ModelMemoryError)
                else (
                    "Chat backend failed to start. Check the configured model, "
                    "local weights, and required credentials."
                ),
                **(
                    {"model_load": error.to_status()} if isinstance(error, ModelMemoryError) else {}
                ),
                "chat_id": chat_id,
            },
        )
        yield ChatStreamEvent("done", {"run_id": None, "chat_id": chat_id})


def stream_chat_completion(
    params: CompleteTextParams,
    chat_id: int | None = None,
    *,
    operator_capabilities: frozenset[str] = frozenset(),
):
    for event in stream_chat_events(params, chat_id, operator_capabilities=operator_capabilities):
        yield sse_event(event.event, event.payload)


def _side_source_is_restricted(workspace_id: int, source_chat_id: int | None) -> bool:
    if source_chat_id is None:
        return False
    # A chat can become local-only after the client snapshots it. Read only
    # its privacy flag and fail closed if the source is no longer accessible.
    with SessionLocal() as session:
        taint = (
            session.query(ChatSession.local_only_taint)
            .filter_by(user_id=workspace_id, chat_session_id=source_chat_id)
            .scalar()
        )
        return taint is not False


def stream_side_conversation(
    params: SideConversationParams, workspace_id: int
) -> Generator[ChatStreamEvent]:
    # Do not enter the durable tool/goal loop, even on errors or cancellation.
    run_id = uuid4().hex
    try:
        cancellation = run_controls.start(run_id, workspace_id=workspace_id)
    except RunCapacityError as error:
        yield ChatStreamEvent("error", {"message": str(error)})
        yield ChatStreamEvent("done", {"chat_id": None})
        return

    ids = {"run_id": run_id, "chat_id": None}
    try:
        run_controls.seal(run_id)
        yield ChatStreamEvent("run_started", ids)
        settings = UserSettingsService.get_or_create_workspace_settings_by_id(workspace_id)
        online = settings.default_agent_type == "online"
        if online and (
            params.local_only
            or settings.privacy_mode == "local_only"
            or _side_source_is_restricted(workspace_id, params.source_chat_id)
        ):
            yield ChatStreamEvent(
                "error", {"message": "Choose a local model for this local-only conversation."}
            )
            yield ChatStreamEvent("done", ids)
            return
        config = ModelRequestConfig(
            max_tokens=settings.default_max_tokens,
            temperature=settings.default_temperature,
            top_p=settings.default_top_p,
            frequency_penalty=settings.default_frequency_penalty,
            presence_penalty=settings.default_presence_penalty,
        )
        messages = [
            ChatMessage(
                role="system",
                content=chat_system_prompt(False)
                + "\n\nThis is a temporary side conversation. Use prior messages only as "
                "context. Answer the latest question directly without resuming the main "
                "task or claiming to perform actions. No tools are available.",
            )
        ]
        # Preserve unanswered questions without sending adjacent user roles.
        pending: list[str] = []
        for pair in params.context:
            if not pair.user.strip():
                continue
            if not pair.ai.strip():
                pending.append(f"Earlier unanswered question: {pair.user}")
                continue
            messages.append(ChatMessage(role="user", content="\n\n".join([*pending, pair.user])))
            pending.clear()
            messages.append(ChatMessage(role="assistant", content=pair.ai))
        messages.append(ChatMessage(role="user", content="\n\n".join([*pending, params.prompt])))

        if cancellation.is_set():
            yield ChatStreamEvent("cancelled", ids)
            yield ChatStreamEvent("done", ids)
            return

        answer = ""
        with media.text_turn(not online):
            agent = get_active_agent(AgentType.HTTPAGENT if online else AgentType.LOCALAGENT)
            # Loading may block. Do not start inference after a stop during the load.
            if cancellation.is_set():
                yield ChatStreamEvent("cancelled", ids)
                yield ChatStreamEvent("done", ids)
                return
            events = (
                agent.stream_model_turn(messages, [], config, cancellation=cancellation)
                if isinstance(agent, OnlineAgent)
                else agent.stream_model_turn(messages, [], config)
            )
            try:
                while not cancellation.is_set():
                    event = next(events, None)
                    if event is None or cancellation.is_set():
                        break
                    if event.kind == "text_delta":
                        yield ChatStreamEvent("delta", {"text": event.text})
                    elif event.kind == "turn_complete":
                        if event.turn and not event.turn.tool_calls:
                            answer = event.turn.text
                        break
            finally:
                close = getattr(events, "close", None)
                if callable(close):
                    close()
        if cancellation.is_set():
            yield ChatStreamEvent("cancelled", ids)
        elif answer.strip():
            yield ChatStreamEvent("final", {**ids, "message": [answer]})
        else:
            yield ChatStreamEvent("error", {"message": "Side reply incomplete. Try again."})
    except ModelMemoryError as error:
        yield ChatStreamEvent("error", {"message": str(error), "model_load": error.to_status()})
    except (media.MediaBusyError, LocalModelBusyError) as error:
        yield ChatStreamEvent("error", {"message": str(error)})
    except Exception as error:
        # Provider exceptions may contain private prompts or response bodies.
        logger.error("Side conversation %s failed (%s)", run_id, type(error).__name__)
        yield ChatStreamEvent("error", {"message": "Side conversation failed. Check your model."})
    finally:
        run_controls.finish(run_id)
    yield ChatStreamEvent("done", ids)


async def async_stream_chat_completion(
    params: CompleteTextParams | SideConversationParams,
    chat_id: int | None = None,
    *,
    operator_capabilities: frozenset[str] = frozenset(),
):
    run_id: str | None = None
    completed = False
    workspace = await run_in_threadpool(get_default_workspace)
    workspace_id = workspace.workspace_id
    events = (
        stream_side_conversation(params, workspace_id)
        if isinstance(params, SideConversationParams)
        else stream_chat_events(
            params,
            chat_id,
            yield_approval_wait=True,
            operator_capabilities=operator_capabilities,
        )
    )
    try:
        async for event in iterate_in_threadpool(events):
            if event.event == "run_started":
                run_id = event.payload["run_id"]
            elif event.event == "done":
                completed = True
            if event.event == "approval_wait":
                yield ": approval pending\n\n"
                await asyncio.sleep(1)
            else:
                yield sse_event(event.event, event.payload)
    finally:
        # Starlette cancels this iterator on disconnect. Shield the durable
        # cancellation and close only after its threadpool next() has returned.
        with anyio.CancelScope(shield=True):
            if run_id is not None and not completed:
                await run_in_threadpool(run_controls.cancel, run_id, workspace_id=workspace_id)
            await run_in_threadpool(events.close)


def _operator_capabilities(operator: OperatorPrincipal) -> frozenset[str]:
    return frozenset(capability.value for capability in operator.capabilities)


def _extract_event_chat_id(event: ChatStreamEvent) -> int | None:
    payload = event.payload
    raw = payload.get("chat_id") if isinstance(payload, dict) else getattr(payload, "chat_id", None)
    return raw if isinstance(raw, int) and not isinstance(raw, bool) else None


def _extract_event_error_message(event: ChatStreamEvent) -> str:
    payload = event.payload
    for key in ("error", "message", "detail"):
        raw = payload.get(key) if isinstance(payload, dict) else getattr(payload, key, None)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    if event.event == "cancelled":
        return "Routine run was cancelled."
    return "Routine did not complete successfully"


def _effective_routine_agent_type(routine, settings) -> str:
    routine_agent_type = getattr(routine, "agent_type", None)
    if isinstance(routine_agent_type, str) and routine_agent_type in {"local", "online"}:
        return routine_agent_type
    routine_model = getattr(routine, "model", None)
    if isinstance(routine_model, str) and routine_model:
        from agents.architectures.registry import get_model_by_id, provider_to_string

        model_spec = get_model_by_id(routine_model)
        if model_spec is not None:
            model_provider = provider_to_string(model_spec.provider)
            return "local" if model_spec.local or model_provider == "offline" else "online"
    default_type = getattr(settings, "default_agent_type", None)
    if isinstance(default_type, str) and default_type in {"local", "online"}:
        return default_type
    return "local" if default_agent_type in _LOCAL_AGENT_TYPES else "online"


def _resolve_routine_agent(routine, settings, workspace_id: int):
    """Resolve the agent for one routine run while sharing the active/local cache.

    Defaults to the workspace's active agent without configuration. Explicit
    online overrides route through UserSettingsService so privacy_mode is
    enforced; local routines always reuse the active workspace local agent
    without evicting or reloading cached weights.
    """
    routine_agent_type = getattr(routine, "agent_type", None)
    routine_model = getattr(routine, "model", None)

    if routine_agent_type is None and routine_model is None:
        if getattr(settings, "default_agent_type", None) == "online":
            return UserSettingsService.create_agent_from_workspace_settings(
                workspace_id,
                get_default_agent_context(),
                AgentConfigRequest(agent_type="online"),
            )
        return get_active_agent(default_agent_type)

    from agents.architectures.registry import get_model_by_id, provider_to_string
    from agents.model_catalog import get_provider_endpoint
    from agents.model_ids import canonicalize_local_model_id

    model_spec = get_model_by_id(routine_model) if routine_model else None
    model_provider = provider_to_string(model_spec.provider) if model_spec is not None else None
    effective_agent_type = routine_agent_type
    if effective_agent_type is None:
        if model_spec is not None:
            effective_agent_type = (
                "local" if model_spec.local or model_provider == "offline" else "online"
            )
        else:
            effective_agent_type = getattr(settings, "default_agent_type", "local") or "local"

    if effective_agent_type == "local":
        if routine_model is None:
            return get_active_agent(AgentType.LOCALAGENT)
        if model_spec is not None and not (model_spec.local or model_provider == "offline"):
            raise RoutineExecutionError(
                f"Routine model '{routine_model}' is an online model and cannot run locally."
            )
        default_local = canonicalize_local_model_id(
            (getattr(settings, "default_local_model", None) or "").strip() or DEFAULT_LOCAL_MODEL
        )
        requested_local = canonicalize_local_model_id(routine_model)
        if requested_local == default_local:
            return get_active_agent(AgentType.LOCALAGENT)
        raise RoutineExecutionError(
            f"Local routine model '{routine_model}' does not match the active workspace local "
            f"model '{default_local}'. Switch the workspace default local model or leave the "
            "routine model unset to use the active local model."
        )

    override_endpoint: str | None = None
    if routine_model is not None:
        if model_spec is not None:
            if model_spec.local or model_provider in {None, "offline"}:
                raise RoutineExecutionError(
                    f"Routine model '{routine_model}' is a local model and cannot run online."
                )
            if model_provider == "anthropic":
                override_endpoint = "https://api.anthropic.com/v1/messages"
            else:
                catalog_provider = "xai" if model_provider == "grok" else model_provider
                if catalog_provider is not None:
                    override_endpoint = get_provider_endpoint(catalog_provider)
            if not override_endpoint:
                raise RoutineExecutionError(
                    f"Unable to resolve a provider endpoint for online routine model '{routine_model}'."
                )
        else:
            workspace_online_default = (
                getattr(settings, "default_online_model", None) or ""
            ).strip()
            if routine_model != workspace_online_default:
                raise RoutineExecutionError(
                    f"Online routine model '{routine_model}' was not found in the model catalog "
                    "and cannot be routed to a provider."
                )

    overrides = AgentConfigRequest(
        agent_type="online",
        model=routine_model,
        endpoint=override_endpoint,
    )
    return UserSettingsService.create_agent_from_workspace_settings(
        workspace_id,
        get_default_agent_context(),
        overrides,
    )


def run_routine(routine, cancellation: threading.Event | None = None) -> int | None:
    """Execute one scheduled routine through the orchestrator, unattended.

    interactive=False makes the orchestrator deny approval-gated tools
    immediately instead of waiting for a user who is not present. The run
    persists as a normal chat session, so results are visible in the UI.
    """
    workspace_id = int(routine.user_id)
    if get_default_workspace().workspace_id != workspace_id:
        raise ValueError("Routine owner is not the active workspace")
    settings = UserSettingsService.get_or_create_workspace_settings_by_id(workspace_id)
    uses_local = _effective_routine_agent_type(routine, settings) == "local"
    check_routine_access(routine)
    sources = prepare_routine_sources(routine, cancellation, local_execution=uses_local)
    if sources.skip_model:
        return None
    check_routine_access(routine)
    with media.text_turn(uses_local):
        return _run_routine(routine, settings, workspace_id, cancellation, sources)


def _run_routine(
    routine,
    settings,
    workspace_id: int,
    cancellation: threading.Event | None,
    sources: RoutineSources,
) -> int | None:
    agent = _resolve_routine_agent(routine, settings, workspace_id)
    if not hasattr(agent, "stream_model_turn"):
        raise RoutineExecutionError("Select a chat model that supports routines.")
    pins = [SkillPin(skill_id=routine.skill_id, revision=routine.skill_revision)] if routine.skill_id else []

    def task_context() -> str:
        procedure = resolve_user_skills(workspace_id, pins)
        sources.recheck_access(
            routine, local_execution=_effective_routine_agent_type(routine, settings) == "local"
        )
        return procedure + sources.context

    params = CompleteTextParams(
        prompt=f"[Scheduled routine #{routine.routine_id}: {routine.name}]\n\n{routine.prompt}",
        max_tokens=settings.default_max_tokens,
        temperature=settings.default_temperature,
        top_p=settings.default_top_p,
        frequency_penalty=settings.default_frequency_penalty,
        presence_penalty=settings.default_presence_penalty,
        enable_tools=not sources.disable_tools,
    )
    chat_id: int | None = None
    has_result = False
    access = routine.access
    for event in chat_orchestrator.stream(
        backend=agent,
        prompt=params.prompt,
        workspace_id=workspace_id,
        chat_id=None,
        config=model_request_config(params),
        system_prompt=chat_system_prompt(params.enable_tools, ""),
        enable_tools=params.enable_tools,
        routine_id=routine.routine_id,
        local_only_taint=getattr(settings, "privacy_mode", None) == "local_only",
        occurrence_id=routine.active_run_id,
        skill_pins=pins,
        task_context=task_context if pins or sources.context else None,
        check_access=lambda: check_routine_access(routine),
        run_options=RunOptions(
            profile="no_tools" if sources.disable_tools else access.profile if access else "workspace",
            allowed_accounts=(
                [item.id for item in access.accounts]
                if access and access.accounts is not None else None
            ),
            allowed_recipients=access.recipients if access else None,
            allowed_tools=routine.allowed_tools, max_turns=routine.max_turns,
            max_tool_calls=routine.max_tool_calls, timeout_seconds=routine.timeout_seconds,
        ),
        agentic_mode=False,
        interactive=False,
        cancellation=cancellation,
    ):
        event_chat_id = _extract_event_chat_id(event)
        if event_chat_id is not None:
            chat_id = event_chat_id
        if event.event == "final":
            has_result = any(str(part).strip() for part in getattr(event.payload, "message", ()))
        if event.event in {"error", "cancelled"}:
            raise RoutineExecutionError(
                _extract_event_error_message(event),
                chat_id=chat_id,
            )
    if sources.disable_tools and (chat_id is None or not has_result):
        raise RoutineExecutionError("No summary was saved. The last successful version is unchanged.", chat_id=chat_id)
    return chat_id


def _review_backend(route):
    if route.mode == "local":
        local = get_active_agent(AgentType.LOCALAGENT)
        if getattr(local, "model_id", None) != route.model:
            raise ValueError("Selected review model has changed")
        return local
    settings = UserSettingsService.get_default_workspace_settings()
    config = AgentFactoryConfig.from_user_settings(settings, AgentConfigRequest(agent_type="online"))
    if settings.default_online_provider != route.provider or config.model != route.model:
        raise ValueError("Selected review model has changed")
    # The operator confirmed exactly one provider. Never redirect selected excerpts to a backup.
    agent = AgentFactory.create_agent(
        agent_type="online", agent_context=get_default_agent_context(),
        endpoint=config.endpoint, model=config.model, backup_providers=[],
        generation_config=config.generation_config,
    )
    if hasattr(agent, "max_retries"):
        agent.max_retries = 1
    return agent


def _run_owned_routine(routine, cancellation: threading.Event | None = None) -> int | None:
    with profile_scope(int(routine.user_id)):
        return run_routine(routine, cancellation)


routine_scheduler = RoutineScheduler(_run_owned_routine, on_finalized=deliver_local)


def _run_session_prompt(claim: Claim, cancellation: threading.Event):
    settings = claim.authorize()
    local = settings.default_agent_type == "local"
    agent_type = AgentType.LOCALAGENT if local else AgentType.HTTPAGENT
    with media.text_turn(local):
        if local:
            agent = get_active_agent(agent_type)
        else:
            agent = UserSettingsService.create_agent_from_workspace_settings(
                claim.owner, get_default_agent_context(), AgentConfigRequest(agent_type="online")
            )
            # This agent is owned by this turn. Never reroute saved prompts.
            if hasattr(agent, "backup_providers"):
                agent.backup_providers = []
            # Only the queue owns retries. Each new claim rechecks the destination and expiry.
            if hasattr(agent, "max_retries"):
                agent.max_retries = 1

        def authorize() -> None:
            claim.authorize()
            _check_chat_route(_chat_restricted(claim.owner, claim.chat_id), agent_type, agent)

        try:
            authorize()
            yield from chat_orchestrator.stream(
                backend=agent,
                workspace_id=claim.owner,
                chat_id=claim.chat_id,
                prompt=claim.prompt,
                config=ModelRequestConfig(max_tokens=settings.default_max_tokens),
                system_prompt=chat_system_prompt(False),
                interactive=False,
                enable_tools=False,
                run_options=RunOptions(profile="no_tools", max_turns=1, max_tool_calls=0, timeout_seconds=300),
                local_only_taint=_chat_restricted(claim.owner, claim.chat_id),
                cancellation=cancellation,
                check_access=authorize,
                queued_text=True,
            )
        finally:
            if not local:
                close = getattr(getattr(agent, "client", None), "close", None)
                if callable(close):
                    close()


# App factory function
def create_app(
    web_dir: str | Path | None = None,
    *,
    loopback_only: bool = False,
):
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        from app.models.database import database
        from app.services.recall_runtime import RecallRuntime

        app.state.recall = RecallRuntime(database.Engine)
        app.state.skill_review = SkillReviewWorker(run_controls.active)
        try:
            await run_in_threadpool(app.state.recall.start)
            chat_orchestrator.registry.startup()
            process_manager.startup()
            app.state.browser_sessions.startup()
            app.state.job_worker = start_worker()
            media.start()
            if app.state.job_worker is not None:
                await run_in_threadpool(app.state.session_worker.start)
            routine_scheduler.start()
            app.state.connections.start()
            app.state.skill_review.start()
            app.state.ready = True
            yield
        finally:
            app.state.ready = False
            await run_in_threadpool(app.state.connections.shutdown)
            await run_in_threadpool(app.state.session_worker.stop)
            await run_in_threadpool(app.state.skill_review.stop)
            if await run_in_threadpool(app.state.browser_sessions.shutdown):
                logger.warning("Could not confirm shutdown of all managed browser sessions")
            try:
                await run_in_threadpool(app.state.recall.shutdown)
            except Exception:
                logger.exception("Failed to stop conversation recall")
            media.stop()
            _stop_runtime_services()

    app = FastAPI(lifespan=lifespan)
    app.add_middleware(OperatorAuthenticationMiddleware)
    if loopback_only:
        install_loopback_security(app)
        from app.inference_desktop import router as inference_client_router

        app.include_router(inference_client_router, prefix="/api/v1/inference-hosts")
    app.state.ready = False
    app.state.job_worker = None
    app.state.coding_workspace = chat_orchestrator.registry.coding_workspace
    app.state.routine_scheduler = routine_scheduler
    app.state.reviewer = chat_orchestrator
    app.state.review_backend = _review_backend
    app.state.connections = ConnectionRuntime(routine_scheduler.wake)
    app.add_exception_handler(ConnectionRequestError, problem_handler)
    app.state.session_worker = SessionWorker(_run_session_prompt, run_controls.active_chat)
    app.state.browser_sessions = browser_sessions

    # agent routes, for agentic flows.
    agent_router = APIRouter()
    # adapter routes, includes routes that address direct adapter calls.
    adapter_router = APIRouter()

    # Agent routes using agent_router
    @agent_router.post("/complete_text_new")
    def complete_text_new_agents(
        params: CompleteTextParams,
        request: Request,
        operator: OperatorPrincipal = Depends(get_operator_principal),
    ) -> AgentCompletion:
        """Complete text using new agent architecture (LocalAgent/OnlineAgent)."""
        authorize_requested_workspace_root(params, request)
        from app.models.user_settings import AgentConfigRequest

        # Create agent config overrides from params
        requested_agent_type = resolve_agent_type(params.agent_type)
        overrides = AgentConfigRequest(
            agent_type=AGENT_TYPE_TO_FACTORY_TYPE.get(requested_agent_type),
            max_tokens=params.max_tokens,
            temperature=params.temperature,
            top_p=params.top_p,
            frequency_penalty=params.frequency_penalty,
            presence_penalty=params.presence_penalty,
        )

        # Get default agent context
        agent_context = get_default_agent_context()

        # Create agent using user settings
        agent = UserSettingsService.create_agent_from_default_workspace(agent_context, overrides)

        return run_chat_completion(
            params,
            agent=agent,
            operator_capabilities=_operator_capabilities(operator),
        )

    @agent_router.post("/complete_text")
    def complete_text_endpoint(
        params: CompleteTextParams,
        request: Request,
        operator: OperatorPrincipal = Depends(get_operator_principal),
    ) -> AgentCompletion:
        authorize_requested_workspace_root(params, request)
        return run_chat_completion(
            params,
            operator_capabilities=_operator_capabilities(operator),
        )

    @agent_router.post("/side_conversation")
    async def side_conversation(params: SideConversationParams):
        return StreamingResponse(
            async_stream_chat_completion(params),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @agent_router.post("/complete_text_stream")
    async def complete_text_stream_endpoint(
        params: CompleteTextParams,
        request: Request,
        operator: OperatorPrincipal = Depends(get_operator_principal),
    ):
        await run_in_threadpool(authorize_requested_workspace_root, params, request)
        return StreamingResponse(
            async_stream_chat_completion(
                params,
                operator_capabilities=_operator_capabilities(operator),
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @agent_router.post("/complete_text_stream/{session_id}")
    async def update_chat_session_and_stream_complete_text(
        params: CompleteTextParams,
        session_id: int,
        request: Request,
        operator: OperatorPrincipal = Depends(get_operator_principal),
    ):
        await run_in_threadpool(authorize_requested_workspace_root, params, request)
        return StreamingResponse(
            async_stream_chat_completion(
                params,
                chat_id=session_id,
                operator_capabilities=_operator_capabilities(operator),
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @agent_router.post("/complete_text/{session_id}")
    def update_chat_session_and_complete_text(
        params: CompleteTextParams,
        session_id: int,
        request: Request,
        operator: OperatorPrincipal = Depends(get_operator_principal),
    ):
        authorize_requested_workspace_root(params, request)
        return run_chat_completion(
            params,
            chat_id=session_id,
            operator_capabilities=_operator_capabilities(operator),
        )

    @agent_router.post("/runs/{run_id}/cancel")
    def cancel_chat_run(
        run_id: str,
        operator: OperatorPrincipal = Depends(_require_tool_operator),
    ):
        return {
            "run_id": run_id,
            "cancelled": run_controls.cancel(run_id, workspace_id=operator.workspace_id),
        }

    @agent_router.post("/runs/{run_id}/tool_approval")
    def resolve_tool_approval(
        run_id: str,
        params: ToolApprovalParams,
        operator: OperatorPrincipal = Depends(_require_tool_operator),
    ):
        try:
            resolved = tool_approval_registry.resolve(
                run_id,
                params.call_id,
                params.decision,
                workspace_id=operator.workspace_id,
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        if not resolved:
            raise HTTPException(
                status_code=404,
                detail="No pending approval for this run and call",
            )
        return {
            "run_id": run_id,
            "call_id": params.call_id,
            "decision": params.decision,
        }

    @agent_router.post("/runs/{run_id}/revert")
    def revert_run_file_edits(
        run_id: str,
        params: FileRevertParams,
        operator: OperatorPrincipal = Depends(_require_tool_operator),
    ):
        from app.services.file_revert_service import (
            FileRevertConflictError,
            file_revert_registry,
        )

        try:
            return file_revert_registry.revert(
                operator.workspace_id,
                run_id,
                call_id=params.call_id,
                force=params.force,
            )
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except FileRevertConflictError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @agent_router.post("/runs/{run_id}/instructions")
    def add_run_instruction(
        run_id: str,
        params: RunInstructionParams,
        operator: OperatorPrincipal = Depends(_require_tool_operator),
    ):
        try:
            instruction = run_controls.enqueue(
                run_id, operator.workspace_id, params.instruction_id, params.text
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        if instruction is None:
            raise HTTPException(
                status_code=409,
                detail="This run is no longer accepting instructions. Send a new chat message to resume.",
            )
        return {"run_id": run_id, "instruction": instruction}

    @agent_router.get("/chat_history/{session_id}")
    async def get_chat_history_endpoint(session_id: int):
        return get_chat_history(session_id)

    @agent_router.get("/chat_history/{session_id}/paginated")
    async def get_paginated_history_endpoint(session_id: int, page: int = 1, page_size: int = 20):
        chat_history = get_paginated_chat_history(session_id, page, page_size)
        return chat_history

    @agent_router.post("/vision/preflight")
    def vision_preflight(
        params: VisionPreflight,
        operator: OperatorPrincipal = Depends(
            require_operator_capability(OperatorCapability.WORKSPACE_WRITE)
        ),
    ):
        agent_type = resolve_agent_type(params.agent_type)
        try:
            if agent_type in _LOCAL_AGENT_TYPES:
                from app.services.local_models import local_vision_ready

                config = _get_local_agent_factory_config()
                model = config.model or DEFAULT_LOCAL_MODEL
                route = chat_vision.local_route(
                    model, local_vision_ready(model, config.device_config.get("artifact_id"))
                )
            else:
                route = chat_vision.agent_route(get_active_agent(agent_type))
            return chat_vision.preflight(params, operator.workspace_id, route, operator.subject)
        except (HTTPException, PrivacyPolicyError):
            raise
        except Exception:
            raise HTTPException(
                422, "Cannot verify vision model readiness or privacy settings."
            ) from None

    @agent_router.get("/chat_sessions/{chat_id}/images/{image_id}")
    def chat_preview(
        chat_id: int,
        image_id: str,
        operator: OperatorPrincipal = Depends(
            require_operator_capability(OperatorCapability.WORKSPACE_READ)
        ),
    ):
        image = chat_vision.preview(operator.workspace_id, chat_id, image_id)
        return Response(
            image.content,
            media_type=image.media_type,
            headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"},
        )

    @agent_router.delete("/chat_sessions/{chat_id}", status_code=204)
    def delete_chat(
        chat_id: int,
        operator: OperatorPrincipal = Depends(
            require_operator_capability(OperatorCapability.WORKSPACE_WRITE)
        ),
    ):
        run_controls.cancel_chat(operator.workspace_id, chat_id)
        process_manager.close_chat(operator.workspace_id, chat_id)
        chat_vision.delete_chat(operator.workspace_id, chat_id)
        app.state.browser_sessions.stop_all(operator.workspace_id, chat_id)
        workspace_root_registry.set_workspace_root(operator.workspace_id, None, chat_id=chat_id)
        return Response(status_code=204)

    @agent_router.get("/chat_sessions")
    async def get_chat_sessions():
        chat_sessions = get_all_chat_history()
        return chat_sessions

    @agent_router.post("/chat_sessions/search")
    def search_sessions(
        params: ChatSearchParams,
        operator: OperatorPrincipal = Depends(
            require_operator_capability(OperatorCapability.WORKSPACE_READ)
        ),
    ) -> SearchPage:
        return search_chat_messages(operator.workspace_id, params)

    @agent_router.post("/chat_sessions/citations/resolve", response_model=CitationPreview)
    def citation_preview(
        params: CitationRequest,
        operator: OperatorPrincipal = Depends(
            require_operator_capability(OperatorCapability.WORKSPACE_READ)
        ),
    ) -> JSONResponse:
        try:
            match = resolve_citation(operator.workspace_id, params)
        except DecryptionError:
            match = None
        headers = {"Cache-Control": "no-store"}
        if match is None:
            raise HTTPException(status_code=404, detail="Source unavailable", headers=headers)
        return JSONResponse(match.model_dump(mode="json"), headers=headers)

    @agent_router.get("/chat_sessions/paginated")
    async def get_paginated_sessions_endpoint(page: int = 1, page_size: int = 20):
        chat_sessions = get_paginated_chat_sessions(page, page_size)
        return chat_sessions

    @agent_router.get("/tools")
    async def get_chat_tool_catalog(
        chat_id: int | None = None,
        operator: OperatorPrincipal = Depends(_require_tool_operator),
    ):
        from app.services.agent_permissions import load_agent_permissions

        active_workspace_root, _source = workspace_root_registry.resolve_workspace_root(
            operator.workspace_id, chat_id=chat_id
        )
        context = ToolContext(
            workspace_id=operator.workspace_id,
            chat_id=chat_id,
            run_id="catalog",
            operator_capabilities=_operator_capabilities(operator),
            local_operator=operator.is_local_operator,
            workspace_root=active_workspace_root,
        )
        catalog = await run_in_threadpool(chat_orchestrator.registry.catalog, context)
        permissions = await run_in_threadpool(load_agent_permissions, operator.workspace_id)
        image_configuration = ImageGenerationAdapter()

        def serialize_tool(tool):
            available = chat_orchestrator.registry.is_enabled(tool) and (
                tool.availability is None or tool.availability(context)
            )
            user_disabled = tool.name in permissions.disabled_tools
            return {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters_schema(),
                "enabled": available and not user_disabled,
                "available": available,
                "user_disabled": user_disabled,
                "enabled_by_default": tool.enabled_by_default,
                "requires_approval": tool.requires_approval,
                "requires_per_call_approval": tool.requires_per_call_approval,
                "allows_standing_grant": tool.allows_standing_grant,
                "side_effect": tool.side_effect,
                "source_adapter": tool.source_adapter,
                "semantic_tags": sorted(tool.semantic_tags),
                "configuration": (
                    {
                        "kind": "environment",
                        "provider": "OpenAI-compatible image API",
                        "api_key_configured": bool(image_configuration.api_key),
                        "base_url": image_configuration.base_url,
                        "model": image_configuration.model,
                        "environment_variables": {
                            "api_key": "OPENAI_API_KEY",
                            "base_url": "OPENAI_IMAGE_BASE_URL",
                            "model": "OPENAI_IMAGE_MODEL",
                        },
                    }
                    if tool.name == "image.generate"
                    else None
                ),
            }

        return {
            "tools": [
                serialize_tool(tool)
                for tool in catalog
                if not tool.approval_exempt and tool.name not in UI_HIDDEN_TOOL_NAMES
            ]
        }

    @agent_router.put("/tools/{tool_name}")
    async def toggle_chat_tool(
        tool_name: str,
        params: ToolToggleParams,
        chat_id: int | None = None,
        operator: OperatorPrincipal = Depends(_require_tools_manage_operator),
    ):
        from app.services.agent_permissions import set_tool_disabled

        active_workspace_root, _source = workspace_root_registry.resolve_workspace_root(
            operator.workspace_id, chat_id=chat_id
        )
        context = ToolContext(
            workspace_id=operator.workspace_id,
            chat_id=chat_id,
            run_id="catalog",
            local_operator=operator.is_local_operator,
            operator_capabilities=_operator_capabilities(operator),
            workspace_root=active_workspace_root,
        )
        catalog = await run_in_threadpool(chat_orchestrator.registry.catalog, context)
        tool = next(
            (
                candidate
                for candidate in catalog
                if candidate.name == tool_name
                and not candidate.approval_exempt
                and candidate.name not in UI_HIDDEN_TOOL_NAMES
            ),
            None,
        )
        if tool is None:
            raise HTTPException(status_code=404, detail=f"Unknown tool: {tool_name}")

        available = chat_orchestrator.registry.is_enabled(tool) and (
            tool.availability is None or tool.availability(context)
        )
        try:
            permissions = await run_in_threadpool(
                set_tool_disabled,
                operator.workspace_id,
                tool.name,
                disabled=not params.enabled,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        user_disabled = tool.name in permissions.disabled_tools
        return {
            "name": tool.name,
            "enabled": available and not user_disabled,
            "available": available,
            "user_disabled": user_disabled,
        }

    @agent_router.post("/initialize_task_and_tick")
    async def initialize_and_tick_agent(task_prompt: InitializeAgentParams):
        agent_type = agent_type = (
            AgentType[task_prompt.agent_type.upper()]
            if task_prompt.agent_type
            else default_agent_type
        )
        agent = get_active_agent(agent_type)

        agent.initialize(task_prompt.prompt)
        agent.tick()
        state_snapshot = agent.state()
        return state_snapshot

    @agent_router.post("/phase_out")
    async def phase_out_agent(agent_type: str):
        agent_to_phase = _get_cached_agent_or_404(agent_type)
        agent_to_phase.phase_out()

    @agent_router.post("/phase_in")
    async def phase_in_agent(agent_type: str):
        agent_to_phase = _get_cached_agent_or_404(agent_type)
        agent_to_phase.phase_in()

    # Adapter routes using adapter_router
    @adapter_router.post("/speech_to_text")
    async def create_upload_file(
        file: UploadFile = File(...), adapter: Any = Depends(get_speech_to_text_client)
    ):
        return adapter.transcribe(file)

    # Register routers
    app.include_router(agent_router, prefix="/agent")
    app.include_router(adapter_router, prefix="/adapter")
    app.include_router(workflow_router, prefix="/api/v1/workflows", tags=["workflows"])
    app.include_router(files_router, prefix="/api/v1/files", tags=["files"])
    app.include_router(user_settings_router, prefix="/api/v1/user-settings", tags=["user-settings"])
    app.include_router(voice_router, prefix="/api/v1/voice", tags=["voice"])
    app.include_router(media_router, prefix="/api/v1/media", tags=["media"])
    app.include_router(models_router, prefix="/api/v1/models", tags=["models"])
    app.include_router(jobs_router, prefix="/api/v1/jobs", tags=["jobs"])
    app.include_router(memory_router, prefix="/api/v1/memory", tags=["memory"])
    app.include_router(memory_sync_router, prefix="/api/v1/internal/memory-sync", tags=["memory"])
    app.include_router(recall_router, prefix="/api/v1/recall", tags=["recall"])
    app.include_router(routines_router, prefix="/api/v1/routines", tags=["routines"])
    app.include_router(profiles_router, prefix="/api/v1/profiles", tags=["profiles"])
    app.include_router(reviews_router, prefix="/api/v1/reviews", tags=["reviews"])
    app.include_router(agent_archives_router, prefix="/api/v1/agent-archives", tags=["profiles"])
    app.include_router(activity_router, prefix="/api/v1/activity", tags=["activity"])
    app.include_router(
        desktop_work_router, prefix="/api/v1/activity/notifications/device", tags=["desktop"]
    )
    app.include_router(connections_router, prefix="/api/v1/connections", tags=["connections"])
    app.include_router(sessions_router, prefix="/api/v1/sessions", tags=["sessions"])
    app.include_router(browser_sessions_router, prefix="/api/v1/browser-sessions", tags=["browser"])
    app.include_router(user_skills_router, prefix="/api/v1/skills", tags=["skills"])
    app.include_router(public_pages_router, prefix="/api/v1/public-pages", tags=["public pages"])
    app.include_router(mcp_router, prefix="/api/v1/mcp", tags=["mcp"])
    app.include_router(security_router, prefix="/api/v1/security", tags=["security"])
    from app.api.v1.endpoints.mcp_oauth import router as mcp_oauth_router

    app.include_router(mcp_oauth_router, prefix="/api/v1/mcp", tags=["mcp"])
    app.include_router(plugins_router, prefix="/api/v1/plugins", tags=["plugins"])
    app.include_router(workspace_router, prefix="/api/v1/workspace", tags=["workspace"])
    app.include_router(
        provider_credentials_router,
        prefix="/api/v1/credentials",
        tags=["credentials"],
    )

    from app.services.privacy_policy import PrivacyPolicyError

    @app.exception_handler(media.MediaBusyError)
    async def media_busy_handler(_request, exc: media.MediaBusyError):
        return JSONResponse(status_code=409, content={"code": "media_busy", "detail": str(exc)})

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        if request.url.path.startswith(("/api/v1/reviews", "/api/v1/profiles")):
            return JSONResponse(status_code=422, content={"detail": "Invalid local agent request."})
        if request.url.path.startswith("/api/v1/connections"):
            return JSONResponse(status_code=422, content={"detail": "Invalid connection request."})
        if request.url.path.startswith("/api/v1/sessions/"):
            return JSONResponse(status_code=422, content={"detail": "Invalid session request."})
        if request.url.path.startswith("/api/v1/browser-sessions"):
            return JSONResponse(status_code=422, content={"detail": "Invalid browser session request."})
        # Pydantic normally echoes invalid inputs, including malformed data URLs.
        if request.url.path.startswith(("/agent/complete_text", "/agent/vision/")) and (
            not isinstance(exc.body, dict)
            or any(field in exc.body for field in ("images", "image_ids", "image_consent"))
        ):
            return JSONResponse(
                status_code=422, content={"detail": "Invalid chat attachment request."}
            )
        return await request_validation_exception_handler(request, exc)

    @app.exception_handler(PrivacyPolicyError)
    async def privacy_policy_error_handler(_request, exc: PrivacyPolicyError):
        return JSONResponse(
            status_code=403,
            content={
                "detail": str(exc),
                "code": exc.code,
                "privacy_mode": exc.privacy_mode,
            },
        )

    @app.get("/health", include_in_schema=False)
    def health():
        payload, status_code = _readiness_payload(app, ready_status="ok")
        return JSONResponse(payload, status_code=status_code)

    @app.get("/health/live", include_in_schema=False)
    def health_live():
        return {
            "status": "live",
            "version": application_version(),
            "checks": {"process": "ok"},
        }

    @app.get("/health/ready", include_in_schema=False)
    def health_ready():
        payload, status_code = _readiness_payload(app, ready_status="ready")
        return JSONResponse(payload, status_code=status_code)

    @app.get("/api/v1/system", tags=["system"])
    def system_info():
        return {
            "version": application_version(),
            "apiVersion": f"{api_version}",
            "spa": web_dir is not None,
            "platform": {
                "system": platform.system(),
                "release": platform.release(),
                "machine": platform.machine(),
            },
            "python": {
                "version": platform.python_version(),
            },
            "inference": _configured_inference_info(),
        }

    if web_dir is None:

        @app.get("/")
        def version():
            return {"Version": f"{api_version}"}

    else:
        app.state.web_dir = install_spa(app, web_dir)

    return app


def _configured_inference_info() -> dict[str, str | None]:
    try:
        settings = UserSettingsService.get_default_workspace_settings()
        factory_config = AgentFactoryConfig.from_user_settings(settings)
    except Exception as error:
        logger.warning("Unable to read configured inference settings: %s", error)
        fallback_runner_type = (os.getenv("GEIST_LOCAL_RUNNER") or "").strip()
        fallback_runner_type = fallback_runner_type or AgentFactory._infer_runner_type(
            DEFAULT_LOCAL_MODEL
        )
        return {
            "mode": "local",
            "engine": fallback_runner_type,
            "model": DEFAULT_LOCAL_MODEL,
            "provider": None,
            "acceleration": _llama_acceleration(fallback_runner_type),
        }

    if factory_config.agent_type == "online":
        return {
            "mode": "online",
            "engine": "Remote API",
            "model": factory_config.model,
            "provider": settings.default_online_provider,
            "acceleration": None,
        }

    try:
        runner_type, _runner_was_explicit = AgentFactory._resolve_local_runner_type(
            factory_config.model,
            factory_config.runner_type,
            factory_config.device_config,
        )
    except ValueError as error:
        logger.warning("Configured local inference runtime is unavailable: %s", error)
        runner_type = "unavailable"
    return {
        "mode": "local",
        "engine": runner_type,
        "model": factory_config.model,
        "provider": None,
        "acceleration": _llama_acceleration(
            runner_type, settings.llama_backend, factory_config.model
        ),
    }


def _llama_acceleration(
    runner_type: str,
    selected_backend: str | None = None,
    model_id: str | None = None,
) -> str | None:
    if runner_type != "llama_server":
        return None
    if os.getenv("GEIST_LLAMA_SERVER_PATH", "").strip():
        return None
    if model_id is not None:
        from agents.architectures.llama_server_process import get_llama_server_manager

        status = get_llama_server_manager().public_status()
        if status.get("status") == "ready" and status.get("model_id") == model_id:
            backend = status.get("backend")
            if backend in {"cpu", "vulkan"}:
                return str(backend)
    acceleration = (os.getenv("GEIST_LLAMA_ACCELERATION") or "auto").strip().lower()
    if acceleration in {"cpu", "vulkan"}:
        return acceleration
    if selected_backend == "gpu":
        return "vulkan"
    return selected_backend or "auto"


def _llama_selection_managed_by_environment() -> bool:
    return llama_compute_managed_by_environment(os.environ)


def _parse_agent_type(agent_type: str) -> AgentType:
    try:
        return AgentType[agent_type.upper()]
    except KeyError as error:
        raise HTTPException(status_code=422, detail=f"Unknown agent type: {agent_type}") from error


def _get_cached_agent_or_404(agent_type: str):
    parsed_type = _parse_agent_type(agent_type)
    with _agent_cache_lock:
        agent = agent_cache.get(parsed_type)
        if (
            parsed_type in (AgentType.HTTPAGENT, AgentType.GPT4AGENT)
            and _agent_cache_signatures[parsed_type] != _online_signature()
        ):
            agent = None
    if not agent:
        raise HTTPException(status_code=404, detail=f"No active agent of type {parsed_type.value}")
    return agent


def get_gpt4_client():
    """
    Legacy GPT4AGENT type: an OnlineAgent pinned to the OpenAI gpt-4 endpoint.
    """
    agent_context = get_default_agent_context()
    return OnlineAgent(
        agent_context=agent_context, base_url=DEFAULT_API_URL, model="gpt-4"
    )


def get_llama_agent():
    """
    Legacy LLAMA type: a LocalAgent running the default local model.
    """
    return get_local_agent()


def get_local_agent():
    return _create_local_agent(_get_local_agent_factory_config())


def _create_local_agent(factory_config: AgentFactoryConfig):
    agent_context = get_default_agent_context()
    model_id = factory_config.model or DEFAULT_LOCAL_MODEL
    return AgentFactory.create_agent(
        agent_type="local",
        agent_context=agent_context,
        model=model_id,
        runner_type=factory_config.runner_type,
        device_config=factory_config.device_config,
        generation_config=factory_config.generation_config,
    )


def get_online_agent():
    agent_context = get_default_agent_context()
    # Get user settings to determine provider-specific configuration
    settings = UserSettingsService.get_default_workspace_settings()
    factory_config = AgentFactoryConfig.from_user_settings(settings)

    return AgentFactory.create_agent(
        agent_type="online",
        agent_context=agent_context,
        # Preserve None so AgentFactory can infer the catalog endpoint and can
        # fail safely when a self-hosted model has no configured server.
        endpoint=factory_config.endpoint,
        model=factory_config.model,
        backup_providers=[provider.model_dump() for provider in factory_config.backup_providers],
        generation_config=factory_config.generation_config,
    )


agent_mappings = {
    AgentType.GPT4AGENT: get_gpt4_client,
    AgentType.LLAMA: get_llama_agent,
    AgentType.LOCALAGENT: get_local_agent,
    AgentType.HTTPAGENT: get_online_agent,
}


def get_active_agent(type: AgentType):
    return get_or_create_agent(type)


def get_default_agent_context():
    """
    Gets an agent context matching "Default Context" from the database
    """
    with SessionLocal() as session:
        # Query for the agent preset with name "Default Context"
        default_preset = (
            session.query(AgentPreset).filter(AgentPreset.name == "Default Preset").first()
        )
        logging.info(f"Default agent preset: {default_preset}")

        if not default_preset:
            raise ValueError("Default Context preset not found in the database.")

        agent_settings = AgentSettings(
            name=default_preset.name or "Default Preset",
            version=default_preset.version or "1.0",
            description=default_preset.description or "",
            max_tokens=int(default_preset.max_tokens or 16),
            n=int(default_preset.n or 1),
            temperature=float(
                default_preset.temperature if default_preset.temperature is not None else 1.0
            ),
            top_p=float(default_preset.top_p if default_preset.top_p is not None else 1.0),
            frequency_penalty=float(default_preset.frequency_penalty or 0),
            presence_penalty=float(default_preset.presence_penalty or 0),
            interactive_only=bool(default_preset.interactive_only),
            include_world_processing=bool(default_preset.process_world),
        )
        # Create an agent context with the found preset
        context = AgentContext(settings=agent_settings, envs=get_envs())
        return context


def get_speech_to_text_client():
    from adapters.mms_adapter import MMSAdapter

    return MMSAdapter()


def _readiness_payload(app: FastAPI, *, ready_status: str) -> tuple[dict[str, Any], int]:
    database_ready = _database_is_ready()
    lifespan_ready = bool(app.state.ready)
    ready = lifespan_ready and database_ready
    return (
        {
            "status": ready_status if ready else "not_ready",
            "version": application_version(),
            "checks": {
                "lifespan": "ok" if lifespan_ready else "not_ready",
                "database": "ok" if database_ready else "not_ready",
            },
        },
        200 if ready else 503,
    )


def _database_is_ready() -> bool:
    from sqlalchemy import text

    try:
        with SessionLocal() as session:
            session.execute(text("SELECT 1"))
        return True
    except Exception:
        logger.exception("Database readiness check failed")
        return False


def _stop_runtime_services() -> None:
    if process_manager.shutdown()["orphaned"]:
        logger.warning("Could not confirm shutdown of all managed terminal processes")

    try:
        routine_scheduler.stop()
    except Exception:
        logger.exception("Failed to stop the routine scheduler")

    try:
        chat_orchestrator.registry.shutdown()
    except Exception:
        logger.exception("Failed to stop tool execution sessions")

    try:
        stop_worker()
    except Exception:
        logger.exception("Failed to stop the job worker")

    try:
        from app.services.local_models import shutdown_local_model_manager

        shutdown_local_model_manager()
    except Exception:
        logger.exception("Failed to stop the local-model manager")

    try:
        from agents.architectures.llama_server_process import shutdown_llama_server_manager

        shutdown_llama_server_manager()
    except Exception:
        logger.exception("Failed to stop the llama-server manager")


# Initialize and run the app
app = create_app()
if __name__ == "__main__":
    uvicorn.run(
        app,
        # Container entry point; operator authentication protects exposed routes.
        host="0.0.0.0",  # nosec B104
        port=8000,  # 1MB (1024 * 1024 bytes)
    )
