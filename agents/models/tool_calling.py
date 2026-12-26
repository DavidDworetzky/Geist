"""Normalized chat and tool-calling contracts shared by model backends."""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from collections.abc import Callable, Iterator
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Literal, get_args

from pydantic import BaseModel

from agents.models.chat_result import WorkArtifact


if TYPE_CHECKING:
    from app.services.task_policy import TaskPolicy


ToolCallStatus = Literal[
    "proposed",
    "awaiting_approval",
    "running",
    "succeeded",
    "failed",
    "cancelled",
]
ToolSideEffect = Literal["read", "external_write", "filesystem_write", "process"]
ToolIntent = Literal[
    "answer",
    "sensitive_answer",
    "action",
    "image_generation",
    "video_generation",
    "both_generation",
]
ToolSemanticTag = Literal[
    "public_retrieval",
    "local_retrieval",
    "action",
    "image_generation",
    "video_generation",
]

# User-configurable approval posture for agentic tool execution.
#   default          — per-tool requires_approval flags decide (side-effecting
#                      tools ask, read-only tools run).
#   auto_approve     — no tool ever waits for approval.
#   require_approval — every tool call waits for approval unless the tool is
#                      covered by an eligible standing grant; source-provided
#                      tools cannot redeem name-only grants.
PermissionMode = Literal["default", "auto_approve", "require_approval"]
MAX_ALWAYS_ALLOWED_TOOLS = 256
MAX_PERMISSION_TOOL_NAME_LENGTH = 256
PERMISSION_MODE_DEFAULT: PermissionMode = "default"
PERMISSION_MODE_AUTO_APPROVE: PermissionMode = "auto_approve"
PERMISSION_MODE_REQUIRE_APPROVAL: PermissionMode = "require_approval"
VALID_PERMISSION_MODES: frozenset[PermissionMode] = frozenset(get_args(PermissionMode))


class MalformedToolCallError(ValueError):
    """Invalid model tool syntax; the entire attempted turn must remain unexecuted."""


@dataclass(frozen=True)
class ModelRequestConfig:
    max_tokens: int = 1024
    temperature: float = 1.0
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    stop: list[str] | None = None


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(cls, name: str, arguments: dict[str, Any] | None = None) -> ToolCall:
        return cls(
            id=f"toolcall_{uuid.uuid4().hex}",
            name=name,
            arguments=arguments or {},
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_openai(self, provider_name: str | None = None) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": provider_name or self.name,
                "arguments": json.dumps(self.arguments),
            },
        }


@dataclass
class ChatMessage:
    role: str
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    preserve_content: bool = False
    # Only on a transient provider-bound copy. Never accept or export via transcript JSON.
    images: tuple[str, ...] = field(default_factory=tuple, repr=False, compare=False)
    reasoning_details: list[dict[str, Any]] = field(default_factory=list, repr=False)
    reasoning_model: str | None = None
    reasoning_endpoint: str | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ChatMessage:
        calls = [
            call if isinstance(call, ToolCall) else ToolCall(**call)
            for call in value.get("tool_calls", [])
        ]
        return cls(
            role=value["role"],
            content=value.get("content"),
            tool_calls=calls,
            tool_call_id=value.get("tool_call_id"),
            name=value.get("name"),
            reasoning_details=deepcopy(value.get("reasoning_details") or []),
            reasoning_model=value.get("reasoning_model"),
            reasoning_endpoint=value.get("reasoning_endpoint"),
        )

    def to_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            value["tool_calls"] = [call.to_dict() for call in self.tool_calls]
        if self.tool_call_id:
            value["tool_call_id"] = self.tool_call_id
        if self.name:
            value["name"] = self.name
        if self.role == "assistant" and self.reasoning_details:
            value["reasoning_details"] = deepcopy(self.reasoning_details)
            value["reasoning_model"] = self.reasoning_model
            value["reasoning_endpoint"] = self.reasoning_endpoint
        return value

    def to_openai(
        self,
        tool_name_map: dict[str, str] | None = None,
        *,
        reasoning_model: str | None = None,
        reasoning_endpoint: str | None = None,
    ) -> dict[str, Any]:
        value: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.role == "user" and self.images:
            value["content"] = [
                {"type": "text", "text": self.content or ""},
                *({"type": "image_url", "image_url": {"url": url}} for url in self.images),
            ]
        if self.tool_calls:
            value["tool_calls"] = [
                call.to_openai((tool_name_map or {}).get(call.name)) for call in self.tool_calls
            ]
        if self.tool_call_id:
            value["tool_call_id"] = self.tool_call_id
        # OpenAI tool-result messages accept only role, content, and
        # tool_call_id. Keep the internal name for transcript hydration and
        # Anthropic serialization, but do not send it on role="tool".
        if self.name and self.role != "tool":
            value["name"] = (tool_name_map or {}).get(self.name, self.name)
        if (
            self.role == "assistant"
            and self.reasoning_details
            and reasoning_model is not None
            and self.reasoning_model == reasoning_model
            and reasoning_endpoint is not None
            and self.reasoning_endpoint == reasoning_endpoint
        ):
            value["reasoning_details"] = deepcopy(self.reasoning_details)
        return value


@dataclass
class ToolContext:
    workspace_id: int
    chat_id: int | None
    run_id: str
    permission_mode: PermissionMode = PERMISSION_MODE_DEFAULT
    always_allow_tools: frozenset[str] = frozenset()
    agentic_mode: bool = False
    coding_workspace_id: str | None = None
    workspace_root: str | None = None
    current_call_id: str | None = None
    cancellation: threading.Event | None = None
    invocation_approval: InvocationApproval | None = None
    operator_capabilities: frozenset[str] = frozenset()
    disabled_tools: frozenset[str] = frozenset()
    local_operator: bool = False
    local_video_library: bool = False
    task_policy: TaskPolicy | None = None
    video_stacks: dict[str, list[dict[str, Any]] | None] = field(default_factory=dict, repr=False)
    video_argument_errors: dict[str, str] = field(default_factory=dict, repr=False)


class InvocationApproval:
    """One-use authorization bound to one server-issued call and validated payload."""

    def __init__(self, call: ToolCall) -> None:
        self._lock = threading.Lock()
        self._fingerprint = self._digest(call)
        self._used = False

    @staticmethod
    def _digest(call: ToolCall) -> str:
        return hashlib.sha256(json.dumps(call.to_dict(), sort_keys=True).encode()).hexdigest()

    def consume(self, call: ToolCall) -> bool:
        with self._lock:
            if self._used or self._fingerprint != self._digest(call):
                return False
            self._used = True
            return True


@dataclass
class ToolExecutionOutput:
    content: str
    summary: str | None = None
    artifacts: list[WorkArtifact] = field(default_factory=list)
    error: str | None = None
    preview: dict[str, Any] | None = None


# Argument models are validated by ToolRegistry immediately before dispatch.
# Handlers may therefore use their concrete Pydantic subtype without violating
# the registry's public contract.
ToolHandler = Callable[[ToolContext, Any], ToolExecutionOutput]
ToolAvailability = Callable[[ToolContext], bool]


@dataclass
class ToolDefinition:
    name: str
    description: str
    arguments_model: type[BaseModel] | None = None
    handler: ToolHandler | None = None
    side_effect: ToolSideEffect = "read"
    requires_approval: bool = False
    requires_per_call_approval: bool = False
    approval_exempt: bool = False
    allows_standing_grant: bool = True
    enabled_by_default: bool = True
    timeout_seconds: float = 30.0
    max_result_chars: int = 20_000
    source_adapter: str | None = None
    untrusted_external: bool = False
    security_source_id: int | None = None
    recipient_allowlist: tuple[str, ...] = ()
    max_writes_per_hour: int = 20
    source_revision: str | None = None
    availability: ToolAvailability | None = None
    semantic_tags: frozenset[ToolSemanticTag] = field(default_factory=lambda: frozenset({"action"}))
    # Raw JSON-schema alternative to arguments_model for tools whose schemas
    # arrive at runtime (MCP servers, reflected adapters). Exactly one of the
    # two must be provided; handlers on this path receive a plain dict.
    arguments_schema: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.handler is None:
            raise ValueError(f"Tool '{self.name}' requires a handler")
        if (self.arguments_model is None) == (self.arguments_schema is None):
            raise ValueError(
                f"Tool '{self.name}' requires exactly one of arguments_model or arguments_schema"
            )
        if not self.semantic_tags:
            raise ValueError(f"Tool '{self.name}' requires at least one semantic tag")

    def parameters_schema(self) -> dict[str, Any]:
        if self.arguments_model is not None:
            schema = self.arguments_model.model_json_schema()
            schema.pop("title", None)
            return schema
        schema = dict(self.arguments_schema or {})
        schema.setdefault("type", "object")
        schema.setdefault("properties", {})
        return schema

    def approval_fingerprint(self) -> str:
        payload = json.dumps(
            {
                "name": self.name,
                "parameters": self.parameters_schema(),
                "side_effect": self.side_effect,
                "source_adapter": self.source_adapter,
                "source_revision": self.source_revision,
                "allows_standing_grant": self.allows_standing_grant,
                "approval_exempt": self.approval_exempt,
                "requires_per_call_approval": self.requires_per_call_approval,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_openai(self, provider_name: str | None = None) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": provider_name or self.name,
                "description": self.description,
                "parameters": self.parameters_schema(),
            },
        }

    def to_anthropic(self, provider_name: str | None = None) -> dict[str, Any]:
        return {
            "name": provider_name or self.name,
            "description": self.description,
            "input_schema": self.parameters_schema(),
        }


def tool_requires_approval(definition: ToolDefinition, context: ToolContext) -> bool:
    """Effective approval requirement for one call under the user's permissions.

    Fresh per-call approval cannot be waived by any mode or standing grant.
    Otherwise, auto-approve waives approval. Eligible static built-in
    grants skip approval; require_approval asks for remaining tools; default
    falls back to the tool's flag. Mutable sources cannot redeem name-only grants.
    """
    if definition.requires_per_call_approval:
        return True
    if context.task_policy and context.task_policy.unattended and definition.requires_approval:
        return True
    if context.workspace_root and definition.side_effect in {"filesystem_write", "process"}:
        return True
    if definition.approval_exempt:
        return False
    if context.permission_mode == PERMISSION_MODE_AUTO_APPROVE:
        return False
    if definition.allows_standing_grant and definition.name in context.always_allow_tools:
        return False
    if context.permission_mode == PERMISSION_MODE_REQUIRE_APPROVAL:
        return True
    return definition.requires_approval


@dataclass
class ToolResult:
    call: ToolCall
    status: ToolCallStatus
    content: str
    summary: str | None = None
    artifacts: list[WorkArtifact] = field(default_factory=list)
    error: str | None = None
    preview: dict[str, Any] | None = None
    blocked_content_id: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.status == "succeeded"

    def to_message(self) -> ChatMessage:
        return ChatMessage(
            role="tool",
            name=self.call.name,
            tool_call_id=self.call.id,
            content=self.content,
        )


@dataclass(frozen=True)
class ModelUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_microusd: int | None = None

    @classmethod
    def from_provider(cls, data: Any, *, reported_usd: bool = False) -> ModelUsage:
        if not isinstance(data, dict):
            return cls()

        def count(*keys: str) -> int | None:
            for key in keys:
                n = data.get(key)
                if type(n) is int and 0 <= n <= 2**31 - 1:
                    return n
            return None

        price = data.get("cost")
        cost = None
        if (
            reported_usd
            and isinstance(price, int | float)
            and not isinstance(price, bool)
            and 0 <= price <= 1_000_000
        ):
            cost = round(price * 1_000_000)
        return cls(
            count("input_tokens", "prompt_tokens"),
            count("output_tokens", "completion_tokens", "generation_tokens"),
            cost,
        )


@dataclass
class ModelTurn:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    reasoning_details: list[dict[str, Any]] = field(default_factory=list, repr=False)
    reasoning_model: str | None = None
    reasoning_endpoint: str | None = None
    usage: ModelUsage = field(default_factory=ModelUsage)


@dataclass
class ModelEvent:
    kind: Literal["text_delta", "turn_complete"]
    text: str = ""
    turn: ModelTurn | None = None

    @classmethod
    def text_delta(cls, text: str) -> ModelEvent:
        return cls(kind="text_delta", text=text)

    @classmethod
    def turn_complete(cls, turn: ModelTurn) -> ModelEvent:
        return cls(kind="turn_complete", turn=turn)


class ToolCallingBackend:
    """Structural interface documented for chat-capable agents."""

    def stream_model_turn(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition],
        config: ModelRequestConfig,
    ) -> Iterator[ModelEvent]:
        raise NotImplementedError
