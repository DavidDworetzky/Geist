"""
DTO models for user settings API.
"""

import sys
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from agents.model_catalog import default_local_model_id
from agents.model_ids import canonicalize_local_model_id
from agents.models.tool_calling import (
    MAX_ALWAYS_ALLOWED_TOOLS,
    MAX_PERMISSION_TOOL_NAME_LENGTH,
    PERMISSION_MODE_DEFAULT,
    PermissionMode,
)


class AgentPermissionsUpdate(BaseModel):
    """Writable agent approval settings accepted on generic user-settings updates.

    ``disabled_tools`` is intentionally omitted here so saving Settings never
    overwrites tool toggles managed via ``PUT /agent/tools/{tool_name}``.
    """

    mode: PermissionMode = Field(
        default=PERMISSION_MODE_DEFAULT,
        description=(
            "Approval posture: 'default' (per-tool flags), 'auto_approve' "
            "(never ask), or 'require_approval' (always ask)"
        ),
    )
    always_allow: list[
        Annotated[
            str, Field(min_length=1, max_length=MAX_PERMISSION_TOOL_NAME_LENGTH, pattern=r"\S")
        ]
    ] = Field(
        default=[],
        max_length=MAX_ALWAYS_ALLOWED_TOOLS,
        description="Eligible static built-in tool names that skip approval; runtime-discovered tools and mandatory fresh-approval tools cannot redeem these grants",
    )


class AgentPermissionsSettings(AgentPermissionsUpdate):
    """User-configurable approval posture and read-only disabled-tool state."""

    disabled_tools: list[
        Annotated[
            str, Field(min_length=1, max_length=MAX_PERMISSION_TOOL_NAME_LENGTH, pattern=r"\S")
        ]
    ] = Field(
        default=[],
        max_length=MAX_ALWAYS_ALLOWED_TOOLS,
        description="User-facing tool names explicitly disabled in the Tools catalogue",
    )


def _installed_local_artifact_id(model_id: str) -> str | None:
    """Resolve an installed compatible artifact for legacy model-only settings."""

    from app.services.local_models import get_local_model_manager

    manager = get_local_model_manager()
    try:
        artifact = manager.find_artifact(model_id)
        status = manager.status(artifact.id)
    except (KeyError, OSError, ValueError):
        return None
    if status.get("supported") is False or status.get("status") != "installed":
        return None
    return artifact.id


class UserSettingsBase(BaseModel):
    """Base user settings model."""

    default_agent_type: str = Field(
        default="local", description="Default agent type (local or online)"
    )
    default_local_model: str = Field(
        default_factory=default_local_model_id, description="Default local model"
    )
    image_model: Literal["flux-klein-4b", "online"] | None = None
    video_model: Literal["wan-1.3b"] | None = None
    default_local_artifact_id: str | None = Field(
        default=None,
        description="Concrete managed artifact selected for the default local model",
    )
    llama_backend: Literal["cpu", "gpu"] | None = Field(
        default=None,
        description="Managed llama.cpp compute backend; null triggers first-use detection",
    )
    llama_gpu_device_ids: list[str] = Field(
        default=[], description="Selected managed llama.cpp GPU device IDs"
    )
    llama_allow_system_ram: bool = Field(
        default=False, description="Allow GPU model loading to use system RAM when needed"
    )
    default_online_model: str = Field(default="gpt-4", description="Default online model")
    default_online_provider: str = Field(default="openai", description="Default online provider")
    default_file_archives: list[int] = Field(
        default=[], description="Default file archives for RAG"
    )
    enable_rag_by_default: bool = Field(default=True, description="Enable RAG by default")
    agentic_mode_enabled: bool = Field(
        default=True,
        description="Always decompose requests and continue until explicit goal completion",
    )
    default_max_tokens: int = Field(default=4096, description="Default max tokens")
    default_temperature: float = Field(default=1.0, description="Default temperature")
    default_top_p: float = Field(default=1.0, description="Default top_p")
    default_frequency_penalty: float = Field(default=0.0, description="Default frequency penalty")
    default_presence_penalty: float = Field(default=0.0, description="Default presence penalty")
    backup_providers: list[dict[str, Any]] = Field(
        default=[], description="Backup provider configurations"
    )
    ui_preferences: dict[str, Any] = Field(default={}, description="UI preferences")
    agent_permissions: AgentPermissionsSettings = Field(
        default_factory=AgentPermissionsSettings,
        description="Agent tool approval settings",
    )
    privacy_mode: Literal["standard", "strict_zdr", "local_only"] = Field(
        default="standard",
        description="Workspace privacy posture: standard, strict_zdr, or local_only",
    )


class UserSettingsCreate(UserSettingsBase):
    """Model for creating user settings."""

    pass


class UserSettingsUpdate(BaseModel):
    """Model for updating user settings (all fields optional)."""

    default_agent_type: str | None = None
    default_local_model: str | None = None
    image_model: Literal["flux-klein-4b", "online"] | None = None
    video_model: Literal["wan-1.3b"] | None = None
    default_local_artifact_id: str | None = None
    llama_backend: Literal["cpu", "gpu"] | None = None
    llama_gpu_device_ids: list[str] | None = None
    llama_allow_system_ram: bool = False
    default_online_model: str | None = None
    default_online_provider: str | None = None
    default_file_archives: list[int] | None = None
    enable_rag_by_default: bool | None = None
    agentic_mode_enabled: bool | None = None
    default_max_tokens: int | None = None
    default_temperature: float | None = None
    default_top_p: float | None = None
    default_frequency_penalty: float | None = None
    default_presence_penalty: float | None = None
    backup_providers: list[dict[str, Any]] | None = None
    ui_preferences: dict[str, Any] | None = None
    agent_permissions: AgentPermissionsUpdate | None = None
    privacy_mode: Literal["standard", "strict_zdr", "local_only"] | None = None


class UserSettingsResponse(UserSettingsBase):
    """Model for user settings response."""

    user_settings_id: int
    user_id: int
    create_date: datetime
    update_date: datetime

    class Config:
        from_attributes = True


class AgentConfigRequest(BaseModel):
    """Model for agent configuration requests."""

    agent_type: str | None = None  # Override default
    model: str | None = None  # Override default
    endpoint: str | None = None  # For online agents
    runner_type: str | None = None  # For local agents
    artifact_id: str | None = None  # Concrete managed local artifact override
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None


class BackupProviderConfig(BaseModel):
    """Model for backup provider configuration."""

    name: str = Field(description="Provider name")
    base_url: str = Field(description="Provider base URL")
    model: str = Field(description="Model to use with this provider")
    api_key: str | None = Field(default=None, description="Transient API key (scrubbed into vault)")
    credential_ref: str | None = Field(
        default=None,
        description="Opaque credential reference in OS Keychain / vault",
    )
    has_api_key: bool = Field(
        default=False,
        description="Whether a credential is stored for this backup provider",
    )
    key_hint: str | None = Field(
        default=None,
        description="Masked non-secret hint for the stored backup credential",
    )
    priority: int = Field(default=1, description="Priority (1 = highest)")
    supports_native_tool_calling: bool | None = Field(
        default=None,
        description="Explicit native tool capability for custom compatible endpoints",
    )


class AgentFactoryConfig(BaseModel):
    """Model for configuring agent factory from user settings."""

    agent_type: str
    model: str
    endpoint: str | None = None
    api_key: str | None = None
    runner_type: str | None = None
    device_config: dict[str, Any] = Field(default_factory=dict)
    backup_providers: list[BackupProviderConfig] = []
    generation_config: dict[str, Any] = {}

    @classmethod
    def from_user_settings(
        cls, settings: UserSettingsResponse, overrides: AgentConfigRequest | None = None
    ) -> "AgentFactoryConfig":
        """Create agent factory config from user settings with optional overrides."""
        overrides = overrides or AgentConfigRequest()

        agent_type = overrides.agent_type or settings.default_agent_type

        if agent_type == "local":
            from agents.model_catalog import default_local_model_id

            raw_default = (settings.default_local_model or "").strip()
            default_local_model = (
                canonicalize_local_model_id(raw_default) if raw_default else None
            )
            raw_model: str = (
                (overrides.model or "").strip()
                or default_local_model
                or default_local_model_id()
            )
            model = canonicalize_local_model_id(raw_model)
            # Leave unset so AgentFactory can select a backend from catalog
            # capabilities. Explicit user overrides still take precedence.
            runner_type = overrides.runner_type
            artifact_id = (
                overrides.artifact_id
                or (
                    settings.default_local_artifact_id
                    if default_local_model is not None and model == default_local_model
                    else None
                )
                or _installed_local_artifact_id(model)
            )
            device_config: dict[str, Any] = {"artifact_id": artifact_id} if artifact_id else {}
            if sys.platform in {"win32", "linux"}:
                device_config["llama_backend"] = settings.llama_backend or "auto"
                device_config["llama_gpu_device_ids"] = settings.llama_gpu_device_ids
                device_config["llama_allow_system_ram"] = settings.llama_allow_system_ram
            endpoint = None
            api_key = None
        else:  # online
            model = overrides.model or settings.default_online_model
            runner_type = None
            device_config = {}
            # Anthropic is not OpenAI wire-compatible. Other providers use the
            # generic provider catalog and the existing OpenAI-compatible agent.
            online_provider = settings.default_online_provider or ""
            if online_provider.startswith("geist-host-"):
                endpoint = "geist-paired://" + online_provider.removeprefix("geist-host-")
            elif online_provider == "anthropic":
                endpoint = overrides.endpoint or "https://api.anthropic.com/v1/messages"
            else:
                from agents.model_catalog import get_provider_endpoint

                provider = "xai" if online_provider == "grok" else online_provider
                endpoint = overrides.endpoint or get_provider_endpoint(provider)
            api_key = None  # Will be retrieved from environment

        # Convert backup providers
        backup_providers = [
            BackupProviderConfig(**provider) for provider in settings.backup_providers
        ]

        # Generation config
        generation_config = {
            "max_tokens": overrides.max_tokens
            if overrides.max_tokens is not None
            else settings.default_max_tokens,
            "temperature": overrides.temperature
            if overrides.temperature is not None
            else settings.default_temperature,
            "top_p": overrides.top_p if overrides.top_p is not None else settings.default_top_p,
            "frequency_penalty": (
                overrides.frequency_penalty
                if overrides.frequency_penalty is not None
                else settings.default_frequency_penalty
            ),
            "presence_penalty": (
                overrides.presence_penalty
                if overrides.presence_penalty is not None
                else settings.default_presence_penalty
            ),
        }

        return cls(
            agent_type=agent_type,
            model=model,
            endpoint=endpoint,
            api_key=api_key,
            runner_type=runner_type,
            device_config=device_config,
            backup_providers=backup_providers,
            generation_config=generation_config,
        )
