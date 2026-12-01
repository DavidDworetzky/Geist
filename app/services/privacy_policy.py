"""Workspace privacy posture enforcement for Strict-ZDR and Local-Only modes."""

from __future__ import annotations

import ipaddress
import logging
from typing import Any, Literal
from urllib.parse import urlsplit

from app.security.storage_key import get_storage_key_status
from app.services.provider_credentials import (
    describe_credential_backend,
    infer_provider_id_from_base_url,
)


logger = logging.getLogger(__name__)

PrivacyMode = Literal["standard", "strict_zdr", "local_only"]
VALID_PRIVACY_MODES: frozenset[str] = frozenset({"standard", "strict_zdr", "local_only"})
ZDR_ENFORCED_PROVIDERS: tuple[str, ...] = ("openrouter", "self-hosted")
OUTBOUND_CLOUD_TOOLS: frozenset[str] = frozenset({"web.search"})


class PrivacyPolicyError(PermissionError):
    """Raised when an operation violates the workspace privacy posture."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "privacy_policy_violation",
        privacy_mode: PrivacyMode = "local_only",
    ) -> None:
        super().__init__(message)
        self.code = code
        self.privacy_mode = privacy_mode


def normalize_privacy_mode(value: str | None) -> PrivacyMode:
    """Validate and normalize a privacy mode value."""
    normalized = (value or "standard").strip().lower()
    if normalized == "strict_zdr":
        return "strict_zdr"
    if normalized == "local_only":
        return "local_only"
    if normalized == "standard":
        return "standard"
    raise ValueError(
        f"Invalid privacy_mode '{value}'. Expected one of: standard, strict_zdr, local_only"
    )


def get_workspace_privacy_mode(workspace_id: int | None = None) -> PrivacyMode:
    """Read the active workspace's configured privacy mode, defaulting to ``standard``."""
    try:
        from app.models.database.geist_user import get_default_workspace
        from app.models.database.user_settings import get_user_settings

        resolved_id = workspace_id
        if resolved_id is None:
            resolved_id = get_default_workspace().workspace_id
        settings = get_user_settings(resolved_id)
        if settings is None:
            return "standard"
        return normalize_privacy_mode(getattr(settings, "privacy_mode", "standard"))
    except Exception:
        logger.debug("Falling back to standard privacy mode during lookup", exc_info=True)
        return "standard"


def is_local_loopback_endpoint(base_url: str | None) -> bool:
    """Return True if ``base_url`` targets a loopback host (no outbound network egress)."""
    if not base_url:
        return False
    try:
        parsed = urlsplit(base_url.strip())
    except ValueError:
        return False
    host = (parsed.hostname or "").rstrip(".").lower()
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(host)
        return addr.is_loopback
    except ValueError:
        return False


def is_openrouter_endpoint(base_url: str | None) -> bool:
    """Return True if ``base_url`` points to OpenRouter."""
    if not base_url:
        return False
    try:
        host = (urlsplit(base_url.strip()).hostname or "").lower()
    except ValueError:
        return False
    return host == "openrouter.ai" or host.endswith(".openrouter.ai")


def enforce_online_inference_policy(
    base_url: str,
    *,
    privacy_mode: PrivacyMode | None = None,
    provider_id: str | None = None,
    workspace_id: int | None = None,
) -> PrivacyMode:
    """Enforce ``local_only`` and ``strict_zdr`` rules before outbound LLM dispatch."""
    effective_mode = (
        privacy_mode
        if privacy_mode is not None
        else get_workspace_privacy_mode(workspace_id=workspace_id)
    )
    if effective_mode == "standard":
        return effective_mode

    if is_local_loopback_endpoint(base_url):
        return effective_mode

    if effective_mode == "local_only":
        raise PrivacyPolicyError(
            "Outbound cloud inference is blocked because Local-Only privacy mode is enabled. "
            "Switch to a local model or change Privacy Mode in Settings.",
            code="local_only_blocks_cloud_inference",
            privacy_mode="local_only",
        )

    # strict_zdr mode: allow OpenRouter (where ZDR + data_collection=deny is injected)
    # and local loopback endpoints; block unverified hosted cloud endpoints.
    inferred_provider = (provider_id or infer_provider_id_from_base_url(base_url) or "").lower()
    if is_openrouter_endpoint(base_url) or inferred_provider == "openrouter":
        return effective_mode

    provider_label = inferred_provider or "this hosted endpoint"
    raise PrivacyPolicyError(
        f"Strict ZDR privacy mode blocks '{provider_label}' because Zero Data Retention "
        "cannot be enforced on this endpoint. Use a local model or OpenRouter (which enforces "
        "provider.zdr=true and provider.data_collection='deny').",
        code="strict_zdr_blocks_provider",
        privacy_mode="strict_zdr",
    )


def apply_zdr_payload_policy(
    payload: dict[str, Any],
    *,
    base_url: str,
    privacy_mode: PrivacyMode | None = None,
    workspace_id: int | None = None,
) -> dict[str, Any]:
    """Enforce privacy policy and inject OpenRouter ZDR routing preferences when required."""
    effective_mode = enforce_online_inference_policy(
        base_url,
        privacy_mode=privacy_mode,
        workspace_id=workspace_id,
    )
    if effective_mode == "strict_zdr" and is_openrouter_endpoint(base_url):
        updated = payload.copy()
        existing_provider = updated.get("provider")
        provider_prefs = dict(existing_provider) if isinstance(existing_provider, dict) else {}
        provider_prefs["data_collection"] = "deny"
        provider_prefs["zdr"] = True
        updated["provider"] = provider_prefs
        return updated
    return payload


def enforce_tool_privacy_policy(
    tool_name: str,
    *,
    privacy_mode: PrivacyMode | None = None,
    arguments: dict[str, Any] | None = None,
    workspace_id: int | None = None,
) -> None:
    """Block outbound cloud tool calls when ``local_only`` mode is enabled."""
    effective_mode = (
        privacy_mode
        if privacy_mode is not None
        else get_workspace_privacy_mode(workspace_id=workspace_id)
    )
    if effective_mode != "local_only":
        return

    normalized = tool_name.strip().lower()
    if normalized in OUTBOUND_CLOUD_TOOLS:
        raise PrivacyPolicyError(
            f"Tool '{tool_name}' is blocked because Local-Only privacy mode prohibits outbound network calls.",
            code="local_only_blocks_cloud_tool",
            privacy_mode="local_only",
        )
    if normalized == "image.generate":
        backend = str((arguments or {}).get("backend") or "").strip().lower()
        if backend not in {"local", "offline"}:
            raise PrivacyPolicyError(
                "Cloud image generation is blocked in Local-Only privacy mode. "
                "Use a local image generation backend or change Privacy Mode in Settings.",
                code="local_only_blocks_cloud_tool",
                privacy_mode="local_only",
            )


def get_privacy_status(workspace_id: int | None = None) -> dict[str, Any]:
    """Return a non-secret summary of workspace privacy posture and encryption state."""
    privacy_mode = get_workspace_privacy_mode(workspace_id=workspace_id)
    storage_status = get_storage_key_status()
    return {
        "privacy_mode": privacy_mode,
        "at_rest_encryption_enabled": storage_status.enabled,
        "at_rest_encryption_backend": storage_status.backend,
        "at_rest_key_id": storage_status.key_id,
        "credential_storage_backend": describe_credential_backend(),
        "zdr_enforced_providers": list(ZDR_ENFORCED_PROVIDERS),
    }
