"""Load and normalize per-user agent permission settings.

Persisted on ``user_settings.agent_permissions`` as
``{"mode": <permission mode>, "always_allow": [tool names], "disabled_tools": [tool names]}``.
The mode is the Hermes-style approval posture (auto-approve everything, require
approval for everything, or defer to per-tool flags), ``always_allow`` is the
standing per-tool allowlist honored only for eligible tools, and
``disabled_tools`` is the set of user-facing tools explicitly turned off in the
Tools catalogue.
"""

import logging
from dataclasses import dataclass, field
from typing import NotRequired, TypedDict, cast

from agents.models.tool_calling import (
    MAX_ALWAYS_ALLOWED_TOOLS,
    MAX_PERMISSION_TOOL_NAME_LENGTH,
    PERMISSION_MODE_DEFAULT,
    VALID_PERMISSION_MODES,
    PermissionMode,
    ToolContext,
)


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AgentPermissions:
    mode: PermissionMode = PERMISSION_MODE_DEFAULT
    always_allow: frozenset[str] = field(default_factory=frozenset)
    disabled_tools: frozenset[str] = field(default_factory=frozenset)


class NormalizedPermissions(TypedDict):
    mode: PermissionMode
    always_allow: list[str]
    disabled_tools: NotRequired[list[str]]


def _normalize_tool_name_list(raw_list: object, field_name: str) -> list[str]:
    if isinstance(raw_list, list) and len(raw_list) > MAX_ALWAYS_ALLOWED_TOOLS:
        raise ValueError(
            f"agent_permissions.{field_name} supports at most {MAX_ALWAYS_ALLOWED_TOOLS} tools"
        )
    if not isinstance(raw_list, list) or any(
        not isinstance(name, str) or not name.strip() or len(name) > MAX_PERMISSION_TOOL_NAME_LENGTH
        for name in raw_list
    ):
        raise ValueError(f"agent_permissions.{field_name} must be a list of tool names")
    return sorted({name.strip() for name in raw_list})


def normalize_agent_permissions(raw: object) -> NormalizedPermissions:
    """Coerce a stored/submitted agent_permissions value into canonical shape.

    Raises ValueError on an unknown mode or a non-list tool list so API
    updates fail with 422 instead of persisting settings the gate would then
    have to guess about. Unknown extra keys are dropped.
    """
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("agent_permissions must be an object")

    mode = raw.get("mode", PERMISSION_MODE_DEFAULT)
    if not isinstance(mode, str) or mode not in VALID_PERMISSION_MODES:
        raise ValueError(f"agent_permissions.mode must be one of {sorted(VALID_PERMISSION_MODES)}")

    always_allow = _normalize_tool_name_list(raw.get("always_allow", []), "always_allow")
    disabled_tools = _normalize_tool_name_list(raw.get("disabled_tools", []), "disabled_tools")
    normalized: NormalizedPermissions = {
        "mode": cast(PermissionMode, mode),
        "always_allow": always_allow,
    }
    if disabled_tools:
        normalized["disabled_tools"] = disabled_tools
    return normalized


def load_execution_permissions(user_id: int) -> AgentPermissions:
    """A queued action must fail closed if stored grants cannot be rechecked."""
    from app.models.database.user_settings import get_user_settings

    settings = get_user_settings(user_id)
    normalized = normalize_agent_permissions(settings.agent_permissions if settings else None)
    return AgentPermissions(
        mode=normalized["mode"],
        always_allow=frozenset(normalized["always_allow"]),
        disabled_tools=frozenset(normalized.get("disabled_tools", ())),
    )


def load_agent_permissions(user_id: int) -> AgentPermissions:
    """Read the user's stored permissions, falling back to defaults on any error.

    Falling back to the default mode keeps chat working when settings are
    missing or malformed; the default posture still requires approval for
    side-effecting tools, so the failure mode is never a silent auto-approve.
    """
    try:
        return load_execution_permissions(user_id)
    except Exception:
        logger.warning(
            "Could not load agent permissions for user %s; using defaults",
            user_id,
            exc_info=True,
        )
        return AgentPermissions()


def set_tool_disabled(workspace_id: int, tool_name: str, *, disabled: bool) -> AgentPermissions:
    """Enable or disable a single tool in user settings without losing concurrent edits."""
    from sqlalchemy import Text, cast

    from app.models.database.database import SessionLocal
    from app.models.database.user_settings import UserSettings, get_or_create_user_settings

    normalized_name = _normalize_tool_name_list([tool_name], "disabled_tools")[0]
    get_or_create_user_settings(workspace_id)

    for _ in range(3):
        with SessionLocal() as session:
            row = (
                session.query(UserSettings, cast(UserSettings.agent_permissions, Text))
                .filter(UserSettings.user_id == workspace_id)
                .first()
            )
            if row is None:
                raise ValueError("Workspace settings are unavailable")
            settings, original_json = row
            current = normalize_agent_permissions(settings.agent_permissions)
            disabled_set = set(current.get("disabled_tools", []))
            if disabled:
                disabled_set.add(normalized_name)
            else:
                disabled_set.discard(normalized_name)
            if disabled_set:
                current["disabled_tools"] = sorted(disabled_set)
            else:
                current.pop("disabled_tools", None)
            updated = normalize_agent_permissions(current)
            changed = (
                session.query(UserSettings)
                .filter(
                    UserSettings.user_settings_id == settings.user_settings_id,
                    cast(UserSettings.agent_permissions, Text) == original_json,
                )
                .update({"agent_permissions": updated}, synchronize_session=False)
            )
            if changed == 1:
                session.commit()
                return AgentPermissions(
                    mode=updated["mode"],
                    always_allow=frozenset(updated["always_allow"]),
                    disabled_tools=frozenset(updated.get("disabled_tools", ())),
                )
            session.rollback()
    raise RuntimeError("Permissions changed concurrently; retry toggling the tool")


def build_tool_context(
    workspace_id: int,
    *,
    chat_id: int | None,
    run_id: str,
    permissions: AgentPermissions | None = None,
    **kwargs,
) -> ToolContext:
    """Construct a ToolContext populated with workspace permissions and disabled tools."""
    resolved = permissions if permissions is not None else load_agent_permissions(workspace_id)
    return ToolContext(
        workspace_id=workspace_id,
        chat_id=chat_id,
        run_id=run_id,
        permission_mode=resolved.mode,
        always_allow_tools=frozenset(resolved.always_allow),
        disabled_tools=frozenset(resolved.disabled_tools),
        **kwargs,
    )
