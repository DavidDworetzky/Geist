# Default Sandbox Execution and Tools Catalogue Toggles

## Existing Implementation

- `app/services/execution/factory.py` leaves `GEIST_EXEC_BACKEND` disabled when unset. Container execution (`docker` / `podman`) already isolates each chat in a read-only, capability-dropped, network-free container with a 256 MB `/workspace` tmpfs.
- `app/services/agent_permissions.py` persists `{"mode", "always_allow"}` in `user_settings.agent_permissions`, and `app/services/tool_approvals.py` uses optimistic CAS updates on that column.
- `GET /agent/tools` and `client/geist/src/Tools.tsx` expose the built-in tool catalogue read-only, with no way for operators to disable individual built-in tools.

## Changes Needed

1. **Auto-detected container sandbox with host fallback (`app/services/execution/factory.py`, `app/services/execution/docker.py`, `app/services/coding_workspace.py`, `app/services/tool_registry.py`)**
   - Default `GEIST_EXEC_BACKEND` (unset or `auto`) to the hardened container sandbox whenever a Docker/Podman runtime is installed and its daemon responds.
   - When no container runtime is installed or its daemon is not responding, fall back to `LocalExecutionEnvironment` on the host (with per-call approval, env scrubbing, and hardline checks) rather than failing closed or erroring.
   - Check explicit disable (`off`/`none`/`disabled`/`false`/`0`) before `configured_workspace_root()` so invalid/stale workspace env vars do not break `GEIST_EXEC_BACKEND=off`.
   - Register `terminal.run` whenever an execution environment and workspace exist (while keeping host `workspace.*` file tools gated behind explicit `GEIST_WORKSPACE_ROOT`).

2. **Durable per-tool toggles (`agents/models/tool_calling.py`, `app/services/agent_permissions.py`, `app/models/user_settings.py`, `app/services/user_settings_service.py`, `app/services/tool_registry.py`, `app/services/chat_orchestrator.py`)**
   - Append `disabled_tools: frozenset[str] = frozenset()` at the end of `ToolContext` and add `build_tool_context` so execution entrypoints consistently populate permissions and `disabled_tools`.
   - Persist `disabled_tools` in `user_settings.agent_permissions` only when non-empty (preserving backward-compatible canonical shape when empty) via optimistic CAS `set_tool_disabled`.
   - Keep `disabled_tools` read-only on `PUT /api/v1/user-settings/`: `AgentPermissionsUpdate` omits `disabled_tools`, and `user_settings_service.update_user_settings` preserves stored `disabled_tools` so saving Settings never silently re-enables disabled tools.
   - Enforce `disabled_tools` in `ToolRegistry.definitions_for_context` and `ToolRegistry.execute` (`error="tool_disabled"`), excluding `approval_exempt` internal tools.

3. **Catalogue API and UI (`app/main.py`, `app/models/completion.py`, `client/geist/src/Tools.tsx`, `client/geist/src/Hooks/useUserSettings.tsx`)**
   - Expose `available` and `user_disabled` on `GET /agent/tools` and add `PUT /agent/tools/{tool_name}` gated by `OperatorCapability.TOOLS_MANAGE` and visible-catalogue validation.
   - Add `role="switch"` toggles and `Disabled` status badges in `Tools.tsx`, refreshing `UserSettingsContext` when mounted.
