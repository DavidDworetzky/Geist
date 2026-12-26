"""Mount enabled MCP servers' tools into the unified chat ToolRegistry.

Each enabled server contributes its tools as ``mcp.<server>.<tool>``
definitions with the server-provided JSON input schema. Discovery results are
cached briefly so chat turns do not hammer servers; configuration changes
invalidate the cache immediately. A failing server logs and contributes no
tools instead of breaking chat.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

from agents.models.tool_calling import ToolContext, ToolDefinition, ToolExecutionOutput
from app.models.database.mcp_server import McpServerModel, list_enabled_mcp_servers
from app.services.mcp_client import McpClientManager, McpError, McpPolicyError, McpServerConfig
from app.services.mcp_security import security_inspector
from app.services.task_policy import TaskDeniedError


logger = logging.getLogger(__name__)

_DEFAULT_CACHE_TTL_SECONDS = 60.0
_MAX_CACHED_SCOPES = 128
_MANAGED_READ_TOOLS = frozenset({"list_folders", "search_messages", "read_message"})


@dataclass(frozen=True)
class _DiscoveryScope:
    """Cache only discoveries with the same workspace, accounts and tool visibility."""

    workspace_id: int | None
    accounts: frozenset[int] | None = None
    names: frozenset[str] | None = None
    reads_only: bool = False

    @classmethod
    def from_context(cls, context: ToolContext | None) -> _DiscoveryScope:
        if context is None:
            return cls(None)
        policy = context.task_policy
        if policy is None:
            return cls(context.workspace_id)
        names = policy.allowed_tools
        if names is not None:
            names = frozenset(
                name
                for name in names
                if name.startswith("mcp.") and name not in context.disabled_tools
            )
        return cls(
            context.workspace_id,
            policy.accounts,
            names,
            policy.read_only or policy.recipients == frozenset(),
        )

    def allows_server(self, server: McpServerModel) -> bool:
        if not server.enabled or (
            self.workspace_id is not None and server.workspace_id != self.workspace_id
        ):
            return False
        if self.accounts is not None and server.mcp_server_id not in self.accounts:
            return False
        if self.reads_only and not server.managed_email:
            return False
        if self.names is None:
            return True
        prefix = f"mcp.{server.name}."
        return any(
            name.startswith(prefix)
            and len(name) > len(prefix)
            and (not self.reads_only or name[len(prefix) :] in _MANAGED_READ_TOOLS)
            for name in self.names
        )

    def allows_tool(self, tool: ToolDefinition) -> bool:
        return (self.names is None or tool.name in self.names) and (
            not self.reads_only or tool.side_effect == "read"
        )


class _McpTaskDeniedError(McpPolicyError, TaskDeniedError):
    """Report a task denial without disconnecting an otherwise healthy server."""


def config_from_model(server: McpServerModel) -> McpServerConfig:
    from app.runtime_config import PROJECT_ROOT, default_data_dir

    managed = server.managed_email
    if managed:
        managed = dict(managed)
        managed["send_ledger"] = str(
            default_data_dir()
            / "email-sends"
            / f"{managed.get('ledger_id', managed['credential_id'])}.sqlite3"
        )
    return McpServerConfig(
        server_id=server.mcp_server_id,
        name=server.name,
        transport=server.transport,
        command=sys.executable if managed else server.command,
        args=(str(PROJECT_ROOT / "app/services/email_mcp.py"),)
        if managed
        else tuple(server.args or []),
        env={} if managed else dict(server.env or {}),
        managed_email=managed,
        working_directory=str(PROJECT_ROOT) if managed else server.working_directory,
        url=server.url,
        headers=dict(server.headers or {}),
        timeout_seconds=server.timeout_seconds,
        connector_kind=server.connector_kind,
        trusted=server.trusted,
        recipient_allowlist=tuple(server.recipient_allowlist or []),
        max_writes_per_hour=server.max_writes_per_hour,
        cwd=server.cwd,
        plugin_root=server.plugin_root,
        plugin_data_dir=server.plugin_data_dir,
        oauth_workspace_id=server.workspace_id if server.oauth_configured else None,
    )


def _request_config(config: McpServerConfig, context: ToolContext | None) -> McpServerConfig:
    """Bound this operation without shortening the lifetime of a shared definition."""
    if context is None or context.task_policy is None:
        return config
    context.task_policy.check_active(context)
    deadline = context.task_policy.deadline
    if deadline is None:
        return config
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TaskDeniedError
    return replace(config, timeout_seconds=min(config.timeout_seconds, remaining))


def _source_revision(config: McpServerConfig) -> str:
    # The connection fingerprint alone omits the account id and write policy.
    payload = json.dumps(
        [
            config.fingerprint,
            config.server_id,
            config.connector_kind,
            config.trusted,
            config.recipient_allowlist,
            config.max_writes_per_hour,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _idempotency_key(
    context: ToolContext,
    config: McpServerConfig,
    tool_name: str,
    arguments: dict,
) -> str:
    payload = json.dumps(
        {
            "workspace_id": context.workspace_id,
            "run_id": context.run_id,
            "server_id": config.server_id,
            "connection": config.fingerprint,
            "tool": tool_name,
            "arguments": arguments,
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class McpToolSource:
    """ToolSource serving definitions discovered from enabled MCP servers."""

    name = "mcp"

    def __init__(
        self,
        manager: McpClientManager,
        servers_loader: Callable[[int | None], list[McpServerModel]] = list_enabled_mcp_servers,
        cache_ttl_seconds: float = _DEFAULT_CACHE_TTL_SECONDS,
    ):
        self._manager = manager
        self._servers_loader = servers_loader
        self._cache_ttl_seconds = cache_ttl_seconds
        self._lock = threading.Lock()
        self._generation = 0
        self._cached: dict[_DiscoveryScope, tuple[list[ToolDefinition], float, int]] = {}
        self._inflight: dict[tuple[_DiscoveryScope, int], threading.Event] = {}

    def invalidate(self) -> None:
        with self._lock:
            self._generation += 1
            self._cached.clear()

    def definitions(self, context: ToolContext | None = None) -> list[ToolDefinition]:
        scope = _DiscoveryScope.from_context(context)
        if scope.accounts == frozenset() or scope.names == frozenset():
            return []

        while True:
            if context and context.task_policy:
                try:
                    context.task_policy.check_active(context)
                except TaskDeniedError:
                    return []
            with self._lock:
                generation = self._generation
                cached = self._cached.get(scope)
                if cached is not None and cached[2] == generation and time.monotonic() < cached[1]:
                    return list(cached[0])
                flight_key = (scope, generation)
                flight = self._inflight.get(flight_key)
                leader = flight is None
                if leader:
                    flight = threading.Event()
                    self._inflight[flight_key] = flight
            assert flight is not None
            if leader:
                break
            flight.wait(0.1 if context and context.task_policy else None)

        cacheable = True
        try:
            definitions = self._discover_definitions(scope, context)
            if context and context.task_policy:
                context.task_policy.check_active(context)
        except TaskDeniedError:
            definitions = []
            cacheable = False
        except Exception:
            logger.exception("Could not discover MCP tool definitions")
            definitions = []
        with self._lock:
            self._inflight.pop(flight_key, None)
            if generation == self._generation and cacheable:
                if len(self._cached) >= _MAX_CACHED_SCOPES and scope not in self._cached:
                    del self._cached[next(iter(self._cached))]
                self._cached[scope] = (
                    list(definitions),
                    time.monotonic() + self._cache_ttl_seconds,
                    generation,
                )
            else:
                definitions = []
            flight.set()
        return definitions

    def _discover_definitions(
        self, scope: _DiscoveryScope, context: ToolContext | None
    ) -> list[ToolDefinition]:
        try:
            servers = [
                server
                for server in self._servers_loader(scope.workspace_id)
                if scope.allows_server(server)
            ]
        except Exception:
            logger.exception("Could not load MCP server configurations")
            return []

        def discover(server: McpServerModel) -> list[ToolDefinition]:
            # Discovery can queue behind other servers. Recheck a routine's
            # approved connection before initializing this transport.
            if context and context.task_policy and context.task_policy.check_access:
                try:
                    context.task_policy.check_access()
                except Exception as exc:
                    raise TaskDeniedError from exc
            config = config_from_model(server)
            try:
                tools = self._manager.list_tools(_request_config(config, context))
            except McpError as error:
                logger.warning("Skipping MCP server '%s': %s", server.name, error)
                return []
            server_definitions: list[ToolDefinition] = []
            for tool in tools:
                definition = self._definition(config, tool)
                if definition is not None and scope.allows_tool(definition):
                    server_definitions.append(definition)
            return server_definitions

        if not servers:
            return []
        with ThreadPoolExecutor(
            max_workers=min(4, len(servers)),
            thread_name_prefix="geist-mcp-discovery",
        ) as executor:
            discovered = executor.map(discover, servers)
            definitions = [definition for group in discovered for definition in group]
        return definitions

    def _definition(self, config: McpServerConfig, tool: dict) -> ToolDefinition | None:
        name_value = tool.get("name")
        if not isinstance(name_value, str) or not name_value:
            logger.warning("MCP server '%s' returned a tool without a name", config.name)
            return None
        tool_name: str = name_value
        schema = tool.get("inputSchema")
        if not isinstance(schema, dict):
            schema = {"type": "object", "properties": {}}
        description = tool.get("description") or tool_name

        def handler(
            context: ToolContext,
            arguments: dict,
            *,
            _config: McpServerConfig = config,
            _tool: str = tool_name,
        ) -> ToolExecutionOutput:
            def require_current_account() -> None:
                if context.task_policy is None:
                    return
                try:
                    servers = self._servers_loader(context.workspace_id)
                    if not any(
                        server.enabled
                        and server.workspace_id == context.workspace_id
                        and server.mcp_server_id == _config.server_id
                        and config_from_model(server) == _config
                        for server in servers
                    ):
                        raise TaskDeniedError
                    context.task_policy.check(context, definition, arguments)
                except Exception as exc:
                    raise _McpTaskDeniedError from exc

            def before_dispatch() -> Callable[[], None]:
                # Connection establishment may itself have queued or blocked.
                require_current_account()
                reservation_id = uuid.uuid4().hex
                error = security_inspector.write_policy.check_and_record(
                    context.workspace_id, definition, arguments, reservation_id
                )
                if error:
                    raise McpPolicyError(error)
                return lambda: security_inspector.write_policy.release(
                    context.workspace_id, _config.server_id, reservation_id
                )

            # Never open a fresh connection using stale cached credentials.
            require_current_account()
            idempotency_key = (
                _idempotency_key(context, _config, _tool, arguments)
                if definition.side_effect == "external_write"
                else None
            )
            content = self._manager.call_tool(
                _request_config(_config, context),
                _tool,
                arguments,
                cancellation=context.cancellation,
                idempotency_key=idempotency_key,
                before_dispatch=before_dispatch,
            )
            return ToolExecutionOutput(
                content=content or "(empty tool result)",
                summary=f"Called {_tool} on MCP server {_config.name}",
            )

        definition = ToolDefinition(
            name=f"mcp.{config.name}.{tool_name}",
            description=f"[MCP: {config.name}] {description}",
            arguments_schema=schema,
            handler=handler,
            side_effect="read"
            if config.managed_email and tool_name in _MANAGED_READ_TOOLS
            else "external_write",
            # MCP does not expose a trustworthy read/write classification for
            # arbitrary server tools. Fail closed and require a user decision
            # before dispatching anything discovered at runtime.
            requires_approval=True,
            allows_standing_grant=False,
            timeout_seconds=config.timeout_seconds + 5.0,
            source_adapter=f"mcp:{config.name}",
            # Email remains untrusted even after an operator promotes its
            # server. Trust promotion only affects non-email MCP servers.
            untrusted_external=(not config.trusted or config.connector_kind != "custom"),
            security_source_id=config.server_id,
            recipient_allowlist=config.recipient_allowlist,
            max_writes_per_hour=config.max_writes_per_hour,
            source_revision=_source_revision(config),
        )
        return definition


_manager: McpClientManager | None = None
_source: McpToolSource | None = None
_singleton_lock = threading.Lock()


def get_mcp_manager() -> McpClientManager:
    global _manager
    with _singleton_lock:
        if _manager is None:
            _manager = McpClientManager()
        return _manager


def get_mcp_tool_source() -> McpToolSource:
    global _source
    manager = get_mcp_manager()
    with _singleton_lock:
        if _source is None:
            _source = McpToolSource(manager)
        return _source
