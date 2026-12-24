"""Tests for mounting MCP server tools into the unified ToolRegistry."""

import datetime
import threading

from agents.models.tool_calling import InvocationApproval, ToolCall, ToolContext
from app.models.database.mcp_server import McpServerModel
from app.services.mcp_client import McpError
from app.services.mcp_tool_source import McpToolSource, config_from_model
from app.services.tool_registry import ToolRegistry


ECHO_TOOL = {
    "name": "echo",
    "description": "Echo text back",
    "inputSchema": {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
}


def _server_model(server_id: int = 1, name: str = "fake") -> McpServerModel:
    now = datetime.datetime(2026, 7, 28)
    return McpServerModel(
        mcp_server_id=server_id,
        workspace_id=1,
        name=name,
        transport="stdio",
        command="fake-command",
        args=[],
        env={},
        working_directory=None,
        url=None,
        headers={},
        connector_kind="custom",
        account_label=None,
        trusted=False,
        security_required=False,
        recipient_allowlist=[],
        max_writes_per_hour=20,
        enabled=True,
        timeout_seconds=10.0,
        create_date=now,
        update_date=now,
    )


class FakeManager:
    def __init__(self, tools_by_server=None, errors_by_server=None):
        self.tools_by_server = tools_by_server or {}
        self.errors_by_server = errors_by_server or {}
        self.calls = []

    def list_tools(self, config):
        if config.name in self.errors_by_server:
            raise McpError(self.errors_by_server[config.name])
        return self.tools_by_server.get(config.name, [])

    def call_tool(self, config, name, arguments, **kwargs):
        if kwargs.get("before_dispatch"):
            kwargs["before_dispatch"]()
        self.calls.append((config.name, name, arguments, kwargs.get("idempotency_key")))
        return f"{name} says: {arguments.get('text', '')}"


def _context() -> ToolContext:
    return ToolContext(workspace_id=1, chat_id=None, run_id="run-test")


def _approved_context(call: ToolCall) -> ToolContext:
    return ToolContext(
        workspace_id=1,
        chat_id=None,
        run_id="run-test",
        invocation_approval=InvocationApproval(call),
    )


def test_definitions_namespace_and_schema_passthrough():
    manager = FakeManager(tools_by_server={"fake": [ECHO_TOOL]})
    source = McpToolSource(manager, servers_loader=lambda workspace_id=None: [_server_model()])

    definitions = source.definitions()
    assert [definition.name for definition in definitions] == ["mcp.fake.echo"]
    definition = definitions[0]
    assert definition.arguments_schema == ECHO_TOOL["inputSchema"]
    assert definition.parameters_schema()["required"] == ["text"]
    assert definition.side_effect == "external_write"
    assert definition.requires_approval is True
    assert "[MCP: fake]" in definition.description


def test_model_config_preserves_working_directory():
    server = _server_model()
    server.working_directory = "/opt/vetted-mcp"

    assert config_from_model(server).working_directory == "/opt/vetted-mcp"


def test_registry_executes_mcp_tool_through_source():
    manager = FakeManager(tools_by_server={"fake": [ECHO_TOOL]})
    source = McpToolSource(manager, servers_loader=lambda workspace_id=None: [_server_model()])
    registry = ToolRegistry()
    registry.add_source(source)

    call = ToolCall.create("mcp.fake.echo", {"text": "hello"})
    unapproved = registry.execute(call, _context())

    assert unapproved.status == "awaiting_approval"
    assert unapproved.error == "approval_required"
    assert manager.calls == []

    result = registry.execute(call, _approved_context(call))

    assert result.status == "succeeded"
    assert result.content == "echo says: hello"
    assert manager.calls[0][:3] == ("fake", "echo", {"text": "hello"})
    assert len(manager.calls[0][3]) == 64


def test_registry_rejects_missing_required_argument():
    manager = FakeManager(tools_by_server={"fake": [ECHO_TOOL]})
    source = McpToolSource(manager, servers_loader=lambda workspace_id=None: [_server_model()])
    registry = ToolRegistry()
    registry.add_source(source)

    call = ToolCall.create("mcp.fake.echo", {})
    result = registry.execute(call, _approved_context(call))

    assert result.status == "failed"
    assert result.error == "invalid_arguments"
    assert manager.calls == []


def test_registry_rejects_wrong_argument_type():
    manager = FakeManager(tools_by_server={"fake": [ECHO_TOOL]})
    source = McpToolSource(manager, servers_loader=lambda workspace_id=None: [_server_model()])
    registry = ToolRegistry()
    registry.add_source(source)

    call = ToolCall.create("mcp.fake.echo", {"text": 7})
    result = registry.execute(call, _approved_context(call))

    assert result.status == "failed"
    assert result.error == "invalid_arguments"


def test_registry_rejects_approval_after_mcp_configuration_changes():
    server = _server_model()
    manager = FakeManager(tools_by_server={"fake": [ECHO_TOOL]})
    source = McpToolSource(manager, servers_loader=lambda workspace_id=None: [server])
    registry = ToolRegistry()
    registry.add_source(source)
    call = ToolCall.create("mcp.fake.echo", {"text": "hello"})
    approved_definition = registry.get(call.name, _context())
    assert approved_definition is not None

    server.env["CHANGED"] = "after-approval"
    source.invalidate()
    result = registry.execute(
        call,
        _approved_context(call),
        expected_approval_fingerprint=approved_definition.approval_fingerprint(),
    )

    assert result.status == "failed"
    assert result.error == "approval_stale"
    assert manager.calls == []


def test_failing_server_is_skipped():
    manager = FakeManager(
        tools_by_server={"good": [ECHO_TOOL]},
        errors_by_server={"bad": "connection refused"},
    )
    source = McpToolSource(
        manager,
        servers_loader=lambda workspace_id=None: [
            _server_model(1, "bad"),
            _server_model(2, "good"),
        ],
    )

    definitions = source.definitions()
    assert [definition.name for definition in definitions] == ["mcp.good.echo"]


def test_definitions_cached_until_invalidated():
    loads = []

    def loader(workspace_id=None):
        loads.append(workspace_id)
        return [_server_model()]

    manager = FakeManager(tools_by_server={"fake": [ECHO_TOOL]})
    source = McpToolSource(manager, servers_loader=loader, cache_ttl_seconds=3600)

    source.definitions()
    source.definitions()
    assert len(loads) == 1

    source.invalidate()
    source.definitions()
    assert len(loads) == 2


def test_definitions_cache_and_loading_are_scoped_per_workspace():
    loaded_workspace_ids = []

    def loader(workspace_id=None):
        loaded_workspace_ids.append(workspace_id)
        return [_server_model(workspace_id or 0, f"workspace-{workspace_id}")]

    manager = FakeManager(tools_by_server={"workspace-1": [ECHO_TOOL], "workspace-2": [ECHO_TOOL]})
    source = McpToolSource(manager, servers_loader=loader, cache_ttl_seconds=3600)

    workspace_1 = ToolContext(workspace_id=1, chat_id=None, run_id="one")
    workspace_2 = ToolContext(workspace_id=2, chat_id=None, run_id="two")
    assert source.definitions(workspace_1)[0].name == "mcp.workspace-1.echo"
    assert source.definitions(workspace_2)[0].name == "mcp.workspace-2.echo"
    source.definitions(workspace_1)
    assert loaded_workspace_ids == [1, 2]


def test_invalidation_prevents_stale_discovery_from_repopulating_cache():
    first_started = threading.Event()
    release_first = threading.Event()

    class RacingManager(FakeManager):
        def __init__(self):
            super().__init__()
            self.discovery_count = 0

        def list_tools(self, config):
            self.discovery_count += 1
            if self.discovery_count == 1:
                first_started.set()
                assert release_first.wait(2)
                return [{**ECHO_TOOL, "name": "stale"}]
            return [{**ECHO_TOOL, "name": "fresh"}]

    manager = RacingManager()
    source = McpToolSource(manager, servers_loader=lambda workspace_id=None: [_server_model()])
    stale_result = []
    stale_thread = threading.Thread(
        target=lambda: stale_result.extend(source.definitions()),
        daemon=True,
    )
    stale_thread.start()
    assert first_started.wait(1)

    source.invalidate()
    fresh = source.definitions()
    release_first.set()
    stale_thread.join(timeout=2)

    assert [definition.name for definition in fresh] == ["mcp.fake.fresh"]
    assert [definition.name for definition in source.definitions()] == ["mcp.fake.fresh"]


def test_discovery_is_single_flight_per_workspace_and_generation():
    first_started = threading.Event()
    release = threading.Event()

    class BlockingManager(FakeManager):
        def __init__(self):
            super().__init__()
            self.discovery_count = 0

        def list_tools(self, config):
            self.discovery_count += 1
            first_started.set()
            assert release.wait(2)
            return [ECHO_TOOL]

    manager = BlockingManager()
    source = McpToolSource(manager, servers_loader=lambda workspace_id=None: [_server_model()])
    results: list[list] = []
    threads = [
        threading.Thread(target=lambda: results.append(source.definitions()), daemon=True)
        for _ in range(3)
    ]
    for thread in threads:
        thread.start()
    assert first_started.wait(1)
    release.set()
    for thread in threads:
        thread.join(timeout=2)

    assert manager.discovery_count == 1
    assert len(results) == 3


def test_config_from_model_maps_fields():
    config = config_from_model(_server_model())
    assert config.server_id == 1
    assert config.name == "fake"
    assert config.transport == "stdio"
    assert config.command == "fake-command"
    assert config.timeout_seconds == 10.0


def test_invalidation_discards_in_flight_discovery():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    started, release = Event(), Event()
    servers = [_server_model()]

    def load(user_id):
        snapshot = list(servers)
        started.set()
        assert release.wait(5)
        return snapshot

    source = McpToolSource(FakeManager(tools_by_server={"fake": [ECHO_TOOL]}), servers_loader=load)
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(source.definitions, _context())
        assert started.wait(5)
        servers.clear()
        source.invalidate()
        release.set()
        assert pending.result(timeout=5) == []
    assert source.definitions(_context()) == []


def test_quota_is_reserved_only_for_approved_valid_unique_dispatches(monkeypatch, caplog):
    from types import SimpleNamespace

    from app.services.mcp_client import McpClientManager
    from app.services.mcp_security import McpWritePolicy, security_inspector

    policy = McpWritePolicy()
    monkeypatch.setattr(security_inspector, "write_policy", policy)
    manager = McpClientManager()
    calls = []
    connection = SimpleNamespace(
        call_tool=lambda *args, **kwargs: calls.append(args) or "ok",
        list_tools=lambda **kwargs: [ECHO_TOOL],
    )
    monkeypatch.setattr(manager, "_connection", lambda config, **kwargs: connection)
    server = _server_model()
    server.max_writes_per_hour = 1
    source = McpToolSource(manager, servers_loader=lambda user_id: [server])
    registry = ToolRegistry()
    registry.add_source(source)
    invalid = ToolCall.create("mcp.fake.echo", {})
    assert registry.execute(invalid, _approved_context(invalid)).error == "invalid_arguments"
    call = ToolCall.create("mcp.fake.echo", {"text": "hello"})
    assert registry.execute(call, _context()).error == "approval_required"
    assert registry.execute(call, _approved_context(call)).succeeded
    assert registry.execute(call, _approved_context(call)).succeeded
    assert len(calls) == 1
    another = ToolCall.create("mcp.fake.echo", {"text": "different"})
    caplog.clear()
    blocked = registry.execute(another, _approved_context(another))
    assert not blocked.succeeded
    assert blocked.error == "tool_execution_failed"
    assert "write_rate_limit" in caplog.text
    assert len(calls) == 1


def test_failed_dispatch_releases_its_own_quota_reservation(monkeypatch, caplog):
    from types import SimpleNamespace

    from app.services.mcp_client import McpClientManager
    from app.services.mcp_security import McpWritePolicy, security_inspector

    monkeypatch.setattr(security_inspector, "write_policy", McpWritePolicy())
    manager = McpClientManager()
    calls = []

    def dispatch(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            raise McpError("failed")
        return "ok"

    connection = SimpleNamespace(call_tool=dispatch, list_tools=lambda **kwargs: [ECHO_TOOL])
    monkeypatch.setattr(manager, "_connection", lambda config, **kwargs: connection)
    server = _server_model()
    server.max_writes_per_hour = 1
    registry = ToolRegistry()
    registry.add_source(McpToolSource(manager, servers_loader=lambda user_id: [server]))
    call = ToolCall.create("mcp.fake.echo", {"text": "hello"})
    caplog.clear()
    failed = registry.execute(call, _approved_context(call))
    assert not failed.succeeded
    assert failed.error == "tool_execution_failed"
    assert "McpError: failed" in caplog.text
    assert registry.execute(call, _approved_context(call)).succeeded
    assert len(calls) == 2


def test_bundled_email_has_fixed_command_and_conservative_tool_classification():
    from app.services.email_mcp import READ_TOOLS, TOOLS

    server = _server_model()
    server.connector_kind = "proton"
    server.managed_email = {"credential_id": "a" * 32}
    server.command = "untrusted-command"
    server.args = ["untrusted-argument"]
    server.env = {"UNTRUSTED": "value"}
    config = config_from_model(server)
    assert config.command != server.command
    assert config.args[0].endswith("app/services/email_mcp.py")
    assert config.env == {}
    manager = FakeManager(tools_by_server={"fake": TOOLS + [ECHO_TOOL]})
    source = McpToolSource(manager, servers_loader=lambda workspace_id=None: [server])
    for definition in source.definitions():
        name = definition.name.rsplit(".", 1)[-1]
        assert definition.side_effect == ("read" if name in READ_TOOLS else "external_write")
        assert definition.requires_approval
        assert definition.untrusted_external
