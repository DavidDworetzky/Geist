import json
from types import SimpleNamespace

import pytest

from agents.models.tool_calling import (
    ModelEvent,
    ModelRequestConfig,
    ModelTurn,
    ToolCall,
    ToolContext,
    ToolDefinition,
    ToolExecutionOutput,
)
from app.services.agent_permissions import AgentPermissions
from app.services.chat_orchestrator import ChatOrchestrator
from app.services.task_policy import TaskPolicy
from app.services.tool_discovery import SCHEMA, SEARCH, DeferredCatalog
from app.services.tool_registry import ToolRegistry


class Catalog:
    name = "fixture"

    def __init__(self):
        self.calls = []
        self.revision = "v1"
        self.removed = set()

    def invoke(self, context, arguments):
        self.calls.append(arguments)
        return ToolExecutionOutput(content="Verified in the current catalog")

    def definitions(self, context):
        return [
            ToolDefinition(
                name=f"fixture.item_{index}",
                description=f"Search archive {index} for verified results",
                handler=self.invoke,
                arguments_schema={
                    "type": "object",
                    "properties": {"topic": {"type": "string"}},
                    "additionalProperties": False,
                },
                source_revision=self.revision,
                side_effect="filesystem_write" if index == 99 else "read",
            )
            for index in range(100)
            if index not in self.removed
        ]


@pytest.fixture
def catalog():
    source = Catalog()
    registry = ToolRegistry()
    registry.add_source(source)
    registry.register(
        ToolDefinition(
            name="documents.search", description="Core", handler=source.invoke, arguments_schema={}
        )
    )
    try:
        yield source, registry
    finally:
        registry.shutdown()


def test_catalog_is_bounded_and_limited_to_approved_snapshots(catalog):
    source, registry = catalog
    disabled = {"fixture.item_0"}

    def permissions(_):
        return AgentPermissions(disabled_tools=frozenset(disabled))

    context = ToolContext(
        1,
        None,
        "test",
        disabled_tools=frozenset(disabled),
        task_policy=TaskPolicy(permissions, read_only=True),
    )
    eager = registry.definitions_for_context(context)
    assert DeferredCatalog.create(eager[:8], registry, context) is None
    discovery = DeferredCatalog.create(eager, registry, context)
    first = discovery.offered(include_history=True)
    assert [t.name for t in first] == ["documents.search", SEARCH, SCHEMA]

    def serialized(tools):
        return json.dumps([t.to_openai() for t in tools])

    assert len(serialized(first)) < len(serialized(eager)) / 10

    def lookup(name):
        return discovery.lookup(ToolCall.create(SCHEMA, {"name": name}))

    disabled.clear()
    disabled.add("fixture.item_1")
    for index in (0, 1, 99):
        assert lookup(f"fixture.item_{index}").error == "tool_unavailable"
    result = discovery.lookup(ToolCall.create(SEARCH, {"query": "*"}))
    page = json.loads(result.content)
    assert page["next_offset"] == 8
    assert len(page["matches"]) == 8
    assert "fixture.item_0" not in result.content
    assert (
        discovery.lookup(ToolCall.create(SCHEMA, {"name": "fixture.item_2", "call": {}})).error
        == "invalid_arguments"
    )
    for index in range(2, 9):
        assert lookup(f"fixture.item_{index}").succeeded
    assert len(discovery.offered(include_history=True)) == len(first) + 4
    disabled.update({SEARCH, SCHEMA})
    assert discovery.resolve(SEARCH) is None and discovery.resolve(SCHEMA) is None
    assert discovery.lookup(ToolCall.create(SEARCH, {"query": "*"})).error == "tool_unavailable"
    assert lookup("fixture.item_2").error == "tool_unavailable"
    assert not {SEARCH, SCHEMA} & {t.name for t in discovery.offered(include_history=True)}
    disabled.difference_update({SEARCH, SCHEMA})
    assert not source.calls
    source.removed.add(8)
    assert discovery.resolve("fixture.item_8") is None
    source.revision = "v2"
    assert not lookup("fixture.item_7").succeeded
    assert discovery.resolve("fixture.item_7") is None
    assert not source.calls


@pytest.mark.parametrize("change", [None, "remove", "replace", "disable"])
def test_search_schema_and_dispatch_only_while_live(catalog, change):
    source, registry = catalog
    name = "fixture.item_42"
    disabled = set()
    offered = []

    class Backend:
        supports_native_tool_calling = True

        def stream_model_turn(self, messages, tools, config, cancellation=None):
            offered.append({t.name for t in tools})
            if len(offered) == 1:
                call = ToolCall.create(SEARCH, {"query": "archive 42"})
            elif len(offered) == 2:
                assert name in messages[-1].content
                call = ToolCall.create(SCHEMA, {"name": name})
            elif len(offered) == 3:
                assert "topic" in messages[-1].content
                if change == "remove":
                    registry.remove_source(source.name)
                if change == "replace":
                    source.revision = "other"
                if change == "disable":
                    disabled.add(name)
                call = ToolCall.create(name, {"topic": "local"})
            else:
                assert ("Verified" in messages[-1].content) == (change is None)
                yield ModelEvent.text_delta("Finished")
                yield ModelEvent.turn_complete(ModelTurn(text="Finished"))
                return
            yield ModelEvent.turn_complete(ModelTurn(tool_calls=[call]))

    service = ChatOrchestrator(
        registry,
        history_writer=lambda **_: SimpleNamespace(chat_session_id=1),
        permissions_loader=lambda _: AgentPermissions(disabled_tools=frozenset(disabled)),
    )
    events = list(
        service.stream(
            backend=Backend(),
            prompt="Find the record",
            workspace_id=1,
            chat_id=None,
            config=ModelRequestConfig(),
            system_prompt=None,
        )
    )
    assert not [event for event in events if event.event == "error"]
    assert len(offered) == 4
    assert name not in offered[0] | offered[1] and name in offered[2]
    assert source.calls == ([{"topic": "local"}] if change is None else [])
