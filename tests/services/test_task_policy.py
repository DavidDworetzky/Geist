import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from agents.models.tool_calling import (
    ModelEvent,
    ModelRequestConfig,
    ModelTurn,
    ModelUsage,
    ToolCall,
    ToolContext,
    ToolDefinition,
    ToolExecutionOutput,
)
from app.schemas.run_options import RunOptions
from app.services.agent_permissions import AgentPermissions
from app.services.chat_orchestrator import ChatOrchestrator
from app.services.task_policy import TaskDeniedError, TaskPolicy
from app.services.tool_registry import ToolRegistry


def definition(name, performed, **kwargs):
    def perform(context, arguments):
        performed.append((name, arguments))
        return ToolExecutionOutput(content="ok")

    return ToolDefinition(
        name=name, description=name, handler=perform, arguments_schema={"type": "object"}, **kwargs
    )


def test_child_intersection_at_discovery_and_dispatch():
    actions = []
    registry = ToolRegistry()
    read = definition("look", actions, approval_exempt=True)
    write = definition("deliver", actions, side_effect="external_write", security_source_id=42)
    registry.register(read)
    registry.register(write)
    parent = TaskPolicy(lambda _: AgentPermissions()).restrict(
        RunOptions(
            allowed_accounts=[42],
            allowed_tools=["deliver"],
            allowed_recipients=["allowed@example.test"],
        )
    )
    child = parent.restrict(
        RunOptions(
            allowed_accounts=[42, 43],
            allowed_tools=["deliver", "look"],
            allowed_recipients=["other@example.test", "allowed@example.test"],
        )
    )
    assert not child.offers(replace(write, security_source_id=43))
    assert not child.restrict(RunOptions(profile="read_only")).offers(write)
    context = ToolContext(workspace_id=1, chat_id=None, run_id="x", task_policy=child)
    try:
        assert [t.name for t in registry.definitions_for_context(context)] == ["deliver"]
        assert registry.execute(ToolCall.create("look"), context).error == "task_denied"
        for dest in ({"to": "other@example.test"}, {}, {"cc": {"address": "other@example.test"}}):
            assert (
                registry.execute(ToolCall.create("deliver", dest), context).error == "task_denied"
            )
        assert not actions
        assert registry.execute(
            ToolCall.create("deliver", {"to": "allowed@example.test"}), context
        ).succeeded
        assert len(actions) == 1
    finally:
        registry.shutdown()


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (RunOptions(profile="no_tools"), []),
        (RunOptions(allowed_tools=[]), []),
        (RunOptions(allowed_tools=["look"]), ["look"]),
        (RunOptions(allowed_tools=["look", "disabled"]), ["look"]),
    ],
)
def test_static_scopes_never_probe_sources(options, expected):
    probes = []
    registry = ToolRegistry()
    registry.register(definition("look", []))
    registry.add_source(
        SimpleNamespace(name="dynamic", definitions=lambda ctx: probes.append(ctx) or [])
    )
    context = ToolContext(
        workspace_id=1,
        chat_id=None,
        run_id="scoped",
        disabled_tools=frozenset({"disabled"}),
        task_policy=TaskPolicy(lambda _: AgentPermissions()).restrict(options),
    )
    try:
        assert [tool.name for tool in registry.definitions_for_context(context)] == expected
        assert registry.get("mcp.other.send", context) is None
        assert registry.execute(ToolCall.create("mcp.other.send"), context).error == "task_denied"
        assert probes == []
    finally:
        registry.shutdown()


@pytest.mark.parametrize("revoked", ["parent", "child"])
def test_child_keeps_both_live_access_checks_and_unattended_restrictions(revoked):
    calls = []
    blocked = set()

    def check(scope):
        calls.append(scope)
        if scope in blocked:
            raise PermissionError

    parent = TaskPolicy(
        lambda _: AgentPermissions(mode="auto_approve"),
        check_access=lambda: check("parent"),
        unattended=True,
    ).restrict(RunOptions(allowed_tools=["look", "send"], timeout_seconds=20))
    child = parent.for_child(unattended=False, check_access=lambda: check("child")).restrict(
        RunOptions(allowed_tools=["look", "send", "extra"], timeout_seconds=120)
    )
    assert child.unattended and child.deadline == parent.deadline
    assert child.allowed_tools == frozenset({"look", "send"})
    assert (
        TaskPolicy(parent.permission_loader)
        .for_child(unattended=True, check_access=None)
        .unattended
    )
    context = ToolContext(
        workspace_id=1,
        chat_id=None,
        run_id="child",
        permission_mode="auto_approve",
        task_policy=child,
    )
    child.check(context, definition("look", []), {})
    assert calls == ["parent", "child"]
    with pytest.raises(TaskDeniedError):
        child.check(context, definition("send", [], requires_approval=True), {})
    blocked.add(revoked)
    with pytest.raises(TaskDeniedError):
        child.check(context, definition("look", []), {})


def test_recipient_scope_rejects_unknown_destinations_before_prompting():
    policy = TaskPolicy(lambda _: AgentPermissions()).restrict(
        RunOptions(allowed_recipients=["allowed@example.test", "<unknown recipient>"])
    )
    write = definition("send", [], side_effect="external_write", requires_approval=True)
    assert policy.allows_arguments(write, {"to": "ALLOWED@example.test"})
    assert not policy.allows_arguments(write, {"to": "allowed@example.test", "bcc": {"bad": "to"}})
    assert not policy.restrict(RunOptions(allowed_recipients=[])).offers(write)
    registry = ToolRegistry()
    registry.register(write)
    context = ToolContext(workspace_id=1, chat_id=None, run_id="r", task_policy=policy)
    try:
        assert (
            registry.execute(ToolCall.create("send", {"to": None}), context).error == "task_denied"
        )
    finally:
        registry.shutdown()


def test_cancellation_during_permission_lookup_prevents_handler_dispatch():
    cancelled = threading.Event()
    actions = []

    def permissions(_):
        cancelled.set()
        return AgentPermissions()

    registry = ToolRegistry()
    registry.register(definition("look", actions))
    context = ToolContext(
        workspace_id=1,
        chat_id=None,
        run_id="r",
        cancellation=cancelled,
        task_policy=TaskPolicy(permissions),
    )
    try:
        assert registry.execute(ToolCall.create("look"), context).error == "task_denied"
        assert actions == []
    finally:
        registry.shutdown()


def test_mutable_source_cannot_change_or_disable_a_queued_action():
    actions = []
    registry = ToolRegistry()
    original = definition("dynamic", actions)
    current = original

    def revoke():
        nonlocal current
        current = replace(original, enabled_by_default=False)

    registry.add_source(SimpleNamespace(name="source", definitions=lambda _: [current]))
    policy = TaskPolicy(lambda _: AgentPermissions(), check_access=revoke)
    context = ToolContext(workspace_id=1, chat_id=None, run_id="x", task_policy=policy)
    try:
        assert registry.execute(ToolCall.create("dynamic"), context).error == "task_denied"
        assert actions == []
    finally:
        registry.shutdown()


def test_queued_handler_checks_revocation_after_wait(monkeypatch):
    registry = ToolRegistry(max_concurrent_executions=1)
    actions = []
    registry.register(definition("look", actions))
    current = AgentPermissions()
    policy = TaskPolicy(lambda _: current)
    context = ToolContext(workspace_id=1, chat_id=None, run_id="x", task_policy=policy)
    release = threading.Event()
    queued = threading.Event()
    registry._executor.submit(release.wait, 5)
    submit = registry._executor.submit

    def observe(*args, **kwargs):
        future = submit(*args, **kwargs)
        queued.set()
        return future

    monkeypatch.setattr(registry._executor, "submit", observe)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            job = pool.submit(registry.execute, ToolCall.create("look"), context)
            assert queued.wait(2)
            current = AgentPermissions(disabled_tools=frozenset({"look"}))
            release.set()
            assert job.result(3).error == "task_denied"
            assert actions == []
    finally:
        release.set()
        registry.shutdown()


@pytest.mark.parametrize(
    "payload",
    [
        {"profile": "elevated"},
        {"max_tool_calls": -1},
        {"max_turns": 0},
        {"timeout_seconds": False},
        {"allow_all": True},
    ],
)
def test_invalid_limit(payload):
    with pytest.raises(ValidationError):
        RunOptions.model_validate(payload)


class DemoModel:
    model_id = "fixture/model"
    supports_native_tool_calling = True
    supports_cancellation = True

    def __init__(self, wait=False):
        self.messages = []
        self.wait = wait

    def stream_model_turn(self, messages, tools, config, *, cancellation):
        self.messages.append((messages, tools))
        if self.wait:
            assert cancellation.wait(3)
            return
        first = len(self.messages) == 1
        yield ModelEvent.turn_complete(
            ModelTurn(
                text="" if first else "complete",
                tool_calls=[ToolCall.create("look")] if first else [],
                usage=ModelUsage(9, 4, 123) if first else ModelUsage(6, 3, None),
            )
        )


def execute(options, *, wait=False, gated=False):
    rows, actions, histories = [], [], []
    registry = ToolRegistry()
    registry.register(definition("look", actions, requires_approval=gated))
    runner = ChatOrchestrator(
        registry,
        permissions_loader=lambda _: AgentPermissions(mode="auto_approve"),
        history_writer=lambda **record: histories.append(record)
        or SimpleNamespace(chat_session_id=7),
        usage_writer=rows.append,
    )
    model = DemoModel(wait)
    try:
        events = list(
            runner.stream(
                backend=model,
                prompt="visible question",
                workspace_id=1,
                chat_id=None,
                config=ModelRequestConfig(),
                system_prompt=None,
                run_options=options,
                routine_id=4,
                occurrence_id=2,
                interactive=False,
                task_context=lambda: "ephemeral recipe",
            )
        )
    finally:
        registry.shutdown()
    assert len(rows) == 1
    assert "ephemeral recipe" not in repr(histories)
    assert "ephemeral recipe" in repr(model.messages[0][0])
    return rows[0], actions, events, model


def test_run_cost_missing_if_a_turn_is_unpriced():
    row, actions, _, _ = execute(RunOptions())
    assert row.cost_microusd is None
    assert (row.input_tokens, row.output_tokens, row.turns, row.tools) == (15, 7, 2, 1)
    assert row.outcome == "completed"
    assert row.occurrence_id == 2 and row.routine_id == 4 and row.model == "fixture/model"
    assert len(actions) == 1
    assert "visible question" not in repr(vars(row))


def test_unattended_does_not_approve_even_in_auto_mode():
    _, actions, _, model = execute(RunOptions(), gated=True)
    assert actions == []
    assert "unattended" in repr(model.messages[-1][0])


def test_no_tools_disables_discovery_and_calls():
    row, actions, _, model = execute(RunOptions(profile="no_tools"))
    assert not actions
    assert all(not tools for _, tools in model.messages)
    assert row.tools == 0


@pytest.mark.parametrize(
    ("options", "reason", "count"),
    [(RunOptions(max_turns=1), "turn_limit", 1), (RunOptions(max_tool_calls=0), "tool_limit", 0)],
)
def test_caps_stop_before_more_work(options, reason, count):
    row, actions, events, model = execute(options)
    assert row.stop_reason == reason
    assert row.outcome == "failed"
    assert len(model.messages) == 1
    assert len(actions) == count
    assert any(e.event == "error" and "limit" in e.payload["message"] for e in events)


def test_time_limit_cancels_generation_and_gives_a_reason():
    row, _, events, _ = execute(RunOptions(timeout_seconds=1), wait=True)
    assert row.stop_reason == "time_limit" and row.outcome == "cancelled"
    assert events[-1].event == "cancelled" and events[-1].payload["code"] == "time_limit"


def test_provider_usage_is_bounded_and_ignores_untrusted_extras():
    assert ModelUsage.from_provider(
        {"prompt_tokens": 12, "completion_tokens": 3, "cost": 0.0003}, reported_usd=True
    ) == ModelUsage(12, 3, 300)
    assert ModelUsage.from_provider(
        {"input_tokens": 12, "output_tokens": 0, "cost": 0.11}
    ) == ModelUsage(12, 0, None)
    assert (
        ModelUsage.from_provider(
            {"input_tokens": True, "output_tokens": -1, "cost": float("nan")}, reported_usd=True
        )
        == ModelUsage()
    )
