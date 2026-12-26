from threading import Event
from types import SimpleNamespace

import pytest

from agents.models.tool_calling import (
    ModelEvent,
    ModelRequestConfig,
    ModelTurn,
    ModelUsage,
    ToolCall,
)
from app.schemas.run_options import RunOptions
from app.services.agent_permissions import AgentPermissions
from app.services.chat_orchestrator import ChatOrchestrator
from app.services.goal_runtime import GoalRuntimeRegistry
from app.services.run_usage import AuxiliaryModel, RunMeter
from app.services.task_policy import TaskPolicy
from app.services.tool_intent_router import ToolIntentRouter
from app.services.tool_registry import ToolRegistry, build_default_tool_registry


class Script:
    supports_native_tool_calling = True
    supports_cancellation = True
    model_id = "test/model"

    def __init__(self, *turns):
        self.turns = iter(turns)
        self.calls = []

    def stream_model_turn(self, messages, tools, config, *, cancellation):
        assert not cancellation.is_set()
        self.calls.append((messages, tools))
        yield ModelEvent.turn_complete(next(self.turns))


def run(model, options, *, goal=False, parent_policy=None):
    receipts, writes = [], []
    goals = GoalRuntimeRegistry()
    catalog = build_default_tool_registry(goals) if goal else ToolRegistry()
    orchestrator = ChatOrchestrator(
        catalog,
        orchestration_runs=goals,
        history_writer=lambda **kw: writes.append(kw) or SimpleNamespace(chat_session_id=3),
        permissions_loader=lambda _: AgentPermissions(mode="auto_approve"),
        usage_writer=receipts.append,
        intent_router=ToolIntentRouter(),
    )
    try:
        events = list(
            orchestrator.stream(
                backend=model,
                prompt="private task",
                workspace_id=1,
                chat_id=None,
                config=ModelRequestConfig(),
                system_prompt=None,
                run_options=options,
                enable_intent_router=True,
                agentic_mode=goal,
                parent_policy=parent_policy,
            )
        )
    finally:
        catalog.shutdown()
    assert len(receipts) == 1
    assert "private task" not in repr(vars(receipts[0]))
    return receipts[0], writes, events


@pytest.mark.parametrize("identifier", ["qwen3:8b", "provider:model", "org/model-3.5:q4_K_M"])
def test_meter_retains_tagged_registry_models(identifier):
    backend = SimpleNamespace(model_id=identifier)
    assert RunMeter.start("id", 1, backend, None, None).model == identifier


@pytest.mark.parametrize(
    "unsafe",
    [
        "/home/user/model",
        "C:/local/model",
        "C:private",
        r"\\share\model",
        "~/model",
        "org/../local",
        "https://host/model",
        "file:private",
        "data:text/plain,secret",
        "org/model?key=test",
        "org/model#secret",
        "user@host",
        "model\n",
        object(),
    ],
)
def test_meter_omits_paths_urls_and_other_non_registry_values(unsafe):
    backend = SimpleNamespace(model=unsafe)
    assert RunMeter.start("id", 1, backend, None, None).model is None


def test_routing_charges_the_same_receipt_as_the_primary_turn():
    model = Script(
        ModelTurn(text='{"intent":"Action"}', usage=ModelUsage(3, 4, 8)),
        ModelTurn(text="Done", usage=ModelUsage(5, 6, 10)),
    )
    row, _, _ = run(model, RunOptions(max_turns=2))
    assert row.outcome == "completed" and row.stop_reason is None
    assert row.turns == len(model.calls) == 2
    assert (row.input_tokens, row.output_tokens, row.cost_microusd) == (8, 10, 18)


@pytest.mark.parametrize("options", [RunOptions(max_turns=1), RunOptions(profile="no_tools")])
def test_no_optional_classifier_without_scope_or_budget(options):
    model = Script(ModelTurn(text="Done", usage=ModelUsage(5, 6)))
    row, _, _ = run(model, options)
    assert row.outcome == "completed"
    assert row.turns == len(model.calls) == 1 and row.input_tokens == 5


def test_nested_task_cannot_reenable_discovery_or_classification():
    model = Script(ModelTurn(text="Done"))
    parent = TaskPolicy(lambda _: AgentPermissions(), allowed_tools=frozenset())
    row, _, _ = run(model, RunOptions(), parent_policy=parent)
    assert row.turns == 1
    assert model.calls[0][1] == []


def test_goal_remains_resumable_but_records_budget_outcome():
    model = Script(
        ModelTurn(
            tool_calls=[
                ToolCall.create(
                    "agent.plan.update", {"updates": [{"task_id": "end", "title": "Finish"}]}
                )
            ]
        )
    )
    row, writes, events = run(model, RunOptions(max_turns=1), goal=True)
    assert row.turns == 1 and row.stop_reason == "turn_limit"
    assert row.outcome == "budget_limited"
    assert writes[0]["orchestration"]["goal_status"] == "budget_limited"
    assert writes[0]["orchestration"]["max_turns"] == 1
    assert any(event.event == "final" for event in events)


def test_inspection_respects_access_and_never_runs_past_the_turn_limit():
    model = Script(ModelTurn(text="allow", usage=ModelUsage(20, 1)))
    meter = RunMeter.start("id", 1, model, None, None)
    checks = []
    wrapped = AuxiliaryModel(model, meter, 1, lambda: checks.append(True), Event())
    assert list(wrapped.stream_model_turn([], [], ModelRequestConfig()))
    with pytest.raises(RuntimeError, match="limit exceeded"):
        list(wrapped.stream_model_turn([], [], ModelRequestConfig()))
    assert len(model.calls) == 1
    assert len(checks) == 2
    row = meter.finish("failed")
    assert (row.turns, row.input_tokens, row.output_tokens) == (1, 20, 1)
    assert row.stop_reason == "turn_limit"
