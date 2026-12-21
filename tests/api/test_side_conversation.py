import json
from unittest.mock import Mock

import httpx
import pytest

from agents.agent_type import AgentType
from agents.model_load_errors import ModelMemoryError
from agents.models.tool_calling import ModelEvent, ModelTurn, ToolCall
from app import main
from app.models.completion import SideConversationParams
from app.models.database.chat_session import ChatSession
from app.models.user_settings import UserSettingsBase, UserSettingsUpdate
from app.services.chat_orchestrator import RunControlRegistry


@pytest.fixture
def controls(monkeypatch):
    registry = RunControlRegistry(max_concurrent_runs=2)
    monkeypatch.setattr(main, "run_controls", registry)
    return registry


def test_side_conversation_is_text_only_and_independent(workspace_client, monkeypatch, controls):
    parent = controls.start("parent", workspace_id=1, chat_id=42)
    orchestrator = Mock()
    monkeypatch.setattr(main, "chat_orchestrator", orchestrator)
    memory = Mock()
    monkeypatch.setattr(main, "build_memory_context", memory)

    def generate(messages, tools, config):
        assert tools == []
        assert config.max_tokens > 0
        assert messages[0].role == "system"
        assert [(m.role, m.content) for m in messages[1:]] == [
            ("user", "Plan the menu"),
            ("assistant", "Soup"),
            ("user", "Which kind?"),
            ("assistant", "Pea"),
            ("user", "Earlier unanswered question: Simmer?\n\nHow long?"),
        ]
        yield ModelEvent.text_delta("One")
        yield ModelEvent.turn_complete(ModelTurn(text="One hour"))

    agent = Mock(stream_model_turn=generate)
    factory = Mock(return_value=agent)
    monkeypatch.setattr(main, "get_active_agent", factory)
    response = workspace_client.post(
        "/agent/side_conversation",
        json={
            "context": [
                {"user": "  ", "ai": "orphan reply"},
                {"user": "Plan the menu", "ai": "Soup"},
                {"user": "Which kind?", "ai": "Pea"},
                {"user": "Simmer?", "ai": " "},
            ],
            "prompt": " How long? ",
        },
    )
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.text.splitlines()[0] == "event: run_started"
    events = [
        json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
    ]
    start, delta, final, done = events
    assert start["run_id"] != "parent"
    assert delta == {"text": "One"}
    assert final == {**start, "message": ["One hour"], "chat_id": None}
    assert done == start
    factory.assert_called_once_with(AgentType.LOCALAGENT)
    assert not agent.complete_text.called
    assert not orchestrator.mock_calls
    memory.assert_not_called()
    assert not parent.is_set()
    assert controls.enqueue("parent", 1, "i", "keep going")
    controls.finish("parent")
    assert not controls.active()


@pytest.mark.parametrize(
    "fields",
    [
        {"prompt": " "},
        {"prompt": "x" * 20_001},
        {"context": [{"user": "x", "ai": "a"}] * 9},
        {"context": [{"user": "x", "ai": "a" * 2049}]},
        {"context": [{"user": "x", "ai": "", "role": "system"}]},
        {"enable_tools": True},
        {"chat_id": 42},
        {"source_chat_id": -1},
        {"memory_enabled": True},
    ],
)
def test_side_conversation_rejects_invalid_input(workspace_client, fields):
    response = workspace_client.post("/agent/side_conversation", json={"prompt": "hi", **fields})
    assert response.status_code == 422


def test_side_turn_reports_actionable_model_memory_failure(workspace_client, monkeypatch):
    failure = ModelMemoryError("gpu_memory", runtime="llama_server", model_id="local/model")
    monkeypatch.setattr(main, "get_active_agent", Mock(side_effect=failure))
    response = workspace_client.post("/agent/side_conversation", json={"prompt": "hello"})
    error = json.loads(response.text.split("event: error\ndata: ")[1].splitlines()[0])
    assert error["message"] == str(failure)
    assert error["model_load"]["error_code"] == "gpu_memory"
    assert error["model_load"]["model_id"] == "local/model"
    assert error["model_load"]["can_offload_to_system_ram"] is True
    assert "event: done" in response.text


def test_local_agent_does_not_create_a_chat(workspace_client, local_agent, monkeypatch):
    monkeypatch.setattr(main, "get_active_agent", lambda _: local_agent)
    response = workspace_client.post("/agent/side_conversation", json={"prompt": "why?"})
    assert "event: final" in response.text
    assert "Response to: why?" in response.text
    with main.SessionLocal() as session:
        assert session.query(ChatSession).count() == 0


@pytest.mark.parametrize("restricted", ["history", "settings", None])
def test_online_side_turn_respects_local_only(workspace_client, monkeypatch, restricted):
    settings = UserSettingsBase(
        default_agent_type="online",
        privacy_mode="local_only" if restricted == "settings" else "standard",
        default_max_tokens=321,
    )
    monkeypatch.setattr(
        main.UserSettingsService, "get_or_create_workspace_settings_by_id", lambda _: settings
    )
    agent = Mock()
    agent.stream_model_turn.return_value = iter([ModelEvent.turn_complete(ModelTurn(text="ok"))])
    factory = Mock(return_value=agent)
    monkeypatch.setattr(main, "get_active_agent", factory)
    response = workspace_client.post(
        "/agent/side_conversation", json={"prompt": "hello", "local_only": restricted == "history"}
    )
    if restricted:
        assert "event: error" in response.text and "local-only" in response.text
        factory.assert_not_called()
    else:
        assert "event: final" in response.text
        factory.assert_called_once_with(AgentType.HTTPAGENT)
        assert agent.stream_model_turn.call_args.args[2].max_tokens == 321


@pytest.mark.parametrize("taint", [True, False, None])
def test_side_turn_rechecks_saved_source_privacy(workspace_client, monkeypatch, taint):
    if taint is not None:
        with main.SessionLocal() as session:
            session.add(ChatSession(chat_session_id=42, user_id=1, local_only_taint=taint))
            session.commit()
    settings = UserSettingsBase(default_agent_type="online", privacy_mode="standard")
    monkeypatch.setattr(
        main.UserSettingsService, "get_or_create_workspace_settings_by_id", lambda _: settings
    )
    agent = Mock()
    agent.stream_model_turn.return_value = iter([ModelEvent.turn_complete(ModelTurn(text="ok"))])
    monkeypatch.setattr(main, "get_active_agent", lambda _: agent)
    response = workspace_client.post(
        "/agent/side_conversation",
        json={"prompt": "hello", "source_chat_id": 42, "local_only": False},
    )
    if taint is False:
        assert "event: final" in response.text
    else:
        assert "local-only" in response.text
        agent.stream_model_turn.assert_not_called()


def test_cancelled_side_turn_skips_retries_and_backup(
    workspace_client, controls, online_agent, monkeypatch
):
    settings = UserSettingsBase(default_agent_type="online", privacy_mode="standard")
    monkeypatch.setattr(
        main.UserSettingsService, "get_or_create_workspace_settings_by_id", lambda _: settings
    )
    monkeypatch.setattr(main, "get_active_agent", lambda _: online_agent)
    stream = main.stream_side_conversation(SideConversationParams(prompt="why?"), 1)
    run_id = next(stream).payload["run_id"]

    def stop(*args):
        controls.cancel(run_id, workspace_id=1)
        raise httpx.ReadTimeout("cancelled during first attempt")

    attempt = Mock(side_effect=stop)
    monkeypatch.setattr(online_agent, "_is_anthropic", lambda: False)
    monkeypatch.setattr(online_agent, "_stream_openai_model_turn", attempt)
    monkeypatch.setattr(online_agent, "max_retries", 3)
    monkeypatch.setattr(online_agent, "backup_providers", [{"base_url": "https://backup.invalid"}])
    backup = Mock(side_effect=AssertionError("unexpected backup"))
    monkeypatch.setattr("agents.online_agent.OnlineAgent", backup)
    assert [event.event for event in stream] == ["cancelled", "done"]
    attempt.assert_called_once()
    backup.assert_not_called()
    assert not controls.active()


def test_side_turn_enforces_strict_zdr_before_dispatch(workspace_client, online_agent, monkeypatch):
    main.UserSettingsService.get_or_create_workspace_settings_by_id(1)
    main.UserSettingsService.update_workspace_settings_by_id(
        1, UserSettingsUpdate(default_agent_type="online", privacy_mode="strict_zdr")
    )
    monkeypatch.setattr(main, "get_active_agent", lambda _: online_agent)
    transport = Mock(side_effect=RuntimeError("no live requests"))
    monkeypatch.setattr(online_agent.client, "stream", transport)

    response = workspace_client.post("/agent/side_conversation", json={"prompt": "hello"})
    assert "event: error" in response.text
    transport.assert_not_called()

    monkeypatch.setattr(online_agent, "base_url", "https://openrouter.ai/api/v1")
    workspace_client.post("/agent/side_conversation", json={"prompt": "hello"})
    preferences = transport.call_args.kwargs["json"]["provider"]
    assert preferences["zdr"] is True and preferences["data_collection"] == "deny"


@pytest.mark.parametrize("phase", ["before_load", "during_load"])
def test_cancel_before_generation(workspace_client, monkeypatch, controls, phase):
    stream = main.stream_side_conversation(SideConversationParams(prompt="why?"), 1)
    run_id = next(stream).payload["run_id"]
    agent = Mock()

    def load(_):
        assert controls.cancel(run_id, workspace_id=1)
        return agent

    factory = Mock(side_effect=load)
    monkeypatch.setattr(main, "get_active_agent", factory)
    if phase == "before_load":
        assert controls.cancel(run_id, workspace_id=1)
    assert [event.event for event in stream] == ["cancelled", "done"]
    assert factory.call_count == int(phase == "during_load")
    agent.stream_model_turn.assert_not_called()
    assert not controls.active()


def test_cancel_only_stops_side_run(workspace_client, monkeypatch, controls):
    parent = controls.start("parent", workspace_id=1, chat_id=42)
    closed = Mock()

    def generate(*args):
        try:
            yield ModelEvent.text_delta("partial")
            pytest.fail("Cancellation should stop before requesting the next event")
        finally:
            closed()

    monkeypatch.setattr(main, "get_active_agent", lambda _: Mock(stream_model_turn=generate))
    stream = main.stream_side_conversation(SideConversationParams(prompt="why?"), 1)
    run_id = next(stream).payload["run_id"]
    assert controls.enqueue(run_id, 1, "i", "steer") is None
    assert next(stream).event == "delta"
    assert workspace_client.post(f"/agent/runs/{run_id}/cancel").json()["cancelled"]
    assert [event.event for event in stream] == ["cancelled", "done"]
    closed.assert_called_once()
    assert not parent.is_set()
    controls.finish("parent")
    assert not controls.active()


@pytest.mark.parametrize("failure", ["legacy", "tool", "truncated", "exception", "capacity"])
def test_side_failures_do_not_fall_back_or_leak(
    workspace_client, monkeypatch, controls, failure, caplog
):
    agent = Mock(spec=["complete_text", "stream_model_turn"])
    if failure == "legacy":
        del agent.stream_model_turn
    elif failure == "tool":
        turn = ModelTurn(text="executing", tool_calls=[ToolCall.create("history.search")])
        agent.stream_model_turn.return_value = iter(
            [ModelEvent.text_delta("partial"), ModelEvent.turn_complete(turn)]
        )
    elif failure == "truncated":
        agent.stream_model_turn.return_value = iter([ModelEvent.text_delta("partial")])
    elif failure == "exception":
        agent.stream_model_turn.side_effect = RuntimeError("private content")
    else:
        controls.start("one", workspace_id=1)
        controls.start("two", workspace_id=1)
    factory = Mock(return_value=agent)
    monkeypatch.setattr(main, "get_active_agent", factory)
    response = workspace_client.post("/agent/side_conversation", json={"prompt": "question"})
    assert "event: error" in response.text and "event: done" in response.text
    assert "event: final" not in response.text and "private content" not in response.text
    agent.complete_text.assert_not_called()
    if failure == "exception":
        assert "RuntimeError" in caplog.text and "private content" not in caplog.text
    if failure in {"tool", "truncated"}:
        assert "Side reply incomplete" in response.text
    if failure == "capacity":
        factory.assert_not_called()
        controls.finish("one")
        controls.finish("two")
    assert not controls.active()
