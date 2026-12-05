"""
Route-level tests for the LocalAgent-backed completion and tick endpoints.

These cover the behavior formerly exercised through LlamaAgent, using a stub
runner (registered in conftest) so no model weights are loaded.
"""

import json
from types import SimpleNamespace
from unittest.mock import patch

from agents.model_load_errors import ModelMemoryError
from agents.models.agent_completion import AgentCompletion
from agents.models.tool_calling import GenerationStats
from app.main import (
    AgentType,
    agent_cache,
    intent_router_enabled,
    run_chat_completion,
    sse_event,
    stream_chat_completion,
)
from app.models.completion import CompleteTextParams
from tests.agents.test_online_agent_routes import (
    completions_generator,
    expected_world_context,
)


# by convention, if EXISTS is set for a key, existence is checked but not equivalence
agent_completion = {
    "message": ["Response to: write a haiku about the moon"],
    "id": "EXISTS",
    "chat_id": "EXISTS",
}


def test_generation_stats_are_serialized_in_final_sse_response():
    completion = AgentCompletion(
        message=["hello"],
        id="completion",
        chat_id=7,
        generation_stats=[
            GenerationStats(
                backend="transformers",
                model_id="test/model",
                prompt_tokens=8,
                completion_tokens=4,
                completion_tps=10.0,
            )
        ],
    )

    event = sse_event("final", completion)
    payload = json.loads(event.split("data: ", maxsplit=1)[1])

    assert payload["generation_stats"] == [
        {
            "backend": "transformers",
            "model_id": "test/model",
            "prompt_tokens": 8,
            "completion_tokens": 4,
            "cached_prompt_tokens": None,
            "prompt_seconds": None,
            "generation_seconds": None,
            "total_seconds": None,
            "time_to_first_token": None,
            "prompt_tps": None,
            "generation_tps": None,
            "completion_tps": 10.0,
            "peak_memory_gb": None,
        }
    ]


def test_intent_router_setting_defaults_off_and_respects_explicit_preferences():
    with patch(
        "app.main.UserSettingsService.get_or_create_workspace_settings_by_id",
        return_value=SimpleNamespace(ui_preferences={}),
    ):
        assert intent_router_enabled(7) is False

    with patch(
        "app.main.UserSettingsService.get_or_create_workspace_settings_by_id",
        return_value=SimpleNamespace(ui_preferences={"intentRouterEnabled": True}),
    ):
        assert intent_router_enabled(7) is True

    with patch(
        "app.main.UserSettingsService.get_or_create_workspace_settings_by_id",
        return_value=SimpleNamespace(ui_preferences={"intentRouterEnabled": False}),
    ):
        assert intent_router_enabled(7) is False


def test_legacy_stream_generates_completion_once():
    class LegacyAgent:
        def __init__(self):
            self.complete_calls = 0
            self.stream_calls = 0

        def complete_text(self, **_kwargs):
            self.complete_calls += 1
            return AgentCompletion(
                message=["legacy response"],
                id="legacy-completion",
                chat_id=14,
                run_id="legacy-run",
            )

        def stream_complete_text(self, **_kwargs):
            self.stream_calls += 1
            yield "duplicate response"

    agent = LegacyAgent()
    params = CompleteTextParams(prompt="legacy request", enable_tools=False)

    with patch("app.main.get_active_agent", return_value=agent):
        events = list(stream_chat_completion(params))

    assert agent.complete_calls == 1
    assert agent.stream_calls == 0
    assert any('event: delta\ndata: {"text": "legacy response"}' in event for event in events)
    assert any("event: final\n" in event for event in events)
    assert events[-1] == ('event: done\ndata: {"run_id": "legacy-run", "chat_id": 14}\n\n')


def test_stream_emits_terminal_error_when_agent_initialization_fails():
    params = CompleteTextParams(prompt="request with unavailable model")

    with patch(
        "app.main.get_active_agent",
        side_effect=ValueError("private initialization detail"),
    ):
        events = list(stream_chat_completion(params))

    assert len(events) == 2
    assert "event: error\n" in events[0]
    assert '"code": "chat_backend_error"' in events[0]
    assert "private initialization detail" not in events[0]
    assert events[1] == 'event: done\ndata: {"run_id": null, "chat_id": null}\n\n'


def test_chat_triggered_load_preserves_memory_error_in_sse():
    error = ModelMemoryError("unified_memory", runtime="mlx_llama", model_id="test/model")
    with patch("app.main.get_active_agent", side_effect=error):
        events = list(stream_chat_completion(CompleteTextParams(prompt="Hello")))
    payload = json.loads(events[0].split("data: ", 1)[1])
    assert payload["message"] == str(error)
    assert payload["model_load"]["model_id"] == "test/model"
    assert payload["model_load"]["error_code"] == "unified_memory"
    assert payload["model_load"]["can_offload_to_system_ram"] is False
    assert events[-1].startswith("event: done")


def test_modern_non_streaming_completion_uses_orchestrator_without_tools():
    class ModernAgent:
        def stream_model_turn(self, *_args, **_kwargs):
            raise AssertionError("orchestrator is mocked")

    completion = AgentCompletion(
        message=["orchestrated"],
        id="completion",
        chat_id=8,
        run_id="run",
    )
    params = CompleteTextParams(prompt="continue this chat", enable_tools=False)

    with (
        patch("app.main.chat_orchestrator.complete", return_value=completion) as complete,
        patch("app.main.intent_router_enabled", return_value=False),
    ):
        result = run_chat_completion(params, chat_id=8, agent=ModernAgent())

    assert result == completion
    assert complete.call_args.kwargs["chat_id"] == 8
    assert complete.call_args.kwargs["enable_tools"] is False
    assert complete.call_args.kwargs["agentic_mode"] is True

    assert complete.call_args.kwargs["enable_intent_router"] is False


@patch("adapters.log_adapter.LogAdapter.log", autospec=True)
def test_completion(log, local_agent, client):
    log.side_effect = lambda self, output: print(output)
    agent_cache[AgentType.LLAMA] = local_agent
    try:
        payload = {
            "prompt": "write a haiku about the moon",
            "max_tokens": 1024,
            "n": 1,
            "stop": ["string"],
            "temperature": 1,
            "top_p": 1,
            "frequency_penalty": 0,
            "presence_penalty": 0,
            "echo": False,
            "best_of": 0,
            "prompt_tokens": [0],
            "response_format": "text",
            "agent_type": "LLAMA",
            "agentic_mode": False,
        }

        response = client.post("agent/complete_text", json=payload)

        assert response.status_code == 200
        response_payload = response.json()
        for key in agent_completion:
            if agent_completion[key] == "EXISTS":
                assert response_payload[key] is not None
            else:
                assert response_payload[key] == agent_completion[key]
    finally:
        agent_cache[AgentType.LLAMA] = None


@patch("agents.local_agent.LocalAgent.complete_text")
@patch("adapters.log_adapter.LogAdapter.log", autospec=True)
def test_local_tick_with_prompt(log, complete_text, local_agent, client):
    complete_text.side_effect = lambda prompt: completions_generator(prompt=prompt)
    log.side_effect = lambda self, output: print(output)
    agent_cache[AgentType.LLAMA] = local_agent
    try:
        payload = {"prompt": "Write a haiku", "agent_type": "LLAMA"}

        response = client.post("agent/initialize_task_and_tick", json=payload)

        assert response.status_code == 200
        assert response.json() == {
            "world_context": expected_world_context("Write a haiku"),
            "task_context": [],
            "execution_context": [],
        }
        assert log.call_count == 2
    finally:
        agent_cache[AgentType.LLAMA] = None
