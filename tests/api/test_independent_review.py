import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from agents.models.tool_calling import (
    ModelEvent,
    ModelTurn,
    ToolCall,
    ToolDefinition,
    ToolExecutionOutput,
)
from app.models.database.chat_session import ChatSession, get_chat_history, update_chat_history
from app.models.database.database import SessionLocal
from app.services.agent_permissions import AgentPermissions
from app.services.chat_orchestrator import ChatOrchestrator
from app.services.tool_registry import ToolRegistry


ANSWER = {
    "summary": "The test lists three results.",
    "evidence": "Three results",
    "findings": [
        {
            "severity": "low",
            "detail": "The unit is unspecified.",
            "quote": "Three results",
            "recommendation": "Add units.",
        }
    ],
}


class Backend:
    supports_native_tool_calling = True
    supports_cancellation = True

    def __init__(self):
        self.messages = []
        self.tools = []
        self.reply = ANSWER
        self.first = None
        self.active = self.maximum = 0
        self.ready = threading.Event()
        self.stopped = threading.Event()
        self.block = False
        self.parallel = None

    def stream_model_turn(self, messages, tools, config, cancellation=None):
        self.messages.append([message.to_dict() for message in messages])
        self.tools.append([tool.name for tool in tools])
        if self.first and len(self.messages) == 1:
            yield ModelEvent.turn_complete(ModelTurn(tool_calls=[self.first]))
            return
        self.active += 1
        self.maximum = max(self.active, self.maximum)
        self.ready.set()
        try:
            if self.block:
                assert cancellation.wait(5)
                self.stopped.set()
                return
            if self.parallel and len(self.messages) <= 2:
                self.parallel.wait(timeout=3)
            text = json.dumps(self.reply)
            yield ModelEvent.text_delta(text)
            yield ModelEvent.turn_complete(ModelTurn(text=text))
        finally:
            self.active -= 1


@pytest.fixture
def review(workspace_client):
    client = workspace_client
    state = client.app.state
    model = Backend()
    state.review_backend = lambda route: model
    chat = update_chat_history(
        "--- File: memo ---\nEXCLUDED_ATTACHMENT\n--- End of memo ---\n\nUser Query: Check table",
        "Three results were collected.",
        user_id=1,
        memory_enabled=False,
        status="completed",
        tool_calls=[{"arguments": "EXCLUDED_ARGUMENT"}],
    )
    endpoint = f"/api/v1/reviews/{chat.chat_session_id}"
    response = client.get(endpoint)
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    options = response.json()
    assert len(options["sources"]) == 2
    payload = {
        "sources": [options["sources"][1]["key"]],
        "questions": ["Review assumptions."],
        "route": options["routes"][0]["key"],
    }
    return client, endpoint, payload, options, model, chat.chat_session_id


def _events(response):
    assert response.status_code == 200, response.text
    return [json.loads(line) for line in response.text.splitlines()]


def test_persists_one_verified_reply_with_no_child_state(review):
    client, endpoint, payload, options, model, chat_id = review
    assert "EXCLUDED" not in str(options)
    result = _events(client.post(endpoint, json=payload))
    assert result[0]["parallelism"] == 1
    assert result[-1]["event"] == "result", result
    finding = result[-1]["reports"][0]["findings"][0]
    assert finding["source"] == "Turn 1 · Assistant"
    assert "Check table" not in str(model.messages) and "EXCLUDED" not in str(model.messages)
    assert model.tools == [[]]
    history = get_chat_history(chat_id)
    assert len(history) == 2 and "Three results" in history[-1]["ai"]
    assert "tool_calls" not in history[-1] and "transcript" not in history[-1]
    with SessionLocal() as db:
        assert db.query(ChatSession).count() == 1
    assert not client.app.state.reviewer.run_controls.active()


@pytest.mark.parametrize(
    "reply", [{**ANSWER, "evidence": "made-up quote"}, {"summary": "Only a summary"}]
)
def test_unverified_reviews_cannot_enter_the_parent(review, reply):
    client, endpoint, payload, _, model, chat_id = review
    model.reply = reply
    assert _events(client.post(endpoint, json=payload))[-1]["event"] == "error"
    assert len(get_chat_history(chat_id)) == 1


def test_read_subset_blocks_writes_and_only_real_results_count_as_evidence(review):
    client, endpoint, payload, _, model, _ = review
    registry = ToolRegistry()
    seen = []

    def read(context, arguments):
        seen.append("read")
        return ToolExecutionOutput(content="Document abc states: three items.")

    registry.register(
        ToolDefinition(
            name="documents.search", description="Search", arguments_schema={}, handler=read
        )
    )
    registry.register(
        ToolDefinition(
            name="workspace.write_file",
            description="Write",
            arguments_schema={},
            side_effect="filesystem_write",
            handler=lambda *_: seen.append("write"),
        )
    )
    client.app.state.reviewer = ChatOrchestrator(registry)
    try:
        assert (
            client.post(endpoint, json={**payload, "tools": ["workspace.write_file"]}).status_code
            == 409
        )
        model.first = ToolCall.create("workspace.write_file")
        payload["tools"] = ["documents.search"]
        response = _events(client.post(endpoint, json=payload))
        assert response[-1]["event"] == "result"
        assert not seen and all(tools == ["documents.search"] for tools in model.tools)
        model.first = ToolCall.create("documents.search")
        model.messages.clear()
        model.reply = {**ANSWER, "evidence": "Document abc"}
        result = _events(client.post(endpoint, json=payload))[-1]
        assert seen == ["read"]
        assert result["reports"][0]["source"].startswith("documents.search")
    finally:
        registry.shutdown()


def test_disabled_read_is_neither_offered_nor_accepted_in_independent_review(review):
    client, endpoint, payload, _, model, _ = review
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="documents.search",
            description="Search",
            arguments_schema={},
            handler=lambda *_: pytest.fail("A disabled tool must not run"),
        )
    )
    try:
        permissions = AgentPermissions(disabled_tools=frozenset({"documents.search"}))
        client.app.state.reviewer = ChatOrchestrator(
            registry, permissions_loader=lambda owner: permissions
        )
        assert "documents.search" not in client.get(endpoint).json()["tools"]
        result = client.post(endpoint, json={**payload, "tools": ["documents.search"]})
        assert result.status_code == 409
        assert not model.messages
    finally:
        registry.shutdown()


def test_parent_stop_ends_children_and_queued_questions_never_start(review):
    client, endpoint, payload, _, model, chat_id = review
    payload.update(questions=["Q1", "Q2", "Q3"], parallel=True)
    controls = client.app.state.reviewer.run_controls
    model.block = True
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(client.post, endpoint, json=payload)
        assert model.ready.wait(5)
        assert client.post(endpoint, json=payload).status_code == 409
        controls.cancel_chat(2, chat_id)
        assert not model.stopped.is_set()
        controls.cancel_chat(1, chat_id)
        result = _events(future.result(timeout=5))
    assert result[-1]["event"] == "cancelled"
    assert model.stopped.wait(2) and len(model.messages) == 1
    assert len(get_chat_history(chat_id)) == 1


def test_excluding_a_turn_invalidates_its_review_before_dispatch(review):
    from app.models.database.session_control import SessionControl

    client, endpoint, payload, options, model, chat_id = review
    with SessionLocal.begin() as db:
        db.add(SessionControl(user_id=1, chat_id=chat_id, excluded=[1]))
    assert client.get(endpoint).json()["sources"] == []
    online = next(item["key"] for item in options["routes"] if item["mode"] == "online")
    response = client.post(endpoint, json={**payload, "route": online, "confirm_online": True})
    assert response.status_code == 409
    assert not model.messages


def test_review_rejects_a_changed_local_agent(monkeypatch):
    from types import SimpleNamespace

    from app import main

    backend = SimpleNamespace(model_id="active")
    monkeypatch.setattr(main, "get_active_agent", lambda _: backend)
    assert main._review_backend(SimpleNamespace(mode="local", model="active")) is backend
    with pytest.raises(ValueError, match="changed"):
        main._review_backend(SimpleNamespace(mode="local", model="stale"))


def test_stale_context_and_profile_and_online_consent(review):
    client, endpoint, payload, options, model, chat_id = review
    key = client.post("/api/v1/profiles/", json={"name": "Team"}).json()["key"]
    assert client.get(endpoint, headers={"X-Geist-Profile": key}).status_code == 404
    assert client.post(endpoint, headers={"X-Geist-Profile": key}, json=payload).status_code == 404
    assert client.post(endpoint, json={**payload, "sources": ["a" * 32]}).status_code == 409
    online = next(item["key"] for item in options["routes"] if item["mode"] == "online")
    assert client.post(endpoint, json={**payload, "route": online}).status_code == 403
    with SessionLocal.begin() as db:
        db.query(ChatSession).filter_by(chat_session_id=chat_id).update({"local_only_taint": True})
    assert (
        client.post(endpoint, json={**payload, "route": online, "confirm_online": True}).status_code
        == 409
    )
    assert not model.messages


@pytest.mark.parametrize("local", [False, True])
def test_research_parallelism_and_low_memory_serialization(review, local):
    client, endpoint, payload, options, model, chat_id = review
    payload.update(questions=["Q1", "Q2", "Q3"], parallel=True)
    if not local:
        model.parallel = threading.Barrier(2)
        payload.update(
            confirm_online=True,
            route=next(r["key"] for r in options["routes"] if r["mode"] == "online"),
        )
    result = _events(client.post(endpoint, json=payload))
    assert result[-1]["event"] == "result"
    assert model.maximum == result[0]["parallelism"] == (1 if local else 2)
    assert [item["question"] for item in result[-1]["reports"]] == ["Q1", "Q2", "Q3"]
    assert len(get_chat_history(chat_id)) == 2
    assert (
        client.post(endpoint, json={**payload, "questions": ["a", "b", "c", "d"]}).status_code
        == 422
    )
