"""Synthetic saved conversations, background streams and interrupted turns."""

import json
import threading
from datetime import datetime, timedelta

import httpx
import pytest
from pydantic import BaseModel

from agents.models.tool_calling import (
    ModelEvent,
    ModelRequestConfig,
    ModelTurn,
    ToolCall,
    ToolDefinition,
    ToolExecutionOutput,
)
from app.models.database.agent_goal import AgentGoal
from app.models.database.chat_session import ChatSession, get_chat_history, update_chat_history
from app.models.database.database import SessionLocal
from app.models.database.memory import MemoryFolder
from app.models.database.session_control import QueuedTurn
from app.models.database.user_settings import UserSettings
from app.services import session_queue
from app.services.chat_orchestrator import ChatOrchestrator, ChatStreamEvent
from app.services.goal_runtime import DatabaseGoalStore
from app.services.tool_registry import ToolRegistry


ROOT = "/api/v1/sessions"
PROMPT = {"prompt": "A synthetic prompt", "expires_in": 180}


def saved(entries=None, owner=1, **kwargs):
    with SessionLocal() as db:
        chat = ChatSession(
            user_id=owner,
            chat_history=json.dumps(
                entries if entries is not None else [{"user": "First", "ai": "OK"}]
            ),
            create_date=datetime.now(),
            update_date=datetime.now(),
            memory_enabled=False,
            **kwargs,
        )
        db.add(chat)
        db.commit()
        return chat.chat_session_id


class Backend:
    supports_native_tool_calling = True

    def __init__(self, *turns):
        self.turns = iter(turns)
        self.requests = []

    def stream_model_turn(self, messages, tools, config):
        self.requests.append(([m.to_dict() for m in messages], list(tools)))
        step = next(self.turns)
        if isinstance(step, Exception):
            raise step
        if step == "partial":
            yield ModelEvent.text_delta("visible partial text")
            raise httpx.ReadError("synthetic disconnection")
        turn = step if isinstance(step, ModelTurn) else ModelTurn(text=step)
        if turn.text:
            yield ModelEvent.text_delta(turn.text)
        yield ModelEvent.turn_complete(turn)


def enqueue(client, chat_id, **overrides):
    response = client.post(f"{ROOT}/{chat_id}/queue", json={**PROMPT, **overrides})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def state(client, chat_id):
    response = client.get(f"{ROOT}/{chat_id}")
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    return response.json()


def make_due(item_id, *, expired=False):
    with SessionLocal() as db:
        item = db.get(QueuedTurn, item_id)
        item.due_at = session_queue.now_utc() - timedelta(seconds=1)
        if expired:
            item.expires_at = item.due_at
        db.commit()


@pytest.mark.parametrize(
    "request_body",
    [
        {"prompt": "No expiry", "interval_seconds": 60},
        {**PROMPT, "interval_seconds": 10},
        {**PROMPT, "interval_seconds": 180},
        {**PROMPT, "expires_in": 21601},
        {**PROMPT, "prompt": "  "},
        {**PROMPT, "prompt": "/side private"},
        {**PROMPT, "agent_type": "online"},
        {**PROMPT, "enable_tools": True},
    ],
)
def test_queue_rejects_unbounded_or_unsafe_requests(workspace_client, request_body):
    chat_id = saved()
    response = workspace_client.post(f"{ROOT}/{chat_id}/queue", json=request_body)
    assert response.status_code == 422
    assert not state(workspace_client, chat_id)["items"]


def test_all_surfaces_require_chat_ownership(workspace_client):
    client = workspace_client
    foreign = saved(owner=2)
    url = f"{ROOT}/{foreign}"
    assert client.get(url).status_code == 404
    assert client.post(f"{url}/queue", json=PROMPT).status_code == 404
    assert client.post(f"{url}/branch", json={"position": 1, "mode": "fork"}).status_code == 404
    assert (
        client.post(f"{url}/context/preview", json={"budget": 2000, "keep_recent": 1}).status_code
        == 404
    )
    assert client.delete(f"{url}/context").status_code == 404
    assert client.delete(f"{url}/queue/{'a' * 32}").status_code == 404


def test_queue_follows_active_turn_without_consuming_immediate_steering(
    workspace_client, monkeypatch
):
    from app import main

    client = workspace_client
    chat_id = saved()
    queue = client.app.state.session_worker
    backend = Backend("second response", "first response")
    monkeypatch.setattr(main, "get_active_agent", lambda _: backend)
    main.run_controls.start("active", workspace_id=1, chat_id=chat_id)
    try:
        enqueue(client, chat_id, prompt="first")
        second = enqueue(client, chat_id, prompt="second")
        response = client.post(f"{ROOT}/{chat_id}/queue/{second}/move", json={"direction": "up"})
        assert response.status_code == 204, response.text
        assert [i["prompt"] for i in state(client, chat_id)["items"]] == ["second", "first"]
        assert not queue.run_due_once()
        assert main.run_controls.enqueue("active", 1, "now", "steer now")
        assert main.run_controls.drain("active")[0]["text"] == "steer now"
        assert not backend.requests
    finally:
        main.run_controls.finish("active")
    queue.pause()
    assert not queue.run_due_once()
    queue.resume()
    assert queue.run_due_once()
    assert queue.run_due_once()
    assert not queue.run_due_once()
    assert [r[0][-1]["content"] for r in backend.requests] == ["second", "first"]
    assert all(not tools for _, tools in backend.requests)
    assert [r["user"] for r in get_chat_history(chat_id)] == ["First", "second", "first"]
    assert all(
        i["status"] == "completed" and not i["prompt"] for i in state(client, chat_id)["items"]
    )


def test_safe_reconnect_survives_restart_and_saves_exactly_one_turn(workspace_client, monkeypatch):
    from app import main

    client = workspace_client
    chat_id = saved()
    backend = Backend(httpx.ConnectError("offline"), "reconnected")
    monkeypatch.setattr(main, "get_active_agent", lambda _: backend)
    queue = client.app.state.session_worker
    key = enqueue(client, chat_id)
    assert queue.run_due_once()
    assert queue.summary(1) == {"queued": 0, "running": 0, "waiting": 1, "review": 0}
    assert not queue.run_due_once()
    assert len(get_chat_history(chat_id)) == 1
    receipt = state(client, chat_id)["items"][0]
    assert receipt["retries"] == 1 and receipt["due_at"] < receipt["expires_at"]
    restarted = session_queue.SessionWorker(queue.dispatch, queue.is_active)
    restarted.recover()
    make_due(key)
    assert restarted.run_due_once()
    assert len(get_chat_history(chat_id)) == 2
    assert get_chat_history(chat_id)[1]["ai"] == "reconnected"
    assert state(client, chat_id)["items"][0]["status"] == "completed"


def test_partial_output_requires_review_and_stop_prevents_future_ticks(
    workspace_client, monkeypatch
):
    from app import main

    client = workspace_client
    chat_id = saved()
    backend = Backend("partial", "another reply")
    monkeypatch.setattr(main, "get_active_agent", lambda _: backend)
    queue = client.app.state.session_worker
    key = enqueue(client, chat_id, interval_seconds=60)
    enqueue(client, chat_id, prompt="later")
    assert queue.run_due_once()
    receipt = state(client, chat_id)["items"][0]
    assert (receipt["status"], receipt["reason"]) == ("review", "partial")
    assert get_chat_history(chat_id)[1]["ai"] == "visible partial text"
    assert not queue.run_due_once()
    assert client.delete(f"{ROOT}/{chat_id}/queue/{key}").status_code == 204
    assert queue.run_due_once()
    assert [r[0][-1]["content"] for r in backend.requests] == [PROMPT["prompt"], "later"]
    assert not queue.run_due_once()


def test_expiry_changed_destination_and_interrupted_claim_never_dispatch(workspace_client):
    client = workspace_client
    queue = client.app.state.session_worker
    chat_id = saved()
    queue.dispatch = lambda *_: pytest.fail("No dispatch permitted")
    expired = enqueue(client, chat_id)
    make_due(expired, expired=True)
    assert not queue.run_due_once()
    assert state(client, chat_id)["items"][0]["status"] == "expired"
    key = enqueue(client, chat_id)
    with SessionLocal() as db:
        db.query(UserSettings).filter_by(user_id=1).update({"default_agent_type": "online"})
        db.commit()
    assert queue.run_due_once()
    assert state(client, chat_id)["items"][-1]["reason"] == "changed"
    assert client.delete(f"{ROOT}/{chat_id}/queue/{key}").status_code == 204
    key = enqueue(client, chat_id)
    with SessionLocal() as db:
        db.get(QueuedTurn, key).status = "running"
        db.commit()
    queue.recover()
    assert state(client, chat_id)["items"][-1]["reason"] == "interrupted"
    assert not queue.run_due_once()
    private = saved(local_only_taint=True)
    assert client.post(f"{ROOT}/{private}/queue", json=PROMPT).status_code == 403


def test_repeat_yields_to_ready_work_then_can_be_stopped_during_run(workspace_client):
    client = workspace_client
    chat_id = saved()
    queue = client.app.state.session_worker
    key = enqueue(client, chat_id, prompt="repeat", interval_seconds=60)
    enqueue(client, chat_id, prompt="single")
    dispatched = []

    def dispatch(claim, cancel):
        dispatched.append(claim.prompt)
        if len(dispatched) == 3:
            assert client.delete(f"{ROOT}/{chat_id}/queue/{key}").status_code == 204
            assert cancel.is_set()
        yield ChatStreamEvent("final", {})

    queue.dispatch = dispatch
    assert queue.run_due_once()
    assert queue.run_due_once()
    assert not queue.run_due_once()
    make_due(key)
    assert queue.run_due_once()
    make_due(key)
    assert not queue.run_due_once()
    assert dispatched == ["repeat", "single", "repeat"]
    assert queue.summary()["queued"] == 0


def test_cancel_waiting_and_respect_workspace_on_bulk_stop(workspace_client):
    client = workspace_client
    chat_id = saved()
    key = enqueue(client, chat_id)
    queue = client.app.state.session_worker
    queue.dispatch = lambda *_: iter([ChatStreamEvent("offline", {})])
    assert queue.run_due_once()
    queue.cancel_all(2)
    assert queue.summary(1)["waiting"] == 1
    queue.cancel_all(1)
    make_due(key)
    assert queue.summary(1)["waiting"] == 0
    assert not queue.run_due_once()


class ActionArgs(BaseModel):
    label: str


@pytest.mark.parametrize("during", [True, False])
@pytest.mark.parametrize("interactive", [True, False])
def test_interrupted_action_blocks_goal_resume_and_never_replays(
    workspace_client, during, interactive
):
    client = workspace_client
    chat_id = saved()
    executions = []
    registry = ToolRegistry()

    def record_action(context, args):
        executions.append(args.label)
        if during:
            raise httpx.ReadError("response lost after dispatch")
        return ToolExecutionOutput(content="Observed one synthetic action")

    registry.register(
        ToolDefinition(
            name="synthetic.write",
            side_effect="external_write",
            description="Synthetic action",
            arguments_model=ActionArgs,
            handler=record_action,
        )
    )
    orchestrator = ChatOrchestrator(registry, session_controls=True, goal_store=DatabaseGoalStore())
    backend = Backend(
        ModelTurn(tool_calls=[ToolCall("one", "synthetic.write", {"label": "sent"})]),
        *([] if during else [httpx.ReadError("disconnected after the action")]),
        "a new answer",
    )

    def run(question):
        return list(
            orchestrator.stream(
                backend=backend,
                chat_id=chat_id,
                prompt=question,
                workspace_id=1,
                config=ModelRequestConfig(),
                system_prompt=None,
                agentic_mode=True,
                interactive=interactive,
                direct_chat=not interactive,
            )
        )

    assert any(e.event == "error" for e in run("first"))
    assert executions == ["sent"]
    review = state(client, chat_id)["interrupted"]
    assert review["kind"] == "action"
    assert run("retry")[0].payload["code"] == "session_review_required"
    assert len(backend.requests) == (1 if during else 2)
    url = f"{ROOT}/{chat_id}/review"
    assert client.post(url, json={"run_id": "wrong"}).status_code == 409
    assert client.post(url, json={"run_id": review["run_id"]}).status_code == 204
    assert not state(client, chat_id)["interrupted"]
    assert any(e.event == "final" for e in run("new question"))
    with SessionLocal() as db:
        assert db.query(AgentGoal).filter_by(chat_id=chat_id).count() == 2
    assert executions == ["sent"]


def test_fork_and_rewind_preserve_privacy_without_execution_state(workspace_client):
    client = workspace_client
    with SessionLocal() as db:
        db.add(MemoryFolder(folder_id=8, user_id=1, name="Private folder"))
        db.commit()
    entries = [
        {
            "user": "Earlier",
            "ai": "Complete",
            "turn_id": "a" * 32,
            "run_id": "sensitive",
            "tool_calls": [{"status": "awaiting_approval"}],
            "artifacts": ["file"],
            "image_ids": ["image"],
            "transcript": [{"role": "tool", "content": "Do not replay"}],
            "orchestration": {"goal_status": "active"},
        },
        {"user": "Edit this", "ai": "Old reply", "turn_id": "b" * 32},
        {"user": "Later", "ai": "Later reply"},
    ]
    original = saved(entries, local_only_taint=True, memory_mode="private", folder_id=8)
    url = f"{ROOT}/{original}/branch"
    enqueue(client, original)
    assert (
        client.post(url, json={"position": 2, "turn_id": "a" * 32, "mode": "fork"}).status_code
        == 409
    )
    branches = []
    for mode in ("fork", "edit"):
        result = client.post(url, json={"position": 2, "turn_id": "b" * 32, "mode": mode})
        assert result.status_code == 201, result.text
        child = result.json()["chat_id"]
        branches.append(child)
        assert result.json()["draft"] == ("Edit this" if mode == "edit" else None)
        history = get_chat_history(child)
        assert history.local_only_taint and history.memory_mode == "private"
        assert history.folder_id == 8 and not history.memory_enabled
        assert len(history) == (2 if mode == "fork" else 1)
        assert history[0]["turn_id"] != entries[0]["turn_id"]
        assert set(history[0]) == {"turn_id", "user", "ai", "timestamp"}
        controls = state(client, child)
        assert controls["branch"] == {"parent_id": original, "turn": 2, "mode": mode}
        assert not controls["items"]
        update_chat_history("Independent", "Child only", user_id=1, session_id=child)
        assert get_chat_history(original).chat_history == entries
    assert client.delete(f"/agent/chat_sessions/{original}").status_code == 204
    assert not client.app.state.session_worker.summary()["queued"]
    for child in branches:
        assert state(client, child)["branch"]["parent_id"] is None
        assert get_chat_history(child)[-1]["user"] == "Independent"


def test_long_context_matches_preview_and_keeps_decision_pair_without_hidden_data(
    workspace_client, monkeypatch
):
    from app import main

    client = workspace_client
    entries = [
        {"user": "omitted prompt", "ai": "omitted answer"},
        {
            "user": "Check this",
            "ai": "Decide now",
            "orchestration": {"goal_status": "waiting_for_user", "waiting_question": "Proceed?"},
            "transcript": [
                {"role": "user", "content": "Check this"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "pair",
                            "name": "agent.goal.wait",
                            "arguments": {"question": "Proceed?"},
                        }
                    ],
                    "reasoning_details": [{"text": "private reasoning"}],
                },
                {"role": "tool", "content": "waiting", "tool_call_id": "pair"},
            ],
        },
        *[{"user": f"Earlier {i}", "ai": "abc" * 400} for i in range(50)],
        {"user": "Recent", "ai": "Newest answer"},
    ]
    chat_id = saved(entries)
    url = f"{ROOT}/{chat_id}/context"
    config = {"budget": 2000, "keep_recent": 1, "excluded": [1]}
    assert client.post(f"{url}/preview", json={**config, "excluded": [2]}).status_code == 409
    response = client.post(f"{url}/preview", json=config)
    assert response.status_code == 200, response.text
    preview = response.json()
    assert preview["history_chars"] > 60000
    assert sum(preview["sources"].values()) == preview["used"] <= 2000
    assert preview["retained"] == [2, len(entries)]
    assert preview["summary"] and "omitted" not in response.text
    assert not state(client, chat_id)["context"]["budget"]
    assert client.put(url, json={**config, "digest": preview["digest"]}).status_code == 200
    assert get_chat_history(chat_id).chat_history == entries
    backend = Backend("answer")
    monkeypatch.setattr(main, "get_active_agent", lambda _: backend)
    enqueue(client, chat_id)
    assert client.app.state.session_worker.run_due_once()
    messages = [m for m in backend.requests[0][0] if m["role"] != "system"][:-1]
    assert len(json.dumps(messages, ensure_ascii=False)) == preview["used"]
    assert messages[0]["content"] == preview["summary"]
    assert "Proceed?" in json.dumps(messages) and "Newest answer" in json.dumps(messages)
    assert "private reasoning" not in json.dumps(messages) and "omitted" not in json.dumps(messages)
    pair = next(i for i, m in enumerate(messages) if "tool_calls" in m)
    assert messages[pair + 1]["tool_call_id"] == "pair"
    assert client.put(url, json={**config, "digest": preview["digest"]}).status_code == 409
    assert client.delete(url).status_code == 204
    assert state(client, chat_id)["context"]["excluded"] == []


def test_active_goal_constraints_are_protected_and_oversize_fails_closed(workspace_client):
    client = workspace_client
    chat_id = saved()
    with SessionLocal() as db:
        db.add(
            AgentGoal(
                goal_id="active",
                user_id=1,
                chat_id=chat_id,
                run_id="new",
                objective="Only use the reviewed material",
                status="waiting_for_user",
                checkpoint_json=json.dumps(
                    {"waiting_question": "Which option?", "constraints": ["x" * 1000]}
                ),
            )
        )
        db.commit()
    url = f"{ROOT}/{chat_id}/context/preview"
    assert client.post(url, json={"budget": 500, "keep_recent": 1}).status_code == 409
    preview = client.post(url, json={"budget": 3000, "keep_recent": 1})
    assert preview.json()["sources"]["goal"] > 1000
    assert (
        client.post(url, json={"budget": 3000, "keep_recent": 1, "excluded": [1]}).status_code
        == 409
    )


def test_competing_workers_claim_once(workspace_client):
    from concurrent.futures import ThreadPoolExecutor

    client = workspace_client
    chat_id = saved()
    enqueue(client, chat_id)
    queue = client.app.state.session_worker
    entered, release = threading.Event(), threading.Event()

    def parked(claim, cancel):
        entered.set()
        assert release.wait(5)
        yield ChatStreamEvent("final", {})

    queue.dispatch = parked
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(queue.run_due_once)
        assert entered.wait(3)
        try:
            assert queue.summary(1)["running"] == 1
            assert not queue.run_due_once()
        finally:
            release.set()
        assert first.result(timeout=5)


def test_exclusion_survives_resumed_goal_transcript_and_branch(workspace_client):
    from app.services.session_context import active_context, allow_memory_lookup

    client = workspace_client
    entries = [
        {
            "user": "withheld",
            "ai": "sensitive",
            "status": "completed",
            "orchestration": {"goal_id": "g", "goal_status": "waiting_for_user"},
        },
        {
            "user": "continued",
            "ai": "complete",
            "status": "completed",
            "orchestration": {"goal_id": "g", "goal_status": "complete"},
            "transcript": [
                {"role": "user", "content": "withheld"},
                {"role": "assistant", "content": "sensitive"},
                {"role": "user", "content": "continued"},
                {"role": "assistant", "content": "complete"},
            ],
        },
    ]
    source = saved(entries)
    assert allow_memory_lookup(1, source)
    config = {"budget": 2000, "keep_recent": 1, "excluded": [1]}
    url = f"{ROOT}/{source}/context"
    preview = client.post(url + "/preview", json=config)
    assert preview.status_code == 200, preview.text
    assert client.put(url, json={**config, "digest": preview.json()["digest"]}).status_code == 200
    branch = client.post(f"{ROOT}/{source}/branch", json={"mode": "fork", "position": 2})
    for chat_id in (source, branch.json()["chat_id"]):
        assert not allow_memory_lookup(1, chat_id)
        context, _ = active_context(1, chat_id, get_chat_history(chat_id).chat_history)
        assert [item.content for item in context] == ["continued", "complete"]


def test_online_background_turn_never_uses_backups_or_tools(workspace_client, monkeypatch):
    from app import main

    client = workspace_client
    chat_id = saved()
    backend = Backend("reply")
    backend.backup_providers = [{"base_url": "https://invalid.example"}]
    backend.max_retries = 3
    main.UserSettingsService.get_or_create_workspace_settings_by_id(1)
    with SessionLocal() as db:
        db.query(UserSettings).filter_by(user_id=1).update({"default_agent_type": "online"})
        db.commit()
    monkeypatch.setattr(
        main.UserSettingsService, "create_agent_from_workspace_settings", lambda *_: backend
    )
    monkeypatch.setattr(main, "get_default_agent_context", lambda: None)
    key = enqueue(client, chat_id)
    worker = client.app.state.session_worker
    assert worker.run_due_once()
    assert not backend.backup_providers and not backend.requests[0][1]
    assert backend.max_retries == 1
    assert state(client, chat_id)["items"][0]["id"] == key
    assert state(client, chat_id)["items"][0]["status"] == "completed"


def test_repeat_cap_and_file_context_stays_out_of_draft(workspace_client):
    client = workspace_client
    chat_id = saved([{"user": "--- File: private\n\nUser Query: Just the question", "ai": "Done"}])
    result = client.post(f"{ROOT}/{chat_id}/branch", json={"mode": "edit", "position": 1})
    assert result.json()["draft"] == "Just the question"
    assert not get_chat_history(result.json()["chat_id"])
    key = enqueue(client, chat_id, interval_seconds=60)
    with SessionLocal() as db:
        db.get(QueuedTurn, key).completed = session_queue.MAX_OCCURRENCES - 1
        db.commit()
    worker = client.app.state.session_worker
    worker.dispatch = lambda *_: iter([ChatStreamEvent("final", {})])
    assert worker.run_due_once()
    item = state(client, chat_id)["items"][0]
    assert item["completed"] == session_queue.MAX_OCCURRENCES and item["status"] == "completed"
    make_due(key)
    assert not worker.run_due_once()
