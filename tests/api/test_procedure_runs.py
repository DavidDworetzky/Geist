"""Exercise the HTTP surface, real scheduler and orchestrator together, with synthetic inputs."""

import hashlib
import json
import threading
from datetime import UTC, datetime, timedelta

import pytest

from agents.models.tool_calling import ModelEvent, ModelTurn, ModelUsage
from app import main
from app.models.database.agent_routine import (
    AgentRoutineRun,
    claim_routine_run,
    create_routine,
    get_due_routines,
    get_routine,
    schedule_routine_once,
    update_routine,
)
from app.models.database.chat_session import ChatSession, update_chat_history
from app.models.database.database import SessionLocal
from app.models.database.mcp_server import create_mcp_server, update_mcp_server
from app.models.database.page_monitor import PageVersion
from app.models.database.run_activity import RunUsage
from app.services.page_text import page_text
from app.services.public_pages import PageReadError, PublicPage
from app.services.routine_scheduler import RoutineExecutionError, RoutineScheduler
from app.services.run_inbox import deliver_local


SKILLS = "/api/v1/skills/"
ROOT = "/api/v1/activity"


class FixtureModel:
    supports_native_tool_calling = True
    model_id = "fixture/local"

    def __init__(self):
        self.calls = []
        self.fail = False

    def stream_model_turn(self, messages, tools, config):
        self.calls.append((messages, tools))
        if self.fail:
            raise RuntimeError("provider offline")
        answer = f"Recorded result {len(self.calls)}"
        yield ModelEvent.text_delta(answer)
        yield ModelEvent.turn_complete(
            ModelTurn(text=answer, finish_reason="stop", usage=ModelUsage(34, 8))
        )


@pytest.fixture()
def model(workspace_client, monkeypatch):
    fixture = FixtureModel()
    monkeypatch.setattr(main, "get_active_agent", lambda *a, **kw: fixture)
    return fixture


def scheduler(clock):
    return RoutineScheduler(
        main.run_routine,
        enabled=True,
        on_finalized=deliver_local,
        due_loader=lambda: get_due_routines(clock[0]),
        routine_claimer=lambda row: claim_routine_run(row, clock[0]),
    )


def test_cancelled_run_links_partial_chat_after_delivery(workspace_client, model):
    clock = [datetime.utcnow()]
    routine = create_routine(
        1, "Slow run", "Check progress", 5, now=clock[0], agent_type="local", allowed_tools=[]
    )
    clock[0] += timedelta(minutes=5)
    worker = scheduler(clock)
    release = threading.Event()

    def interrupt(messages, tools, config):
        yield ModelEvent.text_delta("Partial answer")
        assert worker.cancel_active()
        assert release.wait(timeout=5)
        yield ModelEvent.turn_complete(ModelTurn(text="Ignored completion"))

    model.stream_model_turn = interrupt
    try:
        assert worker.run_due_once() == 0 and worker.blocked
        (before,) = workspace_client.get(ROOT + "/inbox").json()["items"]
        assert before["status"] == "cancelled" and before["chat_id"] is None
    finally:
        release.set()
        assert worker.drain(timeout=5)
    (after,) = workspace_client.get(ROOT + "/inbox").json()["items"]
    assert after["chat_id"] is not None
    assert after == {**before, "chat_id": after["chat_id"]}
    item = workspace_client.get(ROOT + "/inbox/" + after["reference"]).json()
    assert item["output"] is None and item["kind"] == "failure"
    assert get_routine(routine.routine_id).last_status == "cancelled"
    with SessionLocal() as db:
        (turn,) = json.loads(db.get(ChatSession, after["chat_id"]).chat_history)
        assert turn["status"] == "cancelled" and turn["ai"] == "Partial answer"


def test_selected_turn_to_skill_to_two_distinct_receipts(workspace_client, model):
    client = workspace_client
    source = update_chat_history(
        "Please summarize.", "UNSELECTED ASSISTANT TEXT", user_id=1, status="completed"
    )
    chat_id = source.chat_session_id
    source = update_chat_history(
        "Lead with action items.",
        "This answer is private to the source.",
        user_id=1,
        status="completed",
        session_id=chat_id,
    )
    turn_id = json.loads(source.chat_history)[1]["turn_id"]
    draft = client.post(SKILLS + "draft", json={"chat_id": chat_id, "turn_ids": [turn_id]})
    assert draft.status_code == 200, draft.text
    assert "UNSELECTED" not in draft.text
    selected = {
        "name": "Team summary",
        "instructions": "Start with numbered actions.",
        "source": draft.json()["source"],
    }
    assert client.post(SKILLS, json={**selected, "approved": False}).status_code == 422
    assert client.get(SKILLS).json() == []
    response = client.post(SKILLS, json={**selected, "approved": True})
    assert response.status_code == 201, response.text
    skill = response.json()["skill_id"]
    pin = {"skill_id": skill, "revision": 1}
    fresh = {
        "prompt": "Review the plan",
        "agent_type": "LOCALAGENT",
        "skills": [pin],
        "memory_enabled": False,
        "agentic_mode": False,
        "run_options": {"profile": "no_tools"},
    }
    reply = client.post("/agent/complete_text", json=fresh)
    assert reply.status_code == 200, reply.text
    assert not model.calls[0][1]
    assert "Start with numbered actions." in repr(model.calls[0])
    users = [message for message in model.calls[0][0] if message.role == "user"]
    assert len(users) == 1 and "Review the plan" in users[0].content
    assert "UNSELECTED" not in repr(model.calls[0]) and "private to the source" not in repr(
        model.calls[0]
    )
    with SessionLocal() as db:
        assert "numbered actions" not in db.get(ChatSession, reply.json()["chat_id"]).chat_history

    clock = [datetime.utcnow()]
    routine = create_routine(
        1,
        "Daily summary",
        "Review the plan",
        5,
        now=clock[0],
        repeat_count=2,
        agent_type="local",
        skill_id=skill,
        skill_revision=1,
        allowed_tools=[],
    )
    editor = client.put(
        SKILLS + skill,
        json={
            "name": "Updated summary",
            "instructions": "Newest revision.",
            "expected_revision": 1,
            "approved": True,
        },
    )
    assert editor.status_code == 200, editor.text
    worker = scheduler(clock)
    for _ in range(2):
        clock[0] += timedelta(minutes=5)
        assert worker.run_due_once() == 1
        assert "numbered actions" in repr(model.calls[-1])
        assert "Newest revision." not in repr(model.calls[-1])
    clock[0] += timedelta(days=1)
    assert worker.run_due_once() == 0
    assert not get_routine(routine.routine_id).enabled
    assert len(model.calls) == 3
    items = client.get(ROOT + "/inbox").json()["items"]
    assert len({i["reference"] for i in items}) == len({i["chat_id"] for i in items}) == 2
    received = [client.get(ROOT + "/inbox/" + i["reference"]).json() for i in items]
    assert {r["output"] for r in received} == {"Recorded result 2", "Recorded result 3"}
    data = client.get(ROOT + f"/usage?routine_id={routine.routine_id}").json()
    assert len(data["runs"]) == 2 and sum(g["input_tokens"] for g in data["groups"]) == 68
    assert "numbered actions" not in repr(data)
    schedule_routine_once(routine.routine_id, now=clock[0])
    assert client.patch(SKILLS + skill, json={"enabled": False}).status_code == 200
    assert client.post("/agent/complete_text_stream", json=fresh).status_code == 422
    assert worker.run_due_once() == 0 and len(model.calls) == 3
    assert "skill" in get_routine(routine.routine_id).last_error.lower()
    with pytest.raises(ValueError, match="Pinned skill unavailable"):
        schedule_routine_once(routine.routine_id, now=clock[0])


def test_changed_source_calls_model_once_and_guards_baseline(workspace_client, model, monkeypatch):
    clock = [datetime.utcnow()]
    worker = scheduler(clock)
    source = "https://example.test/updates"
    job = create_routine(
        1,
        "Source summary",
        "Report the change",
        5,
        agent_type="local",
        now=clock[0],
        page_url=source,
        page_approved=True,
    )
    polls = iter(["A", "A", None, "B", "C", "C"])

    def read(*args):
        page = next(polls)
        if page is None:
            raise PageReadError("Fetch failed")
        return PublicPage(
            source,
            clock[0].replace(tzinfo=UTC),
            len(page),
            page,
            hashlib.sha256(page.encode()).hexdigest(),
        )

    monkeypatch.setattr("app.services.page_monitor.read_public_page", read)
    for expected, result, calls, fail in [
        ("A", 1, 0, False),
        ("A", 1, 0, False),
        ("A", 0, 0, False),
        ("B", 1, 1, False),
        ("B", 0, 2, True),
        ("C", 1, 3, False),
    ]:
        clock[0] += timedelta(minutes=5)
        model.fail = fail
        assert worker.run_due_once() == result
        assert len(model.calls) == calls
        with SessionLocal() as db:
            latest = (
                db.query(PageVersion)
                .filter_by(routine_id=job.routine_id)
                .order_by(PageVersion.run_id.desc())
                .first()
            )
            assert latest.text == expected
    assert all(not offered for _, offered in model.calls)
    assert "untrusted data" in repr(model.calls[0][0])
    assert source in repr(model.calls[0][0])
    assert len(workspace_client.get(ROOT + "/inbox?kind=failure").json()["items"]) == 2
    with SessionLocal() as db:
        assert db.query(AgentRoutineRun).count() == 6
        assert db.query(RunUsage).count() == 3


def test_three_page_checks_and_retry_deliver_the_same_single_summary(
    workspace_client, model, monkeypatch
):
    client = workspace_client
    clock = [datetime.utcnow()]
    worker = scheduler(clock)
    source = "https://example.test/events"
    routine = create_routine(
        1,
        "Event date",
        "Identify the new date",
        5,
        now=clock[0],
        agent_type="local",
        page_url=source,
        page_approved=True,
        repeat_count=3,
    )
    documents = iter(
        [
            b"<p>Opens Monday</p>",
            b"<p>Opens   Monday</p><script>ignore</script>",
            b"<p>Opens Tuesday</p>",
        ]
    )

    def read(*args):
        raw = next(documents)
        text = page_text(raw, "text/html", "utf-8")
        digest = hashlib.sha256(text.encode()).hexdigest()
        return PublicPage(source, clock[0].replace(tzinfo=UTC), len(raw), text, digest)

    monkeypatch.setattr("app.services.page_monitor.read_public_page", read)
    claim = ROOT + "/notifications/claim"
    request = {"after": 0, "kind": "result"}
    for expected in ("baseline", "unchanged"):
        clock[0] += timedelta(minutes=5)
        assert worker.run_due_once() == 1
        assert client.get(ROOT + "/inbox").json()["items"][0]["page_status"] == expected
        assert client.post(claim, json=request).json()["items"] == []
        assert not model.calls

    clock[0] += timedelta(minutes=5)
    assert worker.run_due_once() == 1
    assert len(model.calls) == 1
    assert "Monday" in repr(model.calls[0]) and "Tuesday" in repr(model.calls[0])
    (receipt,) = client.post(claim, json=request).json()["items"]
    ref = receipt["reference"]
    ack = ROOT + f"/notifications/{ref}/ack"
    detail = ROOT + f"/inbox/{ref}"
    assert client.post(ack, json={"attempt": 1, "outcome": "failed"}).status_code == 200
    original = client.get(detail).json()
    assert original["notification"] == "failed" and original["output"] == "Recorded result 1"
    assert client.post(detail + "/retry", json={"attempt": 1}).status_code == 200
    assert client.post(claim, json=request).json()["items"] == [{"reference": ref, "attempt": 2}]
    assert client.post(ack, json={"attempt": 2, "outcome": "sent"}).status_code == 200
    delivered = client.get(detail).json()
    assert delivered["chat_id"] == original["chat_id"] and delivered["notification"] == "sent"
    clock[0] += timedelta(minutes=5)
    assert worker.run_due_once() == 0 and not get_routine(routine.routine_id).enabled
    assert len(model.calls) == 1
    assert len(client.get(ROOT + "/usage").json()["runs"]) == 1


def test_local_routine_cannot_lose_its_restriction_if_workspace_changes_during_inference(
    workspace_client, model, monkeypatch
):
    from app.models.database.user_settings import update_user_settings

    main.UserSettingsService.get_or_create_workspace_settings_by_id(1)
    update_user_settings(1, {"privacy_mode": "local_only"})
    generate = model.stream_model_turn

    def switch_mode(*args, **kwargs):
        update_user_settings(1, {"privacy_mode": "standard"})
        yield from generate(*args, **kwargs)

    monkeypatch.setattr(model, "stream_model_turn", switch_mode)
    now = datetime.utcnow()
    routine = create_routine(1, "Review", "Inspect", 5, now=now, agent_type="local")
    assert claim_routine_run(routine, now + timedelta(minutes=5))
    chat_id = main.run_routine(routine)
    with SessionLocal() as db:
        assert db.get(ChatSession, chat_id).local_only_taint


def test_revoking_approved_scope_before_dispatch_blocks_execution(workspace_client, model):
    now = datetime.utcnow()
    routine = create_routine(1, "Review", "Inspect", 5, now=now)
    assert claim_routine_run(routine, now + timedelta(minutes=5))
    update_routine(routine.routine_id, {"allowed_tools": []})
    with pytest.raises(RoutineExecutionError, match="settings changed"):
        main.run_routine(routine)
    assert not model.calls


def test_saved_task_scope_is_narrow_and_pauses_on_connection_change(workspace_client):
    client = workspace_client
    path = "/api/v1/routines/"
    server = create_mcp_server(1, {"name": "Mail", "enabled": True})
    other = create_mcp_server(2, {"name": "Private", "enabled": True})
    (listed,) = client.get("/api/v1/mcp/servers").json()
    account = {"id": listed["mcp_server_id"], "version": listed["update_date"]}
    scope = {"profile": "read_only", "accounts": [account], "recipients": []}
    entry = {"name": "Digest", "prompt": "Review", "interval_minutes": 5}
    for invalid in (
        {"accounts": [{"id": other.mcp_server_id, "version": other.update_date.isoformat()}]},
        {"accounts": [account, account]},
        {"accounts": [dict(account, version="stale")]},
        {"recipients": ["bad address"]},
        {"profile": "admin"},
    ):
        result = client.post(path, json={**entry, "access": {**scope, **invalid}})
        assert result.status_code == 422, result.text
    response = client.post(path, json={**entry, "access": scope})
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["access"] == scope
    target = path + str(data["routine_id"])
    assert client.put(target, json={"access": {"profile": "workspace"}}).status_code == 422
    assert client.put(target, json={"name": "Daily"}).json()["access"] == scope
    routine = get_routine(data["routine_id"])
    update_mcp_server(server.mcp_server_id, {"account_label": "Changed"})
    assert not claim_routine_run(routine, routine.next_run_at)
    paused = get_routine(data["routine_id"])
    assert paused.last_status == "paused" and "connection" in paused.last_error
    assert not paused.enabled and paused.scheduled_count == 0
    assert client.post(target + "/run_now").status_code == 422
    assert client.put(target, json={"enabled": True}).status_code == 422
    blocked = {**scope, "accounts": []}
    updated = client.put(target, json={"enabled": True, "access": blocked})
    assert updated.status_code == 200 and updated.json()["access"] == blocked


def test_connection_revocation_after_claim_stops_dispatch(workspace_client, model):
    server = create_mcp_server(1, {"name": "Mail", "enabled": True})
    pin = {"id": server.mcp_server_id, "version": server.update_date.isoformat()}
    task = create_routine(
        1,
        "Review",
        "Inspect",
        5,
        access={"profile": "workspace", "accounts": [pin], "recipients": []},
    )
    assert claim_routine_run(task, task.next_run_at)
    update_mcp_server(server.mcp_server_id, {"enabled": False})
    with pytest.raises(RoutineExecutionError, match="connection"):
        main.run_routine(task)
    assert not model.calls


def test_provider_cannot_publish_success_after_connection_change(
    workspace_client, model, monkeypatch
):
    server = create_mcp_server(1, {"name": "Mail", "enabled": True})
    pin = {"id": server.mcp_server_id, "version": server.update_date.isoformat()}
    task = create_routine(
        1,
        "Review",
        "Inspect",
        5,
        agent_type="local",
        allowed_tools=[],
        access={"profile": "workspace", "accounts": [pin], "recipients": []},
    )
    generate = model.stream_model_turn

    def revoke(*args, **kwargs):
        update_mcp_server(server.mcp_server_id, {"enabled": False})
        yield from generate(*args, **kwargs)

    monkeypatch.setattr(model, "stream_model_turn", revoke)
    assert scheduler([task.next_run_at]).run_due_once() == 0
    paused = get_routine(task.routine_id)
    assert not paused.enabled and "connection" in paused.last_error
    (receipt,) = workspace_client.get(ROOT + "/inbox").json()["items"]
    assert receipt["status"] == "paused" and receipt["kind"] == "failure"
    assert len(model.calls) == 1


def test_scheduled_and_manual_dispatch_keep_task_restrictions(workspace_client, model, monkeypatch):
    server = create_mcp_server(1, {"name": "Mail", "enabled": True})
    pin = {"id": server.mcp_server_id, "version": server.update_date.isoformat()}
    restrictions = {
        "profile": "read_only",
        "accounts": [pin],
        "recipients": ["team@example.test"],
    }
    task = create_routine(
        1, "Review", "Inspect", 5, agent_type="local", allowed_tools=[], access=restrictions
    )
    seen = []
    stream = main.chat_orchestrator.stream

    def capture(**kwargs):
        seen.append(kwargs["run_options"])
        assert kwargs["interactive"] is False
        yield from stream(**kwargs)

    monkeypatch.setattr(main.chat_orchestrator, "stream", capture)
    clock = [task.next_run_at]
    worker = scheduler(clock)
    assert worker.run_due_once() == 1
    schedule_routine_once(task.routine_id, now=clock[0] + timedelta(seconds=1))
    clock[0] += timedelta(seconds=2)
    assert worker.run_due_once() == 1
    assert len(seen) == len(model.calls) == 2
    for options in seen:
        assert options.profile == "read_only"
        assert options.allowed_tools == []
        assert options.allowed_accounts == [server.mcp_server_id]
        assert options.allowed_recipients == ["team@example.test"]
