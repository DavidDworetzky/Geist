import datetime
import threading

from app.models.database.database import SessionLocal


def test_approval_http_owner_deadline_and_decision_contract(workspace_client):
    from app import main

    approvals = main.tool_approval_registry
    for call, owner, timeout in [("own", 1, 30), ("foreign", 2, 30), ("expired", 1, 0)]:
        approvals.request(
            "run",
            call,
            "test.tool",
            workspace_id=owner,
            arguments_fingerprint="args",
            definition_fingerprint="definition",
            timeout_seconds=timeout,
        )
    url = "/agent/runs/run/tool_approval"
    assert (
        workspace_client.post(url, json={"call_id": "own", "decision": "always"}).status_code == 422
    )
    assert (
        workspace_client.post(url, json={"call_id": "own", "decision": "invalid"}).status_code
        == 422
    )
    assert (
        workspace_client.post(url, json={"call_id": "foreign", "decision": "approve"}).status_code
        == 404
    )
    assert (
        workspace_client.post(url, json={"call_id": "expired", "decision": "approve"}).status_code
        == 404
    )
    assert (
        workspace_client.post(url, json={"call_id": "own", "decision": "approve"}).status_code
        == 200
    )
    assert (
        workspace_client.post(url, json={"call_id": "own", "decision": "approve"}).status_code
        == 404
    )
    assert (
        workspace_client.post(
            url,
            headers={"Authorization": "invalid"},
            json={"call_id": "own", "decision": "approve"},
        ).status_code
        == 401
    )


def test_overdue_routine_outcome_is_unknown_without_replaying_or_rewriting_claim(workspace_client):
    from app.models.database.agent_routine import AgentRoutine, create_routine, get_routine

    routine = create_routine(1, "Interrupted", "Work", 60, enabled=False)
    with SessionLocal() as session:
        session.query(AgentRoutine).filter_by(routine_id=routine.routine_id).update(
            {
                "last_status": "running",
                "last_run_at": datetime.datetime(2000, 1, 1),
            }
        )
        session.commit()
    response = workspace_client.get("/api/v1/routines/")
    assert response.status_code == 200
    item = response.json()[0]
    assert item["last_status"] == "outcome_unknown"
    assert item["next_run_at"] is None
    assert get_routine(routine.routine_id).last_status == "running"


def test_restart_uses_claim_deadlines_in_routines_and_history_before_inbox_read(
    workspace_client, monkeypatch
):
    from app.models.database.agent_routine import (
        claim_routine_run,
        create_routine,
        get_routine,
        list_routine_runs,
    )

    now = datetime.datetime.utcnow()
    expected = {}
    for name, age, timeout, status in (
        ("Interrupted", 120, 5, "outcome_unknown"),
        ("Still within budget", 120, 900, "running"),
        ("Finalizing", 32, 30, "running"),
    ):
        started = now - datetime.timedelta(seconds=age)
        item = create_routine(
            1,
            name,
            "Work",
            5,
            now=started - datetime.timedelta(minutes=5),
            timeout_seconds=timeout,
            repeat_count=1,
        )
        assert claim_routine_run(item, now=started)
        expected[item.routine_id] = status

    # Neither a shorter nor a longer replacement timeout changes an existing claim.
    for timeout in (1, 3600):
        monkeypatch.setattr(
            workspace_client.app.state.routine_scheduler, "run_timeout_seconds", timeout
        )
        items = workspace_client.get("/api/v1/routines/").json()
        assert {row["routine_id"]: row["last_status"] for row in items} == expected
        for key, status in expected.items():
            [row] = workspace_client.get(f"/api/v1/routines/{key}/runs").json()
            assert row["status"] == status
            assert get_routine(key).last_status == "running"
            [stored] = list_routine_runs(key, 1)
            assert stored.status == "running" and stored.finished_at is None


def test_routine_http_ownership_validation_and_disabled_run_now(workspace_client):
    from app.models.database.agent_routine import create_routine

    foreign = create_routine(2, "Other", "Private", 60)
    response = workspace_client.post(
        "/api/v1/routines/", json={"name": "Test", "prompt": "Work", "enabled": False}
    )
    assert response.status_code == 200
    routine = response.json()
    assert routine["user_id"] == 1
    path = f"/api/v1/routines/{routine['routine_id']}"
    assert workspace_client.put(path, json={"user_id": 2}).status_code == 422
    assert workspace_client.put(path, json={"prompt": None}).status_code == 422
    for method, suffix, payload in [
        ("put", "", {"name": "Steal"}),
        ("delete", "", None),
        ("post", "/run_now", None),
    ]:
        kwargs = {"json": payload} if payload else {}
        assert (
            workspace_client.request(
                method, f"/api/v1/routines/{foreign.routine_id}{suffix}", **kwargs
            ).status_code
            == 404
        )
    queued = workspace_client.post(path + "/run_now").json()
    assert queued["run_once_requested"] is True and queued["enabled"] is False
    listed = workspace_client.get("/api/v1/routines/").json()
    assert [entry["routine_id"] for entry in listed] == [routine["routine_id"]]
    assert listed[0]["last_status"] is None
    assert workspace_client.delete(path).status_code == 200


def test_routine_cron_validation_model_choice_and_runs_endpoint(workspace_client):
    from app.models.database.agent_routine import (
        AgentRoutineRun,
        claim_routine_run,
        create_routine,
        finish_routine_run,
        schedule_routine_once,
    )
    from app.models.database.chat_session import ChatSession

    # Impossible calendar date (Feb 30), sub-5-minute cron, invalid syntax, unknown timezone,
    # and mismatched agent_type/model return 422.
    for bad_payload in (
        {"name": "Feb30", "prompt": "Work", "cron_expression": "0 9 30 2 *", "enabled": False},
        {"name": "Apr31", "prompt": "Work", "cron_expression": "0 9 31 4 *"},
        {"name": "TooFast", "prompt": "Work", "cron_expression": "* * * * *"},
        {"name": "BadCron", "prompt": "Work", "cron_expression": "not a cron"},
        {
            "name": "BadTz",
            "prompt": "Work",
            "cron_expression": "0 9 * * *",
            "timezone": "Mars/Phobos",
        },
        {
            "name": "Mismatch",
            "prompt": "Work",
            "agent_type": "local",
            "model": "gpt-4o-mini",
        },
        {
            "name": "UnknownOnline",
            "prompt": "Work",
            "agent_type": "online",
            "model": "nonexistent-online-model",
        },
    ):
        assert workspace_client.post("/api/v1/routines/", json=bad_payload).status_code == 422

    # Empty/whitespace cron_expression normalizes cleanly to None (interval mode).
    blank_cron = workspace_client.post(
        "/api/v1/routines/",
        json={
            "name": "Interval with blank cron",
            "prompt": "Work",
            "interval_minutes": 30,
            "cron_expression": "   ",
            "enabled": False,
        },
    )
    assert blank_cron.status_code == 200
    assert blank_cron.json()["cron_expression"] is None
    assert (
        workspace_client.delete(f"/api/v1/routines/{blank_cron.json()['routine_id']}").status_code
        == 200
    )

    created = workspace_client.post(
        "/api/v1/routines/",
        json={
            "name": "Weekday briefing",
            "prompt": "Summarize priorities",
            "cron_expression": "0 9 * * 1-5",
            "timezone": "America/Chicago",
            "agent_type": "online",
            "model": "gpt-4o-mini",
        },
    )
    assert created.status_code == 200
    body = created.json()
    assert body["cron_expression"] == "0 9 * * 1-5"
    assert body["timezone"] == "America/Chicago"
    assert body["agent_type"] == "online"
    assert body["model"] == "gpt-4o-mini"
    assert body["next_run_at"] is not None

    path = f"/api/v1/routines/{body['routine_id']}"
    # Renaming without changing schedule preserves next_run_at even if same timing is resent.
    renamed = workspace_client.put(
        path,
        json={
            "name": "Morning briefing",
            "cron_expression": "0 9 * * 1-5",
            "timezone": "America/Chicago",
        },
    )
    assert renamed.status_code == 200
    assert renamed.json()["next_run_at"] == body["next_run_at"]

    assert workspace_client.put(path, json={"cron_expression": "0 9 30 2 *"}).status_code == 422
    assert workspace_client.put(path, json={"cron_expression": "* * * * *"}).status_code == 422
    assert workspace_client.put(path, json={"agent_type": "local"}).status_code == 422
    switched = workspace_client.put(
        path,
        json={"cron_expression": "  ", "interval_minutes": 45, "agent_type": None, "model": None},
    )
    assert switched.status_code == 200
    assert switched.json()["cron_expression"] is None
    assert switched.json()["interval_minutes"] == 45
    assert switched.json()["agent_type"] is None
    assert switched.json()["model"] is None

    with SessionLocal() as session:
        session.add(ChatSession(chat_session_id=55, user_id=1, chat_history="[]"))
        session.commit()

    scheduled = schedule_routine_once(body["routine_id"])
    assert scheduled is not None
    assert claim_routine_run(scheduled) is True
    finish_routine_run(scheduled, "succeeded", chat_id=55)

    # Also add an overdue running row to verify outcome_unknown projection on read.
    with SessionLocal() as session:
        session.add(
            AgentRoutineRun(
                routine_id=body["routine_id"],
                user_id=1,
                trigger_type="schedule",
                scheduled_for=datetime.datetime(2000, 1, 1),
                started_at=datetime.datetime(2000, 1, 1),
                status="running",
            )
        )
        session.commit()

    runs_response = workspace_client.get(f"{path}/runs")
    assert runs_response.status_code == 200
    runs = runs_response.json()
    assert len(runs) == 2
    assert runs[0]["status"] == "succeeded"
    assert runs[0]["trigger_type"] == "manual"
    assert runs[0]["chat_id"] == 55
    assert runs[0]["chat_url"] == "/chat/55"
    assert runs[1]["status"] == "outcome_unknown"
    assert runs[1]["error"] is not None

    foreign = create_routine(2, "Foreign", "Private", 60)
    assert workspace_client.get(f"/api/v1/routines/{foreign.routine_id}/runs").status_code == 404


def test_one_time_preview_creation_limits_and_request_validation(workspace_client):
    base = "/api/v1/routines"
    future = (datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=5)).isoformat()
    preview = workspace_client.post(base + "/preview", json={"run_at": future})
    assert preview.status_code == 200
    assert preview.json()["occurrences"] == [future]
    assert workspace_client.get(base + "/").json() == []
    for body in (
        {"run_at": "2000-01-01T12:00Z"},
        {"run_at": "2100-01-01T12:00"},
        {"run_at": future, "repeat_count": 2},
        {"run_at": future, "cron_expression": "0 9 * * *"},
        {"repeat_count": 0},
        {"repeat_count": 10_001},
        {"repeat_count": True},
        {"repeat_count": 1.25},
        {"missed_policy": "all"},
        {"allowed_tools": ["*"]},
        {"allowed_tools": ["tool with spaces"]},
        {"max_turns": 25},
        {"max_tool_calls": -1},
        {"timeout_seconds": 4},
        {"skill_revision": 2},
        {"skill_id": "f" * 32},
        {"approval_status": "approved"},
    ):
        assert (
            workspace_client.post(
                base + "/", json={"name": "Bad", "prompt": "Review", **body}
            ).status_code
            == 422
        ), body
    options = {
        "run_at": future,
        "max_turns": 4,
        "max_tool_calls": 0,
        "timeout_seconds": 45,
        "allowed_tools": [],
        "missed_policy": "skip",
    }
    created = workspace_client.post(
        base + "/", json={"name": "Future", "prompt": "Review", **options}
    )
    assert created.status_code == 200
    result = created.json()
    assert all(result[k] == v for k, v in options.items())
    assert result["next_run_at"] == future and result["repeat_count"] == 1
    path = f"{base}/{result['routine_id']}"
    assert workspace_client.put(path, json={"scheduled_count": 10}).status_code == 422
    assert workspace_client.put(path, json={"max_turns": None}).status_code == 422
    assert workspace_client.put(path, json={"run_at": "2000-01-01T12:00Z"}).status_code == 422
    updated = workspace_client.put(path, json={"allowed_tools": ["docs.find"]})
    assert updated.json()["allowed_tools"] == ["docs.find"]
    assert workspace_client.put(path, json={"allowed_tools": None}).json()["allowed_tools"] is None


def test_suggestion_review_is_workspace_scoped_and_single_use(workspace_client):
    from app.models.database.agent_routine import create_routine

    base = "/api/v1/routines"
    path = base + "/suggestions"
    other = create_routine(2, "Foreign", "Private", suggestion=True)
    suggestion = workspace_client.post(
        path, json={"name": "Digest", "prompt": "Review", "enabled": True}
    ).json()
    assert suggestion["approval_status"] == "pending" and suggestion["next_run_at"] is None
    assert not suggestion["enabled"]
    assert workspace_client.get(path).json() == [suggestion]
    assert workspace_client.get(base + "/").json() == []
    identifier = suggestion["routine_id"]
    assert workspace_client.post(f"{base}/{identifier}/run_now").status_code == 404
    assert workspace_client.put(f"{base}/{identifier}", json={"enabled": True}).status_code == 404
    for decision in ("accept", "dismiss"):
        assert workspace_client.post(f"{path}/{other.routine_id}/{decision}").status_code == 404
    accepted = workspace_client.post(f"{path}/{identifier}/accept").json()
    assert accepted["enabled"] and accepted["approval_status"] == "approved"
    assert accepted["next_run_at"] and workspace_client.get(path).json() == []
    assert workspace_client.post(f"{path}/{identifier}/accept").status_code == 404
    again = workspace_client.post(path, json={"name": "Other", "prompt": "Review"}).json()
    assert workspace_client.post(f"{path}/{again['routine_id']}/dismiss").status_code == 200
    assert workspace_client.post(f"{path}/{again['routine_id']}/accept").status_code == 404
    assert len(workspace_client.get(base + "/").json()) == 1


def test_scheduler_controls_authentication_workspace_and_health(workspace_client, monkeypatch):
    from app.models.database.agent_routine import create_routine
    from app.services.routine_scheduler import RoutineScheduler

    base = "/api/v1/routines/scheduler"
    create_routine(2, "Other", "Private", interval_minutes=5)
    due = create_routine(1, "Mine", "Review", interval_minutes=90)
    scheduler = RoutineScheduler(lambda *_: None, enabled=True)
    monkeypatch.setattr(workspace_client.app.state, "routine_scheduler", scheduler)
    for route in ("health", "pause", "resume", "cancel", "drain"):
        assert (
            workspace_client.request(
                "GET" if route == "health" else "POST",
                base + "/" + route,
                headers={"Authorization": "invalid"},
            ).status_code
            == 401
        )
    response = workspace_client.get(base + "/health")
    assert response.status_code == 200
    status = response.json()
    assert (
        datetime.datetime.fromisoformat(status["next_due_at"]).replace(tzinfo=None)
        == due.next_run_at
    )
    assert status["version"] == 1
    assert status["enabled"] and not status["running"] and status["active_run_id"] is None
    assert workspace_client.post(base + "/pause").json()["paused"]
    assert not workspace_client.post(base + "/resume").json()["paused"]
    assert workspace_client.post(base + "/drain?timeout_seconds=0").json()["paused"]
    assert workspace_client.post(base + "/drain?timeout_seconds=31").status_code == 422
    assert workspace_client.post(base + "/cancel").status_code == 422


def test_cancellation_requires_the_displayed_run_id(workspace_client, monkeypatch):
    from app.models.database.agent_routine import create_routine, list_routine_runs
    from app.services.routine_scheduler import RoutineScheduler

    entered = threading.Event()
    stopped = threading.Event()

    def worker(item, cancellation):
        entered.set()
        if cancellation.wait(timeout=5):
            stopped.set()

    routine = create_routine(
        1, "Current", "Work", 5, now=datetime.datetime.utcnow() - datetime.timedelta(minutes=6)
    )
    scheduler = RoutineScheduler(worker, enabled=True, poll_interval_seconds=3600)
    monkeypatch.setattr(workspace_client.app.state, "routine_scheduler", scheduler)
    base = "/api/v1/routines/scheduler"
    try:
        scheduler.start()
        assert entered.wait(timeout=2)
        active = workspace_client.get(base + "/health").json()["active_run_id"]
        assert active is not None
        assert workspace_client.post(base + "/cancel").status_code == 422
        assert workspace_client.post(base + "/cancel?run_id=0").status_code == 422
        stale = workspace_client.post(base + f"/cancel?run_id={active + 1}")
        assert stale.json()["active_run_id"] == active and not stopped.is_set()
        assert workspace_client.post(base + f"/cancel?run_id={active}").status_code == 200
        assert stopped.wait(timeout=2) and scheduler.drain(timeout=2)
        [run] = list_routine_runs(routine.routine_id, 1)
        assert run.status == "cancelled" and run.run_id == active
    finally:
        scheduler.stop()
