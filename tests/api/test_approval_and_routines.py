import datetime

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
        {"name": "BadTz", "prompt": "Work", "cron_expression": "0 9 * * *", "timezone": "Mars/Phobos"},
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
    assert workspace_client.delete(f"/api/v1/routines/{blank_cron.json()['routine_id']}").status_code == 200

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
