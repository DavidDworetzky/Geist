import datetime
from concurrent.futures import ThreadPoolExecutor

from app.models.database.agent_routine import AgentRoutineRun, create_routine
from app.models.database.database import SessionLocal
from app.models.database.run_activity import RoutineDelivery, RunUsage
from app.services.run_inbox import deliver_local


ROOT = "/api/v1/activity"
DEVICE = ROOT + "/notifications/device"


def test_desktop_routes_alerts_across_local_profiles_without_account_data(workspace_client):
    from app.models.database.agent_profile import available_profiles

    client = workspace_client
    key = client.post("/api/v1/profiles/", json={"name": "Research"}).json()["key"]
    work = available_profiles()[1]
    other = occurrence(owner=2)
    deliver_local(other)
    own = occurrence(owner=work.workspace_id)
    deliver_local(own)
    with SessionLocal() as db:
        foreign_ref = db.query(RoutineDelivery).filter_by(run_id=other).one().reference
        ref = db.query(RoutineDelivery).filter_by(run_id=own).one().reference
    body = {"after": 0, "kind": "result", "limit": 1}
    claim = client.post(DEVICE + "/claim", json=body)
    assert claim.json() == {"items": [{"reference": ref, "attempt": 1}]}
    assert client.post(DEVICE + "/claim", json=body).json()["items"] == []
    assert client.get(DEVICE + f"/{foreign_ref}/access").status_code == 404
    assert client.get(DEVICE + f"/{ref}/access").json() == {"available": True, "profile": key}
    assert client.get(ROOT + f"/inbox/{ref}").status_code == 404
    assert client.get(ROOT + f"/inbox/{ref}", headers={"X-Geist-Profile": key}).status_code == 200
    ack = {"attempt": 1, "outcome": "sent"}
    assert client.post(DEVICE + f"/{ref}/ack", json=ack).json() == {"notification": "sent"}
    assert client.post(DEVICE + f"/{ref}/ack", json=ack).status_code == 409


def test_native_status_is_redacted_and_queue_controls_are_scoped(workspace_client):
    from app.models.database.agent_profile import available_profiles
    from app.models.database.chat_session import update_chat_history

    client = workspace_client
    key = client.post("/api/v1/profiles/", json={"name": "Research"}).json()["key"]
    owner = available_profiles()[1].workspace_id
    chat = update_chat_history("Source", "Answer", user_id=owner, memory_enabled=False)
    headers = {"X-Geist-Profile": key}
    queue = f"/api/v1/sessions/{chat.chat_session_id}/queue"
    payload = {"prompt": "Private question", "expires_in": 180}
    assert client.post(queue, json=payload, headers=headers).status_code == 201
    status = client.get(DEVICE + "/scheduler/health")
    assert status.status_code == 200, status.text
    assert status.headers["cache-control"] == "no-store"
    assert "Research" not in status.text and "Private" not in status.text and key not in status.text
    work = status.json()["work"]
    assert work["profiles"] == 2 and work["queue"]["queued"] == 1
    for command in ("pause", "resume", "drain"):
        path = "/api/v1/routines/scheduler/" + command
        assert client.post(path, headers=headers).status_code == 403
    assert client.get("/api/v1/routines/scheduler/health", headers=headers).status_code == 200
    for selector in (headers, {"Origin": "http://127.0.0.1"}, {"Sec-Fetch-Site": "same-origin"}):
        assert client.get(DEVICE + "/scheduler/health", headers=selector).status_code == 403
    control = DEVICE + "/control"
    assert client.post(control, json={"action": "run"}).status_code == 422
    assert client.post(control, json={"action": "wake", "input": "ignored"}).status_code == 422
    for action, paused in (("pause_queue", True), ("wake", True), ("resume_queue", False)):
        result = client.post(control, json={"action": action}).json()
        assert result["work"]["queue"]["paused"] is paused
    assert (
        client.post(control, json={"action": "cancel_queue"}).json()["work"]["queue"]["queued"] == 0
    )


def test_desktop_drain_holds_prompt_claims_before_waiting_for_routines(
    workspace_client, monkeypatch
):
    from app.models.database.chat_session import update_chat_history

    client = workspace_client
    chat = update_chat_history("Source", "Answer", user_id=1, memory_enabled=False)
    queue = f"/api/v1/sessions/{chat.chat_session_id}/queue"
    assert client.post(queue, json={"prompt": "Hold this", "expires_in": 180}).status_code == 201
    worker = client.app.state.session_worker
    observed = []

    def drain(timeout):
        observed.append((timeout, worker.run_due_once(), worker.summary(1)["queued"]))

    monkeypatch.setattr(client.app.state.routine_scheduler, "drain", drain)
    health = client.post(DEVICE + "/scheduler/drain?timeout_seconds=3").json()
    assert health["work"]["queue"]["paused"]
    assert observed == [(3, False, 1)]


def test_device_api_requires_managed_operator(workspace_client, monkeypatch):
    monkeypatch.delenv("GEIST_OPERATOR_TOKEN", raising=False)
    monkeypatch.delenv("GEIST_OPERATOR_TOKEN_FILE", raising=False)
    assert workspace_client.get(DEVICE + "/scheduler/health").status_code == 403
    assert workspace_client.post(DEVICE + "/shutdown").status_code == 403


def test_desktop_shutdown_attempts_every_stop_and_reports_unknown_outcome(
    workspace_client, monkeypatch
):
    from app.services.execution.processes import process_manager

    calls = []
    state = workspace_client.app.state

    def processes():
        calls.append("processes")
        return {"orphaned": 1}

    monkeypatch.setattr(process_manager, "shutdown", processes)
    monkeypatch.setattr(state.connections, "shutdown", lambda: calls.append("connections"))
    monkeypatch.setattr(state.session_worker, "stop", lambda: calls.append("queue"))

    def stop_browsers():
        calls.append("browsers")
        return 2

    monkeypatch.setattr(state.browser_sessions, "shutdown", stop_browsers)
    monkeypatch.setattr(state.browser_sessions, "stop_all", lambda: 2)
    control = workspace_client.post(DEVICE + "/control", json={"action": "stop_browsers"})
    assert control.status_code == 503
    stopped = workspace_client.post(DEVICE + "/shutdown")
    assert stopped.json() == {"version": 1, "orphaned": 3}
    assert sorted(calls) == ["browsers", "connections", "processes", "queue"]

    def unconfirmed():
        raise RuntimeError("sensitive worker output")

    calls.clear()
    with monkeypatch.context() as failing:
        failing.setattr(process_manager, "shutdown", unconfirmed)
        failure = workspace_client.post(DEVICE + "/shutdown")
    assert failure.status_code == 503 and "sensitive" not in failure.text
    assert sorted(calls) == ["browsers", "connections", "queue"]


def occurrence(status="succeeded", owner=1):
    routine = create_routine(owner, "Evening review", "Private request", 60)
    now = datetime.datetime.utcnow()
    with SessionLocal() as session:
        run = AgentRoutineRun(
            user_id=owner,
            routine_id=routine.routine_id,
            scheduled_for=now,
            status=status,
            finished_at=now if status != "running" else None,
            error="Test failure" if status == "failed" else None,
        )
        session.add(run)
        session.flush()
        key = run.run_id
        session.commit()
        return key


def test_inbox_survives_missed_callback_and_rechecks_ownership(workspace_client):
    client = workspace_client
    foreign = occurrence(owner=2)
    deliver_local(foreign)
    with SessionLocal() as db:
        ref = db.query(RoutineDelivery).filter_by(user_id=2).one().reference
    occurrence("running")
    occurrence()
    failed = occurrence("failed")
    deliver_local(failed)
    deliver_local(failed)
    response = client.get(ROOT + "/inbox")
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    assert len(response.json()["items"]) == 2
    assert "Private request" not in response.text
    failures = client.get(ROOT + "/inbox?kind=failure").json()["items"]
    assert len(failures) == 1 and failures[0]["notification"] == "off"
    path = ROOT + "/inbox/" + failures[0]["reference"]
    assert client.get(path).json()["error"] == "Test failure"
    assert client.post(path + "/read").status_code == 200
    assert client.get(path).json()["read"]
    assert client.get(ROOT + "/inbox/" + ref).status_code == 404
    assert client.get(ROOT + f"/notifications/{ref}/access").status_code == 404
    assert client.post(ROOT + "/inbox/" + ref + "/read").status_code == 404
    assert client.get(ROOT + "/inbox/invalid").status_code == 422
    first = client.get(ROOT + "/inbox?limit=1").json()
    second = client.get(ROOT + f"/inbox?limit=1&before={first['next']}").json()
    assert first["items"] != second["items"] and second["next"] is None


def test_alerts_are_opaque_and_retry_cannot_replay_the_run(workspace_client):
    client = workspace_client

    def claim(kind="failure"):
        return client.post(
            ROOT + "/notifications/claim", json={"after": cursor, "kind": kind}
        ).json()["items"]

    occurrence()
    cursor = client.get(ROOT + "/notifications/head").json()["cursor"]
    assert cursor > 0
    key = occurrence("failed")
    deliver_local(key)
    assert claim("result") == []
    (item,) = claim()
    assert sorted(item) == ["attempt", "reference"] and len(item["reference"]) == 32
    assert claim() == []
    ref = item["reference"]
    assert client.get(ROOT + f"/notifications/{ref}/access").json() == {"available": True}
    ack = ROOT + f"/notifications/{ref}/ack"
    retry = ROOT + f"/inbox/{ref}/retry"
    assert client.get(ROOT + f"/inbox/{ref}").json()["notification"] == "uncertain"
    assert client.post(retry, json={"attempt": 1}).status_code == 200
    assert client.post(retry, json={"attempt": 1}).status_code == 409
    assert claim() == [{"reference": ref, "attempt": 2}]
    assert client.post(ack, json={"attempt": 1, "outcome": "sent"}).status_code == 409
    assert client.post(ack, json={"attempt": 2, "outcome": "failed"}).status_code == 200
    assert client.post(retry, json={"attempt": 2}).status_code == 200
    assert claim() == [{"reference": ref, "attempt": 3}]
    assert client.post(ack, json={"attempt": 3, "outcome": "sent"}).status_code == 200
    assert client.post(retry, json={"attempt": 3}).status_code == 409
    assert claim() == []
    with SessionLocal() as db:
        assert db.query(AgentRoutineRun).count() == 2
        assert db.get(AgentRoutineRun, key).status == "failed"


def test_late_receipts_keep_occurrence_order_and_do_not_alert_for_history(workspace_client):
    older = occurrence()
    newer = occurrence("failed")
    deliver_local(newer)
    cursor = workspace_client.get(ROOT + "/notifications/head").json()["cursor"]
    deliver_local(older)
    result = workspace_client.post(
        ROOT + "/notifications/claim", json={"after": cursor, "kind": "result"}
    )
    assert result.json()["items"] == []
    first = workspace_client.get(ROOT + "/inbox?limit=1").json()
    assert first["items"][0]["kind"] == "failure"
    assert first["next"] == newer


def test_interrupted_claim_is_reported_once_without_replaying_or_overwriting_newer_work(
    workspace_client,
):
    interrupted = occurrence("running")
    active = occurrence("running")
    with SessionLocal() as db:
        expired = db.get(AgentRoutineRun, interrupted)
        expired.deadline_at = datetime.datetime.utcnow() - datetime.timedelta(minutes=2)
        db.get(AgentRoutineRun, active).deadline_at = datetime.datetime.utcnow()
        db.commit()
    for _ in range(2):
        (recovered,) = workspace_client.get(ROOT + "/inbox").json()["items"]
        assert recovered["status"] == "outcome_unknown" and recovered["kind"] == "failure"
    with SessionLocal() as db:
        assert db.get(AgentRoutineRun, active).status == "running"
        assert db.query(AgentRoutineRun).count() == 2
        assert db.query(RoutineDelivery).one().run_id == interrupted


def test_informational_checks_stay_in_the_inbox_without_desktop_alerts(workspace_client):
    occurrence("skipped")
    for label in ("baseline", "unchanged"):
        key = occurrence()
        with SessionLocal.begin() as db:
            db.get(AgentRoutineRun, key).page_status = label
    items = workspace_client.get(ROOT + "/inbox").json()["items"]
    assert {item["page_status"] for item in items} == {None, "baseline", "unchanged"}
    assert all(item["read"] for item in items)
    assert all(item["notification"] == "silent" and item["kind"] == "result" for item in items)
    for kind in ("failure", "result"):
        assert not workspace_client.post(
            ROOT + "/notifications/claim", json={"kind": kind, "after": 0}
        ).json()["items"]


def test_silent_checks_are_excluded_before_inbox_pagination(workspace_client):
    result = occurrence()
    deliver_local(result)
    with SessionLocal() as session:
        ref = session.query(RoutineDelivery).filter_by(run_id=result).one().reference
    for _ in range(25):
        key = occurrence()
        with SessionLocal.begin() as db:
            db.get(AgentRoutineRun, key).page_status = "unchanged"
    occurrence("skipped")
    filtered = workspace_client.get(
        ROOT + "/inbox?kind=result&include_checks=false&limit=25"
    ).json()
    assert [row["reference"] for row in filtered["items"]] == [ref]
    assert filtered["next"] is None
    assert len(workspace_client.get(ROOT + "/inbox").json()["items"]) == 27


def test_single_claim_marks_only_the_attempt_being_displayed(workspace_client):
    for _ in range(3):
        deliver_local(occurrence())
    command = {"kind": "result", "after": 0, "limit": 1}
    url = ROOT + "/notifications/claim"
    assert len(workspace_client.post(url, json=command).json()["items"]) == 1
    with SessionLocal() as db:
        assert db.query(RoutineDelivery).filter_by(notification="off").count() == 2
        assert db.query(RoutineDelivery).filter_by(notification="uncertain").count() == 1
    for value in (0, 6, "1", True):
        assert workspace_client.post(url, json={**command, "limit": value}).status_code == 422


def test_competing_hosts_only_claim_once(workspace_client):
    key = occurrence()
    deliver_local(key)

    def claim(_):
        return workspace_client.post(
            ROOT + "/notifications/claim", json={"after": 0, "kind": "result"}
        ).json()["items"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        claims = list(pool.map(claim, range(2)))
    assert sum(map(len, claims)) == 1


def test_local_usage_reconciles_and_marks_incomplete_groups(workspace_client):
    client = workspace_client
    with SessionLocal() as db:
        for n, owner, routine in [(1, 1, 5), (2, 1, 5), (3, 1, None), (4, 2, 5)]:
            db.add(
                RunUsage(
                    run_id=f"r{n}",
                    user_id=owner,
                    routine_id=routine,
                    occurrence_id=None,
                    started_at=datetime.datetime(2026, 12, 2, n),
                    model="test",
                    outcome="completed",
                    turns=n,
                    tools=0,
                    duration_ms=200 * n,
                    input_tokens=30 * n,
                    output_tokens=5 * n,
                    cost_microusd=None if n == 2 else 10,
                )
            )
        db.commit()
    url = ROOT + "/usage?start=2026-12-01&end=2026-12-31"
    response = client.get(url)
    assert response.status_code == 200, response.text
    data = response.json()
    assert len(data["groups"]) == 2 and len(data["runs"]) == 3
    assert "prompt" not in response.text and "transcript" not in response.text
    (group,) = client.get(url + "&routine_id=5").json()["groups"]
    assert group["runs"] == 2 and group["day"] == "2026-12-02"
    assert group["input_tokens"] == 90 and group["output_tokens"] == 15
    assert group["cost_microusd"] is None
    assert all(not key.endswith("_known") for row in data["groups"] for key in row)
    assert {row["cost_microusd"] for row in data["groups"]} == {None, 10}
    assert group["duration_ms"] == 600 and group["turns"] == 3
    assert client.get(url + "&limit=1").json()["next"] == 1
    assert client.get(ROOT + "/usage?start=2026-01-01&end=2025-01-01").status_code == 422
