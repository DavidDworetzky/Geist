import datetime
from concurrent.futures import ThreadPoolExecutor

from app.models.database.agent_routine import AgentRoutineRun, create_routine
from app.models.database.database import SessionLocal
from app.models.database.run_activity import RoutineDelivery, RunUsage
from app.services.run_inbox import deliver_local


ROOT = "/api/v1/activity"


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
