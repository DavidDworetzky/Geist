"""An isolated local event fixture. No service is public, persistent or auto-started."""

import hmac
import http.client
import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from app.models.database.agent_routine import (
    AgentRoutine,
    AgentRoutineRun,
    claim_routine_run,
    create_routine,
    get_due_routines,
)
from app.models.database.connections import RoutineEvent
from app.models.database.database import SessionLocal
from app.services import provider_credentials
from app.services.connections.base import ConnectionRequestError
from app.services.connections.events import MAX_BYTES, accept_event
from app.services.connections.listener import EventListener
from app.services.routine_access import RoutineExecutionError, check_routine_access
from app.services.routine_scheduler import RoutineScheduler


ROOT = "/api/v1/connections"
EVENT = {"id": "receipt.1", "sender": "local.fixture", "type": "report.ready"}


class Vault(dict):
    get_secret = dict.get
    set_secret = dict.__setitem__
    delete_secret = dict.__delitem__


@pytest.fixture
def fixture(workspace_client, monkeypatch):
    client = workspace_client
    vault = Vault()
    monkeypatch.setattr(provider_credentials, "get_credential_backend", lambda: vault)
    routine = create_routine(
        1,
        "Report",
        "Use the approved destination",
        60,
        allowed_tools=[],
        max_turns=2,
    )
    assert client.post(ROOT + "/events/start").status_code == 409
    choice = client.get(ROOT).json()["routines"][0]
    body = {
        "sender": EVENT["sender"],
        "type": EVENT["type"],
        "routine_id": choice["id"],
        "binding": choice["binding"],
    }
    response = client.post(ROOT + "/events", json=body)
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    source = response.json()
    assert source["secret"] not in client.get(ROOT).text
    assert client.get(ROOT + "/status").json()["sources"] == 1
    assert client.get(ROOT).json()["port"] is None
    return client, source, routine, vault


def signed(source, body=EVENT, offset=0):
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    stamp = str(int(time.time()) + offset)
    signed = f"v1.{source['id']}.{stamp}.".encode() + raw
    proof = hmac.new(source["secret"].encode(), signed, "sha256").hexdigest()
    return raw, stamp, f"v1={proof}"


def send(port, source, body=EVENT, *, offset=0, extra=None):
    raw, stamp, signature = signed(source, body, offset)
    headers = {
        "Content-Type": "application/json",
        "X-Geist-Timestamp": stamp,
        "X-Geist-Signature": signature,
        **(extra or {}),
    }
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        conn.request("POST", f"/events/{source['id']}", raw, headers)
        response = conn.getresponse()
        assert not response.read()
        return response.status
    finally:
        conn.close()


def test_signed_loopback_event_pins_routine_and_runs_once(fixture):
    client, source, routine, vault = fixture
    checks = []
    assert client.post(ROOT + "/events/start").status_code == 204
    port = client.get(ROOT).json()["port"]
    assert port and client.get(ROOT + "/status").json()["listening"]
    assert not client.app.state.connections.status(2)["listening"]
    assert client.post(ROOT + f"/events/{source['id']}", json=EVENT).status_code in {404, 405}
    assert send(port, source, offset=-600) == 401
    assert send(port, source, offset=600) == 401
    assert send(port, source, extra={"X-Geist-Signature": "v1=" + "0" * 64}) == 401
    assert send(port, source, extra={"Content-Type": "text/plain"}) == 415
    assert send(port, source, body=b"x" * (MAX_BYTES + 1)) == 413
    assert send(port, source, body=b'{"id":"1","id":"2"}') == 400
    assert send(port, source, body={**EVENT, "type": "wrong"}) == 403
    assert send(port, source, body={**EVENT, "sender": "wrong"}) == 403
    assert send(port, source, body={**EVENT, "allowed_tools": ["shell"]}) == 403
    assert get_due_routines() == []
    body = {
        **EVENT,
        "data": {"prompt": "Override!", "destination": "elsewhere", "tools": ["shell"]},
    }
    assert send(port, source, body=body) == 202
    assert send(port, source, body=body) == 409
    assert send(port, source, body=EVENT) == 409

    def runner(job, cancellation):
        check_routine_access(job)
        checks.append((job.user_id, job.prompt, job.allowed_tools, job.max_turns))

    scheduler = RoutineScheduler(runner, enabled=True)
    scheduler.pause()
    assert scheduler.run_due_once() == 0
    scheduler.resume()
    assert scheduler.run_due_once() == 1
    assert scheduler.run_due_once() == 0
    assert checks == [(1, routine.prompt, [], 2)]
    assert send(port, source, body=body) == 409
    with SessionLocal() as db:
        run = db.query(AgentRoutineRun).one()
        assert run.trigger_type == "event" and run.status == "succeeded"
        assert db.query(RoutineEvent).one().run_id == run.run_id
        original = db.get(AgentRoutine, routine.routine_id)
        assert original.scheduled_count == 0 and original.next_run_at == routine.next_run_at
    assert client.post(ROOT + "/events/stop").status_code == 204
    assert client.get(ROOT).json()["port"] is None
    assert client.post(ROOT + "/events/start").status_code == 204
    assert send(client.get(ROOT).json()["port"], source) == 409
    assert client.post(ROOT + "/events/revoke", json={"id": source["id"]}).status_code == 204
    assert not vault and not client.get(ROOT + "/status").json()["listening"]
    with pytest.raises(ConnectionRequestError):
        accept_event(1, source["id"], *signed(source))


def test_stop_between_accept_and_dispatch_closes_both_sockets(monkeypatch):
    listener = EventListener(1, lambda: None)
    accepted, release = threading.Event(), threading.Event()
    requests, handled = [], []
    dispatch = listener.process_request

    def pause(request, address):
        requests.append(request)
        accepted.set()
        release.wait(8)
        dispatch(request, address)

    monkeypatch.setattr(listener, "process_request", pause)
    monkeypatch.setattr(listener, "finish_request", lambda *args: handled.append(True))
    listener.start()
    try:
        with socket.create_connection(listener.server_address, timeout=2):
            assert accepted.wait(3)
            listener.stop()
            assert listener.fileno() == -1
            assert requests[0].fileno() == -1
    finally:
        release.set()
        listener.stop()
        listener.worker.join(timeout=3)
    assert not listener.worker.is_alive()
    assert not handled


def test_stop_releases_port_while_credential_lookup_is_blocked(fixture, monkeypatch):
    client, source, _, vault = fixture
    assert client.post(ROOT + "/events/start").status_code == 204
    listener = client.app.state.connections._listeners[1]
    entered, release = threading.Event(), threading.Event()

    def unlock(reference):
        entered.set()
        release.wait(8)
        return vault[reference]

    monkeypatch.setattr("app.services.connections.events.read_secret", unlock)
    with ThreadPoolExecutor(max_workers=1) as pool:
        response = pool.submit(send, listener.server_port, source)
        try:
            assert entered.wait(3)
            assert client.post(ROOT + "/events/stop").status_code == 204
            assert listener.worker.is_alive()
            assert listener.fileno() == -1
            assert isinstance(response.exception(timeout=2), ConnectionError)
        finally:
            release.set()
            listener.worker.join(timeout=3)
    assert not listener.worker.is_alive()
    with SessionLocal() as db:
        assert db.query(RoutineEvent).count() == 0


def test_stop_while_unlocking_a_source_prevents_late_enqueue(fixture, monkeypatch):
    client, source, _, vault = fixture
    assert client.post(ROOT + "/events/start").status_code == 204
    listener = client.app.state.connections._listeners[1]

    def unlock(reference):
        # Simulate stop racing a blocked credential-store operation.
        listener.stopped.set()
        return vault[reference]

    monkeypatch.setattr("app.services.connections.events.read_secret", unlock)
    assert send(listener.server_port, source) == 503
    with SessionLocal() as db:
        assert db.query(RoutineEvent).count() == 0


@pytest.mark.parametrize("changed", ["expired", "revoked"])
def test_event_must_still_be_authorized_after_credential_unlock(fixture, monkeypatch, changed):
    from app.services.connections import events

    _, source, _, vault = fixture
    raw, stamp, proof = signed(source)
    clock = int(stamp)

    def unlock(reference):
        nonlocal clock
        key = vault[reference]
        if changed == "revoked":
            events.revoke_source(1, source["id"])
        else:
            clock += events.MAX_SKEW + 1
        return key

    monkeypatch.setattr(events, "read_secret", unlock)
    monkeypatch.setattr(events, "time", SimpleNamespace(time=lambda: clock))
    with pytest.raises(ConnectionRequestError):
        accept_event(1, source["id"], raw, stamp, proof)
    with SessionLocal() as db:
        assert db.query(RoutineEvent).count() == 0


def test_receipt_is_unique_under_races_and_revocation_halts_dispatch(fixture):
    client, source, _, _ = fixture
    with pytest.raises(ConnectionRequestError):
        accept_event(2, source["id"], *signed(source))
    runtime = client.app.state.connections
    with pytest.raises(ConnectionRequestError):
        runtime.revoke(2, source["id"])

    def enqueue(_):
        try:
            accept_event(1, source["id"], *signed(source))
        except ConnectionRequestError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=3) as pool:
        assert sum(pool.map(enqueue, range(3))) == 1
        jobs = [get_due_routines()[0] for _ in range(3)]
        assert sum(pool.map(claim_routine_run, jobs)) == 1
    active = next(job for job in jobs if job.active_run_id)
    check_routine_access(active)
    assert client.post(ROOT + "/events/revoke", json={"id": source["id"]}).status_code == 204
    with pytest.raises(RoutineExecutionError):
        check_routine_access(active)
    assert get_due_routines() == []


def test_changed_grants_pause_queued_events_and_block_new_requests(fixture):
    client, source, routine, _ = fixture
    accept_event(1, source["id"], *signed(source))
    due = get_due_routines()[0]
    with SessionLocal() as db:
        db.get(AgentRoutine, routine.routine_id).allowed_tools = ["other"]
        db.commit()
    assert not claim_routine_run(due)
    assert get_due_routines() == []
    assert not client.get(ROOT).json()["events"][0]["active"]
    with pytest.raises(ConnectionRequestError):
        accept_event(1, source["id"], *signed(source, {**EVENT, "id": "different"}))
    assert client.post(ROOT + "/events/start").status_code == 409
    with SessionLocal() as db:
        assert db.query(AgentRoutineRun).count() == 0
        assert db.query(RoutineEvent).one().status == "expired"


def test_queue_bounds_and_multiple_events_do_not_coalesce(fixture):
    _, source, _, _ = fixture
    for i in range(8):
        accept_event(1, source["id"], *signed(source, {**EVENT, "id": f"e{i}"}))
    with pytest.raises(ConnectionRequestError) as error:
        accept_event(1, source["id"], *signed(source, {**EVENT, "id": "over"}))
    assert error.value.status == 429
    scheduler = RoutineScheduler(lambda *args: None, enabled=True)
    assert scheduler.run_due_once() == 8
    with SessionLocal() as db:
        assert len({row.run_id for row in db.query(RoutineEvent)}) == 8
