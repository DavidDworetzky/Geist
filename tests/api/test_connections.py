"""Synthetic, offline pairing and inbound checks. No real credential store or network."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta

import pytest

from agents.agent_type import AgentType
from agents.models.tool_calling import ModelEvent, ModelTurn
from app.models.database import geist_user
from app.models.database.agent_routine import AgentRoutineRun, create_routine
from app.models.database.chat_session import ChatSession, update_chat_history
from app.models.database.connections import ChannelPair, ChannelReceipt
from app.models.database.database import SessionLocal
from app.models.database.run_activity import RoutineDelivery, RunUsage
from app.models.database.session_control import SessionControl
from app.models.database.user_settings import UserSettings
from app.services import provider_credentials
from app.services.connections.base import ConnectionRequestError
from app.services.connections.channel import Batch, Bot, Destination, Message
from app.services.connections.inbound import Inbound
from app.services.connections.messaging import Messaging
from app.services.session_context import context_preview


ROOT = "/api/v1/connections"
FAKE = "synthetic-placeholder"
DIRECT = Destination("1234", 12, "recipient")


class Vault(dict):
    get_secret = dict.get
    set_secret = dict.__setitem__
    delete_secret = dict.__delitem__


class FakeChannel:
    provider = "fake"

    def __init__(self):
        self.updates = []
        self.sent = []
        self.delivery_unknown = False
        self.polled = threading.Event()

    def identify(self, token):
        assert token == FAKE
        return Bot("1111", "DemoBot")

    def poll(self, token, cursor, *, wait):
        assert token == FAKE
        self.polled.set()
        return Batch(2, tuple(self.updates))

    def send(self, token, destination, text, *, attachment):
        assert token == FAKE
        self.sent.append((destination, text, attachment))
        if self.delivery_unknown:
            raise ConnectionRequestError("Delivery unknown.", 502)


@pytest.fixture
def offline(workspace_client, monkeypatch):
    vault, adapter = Vault(), FakeChannel()
    monkeypatch.setattr(provider_credentials, "get_credential_backend", lambda: vault)
    runtime = workspace_client.app.state.connections
    runtime.messaging.channel = adapter
    return workspace_client, adapter, vault


def _begin(client):
    response = client.post(ROOT + "/pair", json={"token": FAKE})
    assert response.status_code == 200, response.text
    assert FAKE not in response.text and response.headers["cache-control"] == "no-store"
    return response.json()


def _pair(client, adapter):
    setup = _begin(client)
    adapter.updates = [Message("1", DIRECT, int(time.time()), setup["command"])]
    body = {"id": setup["id"]}
    assert client.post(ROOT + "/pair/check", json=body).status_code == 204
    assert (
        client.post(
            ROOT + "/pair/confirm", json={**body, "recipient": "1234", "thread": 12}
        ).status_code
        == 204
    )
    return setup["id"]


def _digest(owner=1, text="Reviewed result", restricted=False):
    job = create_routine(owner, "Evening report", "Prompt stays here")
    chat = update_chat_history(
        f"[Scheduled routine #{job.routine_id}: Evening report] Prompt stays here",
        text,
        user_id=owner,
        status="completed",
        local_only_taint=restricted,
    )
    update_chat_history(
        "An unrelated follow-up", "Do not send", user_id=owner, session_id=chat.chat_session_id
    )
    with SessionLocal() as db:
        run = AgentRoutineRun(
            user_id=owner,
            routine_id=job.routine_id,
            scheduled_for=datetime.utcnow(),
            status="succeeded",
            chat_id=chat.chat_session_id,
        )
        db.add(run)
        db.flush()
        receipt = RoutineDelivery(user_id=owner, run_id=run.run_id, kind="result")
        db.add(receipt)
        db.flush()
        reference = receipt.reference
        db.commit()
        return reference


def _approval(client, pair_id, reference, attachment=False):
    response = client.post(
        ROOT + "/digest/preview",
        json={"id": pair_id, "reference": reference, "attachment": attachment},
    )
    assert response.status_code == 200, response.text
    preview = response.json()
    assert preview.pop("destination") == {
        "recipient": "1234",
        "thread": 12,
        "username": "recipient",
    }
    assert preview.pop("text") == "Reviewed result"
    return preview


def test_pairing_explicit_private_profile_confirmation_and_revoke(offline):
    client, adapter, vault = offline
    runtime = client.app.state.connections
    assert client.get(ROOT + "/status").json() == {
        "version": 1,
        "paired": False,
        "inbound": False,
        "listening": False,
        "sources": 0,
    }
    assert not adapter.polled.is_set()
    assert (
        client.post(
            ROOT + "/pair", json={"token": FAKE}, headers={"Origin": "https://foreign.invalid"}
        ).status_code
        == 403
    )
    malformed = client.post(ROOT + "/pair", json={"token": {"secret": FAKE}})
    assert malformed.status_code == 422 and FAKE not in malformed.text
    setup = _begin(client)
    assert list(vault.values()) == [FAKE]
    details = client.get(ROOT)
    assert setup["command"] not in details.text and FAKE not in details.text
    body = {"id": setup["id"]}
    assert client.post(ROOT + "/inbound/start", json=body).status_code == 403
    adapter.updates = [
        Message("1", DIRECT, int(time.time()), "wrong challenge"),
        Message("2", DIRECT, int(time.time()) - 1000, setup["command"]),
    ]
    assert client.post(ROOT + "/pair/check", json=body).status_code == 204
    assert not client.get(ROOT).json()["pair"]["destination"]
    adapter.updates = [Message("3", DIRECT, int(time.time()), setup["command"])]
    client.post(ROOT + "/pair/check", json=body)
    assert client.get(ROOT).json()["pair"]["destination"]["recipient"] == "1234"
    for recipient, thread in [("1234", 3), ("2222", 12)]:
        assert (
            client.post(
                ROOT + "/pair/confirm",
                json={
                    **body,
                    "recipient": recipient,
                    "thread": thread,
                },
            ).status_code
            == 403
        )
    with pytest.raises(ConnectionRequestError):
        runtime.messaging.confirm(2, setup["id"], "1234", 12)
    with pytest.raises(ConnectionRequestError):
        runtime.messaging.begin(2, FAKE)
    assert list(vault.values()) == [FAKE]
    assert runtime.status(2, details=True)["pair"] is None
    assert (
        client.post(
            ROOT + "/pair/confirm",
            json={
                **body,
                "recipient": "1234",
                "thread": 12,
            },
        ).status_code
        == 204
    )
    assert not adapter.sent
    assert client.post(ROOT + "/disconnect").status_code == 204 and not vault
    assert client.post(ROOT + "/inbound/start", json=body).status_code == 403


def test_digest_binds_preview_rejects_tampering_and_rechecks_public_origin(offline):
    client, adapter, _ = offline
    pair_id = _pair(client, adapter)
    ref = _digest()
    for bad in (_digest(owner=2), _digest(restricted=True)):
        assert (
            client.post(
                ROOT + "/digest/preview",
                json={
                    "id": pair_id,
                    "reference": bad,
                    "attachment": False,
                },
            ).status_code
            == 403
        )
    assert [d["reference"] for d in client.get(ROOT).json()["digests"]] == [ref]
    approval = _approval(client, pair_id, ref, attachment=True)
    send = ROOT + "/digest/send"
    for changes in ({"attachment": False}, {"proof": "0" * 64}, {"expiry": 1}):
        assert client.post(send, json={**approval, **changes}).status_code == 403
    assert client.post(send, json={**approval, "recipient": "4444"}).status_code == 422
    assert not adapter.sent
    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = list(pool.map(lambda _: client.post(send, json=approval).status_code, range(2)))
    assert sorted(statuses) == [204, 409]
    assert adapter.sent == [(DIRECT, "Reviewed result", True)]
    assert client.get(ROOT).json()["digests"][0]["status"] == "sent"
    new_ref = _digest()
    changed = _approval(client, pair_id, new_ref)
    with SessionLocal() as db:
        chat = db.query(ChatSession).order_by(ChatSession.chat_session_id.desc()).first()
        chat.chat_history = chat.chat_history.replace("Reviewed result", "Changed after review")
        db.commit()
    assert client.post(send, json=changed).status_code == 403
    pending = _approval(client, pair_id, _digest())
    assert client.post(ROOT + "/disconnect").status_code == 204
    assert client.post(send, json=pending).status_code == 403
    assert len(adapter.sent) == 1


def test_unknown_send_is_never_retried_even_after_restart_and_repair(offline):
    client, adapter, _ = offline
    pair_id = _pair(client, adapter)
    reference = _digest()
    approval = _approval(client, pair_id, reference)
    adapter.delivery_unknown = True
    assert client.post(ROOT + "/digest/send", json=approval).status_code == 502
    assert client.post(ROOT + "/digest/send", json=approval).status_code == 409
    assert client.get(ROOT).json()["digests"][0]["status"] == "unknown"
    client.post(ROOT + "/disconnect")
    new_pair = _pair(client, adapter)
    with pytest.raises(ConnectionRequestError):
        Messaging(adapter).preview(1, new_pair, reference, True)
    assert len(adapter.sent) == 1


@pytest.mark.parametrize("mode", ["local_only", "strict_zdr"])
def test_messaging_honors_workspace_privacy_even_after_review(offline, mode):
    client, adapter, vault = offline
    pair_id = _pair(client, adapter)
    pending = _approval(client, pair_id, _digest())
    with SessionLocal() as db:
        db.add(UserSettings(user_id=1, privacy_mode=mode))
        db.commit()
    assert not client.get(ROOT).json()["messaging_allowed"]
    assert client.post(ROOT + "/digest/send", json=pending).status_code == 403
    assert client.post(ROOT + "/inbound/start", json={"id": pair_id}).status_code == 403
    client.post(ROOT + "/disconnect")
    assert client.post(ROOT + "/pair", json={"token": FAKE}).status_code == 403
    assert not vault and not adapter.sent


def test_inbound_thread_replay_foreign_sender_profile_and_followups(offline, monkeypatch):
    from app import main

    client, adapter, _ = offline
    pair_id = _pair(client, adapter)
    prompts, scopes = [], []

    class Local:
        def stream_model_turn(self, messages, tools, config):
            assert tools == [] and config.max_tokens <= 768
            prompts.append([m.content for m in messages[1:]])
            yield ModelEvent.turn_complete(ModelTurn(text="Local answer"))

    @contextmanager
    def profile_scope(owner):
        scopes.append(owner)
        yield

    monkeypatch.setattr(geist_user, "profile_scope", profile_scope, raising=False)
    monkeypatch.setattr(
        main, "get_active_agent", lambda kind: Local() if kind == AgentType.LOCALAGENT else None
    )
    worker = Inbound(client.app.state.connections.messaging, 1, pair_id)
    stamp = worker.started
    prompt = Message("200", DIRECT, stamp, "Hello")
    adapter.updates = [
        Message("190", DIRECT, stamp - 1000, "Stale"),
        Message("191", Destination("9876", 12), stamp, "Wrong sender"),
        Message("192", Destination("1234", 3), stamp, "Wrong thread"),
        prompt,
        prompt,
    ]
    worker.poll_once()
    assert prompts == [["Hello"]]
    thread = client.get(ROOT).json()["pair"]["chat_id"]
    assert thread is not None
    update_chat_history("Secret", "Local follow-up", user_id=1, session_id=thread)
    restarted = Inbound(Messaging(adapter), 1, pair_id)
    restarted.receive(prompt)
    restarted.receive(Message("201", DIRECT, restarted.started, "Follow up"))
    assert scopes == [1, 1]
    assert prompts[-1] == ["Hello", "Local answer", "Follow up"]
    assert adapter.sent == [(DIRECT, "Local answer", False)] * 2
    with SessionLocal() as db:
        chat = db.get(ChatSession, thread)
        assert chat.user_id == 1 and not chat.memory_enabled
        assert len(json.loads(chat.chat_history)) == 3
        assert db.query(ChannelReceipt).count() == db.query(RunUsage).count() == 2
    with pytest.raises(ConnectionRequestError):
        Inbound(Messaging(adapter), 2, pair_id).poll_once()
    client.post(ROOT + "/disconnect")
    with pytest.raises(ConnectionRequestError):
        restarted.poll_once()
    assert len(adapter.sent) == 2


def _exclude_first_turn(chat_id):
    preview = context_preview(1, chat_id, 4096, 2, [1], None)
    context_preview(1, chat_id, 4096, 2, [1], preview["digest"])


def test_pair_honors_excluded_positions_and_pending_local_recovery(offline, monkeypatch):
    client, adapter, _ = offline
    worker = Inbound(client.app.state.connections.messaging, 1, _pair(client, adapter))
    prompts = []

    def reply(owner, receipt, messages, stop):
        prompts.append([message.content for message in messages[1:]])
        return "Answer " + str(len(prompts))

    monkeypatch.setattr("app.services.connections.inbound._reply", reply)
    worker.receive(Message("11", DIRECT, worker.started, "First question"))
    worker.receive(Message("12", DIRECT, worker.started, "Second question"))
    chat_id = client.get(ROOT).json()["pair"]["chat_id"]
    _exclude_first_turn(chat_id)
    worker.receive(Message("13", DIRECT, worker.started, "Third question"))
    assert prompts[-1] == ["Second question", "Answer 2", "Third question"]
    with SessionLocal() as db:
        db.get(SessionControl, chat_id).pending_run = "interrupted-local-turn"
        db.commit()
    with pytest.raises(ConnectionRequestError, match="interrupted"):
        worker.receive(Message("14", DIRECT, worker.started, "Blocked"))
    assert len(prompts) == len(adapter.sent) == 3
    with SessionLocal() as db:
        assert db.query(ChannelReceipt).count() == 3


def test_paired_context_never_expands_a_local_summary_or_exceeds_its_budget(offline, monkeypatch):
    client, adapter, _ = offline
    worker = Inbound(client.app.state.connections.messaging, 1, _pair(client, adapter))
    prompts = []

    def reply(owner, receipt, messages, stop):
        prompts.append([message.content for message in messages[1:]])
        return "x" * 2100 if len(prompts) == 3 else "Answer"

    monkeypatch.setattr("app.services.connections.inbound._reply", reply)
    worker.receive(Message("21", DIRECT, worker.started, "First question"))
    worker.receive(Message("22", DIRECT, worker.started, "Second question"))
    chat_id = client.get(ROOT).json()["pair"]["chat_id"]
    plan = context_preview(1, chat_id, 2048, 1, [], None)
    context_preview(1, chat_id, 2048, 1, [], plan["digest"])
    worker.receive(Message("23", DIRECT, worker.started, "Third question"))
    assert prompts[-1] == ["Second question", "Answer", "Third question"]
    worker.receive(Message("24", DIRECT, worker.started, "Fourth question"))
    assert prompts[-1] == ["Fourth question"]


def test_excluding_a_turn_during_inference_blocks_delivery_and_replay(offline, monkeypatch):
    client, adapter, _ = offline
    worker = Inbound(client.app.state.connections.messaging, 1, _pair(client, adapter))
    monkeypatch.setattr("app.services.connections.inbound._reply", lambda *_: "First answer")
    worker.receive(Message("31", DIRECT, worker.started, "First question"))
    chat_id = client.get(ROOT).json()["pair"]["chat_id"]

    def exclude(*args):
        _exclude_first_turn(chat_id)
        return "Answer using an excluded turn"

    monkeypatch.setattr("app.services.connections.inbound._reply", exclude)
    followup = Message("32", DIRECT, worker.started, "Second question")
    with pytest.raises(ConnectionRequestError, match="changed"):
        worker.receive(followup)
    worker.receive(followup)
    assert adapter.sent == [(DIRECT, "First answer", False)]
    with SessionLocal() as db:
        assert len(json.loads(db.get(ChatSession, chat_id).chat_history)) == 1
        assert db.query(ChannelReceipt).filter_by(status="unknown").count() == 1


@pytest.mark.parametrize("phase", ["digest", "poll", "reply"])
def test_privacy_change_while_unlocking_blocks_network(offline, monkeypatch, phase):
    client, adapter, _ = offline
    pair_id = _pair(client, adapter)
    worker = Inbound(client.app.state.connections.messaging, 1, pair_id)
    adapter.polled.clear()
    approval = _approval(client, pair_id, _digest())

    def unlock(reference):
        with SessionLocal() as db:
            db.add(UserSettings(user_id=1, privacy_mode="local_only"))
            db.commit()
        return FAKE

    module = "inbound" if phase == "reply" else "messaging"
    monkeypatch.setattr("app.services.connections." + module + ".read_secret", unlock)
    if phase == "digest":
        assert client.post(ROOT + "/digest/send", json=approval).status_code == 403
    elif phase == "poll":
        with pytest.raises(ConnectionRequestError):
            worker.poll_once()
    else:
        monkeypatch.setattr(
            "app.services.connections.inbound._reply", lambda *_: "No longer public"
        )
        with pytest.raises(ConnectionRequestError):
            worker.receive(Message("42", DIRECT, worker.started, "Hello"))
    assert not adapter.polled.is_set() and not adapter.sent


def test_stop_during_a_poll_unlock_does_not_contact_the_provider(offline, monkeypatch):
    client, adapter, _ = offline
    worker = Inbound(client.app.state.connections.messaging, 1, _pair(client, adapter))
    adapter.polled.clear()

    def stop(reference):
        worker.stop.set()
        return FAKE

    monkeypatch.setattr("app.services.connections.messaging.read_secret", stop)
    worker.poll_once()
    assert not adapter.polled.is_set()


def test_digest_changed_during_unlock_must_be_reviewed_again(offline, monkeypatch):
    client, adapter, _ = offline
    pair = _pair(client, adapter)
    pending = _approval(client, pair, _digest())

    def change(reference):
        with SessionLocal() as db:
            row = db.query(ChatSession).one()
            row.chat_history = row.chat_history.replace("Reviewed result", "Later result")
            db.commit()
        return FAKE

    monkeypatch.setattr("app.services.connections.messaging.read_secret", change)
    assert client.post(ROOT + "/digest/send", json=pending).status_code == 403
    assert not adapter.sent
    with SessionLocal() as db:
        assert not db.query(ChannelReceipt).count()


def test_worker_requires_explicit_start_and_is_not_resumed_at_startup(offline):
    client, adapter, _ = offline
    body = {"id": _pair(client, adapter)}
    adapter.updates = []
    adapter.polled.clear()
    runtime = client.app.state.connections
    assert client.post(ROOT + "/inbound/start", json=body).status_code == 204
    assert adapter.polled.wait(2)
    assert client.get(ROOT + "/status").json()["inbound"]
    runtime.shutdown()
    runtime.start()
    assert not client.get(ROOT + "/status").json()["inbound"]
    assert client.post(ROOT + "/inbound/stop").status_code == 204
    with SessionLocal() as db:
        assert db.query(ChannelPair).count() == 1


def test_reply_failure_does_not_resend_or_append_a_second_turn(offline, monkeypatch):
    client, adapter, _ = offline
    pair_id = _pair(client, adapter)
    worker = Inbound(client.app.state.connections.messaging, 1, pair_id)
    monkeypatch.setattr("app.services.connections.inbound._reply", lambda *args: "Reply")
    update = Message("30", DIRECT, worker.started, "Hello")
    adapter.delivery_unknown = True
    with pytest.raises(ConnectionRequestError):
        worker.receive(update)
    worker.receive(update)
    assert adapter.sent == [(DIRECT, "Reply", False)]
    with SessionLocal() as db:
        assert db.query(ChannelReceipt).one().status == "unknown"
        assert len(json.loads(db.query(ChatSession).one().chat_history)) == 1


def test_revocation_during_inference_blocks_persistence_and_send(offline, monkeypatch):
    client, adapter, _ = offline
    pair_id = _pair(client, adapter)
    worker = Inbound(client.app.state.connections.messaging, 1, pair_id)

    def revoke(*args):
        client.app.state.connections.disconnect(1)
        return "Do not deliver"

    monkeypatch.setattr("app.services.connections.inbound._reply", revoke)
    with pytest.raises(ConnectionRequestError):
        worker.receive(Message("31", DIRECT, worker.started, "Hello"))
    assert not adapter.sent
    with SessionLocal() as db:
        assert db.query(ChatSession).count() == 0


def _run_polls(worker, monkeypatch, limit, during_wait=None):
    """Exercise the real worker loop without sleeping or starting a thread."""
    waits = []

    def wait(seconds):
        waits.append((seconds, worker.error))
        if during_wait:
            during_wait(len(waits))
        if len(waits) >= limit:
            worker.stop.set()
        return worker.stop.is_set()

    monkeypatch.setattr(worker.stop, "wait", wait)
    worker._run()
    return waits


def test_rate_limited_update_remains_unreserved_until_the_next_poll(offline, monkeypatch):
    client, adapter, _ = offline
    pair_id = _pair(client, adapter)
    worker = Inbound(client.app.state.connections.messaging, 1, pair_id)
    with SessionLocal.begin() as db:
        for index in range(8):
            db.add(
                ChannelReceipt(
                    receipt_id=str(index), pair_id=pair_id, user_id=1, direction="in", status="sent"
                )
            )
    update = Message("91", DIRECT, worker.started, "Next question")
    monkeypatch.setattr(adapter, "poll", lambda *args, **kwargs: Batch(3, (update,)))
    monkeypatch.setattr("app.services.connections.inbound._reply", lambda *_: "Response")

    def expire_window(count):
        if count == 1:
            with SessionLocal.begin() as db:
                assert db.get(ChannelPair, pair_id).cursor == 2
                assert db.query(ChannelReceipt).count() == 8
                db.query(ChannelReceipt).update(
                    {"created_at": datetime.utcnow() - timedelta(minutes=2)}
                )

    waits = _run_polls(worker, monkeypatch, 2, expire_window)
    assert [delay for delay, _ in waits] == [60, 0.3]
    assert waits[0][1] and worker.error is None
    assert adapter.sent == [(DIRECT, "Response", False)]
    with SessionLocal() as db:
        assert db.get(ChannelPair, pair_id).cursor == 3
        assert db.query(ChannelReceipt).count() == 9


def test_temporary_store_failure_backs_off_until_recovered_then_resets(offline, monkeypatch):
    client, adapter, vault = offline
    worker = Inbound(client.app.state.connections.messaging, 1, _pair(client, adapter))
    adapter.updates = []
    reference, value = vault.popitem()

    def toggle_store(count):
        if count in (8, 10):
            vault[reference] = value
        elif count == 9:
            vault.clear()

    waits = _run_polls(worker, monkeypatch, 11, toggle_store)
    assert [delay for delay, _ in waits] == [1, 2, 4, 8, 16, 32, 60, 60, 0.3, 1, 0.3]
    assert all(error and FAKE not in error for _, error in waits[:8])
    assert waits[8][1] is None and waits[9][1] and worker.error is None


@pytest.mark.parametrize("cause", ["empty", "locked"])
def test_poll_resumes_without_rerunning_reserved_inference(offline, monkeypatch, cause):
    client, adapter, vault = offline
    worker = Inbound(client.app.state.connections.messaging, 1, _pair(client, adapter))
    adapter.updates = [Message(str(i), DIRECT, worker.started, str(i)) for i in (51, 52)]
    model_calls = []
    saved = dict(vault)

    def reply(owner, receipt, messages, stop):
        model_calls.append(messages[-1].content)
        if len(model_calls) == 1:
            if cause == "locked":
                vault.clear()
                return "Unsent reply"
            return ""
        return "Next reply"

    monkeypatch.setattr("app.services.connections.inbound._reply", reply)
    waits = _run_polls(worker, monkeypatch, 2, lambda _: vault.update(saved))
    assert [delay for delay, _ in waits] == [1, 0.3]
    assert worker.error is None and model_calls == ["51", "52"]
    assert adapter.sent == [(DIRECT, "Next reply", False)]
    with SessionLocal() as db:
        assert sorted(row.status for row in db.query(ChannelReceipt)) == ["sent", "unknown"]
        assert len(json.loads(db.query(ChatSession).one().chat_history)) == 1


@pytest.mark.parametrize("action", ["stop", "revoke"])
def test_retry_wait_obeys_stop_and_rechecks_pairing(offline, monkeypatch, action):
    client, adapter, vault = offline
    worker = Inbound(client.app.state.connections.messaging, 1, _pair(client, adapter))
    adapter.polled.clear()
    reference, value = vault.popitem()

    def interrupt(count):
        vault[reference] = value
        if action == "stop":
            worker.stop.set()
        else:
            worker.messaging.disconnect(1)

    waits = _run_polls(worker, monkeypatch, 3, interrupt)
    assert len(waits) == 1 and not adapter.polled.is_set()
    if action == "revoke":
        assert "destination" in worker.error


def test_uncertain_send_is_terminal_even_with_status_503(offline, monkeypatch):
    client, adapter, _ = offline
    worker = Inbound(client.app.state.connections.messaging, 1, _pair(client, adapter))
    adapter.updates = [Message("77", DIRECT, worker.started, "Message")]
    monkeypatch.setattr("app.services.connections.inbound._reply", lambda *_: "Response")

    def uncertain(*args, **kwargs):
        adapter.sent.append(True)
        raise ConnectionRequestError("Uncertain delivery.", 503)

    monkeypatch.setattr(adapter, "send", uncertain)
    assert _run_polls(worker, monkeypatch, 2) == []
    assert adapter.sent == [True] and worker.error == "Uncertain delivery."
    with SessionLocal() as db:
        assert db.query(ChannelReceipt).one().status == "unknown"
