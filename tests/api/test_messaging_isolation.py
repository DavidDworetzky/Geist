"""A stalled provider must not prevent unrelated local agents from revoking access."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from app.models.database.connections import ChannelReceipt
from app.models.database.database import SessionLocal
from app.models.database.user_settings import UserSettings
from app.services.connections import inbound
from app.services.connections import messaging as dispatch
from app.services.connections.base import ConnectionRequestError
from app.services.connections.channel import Bot, Message
from app.services.connections.inbound import Inbound
from tests.api import test_connections as fixtures
from tests.api.test_connections import DIRECT, FAKE, _approval, _digest, _pair


offline = fixtures.offline


@pytest.mark.parametrize("action", ["digest", "reply", "identify"])
def test_provider_call_does_not_serialize_agents_or_disable_disconnect(
    offline, monkeypatch, action
):
    client, adapter, vault = offline
    runtime = client.app.state.connections
    messaging = runtime.messaging
    entered, release = threading.Event(), threading.Event()
    sent = []

    def slow(token, *args, **kwargs):
        entered.set()
        assert release.wait(8)
        sent.append(action)
        return Bot("1111", "FirstBot")

    if action == "identify":
        monkeypatch.setattr(adapter, "identify", slow)

        def blocked():
            messaging.begin(1, FAKE)
    else:
        pair = _pair(client, adapter)
        monkeypatch.setattr(adapter, "send", slow)
        if action == "reply":
            worker = Inbound(messaging, 1, pair)
            monkeypatch.setattr(inbound, "_reply", lambda *_: "A reply")

            def blocked():
                worker.receive(Message("200", DIRECT, worker.started, "Hello"))
        else:
            approval = _approval(client, pair, _digest())
            approval["pair_id"] = approval.pop("id")

            def blocked():
                messaging.approve(1, **approval)

    def unrelated():
        # Both the shared runtime controller and the per-agent pair need to be usable.
        messaging.begin(2, FAKE)
        assert runtime.status(2, details=True)["pair"]["bot"] == "SecondBot"
        runtime.disconnect(2)

    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(blocked)
        try:
            assert entered.wait(4)
            monkeypatch.setattr(adapter, "identify", lambda token: Bot("2222", "SecondBot"))
            pool.submit(unrelated).result(timeout=3)
            pool.submit(runtime.disconnect, 1).result(timeout=3)
            assert not vault
        finally:
            release.set()
        if action == "identify":
            with pytest.raises(ConnectionRequestError):
                first.result(timeout=3)
        else:
            first.result(timeout=3)
    assert sent == [action] and not vault
    assert runtime.status(1, details=True)["pair"] is None
    with SessionLocal() as db:
        rows = db.query(ChannelReceipt).all()
        assert [r.status for r in rows] == ([] if action == "identify" else ["sent"])


def test_disconnect_cancels_a_queued_digest_before_reservation(offline, monkeypatch):
    client, adapter, vault = offline
    runtime = client.app.state.connections
    pair = _pair(client, adapter)
    approvals = [_approval(client, pair, _digest()) for _ in range(2)]
    for item in approvals:
        item["pair_id"] = item.pop("id")
    entered, unlocked, release = threading.Event(), threading.Event(), threading.Event()
    original_read, original_send = dispatch.read_secret, adapter.send

    def stall(*args, **kwargs):
        entered.set()
        assert release.wait(9)
        original_send(*args, **kwargs)

    def read(reference):
        token = original_read(reference)
        unlocked.set()
        return token

    monkeypatch.setattr(adapter, "send", stall)
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(runtime.messaging.approve, 1, **approvals[0])
        try:
            assert entered.wait(4)
            monkeypatch.setattr(dispatch, "read_secret", read)
            queued = pool.submit(runtime.messaging.approve, 1, **approvals[1])
            assert unlocked.wait(3)
            pool.submit(runtime.disconnect, 1).result(timeout=3)
            assert not vault and not queued.done()
        finally:
            release.set()
        first.result(timeout=3)
        with pytest.raises(ConnectionRequestError, match="destination"):
            queued.result(timeout=3)
    assert adapter.sent == [(DIRECT, "Reviewed result", False)]
    with SessionLocal() as db:
        assert db.query(ChannelReceipt).one().status == "sent"


@pytest.mark.parametrize("action", ["replace", "privacy"])
def test_cancelled_pair_attempt_cleans_only_its_own_credential(offline, monkeypatch, action):
    client, _, vault = offline
    runtime = client.app.state.connections
    original = vault.set_secret
    entered, release = threading.Event(), threading.Event()

    def stall(reference, value):
        original(reference, value)
        entered.set()
        assert release.wait(8)

    monkeypatch.setattr(vault, "set_secret", stall)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(runtime.messaging.begin, 1, FAKE)
        try:
            assert entered.wait(4)
            original_key = next(iter(vault))
            if action == "replace":
                pool.submit(runtime.disconnect, 1).result(timeout=3)
                monkeypatch.setattr(vault, "set_secret", original)
                replacement = runtime.messaging.begin(1, FAKE)
            else:
                with SessionLocal.begin() as db:
                    db.add(UserSettings(user_id=1, privacy_mode="local_only"))
        finally:
            release.set()
        with pytest.raises(ConnectionRequestError) as rejected:
            pending.result(timeout=3)
    assert rejected.value.status == 403 and original_key not in vault
    current = runtime.status(1, details=True)["pair"]
    if action == "replace":
        assert current["id"] == replacement["id"] and len(vault) == 1
    else:
        assert current is None and not vault
