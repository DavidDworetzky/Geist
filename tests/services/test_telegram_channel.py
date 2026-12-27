"""Protocol fixtures exercise the Telegram adapter without making network calls."""

import json

import pytest

from app.services.connections import telegram
from app.services.connections.base import ConnectionRequestError
from app.services.connections.channel import Destination


TOKEN = "123456:" + "x" * 32


class Fixture:
    def __init__(self, result, status=200):
        self.result = result
        self.status = status
        self.requests = []
        self.closed = False

    def request(self, method, path, body, headers):
        self.requests.append((method, path.rsplit("/", 1)[-1], body, headers))

    def getresponse(self):
        return self

    def read(self, limit):
        return json.dumps({"ok": True, "result": self.result}).encode()[:limit]

    def close(self):
        self.closed = True


@pytest.fixture
def adapter(monkeypatch):
    fixture = Fixture({"is_bot": True, "id": 123456, "username": "SyntheticBot"})

    def connect(host, timeout):
        assert host == "api.telegram.org" and 0 < timeout <= 10
        return fixture

    monkeypatch.setattr(telegram.http.client, "HTTPSConnection", connect)
    return telegram.Telegram(), fixture


def test_poll_keeps_only_authenticated_private_sender_and_advances_cursor(adapter):
    channel, fixture = adapter
    assert channel.identify(TOKEN).name == "SyntheticBot"
    direct = {
        "message_id": 11,
        "message_thread_id": 88,
        "date": 1234,
        "text": "Hello",
        "chat": {"id": 42, "type": "private"},
        "from": {"id": 42, "is_bot": False},
    }
    fixture.result = [
        {"update_id": 1, "message": direct},
        {"update_id": 2, "message": {**direct, "chat": {"id": 42, "type": "group"}}},
        {"update_id": 3, "message": {**direct, "from": {"id": 42, "is_bot": True}}},
        {"update_id": 4, "message": {**direct, "from": {"id": 50, "is_bot": False}}},
        {"update_id": 5, "message": {**direct, "forward_origin": {}}},
        {"update_id": 6, "edited_message": direct},
        {"update_id": 7, "message": direct},
        {"update_id": 8, "message": {**direct, "message_thread_id": -1}},
    ]
    batch = channel.poll(TOKEN, 2, wait=5)
    assert batch.cursor == 9 and len(batch.messages) == 1
    assert batch.messages[0].destination == Destination("42", 88)
    assert batch.messages[0].event_id == "7"
    _, method, body, _ = fixture.requests[-1]
    assert method == "getUpdates"
    assert json.loads(body) == {
        "offset": 2,
        "limit": 20,
        "timeout": 5,
        "allowed_updates": ["message"],
    }


def test_send_pins_private_topic_and_uses_only_reviewed_text(adapter):
    channel, fixture = adapter
    fixture.result = {
        "message_id": 123,
        "chat": {"id": 77, "type": "private"},
        "message_thread_id": 42,
    }
    target = Destination("77", 42)
    text = "Synthetic result é"
    channel.send(TOKEN, target, text, attachment=False)
    _, method, body, _ = fixture.requests[-1]
    assert method == "sendMessage"
    assert json.loads(body) == {"message_thread_id": 42, "chat_id": "77", "text": text}
    channel.send(TOKEN, target, text, attachment=True)
    _, method, body, headers = fixture.requests[-1]
    assert method == "sendDocument" and "multipart/form-data" in headers["Content-Type"]
    assert b'filename="digest.txt"' in body and text.encode() in body
    assert b'name="message_thread_id"' in body and b'name="chat_id"' in body
    assert TOKEN.encode() not in body


def test_no_redirect_no_retry_and_no_reflected_token(adapter):
    channel, fixture = adapter
    fixture.status = 302
    with pytest.raises(ConnectionRequestError) as rejected:
        channel.identify(TOKEN)
    assert TOKEN not in str(rejected.value)
    assert fixture.closed and len(fixture.requests) == 1
    with pytest.raises(ConnectionRequestError):
        channel.identify(TOKEN + "/evil")
    assert len(fixture.requests) == 1


@pytest.mark.parametrize(
    ("status", "expected"), [(429, 429), (500, 503), (503, 503), (401, 502), (409, 502)]
)
def test_only_transient_update_reads_allow_retry(adapter, status, expected):
    channel, fixture = adapter
    fixture.status = status
    with pytest.raises(ConnectionRequestError) as failure:
        channel.poll(TOKEN, None, wait=5)
    assert failure.value.status == expected
    assert fixture.closed and len(fixture.requests) == 1
    with pytest.raises(ConnectionRequestError) as send:
        channel.send(TOKEN, Destination("42"), "hello", attachment=False)
    assert send.value.status == 502 and len(fixture.requests) == 2


def test_update_read_timeout_is_recoverable_but_send_is_uncertain(adapter, monkeypatch):
    channel, fixture = adapter

    def timeout():
        raise TimeoutError("synthetic detail")

    monkeypatch.setattr(fixture, "getresponse", timeout)
    with pytest.raises(ConnectionRequestError) as failure:
        channel.poll(TOKEN, None, wait=5)
    assert failure.value.status == 503 and "synthetic" not in str(failure.value)
    with pytest.raises(ConnectionRequestError) as send:
        channel.send(TOKEN, Destination("42"), "hello", attachment=False)
    assert send.value.status == 502 and len(fixture.requests) == 2
