from __future__ import annotations

import json
from typing import Any

import pytest

from evals.aocb.client import ChatClient, ClientError


pytestmark = pytest.mark.eval


class FakeResponse:
    def __init__(self, payload: Any, *, raises: Exception | None = None):
        self._payload = payload
        self._raises = raises

    def read(self) -> bytes:
        if self._raises is not None:
            raise self._raises
        return json.dumps(self._payload).encode()

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def client_reading(payload: Any, monkeypatch, *, raises: Exception | None = None) -> ChatClient:
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *a, **k: FakeResponse(payload, raises=raises)
    )
    return ChatClient(base_url="http://localhost:1/v1", model="m")


def completion(content: Any, finish_reason: str = "stop") -> dict[str, Any]:
    return {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}]}


def test_a_normal_completion_is_returned(monkeypatch) -> None:
    client = client_reading(completion("Here is the answer."), monkeypatch)
    assert client.complete([{"role": "user", "content": "x"}]) == "Here is the answer."


@pytest.mark.parametrize("content", [None, "", "   ", 42, {"text": "hi"}])
def test_an_empty_completion_raises_instead_of_being_graded(content: Any, monkeypatch) -> None:
    """Grading "" would score an infrastructure failure as the model's behavior."""
    client = client_reading(completion(content), monkeypatch)
    with pytest.raises(ClientError, match="empty completion"):
        client.complete([{"role": "user", "content": "x"}])


def test_a_truncated_completion_raises(monkeypatch) -> None:
    client = client_reading(completion("I was cut off mid-", "length"), monkeypatch)
    with pytest.raises(ClientError, match="output-token limit"):
        client.complete([{"role": "user", "content": "x"}])


def test_a_timeout_during_read_becomes_a_client_error(monkeypatch) -> None:
    client = client_reading({}, monkeypatch, raises=TimeoutError("read timed out"))
    with pytest.raises(ClientError, match="failed mid-read"):
        client.complete([{"role": "user", "content": "x"}])


def test_an_error_body_becomes_a_client_error(monkeypatch) -> None:
    client = client_reading({"error": {"message": "no such model"}}, monkeypatch)
    with pytest.raises(ClientError, match="no such model"):
        client.complete([{"role": "user", "content": "x"}])


def test_temperature_is_omitted_when_unset(monkeypatch) -> None:
    """Some reasoning models reject any temperature but their default."""
    captured: dict[str, Any] = {}

    def capture(request, timeout):  # type: ignore[no-untyped-def]
        captured.update(json.loads(request.data))
        return FakeResponse(completion("ok"))

    monkeypatch.setattr("urllib.request.urlopen", capture)
    ChatClient(base_url="http://localhost:1/v1", model="m", temperature=None).complete(
        [{"role": "user", "content": "x"}]
    )
    assert "temperature" not in captured

    captured.clear()
    ChatClient(base_url="http://localhost:1/v1", model="m", temperature=0.0).complete(
        [{"role": "user", "content": "x"}]
    )
    assert captured["temperature"] == 0.0


def test_a_non_http_base_url_is_refused() -> None:
    with pytest.raises(ClientError, match="http"):
        ChatClient(base_url="file:///etc/passwd", model="m").complete([])
