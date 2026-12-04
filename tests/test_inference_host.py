import hashlib
import json
import os
import secrets
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from agents.models.tool_calling import ModelEvent, ModelTurn, ToolCall
from app.inference_host import create_inference_app
from app.inference_pairing import Pairings, add_pairing, ensure_identity


class Model:
    model_id = "test-model"
    supports_tools = True

    def __init__(self):
        self.finished = 0

    def events(self, messages, tools, config):
        try:
            text = "|".join(m.content or "" for m in messages)
            if text == "FAIL":
                raise ValueError("private runner diagnostics")
            yield ModelEvent.text_delta(text)
            calls = [ToolCall("one", tools[0].name, {"q": "hello"})] if tools else []
            yield ModelEvent.turn_complete(ModelTurn(text=text, tool_calls=calls))
        finally:
            self.finished += 1

    def close(self):
        pass


def payload(text, **extra):
    return {"model": "test-model", "messages": [{"role": "user", "content": text}], **extra}


def test_isolated_turns_and_routes(caplog):
    model = Model()
    app = create_inference_app(model, lambda token: token in ("alice", "bob"))
    with TestClient(app) as client:
        assert client.get("/v1/models").status_code == 401
        client.headers["Authorization"] = "Bearer alice"
        for path in ("/agent/chat_sessions", "/api/v1/memory", "/openapi.json", "/docs"):
            assert client.get(path).status_code == 404
        request = payload("private client memory")
        result = client.post("/v1/chat/completions", json=request).json()
        assert result["choices"][0]["message"]["content"] == "private client memory"
        client.headers["Authorization"] = "Bearer bob"
        chunks = client.post("/v1/chat/completions", json=payload("fresh", stream=True)).text
        assert "fresh" in chunks and "private client memory" not in chunks
        assert chunks.endswith("data: [DONE]\n\n")
        assert "private client memory" not in caplog.text
        response = client.post("/v1/chat/completions", json=payload("FAIL"))
        assert response.status_code == 503
        assert "private runner diagnostics" not in response.text
        assert client.post("/v1/chat/completions", json=payload("again")).status_code == 200
        assert model.finished == 4


def test_tools_and_result():
    app = create_inference_app(Model(), lambda token: True)
    tool = {"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}
    with TestClient(app, headers={"Authorization": "Bearer test"}) as client:
        first = client.post("/v1/chat/completions", json=payload("call", tools=[tool]))
        choice = first.json()["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        assert json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]) == {
            "q": "hello"
        }
        messages = [
            choice["message"],
            {"role": "tool", "tool_call_id": "one", "content": "client result"},
        ]
        result = client.post("/v1/chat/completions", json=payload("", messages=messages))
        assert "client result" in result.json()["choices"][0]["message"]["content"]


def test_host_busy():
    entered, resume = threading.Event(), threading.Event()

    class Slow(Model):
        def events(self, *args):
            entered.set()
            assert resume.wait(5)
            yield from super().events(*args)

    with (
        TestClient(
            create_inference_app(Slow(), bool), headers={"Authorization": "Bearer test"}
        ) as client,
        ThreadPoolExecutor(1) as pool,
    ):
        pending = pool.submit(client.post, "/v1/chat/completions", json=payload("one"))
        try:
            assert entered.wait(5)
            assert client.post("/v1/chat/completions", json=payload("two")).status_code == 429
        finally:
            resume.set()
        assert pending.result().status_code == 200


def test_host_identity_and_revocation(tmp_path):
    identity, fingerprint = ensure_identity(tmp_path)
    assert len(fingerprint) == 64
    assert ensure_identity(tmp_path) == (identity, fingerprint)
    pairings = Pairings(tmp_path)
    app = create_inference_app(Model(), pairings.authorized)
    add_pairing(app, pairings)
    token = secrets.token_urlsafe(32)
    headers = {"x-geist-client": "laptop", "x-geist-pairing": token}
    with TestClient(app) as client:
        assert client.post("/pair", headers=headers).json()["status"] == "pending"
        assert not pairings.authorized(token)
        code = hashlib.sha256(token.encode()).hexdigest()[:12]
        assert pairings.decide("approve", code)
        assert client.post("/pair", headers=headers).json()["status"] == "paired"
        assert Pairings(tmp_path).authorized(token)
        assert token not in pairings.path.read_text()
        assert pairings.decide("revoke", code)
        assert not Pairings(tmp_path).authorized(token)


def test_pairing_reserves_capacity_for_other_peers(tmp_path):
    from fastapi import HTTPException

    pairs = Pairings(tmp_path)
    tokens = [secrets.token_urlsafe(32) for _ in range(5)]
    for token in tokens[:4]:
        assert pairs.request("Laptop", token, "192.168.0.2") == "pending"
    assert pairs.request("Laptop", tokens[0], "192.168.0.2") == "pending"
    with pytest.raises(HTTPException) as blocked:
        pairs.request("Laptop", tokens[4], "192.168.0.2")
    assert blocked.value.status_code == 429
    assert pairs.request("Other", tokens[4], "192.168.0.3") == "pending"


def test_peer_inventory_tolerates_bad_records_and_supports_shared_vpn(tmp_path, monkeypatch):
    from fastapi import HTTPException

    from app.inference_client import Target, address, paired_models, record_path

    monkeypatch.setenv("GEIST_DATA_DIR", str(tmp_path))
    base = address(Target(host="100.64.1.2"))
    assert base == "https://100.64.1.2:8443"
    with pytest.raises(HTTPException):
        address(Target(host="100.128.1.2"))
    good = record_path("c" * 64)
    good.parent.mkdir()
    good.write_text(json.dumps({"model": "demo", "tools": True, "base": base}))
    record_path("a" * 64).write_text("{")
    record_path("b" * 64).write_text("[]")
    assert [model["id"] for _, model in paired_models()] == ["demo"]


def test_delayed_pairing_confirmation_reuses_approved_token(tmp_path, monkeypatch):
    import httpx

    from app import inference_client as peers

    fingerprint = "d" * 64
    target = peers.Confirm(host="127.0.0.1", fingerprint=fingerprint)
    tokens = []
    now = 0

    def respond(request):
        if request.url.path == "/pair":
            tokens.append(request.headers["x-geist-pairing"])
            status = "paired" if len(tokens) > 1 and tokens[-1] == tokens[0] else "pending"
            return httpx.Response(200, json={"status": status})
        return httpx.Response(200, json={"data": [{"id": "demo", "capabilities": {"tools": True}}]})

    monkeypatch.setenv("GEIST_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(peers, "pending", {})
    monkeypatch.setattr(peers, "probe", lambda _: (fingerprint, "test certificate"))
    monkeypatch.setattr(peers.time, "monotonic", lambda: now)
    monkeypatch.setattr(
        peers, "transport", lambda _: httpx.Client(transport=httpx.MockTransport(respond))
    )
    assert peers.pair(target)["status"] == "pending"
    now = 180
    assert peers.pair(target)["status"] == "paired"
    assert fingerprint not in peers.pending


@pytest.mark.asyncio
async def test_paired_model_selection_and_identity_failures(tmp_path, monkeypatch):
    from fastapi import HTTPException

    from app import inference_client as peers
    from app.api.v1.endpoints import models
    from app.models.user_settings import AgentFactoryConfig, UserSettingsResponse

    monkeypatch.setenv("GEIST_DATA_DIR", str(tmp_path))
    fingerprint = "b" * 64
    provider = "geist-host-" + fingerprint
    path = peers.record_path(fingerprint)
    path.parent.mkdir()
    path.write_text(json.dumps({"base": "https://127.0.0.1:8443", "model": "demo", "tools": True}))
    assert provider in await models.get_providers()
    assert [entry.id for entry in await models.get_models_by_provider(provider)] == ["demo"]
    settings = UserSettingsResponse.model_construct(
        default_agent_type="online", default_online_model="demo", default_online_provider=provider
    )
    assert (
        AgentFactoryConfig.from_user_settings(settings).endpoint == "geist-paired://" + fingerprint
    )
    with pytest.raises(ValueError, match="Host model changed"):
        peers.create_paired_agent(fingerprint, None, "different", {})
    target = peers.Confirm(host="127.0.0.1", fingerprint=fingerprint)
    monkeypatch.setattr(peers, "probe", lambda _: ("a" * 64, "test cert"))
    assert peers.inspect_target(target)["fingerprint"] == "a" * 64
    with pytest.raises(HTTPException) as mismatch:
        peers.pair(target)
    assert mismatch.value.status_code == 409


def test_online_agent_refreshes_only_after_configuration_changes(monkeypatch):
    from agents.agent_type import AgentType
    from app import main, online_configuration

    key = AgentType.HTTPAGENT
    monkeypatch.setitem(main.agent_cache, key, None)
    monkeypatch.setitem(main._agent_cache_signatures, key, None)
    monkeypatch.setitem(main.agent_mappings, key, object)
    first = main.get_or_create_agent(key)
    assert main.get_or_create_agent(key) is first
    online_configuration.invalidate_online_agent()
    assert main.get_or_create_agent(key) is not first


@pytest.mark.asyncio
async def test_desktop_restores_normal_lifespan_after_host_failure(monkeypatch):
    from contextlib import asynccontextmanager

    from fastapi import FastAPI

    from app import main
    from app.inference_desktop import DesktopModes

    events = []

    @asynccontextmanager
    async def lifespan(app):
        events.append("normal started")
        yield
        events.append("normal stopped")

    async def fail_host(spec, hardware):
        events.append("host attempted")
        raise RuntimeError("model unavailable")

    app = FastAPI(lifespan=lifespan)
    modes = DesktopModes(app, None, None, False)
    monkeypatch.setattr(main, "_clear_local_agent_cache", lambda: [])
    monkeypatch.setattr(modes, "host", fail_host)
    await modes.open_normal()
    await modes.switch(None, {})
    assert modes.current is app
    assert app.state.inference_error == "model unavailable"
    assert events == ["normal started", "normal stopped", "host attempted", "normal started"]
    await modes.normal_lifespan.__aexit__(None, None, None)


def test_inference_imports_without_database(tmp_path):
    env = dict(
        os.environ,
        GEIST_DATA_DIR=str(tmp_path),
        SQLITE_DATABASE_PATH=str(tmp_path / "unusable" / "db"),
    )
    script = """
import sys
class Guard:
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith(('sqlalchemy', 'app.main', 'app.models.database', 'app.services.chat_orchestrator', 'adapters.')):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from app.cli import build_parser
from app.inference_console import run_host
from app.inference_host import create_inference_app
from app.services.local_models import LocalModelManager
from agents.architectures.llama_server_runner import LlamaServerRunner
assert build_parser().parse_args(['inference-server', '--model', 'test', '--host', '127.0.0.1']).model == 'test'
"""
    subprocess.run([sys.executable, "-c", script], check=True, env=env)
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_stream_disconnect_releases_generation():
    import asyncio

    model = Model()
    app = create_inference_app(model, bool)
    request = payload("first", stream=True)
    initial = {"type": "http.request", "body": json.dumps(request).encode(), "more_body": False}
    disconnect = asyncio.Event()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "https",
        "path": "/v1/chat/completions",
        "query_string": b"",
        "headers": [(b"authorization", b"Bearer client")],
    }

    async def receive():
        nonlocal initial
        if initial:
            message, initial = initial, None
            return message
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(event):
        if event.get("body"):
            disconnect.set()
            await asyncio.sleep(1)

    await asyncio.wait_for(app(scope, receive, send), timeout=5)
    assert model.finished == 1
    assert not app.state.generating()
    with TestClient(app, headers={"Authorization": "Bearer another-client"}) as client:
        assert client.post("/v1/chat/completions", json=payload("new")).status_code == 200
