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


def test_paired_agent_preserves_base_url_and_pins_all_http_traffic(tmp_path, monkeypatch):
    import httpx

    from app import inference_client as peers

    monkeypatch.setenv("GEIST_DATA_DIR", str(tmp_path))
    fingerprint = "e" * 64
    path = peers.record_path(fingerprint)
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "base": "https://127.0.0.1:8443",
                "cert": "test-cert",
                "token": "secret-token",
                "model": "demo",
                "tools": True,
            }
        )
    )
    seen = []

    def respond(request):
        seen.append((str(request.url), request.headers.get("authorization")))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            },
        )

    def fake_transport(cert, *, base_url=None):
        assert cert == "test-cert"
        return httpx.Client(transport=httpx.MockTransport(respond), base_url=base_url or "")

    monkeypatch.setattr(peers, "transport", fake_transport)
    agent = peers.create_paired_agent(fingerprint, None, "demo", {})
    try:
        assert agent.base_url == "https://127.0.0.1:8443/v1"
        assert str(agent.client.base_url).rstrip("/") == "https://127.0.0.1:8443/v1"
        assert agent.backup_providers == []
        http_clients = [v for v in vars(agent).values() if isinstance(v, httpx.Client)]
        assert http_clients == [agent.client]
        result = agent._make_request(
            {"model": "demo", "messages": [{"role": "user", "content": "hi"}]}
        )
        assert result["choices"][0]["message"]["content"] == "ok"
        assert seen == [("https://127.0.0.1:8443/v1/chat/completions", "Bearer secret-token")]
    finally:
        agent.client.close()


@pytest.mark.asyncio
async def test_malformed_peer_records_do_not_break_model_endpoints(tmp_path, monkeypatch):
    from app import inference_client as peers
    from app.api.v1.endpoints import models

    monkeypatch.setenv("GEIST_DATA_DIR", str(tmp_path))
    good_fp = "f" * 64
    good_provider = "geist-host-" + good_fp
    path = peers.record_path(good_fp)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"base": "https://127.0.0.1:8443", "model": "demo", "tools": True}))
    peers.record_path("1" * 64).write_text("{corrupt")
    peers.record_path("2" * 64).write_text("[]")
    peers.record_path("3" * 64).write_text(json.dumps({"base": "https://127.0.0.1:8443"}))
    peers.record_path("4" * 64).write_text(
        json.dumps({"base": "https://127.0.0.1:8443", "model": "", "tools": True})
    )
    peers.record_path("5" * 64).write_text(
        json.dumps({"base": "https://127.0.0.1:8443", "model": "bad", "tools": "yes"})
    )

    available = await models.get_available_models()
    providers = await models.get_providers()
    by_provider = await models.get_models_by_provider(good_provider)

    assert good_provider in available.providers
    assert [m.id for m in available.providers[good_provider]] == ["demo"]
    assert good_provider in providers
    assert all("geist-host-" + d * 64 not in providers for d in ("1", "2", "3", "4", "5"))
    assert [m.id for m in by_provider] == ["demo"]


def test_pair_handles_corrupt_record_revocation_and_ip_change(tmp_path, monkeypatch):
    import httpx

    from app import inference_client as peers

    monkeypatch.setenv("GEIST_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(peers, "pending", {})
    fp = "9" * 64
    target = peers.Confirm(host="127.0.0.1", fingerprint=fp)
    monkeypatch.setattr(peers, "probe", lambda _: (fp, "test-cert"))

    # 1. Corrupt existing peer file falls back to fresh pending pairing token.
    path = peers.record_path(fp)
    path.parent.mkdir(parents=True)
    path.write_text("{bad json")
    posted_tokens = []

    def respond_pending(request):
        if request.url.path == "/pair":
            posted_tokens.append(request.headers["x-geist-pairing"])
            return httpx.Response(200, json={"status": "pending"})
        return httpx.Response(401)

    monkeypatch.setattr(
        peers, "transport", lambda _: httpx.Client(transport=httpx.MockTransport(respond_pending))
    )
    assert peers.pair(target)["status"] == "pending"
    assert len(posted_tokens) == 1

    # 2. Revoked existing token is discarded and never re-submitted to /pair.
    peers.pending.clear()
    path.write_text(
        json.dumps(
            {
                "base": "https://127.0.0.1:8443",
                "cert": "test-cert",
                "token": "revoked-old-token",
                "model": "demo",
                "tools": True,
            }
        )
    )
    posted_tokens.clear()
    res = peers.pair(target)
    assert res["status"] == "pending"
    assert len(posted_tokens) == 1
    assert posted_tokens[0] != "revoked-old-token"
    assert not path.exists()

    # 3. Valid existing token at a new IP updates base URL directly without /pair.
    peers.pending.clear()
    path.write_text(
        json.dumps(
            {
                "base": "https://127.0.0.1:8443",
                "cert": "test-cert",
                "token": "valid-token",
                "model": "demo",
                "tools": True,
            }
        )
    )
    new_target = peers.Confirm(host="10.0.0.5", fingerprint=fp)

    def respond_valid(request):
        assert request.url.path == "/v1/models"
        assert request.headers["authorization"] == "Bearer valid-token"
        return httpx.Response(200, json={"data": [{"id": "demo", "capabilities": {"tools": True}}]})

    monkeypatch.setattr(
        peers, "transport", lambda _: httpx.Client(transport=httpx.MockTransport(respond_valid))
    )
    paired = peers.pair(new_target)
    assert paired["status"] == "paired"
    assert json.loads(path.read_text())["base"] == "https://10.0.0.5:8443"


def test_private_dir_and_atomic_write_permissions_and_corrupt_store(tmp_path):
    from app.inference_pairing import atomic_write, ensure_private_dir

    loose_dir = tmp_path / "host"
    loose_dir.mkdir(mode=0o755)
    ensure_private_dir(loose_dir)
    identity, _ = ensure_identity(loose_dir)
    target_file = loose_dir / "secret.json"
    atomic_write(target_file, b"{}")
    if os.name == "posix":
        assert (loose_dir.stat().st_mode & 0o777) == 0o700
        assert (identity.stat().st_mode & 0o777) == 0o600
        assert (target_file.stat().st_mode & 0o777) == 0o600

    clients_file = loose_dir / "clients.json"
    clients_file.write_text("{truncated")
    pairings = Pairings(loose_dir)
    assert pairings.clients == {}
    assert (loose_dir / "clients.json.corrupt").exists()
    assert not pairings.authorized("anything")


def test_empty_tool_arguments_and_busy_lock_not_leaked_on_errors():
    class FailingEvents(Model):
        def __init__(self):
            super().__init__()
            self.fail_once = True

        def events(self, messages, tools, config):
            if self.fail_once:
                self.fail_once = False
                raise RuntimeError("setup failure")
            return super().events(messages, tools, config)

    model = FailingEvents()
    app = create_inference_app(model, bool)
    with TestClient(app, headers={"Authorization": "Bearer test"}, raise_server_exceptions=False) as c:
        resp = c.post("/v1/chat/completions", json=payload("boom"))
        assert resp.status_code == 500
        assert not app.state.generating()
        ok = c.post(
            "/v1/chat/completions",
            json=payload(
                "",
                messages=[
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {"name": "ping", "arguments": ""},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call-1", "content": "pong"},
                ],
            ),
        )
        assert ok.status_code == 200
        assert "pong" in ok.json()["choices"][0]["message"]["content"]


def test_inference_model_close_and_load_handle_cleanup_failures():
    from types import SimpleNamespace

    from app.inference_host import InferenceModel

    class BrokenCleanupRunner:
        supports_native_tool_calling = True

        def __init__(self, *, fail_load=False):
            self.fail_load = fail_load

        def load(self, model_id, config):
            if self.fail_load:
                raise RuntimeError("original load failure")

        def cleanup(self):
            raise OSError("cleanup boom")

    instance = InferenceModel.__new__(InferenceModel)
    instance.runner = BrokenCleanupRunner()
    instance.close()
    assert instance.runner is None

    instance.artifact = SimpleNamespace(backend="mlx_llama", id="test")
    instance.path = "/tmp/model"
    instance.model_id = "test-model"
    instance.hardware = {}
    instance.manager = None

    import agents.architectures.mlx_llama_runner as mlx_mod

    orig = mlx_mod.MLXLlamaRunner
    mlx_mod.MLXLlamaRunner = lambda: BrokenCleanupRunner(fail_load=True)  # type: ignore[assignment]
    try:
        with pytest.raises(RuntimeError, match="original load failure"):
            instance.load()
        assert instance.runner is None
    finally:
        mlx_mod.MLXLlamaRunner = orig


def test_user_settings_handles_none_online_provider():
    from app.models.user_settings import AgentFactoryConfig, UserSettingsResponse

    settings = UserSettingsResponse.model_construct(
        default_agent_type="online",
        default_online_model="gpt-4",
        default_online_provider=None,
    )
    config = AgentFactoryConfig.from_user_settings(settings)
    assert config.agent_type == "online"
    assert config.model == "gpt-4"


@pytest.mark.asyncio
async def test_desktop_switch_cancels_stuck_http_and_catches_unexpected_errors(monkeypatch):
    import asyncio
    from contextlib import asynccontextmanager

    from fastapi import FastAPI

    from app import main
    from app.inference_desktop import DesktopModes

    @asynccontextmanager
    async def lifespan(app):
        yield

    async def fail_unexpected(spec, hardware):
        raise KeyError("unexpected error")

    app = FastAPI(lifespan=lifespan)
    modes = DesktopModes(app, None, None, False, drain_timeout=0.05)
    monkeypatch.setattr(main, "_clear_local_agent_cache", lambda: [])
    monkeypatch.setattr(modes, "host", fail_unexpected)

    await modes.open_normal()
    stuck_event = asyncio.Event()
    stuck_task = asyncio.create_task(stuck_event.wait())
    modes.connections.add((stuck_task, "http"))

    await asyncio.wait_for(modes.switch(None, {}), timeout=2)
    assert stuck_task.cancelled()
    assert app.state.inference_error == "'unexpected error'"
    assert modes.current is app
    await modes.normal_lifespan.__aexit__(None, None, None)

    # Calling switch without an active normal_lifespan reports an error cleanly (no AssertionError).
    modes.normal_lifespan = None
    await modes.switch(None, {})
    assert app.state.inference_error == "Normal lifespan was not active"
    await modes.normal_lifespan.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_desktop_control_and_refresh_handle_broken_pipe(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    import httpx
    from fastapi import FastAPI

    from app.inference_desktop import DesktopModes, Start

    class BrokenWriter:
        def __init__(self, *, fail_on_prefix: bytes):
            self.fail_on_prefix = fail_on_prefix
            self.last = b""

        def write(self, data):
            self.last = data

        async def drain(self):
            if self.last.startswith(self.fail_on_prefix):
                raise BrokenPipeError("child stdin closed")

        def close(self):
            pass

    def make_child(*, emit_ready: bool, fail_on_prefix: bytes):
        class FakeReader:
            def __init__(self):
                self.sent = not emit_ready
                self.gate = asyncio.Event()

            def __aiter__(self):
                return self

            async def __anext__(self):
                if not self.sent:
                    self.sent = True
                    return (
                        json.dumps(
                            {
                                "event": "geist.inference.ready",
                                "host": "127.0.0.1",
                                "port": 8443,
                                "model": "demo",
                                "fingerprint": "a" * 64,
                            }
                        ).encode()
                        + b"\n"
                    )
                await self.gate.wait()
                raise StopAsyncIteration

        reader = FakeReader()

        class FakeChild:
            pid = os.getpid()
            returncode = None
            stdin = BrokenWriter(fail_on_prefix=fail_on_prefix)
            stdout = reader

            async def wait(self):
                self.returncode = 1
                reader.gate.set()
                return 1

            def kill(self):
                self.returncode = -9
                reader.gate.set()

        return FakeChild()

    monkeypatch.setattr(
        "app.security.operator.ConfiguredTokenAuthenticator.authenticate",
        lambda self, req, is_loopback=True: SimpleNamespace(),
    )

    # 1. Control endpoint returns 409 (not 500) on BrokenPipeError and triggers stop.
    async def exec_control(*args, **kwargs):
        return make_child(emit_ready=False, fail_on_prefix=b"approve ")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", exec_control)
    modes = DesktopModes(FastAPI(), None, None, False)
    host_task = asyncio.create_task(
        modes.host(Start(host="127.0.0.1", port=8443, model="demo"), [])
    )
    for _ in range(50):
        if modes.current is not None and modes.current is not modes.app:
            break
        await asyncio.sleep(0.01)
    assert modes.current is not None and modes.current is not modes.app
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=modes.current),
        base_url="http://127.0.0.1",
    ) as client:
        response = await client.post("/api/v1/inference-hosts/control/approve/0123456789ab")
        assert response.status_code == 409
    await asyncio.wait_for(host_task, timeout=2)

    # 2. Refresh loop handles BrokenPipeError cleanly and stops the host without raising.
    async def exec_refresh(*args, **kwargs):
        return make_child(emit_ready=True, fail_on_prefix=b"status\n")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", exec_refresh)
    modes2 = DesktopModes(FastAPI(), None, None, False)
    await asyncio.wait_for(
        modes2.host(Start(host="127.0.0.1", port=8443, model="demo"), []), timeout=2
    )
    assert modes2.stop_host.is_set()


def test_inference_hosts_router_only_mounted_for_loopback():
    from app.main import create_app

    remote_app = create_app(loopback_only=False)
    loopback_app = create_app(loopback_only=True)
    remote_paths = {route.path for route in remote_app.routes}
    loopback_paths = {route.path for route in loopback_app.routes}
    assert "/api/v1/inference-hosts/pair" not in remote_paths
    assert "/api/v1/inference-hosts/pair" in loopback_paths
