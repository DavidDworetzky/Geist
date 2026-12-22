import asyncio
import ipaddress
import json
import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI, HTTPException

from app import inference_client as client
from app import inference_console as console
from app import inference_desktop as desktop
from app import inference_tailscale as ts
from app.inference_console import TailnetAccess


def test_pinned_transport_revalidates_on_every_request(status, monkeypatch):
    calls = []
    now = 0.0
    monkeypatch.setattr(client, "time", SimpleNamespace(monotonic=lambda: now))

    def send(self, request):
        calls.append(request.url.host)
        return httpx.Response(200)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    monkeypatch.setattr(client.ssl.SSLContext, "load_verify_locations", lambda *a, **kw: None)
    target, identity = client.verified_target(client.Target(host="home", tailscale=True))
    base = client.address(target)
    lookup = Mock(wraps=ts._status)
    monkeypatch.setattr(ts, "_status", lookup)
    with client.transport("test", identity=identity) as session:
        session.get(base + "/v1/models")
        now = 1.9
        session.post(base + "/v1/chat/completions")
        with pytest.raises(httpx.ConnectError):
            session.get("https://100.64.1.2:9000/v1/models")
        with pytest.raises(httpx.ConnectError):
            session.get("http://100.64.1.2:8443/v1/models")
        assert lookup.call_count == 1
        now = 2.0
        status["BackendState"] = "Stopped"
        with pytest.raises(httpx.ConnectError, match="Connect to Tailscale"):
            session.get(base + "/v1/models")
        status["BackendState"] = "Running"
        status["Peer"]["p"]["ID"] = "replacement"
        with pytest.raises(httpx.ConnectError, match="device changed"):
            session.post(base + "/v1/chat/completions")
        assert lookup.call_count == 3
    assert calls == ["100.64.1.2", "100.64.1.2"]


@pytest.fixture
def status(monkeypatch):
    data = {
        "BackendState": "Running",
        "Self": {"ID": "self", "TailscaleIPs": ["100.64.1.1"], "DNSName": "travel.test.ts.net."},
        "Peer": {
            "p": {
                "ID": "home",
                "TailscaleIPs": ["100.64.1.2", "fd7a:115c:a1e0::1"],
                "DNSName": "home.test.ts.net.",
                "UserID": 123,
            }
        },
    }
    monkeypatch.setattr(ts, "_status", lambda: json.dumps(data).encode())
    monkeypatch.setattr(
        ts.psutil,
        "net_if_addrs",
        lambda: {"vpn": [SimpleNamespace(address="100.64.1.1", family=socket.AF_INET)]},
    )
    return data


def test_discovery_and_pinned_identity(status, monkeypatch):
    assert client.devices() == {
        "local": {"host": "100.64.1.1", "name": "travel.test.ts.net"},
        "peers": [{"host": "100.64.1.2", "name": "home.test.ts.net"}],
    }
    target = client.Target(host="HOME.test.ts.net.", tailscale=True)

    def probe(peer):
        assert peer.host == "100.64.1.2"
        return "a" * 64, "certificate"

    monkeypatch.setattr(client, "probe", probe)
    inspected = client.inspect_target(target)
    assert client.inspect_target(client.Target(host="home", tailscale=True)) == inspected
    status["Peer"]["p"]["ID"] = "replacement"
    with pytest.raises(HTTPException, match="device changed"):
        client.pair(client.Confirm(**target.model_dump(), **inspected))


def test_transport_retries_only_transient_lookups(status, monkeypatch):
    lookup = Mock(side_effect=[b"malformed", json.dumps(status).encode(), OSError(), OSError()])
    monkeypatch.setattr(ts, "_status", lookup)
    assert client._TransportNetwork().current().local.id == "self"
    assert lookup.call_count == 2
    with pytest.raises(httpx.ConnectError, match="Unable to verify Tailscale"):
        client._TransportNetwork().current()
    assert lookup.call_count == 4


@pytest.mark.parametrize("identity", [None, "invalid", 10**63])
def test_invalid_saved_identity_is_not_offered_or_loaded(tmp_path, monkeypatch, identity):
    monkeypatch.setattr(client, "default_data_dir", lambda: tmp_path)
    fingerprint = "a" * 64
    path = client.record_path(fingerprint)
    path.parent.mkdir()
    record = {"model": "demo", "base": "https://100.64.1.2:8443", "tools": False}
    path.write_text(json.dumps({**record, "tailscale": identity}))
    assert not list(client.paired_models())
    with pytest.raises(ValueError, match="Invalid saved Tailscale identity"):
        client.create_paired_agent(fingerprint, None, "demo", {})


def test_offline_paired_agent_reports_configuration_error(status, tmp_path, monkeypatch):
    monkeypatch.setattr(client, "default_data_dir", lambda: tmp_path)
    monkeypatch.setattr(client.ssl.SSLContext, "load_verify_locations", lambda *a, **kw: None)
    fingerprint = "a" * 64
    path = client.record_path(fingerprint)
    path.parent.mkdir()
    path.write_text(
        json.dumps(
            {
                "model": "demo",
                "base": "https://100.64.1.2:8443",
                "tools": False,
                "cert": "test",
                "token": "test",
                "tailscale": "b" * 64,
            }
        )
    )
    status["BackendState"] = "Stopped"
    assert len(list(client.paired_models())) == 1
    with pytest.raises(ValueError, match="Connect to Tailscale"):
        client.create_paired_agent(fingerprint, None, "demo", {})


@pytest.mark.parametrize("address", ["100.100.0.5", "100.100.100.5", "100.100.100.100"])
def test_reserved_ranges_are_not_discoverable(status, address):
    # https://tailscale.com/docs/reference/reserved-ip-addresses
    status["Peer"]["p"]["TailscaleIPs"] = [address]
    assert ts.network().peers == ()


def test_reject_unverified_devices(status):
    for host in (
        "localhost",
        "100.64.1.1",
        "https://home",
        "100.65.2.2",
        "100.100.100.100",
        "192.168.1.1",
    ):
        with pytest.raises(ts.TailnetError):
            ts.network().resolve(host)
    status["Peer"]["other"] = {
        "ID": "other",
        "TailscaleIPs": ["100.64.1.3"],
        "DNSName": "home.other.",
    }
    with pytest.raises(ts.TailnetError):
        ts.network().resolve("home")
    status["Self"]["TailscaleIPs"] = ["100.64.2.1"]
    with pytest.raises(ts.TailnetError):
        ts.network()
    status["BackendState"] = "Stopped"
    with pytest.raises(HTTPException):
        client.devices()


@pytest.mark.asyncio
async def test_desktop_rejects_non_tailnet_interface_before_launch(status, monkeypatch):
    app = FastAPI()
    app.include_router(desktop.router)
    app.state.start_host = Mock()
    monkeypatch.setattr(desktop, "interfaces", lambda: ["100.64.1.1", "192.168.1.2"])
    monkeypatch.setattr("app.main.run_controls.active", lambda: False)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as session:
        response = await session.post(
            "/start", json={"host": "192.168.1.2", "model": "demo", "tailscale": True}
        )
    assert response.status_code == 503
    assert "current Tailscale address" in response.json()["detail"]
    app.state.start_host.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_desktop_forwards_tailscale_only_when_selected(monkeypatch, enabled):
    spawn = AsyncMock(side_effect=OSError("simulated launch failure"))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    modes = desktop.DesktopModes(FastAPI(), None, None, False)
    spec = desktop.Start(host="100.64.1.1", model="demo", tailscale=enabled)
    with pytest.raises(OSError, match="simulated launch failure"):
        await modes.host(spec, [])
    assert spawn.await_args.args.count("--tailscale") == int(enabled)


@pytest.mark.asyncio
async def test_gate_rejects_websocket_before_dispatch(status):
    app = AsyncMock()
    send = AsyncMock()
    gate = TailnetAccess(app, ts.network())
    await gate({"type": "websocket", "client": ("192.168.1.2", 8443)}, AsyncMock(), send)
    send.assert_awaited_once_with({"type": "websocket.close", "code": 1008})
    app.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("recover", [True, False])
async def test_monitor_blocks_requests_during_one_retry(status, monkeypatch, recover):
    gate = TailnetAccess(FastAPI(), ts.network())
    server = SimpleNamespace(should_exit=False)
    attempts = 0

    async def lookup(fn):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ts.TailnetLookupError("timeout")
        assert gate.expires == 0
        if not recover:
            raise ts.TailnetLookupError("timeout")
        return fn()

    async def stop(delay):
        server.should_exit = True

    monkeypatch.setattr(console, "asyncio", SimpleNamespace(to_thread=lookup, sleep=stop))
    await gate.monitor(server)
    assert attempts == 2
    assert gate.lost is not recover
    assert (gate.expires > 0) is recover


@pytest.mark.asyncio
async def test_tailnet_socket_and_disconnect(status):
    app = FastAPI()

    @app.get("/")
    def ok():
        return True

    gate = TailnetAccess(app, ts.network())

    async def request(ip):
        transport = httpx.ASGITransport(app=gate, client=(ip, 10000))
        async with httpx.AsyncClient(transport=transport, base_url="https://test") as session:
            return await session.get("/", headers={"X-Forwarded-For": "100.64.1.2"})

    assert (await request("100.64.1.2")).status_code == 200
    assert (await request("192.168.1.2")).status_code == 403
    status["BackendState"] = "Stopped"
    server = SimpleNamespace(should_exit=False)
    await gate.monitor(server)
    assert server.should_exit and gate.lost
    assert (await request("100.64.1.2")).status_code == 403


@pytest.mark.asyncio
async def test_slow_refresh_has_headroom_and_stale_peers_expire(status, monkeypatch):
    now = 0.0
    monkeypatch.setattr(console, "time", SimpleNamespace(monotonic=lambda: now))
    gate = TailnetAccess(FastAPI(), ts.network())
    status["Self"]["DNSName"] = "renamed.test.ts.net."
    server = SimpleNamespace(should_exit=False)
    remaining = []

    async def slow_lookup(fn):
        nonlocal now
        now += 5.2
        remaining.append(gate.expires - now)
        return fn()

    async def sleep(delay):
        nonlocal now
        now += delay
        server.should_exit = len(remaining) == 2

    monkeypatch.setattr(console, "asyncio", SimpleNamespace(to_thread=slow_lookup, sleep=sleep))
    await gate.monitor(server)
    assert not gate.lost and gate.net.local.name == "renamed.test.ts.net"
    assert min(remaining) >= 2
    assert gate.expires == pytest.approx(now - gate.REFRESH_SECONDS + 10)
    now = gate.expires
    transport = httpx.ASGITransport(app=gate, client=("100.64.1.2", 10000))
    async with httpx.AsyncClient(transport=transport, base_url="https://test") as session:
        assert (await session.get("/")).status_code == 403


@pytest.mark.parametrize(
    "failure", [None, ts.TailnetError("offline"), RuntimeError("lookup failed")]
)
def test_host_exit_status(tmp_path, monkeypatch, failure):
    address = ipaddress.ip_address("127.0.0.1")
    net = ts.Tailnet(ts.Device("self", str(address), "home"), ())
    monkeypatch.setattr(console, "network", Mock(side_effect=[net, failure]))
    monkeypatch.setattr(console, "ensure_identity", lambda path: (path / "test.pem", "test"))
    monkeypatch.setattr(console, "InferenceModel", Mock())

    async def serve_until_exit(server, listener, ready):
        if failure is None:
            server.should_exit = True
        async with asyncio.timeout(5):
            while not server.should_exit:
                await asyncio.sleep(0.01)
        return True

    monkeypatch.setattr(console, "_serve_until_exit", serve_until_exit)
    args = SimpleNamespace(
        tailscale=True,
        port=0,
        model="test",
        llama_backend=None,
        llama_device=None,
        allow_system_ram=False,
    )
    assert console.serve(args, address, tmp_path) == (1 if failure else 0)
