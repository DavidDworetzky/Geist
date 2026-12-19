import json
import socket
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, HTTPException

from app import inference_client as client
from app import inference_tailscale as ts
from app.inference_console import TailnetAccess


def test_pinned_transport_revalidates_on_every_request(status, monkeypatch):
    calls = []

    def send(self, request):
        calls.append(request.url.host)
        return httpx.Response(200)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    monkeypatch.setattr(client.ssl.SSLContext, "load_verify_locations", lambda *a, **kw: None)
    target, identity = client.verified_target(client.Target(host="home", tailscale=True))
    base = client.address(target)
    with client.transport("test", identity=identity) as session:
        session.get(base + "/v1/models")
        with pytest.raises(httpx.ConnectError):
            session.get("https://100.64.1.2:9000/v1/models")
        status["Peer"]["p"]["ID"] = "replacement"
        with pytest.raises(httpx.ConnectError):
            session.post(base + "/v1/chat/completions")
    assert calls == ["100.64.1.2"]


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
    assert server.should_exit
    assert (await request("100.64.1.2")).status_code == 403
