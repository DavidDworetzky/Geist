"""Local controls for discovering, verifying and selecting inference peers."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import re
import secrets
import socket
import ssl
import threading
import time
from typing import TYPE_CHECKING

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from zeroconf import ServiceBrowser, ServiceListener, Zeroconf

from app.inference_pairing import atomic_write, ensure_private_dir
from app.inference_tailscale import Tailnet, TailnetError, TailnetLookupError, network
from app.runtime_config import default_data_dir


if TYPE_CHECKING:
    from agents.online_agent import OnlineAgent

router = APIRouter()
lock = threading.RLock()
pending: dict[str, str] = {}
SERVICE = "_geist-infer._tcp.local."


class Target(BaseModel):
    host: str
    port: int = Field(default=8443, ge=1, le=65535)
    tailscale: bool = False


class Confirm(Target):
    fingerprint: str = Field(pattern=r"^[a-f0-9]{64}$")
    identity: str | None = None


@router.get("/tailscale")
def devices():
    try:
        net = network()
        return {"local": net.local.public(), "peers": [peer.public() for peer in net.peers]}
    except TailnetError as error:
        raise HTTPException(503, str(error)) from None


def verified_target(
    target: Target, *, snapshot: Tailnet | None = None
) -> tuple[Target, str | None]:
    if not target.tailscale:
        return target, None
    try:
        net = snapshot if snapshot is not None else network()
        peer = net.resolve(target.host)
    except TailnetError as error:
        raise HTTPException(503, str(error)) from None
    identity = hashlib.sha256(
        json.dumps([net.local.id, net.local.host, peer.id, peer.host, target.port]).encode()
    ).hexdigest()
    return target.model_copy(update={"host": peer.host}), identity


def address(target):
    try:
        ip = ipaddress.ip_address(target.host)
    except ValueError:
        raise HTTPException(400, "Enter a local interface IP address") from None
    shared_vpn = ip in ipaddress.ip_network("100.64.0.0/10")
    if (
        (not ip.is_private and not shared_vpn)
        or ip.is_multicast
        or ip.is_unspecified
        or ip.is_link_local
    ):
        raise HTTPException(400, "Choose a private LAN or VPN address")
    return f"https://[{ip}]:{target.port}" if ip.version == 6 else f"https://{ip}:{target.port}"


def probe(target):
    address(target)
    # The probe sends no application data; the operator checks the digest out of band.
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    try:
        with (
            socket.create_connection((target.host, target.port), timeout=4) as raw,
            context.wrap_socket(raw, server_hostname="geist-inference.local") as channel,
        ):
            cert = channel.getpeercert(binary_form=True)
    except OSError:
        raise HTTPException(503, "Host offline or TLS unavailable") from None
    if not cert:
        raise HTTPException(503, "Host did not present a certificate")
    return hashlib.sha256(cert).hexdigest(), ssl.DER_cert_to_PEM_cert(cert)


class _TailnetConnectionError(httpx.ConnectError):
    pass


class _TransportNetwork:
    """Share a short-lived status lookup only within one pinned client."""

    TTL_SECONDS = 2

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot: Tailnet | None = None
        self._expires = 0.0

    @staticmethod
    def _lookup() -> Tailnet:
        try:
            return network()
        except TailnetLookupError:
            return network()

    def current(self) -> Tailnet:
        with self._lock:
            if self._snapshot is None or time.monotonic() >= self._expires:
                try:
                    self._snapshot = self._lookup()
                except TailnetError as error:
                    raise _TailnetConnectionError(str(error)) from None
                self._expires = time.monotonic() + self.TTL_SECONDS
            return self._snapshot


def transport(
    cert: str, *, base_url: str | None = None, identity: str | None = None
) -> httpx.Client:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.load_verify_locations(cadata=cert)

    tailnet = _TransportNetwork() if identity is not None else None
    local_address = tailnet.current().local.host if tailnet else None

    class PinnedTransport(httpx.HTTPTransport):
        def handle_request(self, request):
            if tailnet is not None:
                try:
                    resolved, current = verified_target(
                        Target(host=request.url.host, port=request.url.port or 443, tailscale=True),
                        snapshot=tailnet.current(),
                    )
                except HTTPException as error:
                    raise _TailnetConnectionError(str(error.detail)) from None
                if (
                    current != identity
                    or request.url.scheme != "https"
                    or resolved.host != request.url.host
                ):
                    raise _TailnetConnectionError(
                        "Tailscale device changed. Inspect the host again."
                    )
            try:
                return super().handle_request(request)
            except httpx.ConnectError as error:
                cause: BaseException | None = error
                while cause is not None:
                    if isinstance(cause, ssl.SSLCertVerificationError):
                        raise httpx.ConnectError(
                            "Host identity changed or certificate expired; verify the fingerprint again"
                        ) from error
                    cause = cause.__cause__
                raise httpx.ConnectError("Inference host offline or unreachable") from error

    client_kwargs: dict[str, object] = {
        "transport": PinnedTransport(verify=context, trust_env=False, local_address=local_address),
        "trust_env": False,
        "follow_redirects": False,
        "timeout": httpx.Timeout(300, connect=5),
    }
    if base_url:
        client_kwargs["base_url"] = base_url
    return httpx.Client(**client_kwargs)  # type: ignore[arg-type]


def record_path(fingerprint):
    if not re.fullmatch("[a-f0-9]{64}", fingerprint):
        raise ValueError("Invalid inference host identity")
    return default_data_dir() / "inference-clients" / (fingerprint + ".json")


@router.get("/nearby")
def nearby():
    class Listener(ServiceListener):
        def __init__(self):
            self.services = set()
            self.lock = threading.Lock()

        def add_service(self, zc, kind, name):
            with self.lock:
                self.services.add(name)

        update_service = add_service

        def remove_service(self, zc, kind, name):
            with self.lock:
                self.services.discard(name)

    result = []
    with Zeroconf() as discovery:
        listener = Listener()
        browser = ServiceBrowser(discovery, SERVICE, listener)
        try:
            time.sleep(1)
            with listener.lock:
                names = sorted(listener.services)[:32]
            for name in names:
                info = discovery.get_service_info(SERVICE, name, timeout=200)
                if info and info.properties.get(b"version") == b"1":
                    for ip in info.parsed_addresses():
                        result.append(
                            {
                                "name": (info.properties.get(b"name") or b"Geist").decode(
                                    errors="replace"
                                ),
                                "host": ip,
                                "port": info.port,
                            }
                        )
        finally:
            browser.cancel()
    return result


@router.post("/inspect")
def inspect_target(target: Target):
    target, identity = verified_target(target)
    fingerprint, _ = probe(target)
    return {"fingerprint": fingerprint, **({"identity": identity} if identity else {})}


@router.post("/pair")
def pair(target: Confirm):
    resolved, identity = verified_target(target)
    if identity != target.identity:
        raise HTTPException(409, "Tailscale device changed. Inspect the host again.")
    fingerprint, cert = probe(resolved)
    if not secrets.compare_digest(fingerprint, target.fingerprint):
        raise HTTPException(409, "Host identity changed; compare fingerprints again")
    path = record_path(fingerprint)
    existing_token: str | None = None
    with lock:
        if path.is_file():
            try:
                loaded = json.loads(path.read_text())
                if (
                    isinstance(loaded, dict)
                    and isinstance(loaded.get("token"), str)
                    and loaded["token"]
                ):
                    existing_token = loaded["token"]
            except (OSError, ValueError, TypeError):
                logging.getLogger(__name__).warning(
                    "Ignoring corrupt inference peer record %s during pairing", path.name
                )
    base = address(resolved)
    from app.online_configuration import invalidate_online_agent

    token: str | None = None
    try:
        with transport(cert, identity=identity) if identity else transport(cert) as client:
            model = None
            if existing_token is not None:
                check = client.get(
                    base + "/v1/models",
                    headers={"Authorization": "Bearer " + existing_token},
                    timeout=5,
                )
                if check.status_code == 200:
                    token = existing_token
                    model = check.json()["data"][0]
                elif check.status_code == 401:
                    with lock:
                        path.unlink(missing_ok=True)
                    invalidate_online_agent()
                else:
                    check.raise_for_status()
            if model is None:
                with lock:
                    if fingerprint not in pending:
                        pending[fingerprint] = secrets.token_urlsafe(32)
                    token = pending[fingerprint]
                status = client.post(
                    base + "/pair",
                    headers={
                        "x-geist-client": re.sub(r"[^A-Za-z0-9 ._-]", "-", socket.gethostname())[
                            :64
                        ]
                        or "Geist client",
                        "x-geist-pairing": token,
                    },
                    timeout=5,
                )
                status.raise_for_status()
                if status.json()["status"] != "paired":
                    return {
                        "status": "pending",
                        "code": hashlib.sha256(token.encode()).hexdigest()[:12],
                    }
                response = client.get(
                    base + "/v1/models", headers={"Authorization": "Bearer " + token}, timeout=5
                )
                response.raise_for_status()
                model = response.json()["data"][0]
    except _TailnetConnectionError as error:
        raise HTTPException(503, str(error)) from None
    except (httpx.HTTPError, ValueError, KeyError, IndexError):
        raise HTTPException(503, "Could not verify the inference server") from None
    ensure_private_dir(path.parent)
    atomic_write(
        path,
        json.dumps(
            {
                "base": base,
                "cert": cert,
                "token": token,
                "model": model["id"],
                "tools": model["capabilities"]["tools"],
                **({"tailscale": identity} if identity else {}),
            }
        ).encode(),
    )
    with lock:
        pending.pop(fingerprint, None)
    invalidate_online_agent()
    return {"status": "paired", "model": model["id"], "provider": "geist-host-" + fingerprint}


def _saved_identity(peer: dict) -> str | None:
    if "tailscale" not in peer:
        return None
    identity = peer["tailscale"]
    if not isinstance(identity, str) or not re.fullmatch("[a-f0-9]{64}", identity):
        raise ValueError("Invalid saved Tailscale identity. Inspect the host again.")
    return identity


def create_paired_agent(fingerprint, agent_context, model, generation_config) -> OnlineAgent:
    from agents.online_agent import OnlineAgent

    peer = json.loads(record_path(fingerprint).read_text())
    if peer["model"] != model:
        raise ValueError("Host model changed; select the model again")
    identity = _saved_identity(peer)
    base_url = peer["base"] + "/v1"
    agent = OnlineAgent(
        agent_context,
        base_url=base_url,
        model=model,
        api_key=peer["token"],
        supports_native_tool_calling=peer["tools"],
        generation_config=generation_config,
        backup_providers=[],
        max_retries=1,
    )
    agent.client.close()
    if identity is not None:
        try:
            agent.client = transport(peer["cert"], base_url=base_url, identity=identity)
        except _TailnetConnectionError as error:
            raise ValueError(str(error)) from None
    else:
        agent.client = transport(peer["cert"], base_url=base_url)
    return agent


def paired_models():
    directory = default_data_dir() / "inference-clients"
    for path in sorted(directory.glob("*.json")):
        if re.fullmatch("[a-f0-9]{64}", path.stem):
            try:
                record = json.loads(path.read_text())
                if not (
                    isinstance(record, dict)
                    and isinstance(record["model"], str)
                    and record["model"].strip()
                    and isinstance(record["base"], str)
                    and record["base"].strip()
                    and isinstance(record["tools"], bool)
                ):
                    raise ValueError
                identity = _saved_identity(record)
            except (OSError, ValueError, TypeError, KeyError):
                logging.getLogger(__name__).warning(
                    "Skipping unreadable inference peer %s", path.name
                )
                continue
            provider = "geist-host-" + path.stem
            yield (
                provider,
                {
                    "id": record["model"],
                    "provider": provider,
                    "name": record["model"]
                    + " · "
                    + ("Tailscale · " if identity is not None else "")
                    + record["base"].removeprefix("https://"),
                    "context_window": None,
                    "max_output_tokens": None,
                    "supports_vision": False,
                    "supports_function_calling": record["tools"],
                    "supports_streaming": True,
                    "recommended": False,
                    "family": None,
                },
            )
