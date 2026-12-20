"""Console lifecycle for a dedicated inference host."""

import asyncio
import errno
import ipaddress
import json
import sys
import threading
import time

import uvicorn
from starlette.responses import Response
from zeroconf import Error as DiscoveryError

from app.cli import _bind_socket, _serve_until_exit
from app.inference_host import InferenceModel, create_inference_app
from app.inference_pairing import (
    Pairings,
    add_pairing,
    advertise,
    ensure_identity,
    ensure_private_dir,
)
from app.inference_tailscale import Tailnet, TailnetError, TailnetLookupError, network
from app.runtime_config import default_data_dir


class TailnetAccess:
    """Gate every HTTP request using the socket peer, including keep-alive requests."""

    REFRESH_SECONDS = 2
    EXPIRE_SECONDS = 10

    def __init__(self, app, net: Tailnet):
        self.app = app
        self.net = net
        self.expires = time.monotonic() + self.EXPIRE_SECONDS
        self.lost = False

    async def __call__(self, scope, receive, send):
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] == "http":
            client = scope.get("client")
            if (
                not client
                or time.monotonic() >= self.expires
                or not any(peer.host == client[0] for peer in self.net.peers)
            ):
                await Response(status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)

    async def monitor(self, server):
        try:
            while not server.should_exit:
                try:
                    current = await asyncio.to_thread(network)
                except TailnetLookupError:
                    self.expires = 0
                    if server.should_exit:
                        return
                    current = await asyncio.to_thread(network)
                if (current.local.id, current.local.host) != (
                    self.net.local.id,
                    self.net.local.host,
                ):
                    raise TailnetError("Tailscale device changed")
                self.net = current
                self.expires = time.monotonic() + self.EXPIRE_SECONDS
                await asyncio.sleep(self.REFRESH_SECONDS)
        except Exception as error:
            if server.should_exit:
                return
            self.lost = True
            self.expires = 0
            server.should_exit = True
            reason = (
                "disconnected or changed" if isinstance(error, TailnetError) else "monitor failed"
            )
            print(f"Tailscale {reason}. Restart hosting.", flush=True)


def run_host(args) -> int:
    address = ipaddress.ip_address(args.host)
    if address.is_unspecified or address.is_multicast or address.is_link_local:
        raise ValueError("Choose a specific LAN or loopback interface address")
    directory = default_data_dir() / "inference-host"
    ensure_private_dir(directory)
    with (directory / "host.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            raise ValueError("This profile is already hosting inference") from None
        return serve(args, address, directory)


def serve(args, address, directory) -> int:
    net = network() if getattr(args, "tailscale", False) else None
    if net and net.local.host != str(address):
        raise TailnetError("Use the local Tailscale IPv4 address from tailscale ip -4.")
    identity, fingerprint = ensure_identity(directory)
    pairings = Pairings(directory)
    with _bind_socket(str(address), args.port) as listener:
        port = listener.getsockname()[1]
        model = InferenceModel(
            args.model,
            {
                "llama_backend": args.llama_backend,
                "llama_gpu_device_ids": args.llama_device,
                "llama_allow_system_ram": args.allow_system_ram,
            },
        )
        discovery = None
        try:
            app = create_inference_app(model, pairings.authorized)
            add_pairing(app, pairings)
            access = TailnetAccess(app, net) if net else None
            server = uvicorn.Server(
                uvicorn.Config(
                    access or app,
                    ssl_certfile=str(identity),
                    ssl_keyfile=str(identity),
                    access_log=False,
                    proxy_headers=False,
                    log_level="critical",
                    timeout_graceful_shutdown=2,
                )
            )

            def controls():
                for line in sys.stdin:
                    parts = line.strip().split()
                    if parts == ["stop"]:
                        break
                    try:
                        if parts == ["status"]:
                            print(
                                json.dumps(
                                    dict(pairings.inventory(), active=app.state.generating())
                                ),
                                flush=True,
                            )
                        elif len(parts) == 2 and parts[0] in ("approve", "revoke"):
                            ok = pairings.decide(*parts)
                            print(
                                "Accepted" if ok else "Unknown or expired client code", flush=True
                            )
                    except Exception as error:
                        print(json.dumps({"error": str(error)}), flush=True)
                server.should_exit = True

            def ready():
                nonlocal discovery
                if not net and not address.is_loopback:
                    try:
                        discovery = advertise(str(address), port, fingerprint)
                    except (OSError, DiscoveryError):
                        print("LAN discovery unavailable; use the listening address.", flush=True)
                print(
                    json.dumps(
                        {
                            "event": "geist.inference.ready",
                            "host": str(address),
                            "port": port,
                            "model": model.model_id,
                            "fingerprint": fingerprint,
                            **({"device": net.local.name, "tailscale": True} if net else {}),
                        }
                    ),
                    flush=True,
                )
                print("Commands: status, approve CLIENT_CODE, revoke CLIENT_CODE, stop", flush=True)
                threading.Thread(target=controls, daemon=True).start()

            async def run():
                monitor = asyncio.create_task(access.monitor(server)) if access else None
                try:
                    return await _serve_until_exit(server, listener, ready)
                finally:
                    if monitor:
                        monitor.cancel()
                        await asyncio.gather(monitor, return_exceptions=True)

            started = asyncio.run(run())
            return 0 if started and not (access and access.lost) else 1
        finally:
            if discovery is not None:
                discovery.close()
            model.close()
