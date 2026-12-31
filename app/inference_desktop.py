"""Switch the native loopback listener between Geist and a local host console."""

import asyncio
import json
import socket
import sys
import threading
from contextlib import asynccontextmanager, suppress
from typing import Any

import psutil
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse

from app.inference_client import Target, address, router
from app.inference_tailscale import TailnetError, network
from app.loopback_security import install_loopback_security


class Start(Target):
    model: str


def interfaces():
    return sorted(
        {
            item.address
            for items in psutil.net_if_addrs().values()
            for item in items
            if item.family == socket.AF_INET and item.address != "0.0.0.0"
        }
    )


@router.get("/status")
def normal_status(request: Request):
    return {"state": "normal", "error": getattr(request.app.state, "inference_error", None)}


@router.get("/interfaces")
def get_interfaces():
    return interfaces()


@router.post("/start", status_code=202)
async def start_host(spec: Start, request: Request):
    from app.main import run_controls
    from app.services.local_models import get_local_model_manager

    transition = getattr(request.app.state, "start_host", None)
    if transition is None:
        raise HTTPException(409, "Start Geist with the native loopback launcher to host a model")
    if run_controls.active():
        raise HTTPException(409, "Finish or cancel the active chat turn first")
    if spec.host not in interfaces():
        raise HTTPException(400, "Select a local interface")
    if spec.tailscale:
        try:
            if (await asyncio.to_thread(network)).local.host != spec.host:
                raise TailnetError("Refresh and select the current Tailscale address.")
        except TailnetError as error:
            raise HTTPException(503, str(error)) from None
    address(spec)
    try:
        status = await asyncio.to_thread(get_local_model_manager().status, spec.model)
    except KeyError:
        raise HTTPException(404, "Unknown model artifact") from None
    if status["status"] != "installed":
        raise HTTPException(409, "Select an installed model")
    from app.services.user_settings_service import UserSettingsService

    settings = UserSettingsService.get_default_workspace_settings()
    hardware = ["--llama-backend", settings.llama_backend or "auto"]
    for device_id in settings.llama_gpu_device_ids:
        hardware.extend(["--llama-device", device_id])
    if settings.llama_allow_system_ram:
        hardware.append("--allow-system-ram")
    transition(spec, hardware)
    return {"status": "starting"}


class DesktopModes:
    def __init__(self, app, listener, config, managed, *, drain_timeout: float = 5.0):
        self.app = app
        self.listener = listener
        self.config = config
        self.managed = managed
        self.drain_timeout = drain_timeout
        self.current: Any = app
        self.normal_lifespan: Any = None
        self.transition: asyncio.Task[None] | None = None
        self.connections: set[tuple[asyncio.Task[Any], str]] = set()
        self.stop_host = asyncio.Event()
        self.closing = False
        self.ack = threading.Event()
        self.error: str | None = None

    def start(self, spec, hardware):
        if self.transition is not None:
            raise HTTPException(409, "Mode transition already in progress")
        self.error = None
        self.app.state.inference_error = None
        self.stop_host.clear()
        self.transition = asyncio.create_task(self.switch(spec, hardware))

    async def switch(self, spec, hardware):
        self.current = None
        try:
            # Stop accepting normal requests, drain HTTP handlers briefly, and cancel
            # any remaining long-lived sockets or streams before stopping normal lifespan.
            pending = list(self.connections)
            for task, kind in pending:
                if kind == "websocket":
                    task.cancel()
            if pending:
                tasks = [task for task, _ in pending]
                done, remaining = await asyncio.wait(tasks, timeout=self.drain_timeout)
                for task in remaining:
                    task.cancel()
                if remaining:
                    done_after, still_remaining = await asyncio.wait(
                        remaining, timeout=self.drain_timeout
                    )
                    done |= done_after
                else:
                    still_remaining = set()
                for task in done:
                    if not task.cancelled():
                        with suppress(Exception):
                            task.exception()
                if still_remaining:
                    raise RuntimeError("Timed out waiting for active connections to close")
            if self.normal_lifespan is None:
                raise RuntimeError("Normal lifespan was not active")
            await self.normal_lifespan.__aexit__(None, None, None)
            self.normal_lifespan = None
            from app.main import _clear_local_agent_cache, _phase_out_agent_safely

            for agent in _clear_local_agent_cache():
                await asyncio.to_thread(_phase_out_agent_safely, agent)
            if self.managed:
                self.ack.clear()
                print('{"event":"geist.inference.suspend-sync"}', flush=True)
                if not await asyncio.to_thread(self.ack.wait, 10):
                    raise RuntimeError("Desktop did not confirm sync suspension")
            if not self.closing:
                await self.host(spec, hardware)
        except Exception as error:
            self.error = str(error)
        finally:
            self.current = None
            if not self.closing:
                await self.open_normal()
            self.app.state.inference_error = self.error
            if self.managed:
                print('{"event":"geist.inference.resume-sync"}', flush=True)
            self.transition = None

    async def open_normal(self):
        self.normal_lifespan = self.app.router.lifespan_context(self.app)
        await self.normal_lifespan.__aenter__()
        self.current = self.app

    async def dispatch(self, scope, receive, send):
        current = self.current
        if current is None:
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1012})
            else:
                from starlette.responses import JSONResponse

                await JSONResponse({"state": "switching"}, status_code=503)(scope, receive, send)
            return
        task = asyncio.current_task()
        entry = (task, scope["type"]) if task is not None else None
        if entry is not None:
            self.connections.add(entry)
        try:
            await current(scope, receive, send)
        finally:
            if entry is not None:
                self.connections.discard(entry)

    async def run(self, announce):
        self.app.state.start_host = self.start

        @asynccontextmanager
        async def lifespan(app):
            await self.open_normal()
            try:
                yield
            finally:
                self.closing = True
                self.stop_host.set()
                self.ack.set()
                if self.transition:
                    await self.transition
                if self.normal_lifespan:
                    await self.normal_lifespan.__aexit__(None, None, None)

        shell = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
        shell.mount("/", self.dispatch)
        self.config.app = shell
        server = uvicorn.Server(self.config)
        if self.managed:

            def watch_input():
                try:
                    for line in sys.stdin.buffer:
                        if line.strip() == b"geist.sync.suspended":
                            self.ack.set()
                finally:
                    server.should_exit = True

            threading.Thread(target=watch_input, daemon=True).start()
        from app.cli import _serve_until_exit

        return await _serve_until_exit(server, self.listener, announce)

    async def host(self, target, hardware):
        from app.security.operator import ConfiguredTokenAuthenticator

        app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
        install_loopback_security(app)
        args = [sys.executable]
        if not getattr(sys, "frozen", False):
            args.extend(["-m", "app.cli"])
        args.extend(
            [
                "inference-server",
                "--host",
                target.host,
                "--port",
                str(target.port),
                "--model",
                target.model,
            ]
        )
        if target.tailscale:
            args.append("--tailscale")
        args.extend(hardware)
        child = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        commands, events = child.stdin, child.stdout
        assert commands is not None and events is not None
        status = {
            "model": target.model,
            "host": target.host,
            "port": target.port,
            "state": "loading",
            "tailscale": target.tailscale,
        }

        @app.middleware("http")
        async def token(request, call_next):
            if request.url.path not in ("/health", "/health/live", "/health/ready"):
                try:
                    ConfiguredTokenAuthenticator().authenticate(request, is_loopback=True)
                except HTTPException as error:
                    from fastapi.responses import JSONResponse

                    return JSONResponse({"detail": error.detail}, status_code=error.status_code)
            return await call_next(request)

        @app.get("/health")
        @app.get("/health/live")
        @app.get("/health/ready")
        async def health():
            return {"status": "ready"}

        @app.get("/api/v1/inference-hosts/status")
        async def inventory():
            return status

        @app.post("/api/v1/inference-hosts/control/{action}/{code}")
        async def control(action: str, code: str):
            import re

            if action not in ("approve", "revoke") or not re.fullmatch("[a-f0-9]{12}", code):
                raise HTTPException(400, "Invalid command")
            if self.stop_host.is_set() or child.returncode is not None:
                raise HTTPException(409, "Inference host is no longer running")
            try:
                commands.write(f"{action} {code}\nstatus\n".encode())
                await commands.drain()
            except (BrokenPipeError, ConnectionResetError, OSError):
                self.stop_host.set()
                raise HTTPException(409, "Inference host is no longer running") from None
            return {"status": "sent"}

        @app.post("/api/v1/inference-hosts/stop")
        async def stop():
            self.stop_host.set()
            return {"status": "stopping"}

        @app.get("/{path:path}", response_class=HTMLResponse)
        async def screen(path: str):
            from app.inference_screen import STATUS_SCREEN

            return STATUS_SCREEN

        async def read_child():
            async for raw in events:
                try:
                    event = json.loads(raw)
                except ValueError:
                    continue
                if event.get("event") == "geist.inference.ready":
                    status.update(event, state="ready")
                elif "paired" in event:
                    status.update(event)
            if not self.stop_host.is_set():
                self.error = (
                    "Tailscale host stopped. Check the connection, model and listening address."
                    if target.tailscale
                    else "Inference process stopped. Check the installed model and listening address."
                )
            self.stop_host.set()

        async def refresh():
            while not self.stop_host.is_set():
                if status["state"] == "ready":
                    try:
                        commands.write(b"status\n")
                        await commands.drain()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        self.stop_host.set()
                        return
                await asyncio.sleep(1)

        reader = asyncio.create_task(read_child())
        poll = asyncio.create_task(refresh())
        try:
            self.current = app
            await self.stop_host.wait()
        finally:
            self.current = None
            poll.cancel()
            with suppress(asyncio.CancelledError, OSError):
                await poll
            commands.close()
            try:
                await asyncio.wait_for(child.wait(), 5)
            except TimeoutError:
                # A native model may still be loading before its stdin control loop starts.
                # llama.cpp runs in its own process group on Linux.
                with suppress(psutil.NoSuchProcess):
                    descendants = psutil.Process(child.pid).children(recursive=True)
                    for descendant in reversed(descendants):
                        with suppress(psutil.NoSuchProcess):
                            descendant.kill()
                child.kill()
                await child.wait()
            await reader
