"""A short-lived loopback HTTP surface, independent of the desktop API and its auth."""

from __future__ import annotations

import re
import socket
import threading
from collections.abc import Callable
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, HTTPServer

from app.services.connections.base import ConnectionRequestError
from app.services.connections.events import MAX_BYTES, accept_event


class _Handler(BaseHTTPRequestHandler):
    server: EventListener

    def log_message(self, format, *args):
        # Never let the sender write event IDs, signatures or bodies to logs.
        pass

    def _one(self, key: str) -> str:
        values = self.headers.get_all(key) or []
        if len(values) != 1:
            raise ConnectionRequestError("Expected a single header.", 400)
        return values[0]

    def _accept(self) -> None:
        match = re.fullmatch(r"/events/([0-9a-f]{32})", self.path)
        if not match:
            raise ConnectionRequestError("Unknown path.", 404)
        if "Transfer-Encoding" in self.headers or "Content-Encoding" in self.headers:
            raise ConnectionRequestError("Unsupported transfer.", 400)
        length = self._one("Content-Length")
        if not re.fullmatch(r"[0-9]{1,5}", length) or not int(length):
            raise ConnectionRequestError("Invalid size.", 413)
        # Read at most one extra byte. Closing with unread request data can
        # turn even an ordinary content-type rejection into a reset on Windows.
        body = self.rfile.read(min(int(length), MAX_BYTES + 1))
        if int(length) > MAX_BYTES:
            raise ConnectionRequestError("Invalid size.", 413)
        if self._one("Content-Type").split(";")[0].strip().lower() != "application/json":
            raise ConnectionRequestError("Expected JSON.", 415)
        stamp = self._one("X-Geist-Timestamp")
        signature = self._one("X-Geist-Signature")
        if len(body) != int(length) or self.server.stopped.is_set():
            raise ConnectionRequestError("Incomplete request.", 400)
        accept_event(
            self.server.owner, match[1], body, stamp, signature, stopped=self.server.stopped
        )
        self.server.wake()

    def do_POST(self):  # noqa: N802 - required by BaseHTTPRequestHandler
        try:
            self._accept()
            status = 202
        except ConnectionRequestError as error:
            status = error.status
        except Exception:
            status = 503
        self.close_connection = True
        self.send_response_only(status)
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()


class EventListener(HTTPServer):
    """One loopback socket per opted-in profile. Serialize and bound requests."""

    allow_reuse_address = False
    request_queue_size = 8

    def __init__(self, owner: int, wake: Callable[[], None]) -> None:
        self.owner, self.wake = owner, wake
        self.stopped = threading.Event()
        self._sockets = threading.Lock()
        self._active: socket.socket | None = None
        self.worker = threading.Thread(target=self._serve, daemon=True, name="geist-events")
        super().__init__(("127.0.0.1", 0), _Handler)
        # Bound both handle_request's poll and accept under the socket lock.
        self.socket.settimeout(0.2)

    def _serve(self) -> None:
        with self:
            while not self.stopped.is_set():
                try:
                    self.handle_request()
                except (OSError, ValueError):
                    # A concurrent stop can close the socket during selection.
                    if not self.stopped.is_set():
                        raise

    def start(self) -> None:
        self.worker.start()

    def stop(self) -> None:
        self.stopped.set()
        # A handler may still be waiting on the database or a credential unlock.
        # Release the port and interrupt its peer without waiting for that work.
        with self._sockets:
            self.server_close()
            if request := self._active:
                self._expire(request)
                request.close()
        if self.worker.is_alive() and self.worker is not threading.current_thread():
            self.worker.join(timeout=0.3)

    @staticmethod
    def _expire(request: socket.socket) -> None:
        with suppress(OSError):
            request.shutdown(socket.SHUT_RDWR)

    def process_request(self, request, client_address) -> None:
        if self.stopped.is_set():
            self.shutdown_request(request)
            return
        # Bound total time even for senders which trickle one byte per timeout.
        deadline = threading.Timer(3.0, self._expire, (request,))
        deadline.start()
        try:
            super().process_request(request, client_address)
        finally:
            deadline.cancel()

    def get_request(self):
        with self._sockets:
            if self.stopped.is_set():
                raise OSError("The event listener has stopped.")
            conn, addr = super().get_request()
            conn.settimeout(2.0)
            self._active = conn
            return conn, addr

    def close_request(self, request: socket.socket | tuple[bytes, socket.socket]) -> None:
        with self._sockets:
            super().close_request(request)
            if self._active is request:
                self._active = None

    def handle_error(self, request, client_address):
        # A malformed or disconnected sender cannot break the listener.
        pass
