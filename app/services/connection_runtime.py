"""Own explicitly activated workers for the current app lifetime. Never auto-connect."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import asdict

from app.models.database.connections import ChannelPair, EventSource
from app.models.database.database import SessionLocal
from app.services.connections.base import ConnectionRequestError, messaging_allowed
from app.services.connections.channel import Channel
from app.services.connections.events import available_routines, revoke_source, source_status
from app.services.connections.inbound import Inbound
from app.services.connections.listener import EventListener
from app.services.connections.messaging import Messaging, _pair, destination, recent_digests
from app.services.connections.telegram import Telegram


class ConnectionRuntime:
    def __init__(self, wake: Callable[[], None], channel: Channel | None = None) -> None:
        self.messaging = Messaging(channel or Telegram())
        self._wake = wake
        self._listeners: dict[int, EventListener] = {}
        self._inbound: dict[int, Inbound] = {}
        self._control = threading.RLock()
        self._closed = True

    def start(self) -> None:
        with self._control:
            self._closed = False

    def shutdown(self) -> None:
        with self._control:
            self._closed = True
            workers = list(self._inbound.values())
            for incoming in workers:
                incoming.stop.set()
            self._inbound.clear()
            listeners = list(self._listeners.values())
            self._listeners.clear()
        for listener in listeners:
            listener.stop()
        for incoming in workers:
            incoming.worker.join(timeout=1)

    def _ready(self) -> None:
        if self._closed:
            raise ConnectionRequestError("Connections are shutting down.", 503)

    def start_inbound(self, owner: int, pair_id: str) -> None:
        with self.messaging.operations(owner).state, self._control, SessionLocal() as db:
            self._ready()
            _pair(db, owner, pair_id)
            previous = self._inbound.get(owner)
            if previous and previous.worker.is_alive():
                raise ConnectionRequestError("Wait for the previous message check to finish.")
            incoming = Inbound(self.messaging, owner, pair_id)
            self._inbound[owner] = incoming
            incoming.worker.start()

    def stop_inbound(self, owner: int) -> None:
        with self._control:
            incoming = self._inbound.get(owner)
            if incoming:
                incoming.stop.set()

    def disconnect(self, owner: int) -> None:
        # Exclude start_inbound for this profile without blocking the device
        # controller on a credential store or an in-flight provider request.
        with self.messaging.operations(owner).state:
            with self._control:
                self.stop_inbound(owner)
                self._inbound.pop(owner, None)
            self.messaging.disconnect(owner)

    def start_listener(self, owner: int) -> None:
        with self._control, SessionLocal() as db:
            self._ready()
            if not any(item["active"] for item in source_status(db, owner)):
                raise ConnectionRequestError("Connect an approved routine first.")
            current = self._listeners.get(owner)
            if current and current.worker.is_alive():
                return
            try:
                listener = EventListener(owner, self._wake)
                listener.start()
            except OSError:
                raise ConnectionRequestError("Could not open a local listener.", 503) from None
            self._listeners[owner] = listener

    def stop_listener(self, owner: int) -> None:
        with self._control:
            listener = self._listeners.pop(owner, None)
            if listener:
                listener.stop()

    def revoke(self, owner: int, source_id: str) -> None:
        with self._control:
            try:
                revoke_source(owner, source_id)
            finally:
                with SessionLocal() as db:
                    if not any(item["active"] for item in source_status(db, owner)):
                        self.stop_listener(owner)

    def counts(self, owners: tuple[int, ...]) -> dict[str, int]:
        with self._control, SessionLocal() as db:
            return {
                "paired": db.query(ChannelPair)
                .filter(ChannelPair.user_id.in_(owners), ChannelPair.paired_at.is_not(None))
                .count(),
                "inbound": sum(
                    owner in owners and not worker.stop.is_set() and worker.worker.is_alive()
                    for owner, worker in self._inbound.items()
                ),
                "listening": sum(
                    owner in owners and listener.worker.is_alive()
                    for owner, listener in self._listeners.items()
                ),
            }

    def status(self, owner: int, *, details: bool = False) -> dict:
        with self._control, SessionLocal() as db:
            pair = db.query(ChannelPair).filter_by(user_id=owner).first()
            incoming = self._inbound.get(owner)
            listener = self._listeners.get(owner)
            listening = bool(listener and listener.worker.is_alive())
            allowed = messaging_allowed(db, owner)
            paired = bool(pair and pair.paired_at)
            if incoming and (not allowed or not paired):
                incoming.stop.set()
            status = {
                "version": 1,
                "paired": paired,
                "inbound": bool(
                    incoming and not incoming.stop.is_set() and incoming.worker.is_alive()
                ),
                "listening": listening,
                "sources": db.query(EventSource).filter_by(user_id=owner).count(),
            }
            if not details:
                return status
            return {
                **status,
                "messaging_allowed": allowed,
                "error": incoming.error if incoming and not incoming.stop.is_set() else None,
                "pair": {
                    "id": pair.pair_id,
                    "bot": pair.name,
                    "destination": asdict(destination(pair)) if pair.destination else None,
                    "expires_at": pair.expires_at,
                    "chat_id": pair.chat_id,
                }
                if pair
                else None,
                "digests": recent_digests(db, owner) if paired and allowed else [],
                "port": listener.server_port if listener and listening else None,
                "routines": available_routines(db, owner),
                "events": source_status(db, owner),
            }
