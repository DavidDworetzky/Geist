"""Outbound-only lifecycle manager for Geist's P2P mobile relay.

Wired into ``app/main.py`` FastAPI lifespan:
- Disabled by default unless explicitly configured.
- Fails open for local Geist: if Pitchblend Cloud is unconfigured, unreachable,
  or optional ``aiortc`` is not installed, local Geist continues normally.
- Opens zero inbound ports (outbound HTTPS + outbound WebSocket ``/hubs/sync`` +
  WebRTC ICE/DataChannel only).
- Cleanly stops and restarts across PR #433's dedicated LAN inference hosting
  (``DesktopModes.switch()``) lifespan transitions.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.runtime_config import default_data_dir
from app.services.relay.audit import RelayAuditLog
from app.services.relay.bridge import RelayBridge, RelayRuntimeHooks, build_default_runtime_hooks
from app.services.relay.crypto import (
    P256DeviceIdentity,
    PeerAuthenticationError,
    VerifiedMembershipSnapshot,
    normalize_uuid,
)
from app.services.relay.signaling import (
    DATA_CHANNEL_LABEL,
    SESSION_PURPOSE,
    HttpRequester,
    IceServerConfig,
    PitchblendMeshClient,
    PitchblendSignalingClient,
    PitchblendSyncConfig,
    SignalingError,
    WebSocketFactory,
)
from app.services.relay.transport import (
    PeerTransport,
    WebRTCDataChannelTransport,
    WebRTCUnavailableError,
)


logger = logging.getLogger(__name__)

TransportFactory = Callable[[str, Sequence[IceServerConfig]], PeerTransport]


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class RelayConfig:
    """Configuration controlling Geist's optional outbound P2P mobile relay."""

    enabled: bool = False
    cloud_base_url: str = ""
    license_id: str = ""
    account_access_token: str | None = None
    node_id: str | None = None
    device_label: str = "Geist Node"
    data_dir: Path | None = None
    purpose: str = SESSION_PURPOSE
    datachannel_label: str = DATA_CHANNEL_LABEL
    initial_backoff_seconds: float = 1.0
    max_backoff_seconds: float = 300.0

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> RelayConfig:
        """Load relay configuration from environment variables (disabled by default)."""
        env = os.environ if environ is None else environ
        raw_data_dir = (env.get("GEIST_RELAY_DATA_DIR") or "").strip()
        return cls(
            enabled=_truthy(env.get("GEIST_RELAY_ENABLED")),
            cloud_base_url=(env.get("GEIST_RELAY_PITCHBLEND_URL") or "").strip(),
            license_id=(env.get("GEIST_RELAY_LICENSE_ID") or "").strip(),
            account_access_token=(env.get("GEIST_RELAY_ACCOUNT_TOKEN") or "").strip() or None,
            node_id=(env.get("GEIST_RELAY_NODE_ID") or "").strip() or None,
            device_label=(env.get("GEIST_RELAY_DEVICE_LABEL") or "Geist Node").strip()
            or "Geist Node",
            data_dir=Path(raw_data_dir).expanduser().resolve() if raw_data_dir else None,
        )

    def is_configured(self) -> bool:
        """Return True only when explicitly enabled with Pitchblend Cloud URL and license ID."""
        return bool(self.enabled and self.cloud_base_url and self.license_id)


def _default_transport_factory(
    label: str,
    ice_servers: Sequence[IceServerConfig],
) -> PeerTransport:
    return WebRTCDataChannelTransport(label=label, ice_servers=ice_servers)


class RelayManager:
    """Manages outbound Pitchblend signaling and P2P DataChannel sessions for Geist."""

    def __init__(
        self,
        config: RelayConfig,
        *,
        identity: P256DeviceIdentity | None = None,
        hooks: RelayRuntimeHooks | None = None,
        audit_log: RelayAuditLog | None = None,
        http_requester: HttpRequester | None = None,
        websocket_factory: WebSocketFactory | None = None,
        transport_factory: TransportFactory | None = None,
        initial_membership: VerifiedMembershipSnapshot | None = None,
    ) -> None:
        self.config = config
        self._provided_identity = identity
        self._hooks = hooks
        self._audit = audit_log
        self._http_requester = http_requester
        self._websocket_factory = websocket_factory
        self._transport_factory = transport_factory or _default_transport_factory
        self._initial_membership = initial_membership

        self._identity: P256DeviceIdentity | None = None
        self._mesh_client: PitchblendMeshClient | None = None
        self._signaling: PitchblendSignalingClient | None = None
        self._bridge: RelayBridge | None = None
        self._ice_servers: tuple[IceServerConfig, ...] = ()
        self._runner_task: asyncio.Task[None] | None = None
        self._session_tasks: dict[str, asyncio.Task[None]] = {}
        self._pending_transports: dict[str, PeerTransport] = {}
        self._stop_event: asyncio.Event | None = None
        self._state: str = "stopped"
        self._last_error: str | None = None

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> RelayManager:
        """Create a ``RelayManager`` from environment configuration."""
        return cls(RelayConfig.from_env(environ=environ))

    @property
    def state(self) -> str:
        return self._state

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def bridge(self) -> RelayBridge | None:
        return self._bridge

    def status(self) -> dict[str, Any]:
        """Return non-sensitive runtime status for health/diagnostics."""
        return {
            "enabled": self.config.enabled,
            "configured": self.config.is_configured(),
            "state": self._state,
            "last_error": self._last_error,
            "active_sessions": len(self._session_tasks),
            "purpose": self.config.purpose,
            "datachannel_label": self.config.datachannel_label,
        }

    async def start(self) -> None:
        """Start the outbound relay loop when configured; never fails local Geist startup."""
        if self._runner_task is not None and not self._runner_task.done():
            return
        if not self.config.enabled:
            self._state = "disabled"
            self._last_error = None
            return
        if not self.config.is_configured():
            self._state = "unconfigured"
            self._last_error = "Missing GEIST_RELAY_PITCHBLEND_URL or GEIST_RELAY_LICENSE_ID"
            logger.info("Geist mobile relay enabled but unconfigured; running local-only")
            return

        self._stop_event = asyncio.Event()
        self._last_error = None
        self._state = "starting"
        self._runner_task = asyncio.create_task(self._run_loop())

    async def stop(self) -> None:
        """Stop signaling, close active P2P sessions, and reset cleanly for future restarts."""
        if self._stop_event is not None:
            self._stop_event.set()
        runner = self._runner_task
        self._runner_task = None
        if runner is not None and not runner.done():
            runner.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await runner
        await self._teardown_active_resources()
        self._state = "stopped"

    async def _teardown_active_resources(self) -> None:
        signaling = self._signaling
        self._signaling = None
        if signaling is not None:
            await signaling.close()

        for task in list(self._session_tasks.values()):
            if not task.done():
                task.cancel()
        for task in list(self._session_tasks.values()):
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._session_tasks.clear()

        for transport in list(self._pending_transports.values()):
            await transport.close()
        self._pending_transports.clear()

        if self._bridge is not None:
            await self._bridge.close_all_sessions()

    def _ensure_identity_and_audit(self) -> tuple[P256DeviceIdentity, RelayAuditLog]:
        relay_dir = (self.config.data_dir or default_data_dir()) / "relay"
        if self._identity is None:
            self._identity = self._provided_identity or P256DeviceIdentity.load_or_create(
                relay_dir,
                device_tier="hardware",
            )
        if self._audit is None:
            audit_dir = self.config.data_dir or default_data_dir()
            self._audit = RelayAuditLog(path=audit_dir / "relay-audit.log")
        return self._identity, self._audit

    async def _connect_once(self) -> None:
        identity, audit = self._ensure_identity_and_audit()
        sync_config = PitchblendSyncConfig(
            cloud_base_url=self.config.cloud_base_url,
            license_id=normalize_uuid(self.config.license_id),
            account_access_token=self.config.account_access_token,
            device_label=self.config.device_label,
            purpose=self.config.purpose,
            datachannel_label=self.config.datachannel_label,
        )
        mesh_client = PitchblendMeshClient(
            sync_config,
            identity,
            http_requester=self._http_requester,
        )
        self._mesh_client = mesh_client

        if self._initial_membership is not None:
            membership = self._initial_membership
        else:
            membership = await mesh_client.fetch_verified_membership()

        hooks = self._hooks or build_default_runtime_hooks()
        if self._bridge is None:
            self._bridge = RelayBridge(
                node_identity=identity,
                membership=membership,
                hooks=hooks,
                audit_log=audit,
                node_id=self.config.node_id,
            )
        else:
            self._bridge.update_membership(membership)

        authorization = await mesh_client.issue_hub_authorization()
        self._ice_servers = authorization.ice_servers
        signaling = PitchblendSignalingClient(
            identity=identity,
            license_id=sync_config.license_id,
            membership=membership,
            websocket_factory=self._websocket_factory,
            purpose=self.config.purpose,
        )
        signaling.register_event_handler(self._on_signaling_event)
        await signaling.connect(authorization)
        self._signaling = signaling
        self._state = "connected"
        self._last_error = None
        audit.record(
            "connect",
            outcome="connected",
            device_id=mesh_client.activation_id,
        )

        # Wait until either stop is requested or SignalR disconnects without busy-polling.
        stop_event = self._stop_event
        if stop_event is None or stop_event.is_set() or not signaling.is_connected:
            return
        stop_task = asyncio.create_task(stop_event.wait())
        disc_task = asyncio.create_task(signaling.wait_disconnected())
        try:
            _, pending = await asyncio.wait(
                {stop_task, disc_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for waiter in pending:
                waiter.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await waiter
        finally:
            for waiter in (stop_task, disc_task):
                if not waiter.done():
                    waiter.cancel()

    async def _run_loop(self) -> None:
        backoff = self.config.initial_backoff_seconds
        stop_event = self._stop_event
        if stop_event is None:
            return
        while not stop_event.is_set():
            try:
                await self._connect_once()
                backoff = self.config.initial_backoff_seconds
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self._state = "degraded"
                self._last_error = str(error)
                logger.warning(
                    "Pitchblend P2P relay unavailable (%s); local Geist remains unaffected",
                    type(error).__name__,
                )
            finally:
                await self._teardown_active_resources()

            if stop_event.is_set():
                break
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=backoff)
            except TimeoutError:
                backoff = min(self.config.max_backoff_seconds, backoff * 2.0)

    async def _on_signaling_event(self, target: str, arguments: list[Any]) -> None:
        if not arguments or not isinstance(arguments[0], Mapping):
            return
        payload = arguments[0]
        signaling = self._signaling
        bridge = self._bridge
        if signaling is None or bridge is None:
            return

        if target == "PeerSessionRequested":
            purpose = payload.get("purpose")
            if purpose is not None and purpose != self.config.purpose:
                return
            requester_id = str(payload.get("requesterActivationId", ""))
            invitation_code = str(payload.get("invitationCode", ""))
            if not requester_id or not invitation_code:
                return
            if not bridge.membership.is_active(requester_id):
                bridge.audit.record(
                    "auth",
                    outcome="rejected",
                    device_id=requester_id,
                    reason="unverified_peer_session_request",
                )
                return
            try:
                joined = await signaling.join_invitation(invitation_code)
                session_id = str(joined.get("sessionId", ""))
                if not session_id:
                    return
                transport = self._transport_factory(
                    self.config.datachannel_label,
                    self._ice_servers,
                )
            except (WebRTCUnavailableError, SignalingError, PeerAuthenticationError) as error:
                self._last_error = str(error)
                bridge.audit.record(
                    "error",
                    outcome="rejected",
                    device_id=requester_id,
                    reason=str(error),
                )
                return

            # Pitchblend SyncHub shares a monotonic sequence per (sessionId, role):
            # the SDP answer uses sequence=1, so outbound ICE candidates start at 2.
            ice_seq = 1

            async def _forward_local_ice(candidate: dict[str, Any]) -> None:
                nonlocal ice_seq
                ice_seq += 1
                await signaling.send_ice_candidate(
                    session_id=session_id,
                    role="answerer",
                    sequence=ice_seq,
                    candidate=str(candidate.get("candidate", "")),
                    sdp_mid=candidate.get("sdpMid"),
                    sdp_mline_index=candidate.get("sdpMLineIndex"),
                    username_fragment=candidate.get("usernameFragment"),
                )

            transport.set_ice_candidate_callback(_forward_local_ice)
            self._pending_transports[session_id] = transport
            task = asyncio.create_task(
                bridge.serve_transport(
                    transport,
                    session_id=session_id,
                    expected_peer_activation_id=requester_id,
                )
            )
            self._session_tasks[session_id] = task

            def _on_session_done(_done: asyncio.Task[None], sid: str = session_id) -> None:
                self._cleanup_session(sid)

            task.add_done_callback(_on_session_done)
            return

        if target == "OfferReceived":
            session_id = str(payload.get("sessionId", ""))
            sdp = str(payload.get("sdp", ""))
            pending_transport = self._pending_transports.get(session_id)
            if pending_transport is None or not sdp:
                return
            answer_sdp = await pending_transport.accept_offer_and_create_answer(sdp)
            await signaling.send_answer(session_id=session_id, sequence=1, sdp=answer_sdp)
            return

        if target == "IceCandidateReceived":
            session_id = str(payload.get("sessionId", ""))
            ice_transport = self._pending_transports.get(session_id)
            if ice_transport is None:
                return
            await ice_transport.add_ice_candidate(
                {
                    "candidate": payload.get("candidate", ""),
                    "sdpMid": payload.get("sdpMid"),
                    "sdpMLineIndex": payload.get("sdpMLineIndex"),
                    "usernameFragment": payload.get("usernameFragment"),
                }
            )
            return

        if target in {"SessionLeft", "SessionCompleted"}:
            session_id = str(payload.get("sessionId", ""))
            closed_transport = self._pending_transports.pop(session_id, None)
            if closed_transport is not None:
                await closed_transport.close()

    def _cleanup_session(self, session_id: str) -> None:
        self._session_tasks.pop(session_id, None)
        self._pending_transports.pop(session_id, None)
