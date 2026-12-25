"""Pluggable peer-to-peer transport abstraction for Geist mobile relay.

Provides:
- ``PeerTransport``: minimal async binary-message DataChannel contract.
- ``WebRTCDataChannelTransport``: real WebRTC DataChannel (``geist-remote/v1``)
  adapter backed by optional ``aiortc``; imports never fail when ``aiortc`` is
  absent, and instantiation fails closed with ``WebRTCUnavailableError``.
- ``LoopbackPeerTransport`` + ``LoopbackTransportHub``: deterministic in-process
  paired transport simulating SDP offer/answer, ICE candidate exchange, strict
  DataChannel label validation, and optional wire-level tampering hooks for
  end-to-end red-team tests.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib.util
import logging
import secrets
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from app.services.relay.signaling import DATA_CHANNEL_LABEL, IceServerConfig, default_ice_servers


logger = logging.getLogger(__name__)

MAX_FRAME_BYTES = 256 * 1024
MAX_QUEUE_DEPTH = 256

IceCandidateCallback = Callable[[dict[str, Any]], Awaitable[None]]
WireInterceptor = Callable[[bytes], list[bytes]]


class TransportError(RuntimeError):
    """Base error for peer transport failures."""


class TransportClosedError(TransportError):
    """Raised when sending or receiving on a closed peer transport."""


class WebRTCUnavailableError(TransportError):
    """Raised when ``WebRTCDataChannelTransport`` is requested without ``aiortc``."""


def is_aiortc_available() -> bool:
    """Return True if optional ``aiortc`` WebRTC runtime is importable."""
    return importlib.util.find_spec("aiortc") is not None


class PeerTransport(ABC):
    """Abstract binary DataChannel transport between a Geist node and remote peer."""

    def __init__(
        self,
        *,
        label: str = DATA_CHANNEL_LABEL,
        ice_servers: Sequence[IceServerConfig] | None = None,
    ) -> None:
        if label != DATA_CHANNEL_LABEL:
            raise TransportError(f"Unsupported DataChannel label: {label!r}")
        self.label = label
        self.ice_servers = tuple(ice_servers) if ice_servers else default_ice_servers()
        self._on_ice_candidate: IceCandidateCallback | None = None

    def set_ice_candidate_callback(self, callback: IceCandidateCallback | None) -> None:
        """Register an async callback invoked whenever a local ICE candidate is gathered."""
        self._on_ice_candidate = callback

    @property
    @abstractmethod
    def is_open(self) -> bool:
        """Return True when the ordered binary DataChannel is open."""

    @abstractmethod
    async def create_offer(self) -> str:
        """Create the offerer DataChannel and return the local SDP offer."""

    @abstractmethod
    async def accept_offer_and_create_answer(self, sdp: str) -> str:
        """Accept a remote SDP offer and return the local SDP answer."""

    @abstractmethod
    async def accept_answer(self, sdp: str) -> None:
        """Apply a remote SDP answer to complete signaling."""

    @abstractmethod
    async def add_ice_candidate(self, candidate: dict[str, Any]) -> None:
        """Add a trickled remote ICE candidate."""

    @abstractmethod
    async def wait_open(self, timeout: float = 15.0) -> None:
        """Wait until the DataChannel opens or raise ``TransportError``."""

    @abstractmethod
    async def send(self, data: bytes) -> None:
        """Send one framed binary message over the DataChannel."""

    @abstractmethod
    async def recv(self, timeout: float | None = None) -> bytes:
        """Receive the next binary message from the DataChannel."""

    @abstractmethod
    async def close(self) -> None:
        """Close the DataChannel and underlying peer connection."""


def _synthetic_dtls_fingerprint(seed: str) -> str:
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    return ":".join(f"{byte:02X}" for byte in digest)


def _build_loopback_sdp(
    *,
    peer_id: str,
    setup: str,
    ufrag: str,
    pwd: str,
    label: str,
) -> str:
    fingerprint = _synthetic_dtls_fingerprint(f"{peer_id}:{ufrag}")
    return "\r\n".join(
        (
            "v=0",
            f"o=- {int.from_bytes(secrets.token_bytes(6), 'big')} 2 IN IP4 127.0.0.1",
            "s=-",
            "t=0 0",
            "a=group:BUNDLE 0",
            "m=application 9 UDP/DTLS/SCTP webrtc-datachannel",
            "c=IN IP4 0.0.0.0",
            f"a=ice-ufrag:{ufrag}",
            f"a=ice-pwd:{pwd}",
            "a=ice-options:trickle",
            f"a=fingerprint:sha-256 {fingerprint}",
            f"a=setup:{setup}",
            "a=mid:0",
            "a=sctp-port:5000",
            f"a=x-loopback-peer:{peer_id}",
            f"a=x-loopback-label:{label}",
            "",
        )
    )


def _extract_loopback_attr(sdp: str, name: str) -> str | None:
    prefix = f"a={name}:"
    for raw_line in sdp.splitlines():
        line = raw_line.strip()
        if line.startswith(prefix):
            return line[len(prefix) :]
    return None


class LoopbackTransportHub:
    """In-process registry pairing ``LoopbackPeerTransport`` instances during signaling."""

    def __init__(self) -> None:
        self._peers: dict[str, LoopbackPeerTransport] = {}

    def create_transport(
        self,
        *,
        label: str = DATA_CHANNEL_LABEL,
        ice_servers: Sequence[IceServerConfig] | None = None,
        wire_interceptor: WireInterceptor | None = None,
    ) -> LoopbackPeerTransport:
        transport = LoopbackPeerTransport(
            hub=self,
            label=label,
            ice_servers=ice_servers,
            wire_interceptor=wire_interceptor,
        )
        self._peers[transport.peer_id] = transport
        return transport

    def get(self, peer_id: str) -> LoopbackPeerTransport | None:
        return self._peers.get(peer_id)

    def unregister(self, peer_id: str) -> None:
        self._peers.pop(peer_id, None)


class LoopbackPeerTransport(PeerTransport):
    """Deterministic paired in-process ``PeerTransport`` for end-to-end tests."""

    def __init__(
        self,
        *,
        hub: LoopbackTransportHub | None = None,
        label: str = DATA_CHANNEL_LABEL,
        ice_servers: Sequence[IceServerConfig] | None = None,
        wire_interceptor: WireInterceptor | None = None,
    ) -> None:
        super().__init__(label=label, ice_servers=ice_servers)
        self.peer_id = secrets.token_hex(8)
        self._hub = hub
        self._ufrag = secrets.token_hex(4)
        self._pwd = secrets.token_hex(16)
        self._inbox: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=MAX_QUEUE_DEPTH)
        self._remote: LoopbackPeerTransport | None = None
        self._open_event = asyncio.Event()
        self._closed = False
        self._received_ice_candidates: list[dict[str, Any]] = []
        self.wire_interceptor: WireInterceptor | None = wire_interceptor

    @classmethod
    def create_pair(
        cls,
        *,
        label: str = DATA_CHANNEL_LABEL,
        ice_servers: Sequence[IceServerConfig] | None = None,
        initiator_interceptor: WireInterceptor | None = None,
        responder_interceptor: WireInterceptor | None = None,
    ) -> tuple[LoopbackPeerTransport, LoopbackPeerTransport]:
        """Create two already-connected loopback peers ready for DataChannel traffic."""
        hub = LoopbackTransportHub()
        left = hub.create_transport(
            label=label,
            ice_servers=ice_servers,
            wire_interceptor=initiator_interceptor,
        )
        right = hub.create_transport(
            label=label,
            ice_servers=ice_servers,
            wire_interceptor=responder_interceptor,
        )
        left._pair_with(right)
        return left, right

    def _pair_with(self, remote: LoopbackPeerTransport) -> None:
        self._remote = remote
        remote._remote = self
        self._open_event.set()
        remote._open_event.set()

    @property
    def is_open(self) -> bool:
        return (
            self._open_event.is_set()
            and not self._closed
            and self._remote is not None
            and not self._remote._closed
        )

    @property
    def received_ice_candidates(self) -> list[dict[str, Any]]:
        return list(self._received_ice_candidates)

    async def create_offer(self) -> str:
        sdp = _build_loopback_sdp(
            peer_id=self.peer_id,
            setup="actpass",
            ufrag=self._ufrag,
            pwd=self._pwd,
            label=self.label,
        )
        if self._on_ice_candidate is not None:
            cand = (
                f"candidate:1 1 udp 2122260223 127.0.0.1 50000 typ host ufrag {self._ufrag}"
            )
            await self._on_ice_candidate(
                {
                    "candidate": cand,
                    "sdpMid": "0",
                    "sdpMLineIndex": 0,
                    "usernameFragment": self._ufrag,
                }
            )
        return sdp

    async def accept_offer_and_create_answer(self, sdp: str) -> str:
        offer_label = _extract_loopback_attr(sdp, "x-loopback-label")
        if offer_label is not None and offer_label != self.label:
            raise TransportError(f"Mismatched DataChannel label in offer: {offer_label!r}")
        remote_id = _extract_loopback_attr(sdp, "x-loopback-peer")
        if self._hub is not None and remote_id is not None:
            remote = self._hub.get(remote_id)
            if remote is None:
                raise TransportError("Unknown loopback offerer peer")
            self._remote = remote
        answer = _build_loopback_sdp(
            peer_id=self.peer_id,
            setup="active",
            ufrag=self._ufrag,
            pwd=self._pwd,
            label=self.label,
        )
        if self._on_ice_candidate is not None:
            cand = (
                f"candidate:1 1 udp 2122260223 127.0.0.1 50001 typ host ufrag {self._ufrag}"
            )
            await self._on_ice_candidate(
                {
                    "candidate": cand,
                    "sdpMid": "0",
                    "sdpMLineIndex": 0,
                    "usernameFragment": self._ufrag,
                }
            )
        return answer

    async def accept_answer(self, sdp: str) -> None:
        answer_label = _extract_loopback_attr(sdp, "x-loopback-label")
        if answer_label is not None and answer_label != self.label:
            raise TransportError(f"Mismatched DataChannel label in answer: {answer_label!r}")
        remote_id = _extract_loopback_attr(sdp, "x-loopback-peer")
        if self._hub is not None and remote_id is not None:
            remote = self._hub.get(remote_id)
            if remote is None:
                raise TransportError("Unknown loopback answerer peer")
            self._pair_with(remote)
        elif self._remote is not None:
            self._pair_with(self._remote)
        else:
            raise TransportError("Loopback peer could not resolve remote transport")

    async def add_ice_candidate(self, candidate: dict[str, Any]) -> None:
        self._received_ice_candidates.append(dict(candidate))

    async def wait_open(self, timeout: float = 15.0) -> None:
        if self._closed:
            raise TransportClosedError("Loopback transport is closed")
        try:
            await asyncio.wait_for(self._open_event.wait(), timeout=timeout)
        except TimeoutError as error:
            raise TransportError("Timed out waiting for DataChannel open") from error

    async def send(self, data: bytes) -> None:
        if not self.is_open or self._remote is None:
            raise TransportClosedError("DataChannel is not open")
        if len(data) > MAX_FRAME_BYTES:
            raise TransportError(f"Frame exceeds {MAX_FRAME_BYTES} byte limit")
        frames = self.wire_interceptor(data) if self.wire_interceptor is not None else [data]
        for frame in frames:
            if self._remote._closed:
                raise TransportClosedError("Remote peer closed DataChannel")
            await self._remote._inbox.put(frame)

    async def recv(self, timeout: float | None = None) -> bytes:
        if self._closed and self._inbox.empty():
            raise TransportClosedError("DataChannel is closed")
        coro = self._inbox.get()
        item = await asyncio.wait_for(coro, timeout=timeout) if timeout is not None else await coro
        if item is None:
            raise TransportClosedError("DataChannel closed by peer")
        if len(item) > MAX_FRAME_BYTES:
            await self.close()
            raise TransportError(f"Inbound frame exceeds {MAX_FRAME_BYTES} byte limit")
        return item

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._open_event.set()
        remote = self._remote
        self._remote = None
        if self._hub is not None:
            self._hub.unregister(self.peer_id)
        with contextlib.suppress(asyncio.QueueFull):
            self._inbox.put_nowait(None)
        if remote is not None and not remote._closed:
            with contextlib.suppress(asyncio.QueueFull):
                remote._inbox.put_nowait(None)


class WebRTCDataChannelTransport(PeerTransport):
    """Real WebRTC DataChannel (``geist-remote/v1``) adapter using optional ``aiortc``."""

    def __init__(
        self,
        *,
        label: str = DATA_CHANNEL_LABEL,
        ice_servers: Sequence[IceServerConfig] | None = None,
    ) -> None:
        super().__init__(label=label, ice_servers=ice_servers)
        if not is_aiortc_available():
            raise WebRTCUnavailableError(
                "Optional WebRTC runtime 'aiortc' is not installed; P2P WebRTC transport "
                "cannot start (local Geist continues normally)."
            )
        import aiortc

        rtc_ice_servers = [
            aiortc.RTCIceServer(
                urls=list(server.urls),
                username=server.username,
                credential=server.credential,
            )
            for server in self.ice_servers
        ]
        self._aiortc = aiortc
        self._pc = aiortc.RTCPeerConnection(
            configuration=aiortc.RTCConfiguration(iceServers=rtc_ice_servers)
        )
        self._channel: Any = None
        self._inbox: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=MAX_QUEUE_DEPTH)
        self._open_event = asyncio.Event()
        self._closed = False

        @self._pc.on("datachannel")
        def _on_datachannel(channel: Any) -> None:
            if getattr(channel, "label", None) != self.label:
                logger.warning("Closing unexpected WebRTC DataChannel label %r", channel.label)
                channel.close()
                return
            self._bind_channel(channel)

        @self._pc.on("connectionstatechange")
        def _on_state_change() -> None:
            if self._pc.connectionState in {"failed", "closed", "disconnected"}:
                self._signal_closed()

    def _bind_channel(self, channel: Any) -> None:
        self._channel = channel

        @channel.on("open")
        def _on_open() -> None:
            self._open_event.set()

        @channel.on("close")
        def _on_close() -> None:
            self._signal_closed()

        @channel.on("message")
        def _on_message(message: bytes | str) -> None:
            raw = message.encode("utf-8") if isinstance(message, str) else bytes(message)
            if len(raw) > MAX_FRAME_BYTES:
                logger.warning("Closing WebRTC channel after oversized frame (%d bytes)", len(raw))
                channel.close()
                self._signal_closed()
                return
            try:
                self._inbox.put_nowait(raw)
            except asyncio.QueueFull:
                logger.warning("Dropping WebRTC channel on inbox overflow")
                channel.close()
                self._signal_closed()

        if getattr(channel, "readyState", None) == "open":
            self._open_event.set()

    def _signal_closed(self) -> None:
        self._closed = True
        self._open_event.set()
        with contextlib.suppress(asyncio.QueueFull):
            self._inbox.put_nowait(None)

    @property
    def is_open(self) -> bool:
        return (
            not self._closed
            and self._channel is not None
            and getattr(self._channel, "readyState", None) == "open"
        )

    async def create_offer(self) -> str:
        channel = self._pc.createDataChannel(self.label, ordered=True)
        self._bind_channel(channel)
        offer = await self._pc.createOffer()
        await self._pc.setLocalDescription(offer)
        return str(self._pc.localDescription.sdp)

    async def accept_offer_and_create_answer(self, sdp: str) -> str:
        remote = self._aiortc.RTCSessionDescription(sdp=sdp, type="offer")
        await self._pc.setRemoteDescription(remote)
        answer = await self._pc.createAnswer()
        await self._pc.setLocalDescription(answer)
        return str(self._pc.localDescription.sdp)

    async def accept_answer(self, sdp: str) -> None:
        remote = self._aiortc.RTCSessionDescription(sdp=sdp, type="answer")
        await self._pc.setRemoteDescription(remote)

    async def add_ice_candidate(self, candidate: dict[str, Any]) -> None:
        raw_candidate = candidate.get("candidate")
        if not isinstance(raw_candidate, str) or not raw_candidate:
            return
        from aiortc.sdp import candidate_from_sdp

        parsed = candidate_from_sdp(raw_candidate.removeprefix("candidate:"))
        parsed.sdpMid = candidate.get("sdpMid")
        parsed.sdpMLineIndex = candidate.get("sdpMLineIndex")
        await self._pc.addIceCandidate(parsed)

    async def wait_open(self, timeout: float = 15.0) -> None:
        if self._closed:
            raise TransportClosedError("WebRTC transport is closed")
        try:
            await asyncio.wait_for(self._open_event.wait(), timeout=timeout)
        except TimeoutError as error:
            raise TransportError("Timed out waiting for WebRTC DataChannel open") from error
        if not self.is_open:
            raise TransportClosedError("WebRTC DataChannel closed before opening")

    async def send(self, data: bytes) -> None:
        if not self.is_open or self._channel is None:
            raise TransportClosedError("WebRTC DataChannel is not open")
        if len(data) > MAX_FRAME_BYTES:
            raise TransportError(f"Frame exceeds {MAX_FRAME_BYTES} byte limit")
        self._channel.send(data)

    async def recv(self, timeout: float | None = None) -> bytes:
        if self._closed and self._inbox.empty():
            raise TransportClosedError("WebRTC DataChannel is closed")
        coro = self._inbox.get()
        item = await asyncio.wait_for(coro, timeout=timeout) if timeout is not None else await coro
        if item is None:
            raise TransportClosedError("WebRTC DataChannel closed")
        return item

    async def close(self) -> None:
        if self._closed:
            return
        self._signal_closed()
        if self._channel is not None:
            try:
                self._channel.close()
            except Exception:
                logger.debug("Ignoring channel close error", exc_info=True)
        await self._pc.close()
