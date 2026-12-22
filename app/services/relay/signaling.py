"""Pitchblend Cloud mesh client and WebSocket-only SignalR signaling client.

Uses Pitchblend Cloud strictly as a lightweight rendezvous control plane:
- ``/api/v1/sync/licenses/{licenseId}/...`` for signed mesh membership snapshots
  and device discovery.
- ``/api/sync/devices/{activationId}/challenges`` + ``/api/sync/tickets`` for
  P-256 challenge-signed hub tickets and ICE server configuration
  (``stun:stun.cloudflare.com:3478`` default plus optional ephemeral TURN).
- ``/hubs/sync`` SignalR JSON over WebSocket ONLY (``Authorization: Bearer`` +
  ``X-Pitchblend-Device-Proof``, no query-string token, no long polling/SSE).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, cast
from urllib.parse import urljoin, urlparse

from app.services.relay.crypto import (
    MembershipAction,
    MembershipDeviceState,
    MembershipMember,
    MembershipUpdate,
    P256DeviceIdentity,
    PeerAuthenticationError,
    RelayCryptoError,
    SyncPeerRole,
    VerifiedMembershipSnapshot,
    create_possession_proof,
    derive_activation_id,
    hash_ice_candidate,
    hash_session_control,
    hash_session_description,
    hash_transcript_confirmation,
    normalize_uuid,
    sign_hub_connect_proof,
    sign_membership_update,
    sign_signaling_envelope,
    sign_ticket_proof,
    validate_canonical_p256_spki,
    verify_membership_chain,
    verify_signaling_envelope,
)


logger = logging.getLogger(__name__)

SIGNALR_RECORD_SEPARATOR = "\x1e"
DEFAULT_STUN_URL = "stun:stun.cloudflare.com:3478"
SESSION_PURPOSE = "geist_remote"
DATA_CHANNEL_LABEL = "geist-remote/v1"
HUB_PATH = "/hubs/sync"
MAX_SIGNALR_MESSAGE_BYTES = 128 * 1024

_STUN_URL_RE = re.compile(r"^stuns?:[A-Za-z0-9.-]+(?::\d{1,5})?$")
_TURN_URL_RE = re.compile(
    r"^turns?:[A-Za-z0-9.-]+(?::\d{1,5})?(?:\?transport=(?:udp|tcp))?$"
)


class SignalingError(RuntimeError):
    """Raised when Pitchblend signaling or mesh coordination fails."""


@dataclass(frozen=True)
class IceServerConfig:
    """Validated STUN or optional ephemeral TURN ICE server descriptor."""

    urls: tuple[str, ...]
    username: str | None = None
    credential: str | None = None

    def to_rtc_dict(self) -> dict[str, Any]:
        """Convert to standard WebRTC ``RTCIceServer`` dictionary representation."""
        result: dict[str, Any] = {"urls": list(self.urls)}
        if self.username is not None:
            result["username"] = self.username
        if self.credential is not None:
            result["credential"] = self.credential
        return result


def default_ice_servers() -> tuple[IceServerConfig, ...]:
    """Return Pitchblend's default Cloudflare STUN ICE configuration."""
    return (IceServerConfig(urls=(DEFAULT_STUN_URL,)),)


def validate_ice_servers(
    raw_servers: Sequence[Mapping[str, Any]] | None,
    *,
    allow_turn: bool = True,
) -> tuple[IceServerConfig, ...]:
    """Validate STUN and optional ephemeral TURN entries returned by Pitchblend Cloud."""
    if not raw_servers:
        return default_ice_servers()
    if len(raw_servers) > 8:
        raise SignalingError("Too many ICE server entries returned by Pitchblend Cloud")

    validated: list[IceServerConfig] = []
    for entry in raw_servers:
        if not isinstance(entry, Mapping):
            raise SignalingError("ICE server entry must be an object")
        allowed_keys = {"urls", "username", "credential"}
        if any(str(key) not in allowed_keys for key in entry):
            raise SignalingError("ICE server entry contains unsupported fields")
        raw_urls = entry.get("urls")
        if isinstance(raw_urls, str):
            raw_url_list: Sequence[Any] = (raw_urls,)
        elif isinstance(raw_urls, Sequence) and not isinstance(raw_urls, bytes | bytearray):
            raw_url_list = raw_urls
        else:
            raise SignalingError("ICE server entry missing valid urls")
        if not raw_url_list or len(raw_url_list) > 4:
            raise SignalingError("ICE server url list must contain 1 to 4 entries")

        parsed_urls: list[str] = []
        has_turn = False
        for item in raw_url_list:
            if not isinstance(item, str) or not item or len(item) > 512:
                raise SignalingError("Invalid ICE server URL")
            if _STUN_URL_RE.fullmatch(item):
                parsed_urls.append(item)
            elif allow_turn and _TURN_URL_RE.fullmatch(item):
                has_turn = True
                parsed_urls.append(item)
            else:
                raise SignalingError(f"Rejected unsupported ICE server URL: {item!r}")

        username = entry.get("username")
        credential = entry.get("credential")
        if has_turn:
            if (
                not isinstance(username, str)
                or not username.strip()
                or len(username) > 512
                or not isinstance(credential, str)
                or not credential.strip()
                or len(credential) > 512
            ):
                raise SignalingError(
                    "TURN ICE server requires non-empty ephemeral username and credential"
                )
        elif username is not None or credential is not None:
            raise SignalingError("STUN-only ICE server must not carry TURN credentials")

        validated.append(
            IceServerConfig(
                urls=tuple(parsed_urls),
                username=username if has_turn else None,
                credential=credential if has_turn else None,
            )
        )
    return tuple(validated)


def validate_pitchblend_hub_url(hub_url: str, *, cloud_base_url: str) -> str:
    """Validate that the SignalR hub URL stays on Pitchblend authority and is WebSocket-only."""
    issuer = urlparse(cloud_base_url)
    if issuer.scheme not in {"https", "http"} or not issuer.netloc:
        raise SignalingError("Invalid Pitchblend Cloud base URL")
    if issuer.scheme == "http" and issuer.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise SignalingError("Non-loopback Pitchblend Cloud URL must use HTTPS")

    resolved_raw = urljoin(cloud_base_url, hub_url)
    parsed = urlparse(resolved_raw)
    expected_ws_scheme = "wss" if issuer.scheme == "https" else "ws"
    if parsed.scheme in {"http", "https"}:
        parsed = parsed._replace(scheme=expected_ws_scheme)
    if parsed.scheme != expected_ws_scheme:
        raise SignalingError("SignalR hub URL must use WebSocket scheme matching authority")
    if parsed.netloc != issuer.netloc:
        raise SignalingError("SignalR hub URL escaped the configured Pitchblend authority")
    if parsed.path != HUB_PATH:
        raise SignalingError(f"SignalR hub URL must target {HUB_PATH}")
    if parsed.query or parsed.fragment or parsed.username or parsed.password:
        raise SignalingError("SignalR hub URL must not carry query parameters or credentials")
    return parsed.geturl()


@dataclass(frozen=True)
class PitchblendSyncConfig:
    """Configuration for connecting Geist to Pitchblend Cloud sync rendezvous."""

    cloud_base_url: str
    license_id: str
    account_access_token: str | None = None
    device_label: str = "Geist Node"
    purpose: str = SESSION_PURPOSE
    datachannel_label: str = DATA_CHANNEL_LABEL
    request_timeout_seconds: float = 15.0


@dataclass(frozen=True)
class HubAuthorization:
    """Short-lived Pitchblend SignalR hub credentials and ICE servers."""

    hub_url: str
    bearer_token: str
    device_proof: str
    expires_at_utc: str
    ice_servers: tuple[IceServerConfig, ...] = field(default_factory=default_ice_servers)

    def upgrade_headers(self) -> dict[str, str]:
        """Return WebSocket-only upgrade headers (no query-string token, no Origin)."""
        return {
            "Authorization": f"Bearer {self.bearer_token}",
            "X-Pitchblend-Device-Proof": self.device_proof,
        }


HttpRequester = Callable[
    [str, str, Mapping[str, str], Mapping[str, Any] | None],
    Awaitable[tuple[int, Any]],
]


async def _default_http_requester(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: Mapping[str, Any] | None,
) -> tuple[int, Any]:
    import httpx

    async with httpx.AsyncClient(timeout=15.0, follow_redirects=False) as client:
        response = await client.request(
            method=method,
            url=url,
            headers=dict(headers),
            json=dict(body) if body is not None else None,
        )
        if response.status_code == 204 or not response.content:
            return response.status_code, None
        return response.status_code, response.json()


def _parse_membership_member(raw: Mapping[str, Any], *, license_id: str) -> MembershipMember:
    if not isinstance(raw, Mapping):
        raise SignalingError("Membership member entry must be an object")
    state_raw = str(raw.get("state", "")).lower()
    if state_raw not in ("active", "suspended", "revoked"):
        raise SignalingError(f"Unsupported membership member state: {state_raw!r}")
    state = cast(MembershipDeviceState, state_raw)
    return MembershipMember(
        activation_id=normalize_uuid(str(raw.get("activationId", ""))),
        public_key_thumbprint=str(raw.get("publicKeyThumbprint", "")),
        public_key=str(raw.get("publicKey", "")),
        state=state,
    ).normalized(license_id=license_id)


def _parse_membership_update(raw: Mapping[str, Any], *, license_id: str) -> MembershipUpdate:
    if not isinstance(raw, Mapping):
        raise SignalingError("Membership update entry must be an object")
    action_raw = str(raw.get("action", ""))
    if action_raw not in ("bootstrap", "device_added", "snapshot", "device_revoked"):
        raise SignalingError(f"Unsupported membership action: {action_raw!r}")
    action = cast(MembershipAction, action_raw)
    revision = raw.get("revision")
    if not isinstance(revision, int) or isinstance(revision, bool) or revision < 1:
        raise SignalingError("Invalid membership revision")
    raw_members = raw.get("members")
    if not isinstance(raw_members, list) or not raw_members:
        raise SignalingError("Membership update missing member list")
    members = tuple(_parse_membership_member(item, license_id=license_id) for item in raw_members)
    subject = raw.get("subjectActivationId")
    return MembershipUpdate(
        sync_license_id=normalize_uuid(str(raw.get("syncLicenseId", ""))),
        revision=revision,
        action=action,
        signer_activation_id=normalize_uuid(str(raw.get("signerActivationId", ""))),
        subject_activation_id=normalize_uuid(str(subject)) if subject is not None else None,
        snapshot_digest=str(raw.get("snapshotDigest", "")),
        signature=str(raw.get("signature", "")),
        members=members,
    )


class PitchblendMeshClient:
    """HTTP client for Pitchblend Cloud ``/api/v1/sync`` mesh and ``/api/sync`` hub tickets."""

    def __init__(
        self,
        config: PitchblendSyncConfig,
        identity: P256DeviceIdentity,
        *,
        http_requester: HttpRequester | None = None,
    ) -> None:
        self.config = config
        self.identity = identity
        self.license_id = normalize_uuid(config.license_id)
        self.activation_id = identity.activation_id(self.license_id)
        self._http_requester = http_requester or _default_http_requester

    def _build_url(self, resource: str) -> str:
        issuer = urlparse(self.config.cloud_base_url)
        if issuer.scheme not in {"https", "http"} or not issuer.netloc:
            raise SignalingError("Invalid Pitchblend Cloud base URL")
        if issuer.scheme == "http" and issuer.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise SignalingError("Non-loopback Pitchblend Cloud URL must use HTTPS")
        url = urljoin(self.config.cloud_base_url.rstrip("/") + "/", resource.lstrip("/"))
        parsed = urlparse(url)
        if parsed.netloc != issuer.netloc or parsed.scheme != issuer.scheme:
            raise SignalingError("Sync API request escaped configured Pitchblend authority")
        return url

    async def _request_json(
        self,
        method: str,
        resource: str,
        *,
        authenticated: bool = True,
        body: Mapping[str, Any] | None = None,
    ) -> Any:
        headers: dict[str, str] = {"Accept": "application/json"}
        if authenticated:
            if not self.config.account_access_token:
                raise SignalingError("Pitchblend account access token is required for mesh API")
            headers["Authorization"] = f"Bearer {self.config.account_access_token}"
        if body is not None:
            headers["Content-Type"] = "application/json"
        status_code, payload = await self._http_requester(
            method,
            self._build_url(resource),
            headers,
            body,
        )
        if status_code < 200 or status_code >= 300:
            raise SignalingError(f"Pitchblend Cloud returned HTTP {status_code} for {resource}")
        return payload

    async def bootstrap_device(self) -> dict[str, Any]:
        """Bootstrap this Geist node onto a Pitchblend sync license with proof-of-possession."""
        public_key = self.identity.public_key_spki_b64()
        thumbprint = self.identity.public_key_thumbprint()
        proof = create_possession_proof(self.identity, self.license_id)
        local_member = MembershipMember(
            activation_id=self.activation_id,
            public_key_thumbprint=thumbprint,
            public_key=public_key,
            state="active",
            device_tier=self.identity.device_tier,
        )
        update = sign_membership_update(
            identity=self.identity,
            license_id=self.license_id,
            revision=1,
            action="bootstrap",
            subject_activation_id=self.activation_id,
            members=(local_member,),
        )
        response = await self._request_json(
            "POST",
            f"/api/v1/sync/licenses/{self.license_id}/bootstrap",
            authenticated=True,
            body={
                "publicKey": public_key,
                "label": self.config.device_label,
                "proof": proof,
                "membershipSignature": update.signature,
            },
        )
        if not isinstance(response, Mapping):
            raise SignalingError("Bootstrap response was invalid")
        returned_id = normalize_uuid(str(response.get("activationId", "")))
        if returned_id != self.activation_id:
            raise SignalingError("Pitchblend Cloud returned mismatched activationId")
        return dict(response)

    async def fetch_verified_membership(
        self,
        *,
        trusted_anchor: VerifiedMembershipSnapshot | None = None,
        reconcile_devices: bool = True,
    ) -> VerifiedMembershipSnapshot:
        """Fetch and cryptographically verify Pitchblend's signed membership chain."""
        after_revision = trusted_anchor.revision if trusted_anchor is not None else 0
        updates: list[MembershipUpdate] = []
        for _ in range(128):
            page = await self._request_json(
                "GET",
                f"/api/v1/sync/licenses/{self.license_id}/membership"
                f"?afterRevision={after_revision}&limit=100",
                authenticated=True,
            )
            if not isinstance(page, Mapping):
                raise SignalingError("Membership page response was invalid")
            raw_updates = page.get("updates", [])
            if not isinstance(raw_updates, list):
                raise SignalingError("Membership page missing updates list")
            parsed_page = [
                _parse_membership_update(item, license_id=self.license_id) for item in raw_updates
            ]
            updates.extend(parsed_page)
            if parsed_page:
                after_revision = parsed_page[-1].revision
            if not page.get("hasMore"):
                break

        if updates:
            snapshot = verify_membership_chain(
                self.license_id,
                updates,
                trusted_anchor=trusted_anchor,
            )
        elif trusted_anchor is not None:
            snapshot = trusted_anchor
        else:
            raise SignalingError("Pitchblend Cloud returned no signed membership updates")

        if reconcile_devices:
            raw_devices = await self._request_json(
                "GET",
                f"/api/v1/sync/licenses/{self.license_id}/devices",
                authenticated=True,
            )
            if not isinstance(raw_devices, list):
                raise SignalingError("Devices response must be a list")
            cloud_states: dict[str, MembershipDeviceState] = {}
            for item in raw_devices:
                if not isinstance(item, Mapping):
                    raise SignalingError("Device record must be an object")
                act_id = normalize_uuid(str(item.get("activationId", "")))
                pub_key = str(item.get("publicKey", ""))
                _, _, thumbprint = validate_canonical_p256_spki(pub_key)
                if derive_activation_id(self.license_id, thumbprint) != act_id:
                    raise SignalingError("Device record activationId mismatch")
                state_raw = str(item.get("state", "")).lower()
                if state_raw not in ("active", "suspended", "revoked"):
                    raise SignalingError(f"Unsupported device state: {state_raw!r}")
                cloud_states[act_id] = cast(MembershipDeviceState, state_raw)
            snapshot.reconcile_cloud_states(cloud_states)

        return snapshot

    async def issue_hub_authorization(self) -> HubAuthorization:
        """Complete P-256 challenge/ticket exchange and build WebSocket-only hub headers."""
        challenge = await self._request_json(
            "POST",
            f"/api/sync/devices/{self.activation_id}/challenges",
            authenticated=False,
        )
        if not isinstance(challenge, Mapping):
            raise SignalingError("Invalid sync challenge response")
        challenge_id = normalize_uuid(str(challenge.get("challengeId", "")))
        nonce = str(challenge.get("nonce", ""))
        signature = sign_ticket_proof(
            self.identity,
            activation_id=self.activation_id,
            challenge_id=challenge_id,
            nonce_b64url=nonce,
        )
        ticket_response = await self._request_json(
            "POST",
            "/api/sync/tickets",
            authenticated=False,
            body={
                "activationId": self.activation_id,
                "challengeId": challenge_id,
                "signature": signature,
            },
        )
        if not isinstance(ticket_response, Mapping):
            raise SignalingError("Invalid sync ticket response")
        ticket = str(ticket_response.get("ticket", ""))
        if not ticket:
            raise SignalingError("Sync ticket missing from response")
        hub_url = validate_pitchblend_hub_url(
            str(ticket_response.get("hubUrl", HUB_PATH)),
            cloud_base_url=self.config.cloud_base_url,
        )
        ice_servers = validate_ice_servers(ticket_response.get("iceServers"), allow_turn=True)
        device_proof = sign_hub_connect_proof(
            self.identity,
            activation_id=self.activation_id,
            ticket_jwt=ticket,
            hub_path=HUB_PATH,
        )
        expires_at = str(ticket_response.get("expiresAtUtc", ""))
        return HubAuthorization(
            hub_url=hub_url,
            bearer_token=ticket,
            device_proof=device_proof,
            expires_at_utc=expires_at,
            ice_servers=ice_servers,
        )


# ---------------------------------------------------------------------------
# SignalR JSON Protocol v1 over WebSocket-only /hubs/sync
# ---------------------------------------------------------------------------


class SignalRJsonCodec:
    """Encoder/decoder for ASP.NET Core SignalR JSON v1 frames delimited by ``\\x1e``."""

    @staticmethod
    def encode_handshake() -> str:
        return json.dumps({"protocol": "json", "version": 1}, separators=(",", ":")) + (
            SIGNALR_RECORD_SEPARATOR
        )

    @staticmethod
    def encode_ping() -> str:
        return json.dumps({"type": 6}, separators=(",", ":")) + SIGNALR_RECORD_SEPARATOR

    @staticmethod
    def encode_invocation(
        *,
        invocation_id: str,
        target: str,
        arguments: Sequence[Any],
    ) -> str:
        payload = {
            "type": 1,
            "invocationId": invocation_id,
            "target": target,
            "arguments": list(arguments),
        }
        return json.dumps(payload, separators=(",", ":")) + SIGNALR_RECORD_SEPARATOR

    @staticmethod
    def encode_completion(
        *,
        invocation_id: str,
        result: Any = None,
        error: str | None = None,
    ) -> str:
        payload: dict[str, Any] = {"type": 3, "invocationId": invocation_id}
        if error is not None:
            payload["error"] = error
        else:
            payload["result"] = result
        return json.dumps(payload, separators=(",", ":")) + SIGNALR_RECORD_SEPARATOR

    @staticmethod
    def decode_frames(raw_text: str) -> list[dict[str, Any]]:
        if len(raw_text.encode("utf-8")) > MAX_SIGNALR_MESSAGE_BYTES:
            raise SignalingError("SignalR frame exceeds 128 KiB safety cap")
        frames: list[dict[str, Any]] = []
        for chunk in raw_text.split(SIGNALR_RECORD_SEPARATOR):
            if not chunk:
                continue
            try:
                parsed = json.loads(chunk)
            except json.JSONDecodeError as error:
                raise SignalingError("Invalid SignalR JSON frame") from error
            if not isinstance(parsed, dict):
                raise SignalingError("SignalR frame must decode to a JSON object")
            frames.append(parsed)
        return frames


class SignalingWebSocket(Protocol):
    """Minimal async WebSocket interface satisfied by ``websockets`` and test doubles."""

    async def send(self, data: str) -> None: ...

    async def recv(self) -> str | bytes: ...

    async def close(self, code: int = 1000, reason: str = "") -> None: ...


WebSocketFactory = Callable[[str, Mapping[str, str]], Awaitable[SignalingWebSocket]]


async def _default_websocket_factory(
    url: str,
    headers: Mapping[str, str],
) -> SignalingWebSocket:
    import websockets

    ws = await websockets.connect(
        url,
        additional_headers=dict(headers),
        origin=None,
        max_size=MAX_SIGNALR_MESSAGE_BYTES,
        open_timeout=15.0,
    )
    return cast(SignalingWebSocket, ws)


SignalREventHandler = Callable[[str, list[Any]], Awaitable[None]]


class PitchblendSignalingClient:
    """WebSocket-only SignalR JSON client for Pitchblend Cloud ``/hubs/sync``."""

    def __init__(
        self,
        *,
        identity: P256DeviceIdentity,
        license_id: str,
        membership: VerifiedMembershipSnapshot,
        websocket_factory: WebSocketFactory | None = None,
        purpose: str = SESSION_PURPOSE,
    ) -> None:
        self.identity = identity
        self.license_id = normalize_uuid(license_id)
        self.activation_id = identity.activation_id(self.license_id)
        self.membership = membership
        self.purpose = purpose
        self._websocket_factory = websocket_factory or _default_websocket_factory
        self._ws: SignalingWebSocket | None = None
        self._recv_task: asyncio.Task[None] | None = None
        self._pending: dict[str, asyncio.Future[Any]] = {}
        self._next_invocation_id = 0
        self._handlers: list[SignalREventHandler] = []
        self._session_peers: dict[str, tuple[str, SyncPeerRole]] = {}
        self._connected = False
        self._disconnected_event: asyncio.Event | None = None

    @property
    def is_connected(self) -> bool:
        return self._connected and self._ws is not None

    def register_event_handler(self, handler: SignalREventHandler) -> None:
        """Register an async listener for server-to-client SignalR hub events."""
        self._handlers.append(handler)

    def bind_session_peer(
        self,
        session_id: str,
        *,
        peer_activation_id: str,
        peer_role: SyncPeerRole,
    ) -> None:
        """Bind a signaling session ID to an authenticated peer activation ID and role."""
        normalized_peer = normalize_uuid(peer_activation_id)
        if not self.membership.is_active(normalized_peer):
            raise PeerAuthenticationError("Signaling peer is not active in verified membership")
        self._session_peers[session_id] = (normalized_peer, peer_role)

    async def connect(self, authorization: HubAuthorization) -> None:
        """Connect over WebSocket-only to ``/hubs/sync`` and complete SignalR JSON handshake."""
        parsed = urlparse(authorization.hub_url)
        if parsed.scheme not in {"ws", "wss"} or parsed.path != HUB_PATH or parsed.query:
            raise SignalingError("Refusing non-WebSocket or query-authenticated hub URL")
        headers = authorization.upgrade_headers()
        if "Origin" in headers or "origin" in headers:
            raise SignalingError("Native sync client must not transmit an Origin header")
        if not headers.get("Authorization", "").startswith("Bearer "):
            raise SignalingError("Missing Bearer ticket header for /hubs/sync")

        ws = await self._websocket_factory(authorization.hub_url, headers)
        self._ws = ws
        try:
            await ws.send(SignalRJsonCodec.encode_handshake())
            raw_ack = await asyncio.wait_for(ws.recv(), timeout=10.0)
            ack_text = raw_ack.decode("utf-8") if isinstance(raw_ack, bytes) else raw_ack
            frames = SignalRJsonCodec.decode_frames(ack_text)
            if not frames or frames[0].get("error"):
                raise SignalingError(
                    f"SignalR handshake rejected: {frames[0].get('error') if frames else 'empty'}"
                )
        except Exception:
            await ws.close(1002, "Handshake failed")
            self._ws = None
            raise

        self._connected = True
        self._disconnected_event = asyncio.Event()
        self._recv_task = asyncio.create_task(self._receive_loop())

    async def wait_disconnected(self) -> None:
        """Block until the SignalR WebSocket connection terminates."""
        event = self._disconnected_event
        if not self._connected or event is None:
            return
        await event.wait()

    def _mark_disconnected(self) -> None:
        self._connected = False
        if self._disconnected_event is not None:
            self._disconnected_event.set()

    async def close(self) -> None:
        """Close the SignalR WebSocket connection and fail any pending invocations."""
        self._mark_disconnected()
        recv_task = self._recv_task
        self._recv_task = None
        if recv_task is not None and not recv_task.done():
            recv_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await recv_task
        ws = self._ws
        self._ws = None
        if ws is not None:
            try:
                await ws.close(1000, "Geist relay stopped")
            except Exception:
                logger.debug("Ignoring close error on SignalR websocket", exc_info=True)
        for future in list(self._pending.values()):
            if not future.done():
                future.set_exception(SignalingError("Signaling connection closed"))
        self._pending.clear()

    async def invoke(self, target: str, *arguments: Any, timeout: float = 15.0) -> Any:
        """Invoke a strongly typed server method on ``/hubs/sync``."""
        if not self._connected or self._ws is None:
            raise SignalingError("SignalR signaling hub is not connected")
        self._next_invocation_id += 1
        invocation_id = str(self._next_invocation_id)
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any] = loop.create_future()
        self._pending[invocation_id] = future
        frame = SignalRJsonCodec.encode_invocation(
            invocation_id=invocation_id,
            target=target,
            arguments=arguments,
        )
        await self._ws.send(frame)
        try:
            return await asyncio.wait_for(future, timeout=timeout)
        finally:
            self._pending.pop(invocation_id, None)

    async def get_presence(self) -> dict[str, Any]:
        """Request online device presence for this license mesh."""
        result = await self.invoke("GetPresence")
        return dict(result) if isinstance(result, Mapping) else {"devices": []}

    async def request_peer_session(
        self,
        target_activation_id: str,
        *,
        purpose: str | None = None,
    ) -> dict[str, Any]:
        """Request a direct P2P rendezvous session with an active mesh peer."""
        target = normalize_uuid(target_activation_id)
        if not self.membership.is_active(target):
            raise PeerAuthenticationError("Target peer is not active in verified membership")
        result = await self.invoke(
            "RequestPeerSession",
            {
                "targetActivationId": target,
                "purpose": purpose or self.purpose,
            },
        )
        return dict(result) if isinstance(result, Mapping) else {}

    async def join_invitation(self, invitation_code: str) -> dict[str, Any]:
        """Join an incoming peer session invitation by capability code."""
        result = await self.invoke("JoinInvitation", {"invitationCode": invitation_code})
        if not isinstance(result, Mapping):
            raise SignalingError("JoinInvitation returned invalid payload")
        peer = result.get("peer")
        if isinstance(peer, Mapping) and peer.get("activationId") and result.get("sessionId"):
            peer_role_raw = str(peer.get("role", "Offerer")).lower()
            peer_role: SyncPeerRole = "offerer" if peer_role_raw == "offerer" else "answerer"
            self.bind_session_peer(
                str(result["sessionId"]),
                peer_activation_id=str(peer["activationId"]),
                peer_role=peer_role,
            )
        return dict(result)

    async def send_offer(self, *, session_id: str, sequence: int, sdp: str) -> None:
        """Sign and transmit a WebRTC SDP offer through ``/hubs/sync``."""
        payload_hash = hash_session_description(sdp)
        signature = sign_signaling_envelope(
            self.identity,
            session_id=session_id,
            role="offerer",
            sequence=sequence,
            message_type="offer",
            payload_hash=payload_hash,
        )
        await self.invoke(
            "SendOffer",
            {
                "sessionId": session_id,
                "sequence": sequence,
                "sdp": sdp,
                "signature": signature,
            },
        )

    async def send_answer(self, *, session_id: str, sequence: int, sdp: str) -> None:
        """Sign and transmit a WebRTC SDP answer through ``/hubs/sync``."""
        payload_hash = hash_session_description(sdp)
        signature = sign_signaling_envelope(
            self.identity,
            session_id=session_id,
            role="answerer",
            sequence=sequence,
            message_type="answer",
            payload_hash=payload_hash,
        )
        await self.invoke(
            "SendAnswer",
            {
                "sessionId": session_id,
                "sequence": sequence,
                "sdp": sdp,
                "signature": signature,
            },
        )

    async def send_ice_candidate(
        self,
        *,
        session_id: str,
        role: SyncPeerRole,
        sequence: int,
        candidate: str,
        sdp_mid: str | None = None,
        sdp_mline_index: int | None = None,
        username_fragment: str | None = None,
    ) -> None:
        """Sign and transmit a WebRTC ICE candidate through ``/hubs/sync``."""
        payload_hash = hash_ice_candidate(
            candidate,
            sdp_mid=sdp_mid,
            sdp_mline_index=sdp_mline_index,
            username_fragment=username_fragment,
        )
        signature = sign_signaling_envelope(
            self.identity,
            session_id=session_id,
            role=role,
            sequence=sequence,
            message_type="ice-candidate",
            payload_hash=payload_hash,
        )
        await self.invoke(
            "SendIceCandidate",
            {
                "sessionId": session_id,
                "sequence": sequence,
                "candidate": candidate,
                "sdpMid": sdp_mid,
                "sdpMLineIndex": sdp_mline_index,
                "usernameFragment": username_fragment,
                "signature": signature,
            },
        )

    async def confirm_transcript(
        self,
        *,
        session_id: str,
        role: SyncPeerRole,
        sequence: int,
        transcript_hash: str,
    ) -> None:
        """Sign and transmit DTLS transcript confirmation."""
        payload_hash = hash_transcript_confirmation(transcript_hash)
        signature = sign_signaling_envelope(
            self.identity,
            session_id=session_id,
            role=role,
            sequence=sequence,
            message_type="confirm-transcript",
            payload_hash=payload_hash,
        )
        await self.invoke(
            "ConfirmTranscript",
            {
                "sessionId": session_id,
                "sequence": sequence,
                "transcriptHash": transcript_hash,
                "signature": signature,
            },
        )

    async def leave_session(self, *, session_id: str, role: SyncPeerRole, sequence: int) -> None:
        """Sign and transmit a graceful session leave signal."""
        payload_hash = hash_session_control("leave-session")
        signature = sign_signaling_envelope(
            self.identity,
            session_id=session_id,
            role=role,
            sequence=sequence,
            message_type="leave-session",
            payload_hash=payload_hash,
        )
        await self.invoke(
            "LeaveSession",
            {
                "sessionId": session_id,
                "sequence": sequence,
                "signature": signature,
            },
        )

    def verify_inbound_signal(self, target: str, payload: Mapping[str, Any]) -> None:
        """Verify inbound Offer/Answer/ICE signatures against locally verified mesh membership."""
        if target not in {"OfferReceived", "AnswerReceived", "IceCandidateReceived"}:
            return
        session_id = str(payload.get("sessionId", ""))
        binding = self._session_peers.get(session_id)
        if binding is None:
            raise PeerAuthenticationError(f"Unbound signaling session {session_id!r}")
        peer_activation_id, expected_role = binding
        peer_member = self.membership.get_active_member(peer_activation_id)
        if peer_member is None:
            raise PeerAuthenticationError("Signaling peer is revoked or inactive")

        sequence = payload.get("sequence")
        signature = str(payload.get("signature", ""))
        if not isinstance(sequence, int) or isinstance(sequence, bool) or sequence < 1:
            raise PeerAuthenticationError("Invalid signaling sequence number")

        if target == "OfferReceived":
            message_type = "offer"
            expected_sender: SyncPeerRole = "offerer"
            payload_hash = hash_session_description(str(payload.get("sdp", "")))
        elif target == "AnswerReceived":
            message_type = "answer"
            expected_sender = "answerer"
            payload_hash = hash_session_description(str(payload.get("sdp", "")))
        else:
            message_type = "ice-candidate"
            expected_sender = expected_role
            payload_hash = hash_ice_candidate(
                str(payload.get("candidate", "")),
                sdp_mid=payload.get("sdpMid"),
                sdp_mline_index=payload.get("sdpMLineIndex"),
                username_fragment=payload.get("usernameFragment"),
            )

        if expected_sender != expected_role:
            raise PeerAuthenticationError("Signaling sender role mismatch")
        if not verify_signaling_envelope(
            peer_member.public_key,
            session_id=session_id,
            role=expected_sender,
            sequence=sequence,
            message_type=message_type,
            payload_hash=payload_hash,
            signature_b64url=signature,
        ):
            raise PeerAuthenticationError(f"Invalid P-256 signature on {target} signaling message")

    async def _receive_loop(self) -> None:
        ws = self._ws
        if ws is None:
            return
        try:
            while self._connected:
                raw = await ws.recv()
                text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
                for frame in SignalRJsonCodec.decode_frames(text):
                    frame_type = frame.get("type")
                    if frame_type == 3:
                        invocation_id = str(frame.get("invocationId", ""))
                        future = self._pending.get(invocation_id)
                        if future is not None and not future.done():
                            if frame.get("error"):
                                future.set_exception(SignalingError(str(frame["error"])))
                            else:
                                future.set_result(frame.get("result"))
                    elif frame_type == 1:
                        target = str(frame.get("target", ""))
                        arguments = frame.get("arguments")
                        arg_list = list(arguments) if isinstance(arguments, list) else []
                        if target == "PeerJoined" and arg_list and isinstance(arg_list[0], Mapping):
                            joined = arg_list[0]
                            peer = joined.get("peer")
                            if isinstance(peer, Mapping) and peer.get("activationId"):
                                role_raw = str(peer.get("role", "Answerer")).lower()
                                role: SyncPeerRole = (
                                    "offerer" if role_raw == "offerer" else "answerer"
                                )
                                try:
                                    self.bind_session_peer(
                                        str(joined.get("sessionId", "")),
                                        peer_activation_id=str(peer["activationId"]),
                                        peer_role=role,
                                    )
                                except RelayCryptoError:
                                    logger.warning(
                                        "Rejected PeerJoined for unverified peer activation"
                                    )
                                    continue
                        if arg_list and isinstance(arg_list[0], Mapping):
                            try:
                                self.verify_inbound_signal(target, arg_list[0])
                            except RelayCryptoError as error:
                                logger.warning(
                                    "Rejected invalid signaling event %s: %s", target, error
                                )
                                continue
                        for handler in list(self._handlers):
                            await handler(target, arg_list)
                    elif frame_type == 6:
                        continue
                    elif frame_type == 7:
                        self._mark_disconnected()
                        return
        except asyncio.CancelledError:
            self._mark_disconnected()
            raise
        except Exception as error:
            logger.debug("SignalR receive loop ended: %s", error)
            self._mark_disconnected()
            for future in list(self._pending.values()):
                if not future.done():
                    future.set_exception(SignalingError(f"SignalR disconnected: {error}"))
