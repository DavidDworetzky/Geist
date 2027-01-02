"""Tests for Pitchblend /api/v1/sync mesh client, ICE validation, and SignalR /hubs/sync."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import pytest

from app.services.relay.crypto import (
    MembershipMember,
    P256DeviceIdentity,
    hash_session_description,
    sign_membership_update,
    sign_signaling_envelope,
)
from app.services.relay.signaling import (
    DATA_CHANNEL_LABEL,
    DEFAULT_STUN_URL,
    SESSION_PURPOSE,
    IceServerConfig,
    PitchblendMeshClient,
    PitchblendSignalingClient,
    PitchblendSyncConfig,
    SignalingError,
    SignalRJsonCodec,
    validate_ice_servers,
    validate_pitchblend_hub_url,
)
from app.services.relay.transport import (
    WebRTCDataChannelTransport,
    WebRTCUnavailableError,
)


LICENSE_ID = "11111111-2222-4333-8444-555555555555"
CHALLENGE_ID = "22222222-3333-4444-8555-666666666666"


def _member(identity: P256DeviceIdentity, *, state: str = "active") -> MembershipMember:
    return MembershipMember(
        activation_id=identity.activation_id(LICENSE_ID),
        public_key_thumbprint=identity.public_key_thumbprint(),
        public_key=identity.public_key_spki_b64(),
        state=state,  # type: ignore[arg-type]
        device_tier=identity.device_tier,
    )


def test_validate_ice_servers_default_stun_and_ephemeral_turn():
    default_ice = validate_ice_servers(None)
    assert len(default_ice) == 1
    assert default_ice[0].urls == (DEFAULT_STUN_URL,)

    mixed = validate_ice_servers(
        [
            {"urls": [DEFAULT_STUN_URL]},
            {
                "urls": ["turns:turn.cloudflare.com:5349?transport=tcp"],
                "username": "1760000300:ephemeral",
                "credential": "short-lived-hmac-token",
            },
        ]
    )
    assert len(mixed) == 2
    assert mixed[1].username == "1760000300:ephemeral"

    # Ephemeral TURN without credentials is rejected.
    with pytest.raises(SignalingError, match="ephemeral username and credential"):
        validate_ice_servers([{"urls": ["turn:turn.example.com:3478"]}])

    # Unsupported URL scheme is rejected.
    with pytest.raises(SignalingError, match="unsupported ICE"):
        validate_ice_servers([{"urls": ["http://evil.example.com"]}])


def test_validate_pitchblend_hub_url_enforces_websocket_only_and_no_query_tokens():
    assert (
        validate_pitchblend_hub_url("/hubs/sync", cloud_base_url="https://pitchblend.example.com")
        == "wss://pitchblend.example.com/hubs/sync"
    )
    assert (
        validate_pitchblend_hub_url("/hubs/sync", cloud_base_url="http://127.0.0.1:5000")
        == "ws://127.0.0.1:5000/hubs/sync"
    )

    with pytest.raises(SignalingError, match="query"):
        validate_pitchblend_hub_url(
            "/hubs/sync?access_token=secret",
            cloud_base_url="https://pitchblend.example.com",
        )

    with pytest.raises(SignalingError, match="authority"):
        validate_pitchblend_hub_url(
            "https://attacker.example.com/hubs/sync",
            cloud_base_url="https://pitchblend.example.com",
        )

    with pytest.raises(SignalingError, match="HTTPS"):
        validate_pitchblend_hub_url(
            "/hubs/sync",
            cloud_base_url="http://pitchblend.example.com",
        )


def test_signalr_json_codec_round_trip():
    wire = SignalRJsonCodec.encode_handshake() + SignalRJsonCodec.encode_invocation(
        invocation_id="1",
        target="RequestPeerSession",
        arguments=["peer-1", SESSION_PURPOSE],
    )
    messages = SignalRJsonCodec.decode_frames(wire)
    assert len(messages) == 2
    assert messages[0] == {"protocol": "json", "version": 1}
    assert messages[1]["target"] == "RequestPeerSession"
    assert messages[1]["arguments"] == ["peer-1", SESSION_PURPOSE]


class _FakeWebSocket:
    def __init__(self) -> None:
        self.sent: list[str] = []
        self.inbound: asyncio.Queue[str | None] = asyncio.Queue()
        self.closed = False

    async def send(self, data: str) -> None:
        self.sent.append(data)

    async def recv(self) -> str:
        item = await self.inbound.get()
        if item is None:
            raise ConnectionError("closed")
        return item

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = True
        await self.inbound.put(None)


def test_pitchblend_mesh_client_and_signaling_hub_websocket_headers():
    async def _run() -> None:
        node = P256DeviceIdentity.generate(device_tier="hardware")
        phone = P256DeviceIdentity.generate(device_tier="hardware")
        rogue = P256DeviceIdentity.generate(device_tier="hardware")

        m_node = _member(node)
        m_phone = _member(phone)
        u1 = sign_membership_update(
            identity=node,
            license_id=LICENSE_ID,
            revision=1,
            action="bootstrap",
            subject_activation_id=m_node.activation_id,
            members=(m_node,),
        )
        u2 = sign_membership_update(
            identity=node,
            license_id=LICENSE_ID,
            revision=2,
            action="device_added",
            subject_activation_id=m_phone.activation_id,
            members=(m_node, m_phone),
        )

        async def fake_http(
            method: str,
            url: str,
            headers: dict[str, str],
            body: dict[str, Any] | None,
        ) -> tuple[int, Any]:
            if "/membership" in url:
                return 200, {
                    "hasMore": False,
                    "updates": [
                        {
                            "syncLicenseId": u.sync_license_id,
                            "revision": u.revision,
                            "action": u.action,
                            "signerActivationId": u.signer_activation_id,
                            "subjectActivationId": u.subject_activation_id,
                            "snapshotDigest": u.snapshot_digest,
                            "signature": u.signature,
                            "members": [
                                {
                                    "activationId": m.activation_id,
                                    "publicKeyThumbprint": m.public_key_thumbprint,
                                    "publicKey": m.public_key,
                                    "state": m.state,
                                }
                                for m in u.members
                            ],
                        }
                        for u in (u1, u2)
                    ],
                }
            if url.endswith("/devices"):
                return 200, [
                    {
                        "activationId": m_node.activation_id,
                        "publicKey": m_node.public_key,
                        "state": "active",
                    },
                    {
                        "activationId": m_phone.activation_id,
                        "publicKey": m_phone.public_key,
                        "state": "active",
                    },
                ]
            if url.endswith("/challenges"):
                return 200, {
                    "challengeId": CHALLENGE_ID,
                    "nonce": base64.urlsafe_b64encode(b"challenge-nonce-1").decode().rstrip("="),
                    "expiresAtUtc": "2026-12-22T17:05:00Z",
                }
            if url.endswith("/tickets"):
                assert body is not None
                assert body["activationId"] == m_node.activation_id
                assert body["challengeId"] == CHALLENGE_ID
                assert body["signature"]
                jti_b64 = base64.urlsafe_b64encode(b"ticket-jti-0001").decode().rstrip("=")
                hdr = base64.urlsafe_b64encode(b'{"alg":"ES256"}').decode().rstrip("=")
                pld = (
                    base64.urlsafe_b64encode(json.dumps({"jti": jti_b64}).encode())
                    .decode()
                    .rstrip("=")
                )
                return 200, {
                    "ticket": f"{hdr}.{pld}.sig",
                    "hubUrl": "/hubs/sync",
                    "expiresAtUtc": "2026-12-22T17:10:00Z",
                    "iceServers": [
                        {"urls": [DEFAULT_STUN_URL]},
                        {
                            "urls": ["turns:turn.cloudflare.com:5349?transport=tcp"],
                            "username": "ephemeral-user",
                            "credential": "ephemeral-pass",
                        },
                    ],
                }
            raise AssertionError(f"Unexpected HTTP call: {method} {url}")

        cfg = PitchblendSyncConfig(
            cloud_base_url="https://pitchblend.example.com",
            license_id=LICENSE_ID,
            account_access_token="acct-token",
        )
        mesh = PitchblendMeshClient(cfg, node, http_requester=fake_http)
        snapshot = await mesh.fetch_verified_membership()
        assert snapshot.revision == 2
        assert snapshot.is_active(m_phone.activation_id)

        auth = await mesh.issue_hub_authorization()
        assert auth.hub_url == "wss://pitchblend.example.com/hubs/sync"
        assert len(auth.ice_servers) == 2

        captured_connect: dict[str, Any] = {}
        fake_ws = _FakeWebSocket()
        await fake_ws.inbound.put("{}\x1e")

        async def ws_factory(url: str, headers: dict[str, str]) -> _FakeWebSocket:
            captured_connect["url"] = url
            captured_connect["headers"] = dict(headers)
            return fake_ws

        verified_received: list[tuple[str, list[Any]]] = []

        async def on_event(target: str, arguments: list[Any]) -> None:
            verified_received.append((target, arguments))

        signaling = PitchblendSignalingClient(
            identity=node,
            license_id=LICENSE_ID,
            membership=snapshot,
            websocket_factory=ws_factory,
        )
        signaling.register_event_handler(on_event)
        signaling.bind_session_peer(
            "sess-1", peer_activation_id=m_phone.activation_id, peer_role="offerer"
        )
        await signaling.connect(auth)

        # Verify WebSocket-only headers (Bearer + device proof, no query token, no Origin).
        assert captured_connect["url"] == "wss://pitchblend.example.com/hubs/sync"
        assert captured_connect["headers"]["Authorization"].startswith("Bearer ")
        assert captured_connect["headers"]["X-Pitchblend-Device-Proof"]
        assert "Origin" not in captured_connect["headers"]

        # Valid phone-signed OfferReceived is accepted.
        valid_sdp = "v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\n"
        valid_sig = sign_signaling_envelope(
            phone,
            session_id="sess-1",
            role="offerer",
            sequence=1,
            message_type="offer",
            payload_hash=hash_session_description(valid_sdp),
        )
        await fake_ws.inbound.put(
            SignalRJsonCodec.encode_invocation(
                invocation_id="srv-1",
                target="OfferReceived",
                arguments=[
                    {
                        "sessionId": "sess-1",
                        "sequence": 1,
                        "sdp": valid_sdp,
                        "signature": valid_sig,
                    }
                ],
            )
        )

        # Rogue-signed OfferReceived (or unbound session) is rejected and dropped.
        rogue_sig = sign_signaling_envelope(
            rogue,
            session_id="sess-1",
            role="offerer",
            sequence=2,
            message_type="offer",
            payload_hash=hash_session_description(valid_sdp),
        )
        await fake_ws.inbound.put(
            SignalRJsonCodec.encode_invocation(
                invocation_id="srv-2",
                target="OfferReceived",
                arguments=[
                    {
                        "sessionId": "sess-1",
                        "sequence": 2,
                        "sdp": valid_sdp,
                        "signature": rogue_sig,
                    }
                ],
            )
        )
        await asyncio.sleep(0.05)

        assert len(verified_received) == 1
        assert verified_received[0][0] == "OfferReceived"
        assert verified_received[0][1][0]["sequence"] == 1

        await signaling.close()

    asyncio.run(_run())


def test_webrtc_transport_fails_closed_when_aiortc_unavailable(monkeypatch):
    import app.services.relay.transport as transport_mod

    monkeypatch.setattr(transport_mod, "is_aiortc_available", lambda: False)
    with pytest.raises(WebRTCUnavailableError):
        WebRTCDataChannelTransport(
            label=DATA_CHANNEL_LABEL,
            ice_servers=(IceServerConfig(urls=(DEFAULT_STUN_URL,)),),
        )
