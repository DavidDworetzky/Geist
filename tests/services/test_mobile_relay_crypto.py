"""Unit tests for Pitchblend P-256 mesh crypto, E2EE sessions, replay guards, and approvals."""

from __future__ import annotations

import json

import pytest

from app.services.relay.crypto import (
    ApprovalSignaturePayload,
    E2EEHandshakeInitiator,
    E2EEHandshakeResponder,
    FrameAuthenticationError,
    HandshakeHello,
    MembershipMember,
    MembershipVerificationError,
    P256DeviceIdentity,
    PeerAuthenticationError,
    ReplayIdempotencyGuard,
    ReplayOrOrderError,
    create_possession_proof,
    derive_activation_id,
    generate_ulid,
    hash_membership_snapshot,
    is_valid_ulid,
    sign_membership_update,
    sign_tool_approval,
    validate_canonical_p256_spki,
    verify_membership_chain,
    verify_possession_proof,
    verify_tool_approval,
)


LICENSE_ID = "11111111-2222-4333-8444-555555555555"


def _make_member(
    identity: P256DeviceIdentity,
    *,
    license_id: str = LICENSE_ID,
    state: str = "active",
    device_tier: str = "hardware",
) -> MembershipMember:
    return MembershipMember(
        activation_id=identity.activation_id(license_id),
        public_key_thumbprint=identity.public_key_thumbprint(),
        public_key=identity.public_key_spki_b64(),
        state=state,  # type: ignore[arg-type]
        device_tier=device_tier,  # type: ignore[arg-type]
    )


def test_p256_identity_activation_uuid_and_possession_proof(tmp_path):
    identity = P256DeviceIdentity.load_or_create(tmp_path / "relay")
    reloaded = P256DeviceIdentity.load_or_create(tmp_path / "relay")

    assert identity.public_key_spki_b64() == reloaded.public_key_spki_b64()
    assert identity.public_key_thumbprint() == reloaded.public_key_thumbprint()

    _, _, thumbprint = validate_canonical_p256_spki(identity.public_key_spki_b64())
    assert thumbprint == identity.public_key_thumbprint()

    activation_id = derive_activation_id(LICENSE_ID, thumbprint)
    assert activation_id == identity.activation_id(LICENSE_ID)
    # RFC 9562 version 8 nibble and RFC 4122/9562 variant bits.
    parts = activation_id.split("-")
    assert parts[2].startswith("8")
    assert parts[3][0] in {"8", "9", "a", "b"}

    proof = create_possession_proof(identity, LICENSE_ID)
    assert verify_possession_proof(identity.public_key_spki_b64(), LICENSE_ID, proof)
    assert not verify_possession_proof(
        identity.public_key_spki_b64(),
        "99999999-2222-4333-8444-555555555555",
        proof,
    )


def test_signed_membership_chain_verification_and_tamper_rejection():
    node = P256DeviceIdentity.generate(device_tier="hardware")
    phone = P256DeviceIdentity.generate(device_tier="hardware")
    rogue = P256DeviceIdentity.generate(device_tier="software")

    node_member = _make_member(node)
    phone_member = _make_member(phone)

    u1 = sign_membership_update(
        identity=node,
        license_id=LICENSE_ID,
        revision=1,
        action="bootstrap",
        subject_activation_id=node_member.activation_id,
        members=(node_member,),
    )
    u2 = sign_membership_update(
        identity=node,
        license_id=LICENSE_ID,
        revision=2,
        action="device_added",
        subject_activation_id=phone_member.activation_id,
        members=(node_member, phone_member),
    )
    snapshot = verify_membership_chain(LICENSE_ID, (u1, u2))
    assert snapshot.revision == 2
    assert snapshot.is_active(node_member.activation_id)
    assert snapshot.is_active(phone_member.activation_id)
    assert not snapshot.is_active(rogue.activation_id(LICENSE_ID))
    assert hash_membership_snapshot((phone_member, node_member)) == u2.snapshot_digest

    # Revoking phone in rev 3 works; attempting to reactivate phone in rev 4 fails.
    revoked_phone = _make_member(phone, state="revoked")
    u3 = sign_membership_update(
        identity=node,
        license_id=LICENSE_ID,
        revision=3,
        action="device_revoked",
        subject_activation_id=phone_member.activation_id,
        members=(node_member, revoked_phone),
    )
    snapshot_after_revoke = verify_membership_chain(LICENSE_ID, (u3,), trusted_anchor=snapshot)
    assert not snapshot_after_revoke.is_active(phone_member.activation_id)

    reactivate_attempt = sign_membership_update(
        identity=node,
        license_id=LICENSE_ID,
        revision=4,
        action="snapshot",
        subject_activation_id=None,
        members=(node_member, phone_member),
    )
    with pytest.raises(MembershipVerificationError, match="reactivate"):
        verify_membership_chain(
            LICENSE_ID, (reactivate_attempt,), trusted_anchor=snapshot_after_revoke
        )

    # Forged update signed by rogue device is rejected.
    rogue_member = _make_member(rogue)
    forged = sign_membership_update(
        identity=rogue,
        license_id=LICENSE_ID,
        revision=3,
        action="device_added",
        subject_activation_id=rogue_member.activation_id,
        members=(node_member, phone_member, rogue_member),
    )
    with pytest.raises(MembershipVerificationError, match="not an active member"):
        verify_membership_chain(LICENSE_ID, (forged,), trusted_anchor=snapshot)


@pytest.mark.parametrize("cipher", ["aes-256-gcm", "chacha20-poly1305"])
def test_e2ee_handshake_encryption_and_frame_tamper_replay_reorder_rejection(cipher):
    now = [1_760_000_000.0]
    node = P256DeviceIdentity.generate(device_tier="hardware")
    phone = P256DeviceIdentity.generate(device_tier="hardware")

    node_member = _make_member(node)
    phone_member = _make_member(phone)
    u1 = sign_membership_update(
        identity=node,
        license_id=LICENSE_ID,
        revision=1,
        action="bootstrap",
        subject_activation_id=node_member.activation_id,
        members=(node_member,),
    )
    u2 = sign_membership_update(
        identity=node,
        license_id=LICENSE_ID,
        revision=2,
        action="device_added",
        subject_activation_id=phone_member.activation_id,
        members=(node_member, phone_member),
    )
    membership = verify_membership_chain(LICENSE_ID, (u1, u2))

    initiator = E2EEHandshakeInitiator(
        identity=phone,
        membership=membership,
        session_id="sess-001",
        cipher=cipher,
        clock=lambda: now[0],
    )
    responder = E2EEHandshakeResponder(
        identity=node,
        membership=membership,
        session_id="sess-001",
        clock=lambda: now[0],
    )

    hello = initiator.create_hello()
    ack, node_session = responder.accept_hello(hello)
    phone_session = initiator.process_ack(ack)
    assert phone_session.session_binding == node_session.session_binding

    frame1 = phone_session.encrypt_frame(b'{"op":"node.status"}')
    frame2 = phone_session.encrypt_frame(b'{"op":"chats.list"}')
    frame3 = phone_session.encrypt_frame(b'{"op":"approvals.list"}')

    # Reordered frame (seq 2 before seq 1) must be rejected.
    with pytest.raises(ReplayOrOrderError):
        node_session.decrypt_frame(frame2)

    # Valid seq 1 succeeds.
    assert node_session.decrypt_frame(frame1) == b'{"op":"node.status"}'

    # Replaying seq 1 must be rejected.
    with pytest.raises(ReplayOrOrderError):
        node_session.decrypt_frame(frame1)

    # Tampered ciphertext on seq 2 must be rejected without advancing seq.
    tampered = json.loads(frame2.decode("utf-8"))
    ct = tampered["ct"]
    tampered["ct"] = ("A" if ct[0] != "A" else "B") + ct[1:]
    with pytest.raises(FrameAuthenticationError):
        node_session.decrypt_frame(json.dumps(tampered).encode("utf-8"))

    # Original untampered seq 2 still decrypts cleanly; skipping to seq 3 fails if seq 2 not read.
    assert node_session.decrypt_frame(frame2) == b'{"op":"chats.list"}'
    assert node_session.decrypt_frame(frame3) == b'{"op":"approvals.list"}'


def test_e2ee_handshake_rejects_unverified_rogue_peer():
    node = P256DeviceIdentity.generate(device_tier="hardware")
    rogue = P256DeviceIdentity.generate(device_tier="hardware")
    node_member = _make_member(node)
    u1 = sign_membership_update(
        identity=node,
        license_id=LICENSE_ID,
        revision=1,
        action="bootstrap",
        subject_activation_id=node_member.activation_id,
        members=(node_member,),
    )
    node_membership = verify_membership_chain(LICENSE_ID, (u1,))

    # Rogue builds a self-signed membership snapshot containing itself, mimicking a
    # compromised signaling server trying to inject a peer.
    rogue_member = _make_member(rogue)
    rogue_only = verify_membership_chain(
        LICENSE_ID,
        (
            sign_membership_update(
                identity=rogue,
                license_id=LICENSE_ID,
                revision=1,
                action="bootstrap",
                subject_activation_id=rogue_member.activation_id,
                members=(rogue_member,),
            ),
        ),
    )
    initiator = E2EEHandshakeInitiator(
        identity=rogue,
        membership=rogue_only,
        session_id="sess-rogue",
    )
    hello = HandshakeHello.from_dict(initiator.create_hello().to_dict())
    responder = E2EEHandshakeResponder(
        identity=node,
        membership=node_membership,
        session_id="sess-rogue",
    )
    with pytest.raises(PeerAuthenticationError, match="not an active verified mesh member"):
        responder.accept_hello(hello)


def test_replay_idempotency_guard_timestamp_window_and_24h_ulid_cache():
    now = [1_760_000_000.0]
    guard = ReplayIdempotencyGuard(clock=lambda: now[0])
    ulid = generate_ulid(int(now[0] * 1000))
    assert is_valid_ulid(ulid)
    assert not is_valid_ulid("not-a-ulid")

    # Outside ±5 min timestamp window is rejected.
    with pytest.raises(ReplayOrOrderError, match="window"):
        guard.check_request(
            device_id="dev-1",
            request_id=ulid,
            timestamp=now[0] - 301.0,
            payload_sha256="abc",
        )

    assert (
        guard.check_request(
            device_id="dev-1",
            request_id=ulid,
            timestamp=now[0],
            payload_sha256="hash-a",
        )
        is None
    )
    guard.record_response(
        device_id="dev-1",
        request_id=ulid,
        payload_sha256="hash-a",
        response={"ok": True, "run_id": "r1"},
    )

    # Exact duplicate returns cached response even after 1 hour.
    now[0] += 3600.0
    assert guard.check_request(
        device_id="dev-1",
        request_id=ulid,
        timestamp=now[0] - 3600.0,
        payload_sha256="hash-a",
    ) == {"ok": True, "run_id": "r1"}

    # Reusing the same ULID with a different payload hash is rejected.
    with pytest.raises(ReplayOrOrderError, match="different payload"):
        guard.check_request(
            device_id="dev-1",
            request_id=ulid,
            timestamp=now[0],
            payload_sha256="hash-b",
        )


def test_signed_tool_approval_binding():
    phone = P256DeviceIdentity.generate(device_tier="hardware")
    other = P256DeviceIdentity.generate(device_tier="hardware")
    payload = ApprovalSignaturePayload(
        approval_id="appr-1",
        call_id="call-1",
        run_id="run-1",
        target_node_id="node-a",
        device_id="dev-1",
        approval_nonce="nonce-xyz",
        tool_name="workspace.write_file",
        arguments_fingerprint="arg-fp",
        definition_fingerprint="def-fp",
        decision="approve",
        pending_expires_at=1_760_000_300,
        request_id=generate_ulid(),
    )
    signature = sign_tool_approval(phone, payload)

    assert verify_tool_approval(phone.public_key_spki_b64(), payload, signature)
    assert not verify_tool_approval(other.public_key_spki_b64(), payload, signature)

    wrong_nonce = ApprovalSignaturePayload(**{**payload.__dict__, "approval_nonce": "other-nonce"})
    wrong_node = ApprovalSignaturePayload(**{**payload.__dict__, "target_node_id": "node-b"})
    wrong_call = ApprovalSignaturePayload(**{**payload.__dict__, "call_id": "call-2"})
    wrong_id = ApprovalSignaturePayload(**{**payload.__dict__, "approval_id": "appr-2"})
    assert not verify_tool_approval(phone.public_key_spki_b64(), wrong_nonce, signature)
    assert not verify_tool_approval(phone.public_key_spki_b64(), wrong_node, signature)
    assert not verify_tool_approval(phone.public_key_spki_b64(), wrong_call, signature)
    assert not verify_tool_approval(phone.public_key_spki_b64(), wrong_id, signature)
