"""Cryptographic primitives for Geist's lightweight P2P mobile relay.

Implements:
- Pitchblend Cloud canonical P-256 SPKI device keys, RFC 9562 v8 activation
  UUID derivation, proof-of-possession (``pitchblend-sync-device-possession/v1``),
  signed membership snapshot verification (``pitchblend-sync-membership-update/v1``),
  and SignalR signaling envelope signatures (``pitchblend-sync-v1``).
- Zero-trust E2EE sessions over WebRTC DataChannels using ephemeral X25519 ECDH,
  HKDF-SHA256 key derivation, AES-256-GCM (or ChaCha20-Poly1305) transport AEAD,
  and mutual P-256 handshake transcript authentication pinned strictly to the
  locally verified Pitchblend membership snapshot.
- Explicit P-256 tool-approval signatures bound to ``(approval_id, call_id,
  target_node_id, approval_nonce, arguments_fingerprint, definition_fingerprint)``.
- Strict monotonic sequence checks, ±5 minute timestamp windows, and 24-hour
  ULID idempotency replay protection.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import struct
import tempfile
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, utils, x25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF


DeviceKeyTier = Literal["hardware", "software"]
MembershipDeviceState = Literal["active", "suspended", "revoked"]
MembershipAction = Literal["bootstrap", "device_added", "snapshot", "device_revoked"]
AeadCipherSuite = Literal["aes-256-gcm", "chacha20-poly1305"]
SyncPeerRole = Literal["offerer", "answerer"]

POSSESSION_DOMAIN = "pitchblend-sync-device-possession/v1"
MEMBERSHIP_DOMAIN = "pitchblend-sync-membership-update/v1"
ACTIVATION_ID_DOMAIN = "pitchblend-sync-activation-id/v1"
DEVICE_PROOF_DOMAIN = "pitchblend-sync-device-proof/v1"
SIGNALING_PROTOCOL_VERSION = "pitchblend-sync-v1"
E2EE_PROTOCOL_VERSION = "geist-remote-e2ee/v1"
APPROVAL_DOMAIN = "geist-relay/approval/v1"

MAX_TIMESTAMP_SKEW_SECONDS = 300.0
IDEMPOTENCY_TTL_SECONDS = 86_400.0
MAX_IDEMPOTENCY_ENTRIES = 10_000
MAX_SESSION_MESSAGES = 1 << 20
MAX_SESSION_LIFETIME_SECONDS = 3600.0

_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
_BASE64_RE = re.compile(r"^[A-Za-z0-9+/]+={0,2}$")
_BASE64URL_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_ULID_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_ULID_RE = re.compile(r"^[0-7][0-9A-HJKMNP-TV-Z]{25}$")
_STATE_RANK: dict[MembershipDeviceState, int] = {
    "active": 0,
    "suspended": 1,
    "revoked": 2,
}


class RelayCryptoError(ValueError):
    """Base error for relay cryptographic and protocol validation failures."""


class PeerAuthenticationError(RelayCryptoError):
    """Raised when a remote peer fails membership or handshake authentication."""


class FrameAuthenticationError(RelayCryptoError):
    """Raised when an encrypted DataChannel frame fails AEAD authentication."""


class ReplayOrOrderError(RelayCryptoError):
    """Raised on replayed, reordered, expired, or conflicting request frames."""


class MembershipVerificationError(RelayCryptoError):
    """Raised when a Pitchblend signed membership snapshot fails verification."""


def base64url_encode(data: bytes) -> str:
    """Encode bytes as canonical unpadded base64url."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def base64url_decode(value: str, *, max_length: int = 4096) -> bytes:
    """Decode strict canonical unpadded base64url text."""
    if not isinstance(value, str) or not value or len(value) > max_length:
        raise RelayCryptoError("Invalid base64url encoding")
    if "=" in value or not _BASE64URL_RE.fullmatch(value):
        raise RelayCryptoError("Non-canonical base64url encoding")
    remainder = len(value) % 4
    if remainder == 1:
        raise RelayCryptoError("Invalid base64url length")
    padded = value + ("=" * ((4 - remainder) % 4))
    try:
        decoded = base64.urlsafe_b64decode(padded.encode("ascii"))
    except ValueError as error:
        raise RelayCryptoError("Malformed base64url payload") from error
    if base64url_encode(decoded) != value:
        raise RelayCryptoError("Non-canonical base64url padding bits")
    return decoded


def normalize_uuid(value: str) -> str:
    """Validate and lowercase a canonical hyphenated UUID."""
    if not isinstance(value, str):
        raise RelayCryptoError("Identifier must be a UUID string")
    normalized = value.strip().lower()
    if not _UUID_RE.fullmatch(normalized):
        raise RelayCryptoError(f"Invalid UUID: {value!r}")
    return normalized


def encode_fields(*values: str) -> bytes:
    """Encode strings with 4-byte big-endian UTF-8 lengths matching Pitchblend Cloud."""
    parts: list[bytes] = []
    for value in values:
        encoded = value.encode("utf-8")
        parts.append(struct.pack(">I", len(encoded)))
        parts.append(encoded)
    return b"".join(parts)


def hash_fields(*values: str) -> str:
    """Return unpadded base64url SHA-256 over length-prefixed UTF-8 fields."""
    return base64url_encode(hashlib.sha256(encode_fields(*values)).digest())


def validate_canonical_p256_spki(
    public_key_b64: str,
) -> tuple[ec.EllipticCurvePublicKey, bytes, str]:
    """Validate canonical standard-base64 P-256 SPKI and return ``(key, der, thumbprint)``."""
    if (
        not isinstance(public_key_b64, str)
        or not public_key_b64
        or len(public_key_b64) > 512
        or not _BASE64_RE.fullmatch(public_key_b64)
    ):
        raise RelayCryptoError("Public key must be canonical base64")
    try:
        der_bytes = base64.b64decode(public_key_b64.encode("ascii"), validate=True)
    except ValueError as error:
        raise RelayCryptoError("Malformed base64 SPKI public key") from error
    if not der_bytes or base64.b64encode(der_bytes).decode("ascii") != public_key_b64:
        raise RelayCryptoError("Public key is not canonical base64")
    try:
        loaded = serialization.load_der_public_key(der_bytes)
    except ValueError as error:
        raise RelayCryptoError("Invalid DER SubjectPublicKeyInfo") from error
    if not isinstance(loaded, ec.EllipticCurvePublicKey) or not isinstance(
        loaded.curve, ec.SECP256R1
    ):
        raise RelayCryptoError("Public key must be a P-256 (SECP256R1) ECDSA key")
    canonical_der = loaded.public_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    if canonical_der != der_bytes:
        raise RelayCryptoError("P-256 SPKI encoding is not canonical")
    thumbprint = base64url_encode(hashlib.sha256(der_bytes).digest())
    return loaded, der_bytes, thumbprint


def derive_activation_id(license_id: str, public_key_thumbprint: str) -> str:
    """Derive Pitchblend's stable RFC 9562 v8 activation UUID."""
    normalized_license = normalize_uuid(license_id)
    base64url_decode(public_key_thumbprint, max_length=64)
    digest = hashlib.sha256(
        encode_fields(ACTIVATION_ID_DOMAIN, normalized_license, public_key_thumbprint)
    ).digest()
    raw = bytearray(digest[:16])
    raw[6] = (raw[6] & 0x0F) | 0x80
    raw[8] = (raw[8] & 0x3F) | 0x80
    hex_str = raw.hex()
    return normalize_uuid(
        f"{hex_str[0:8]}-{hex_str[8:12]}-{hex_str[12:16]}-{hex_str[16:20]}-{hex_str[20:32]}"
    )


def _der_to_p1363(der_signature: bytes) -> bytes:
    r, s = utils.decode_dss_signature(der_signature)
    return r.to_bytes(32, "big") + s.to_bytes(32, "big")


def _p1363_to_der(raw_signature: bytes) -> bytes:
    if len(raw_signature) != 64:
        raise RelayCryptoError("IEEE P1363 P-256 signature must be 64 bytes")
    r = int.from_bytes(raw_signature[:32], "big")
    s = int.from_bytes(raw_signature[32:], "big")
    return utils.encode_dss_signature(r, s)


def verify_p1363_signature(
    public_key_b64: str,
    data: bytes,
    signature_b64url: str,
) -> bool:
    """Verify an ECDSA P-256 SHA-256 signature encoded in 64-byte IEEE P1363 base64url."""
    try:
        public_key, _, _ = validate_canonical_p256_spki(public_key_b64)
        raw_sig = base64url_decode(signature_b64url, max_length=128)
        der_sig = _p1363_to_der(raw_sig)
        public_key.verify(der_sig, data, ec.ECDSA(hashes.SHA256()))
        return True
    except (RelayCryptoError, InvalidSignature, ValueError):
        return False


class P256DeviceIdentity:
    """Local or test P-256 device identity compatible with Pitchblend Cloud sync."""

    def __init__(
        self,
        private_key: ec.EllipticCurvePrivateKey,
        *,
        device_tier: DeviceKeyTier = "hardware",
    ) -> None:
        if not isinstance(private_key.curve, ec.SECP256R1):
            raise RelayCryptoError("Device identity requires a P-256 private key")
        self._private_key = private_key
        self.device_tier: DeviceKeyTier = device_tier

    @classmethod
    def generate(cls, *, device_tier: DeviceKeyTier = "hardware") -> P256DeviceIdentity:
        """Generate a fresh P-256 device keypair."""
        return cls(ec.generate_private_key(ec.SECP256R1()), device_tier=device_tier)

    @classmethod
    def from_pkcs8_pem(
        cls,
        pem_bytes: bytes,
        *,
        device_tier: DeviceKeyTier = "hardware",
    ) -> P256DeviceIdentity:
        """Load a P-256 identity from PKCS#8 PEM bytes."""
        loaded = serialization.load_pem_private_key(pem_bytes, password=None)
        if not isinstance(loaded, ec.EllipticCurvePrivateKey):
            raise RelayCryptoError("Expected an EC private key")
        return cls(loaded, device_tier=device_tier)

    @classmethod
    def load_or_create(
        cls,
        directory: Path,
        *,
        filename: str = "device-identity.pem",
        device_tier: DeviceKeyTier = "hardware",
    ) -> P256DeviceIdentity:
        """Load an existing node P-256 identity from ``directory`` or atomically create one."""
        directory.mkdir(parents=True, exist_ok=True)
        os.chmod(directory, 0o700)
        key_path = directory / filename
        if key_path.is_file():
            return cls.from_pkcs8_pem(key_path.read_bytes(), device_tier=device_tier)
        identity = cls.generate(device_tier=device_tier)
        fd, tmp_name = tempfile.mkstemp(prefix=".identity-", dir=str(directory))
        try:
            fchmod = getattr(os, "fchmod", None)
            if fchmod is not None:
                fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(identity.to_pkcs8_pem())
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, key_path)
            if os.name != "nt":
                os.chmod(key_path, 0o600)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return identity

    def to_pkcs8_pem(self) -> bytes:
        """Serialize the private key as unencrypted PKCS#8 PEM for private-file storage."""
        return self._private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )

    def public_key_spki_der(self) -> bytes:
        """Return canonical DER SubjectPublicKeyInfo bytes."""
        return self._private_key.public_key().public_bytes(
            encoding=serialization.Encoding.DER,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )

    def public_key_spki_b64(self) -> str:
        """Return canonical standard-base64 SPKI matching Pitchblend Cloud APIs."""
        return base64.b64encode(self.public_key_spki_der()).decode("ascii")

    def public_key_thumbprint(self) -> str:
        """Return unpadded base64url SHA-256 thumbprint of the canonical SPKI DER."""
        return base64url_encode(hashlib.sha256(self.public_key_spki_der()).digest())

    def activation_id(self, license_id: str) -> str:
        """Derive this device's stable RFC 9562 v8 activation UUID for ``license_id``."""
        return derive_activation_id(license_id, self.public_key_thumbprint())

    def sign_p1363(self, data: bytes) -> str:
        """Sign ``data`` with ECDSA P-256 SHA-256 and return IEEE P1363 base64url."""
        der_sig = self._private_key.sign(data, ec.ECDSA(hashes.SHA256()))
        return base64url_encode(_der_to_p1363(der_sig))


def create_possession_proof(identity: P256DeviceIdentity, license_id: str) -> str:
    """Create a ``pitchblend-sync-device-possession/v1`` proof signature."""
    normalized_license = normalize_uuid(license_id)
    payload = encode_fields(
        POSSESSION_DOMAIN,
        normalized_license,
        identity.public_key_thumbprint(),
    )
    return identity.sign_p1363(payload)


def verify_possession_proof(
    public_key_b64: str,
    license_id: str,
    signature_b64url: str,
) -> bool:
    """Verify a ``pitchblend-sync-device-possession/v1`` proof signature."""
    try:
        normalized_license = normalize_uuid(license_id)
        _, _, thumbprint = validate_canonical_p256_spki(public_key_b64)
    except RelayCryptoError:
        return False
    payload = encode_fields(POSSESSION_DOMAIN, normalized_license, thumbprint)
    return verify_p1363_signature(public_key_b64, payload, signature_b64url)


@dataclass(frozen=True)
class MembershipMember:
    """One device entry in a Pitchblend signed mesh membership snapshot."""

    activation_id: str
    public_key_thumbprint: str
    public_key: str
    state: MembershipDeviceState
    device_tier: DeviceKeyTier = "software"

    def normalized(self, *, license_id: str) -> MembershipMember:
        """Validate canonical key/thumbprint/activation ID binding and return normalized copy."""
        act_id = normalize_uuid(self.activation_id)
        _, _, expected_thumbprint = validate_canonical_p256_spki(self.public_key)
        if not hmac.compare_digest(expected_thumbprint, self.public_key_thumbprint):
            raise MembershipVerificationError("Member public key thumbprint mismatch")
        expected_act = derive_activation_id(license_id, expected_thumbprint)
        if not hmac.compare_digest(expected_act, act_id):
            raise MembershipVerificationError("Member activationId does not match SPKI/license")
        if self.state not in _STATE_RANK:
            raise MembershipVerificationError(f"Invalid member state: {self.state!r}")
        if self.device_tier not in ("hardware", "software"):
            raise MembershipVerificationError(f"Invalid member device tier: {self.device_tier!r}")
        return MembershipMember(
            activation_id=act_id,
            public_key_thumbprint=expected_thumbprint,
            public_key=self.public_key,
            state=self.state,
            device_tier=self.device_tier,
        )

    def same_identity(self, other: MembershipMember) -> bool:
        """Return True if two entries describe the exact same device key identity."""
        return (
            self.activation_id == other.activation_id
            and hmac.compare_digest(self.public_key_thumbprint, other.public_key_thumbprint)
            and hmac.compare_digest(self.public_key, other.public_key)
        )


@dataclass(frozen=True)
class MembershipUpdate:
    """Signed Pitchblend membership transition (``pitchblend-sync-membership-update/v1``)."""

    sync_license_id: str
    revision: int
    action: MembershipAction
    signer_activation_id: str
    subject_activation_id: str | None
    snapshot_digest: str
    signature: str
    members: tuple[MembershipMember, ...]


def hash_membership_snapshot(members: Iterable[MembershipMember]) -> str:
    """Compute Pitchblend's canonical base64url SHA-256 membership snapshot digest."""
    ordered = sorted(members, key=lambda item: item.activation_id.lower())
    fields: list[str] = ["membership-snapshot"]
    for member in ordered:
        fields.extend(
            (
                normalize_uuid(member.activation_id),
                member.public_key_thumbprint,
                member.public_key,
                member.state,
            )
        )
    return hash_fields(*fields)


def _membership_canonical_bytes(
    *,
    license_id: str,
    revision: int,
    action: MembershipAction,
    signer_activation_id: str,
    subject_activation_id: str | None,
    snapshot_digest: str,
) -> bytes:
    return encode_fields(
        MEMBERSHIP_DOMAIN,
        normalize_uuid(license_id),
        str(revision),
        action,
        normalize_uuid(signer_activation_id),
        normalize_uuid(subject_activation_id) if subject_activation_id else "",
        snapshot_digest,
    )


def sign_membership_update(
    *,
    identity: P256DeviceIdentity,
    license_id: str,
    revision: int,
    action: MembershipAction,
    subject_activation_id: str | None,
    members: Iterable[MembershipMember],
) -> MembershipUpdate:
    """Construct and sign a ``pitchblend-sync-membership-update/v1`` record."""
    normalized_license = normalize_uuid(license_id)
    if revision < 1:
        raise MembershipVerificationError("Membership revision must be >= 1")
    normalized_members = tuple(
        sorted(
            (member.normalized(license_id=normalized_license) for member in members),
            key=lambda item: item.activation_id,
        )
    )
    signer_id = identity.activation_id(normalized_license)
    normalized_subject = (
        normalize_uuid(subject_activation_id) if subject_activation_id is not None else None
    )
    digest = hash_membership_snapshot(normalized_members)
    canonical = _membership_canonical_bytes(
        license_id=normalized_license,
        revision=revision,
        action=action,
        signer_activation_id=signer_id,
        subject_activation_id=normalized_subject,
        snapshot_digest=digest,
    )
    signature = identity.sign_p1363(canonical)
    return MembershipUpdate(
        sync_license_id=normalized_license,
        revision=revision,
        action=action,
        signer_activation_id=signer_id,
        subject_activation_id=normalized_subject,
        snapshot_digest=digest,
        signature=signature,
        members=normalized_members,
    )


class VerifiedMembershipSnapshot:
    """Locally verified Pitchblend mesh membership state with immediate revocation support."""

    def __init__(
        self,
        *,
        license_id: str,
        revision: int,
        members: Mapping[str, MembershipMember],
    ) -> None:
        self.license_id = normalize_uuid(license_id)
        self.revision = revision
        self._members: dict[str, MembershipMember] = dict(members)

    @property
    def members(self) -> dict[str, MembershipMember]:
        """Return a shallow copy of current membership entries keyed by activation ID."""
        return dict(self._members)

    def get_member(self, activation_id: str) -> MembershipMember | None:
        """Look up a member by activation ID regardless of state."""
        try:
            normalized = normalize_uuid(activation_id)
        except RelayCryptoError:
            return None
        return self._members.get(normalized)

    def get_active_member(self, activation_id: str) -> MembershipMember | None:
        """Return the member only if it is currently ``active`` in this verified snapshot."""
        member = self.get_member(activation_id)
        if member is None or member.state != "active":
            return None
        return member

    def is_active(self, activation_id: str) -> bool:
        """Return True iff ``activation_id`` is an active verified mesh member."""
        return self.get_active_member(activation_id) is not None

    def set_device_tier(self, activation_id: str, device_tier: DeviceKeyTier) -> None:
        """Record local hardware/software key tier metadata for an enrolled member."""
        normalized = normalize_uuid(activation_id)
        existing = self._members.get(normalized)
        if existing is None:
            raise MembershipVerificationError("Cannot set tier for unknown member")
        self._members[normalized] = MembershipMember(
            activation_id=existing.activation_id,
            public_key_thumbprint=existing.public_key_thumbprint,
            public_key=existing.public_key,
            state=existing.state,
            device_tier=device_tier,
        )

    def apply_revocation(self, activation_id: str) -> bool:
        """Immediately revoke a device locally; returns True if an existing member changed."""
        normalized = normalize_uuid(activation_id)
        existing = self._members.get(normalized)
        if existing is None:
            return False
        if existing.state == "revoked":
            return False
        self._members[normalized] = MembershipMember(
            activation_id=existing.activation_id,
            public_key_thumbprint=existing.public_key_thumbprint,
            public_key=existing.public_key,
            state="revoked",
            device_tier=existing.device_tier,
        )
        return True

    def reconcile_cloud_states(self, cloud_states: Mapping[str, MembershipDeviceState]) -> None:
        """Apply strictly more-restrictive cloud device states (cloud can only reduce trust)."""
        for activation_id, cloud_state in cloud_states.items():
            normalized = normalize_uuid(activation_id)
            if cloud_state not in _STATE_RANK:
                raise MembershipVerificationError(f"Invalid cloud state: {cloud_state!r}")
            existing = self._members.get(normalized)
            if existing is None:
                raise MembershipVerificationError(
                    "Cloud returned a device outside verified signed membership"
                )
            if _STATE_RANK[cloud_state] > _STATE_RANK[existing.state]:
                self._members[normalized] = MembershipMember(
                    activation_id=existing.activation_id,
                    public_key_thumbprint=existing.public_key_thumbprint,
                    public_key=existing.public_key,
                    state=cloud_state,
                    device_tier=existing.device_tier,
                )


def verify_membership_chain(
    license_id: str,
    updates: Iterable[MembershipUpdate],
    *,
    trusted_anchor: VerifiedMembershipSnapshot | None = None,
) -> VerifiedMembershipSnapshot:
    """Verify a monotonic chain of Pitchblend signed membership updates."""
    normalized_license = normalize_uuid(license_id)
    if trusted_anchor is not None:
        if trusted_anchor.license_id != normalized_license:
            raise MembershipVerificationError("Trusted anchor belongs to a different license")
        previous: dict[str, MembershipMember] = trusted_anchor.members
        current_revision = trusted_anchor.revision
    else:
        previous = {}
        current_revision = 0

    for update in updates:
        if normalize_uuid(update.sync_license_id) != normalized_license:
            raise MembershipVerificationError("Membership update license ID mismatch")
        if update.revision != current_revision + 1:
            raise MembershipVerificationError(
                f"Expected membership revision {current_revision + 1}, got {update.revision}"
            )
        if not update.members or len(update.members) > 256:
            raise MembershipVerificationError("Membership update member list is empty or oversized")

        normalized_members: dict[str, MembershipMember] = {}
        for raw_member in update.members:
            normalized = raw_member.normalized(license_id=normalized_license)
            if normalized.activation_id in normalized_members:
                raise MembershipVerificationError("Duplicate activationId in membership snapshot")
            # Preserve locally-known device_tier metadata when member persists.
            if normalized.activation_id in previous:
                normalized = MembershipMember(
                    activation_id=normalized.activation_id,
                    public_key_thumbprint=normalized.public_key_thumbprint,
                    public_key=normalized.public_key,
                    state=normalized.state,
                    device_tier=previous[normalized.activation_id].device_tier,
                )
            normalized_members[normalized.activation_id] = normalized

        expected_digest = hash_membership_snapshot(normalized_members.values())
        if not hmac.compare_digest(expected_digest, update.snapshot_digest):
            raise MembershipVerificationError("Membership snapshot digest mismatch")

        signer_id = normalize_uuid(update.signer_activation_id)
        if current_revision == 0:
            if update.action != "bootstrap" or len(normalized_members) != 1:
                raise MembershipVerificationError(
                    "Initial membership revision must be a single-device bootstrap"
                )
            signer = normalized_members.get(signer_id)
            if signer is None or signer.state != "active":
                raise MembershipVerificationError("Bootstrap signer must be the active member")
        else:
            signer = previous.get(signer_id)
            if signer is None or signer.state != "active":
                raise MembershipVerificationError(
                    "Membership update signer is not an active member of prior snapshot"
                )

        canonical = _membership_canonical_bytes(
            license_id=normalized_license,
            revision=update.revision,
            action=update.action,
            signer_activation_id=signer_id,
            subject_activation_id=update.subject_activation_id,
            snapshot_digest=update.snapshot_digest,
        )
        if not verify_p1363_signature(signer.public_key, canonical, update.signature):
            raise MembershipVerificationError(
                "Membership update P-256 signature verification failed"
            )

        for prior_id, prior_member in previous.items():
            retained = normalized_members.get(prior_id)
            if retained is None or not prior_member.same_identity(retained):
                raise MembershipVerificationError(
                    "Membership update removed or replaced an enrolled device identity"
                )
            if prior_member.state == "revoked" and retained.state != "revoked":
                raise MembershipVerificationError(
                    "Membership update attempted to reactivate a revoked device"
                )

        expected_added = 1 if update.action in {"bootstrap", "device_added"} else 0
        if len(normalized_members) != len(previous) + expected_added:
            raise MembershipVerificationError(
                "Membership update added or removed an unexpected number of devices"
            )
        if update.action == "device_added" and (
            update.subject_activation_id is None
            or normalize_uuid(update.subject_activation_id) in previous
            or normalize_uuid(update.subject_activation_id) not in normalized_members
        ):
            raise MembershipVerificationError(
                "device_added update did not add exactly its declared subject"
            )
        if update.action == "device_revoked":
            if update.subject_activation_id is None:
                raise MembershipVerificationError("device_revoked update missing subject")
            revoked_subject = normalized_members.get(normalize_uuid(update.subject_activation_id))
            if revoked_subject is None or revoked_subject.state != "revoked":
                raise MembershipVerificationError(
                    "device_revoked update did not mark its declared subject revoked"
                )

        previous = normalized_members
        current_revision = update.revision

    if current_revision == 0:
        raise MembershipVerificationError("No membership updates verified")
    return VerifiedMembershipSnapshot(
        license_id=normalized_license,
        revision=current_revision,
        members=previous,
    )


def sign_ticket_proof(
    identity: P256DeviceIdentity,
    *,
    activation_id: str,
    challenge_id: str,
    nonce_b64url: str,
) -> str:
    """Sign a Pitchblend ``/api/sync/tickets`` device proof challenge."""
    nonce_bytes = base64url_decode(nonce_b64url, max_length=128)
    nonce_digest = base64url_encode(hashlib.sha256(nonce_bytes).digest())
    message = "\n".join(
        (
            DEVICE_PROOF_DOMAIN,
            "ticket",
            normalize_uuid(activation_id),
            normalize_uuid(challenge_id),
            nonce_digest,
        )
    ).encode("utf-8")
    return identity.sign_p1363(message)


def verify_ticket_proof(
    public_key_b64: str,
    *,
    activation_id: str,
    challenge_id: str,
    nonce_b64url: str,
    signature_b64url: str,
) -> bool:
    """Verify a Pitchblend ``/api/sync/tickets`` device proof challenge."""
    try:
        nonce_bytes = base64url_decode(nonce_b64url, max_length=128)
        nonce_digest = base64url_encode(hashlib.sha256(nonce_bytes).digest())
        message = "\n".join(
            (
                DEVICE_PROOF_DOMAIN,
                "ticket",
                normalize_uuid(activation_id),
                normalize_uuid(challenge_id),
                nonce_digest,
            )
        ).encode("utf-8")
    except RelayCryptoError:
        return False
    return verify_p1363_signature(public_key_b64, message, signature_b64url)


def read_jwt_jti(ticket_jwt: str) -> str:
    """Extract and validate ``jti`` from a compact three-segment JWT ticket."""
    parts = ticket_jwt.split(".")
    if len(parts) != 3 or any(not _BASE64URL_RE.fullmatch(part) for part in parts):
        raise RelayCryptoError("Sync ticket is not a valid compact JWT")
    payload_bytes = base64url_decode(parts[1], max_length=16 * 1024)
    try:
        payload = json.loads(payload_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RelayCryptoError("Sync ticket payload is not valid JSON") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("jti"), str):
        raise RelayCryptoError("Sync ticket missing jti claim")
    jti = str(payload["jti"])
    base64url_decode(jti, max_length=64)
    return jti


def sign_hub_connect_proof(
    identity: P256DeviceIdentity,
    *,
    activation_id: str,
    ticket_jwt: str,
    hub_path: str = "/hubs/sync",
) -> str:
    """Sign the ``X-Pitchblend-Device-Proof`` header for ``GET /hubs/sync`` WebSocket upgrade."""
    jti = read_jwt_jti(ticket_jwt)
    ticket_digest = base64url_encode(hashlib.sha256(ticket_jwt.encode("ascii")).digest())
    message = "\n".join(
        (
            DEVICE_PROOF_DOMAIN,
            "hub-connect",
            normalize_uuid(activation_id),
            jti,
            ticket_digest,
            "GET",
            hub_path,
        )
    ).encode("utf-8")
    return identity.sign_p1363(message)


def hash_session_description(sdp: str) -> str:
    """Compute Pitchblend's canonical signaling payload hash for an SDP description."""
    return hash_fields("session-description", sdp)


def hash_ice_candidate(
    candidate: str,
    *,
    sdp_mid: str | None = None,
    sdp_mline_index: int | None = None,
    username_fragment: str | None = None,
) -> str:
    """Compute Pitchblend's canonical signaling payload hash for an ICE candidate."""
    return hash_fields(
        "ice-candidate",
        candidate,
        sdp_mid or "",
        "" if sdp_mline_index is None else str(sdp_mline_index),
        username_fragment or "",
    )


def hash_transcript_confirmation(transcript_hash: str) -> str:
    """Compute Pitchblend's canonical payload hash for transcript confirmation."""
    return hash_fields("confirm-transcript", transcript_hash)


def hash_session_control(operation: str) -> str:
    """Compute Pitchblend's canonical payload hash for session control messages."""
    return hash_fields("session-control", operation)


def sign_signaling_envelope(
    identity: P256DeviceIdentity,
    *,
    session_id: str,
    role: SyncPeerRole,
    sequence: int,
    message_type: str,
    payload_hash: str,
) -> str:
    """Sign a ``pitchblend-sync-v1`` SignalR signaling envelope."""
    canonical = encode_fields(
        SIGNALING_PROTOCOL_VERSION,
        session_id,
        role,
        str(sequence),
        message_type,
        payload_hash,
    )
    return identity.sign_p1363(canonical)


def verify_signaling_envelope(
    public_key_b64: str,
    *,
    session_id: str,
    role: SyncPeerRole,
    sequence: int,
    message_type: str,
    payload_hash: str,
    signature_b64url: str,
) -> bool:
    """Verify a ``pitchblend-sync-v1`` SignalR signaling envelope signature."""
    canonical = encode_fields(
        SIGNALING_PROTOCOL_VERSION,
        session_id,
        role,
        str(sequence),
        message_type,
        payload_hash,
    )
    return verify_p1363_signature(public_key_b64, canonical, signature_b64url)


# ---------------------------------------------------------------------------
# Zero-trust E2EE session over DataChannel (ephemeral X25519 + HKDF + AEAD)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HandshakeHello:
    """Initiator E2EE handshake message signed by initiator's P-256 device key."""

    version: str
    session_id: str
    license_id: str
    activation_id: str
    x25519_pub: str
    nonce: str
    cipher: AeadCipherSuite
    timestamp: int
    signature: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "t": "hs_hello",
            "version": self.version,
            "session_id": self.session_id,
            "license_id": self.license_id,
            "activation_id": self.activation_id,
            "x25519_pub": self.x25519_pub,
            "nonce": self.nonce,
            "cipher": self.cipher,
            "timestamp": self.timestamp,
            "signature": self.signature,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> HandshakeHello:
        if raw.get("t") != "hs_hello":
            raise PeerAuthenticationError("Expected hs_hello handshake frame")
        cipher = raw.get("cipher")
        if cipher not in ("aes-256-gcm", "chacha20-poly1305"):
            raise PeerAuthenticationError("Unsupported E2EE cipher suite")
        timestamp = raw.get("timestamp")
        if not isinstance(timestamp, int) or isinstance(timestamp, bool):
            raise PeerAuthenticationError("Handshake timestamp must be an integer")
        return cls(
            version=str(raw.get("version", "")),
            session_id=str(raw.get("session_id", "")),
            license_id=normalize_uuid(str(raw.get("license_id", ""))),
            activation_id=normalize_uuid(str(raw.get("activation_id", ""))),
            x25519_pub=str(raw.get("x25519_pub", "")),
            nonce=str(raw.get("nonce", "")),
            cipher=cipher,
            timestamp=timestamp,
            signature=str(raw.get("signature", "")),
        )


@dataclass(frozen=True)
class HandshakeAck:
    """Responder E2EE handshake response signed over the full mutual transcript."""

    version: str
    session_id: str
    license_id: str
    activation_id: str
    x25519_pub: str
    nonce: str
    cipher: AeadCipherSuite
    timestamp: int
    signature: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "t": "hs_ack",
            "version": self.version,
            "session_id": self.session_id,
            "license_id": self.license_id,
            "activation_id": self.activation_id,
            "x25519_pub": self.x25519_pub,
            "nonce": self.nonce,
            "cipher": self.cipher,
            "timestamp": self.timestamp,
            "signature": self.signature,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> HandshakeAck:
        if raw.get("t") != "hs_ack":
            raise PeerAuthenticationError("Expected hs_ack handshake frame")
        cipher = raw.get("cipher")
        if cipher not in ("aes-256-gcm", "chacha20-poly1305"):
            raise PeerAuthenticationError("Unsupported E2EE cipher suite")
        timestamp = raw.get("timestamp")
        if not isinstance(timestamp, int) or isinstance(timestamp, bool):
            raise PeerAuthenticationError("Handshake timestamp must be an integer")
        return cls(
            version=str(raw.get("version", "")),
            session_id=str(raw.get("session_id", "")),
            license_id=normalize_uuid(str(raw.get("license_id", ""))),
            activation_id=normalize_uuid(str(raw.get("activation_id", ""))),
            x25519_pub=str(raw.get("x25519_pub", "")),
            nonce=str(raw.get("nonce", "")),
            cipher=cipher,
            timestamp=timestamp,
            signature=str(raw.get("signature", "")),
        )


def _hello_transcript_bytes(
    *,
    version: str,
    session_id: str,
    license_id: str,
    activation_id: str,
    x25519_pub: str,
    nonce: str,
    cipher: AeadCipherSuite,
    timestamp: int,
) -> bytes:
    return encode_fields(
        version,
        "hello",
        session_id,
        normalize_uuid(license_id),
        normalize_uuid(activation_id),
        x25519_pub,
        nonce,
        cipher,
        str(timestamp),
    )


def _full_transcript_bytes(
    *,
    hello: HandshakeHello,
    responder_activation_id: str,
    responder_x25519_pub: str,
    responder_nonce: str,
    responder_timestamp: int,
) -> bytes:
    return encode_fields(
        hello.version,
        "ack",
        hello.session_id,
        hello.license_id,
        hello.activation_id,
        hello.x25519_pub,
        hello.nonce,
        hello.cipher,
        str(hello.timestamp),
        normalize_uuid(responder_activation_id),
        responder_x25519_pub,
        responder_nonce,
        str(responder_timestamp),
    )


def _make_aead(cipher: AeadCipherSuite, key: bytes) -> AESGCM | ChaCha20Poly1305:
    if cipher == "aes-256-gcm":
        return AESGCM(key)
    if cipher == "chacha20-poly1305":
        return ChaCha20Poly1305(key)
    raise RelayCryptoError(f"Unsupported cipher suite: {cipher!r}")


class E2EESession:
    """Authenticated, ordered, forward-secret DataChannel encryption session."""

    def __init__(
        self,
        *,
        session_id: str,
        license_id: str,
        local_activation_id: str,
        peer_activation_id: str,
        cipher: AeadCipherSuite,
        send_key: bytes,
        recv_key: bytes,
        send_iv_prefix: bytes,
        recv_iv_prefix: bytes,
        session_binding: bytes,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.session_id = session_id
        self.license_id = normalize_uuid(license_id)
        self.local_activation_id = normalize_uuid(local_activation_id)
        self.peer_activation_id = normalize_uuid(peer_activation_id)
        self.cipher = cipher
        self._send_aead = _make_aead(cipher, send_key)
        self._recv_aead = _make_aead(cipher, recv_key)
        self._send_iv_prefix = send_iv_prefix
        self._recv_iv_prefix = recv_iv_prefix
        self.session_binding = session_binding
        self._clock = clock
        self.created_at = self._clock()
        self._send_seq = 0
        self._expected_recv_seq = 1
        self._closed = False

    def close(self) -> None:
        """Close this E2EE session so no further frames can be encrypted or decrypted."""
        self._closed = True

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def send_seq(self) -> int:
        return self._send_seq

    @property
    def expected_recv_seq(self) -> int:
        return self._expected_recv_seq

    def _check_alive(self) -> None:
        if self._closed:
            raise FrameAuthenticationError("E2EE session is closed")
        if (self._clock() - self.created_at) > MAX_SESSION_LIFETIME_SECONDS:
            self._closed = True
            raise FrameAuthenticationError("E2EE session expired; rekey required")

    def _frame_aad(self, *, sender_id: str, receiver_id: str, seq: int) -> bytes:
        return encode_fields(
            "geist-remote-frame/v1",
            self.session_id,
            self.license_id,
            sender_id,
            receiver_id,
            str(seq),
        )

    def encrypt_frame(self, plaintext: bytes) -> bytes:
        """Encrypt ``plaintext`` into an authenticated, sequenced wire frame."""
        self._check_alive()
        if self._send_seq >= MAX_SESSION_MESSAGES:
            self._closed = True
            raise FrameAuthenticationError("E2EE session message limit reached; rekey required")
        self._send_seq += 1
        seq = self._send_seq
        nonce = self._send_iv_prefix + struct.pack(">Q", seq)
        aad = self._frame_aad(
            sender_id=self.local_activation_id,
            receiver_id=self.peer_activation_id,
            seq=seq,
        )
        ciphertext = self._send_aead.encrypt(nonce, plaintext, aad)
        frame = {
            "v": 1,
            "sid": self.session_id,
            "seq": seq,
            "ct": base64url_encode(ciphertext),
        }
        return json.dumps(frame, separators=(",", ":"), sort_keys=True).encode("utf-8")

    def decrypt_frame(self, raw_frame: bytes) -> bytes:
        """Authenticate and decrypt a sequenced wire frame, rejecting replays/reordering."""
        self._check_alive()
        try:
            parsed = json.loads(raw_frame.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise FrameAuthenticationError("Malformed E2EE wire frame") from error
        if not isinstance(parsed, dict):
            raise FrameAuthenticationError("E2EE frame must be a JSON object")
        if parsed.get("v") != 1 or parsed.get("sid") != self.session_id:
            raise FrameAuthenticationError("E2EE frame version or session mismatch")
        seq = parsed.get("seq")
        if not isinstance(seq, int) or isinstance(seq, bool) or seq < 1:
            raise FrameAuthenticationError("E2EE frame sequence must be a positive integer")
        if seq != self._expected_recv_seq:
            raise ReplayOrOrderError(
                f"Expected frame seq {self._expected_recv_seq}, received {seq}"
            )
        ct_raw = parsed.get("ct")
        if not isinstance(ct_raw, str):
            raise FrameAuthenticationError("Missing ciphertext in E2EE frame")
        try:
            ciphertext = base64url_decode(ct_raw, max_length=1024 * 1024)
        except RelayCryptoError as error:
            raise FrameAuthenticationError("Invalid base64url ciphertext") from error
        nonce = self._recv_iv_prefix + struct.pack(">Q", seq)
        aad = self._frame_aad(
            sender_id=self.peer_activation_id,
            receiver_id=self.local_activation_id,
            seq=seq,
        )
        try:
            plaintext = self._recv_aead.decrypt(nonce, ciphertext, aad)
        except InvalidTag as error:
            raise FrameAuthenticationError("E2EE AEAD authentication tag mismatch") from error
        self._expected_recv_seq += 1
        return plaintext


def _derive_session_material(
    *,
    shared_secret: bytes,
    transcript_hash: bytes,
) -> tuple[bytes, bytes, bytes, bytes, bytes]:
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32 + 32 + 4 + 4 + 32,
        salt=transcript_hash,
        info=b"geist-remote-e2ee/v1|keys",
    )
    material = hkdf.derive(shared_secret)
    init_to_resp_key = material[0:32]
    resp_to_init_key = material[32:64]
    init_to_resp_iv = material[64:68]
    resp_to_init_iv = material[68:72]
    session_binding = material[72:104]
    return (
        init_to_resp_key,
        resp_to_init_key,
        init_to_resp_iv,
        resp_to_init_iv,
        session_binding,
    )


class E2EEHandshakeInitiator:
    """Initiator side of the mutual P-256 + ephemeral X25519 DataChannel handshake."""

    def __init__(
        self,
        *,
        identity: P256DeviceIdentity,
        membership: VerifiedMembershipSnapshot,
        session_id: str,
        cipher: AeadCipherSuite = "aes-256-gcm",
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._identity = identity
        self._membership = membership
        self._session_id = session_id
        self._cipher: AeadCipherSuite = cipher
        self._clock = clock
        self._ephemeral_private = x25519.X25519PrivateKey.generate()
        self._hello: HandshakeHello | None = None

    def create_hello(self) -> HandshakeHello:
        """Create a signed ``HandshakeHello`` to transmit first over the DataChannel."""
        activation_id = self._identity.activation_id(self._membership.license_id)
        if not self._membership.is_active(activation_id):
            raise PeerAuthenticationError("Local device is not active in verified membership")
        x25519_pub_bytes = self._ephemeral_private.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        x25519_pub = base64url_encode(x25519_pub_bytes)
        nonce = base64url_encode(secrets.token_bytes(32))
        timestamp = int(self._clock())
        transcript = _hello_transcript_bytes(
            version=E2EE_PROTOCOL_VERSION,
            session_id=self._session_id,
            license_id=self._membership.license_id,
            activation_id=activation_id,
            x25519_pub=x25519_pub,
            nonce=nonce,
            cipher=self._cipher,
            timestamp=timestamp,
        )
        signature = self._identity.sign_p1363(transcript)
        self._hello = HandshakeHello(
            version=E2EE_PROTOCOL_VERSION,
            session_id=self._session_id,
            license_id=self._membership.license_id,
            activation_id=activation_id,
            x25519_pub=x25519_pub,
            nonce=nonce,
            cipher=self._cipher,
            timestamp=timestamp,
            signature=signature,
        )
        return self._hello

    def process_ack(
        self,
        ack: HandshakeAck,
        *,
        expected_peer_activation_id: str | None = None,
    ) -> E2EESession:
        """Verify responder's ``HandshakeAck`` against verified membership and derive session."""
        if self._hello is None:
            raise PeerAuthenticationError("create_hello() must be called before process_ack()")
        if ack.version != E2EE_PROTOCOL_VERSION:
            raise PeerAuthenticationError("Unsupported E2EE protocol version")
        if ack.session_id != self._session_id or ack.license_id != self._membership.license_id:
            raise PeerAuthenticationError("Handshake session or license mismatch")
        if ack.cipher != self._cipher:
            raise PeerAuthenticationError("Handshake cipher mismatch")
        if abs(self._clock() - ack.timestamp) > MAX_TIMESTAMP_SKEW_SECONDS:
            raise ReplayOrOrderError("Handshake ack timestamp outside ±5 min window")
        if expected_peer_activation_id is not None and not hmac.compare_digest(
            normalize_uuid(expected_peer_activation_id), ack.activation_id
        ):
            raise PeerAuthenticationError("Responder activationId does not match expected peer")
        peer_member = self._membership.get_active_member(ack.activation_id)
        if peer_member is None:
            raise PeerAuthenticationError("Responder is not an active verified mesh member")

        full_transcript = _full_transcript_bytes(
            hello=self._hello,
            responder_activation_id=ack.activation_id,
            responder_x25519_pub=ack.x25519_pub,
            responder_nonce=ack.nonce,
            responder_timestamp=ack.timestamp,
        )
        if not verify_p1363_signature(peer_member.public_key, full_transcript, ack.signature):
            raise PeerAuthenticationError("Responder P-256 handshake signature invalid")

        peer_x25519_bytes = base64url_decode(ack.x25519_pub, max_length=64)
        if len(peer_x25519_bytes) != 32:
            raise PeerAuthenticationError("Invalid responder X25519 public key length")
        peer_x25519_pub = x25519.X25519PublicKey.from_public_bytes(peer_x25519_bytes)
        shared_secret = self._ephemeral_private.exchange(peer_x25519_pub)
        transcript_hash = hashlib.sha256(full_transcript).digest()
        init_key, resp_key, init_iv, resp_iv, binding = _derive_session_material(
            shared_secret=shared_secret,
            transcript_hash=transcript_hash,
        )
        return E2EESession(
            session_id=self._session_id,
            license_id=self._membership.license_id,
            local_activation_id=self._hello.activation_id,
            peer_activation_id=ack.activation_id,
            cipher=self._cipher,
            send_key=init_key,
            recv_key=resp_key,
            send_iv_prefix=init_iv,
            recv_iv_prefix=resp_iv,
            session_binding=binding,
            clock=self._clock,
        )


class E2EEHandshakeResponder:
    """Responder (Geist node) side of the mutual P-256 + ephemeral X25519 handshake."""

    def __init__(
        self,
        *,
        identity: P256DeviceIdentity,
        membership: VerifiedMembershipSnapshot,
        session_id: str,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._identity = identity
        self._membership = membership
        self._session_id = session_id
        self._clock = clock

    def accept_hello(
        self,
        hello: HandshakeHello,
        *,
        expected_peer_activation_id: str | None = None,
    ) -> tuple[HandshakeAck, E2EESession]:
        """Verify initiator's ``HandshakeHello`` against verified membership."""
        if hello.version != E2EE_PROTOCOL_VERSION:
            raise PeerAuthenticationError("Unsupported E2EE protocol version")
        if hello.session_id != self._session_id or hello.license_id != self._membership.license_id:
            raise PeerAuthenticationError("Handshake session or license mismatch")
        if abs(self._clock() - hello.timestamp) > MAX_TIMESTAMP_SKEW_SECONDS:
            raise ReplayOrOrderError("Handshake hello timestamp outside ±5 min window")
        if expected_peer_activation_id is not None and not hmac.compare_digest(
            normalize_uuid(expected_peer_activation_id), hello.activation_id
        ):
            raise PeerAuthenticationError("Initiator activationId does not match expected peer")

        local_activation_id = self._identity.activation_id(self._membership.license_id)
        if hello.activation_id == local_activation_id:
            raise PeerAuthenticationError("Cannot establish relay session with self")
        peer_member = self._membership.get_active_member(hello.activation_id)
        if peer_member is None:
            raise PeerAuthenticationError("Initiator is not an active verified mesh member")

        hello_transcript = _hello_transcript_bytes(
            version=hello.version,
            session_id=hello.session_id,
            license_id=hello.license_id,
            activation_id=hello.activation_id,
            x25519_pub=hello.x25519_pub,
            nonce=hello.nonce,
            cipher=hello.cipher,
            timestamp=hello.timestamp,
        )
        if not verify_p1363_signature(peer_member.public_key, hello_transcript, hello.signature):
            raise PeerAuthenticationError("Initiator P-256 handshake signature invalid")

        peer_x25519_bytes = base64url_decode(hello.x25519_pub, max_length=64)
        if len(peer_x25519_bytes) != 32:
            raise PeerAuthenticationError("Invalid initiator X25519 public key length")
        peer_x25519_pub = x25519.X25519PublicKey.from_public_bytes(peer_x25519_bytes)

        ephemeral_private = x25519.X25519PrivateKey.generate()
        responder_x25519_pub = base64url_encode(
            ephemeral_private.public_key().public_bytes(
                encoding=serialization.Encoding.Raw,
                format=serialization.PublicFormat.Raw,
            )
        )
        responder_nonce = base64url_encode(secrets.token_bytes(32))
        responder_timestamp = int(self._clock())
        full_transcript = _full_transcript_bytes(
            hello=hello,
            responder_activation_id=local_activation_id,
            responder_x25519_pub=responder_x25519_pub,
            responder_nonce=responder_nonce,
            responder_timestamp=responder_timestamp,
        )
        ack_signature = self._identity.sign_p1363(full_transcript)
        ack = HandshakeAck(
            version=E2EE_PROTOCOL_VERSION,
            session_id=self._session_id,
            license_id=self._membership.license_id,
            activation_id=local_activation_id,
            x25519_pub=responder_x25519_pub,
            nonce=responder_nonce,
            cipher=hello.cipher,
            timestamp=responder_timestamp,
            signature=ack_signature,
        )
        shared_secret = ephemeral_private.exchange(peer_x25519_pub)
        transcript_hash = hashlib.sha256(full_transcript).digest()
        init_key, resp_key, init_iv, resp_iv, binding = _derive_session_material(
            shared_secret=shared_secret,
            transcript_hash=transcript_hash,
        )
        session = E2EESession(
            session_id=self._session_id,
            license_id=self._membership.license_id,
            local_activation_id=local_activation_id,
            peer_activation_id=hello.activation_id,
            cipher=hello.cipher,
            send_key=resp_key,
            recv_key=init_key,
            send_iv_prefix=resp_iv,
            recv_iv_prefix=init_iv,
            session_binding=binding,
            clock=self._clock,
        )
        return ack, session


# ---------------------------------------------------------------------------
# ULID idempotency, timestamp window, and signed tool approval verification
# ---------------------------------------------------------------------------


def generate_ulid(now_ms: int | None = None) -> str:
    """Generate a canonical 26-character Crockford Base32 ULID."""
    timestamp_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    if timestamp_ms < 0 or timestamp_ms >= (1 << 48):
        raise RelayCryptoError("ULID timestamp out of 48-bit range")
    entropy = int.from_bytes(secrets.token_bytes(10), "big")
    value = (timestamp_ms << 80) | entropy
    chars: list[str] = []
    for _ in range(26):
        chars.append(_ULID_ALPHABET[value & 0x1F])
        value >>= 5
    return "".join(reversed(chars))


def is_valid_ulid(value: str) -> bool:
    """Return True if ``value`` is a canonical 26-character Crockford Base32 ULID."""
    return isinstance(value, str) and bool(_ULID_RE.fullmatch(value))


@dataclass(frozen=True)
class _CachedIdempotentResponse:
    payload_sha256: str
    response: dict[str, Any]
    expires_at: float


class ReplayIdempotencyGuard:
    """Enforce ±5 min timestamp windows and 24-hour ULID request idempotency."""

    def __init__(
        self,
        *,
        max_skew_seconds: float = MAX_TIMESTAMP_SKEW_SECONDS,
        ttl_seconds: float = IDEMPOTENCY_TTL_SECONDS,
        max_entries: int = MAX_IDEMPOTENCY_ENTRIES,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._max_skew_seconds = max_skew_seconds
        self._ttl_seconds = ttl_seconds
        self._max_entries = max_entries
        self._clock = clock
        self._cache: OrderedDict[tuple[str, str], _CachedIdempotentResponse] = OrderedDict()

    def _prune(self, now: float) -> None:
        while self._cache:
            oldest_key = next(iter(self._cache))
            if self._cache[oldest_key].expires_at <= now:
                self._cache.popitem(last=False)
            else:
                break

    def check_request(
        self,
        *,
        device_id: str,
        request_id: str,
        timestamp: int | float,
        payload_sha256: str,
    ) -> dict[str, Any] | None:
        """Validate ULID and ±5 min timestamp window; return cached response on exact duplicate."""
        if not is_valid_ulid(request_id):
            raise ReplayOrOrderError("Request id must be a canonical 26-char ULID")
        now = self._clock()
        self._prune(now)
        key = (device_id, request_id)
        cached = self._cache.get(key)
        if cached is not None:
            if not hmac.compare_digest(cached.payload_sha256, payload_sha256):
                raise ReplayOrOrderError("Duplicate request ULID reused with different payload")
            return dict(cached.response)
        if abs(now - float(timestamp)) > self._max_skew_seconds:
            raise ReplayOrOrderError("Request timestamp outside ±5 minute window")
        return None

    def record_response(
        self,
        *,
        device_id: str,
        request_id: str,
        payload_sha256: str,
        response: Mapping[str, Any],
    ) -> None:
        """Persist a response in the 24-hour idempotency cache."""
        now = self._clock()
        self._prune(now)
        key = (device_id, request_id)
        while len(self._cache) >= self._max_entries:
            self._cache.popitem(last=False)
        self._cache[key] = _CachedIdempotentResponse(
            payload_sha256=payload_sha256,
            response=dict(response),
            expires_at=now + self._ttl_seconds,
        )


@dataclass(frozen=True)
class ApprovalSignaturePayload:
    """Canonical tool-approval tuple signed with the peer's P-256 device key."""

    approval_id: str
    call_id: str
    run_id: str
    target_node_id: str
    device_id: str
    approval_nonce: str
    tool_name: str
    arguments_fingerprint: str
    definition_fingerprint: str
    decision: Literal["approve", "deny"]
    pending_expires_at: int
    request_id: str

    @property
    def audience(self) -> str:
        return f"geist-node:{self.target_node_id}"


def canonical_approval_bytes(payload: ApprovalSignaturePayload) -> bytes:
    """Serialize an ``ApprovalSignaturePayload`` to canonical domain-separated UTF-8 JSON."""
    if payload.decision not in ("approve", "deny"):
        raise RelayCryptoError("Signed remote approval decision must be 'approve' or 'deny'")
    record = {
        "approval_id": payload.approval_id,
        "approval_nonce": payload.approval_nonce,
        "arguments_fingerprint": payload.arguments_fingerprint,
        "audience": payload.audience,
        "call_id": payload.call_id,
        "decision": payload.decision,
        "definition_fingerprint": payload.definition_fingerprint,
        "device_id": payload.device_id,
        "domain": APPROVAL_DOMAIN,
        "pending_expires_at": int(payload.pending_expires_at),
        "request_id": payload.request_id,
        "run_id": payload.run_id,
        "target_node_id": payload.target_node_id,
        "tool_name": payload.tool_name,
    }
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )


def sign_tool_approval(
    identity: P256DeviceIdentity,
    payload: ApprovalSignaturePayload,
) -> str:
    """Sign a canonical tool-approval tuple with the peer's P-256 key."""
    return identity.sign_p1363(canonical_approval_bytes(payload))


def verify_tool_approval(
    public_key_b64: str,
    payload: ApprovalSignaturePayload,
    signature_b64url: str,
) -> bool:
    """Verify an explicit P-256 tool-approval signature against the peer's pinned key."""
    try:
        canonical = canonical_approval_bytes(payload)
    except RelayCryptoError:
        return False
    return verify_p1363_signature(public_key_b64, canonical, signature_b64url)
