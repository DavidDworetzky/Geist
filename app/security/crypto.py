"""Zero-dependency authenticated encryption and key derivation using Python stdlib.

Uses RFC 5869 HKDF-SHA256 for per-message subkey derivation, NIST FIPS 202
SHAKE256 for stream keystream generation, and HMAC-SHA256 in Encrypt-then-MAC
composition with constant-time tag verification and AAD binding.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import struct


TEXT_ENVELOPE_PREFIX = "enc:v1:"
BYTES_ENVELOPE_MAGIC = b"GEIST_ENC_V1:"
NONCE_LENGTH = 16
TAG_LENGTH = 32
KEY_LENGTH = 32
KEY_ID_LENGTH = 8
_HKDF_INFO_PREFIX = b"geist-aead-v1|"


class DecryptionError(ValueError):
    """Raised when ciphertext is malformed, tampered, or decrypted with the wrong key/AAD."""


def hkdf_sha256(
    ikm: bytes,
    *,
    length: int,
    salt: bytes = b"",
    info: bytes = b"",
) -> bytes:
    """Derive keying material according to RFC 5869 HKDF-SHA256."""
    hash_len = hashlib.sha256().digest_size
    if length <= 0 or length > 255 * hash_len:
        raise ValueError(f"HKDF length must be between 1 and {255 * hash_len}")
    actual_salt = salt if salt else b"\x00" * hash_len
    prk = hmac.new(actual_salt, ikm, hashlib.sha256).digest()
    blocks: list[bytes] = []
    previous = b""
    counter = 1
    while sum(len(block) for block in blocks) < length:
        previous = hmac.new(prk, previous + info + bytes([counter]), hashlib.sha256).digest()
        blocks.append(previous)
        counter += 1
    return b"".join(blocks)[:length]


def derive_key_id(master_key: bytes) -> str:
    """Return a non-secret 8-char hex identifier for a master key."""
    digest = hkdf_sha256(master_key, length=8, info=b"geist-key-id-v1")
    return digest.hex()[:KEY_ID_LENGTH]


def derive_subkey(master_key: bytes, *, context: str) -> bytes:
    """Derive a 32-byte purpose-bound subkey from a master key."""
    if len(master_key) < KEY_LENGTH:
        raise ValueError("Master key must be at least 32 bytes")
    return hkdf_sha256(
        master_key,
        length=KEY_LENGTH,
        info=f"geist-subkey-v1|{context}".encode(),
    )


def _xor_bytes(data: bytes, keystream: bytes) -> bytes:
    if not data:
        return b""
    return (int.from_bytes(data, "big") ^ int.from_bytes(keystream, "big")).to_bytes(
        len(data), "big"
    )


def _derive_message_keys(master_key: bytes, nonce: bytes, aad: bytes) -> tuple[bytes, bytes]:
    material = hkdf_sha256(
        master_key,
        length=KEY_LENGTH * 2,
        salt=nonce,
        info=_HKDF_INFO_PREFIX + aad,
    )
    return material[:KEY_LENGTH], material[KEY_LENGTH:]


def _compute_tag(
    mac_key: bytes,
    *,
    key_id: bytes,
    nonce: bytes,
    aad: bytes,
    ciphertext: bytes,
) -> bytes:
    mac = hmac.new(mac_key, digestmod=hashlib.sha256)
    mac.update(BYTES_ENVELOPE_MAGIC)
    mac.update(key_id)
    mac.update(nonce)
    mac.update(struct.pack(">I", len(aad)))
    mac.update(aad)
    mac.update(struct.pack(">Q", len(ciphertext)))
    mac.update(ciphertext)
    return mac.digest()


def is_encrypted_text(value: str | None) -> bool:
    """Return True if ``value`` carries the Geist v1 text encryption envelope."""
    return isinstance(value, str) and value.startswith(TEXT_ENVELOPE_PREFIX)


def is_encrypted_bytes(value: bytes | None) -> bool:
    """Return True if ``value`` carries the Geist v1 binary encryption envelope."""
    return isinstance(value, bytes | bytearray) and bytes(value).startswith(BYTES_ENVELOPE_MAGIC)


def encrypt_bytes(
    plaintext: bytes,
    master_key: bytes,
    *,
    aad: bytes = b"",
) -> bytes:
    """Encrypt raw bytes using HKDF-SHA256 + SHAKE256 + HMAC-SHA256 (Encrypt-then-MAC)."""
    if len(master_key) < KEY_LENGTH:
        raise ValueError("Master key must be at least 32 bytes")
    key_id_bytes = derive_key_id(master_key).encode("ascii")
    nonce = secrets.token_bytes(NONCE_LENGTH)
    enc_key, mac_key = _derive_message_keys(master_key, nonce, aad)
    keystream = hashlib.shake_256(enc_key + nonce).digest(len(plaintext)) if plaintext else b""
    ciphertext = _xor_bytes(plaintext, keystream)
    tag = _compute_tag(
        mac_key,
        key_id=key_id_bytes,
        nonce=nonce,
        aad=aad,
        ciphertext=ciphertext,
    )
    return BYTES_ENVELOPE_MAGIC + key_id_bytes + nonce + ciphertext + tag


def decrypt_bytes(
    envelope: bytes,
    master_key: bytes,
    *,
    aad: bytes = b"",
) -> bytes:
    """Authenticate and decrypt a binary envelope produced by ``encrypt_bytes``."""
    if len(master_key) < KEY_LENGTH:
        raise DecryptionError("Master key must be at least 32 bytes")
    raw = bytes(envelope)
    header_len = len(BYTES_ENVELOPE_MAGIC) + KEY_ID_LENGTH + NONCE_LENGTH
    if not raw.startswith(BYTES_ENVELOPE_MAGIC) or len(raw) < header_len + TAG_LENGTH:
        raise DecryptionError("Invalid encrypted binary envelope")
    offset = len(BYTES_ENVELOPE_MAGIC)
    key_id_bytes = raw[offset : offset + KEY_ID_LENGTH]
    offset += KEY_ID_LENGTH
    nonce = raw[offset : offset + NONCE_LENGTH]
    offset += NONCE_LENGTH
    ciphertext = raw[offset:-TAG_LENGTH]
    provided_tag = raw[-TAG_LENGTH:]

    enc_key, mac_key = _derive_message_keys(master_key, nonce, aad)
    expected_tag = _compute_tag(
        mac_key,
        key_id=key_id_bytes,
        nonce=nonce,
        aad=aad,
        ciphertext=ciphertext,
    )
    if not hmac.compare_digest(provided_tag, expected_tag):
        raise DecryptionError("Ciphertext authentication failed")

    keystream = hashlib.shake_256(enc_key + nonce).digest(len(ciphertext)) if ciphertext else b""
    return _xor_bytes(ciphertext, keystream)


def encrypt_text(
    plaintext: str,
    master_key: bytes,
    *,
    aad: str | bytes = b"",
) -> str:
    """Encrypt UTF-8 text into an ``enc:v1:<key_id>:<base64url>`` string envelope."""
    aad_bytes = aad.encode("utf-8") if isinstance(aad, str) else aad
    binary_envelope = encrypt_bytes(plaintext.encode("utf-8"), master_key, aad=aad_bytes)
    key_id = derive_key_id(master_key)
    payload_offset = len(BYTES_ENVELOPE_MAGIC) + KEY_ID_LENGTH
    encoded = base64.urlsafe_b64encode(binary_envelope[payload_offset:]).decode("ascii")
    return f"{TEXT_ENVELOPE_PREFIX}{key_id}:{encoded}"


def decrypt_text(
    envelope: str,
    master_key: bytes,
    *,
    aad: str | bytes = b"",
) -> str:
    """Authenticate and decrypt a string envelope produced by ``encrypt_text``."""
    if not is_encrypted_text(envelope):
        raise DecryptionError("Invalid encrypted text envelope")
    rest = envelope[len(TEXT_ENVELOPE_PREFIX) :]
    key_id, separator, encoded = rest.partition(":")
    if separator != ":" or len(key_id) != KEY_ID_LENGTH or not key_id.isascii() or not encoded:
        raise DecryptionError("Malformed encrypted text envelope")
    try:
        payload = base64.urlsafe_b64decode(encoded.encode("ascii"))
    except (ValueError, UnicodeEncodeError) as error:
        raise DecryptionError("Invalid base64 payload in encrypted text envelope") from error
    aad_bytes = aad.encode("utf-8") if isinstance(aad, str) else aad
    binary_envelope = BYTES_ENVELOPE_MAGIC + key_id.encode("ascii") + payload
    plaintext_bytes = decrypt_bytes(binary_envelope, master_key, aad=aad_bytes)
    try:
        return plaintext_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise DecryptionError("Decrypted payload is not valid UTF-8") from error
