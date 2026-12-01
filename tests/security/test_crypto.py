"""Tests for zero-dependency HKDF-SHA256 and authenticated envelope encryption."""

import secrets

import pytest

from app.security.crypto import (
    BYTES_ENVELOPE_MAGIC,
    TEXT_ENVELOPE_PREFIX,
    DecryptionError,
    decrypt_bytes,
    decrypt_text,
    derive_key_id,
    derive_subkey,
    encrypt_bytes,
    encrypt_text,
    hkdf_sha256,
    is_encrypted_bytes,
    is_encrypted_text,
)


def test_hkdf_sha256_matches_rfc5869_test_case_1() -> None:
    """Verify HKDF-SHA256 against RFC 5869 Appendix A.1."""
    ikm = bytes.fromhex("0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b")
    salt = bytes.fromhex("000102030405060708090a0b0c")
    info = bytes.fromhex("f0f1f2f3f4f5f6f7f8f9")
    expected = bytes.fromhex(
        "3cb25f25faacd57a90434f64d0362f2a" "2d2d0a90cf1a5a4c5db02d56ecc4c5bf" "34007208d5b887185865"
    )
    assert hkdf_sha256(ikm, length=42, salt=salt, info=info) == expected


def test_hkdf_sha256_matches_rfc5869_test_case_3_empty_salt_and_info() -> None:
    """Verify HKDF-SHA256 with empty salt and info against RFC 5869 Appendix A.3."""
    ikm = bytes.fromhex("0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b")
    expected = bytes.fromhex(
        "8da4e775a563c18f715f802a063c5a31" "b8a11f5c5ee1879ec3454e5f3c738d2d" "9d201395faa4b61a96c8"
    )
    assert hkdf_sha256(ikm, length=42, salt=b"", info=b"") == expected


def test_encrypt_decrypt_text_roundtrip_and_random_nonce() -> None:
    key = secrets.token_bytes(32)
    plaintext = "Secret user prompt with unicode: 日本語 🔐"
    env1 = encrypt_text(plaintext, key, aad="chat_session.chat_history")
    env2 = encrypt_text(plaintext, key, aad="chat_session.chat_history")

    assert env1.startswith(TEXT_ENVELOPE_PREFIX)
    assert is_encrypted_text(env1)
    assert not is_encrypted_text(plaintext)
    assert env1 != env2  # random 16-byte nonce per encryption
    assert decrypt_text(env1, key, aad="chat_session.chat_history") == plaintext
    assert decrypt_text(env2, key, aad="chat_session.chat_history") == plaintext


def test_encrypt_decrypt_bytes_roundtrip_including_empty() -> None:
    key = secrets.token_bytes(32)
    for payload in (b"", b"\x00\x01\xff", b"binary-pdf-content" * 1000):
        envelope = encrypt_bytes(payload, key, aad=b"file_uploads.file_data")
        assert envelope.startswith(BYTES_ENVELOPE_MAGIC)
        assert is_encrypted_bytes(envelope)
        assert decrypt_bytes(envelope, key, aad=b"file_uploads.file_data") == payload


def test_tampering_wrong_key_or_wrong_aad_fails_closed() -> None:
    key = secrets.token_bytes(32)
    other_key = secrets.token_bytes(32)
    envelope = encrypt_bytes(b"sensitive payload", key, aad=b"table.col")

    # Wrong key
    with pytest.raises(DecryptionError):
        decrypt_bytes(envelope, other_key, aad=b"table.col")

    # Wrong AAD
    with pytest.raises(DecryptionError):
        decrypt_bytes(envelope, key, aad=b"other_table.col")

    # Tampered ciphertext byte
    tampered = bytearray(envelope)
    tampered[-35] ^= 0x01
    with pytest.raises(DecryptionError):
        decrypt_bytes(bytes(tampered), key, aad=b"table.col")

    # Tampered tag byte
    tampered_tag = bytearray(envelope)
    tampered_tag[-1] ^= 0x80
    with pytest.raises(DecryptionError):
        decrypt_bytes(bytes(tampered_tag), key, aad=b"table.col")


def test_derive_subkey_and_key_id_are_deterministic_and_distinct() -> None:
    key = secrets.token_bytes(32)
    assert len(derive_key_id(key)) == 8
    sub1 = derive_subkey(key, context="chat_session:chat_history")
    sub2 = derive_subkey(key, context="memory_record:content")
    assert len(sub1) == 32
    assert sub1 != sub2
    assert sub1 == derive_subkey(key, context="chat_session:chat_history")
