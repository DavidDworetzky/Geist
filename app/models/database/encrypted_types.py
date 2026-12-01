"""SQLAlchemy TypeDecorators for transparent at-rest column encryption.

Sensitive columns encrypt on write when an at-rest master key is active and
transparently decrypt on read. Existing legacy plaintext rows continue to read
without error and are encrypted automatically on their next write (or via the
idempotent migration helper in ``app.services.at_rest_migration``).
"""

from __future__ import annotations

from sqlalchemy import LargeBinary, String, Text
from sqlalchemy.types import TypeDecorator

from app.security.crypto import (
    DecryptionError,
    decrypt_bytes,
    decrypt_text,
    encrypt_bytes,
    encrypt_text,
    is_encrypted_bytes,
    is_encrypted_text,
)
from app.security.storage_key import get_column_subkey


class EncryptedString(TypeDecorator):
    """Transparently encrypted String column with AAD binding and legacy plaintext reads."""

    impl = String
    cache_ok = True

    def __init__(self, *args, aad: str, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._aad = aad

    def process_bind_param(self, value: str | None, dialect) -> str | None:
        if value is None or is_encrypted_text(value):
            return value
        subkey = get_column_subkey(self._aad)
        if subkey is None:
            return value
        return encrypt_text(value, subkey, aad=self._aad)

    def process_result_value(self, value: str | None, dialect) -> str | None:
        if value is None or not is_encrypted_text(value):
            return value
        subkey = get_column_subkey(self._aad)
        if subkey is None:
            raise DecryptionError(
                f"Encrypted column '{self._aad}' cannot be decrypted without an active storage key"
            )
        return decrypt_text(value, subkey, aad=self._aad)


class EncryptedText(TypeDecorator):
    """Transparently encrypted Text column with AAD binding and legacy plaintext reads."""

    impl = Text
    cache_ok = True

    def __init__(self, *args, aad: str, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._aad = aad

    def process_bind_param(self, value: str | None, dialect) -> str | None:
        if value is None or is_encrypted_text(value):
            return value
        subkey = get_column_subkey(self._aad)
        if subkey is None:
            return value
        return encrypt_text(value, subkey, aad=self._aad)

    def process_result_value(self, value: str | None, dialect) -> str | None:
        if value is None or not is_encrypted_text(value):
            return value
        subkey = get_column_subkey(self._aad)
        if subkey is None:
            raise DecryptionError(
                f"Encrypted column '{self._aad}' cannot be decrypted without an active storage key"
            )
        return decrypt_text(value, subkey, aad=self._aad)


class EncryptedLargeBinary(TypeDecorator):
    """Transparently encrypted LargeBinary column with AAD binding and legacy plaintext reads."""

    impl = LargeBinary
    cache_ok = True

    def __init__(self, *args, aad: str, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._aad = aad
        self._aad_bytes = aad.encode("utf-8")

    def process_bind_param(self, value: bytes | None, dialect) -> bytes | None:
        if value is None or is_encrypted_bytes(value):
            return value
        subkey = get_column_subkey(self._aad)
        if subkey is None:
            return value
        return encrypt_bytes(bytes(value), subkey, aad=self._aad_bytes)

    def process_result_value(self, value: bytes | None, dialect) -> bytes | None:
        if value is None or not is_encrypted_bytes(value):
            return value
        subkey = get_column_subkey(self._aad)
        if subkey is None:
            raise DecryptionError(
                f"Encrypted column '{self._aad}' cannot be decrypted without an active storage key"
            )
        return decrypt_bytes(bytes(value), subkey, aad=self._aad_bytes)
