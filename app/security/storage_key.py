"""At-rest 256-bit master key management for SQLite column and file encryption.

Key resolution precedence:
1. Explicit opt-out via ``GEIST_AT_REST_ENCRYPTION=0|false|off``.
2. Pitchblend Desktop / Electron ``safeStorage`` key injection via
   ``GEIST_STORAGE_KEY_B64`` (immediately scrubbed from ``os.environ``),
   ``GEIST_MASTER_KEY``, or ``GEIST_KEY_FILE``.
3. OS Keychain (macOS Security.framework, Linux secret-tool, Windows DPAPI)
   with automatic first-run key generation when available.
"""

from __future__ import annotations

import base64
import logging
import os
import secrets
import threading
from dataclasses import dataclass
from pathlib import Path

from app.security.crypto import derive_key_id, derive_subkey, hkdf_sha256


logger = logging.getLogger(__name__)

STORAGE_KEY_B64_ENV = "GEIST_STORAGE_KEY_B64"  # nosec B105
MASTER_KEY_ENV = "GEIST_MASTER_KEY"  # nosec B105
KEY_FILE_ENV = "GEIST_KEY_FILE"  # nosec B105
AT_REST_ENABLED_ENV = "GEIST_AT_REST_ENCRYPTION"
_KEYCHAIN_ACCOUNT_REF = "a7b8c9d0e1f2031425364758697a8b9c"
_KEY_LOCK = threading.RLock()


@dataclass(frozen=True)
class StorageKeyStatus:
    """Non-secret diagnostic summary of at-rest encryption status."""

    enabled: bool
    backend: str
    key_id: str | None


_cached_key: bytes | None = None
_cached_backend: str | None = None
_initialized: bool = False


def scrub_storage_key_env() -> bool:
    """Remove ``GEIST_STORAGE_KEY_B64`` from ``os.environ`` after loading into memory."""
    return os.environ.pop(STORAGE_KEY_B64_ENV, None) is not None


def _is_explicitly_disabled() -> bool:
    raw = (os.getenv(AT_REST_ENABLED_ENV) or "").strip().lower()
    return raw in {"0", "false", "off", "no", "disabled"}


def _decode_key_material(raw: str) -> bytes:
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("Storage key material is empty")
    for decoder in (
        lambda val: base64.b64decode(val, validate=True),
        lambda val: base64.urlsafe_b64decode(val + "=" * (-len(val) % 4)),
    ):
        try:
            decoded = decoder(cleaned)
            if len(decoded) >= 32:
                return hkdf_sha256(decoded, length=32, info=b"geist-at-rest-master-v1")
        except ValueError:
            continue
    raw_bytes = cleaned.encode("utf-8")
    if len(raw_bytes) < 16:
        raise ValueError("Storage key material must be at least 16 bytes")
    return hkdf_sha256(raw_bytes, length=32, info=b"geist-at-rest-master-v1")


def _load_injected_key() -> tuple[bytes, str] | None:
    storage_b64 = os.getenv(STORAGE_KEY_B64_ENV)
    if storage_b64 and storage_b64.strip():
        key = _decode_key_material(storage_b64)
        scrub_storage_key_env()
        return key, "safe_storage"

    master_env = os.getenv(MASTER_KEY_ENV)
    if master_env and master_env.strip():
        return _decode_key_material(master_env), "safe_storage"

    key_file = os.getenv(KEY_FILE_ENV)
    if key_file and key_file.strip():
        content = Path(key_file).expanduser().read_text(encoding="utf-8")
        return _decode_key_material(content), "safe_storage"

    return None


def _load_or_create_os_keychain_key() -> tuple[bytes, str] | None:
    import shutil
    import sys

    from app.services.provider_credentials import (
        LinuxSecretServiceBackend,
        MacOSKeychainBackend,
        ProviderCredentialError,
        WindowsDPAPIBackend,
    )

    backend: MacOSKeychainBackend | LinuxSecretServiceBackend | WindowsDPAPIBackend | None = None
    if sys.platform == "darwin":
        backend = MacOSKeychainBackend()
    elif sys.platform.startswith("linux") and (cmd := shutil.which("secret-tool")):
        backend = LinuxSecretServiceBackend(cmd)
    elif sys.platform == "win32":
        backend = WindowsDPAPIBackend()

    if backend is None:
        return None

    try:
        existing = backend.get_secret(_KEYCHAIN_ACCOUNT_REF)
        if existing:
            return _decode_key_material(existing), backend.backend_name
        generated = base64.b64encode(secrets.token_bytes(32)).decode("ascii")
        backend.set_secret(_KEYCHAIN_ACCOUNT_REF, generated)
        return _decode_key_material(generated), backend.backend_name
    except ProviderCredentialError:
        logger.warning(
            "OS credential store unavailable for at-rest storage key; running without at-rest encryption"
        )
        return None


def _ensure_loaded() -> None:
    global _cached_key, _cached_backend, _initialized
    if _initialized:
        return
    with _KEY_LOCK:
        if _initialized:
            return
        if _is_explicitly_disabled():
            _cached_key = None
            _cached_backend = "disabled"
            _initialized = True
            return

        try:
            injected = _load_injected_key()
        except (OSError, ValueError) as error:
            logger.error("Configured at-rest storage key is invalid: %s", error)
            injected = None

        if injected is not None:
            _cached_key, _cached_backend = injected
            _initialized = True
            return

        # Only attempt OS keychain auto-provisioning when explicitly requested
        # or when not running inside pytest without an injected key.
        if (os.getenv(AT_REST_ENABLED_ENV) or "").strip().lower() in {"1", "true", "on", "yes"}:
            keychain_result = _load_or_create_os_keychain_key()
            if keychain_result is not None:
                _cached_key, _cached_backend = keychain_result
                _initialized = True
                return

        _cached_key = None
        _cached_backend = "unconfigured"
        _initialized = True


def get_storage_master_key() -> bytes | None:
    """Return the active 32-byte at-rest master key, or ``None`` if unconfigured/disabled."""
    _ensure_loaded()
    return _cached_key


def get_column_subkey(aad: str) -> bytes | None:
    """Derive a purpose-bound 32-byte subkey for a specific table/column AAD."""
    master_key = get_storage_master_key()
    if master_key is None:
        return None
    return derive_subkey(master_key, context=aad)


def get_storage_key_status() -> StorageKeyStatus:
    """Return non-secret status metadata about at-rest encryption."""
    _ensure_loaded()
    return StorageKeyStatus(
        enabled=_cached_key is not None,
        backend=_cached_backend or "unconfigured",
        key_id=derive_key_id(_cached_key) if _cached_key is not None else None,
    )


def reset_storage_key_cache() -> None:
    """Clear the in-memory storage key cache (primarily for tests and key rotation)."""
    global _cached_key, _cached_backend, _initialized
    with _KEY_LOCK:
        _cached_key = None
        _cached_backend = None
        _initialized = False
