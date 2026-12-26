"""OS-Keychain / safeStorage-backed provider API key storage.

Raw provider API keys are never persisted in SQLite. Secrets live in:
1. Pitchblend Desktop / safeStorage master-key encrypted vault when
   ``GEIST_MASTER_KEY``, ``GEIST_STORAGE_KEY_B64``, or ``GEIST_KEY_FILE`` is set.
2. macOS Keychain (``Security.framework`` via ``ctypes``) on Darwin.
3. Linux Desktop Secret Service (``secret-tool``) on Linux.
4. Windows DPAPI (``crypt32.CryptProtectData``) on Windows.
"""

from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import subprocess  # nosec B404 - invokes verified secret-tool binary without shell
import sys
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from agents.model_catalog import PROVIDERS
from app.environment import operator_credentials_available
from app.models.database.geist_user import bound_profile, get_default_workspace
from app.models.database.provider_credential import (
    ProviderCredentialMetadata,
    delete_provider_credential,
    get_provider_credential,
    list_provider_credentials,
    upsert_provider_credential,
)
from app.runtime_config import default_data_dir
from app.security.crypto import DecryptionError, decrypt_text, encrypt_text, hkdf_sha256


logger = logging.getLogger(__name__)

KEYCHAIN_SERVICE = b"Geist Provider API Keys"
MASTER_KEY_ENV_VARS = ("GEIST_MASTER_KEY", "GEIST_STORAGE_KEY_B64")
MASTER_KEY_FILE_ENV_VAR = "GEIST_KEY_FILE"
_CREDENTIAL_REF_PATTERN = re.compile(r"^[a-f0-9]{32}$")
_BACKUP_PROVIDER_PREFIX = "backup:"
_VAULT_LOCK = threading.RLock()

_PROVIDER_ALIASES: dict[str, str] = {
    "grok": "xai",
    "gemini": "google",
    "hf": "huggingface",
    "hugging_face": "huggingface",
    "hugging-face": "huggingface",
}

_EXTRA_PROVIDERS: dict[str, tuple[str, str, str, tuple[str, ...]]] = {
    "mistral": ("Mistral AI", "https://api.mistral.ai/v1", "MISTRAL_API_KEY", ()),
    # Leave base_url empty so OnlineAgent / backup-provider base_url inference
    # never sends the Hugging Face Hub token to an inference endpoint.
    "huggingface": (
        "Hugging Face",
        "",
        "HUGGING_FACE_HUB_TOKEN",
        ("HF_TOKEN",),
    ),
}


class ProviderCredentialError(RuntimeError):
    """Raised when the operating system credential store or vault cannot be accessed."""


@dataclass(frozen=True)
class ProviderDescriptor:
    """Normalized online provider descriptor for credential storage."""

    provider_id: str
    display_name: str
    base_url: str
    api_key_env: str
    fallback_api_key_envs: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProviderCredentialStatus:
    """Redacted credential status safe to return over HTTP APIs."""

    provider_id: str
    display_name: str
    configured: bool
    source: str  # "keychain" | "vault" | "environment" | "none"
    key_hint: str | None
    storage_backend: str | None
    updated_at: datetime | None


class CredentialSecretBackend(Protocol):
    """Low-level secret storage backend addressed by opaque 32-hex reference."""

    backend_name: str
    source_name: str

    def get_secret(self, reference: str) -> str | None: ...

    def set_secret(self, reference: str, secret_value: str) -> None: ...

    def delete_secret(self, reference: str) -> None: ...


def supported_online_providers() -> dict[str, ProviderDescriptor]:
    """Return all supported online providers keyed by canonical provider ID."""
    result: dict[str, ProviderDescriptor] = {}
    for provider_id, spec in PROVIDERS.items():
        result[provider_id] = ProviderDescriptor(
            provider_id=provider_id,
            display_name=spec.name,
            base_url=spec.base_url,
            api_key_env=spec.api_key_env,
        )
    for provider_id, (
        display_name,
        base_url,
        api_key_env,
        fallback_api_key_envs,
    ) in _EXTRA_PROVIDERS.items():
        result.setdefault(
            provider_id,
            ProviderDescriptor(
                provider_id=provider_id,
                display_name=display_name,
                base_url=base_url,
                api_key_env=api_key_env,
                fallback_api_key_envs=fallback_api_key_envs,
            ),
        )
    return result


def normalize_provider_id(provider_id: str, *, allow_backup: bool = False) -> str:
    """Validate and canonicalize a provider identifier."""
    normalized = provider_id.strip().lower()
    normalized = _PROVIDER_ALIASES.get(normalized, normalized)
    if allow_backup and normalized.startswith(_BACKUP_PROVIDER_PREFIX):
        suffix = normalized[len(_BACKUP_PROVIDER_PREFIX) :]
        if re.fullmatch(r"[a-z0-9_-]{1,48}", suffix):
            return normalized
        raise ValueError(f"Invalid backup provider identifier: {provider_id}")
    if normalized not in supported_online_providers():
        supported = ", ".join(sorted(supported_online_providers()))
        raise ValueError(f"Unsupported provider '{provider_id}'. Supported providers: {supported}")
    return normalized


def infer_provider_id_from_base_url(base_url: str | None) -> str | None:
    """Infer a canonical provider ID from an HTTP base URL."""
    if not base_url:
        return None
    normalized_url = base_url.strip().rstrip("/").lower()
    for provider_id, descriptor in supported_online_providers().items():
        if descriptor.base_url and descriptor.base_url.rstrip("/").lower() in normalized_url:
            return provider_id
    host_fallbacks = (
        ("openai.com", "openai"),
        ("anthropic.com", "anthropic"),
        ("generativelanguage.googleapis.com", "google"),
        ("groq.com", "groq"),
        ("x.ai", "xai"),
        ("openrouter.ai", "openrouter"),
        ("deepseek.com", "deepseek"),
        ("mistral.ai", "mistral"),
        ("moonshot.ai", "moonshot"),
        ("api.z.ai", "zai"),
        ("api.meta.ai", "meta"),
    )
    for host_fragment, provider_id in host_fallbacks:
        if host_fragment in normalized_url:
            return provider_id
    return None


def format_key_hint(secret_value: str) -> str:
    """Return a non-secret display hint exposing at most the final 4 characters."""
    cleaned = secret_value.strip()
    if len(cleaned) >= 8:
        return f"••••{cleaned[-4:]}"
    return "••••"


def _validate_reference(reference: str) -> None:
    if _CREDENTIAL_REF_PATTERN.fullmatch(reference) is None:
        raise ProviderCredentialError("Invalid credential reference")


def _decode_master_key_material(raw_value: str) -> bytes:
    cleaned = raw_value.strip()
    if not cleaned:
        raise ProviderCredentialError("Configured master key is empty")
    try:
        decoded = base64.b64decode(cleaned, validate=True)
        if len(decoded) >= 32:
            return hkdf_sha256(decoded, length=32, info=b"geist-provider-vault-v1")
    except ValueError:
        pass
    try:
        decoded = base64.urlsafe_b64decode(cleaned + "=" * (-len(cleaned) % 4))
        if len(decoded) >= 32:
            return hkdf_sha256(decoded, length=32, info=b"geist-provider-vault-v1")
    except ValueError:
        pass
    raw_bytes = cleaned.encode("utf-8")
    if len(raw_bytes) < 16:
        raise ProviderCredentialError("Configured master key must be at least 16 bytes")
    return hkdf_sha256(raw_bytes, length=32, info=b"geist-provider-vault-v1")


def _load_master_key_from_env() -> bytes | None:
    for env_var in MASTER_KEY_ENV_VARS:
        value = os.getenv(env_var)
        if value and value.strip():
            return _decode_master_key_material(value)
    key_file = os.getenv(MASTER_KEY_FILE_ENV_VAR)
    if key_file and key_file.strip():
        try:
            content = Path(key_file).expanduser().read_text(encoding="utf-8")
        except OSError as error:
            raise ProviderCredentialError(
                f"Cannot read configured master key file: {key_file}"
            ) from error
        return _decode_master_key_material(content)
    return None


class MasterKeyVaultBackend:
    """Encrypted local JSON vault keyed by a Pitchblend Desktop safeStorage master key."""

    backend_name = "master_key_vault"
    source_name = "vault"

    def __init__(self, master_key: bytes, vault_path: Path | None = None) -> None:
        self._master_key = master_key
        self._vault_path = vault_path or (default_data_dir() / "provider_vault.json")

    def _read_vault(self) -> dict[str, str]:
        if not self._vault_path.is_file():
            return {}
        try:
            raw = json.loads(self._vault_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ProviderCredentialError("Encrypted provider vault is unreadable") from error
        if not isinstance(raw, dict):
            raise ProviderCredentialError("Encrypted provider vault is malformed")
        entries = raw.get("entries", {})
        if not isinstance(entries, dict):
            raise ProviderCredentialError("Encrypted provider vault entries are malformed")
        return {str(key): str(val) for key, val in entries.items()}

    def _write_vault(self, entries: dict[str, str]) -> None:
        self._vault_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"version": 1, "entries": entries}, indent=2, sort_keys=True)
        descriptor, temp_name = tempfile.mkstemp(
            prefix=".provider_vault.",
            suffix=".tmp",
            dir=self._vault_path.parent,
        )
        temp_path = Path(temp_name)
        try:
            fchmod = getattr(os, "fchmod", None)
            if os.name != "nt" and callable(fchmod):
                fchmod(descriptor, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(temp_path, self._vault_path)
            if os.name != "nt":
                os.chmod(self._vault_path, 0o600)
        finally:
            temp_path.unlink(missing_ok=True)

    def get_secret(self, reference: str) -> str | None:
        _validate_reference(reference)
        with _VAULT_LOCK:
            entries = self._read_vault()
            envelope = entries.get(reference)
            if envelope is None:
                return None
            try:
                return decrypt_text(
                    envelope,
                    self._master_key,
                    aad=f"provider_vault:{reference}",
                )
            except DecryptionError as error:
                raise ProviderCredentialError(
                    "Stored provider credential could not be decrypted with the current master key"
                ) from error

    def set_secret(self, reference: str, secret_value: str) -> None:
        _validate_reference(reference)
        with _VAULT_LOCK:
            entries = self._read_vault()
            entries[reference] = encrypt_text(
                secret_value,
                self._master_key,
                aad=f"provider_vault:{reference}",
            )
            self._write_vault(entries)

    def delete_secret(self, reference: str) -> None:
        _validate_reference(reference)
        with _VAULT_LOCK:
            entries = self._read_vault()
            if reference in entries:
                del entries[reference]
                self._write_vault(entries)


class MacOSKeychainBackend:
    """macOS Keychain backend using Security.framework via ctypes."""

    backend_name = "macos_keychain"
    source_name = "keychain"

    @staticmethod
    def _access(reference: str, secret_value: str | None, *, delete: bool) -> str | None:
        _validate_reference(reference)
        security = ctypes.CDLL("/System/Library/Frameworks/Security.framework/Security")
        core = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        ptr = ctypes.c_void_p
        uint = ctypes.c_uint32
        security.SecKeychainFindGenericPassword.argtypes = [
            ptr,
            uint,
            ctypes.c_char_p,
            uint,
            ctypes.c_char_p,
            ctypes.POINTER(uint),
            ctypes.POINTER(ptr),
            ctypes.POINTER(ptr),
        ]
        security.SecKeychainAddGenericPassword.argtypes = [
            ptr,
            uint,
            ctypes.c_char_p,
            uint,
            ctypes.c_char_p,
            uint,
            ctypes.c_char_p,
            ctypes.POINTER(ptr),
        ]
        security.SecKeychainItemModifyAttributesAndData.argtypes = [
            ptr,
            ptr,
            uint,
            ctypes.c_char_p,
        ]
        security.SecKeychainItemDelete.argtypes = [ptr]
        security.SecKeychainItemFreeContent.argtypes = [ptr, ptr]
        core.CFRelease.argtypes = [ptr]

        account = reference.encode("ascii")
        length, data, item = uint(), ptr(), ptr()
        status = security.SecKeychainFindGenericPassword(
            None,
            len(KEYCHAIN_SERVICE),
            KEYCHAIN_SERVICE,
            len(account),
            account,
            ctypes.byref(length),
            ctypes.byref(data),
            ctypes.byref(item),
        )
        try:
            if status == -25300:  # errSecItemNotFound
                if delete or secret_value is None:
                    return None
                encoded = secret_value.encode("utf-8")
                status = security.SecKeychainAddGenericPassword(
                    None,
                    len(KEYCHAIN_SERVICE),
                    KEYCHAIN_SERVICE,
                    len(account),
                    account,
                    len(encoded),
                    encoded,
                    None,
                )
            elif status == 0:
                if delete:
                    status = security.SecKeychainItemDelete(item)
                elif secret_value is not None:
                    encoded = secret_value.encode("utf-8")
                    status = security.SecKeychainItemModifyAttributesAndData(
                        item, None, len(encoded), encoded
                    )
                else:
                    return ctypes.string_at(data, length.value).decode("utf-8")
            if status != 0:
                raise ProviderCredentialError(
                    "Cannot access macOS Keychain; unlock your login keychain and retry"
                )
            return None
        finally:
            if data:
                security.SecKeychainItemFreeContent(None, data)
            if item:
                core.CFRelease(item)

    def get_secret(self, reference: str) -> str | None:
        return self._access(reference, None, delete=False)

    def set_secret(self, reference: str, secret_value: str) -> None:
        self._access(reference, secret_value, delete=False)

    def delete_secret(self, reference: str) -> None:
        self._access(reference, None, delete=True)


class LinuxSecretServiceBackend:
    """Linux Desktop Secret Service backend via ``secret-tool``."""

    backend_name = "linux_secret_service"
    source_name = "keychain"

    def __init__(self, command: str) -> None:
        self._command = command

    def _run(self, operation: str, reference: str, secret_value: str | None = None) -> str | None:
        _validate_reference(reference)
        args = [self._command, operation]
        if operation == "store":
            args += ["--label=Geist Provider API Key"]
        args += ["service", KEYCHAIN_SERVICE.decode("ascii"), "account", reference]
        try:
            result = subprocess.run(  # noqa: S603  # nosec B603
                args,
                input=secret_value,
                text=True,
                capture_output=True,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise ProviderCredentialError("Cannot access Linux desktop Secret Service") from error
        if result.returncode != 0:
            if operation in {"lookup", "clear"}:
                return None
            raise ProviderCredentialError(
                "Cannot store provider credential in Linux desktop Secret Service"
            )
        return result.stdout.rstrip("\n") if operation == "lookup" else None

    def get_secret(self, reference: str) -> str | None:
        return self._run("lookup", reference)

    def set_secret(self, reference: str, secret_value: str) -> None:
        self._run("store", reference, secret_value)

    def delete_secret(self, reference: str) -> None:
        self._run("clear", reference)


class WindowsDPAPIBackend:
    """Windows DPAPI-backed local credential store using ``crypt32`` via ctypes."""

    backend_name = "windows_dpapi"
    source_name = "keychain"

    def __init__(self, store_path: Path | None = None) -> None:
        self._store_path = store_path or (default_data_dir() / "provider_dpapi.json")

    @staticmethod
    def _dpapi_call(data: bytes, *, protect: bool) -> bytes:
        class DataBlob(ctypes.Structure):
            _fields_ = [("cbData", ctypes.c_uint32), ("pbData", ctypes.POINTER(ctypes.c_char))]

        windll = getattr(ctypes, "windll", None)
        if windll is None:
            raise RuntimeError("Windows DPAPI is unavailable on this platform")
        crypt32 = windll.crypt32
        kernel32 = windll.kernel32
        buf = ctypes.create_string_buffer(data, len(data))
        in_blob = DataBlob(len(data), buf)
        out_blob = DataBlob()
        if protect:
            ok = crypt32.CryptProtectData(
                ctypes.byref(in_blob),
                "Geist Provider API Key",
                None,
                None,
                None,
                0x01,  # CRYPTPROTECT_UI_FORBIDDEN
                ctypes.byref(out_blob),
            )
        else:
            ok = crypt32.CryptUnprotectData(
                ctypes.byref(in_blob),
                None,
                None,
                None,
                None,
                0x01,
                ctypes.byref(out_blob),
            )
        if not ok:
            raise ProviderCredentialError("Windows DPAPI operation failed")
        try:
            return ctypes.string_at(out_blob.pbData, out_blob.cbData)
        finally:
            kernel32.LocalFree(out_blob.pbData)

    def _read_entries(self) -> dict[str, str]:
        if not self._store_path.is_file():
            return {}
        try:
            data = json.loads(self._store_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ProviderCredentialError("DPAPI credential store is unreadable") from error
        entries = data.get("entries", {}) if isinstance(data, dict) else {}
        return {str(k): str(v) for k, v in entries.items()} if isinstance(entries, dict) else {}

    def _write_entries(self, entries: dict[str, str]) -> None:
        self._store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"version": 1, "entries": entries}, indent=2, sort_keys=True)
        self._store_path.write_text(payload, encoding="utf-8")

    def get_secret(self, reference: str) -> str | None:
        _validate_reference(reference)
        with _VAULT_LOCK:
            encoded = self._read_entries().get(reference)
            if encoded is None:
                return None
            return self._dpapi_call(base64.b64decode(encoded), protect=False).decode("utf-8")

    def set_secret(self, reference: str, secret_value: str) -> None:
        _validate_reference(reference)
        with _VAULT_LOCK:
            entries = self._read_entries()
            protected = self._dpapi_call(secret_value.encode("utf-8"), protect=True)
            entries[reference] = base64.b64encode(protected).decode("ascii")
            self._write_entries(entries)

    def delete_secret(self, reference: str) -> None:
        _validate_reference(reference)
        with _VAULT_LOCK:
            entries = self._read_entries()
            if reference in entries:
                del entries[reference]
                self._write_entries(entries)


def get_credential_backend() -> CredentialSecretBackend:
    """Resolve the active OS Keychain or Pitchblend Desktop master-key vault backend."""
    master_key = _load_master_key_from_env()
    if master_key is not None:
        return MasterKeyVaultBackend(master_key)
    if sys.platform == "darwin":
        return MacOSKeychainBackend()
    if sys.platform.startswith("linux") and (command := shutil.which("secret-tool")):
        return LinuxSecretServiceBackend(command)
    if sys.platform == "win32":
        return WindowsDPAPIBackend()
    raise ProviderCredentialError(
        "No supported credential store available. Use macOS Keychain, Linux secret-tool, "
        "Windows DPAPI, or provide GEIST_MASTER_KEY / GEIST_KEY_FILE."
    )


def describe_credential_backend() -> str:
    """Return the active credential storage backend identifier, or ``unavailable``."""
    try:
        return get_credential_backend().backend_name
    except ProviderCredentialError:
        return "unavailable"


def _resolve_workspace_id(workspace_id: int | None) -> int:
    owner = bound_profile()
    if owner is not None and workspace_id not in (None, owner.workspace_id):
        raise ValueError("Provider belongs to another agent profile")
    if workspace_id is not None:
        return workspace_id
    return get_default_workspace().workspace_id


def _resolve_env_api_key(descriptor: ProviderDescriptor, workspace_id: int | None) -> str | None:
    """Return the first non-empty environment variable configured for a provider."""
    if not operator_credentials_available(workspace_id):
        return None
    for env_name in (descriptor.api_key_env, *descriptor.fallback_api_key_envs):
        if not env_name:
            continue
        env_value = os.getenv(env_name)
        if env_value and env_value.strip():
            return env_value.strip()
    return None


def _status_for_provider(
    descriptor: ProviderDescriptor,
    metadata: ProviderCredentialMetadata | None,
    workspace_id: int,
) -> ProviderCredentialStatus:
    if metadata is not None:
        source = "vault" if metadata.storage_backend == "master_key_vault" else "keychain"
        return ProviderCredentialStatus(
            provider_id=descriptor.provider_id,
            display_name=descriptor.display_name,
            configured=True,
            source=source,
            key_hint=metadata.key_hint,
            storage_backend=metadata.storage_backend,
            updated_at=metadata.updated_at,
        )
    env_value = _resolve_env_api_key(descriptor, workspace_id)
    if env_value is not None:
        return ProviderCredentialStatus(
            provider_id=descriptor.provider_id,
            display_name=descriptor.display_name,
            configured=True,
            source="environment",
            key_hint=format_key_hint(env_value),
            storage_backend="environment",
            updated_at=None,
        )
    return ProviderCredentialStatus(
        provider_id=descriptor.provider_id,
        display_name=descriptor.display_name,
        configured=False,
        source="none",
        key_hint=None,
        storage_backend=None,
        updated_at=None,
    )


class ProviderCredentialService:
    """High-level service managing provider API keys without persisting secrets in SQLite."""

    @staticmethod
    def list_provider_statuses(workspace_id: int | None = None) -> list[ProviderCredentialStatus]:
        """Return redacted credential statuses for all supported online providers."""
        resolved_workspace_id = _resolve_workspace_id(workspace_id)
        stored_by_provider = {
            row.provider_id: row
            for row in list_provider_credentials(resolved_workspace_id)
            if not row.provider_id.startswith(_BACKUP_PROVIDER_PREFIX)
        }
        statuses: list[ProviderCredentialStatus] = []
        for provider_id, descriptor in supported_online_providers().items():
            statuses.append(_status_for_provider(descriptor, stored_by_provider.get(provider_id), resolved_workspace_id))
        return statuses

    @staticmethod
    def get_provider_status(
        provider_id: str,
        *,
        workspace_id: int | None = None,
    ) -> ProviderCredentialStatus:
        """Return redacted credential status for a single online provider."""
        canonical = normalize_provider_id(provider_id)
        resolved_workspace_id = _resolve_workspace_id(workspace_id)
        descriptor = supported_online_providers()[canonical]
        metadata = get_provider_credential(resolved_workspace_id, canonical)
        return _status_for_provider(descriptor, metadata, resolved_workspace_id)

    @staticmethod
    def set_provider_api_key(
        provider_id: str,
        api_key: str,
        *,
        workspace_id: int | None = None,
        allow_backup: bool = False,
        backend: CredentialSecretBackend | None = None,
    ) -> ProviderCredentialStatus | ProviderCredentialMetadata:
        """Store or replace a provider API key in OS Keychain / vault and save metadata."""
        canonical = normalize_provider_id(provider_id, allow_backup=allow_backup)
        cleaned_key = api_key.strip()
        if not cleaned_key:
            raise ValueError("API key must not be empty")
        if any(char in cleaned_key for char in ("\r", "\n")):
            raise ValueError("API key must not contain newline characters")

        resolved_workspace_id = _resolve_workspace_id(workspace_id)
        active_backend = backend or get_credential_backend()
        existing = get_provider_credential(resolved_workspace_id, canonical)
        reference = existing.credential_ref if existing is not None else secrets.token_hex(16)
        active_backend.set_secret(reference, cleaned_key)
        metadata = upsert_provider_credential(
            workspace_id=resolved_workspace_id,
            provider_id=canonical,
            credential_ref=reference,
            key_hint=format_key_hint(cleaned_key),
            storage_backend=active_backend.backend_name,
        )
        if canonical.startswith(_BACKUP_PROVIDER_PREFIX):
            return metadata
        descriptor = supported_online_providers()[canonical]
        return _status_for_provider(descriptor, metadata, resolved_workspace_id)

    @staticmethod
    def delete_provider_api_key(
        provider_id: str,
        *,
        workspace_id: int | None = None,
        allow_backup: bool = False,
        backend: CredentialSecretBackend | None = None,
    ) -> ProviderCredentialStatus | None:
        """Delete a stored provider API key from OS Keychain / vault and SQLite metadata."""
        canonical = normalize_provider_id(provider_id, allow_backup=allow_backup)
        resolved_workspace_id = _resolve_workspace_id(workspace_id)
        previous_ref = delete_provider_credential(resolved_workspace_id, canonical)
        if previous_ref is not None:
            try:
                active_backend = backend or get_credential_backend()
                active_backend.delete_secret(previous_ref)
            except ProviderCredentialError:
                logger.warning(
                    "Deleted metadata for provider %s but could not remove secret from backend",
                    canonical,
                )
        if canonical.startswith(_BACKUP_PROVIDER_PREFIX):
            return None
        descriptor = supported_online_providers()[canonical]
        return _status_for_provider(descriptor, None, resolved_workspace_id)

    @staticmethod
    def resolve_provider_api_key(
        provider_id: str | None = None,
        *,
        base_url: str | None = None,
        workspace_id: int | None = None,
        backend: CredentialSecretBackend | None = None,
    ) -> str | None:
        """Resolve an online provider API key: Keychain/vault first, then env fallback."""
        canonical: str | None = None
        if provider_id:
            try:
                canonical = normalize_provider_id(provider_id, allow_backup=True)
            except ValueError:
                canonical = None
        if canonical is None and base_url:
            canonical = infer_provider_id_from_base_url(base_url)
        if canonical is None:
            return None

        try:
            resolved_workspace_id = _resolve_workspace_id(workspace_id)
            metadata = get_provider_credential(resolved_workspace_id, canonical)
        except Exception:
            logger.debug("Provider credential lookup skipped for %s", canonical, exc_info=True)
            metadata = None

        if metadata is not None:
            try:
                active_backend = backend or get_credential_backend()
                stored_secret = active_backend.get_secret(metadata.credential_ref)
                if stored_secret:
                    return stored_secret
            except ProviderCredentialError:
                logger.warning(
                    "Unable to read stored credential for provider %s; falling back to env",
                    canonical,
                )

        descriptor = supported_online_providers().get(canonical)
        if descriptor is not None:
            return _resolve_env_api_key(descriptor, workspace_id)
        return None

    @staticmethod
    def resolve_hugging_face_token(
        *,
        workspace_id: int | None = None,
        backend: CredentialSecretBackend | None = None,
    ) -> str | None:
        """Resolve a Hugging Face token: Keychain/vault first, then env fallback."""
        return ProviderCredentialService.resolve_provider_api_key(
            "huggingface",
            workspace_id=workspace_id,
            backend=backend,
        )

    @staticmethod
    def hugging_face_download_token() -> str | Literal[False] | None:
        # Hub clients treat an omitted token or None as permission to use a
        # machine-wide saved login. False explicitly requests anonymous access.
        token = ProviderCredentialService.resolve_hugging_face_token()
        if token is None and not operator_credentials_available():
            return False
        return token

    @staticmethod
    def scrub_backup_provider_secrets(
        workspace_id: int,
        backup_providers: list[dict[str, Any]],
        *,
        backend: CredentialSecretBackend | None = None,
    ) -> list[dict[str, Any]]:
        """Migrate plaintext ``api_key`` values out of backup provider JSON into the vault."""
        sanitized: list[dict[str, Any]] = []
        for index, raw_entry in enumerate(backup_providers):
            if not isinstance(raw_entry, dict):
                continue
            entry = dict(raw_entry)
            raw_secret = entry.pop("api_key", None)
            if isinstance(raw_secret, str) and raw_secret.strip():
                slug_source = f"{entry.get('name') or ''}|{entry.get('base_url') or ''}|{index}"
                slug = hashlib.sha256(slug_source.encode("utf-8")).hexdigest()[:16]
                backup_provider_id = f"{_BACKUP_PROVIDER_PREFIX}{slug}"
                metadata = ProviderCredentialService.set_provider_api_key(
                    backup_provider_id,
                    raw_secret,
                    workspace_id=workspace_id,
                    allow_backup=True,
                    backend=backend,
                )
                assert isinstance(metadata, ProviderCredentialMetadata)
                entry["credential_ref"] = backup_provider_id
                entry["has_api_key"] = True
                entry["key_hint"] = metadata.key_hint
            sanitized.append(entry)
        return sanitized

    @staticmethod
    def sanitize_backup_providers_for_response(
        backup_providers: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Strip any residual plaintext ``api_key`` fields before returning settings over HTTP."""
        sanitized: list[dict[str, Any]] = []
        for raw_entry in backup_providers:
            if not isinstance(raw_entry, dict):
                continue
            entry = dict(raw_entry)
            raw_secret = entry.pop("api_key", None)
            if isinstance(raw_secret, str) and raw_secret.strip():
                entry["has_api_key"] = True
                entry.setdefault("key_hint", format_key_hint(raw_secret))
            sanitized.append(entry)
        return sanitized

    @staticmethod
    def resolve_backup_provider_api_key(
        backup_entry: dict[str, Any],
        *,
        workspace_id: int | None = None,
        backend: CredentialSecretBackend | None = None,
    ) -> str | None:
        """Resolve an API key for a backup provider entry without storing plaintext in SQLite."""
        credential_ref = backup_entry.get("credential_ref")
        if isinstance(credential_ref, str) and credential_ref.strip():
            resolved = ProviderCredentialService.resolve_provider_api_key(
                credential_ref.strip(),
                workspace_id=workspace_id,
                backend=backend,
            )
            if resolved:
                return resolved
        inline_key = backup_entry.get("api_key")
        if isinstance(inline_key, str) and inline_key.strip():
            return inline_key.strip()
        base_url = backup_entry.get("base_url")
        if isinstance(base_url, str) and base_url.strip():
            return ProviderCredentialService.resolve_provider_api_key(
                base_url=base_url.strip(),
                workspace_id=workspace_id,
                backend=backend,
            )
        return None
