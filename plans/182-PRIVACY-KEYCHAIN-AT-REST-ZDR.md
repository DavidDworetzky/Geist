# PHA-110: OS Keychain Credentials, At-Rest Encryption, Log Redaction, and Strict-ZDR / Local-Only Mode

## Existing Implementation
- **Operator & Loopback Security (`app/security/operator.py`, `app/loopback_security.py`)**: Enforces loopback Host/Origin checks and `GeistOperator` token authentication with `OperatorCapability` scopes.
- **Database Layer (`app/models/database/`)**: SQLite default storage via `SQLiteProvider` (`app/models/database/database_config.py`) with Alembic migrations managed by `app/database_upgrade.py`.
- **Settings & Models (`app/models/database/user_settings.py`, `app/services/user_settings_service.py`, `agents/online_agent.py`)**: Online provider keys were previously read only from process environment variables or stored in plaintext inside `user_settings.backup_providers` JSON.
- **Sensitive Tables**: `chat_session.chat_history`, `memory_record.content`, `file_uploads.file_data`, and `file_uploads.extracted_text` are stored in plaintext.

## Stacked Implementation Plan

### PR 1: OS-Keychain / safeStorage Provider API Key Store & Redacted UI Management
- **`app/security/crypto.py`**: Zero-dependency RFC 5869 HKDF-SHA256 + NIST FIPS 202 SHAKE256 stream encryption + HMAC-SHA256 Encrypt-then-MAC authenticated encryption (`enc:v1:` envelope) with constant-time verification and AAD binding (portable across macOS, Linux, and Windows without `dlopen`ing system `libcrypto`).
- **`app/security/operator.py`**: Add `OperatorCapability.SETTINGS_WRITE`.
- **`app/models/database/provider_credential.py` + Alembic migration**: Store only non-secret provider credential metadata (`workspace_id`, `provider_id`, `credential_ref`, `key_hint`, `storage_backend`, timestamps) in SQLite.
- **`app/services/provider_credentials.py`**: Store raw API keys in macOS Keychain (`Security.framework`), Linux Secret Service (`secret-tool`), Windows DPAPI (`crypt32`), or a Pitchblend Desktop `safeStorage`-backed encrypted vault (`GEIST_MASTER_KEY` / `GEIST_KEY_FILE` / `GEIST_STORAGE_KEY_B64`). Automatically scrub legacy plaintext `api_key` values out of `user_settings.backup_providers`.
- **`app/api/v1/endpoints/provider_credentials.py`**: Operator-gated `GET /PUT /DELETE /api/v1/credentials/providers` endpoints with `Cache-Control: no-store` that never echo secrets.
- **`agents/online_agent.py`**: Resolve primary and backup provider keys from the credential store first, falling back to environment variables.
- **`client/geist/src/Components/ProviderCredentialsSection.tsx` & `Settings.tsx`**: Redacted provider API key management UI under Models and Providers.

### PR 2: At-Rest Sensitive Data Encryption & Server Log Redaction
- **`app/security/storage_key.py`**: 256-bit at-rest master key lifecycle backed by `safeStorage` env/file injection (immediately scrubbed from `os.environ`) or OS Keychain, with per-table/column HKDF subkey derivation.
- **`app/models/database/encrypted_types.py`**: Transparent SQLAlchemy `TypeDecorator` classes (`EncryptedString`, `EncryptedText`, `EncryptedLargeBinary`) with AAD binding, fail-closed tag verification, and backward-compatible legacy plaintext reads.
- **Protected Columns**: `ChatSession.chat_history`, `MemoryRecord.content`, `FileUpload.file_data`, `FileUpload.extracted_text`.
- **`app/models/database/database_config.py`**: Optional SQLCipher `PRAGMA key` hook when a SQLCipher driver is enabled.
- **`app/services/at_rest_migration.py`**: Idempotent migration helper to encrypt legacy plaintext rows.
- **`app/logging_redaction.py`**: `SensitiveDataRedactionFilter` installed on root, `app`, `agents`, `uvicorn`, and `httpx` loggers to scrub bearer tokens, `GeistOperator` tokens, provider API keys, and raw secrets.

### PR 3: Strict-ZDR & Local-Only Privacy Guardrail + UI Warning
- **`user_settings.privacy_mode` & `chat_session.local_only_taint` + Alembic migration**: Persist workspace privacy posture (`standard`, `strict_zdr`, `local_only`) and local-only chat taint.
- **`app/services/privacy_policy.py`**:
  - `local_only`: Hard-blocks outbound `OnlineAgent` inference, backup cloud fallbacks, and outbound cloud tools (`web.search`, online `image.generate`) with HTTP 403 / `PrivacyPolicyError`.
  - `strict_zdr`: Allows local models and OpenRouter with mandatory `"provider": {"data_collection": "deny", "zdr": True}` payload injection; blocks unverified hosted cloud providers.
- **`client/geist/src/Components/PrivacySettingsSection.tsx` & Chat Model Switcher**: Privacy & Data Protection settings tab (mode selector + encryption/keychain status) and confirmation modal before switching a local/private chat to a cloud model.
