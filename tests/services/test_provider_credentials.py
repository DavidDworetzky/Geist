"""Tests for OS-Keychain / safeStorage provider API key storage and redacted API."""

from __future__ import annotations

import base64
import secrets
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agents.agent_context import AgentContext
from agents.online_agent import OnlineAgent
from app.api.v1.endpoints.provider_credentials import router as credentials_router
from app.database_upgrade import upgrade_database
from app.models.database.database import DATABASE_CONFIG, configure_database
from app.models.database.database_config import DatabaseConfig
from app.models.database.geist_user import ensure_default_workspace
from app.models.user_settings import UserSettingsUpdate
from app.security.operator import (
    OperatorCapability,
    OperatorPrincipal,
    get_operator_principal,
)
from app.services.provider_credentials import (
    MasterKeyVaultBackend,
    ProviderCredentialService,
)
from app.services.user_settings_service import UserSettingsService


@pytest.fixture()
def isolated_vault_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Configure an isolated SQLite DB and safeStorage master-key vault."""
    db_path = tmp_path / "creds.sqlite3"
    data_dir = tmp_path / "data"
    master_key_b64 = base64.b64encode(secrets.token_bytes(32)).decode("ascii")
    monkeypatch.setenv("GEIST_DATA_DIR", str(data_dir))
    monkeypatch.setenv("GEIST_MASTER_KEY", master_key_b64)
    for env_name in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "GROK_API_KEY",
        "HUGGING_FACE_HUB_TOKEN",
        "HF_TOKEN",
    ):
        monkeypatch.delenv(env_name, raising=False)

    original = DATABASE_CONFIG
    configure_database(DatabaseConfig(provider="sqlite", database_url=f"sqlite:///{db_path}"))
    upgrade_database()
    workspace = ensure_default_workspace()
    try:
        yield workspace.workspace_id, db_path, data_dir
    finally:
        configure_database(original)


def test_vault_stores_key_outside_sqlite_and_overrides_env(
    isolated_vault_db,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace_id, db_path, data_dir = isolated_vault_db
    env_secret = "sk-env-fallback-9999"
    vault_secret = "sk-vault-primary-1234"
    monkeypatch.setenv("OPENAI_API_KEY", env_secret)

    # Before storing in vault, env fallback is used.
    assert (
        ProviderCredentialService.resolve_provider_api_key("openai", workspace_id=workspace_id)
        == env_secret
    )

    # Store in vault; vault must take precedence over env var.
    status = ProviderCredentialService.set_provider_api_key(
        "openai",
        vault_secret,
        workspace_id=workspace_id,
    )
    assert status.configured is True
    assert status.source == "vault"
    assert status.key_hint == "••••1234"
    assert (
        ProviderCredentialService.resolve_provider_api_key("openai", workspace_id=workspace_id)
        == vault_secret
    )

    # Verify raw secret NEVER appears anywhere in the SQLite database file or vault file in plaintext.
    raw_db_bytes = db_path.read_bytes()
    assert vault_secret.encode("utf-8") not in raw_db_bytes
    vault_file = data_dir / "provider_vault.json"
    assert vault_file.is_file()
    assert vault_secret not in vault_file.read_text(encoding="utf-8")

    # Deleting falls back to env var cleanly.
    deleted_status = ProviderCredentialService.delete_provider_api_key(
        "openai",
        workspace_id=workspace_id,
    )
    assert deleted_status is not None
    assert deleted_status.source == "environment"
    assert (
        ProviderCredentialService.resolve_provider_api_key("openai", workspace_id=workspace_id)
        == env_secret
    )


def test_backup_provider_plaintext_api_keys_are_scrubbed_on_save(isolated_vault_db) -> None:
    workspace_id, db_path, _data_dir = isolated_vault_db
    secret_backup_key = "test-backup-key-7788"

    UserSettingsService.get_or_create_workspace_settings_by_id(workspace_id)
    updated = UserSettingsService.update_workspace_settings_by_id(
        workspace_id,
        UserSettingsUpdate(
            backup_providers=[
                {
                    "name": "openrouter-backup",
                    "base_url": "https://openrouter.ai/api/v1",
                    "model": "openai/gpt-4o-mini",
                    "api_key": secret_backup_key,
                    "priority": 1,
                }
            ]
        ),
    )
    assert updated is not None
    assert len(updated.backup_providers) == 1
    stored_entry = updated.backup_providers[0]
    assert "api_key" not in stored_entry
    assert stored_entry["has_api_key"] is True
    assert stored_entry["key_hint"] == "••••7788"
    assert stored_entry["credential_ref"].startswith("backup:")

    # Confirm SQLite does not contain the plaintext backup secret.
    with sqlite3.connect(db_path) as conn:
        row_text = conn.execute("SELECT backup_providers FROM user_settings").fetchone()[0]
    assert secret_backup_key not in row_text

    # Confirm runtime resolution recovers the backup secret via credential_ref.
    resolved = ProviderCredentialService.resolve_backup_provider_api_key(
        stored_entry,
        workspace_id=workspace_id,
    )
    assert resolved == secret_backup_key


def test_online_agent_resolves_vault_key_before_env(
    isolated_vault_db,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace_id, _db_path, _data_dir = isolated_vault_db
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-env-key-0000")
    ProviderCredentialService.set_provider_api_key(
        "openrouter",
        "or-vault-key-4321",
        workspace_id=workspace_id,
    )
    mock_context = MagicMock(spec=AgentContext)
    agent = OnlineAgent(
        agent_context=mock_context,
        base_url="https://openrouter.ai/api/v1",
        model="openai/gpt-4o-mini",
    )
    try:
        assert agent.api_key == "or-vault-key-4321"
        assert agent.headers["Authorization"] == "Bearer or-vault-key-4321"
    finally:
        agent.client.close()


def test_credentials_api_endpoints_never_echo_secrets_and_enforce_capabilities(
    isolated_vault_db,
) -> None:
    workspace_id, _db_path, _data_dir = isolated_vault_db
    app = FastAPI()
    app.include_router(credentials_router, prefix="/api/v1/credentials")

    full_principal = OperatorPrincipal(
        subject="test-operator",
        authentication_method="loopback",
        workspace_id=workspace_id,
        is_loopback=True,
        capabilities=frozenset(OperatorCapability),
    )
    app.dependency_overrides[get_operator_principal] = lambda: full_principal
    client = TestClient(app)

    secret = "test-anthropic-key-5678"
    put_resp = client.put(
        "/api/v1/credentials/providers/anthropic",
        json={"api_key": secret},
    )
    assert put_resp.status_code == 200
    assert put_resp.headers.get("cache-control") == "no-store"
    assert secret not in put_resp.text
    body = put_resp.json()
    assert body["provider_id"] == "anthropic"
    assert body["configured"] is True
    assert body["key_hint"] == "••••5678"

    list_resp = client.get("/api/v1/credentials/providers")
    assert list_resp.status_code == 200
    assert list_resp.headers.get("cache-control") == "no-store"
    assert secret not in list_resp.text

    # Read-only principal must be denied PUT/DELETE (403).
    readonly_principal = OperatorPrincipal(
        subject="readonly",
        authentication_method="loopback",
        workspace_id=workspace_id,
        is_loopback=True,
        capabilities=frozenset({OperatorCapability.WORKSPACE_READ}),
    )
    app.dependency_overrides[get_operator_principal] = lambda: readonly_principal
    assert (
        client.put(
            "/api/v1/credentials/providers/openai", json={"api_key": "sk-denied"}
        ).status_code
        == 403
    )
    assert client.delete("/api/v1/credentials/providers/anthropic").status_code == 403

    # Full principal can delete.
    app.dependency_overrides[get_operator_principal] = lambda: full_principal
    del_resp = client.delete("/api/v1/credentials/providers/anthropic")
    assert del_resp.status_code == 200
    assert del_resp.json()["configured"] is False


def test_master_key_vault_backend_roundtrip(tmp_path: Path) -> None:
    backend = MasterKeyVaultBackend(secrets.token_bytes(32), vault_path=tmp_path / "v.json")
    ref = secrets.token_hex(16)
    backend.set_secret(ref, "sk-test-roundtrip")
    assert backend.get_secret(ref) == "sk-test-roundtrip"
    backend.delete_secret(ref)
    assert backend.get_secret(ref) is None


def test_hugging_face_token_credential_store_and_env_fallbacks(
    isolated_vault_db,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace_id, db_path, data_dir = isolated_vault_db
    hf_env_fallback = "hf_env_fallback_1111"
    hub_env_fallback = "hf_hub_fallback_2222"
    vault_token = "hf_vault_primary_3333"

    # Unconfigured initially, but present in supported provider statuses.
    statuses = {
        item.provider_id: item
        for item in ProviderCredentialService.list_provider_statuses(workspace_id)
    }
    assert "huggingface" in statuses
    assert statuses["huggingface"].configured is False
    assert statuses["huggingface"].source == "none"
    assert ProviderCredentialService.resolve_hugging_face_token(workspace_id=workspace_id) is None

    # HF_TOKEN works as an environment fallback when nothing is stored.
    monkeypatch.setenv("HF_TOKEN", hf_env_fallback)
    assert (
        ProviderCredentialService.resolve_hugging_face_token(workspace_id=workspace_id)
        == hf_env_fallback
    )
    hf_env_status = ProviderCredentialService.get_provider_status(
        "huggingface", workspace_id=workspace_id
    )
    assert hf_env_status.configured is True
    assert hf_env_status.source == "environment"
    assert hf_env_status.key_hint == "••••1111"

    # HUGGING_FACE_HUB_TOKEN takes precedence over HF_TOKEN among env vars.
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", hub_env_fallback)
    assert (
        ProviderCredentialService.resolve_hugging_face_token(workspace_id=workspace_id)
        == hub_env_fallback
    )

    # Storing via API / alias stores outside SQLite and overrides env vars.
    app = FastAPI()
    app.include_router(credentials_router, prefix="/api/v1/credentials")
    principal = OperatorPrincipal(
        subject="test-operator",
        authentication_method="loopback",
        workspace_id=workspace_id,
        is_loopback=True,
        capabilities=frozenset(OperatorCapability),
    )
    app.dependency_overrides[get_operator_principal] = lambda: principal
    client = TestClient(app)

    put_resp = client.put("/api/v1/credentials/providers/hf", json={"api_key": vault_token})
    assert put_resp.status_code == 200
    assert vault_token not in put_resp.text
    put_body = put_resp.json()
    assert put_body["provider_id"] == "huggingface"
    assert put_body["configured"] is True
    assert put_body["source"] == "vault"
    assert put_body["key_hint"] == "••••3333"

    assert (
        ProviderCredentialService.resolve_hugging_face_token(workspace_id=workspace_id)
        == vault_token
    )
    # Hub tokens must never be resolved via arbitrary inference base URLs.
    assert (
        ProviderCredentialService.resolve_provider_api_key(
            base_url="https://huggingface.co/v1",
            workspace_id=workspace_id,
        )
        is None
    )
    assert (
        ProviderCredentialService.resolve_provider_api_key(
            base_url="https://huggingface.co.attacker.example/v1",
            workspace_id=workspace_id,
        )
        is None
    )
    assert vault_token.encode("utf-8") not in db_path.read_bytes()
    assert vault_token not in (data_dir / "provider_vault.json").read_text(encoding="utf-8")

    # Deleting stored token falls back cleanly to environment variables.
    del_resp = client.delete("/api/v1/credentials/providers/huggingface")
    assert del_resp.status_code == 200
    assert del_resp.json()["source"] == "environment"
    assert (
        ProviderCredentialService.resolve_hugging_face_token(workspace_id=workspace_id)
        == hub_env_fallback
    )
