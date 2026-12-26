"""Tests for transparent at-rest SQLite column encryption and legacy migration."""

from __future__ import annotations

import base64
import os
import secrets
import sqlite3
from pathlib import Path

import pytest

from app.database_upgrade import upgrade_database
from app.models.database.chat_session import get_chat_history, update_chat_history
from app.models.database.database import DATABASE_CONFIG, SessionLocal, configure_database
from app.models.database.database_config import DatabaseConfig
from app.models.database.file_upload import (
    FileUploadModel,
    create_file_upload,
    get_file_upload_by_id,
)
from app.models.database.geist_user import ensure_default_workspace
from app.models.database.memory import MemoryRecord
from app.security.crypto import DecryptionError, is_encrypted_bytes, is_encrypted_text
from app.security.storage_key import (
    STORAGE_KEY_B64_ENV,
    get_storage_key_status,
    get_storage_master_key,
    reset_storage_key_cache,
)
from app.services.at_rest_migration import encrypt_existing_records


@pytest.fixture()
def encrypted_sqlite_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provision an isolated SQLite DB with an injected safeStorage key."""
    reset_storage_key_cache()
    db_path = tmp_path / "encrypted.sqlite3"
    key_b64 = base64.b64encode(secrets.token_bytes(32)).decode("ascii")
    monkeypatch.setenv(STORAGE_KEY_B64_ENV, key_b64)
    monkeypatch.delenv("GEIST_AT_REST_ENCRYPTION", raising=False)

    original = DATABASE_CONFIG
    configure_database(DatabaseConfig(provider="sqlite", database_url=f"sqlite:///{db_path}"))
    upgrade_database()
    workspace = ensure_default_workspace()
    try:
        yield workspace.workspace_id, db_path, key_b64
    finally:
        reset_storage_key_cache()
        configure_database(original)


def test_storage_key_scrubs_env_variable_after_load(encrypted_sqlite_db) -> None:
    _workspace_id, _db_path, _key_b64 = encrypted_sqlite_db
    master_key = get_storage_master_key()
    assert master_key is not None and len(master_key) == 32
    assert STORAGE_KEY_B64_ENV not in os.environ
    status = get_storage_key_status()
    assert status.enabled is True
    assert status.backend == "safe_storage"
    assert status.key_id is not None and len(status.key_id) == 8


def test_chat_memory_and_file_columns_are_encrypted_at_rest_and_transparent_on_read(
    encrypted_sqlite_db,
) -> None:
    workspace_id, db_path, _key_b64 = encrypted_sqlite_db
    secret_prompt = "Confidential merger terms: Project Nightingale"
    secret_reply = "Acknowledged Project Nightingale details"
    secret_memory = "User lives at 42 Secret Lane"
    secret_file_bytes = b"%PDF-1.4\nTop Secret Financial Ledger\n"
    secret_extracted = "Top Secret Financial Ledger extracted text"

    chat = update_chat_history(
        new_user_message=secret_prompt,
        new_ai_message=secret_reply,
        user_id=workspace_id,
    )
    loaded_chat = get_chat_history(int(chat.chat_session_id))
    assert loaded_chat[0]["user"] == secret_prompt
    assert loaded_chat[0]["ai"] == secret_reply

    with SessionLocal() as session:
        mem = MemoryRecord(
            user_id=workspace_id,
            scope="global",
            record_type="fact",
            content=secret_memory,
            content_hash="a" * 64,
        )
        session.add(mem)
        session.commit()
        mem_id = int(mem.memory_id)

    with SessionLocal() as session:
        loaded_mem = session.query(MemoryRecord).filter_by(memory_id=mem_id).one()
        assert loaded_mem.content == secret_memory

    uploaded = create_file_upload(
        FileUploadModel(
            filename="ledger.pdf",
            original_filename="ledger.pdf",
            file_data=secret_file_bytes,
            file_size=len(secret_file_bytes),
            mime_type="application/pdf",
            file_hash="b" * 64,
            user_id=workspace_id,
            extracted_text=secret_extracted,
            is_processed=True,
        )
    )
    loaded_file = get_file_upload_by_id(int(uploaded.file_id or 0))
    assert loaded_file is not None
    assert loaded_file.file_data == secret_file_bytes
    assert loaded_file.extracted_text == secret_extracted

    # Inspect raw SQLite rows directly: NONE of the plaintext strings/bytes may appear!
    with sqlite3.connect(db_path) as conn:
        raw_chat = conn.execute(
            "SELECT chat_history FROM chat_session WHERE chat_session_id = ?",
            (int(chat.chat_session_id),),
        ).fetchone()[0]
        raw_mem = conn.execute(
            "SELECT content FROM memory_record WHERE memory_id = ?",
            (mem_id,),
        ).fetchone()[0]
        raw_file_data, raw_extracted = conn.execute(
            "SELECT file_data, extracted_text FROM file_uploads WHERE file_id = ?",
            (int(uploaded.file_id or 0),),
        ).fetchone()

    assert is_encrypted_text(raw_chat)
    assert secret_prompt not in raw_chat
    assert is_encrypted_text(raw_mem)
    assert secret_memory not in raw_mem
    assert is_encrypted_bytes(raw_file_data)
    assert secret_file_bytes not in raw_file_data
    assert is_encrypted_text(raw_extracted)
    assert secret_extracted not in raw_extracted


def test_procedure_migration_encrypts_legacy_revisions_and_source_urls(encrypted_sqlite_db):
    from app.models.database.agent_routine import create_routine, get_routine
    from app.models.database.user_skill import UserSkillRevision

    workspace, db_path, _ = encrypted_sqlite_db
    page = "https://example.org/updates?project=private"
    access = {"profile": "workspace", "accounts": [], "recipients": ["team@example.test"]}
    procedure = create_routine(
        workspace, "Review", "Review", page_url=page, page_approved=True, access=access
    )
    with sqlite3.connect(db_path) as conn:
        assert is_encrypted_text(conn.execute("SELECT page_url FROM agent_routine").fetchone()[0])
        assert is_encrypted_text(conn.execute("SELECT access_policy FROM agent_routine").fetchone()[0])
        conn.execute("UPDATE agent_routine SET page_url = ?", (page,))
        conn.execute(
            "INSERT INTO user_skill (skill_id,workspace_id,name,name_key,current_revision,enabled,created_at) "
            "VALUES ('skill', ?, 'Report', 'key', 1, 1, CURRENT_TIMESTAMP)",
            (workspace,),
        )
        for revision in (1, 2):
            conn.execute(
                "INSERT INTO user_skill_revision VALUES ('skill', ?, 'manual', ?, NULL, CURRENT_TIMESTAMP)",
                (revision, f"Revision {revision}"),
            )
    counts = encrypt_existing_records()
    assert counts["agent_routine"] == 1 and counts["user_skill_revision"] == 2
    assert get_routine(procedure.routine_id).page_url == page
    assert get_routine(procedure.routine_id).access.model_dump() == access
    with SessionLocal() as db:
        assert db.get(UserSkillRevision, ("skill", 2)).instructions == "Revision 2"
    assert not any(encrypt_existing_records().values())


def test_tampered_ciphertext_in_sqlite_fails_closed(encrypted_sqlite_db) -> None:
    workspace_id, db_path, _key_b64 = encrypted_sqlite_db
    chat = update_chat_history(
        new_user_message="Untampered message",
        new_ai_message="Reply",
        user_id=workspace_id,
    )
    with sqlite3.connect(db_path) as conn:
        raw = conn.execute(
            "SELECT chat_history FROM chat_session WHERE chat_session_id = ?",
            (int(chat.chat_session_id),),
        ).fetchone()[0]
        tampered = raw[:-4] + ("AAAA" if not raw.endswith("AAAA") else "BBBB")
        conn.execute(
            "UPDATE chat_session SET chat_history = ? WHERE chat_session_id = ?",
            (tampered, int(chat.chat_session_id)),
        )
        conn.commit()

    with pytest.raises(DecryptionError):
        get_chat_history(int(chat.chat_session_id))


def test_legacy_plaintext_rows_read_transparently_and_migrate_in_place(
    encrypted_sqlite_db,
) -> None:
    workspace_id, db_path, _key_b64 = encrypted_sqlite_db
    legacy_history = '[{"user": "legacy prompt", "ai": "legacy answer"}]'
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO chat_session (chat_history, user_id, memory_enabled, memory_mode, "
            "memory_revision, memory_processed_revision) VALUES (?, ?, 1, 'public', 0, 0)",
            (legacy_history, workspace_id),
        )
        legacy_id = cursor.lastrowid
        conn.execute(
            "INSERT INTO media_job (id,user_id,model,status,request_key,request_hash,created,recipe) "
            "VALUES ('legacy',?,'wan-1.3b','failed','key','hash',CURRENT_TIMESTAMP,?)",
            (workspace_id, '{"prompt":"legacy prompt"}'),
        )
        conn.commit()

    # Legacy plaintext row reads without error even while encryption is active.
    loaded = get_chat_history(int(legacy_id))
    assert loaded[0]["user"] == "legacy prompt"

    # Running migration encrypts legacy rows idempotently.
    first_pass = encrypt_existing_records()
    assert first_pass["chat_session"] >= 1
    assert first_pass["media_job"] == 1
    with sqlite3.connect(db_path) as conn:
        stored = conn.execute("SELECT recipe FROM media_job WHERE id = 'legacy'").fetchone()[0]
        assert is_encrypted_text(stored) and "legacy prompt" not in stored
    second_pass = encrypt_existing_records()
    assert set(second_pass) == {
        "chat_session", "memory_record", "file_uploads", "media_job", "agent_routine",
        "user_skill", "user_skill_revision", "user_skill_source", "skill_proposal", "page_version",
        "agent_profile", "project_preferences", "project_checkpoint", "queued_turn", "channel_pair",
    }
    assert not any(second_pass.values())

    with sqlite3.connect(db_path) as conn:
        raw_after = conn.execute(
            "SELECT chat_history FROM chat_session WHERE chat_session_id = ?",
            (legacy_id,),
        ).fetchone()[0]
    assert is_encrypted_text(raw_after)
    assert "legacy prompt" not in raw_after
    assert get_chat_history(int(legacy_id))[0]["user"] == "legacy prompt"


def test_recall_decrypts_only_eligible_chats_and_rechecks_the_key(encrypted_sqlite_db):
    from app.schemas.conversation_search import RecallParams
    from app.services.conversation_search import resolve_recall_source, search_for_recall

    workspace_id, db_path, _ = encrypted_sqlite_db
    source = update_chat_history("secret evidence", None, user_id=workspace_id)
    hidden = update_chat_history("hidden", None, user_id=workspace_id, memory_enabled=False)
    chat_id = int(source.chat_session_id)
    with sqlite3.connect(db_path) as conn:
        raw = conn.execute(
            "SELECT chat_history FROM chat_session WHERE chat_session_id = ?",
            (hidden.chat_session_id,),
        ).fetchone()[0]
        assert is_encrypted_text(raw)
        conn.execute(
            "UPDATE chat_session SET chat_history = ? WHERE chat_session_id = ?",
            (raw[:-4] + ("AAAA" if not raw.endswith("AAAA") else "BBBB"), hidden.chat_session_id),
        )
    [hit] = search_for_recall(workspace_id, chat_id, RecallParams(query="evidence")).matches
    assert hit.snippet == "secret evidence"
    assert resolve_recall_source(workspace_id, chat_id, chat_id, hit.source_id)
    reset_storage_key_cache()
    with pytest.raises(DecryptionError):
        resolve_recall_source(workspace_id, chat_id, chat_id, hit.source_id)
