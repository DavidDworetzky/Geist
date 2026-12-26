"""Idempotent helper to encrypt legacy plaintext rows in place."""

from __future__ import annotations

import logging

from sqlalchemy import column, inspect, select, table, text
from sqlalchemy.orm import Session

from app.models.database.database import SessionLocal
from app.security.crypto import (
    encrypt_bytes,
    encrypt_text,
    is_encrypted_bytes,
    is_encrypted_text,
)
from app.security.storage_key import get_column_subkey, get_storage_master_key


logger = logging.getLogger(__name__)

_PROCEDURES = {
    "agent_profile": (("profile_key",), ("name",)),
    "project_preferences": (("workspace_id", "chat_id", "root_key"), ("settings",)),
    "project_checkpoint": (("checkpoint_id",), ("snapshot",)),
    "queued_turn": (("item_id",), ("prompt",)),
    "channel_pair": (("pair_id",), ("destination",)),
    "agent_routine": (("routine_id",), ("page_url", "access_policy")),
    "user_skill": (("skill_id",), ("name",)),
    "user_skill_revision": (("skill_id", "revision"), ("instructions",)),
    "user_skill_source": (("skill_id", "revision"), ("source_ids",)),
    "skill_proposal": (("proposal_id",), ("instructions",)),
    "page_version": (("run_id",), ("page_text", "source_url")),
}


def _encrypt_procedures(session: Session, counts: dict[str, int]) -> None:
    # Read raw columns so the type decorators do not decrypt already migrated
    # records or encrypt them twice. Recheck original values before replacing.
    inspector = inspect(session.connection())
    for name, (keys, fields) in _PROCEDURES.items():
        if not inspector.has_table(name):
            continue
        present = {item["name"] for item in inspector.get_columns(name)}
        if not set(keys + fields).issubset(present):
            continue
        data = table(name, *(column(field) for field in keys + fields))
        rows = session.execute(select(data).execution_options(yield_per=100)).mappings()
        for row in rows:
            updates = {}
            query = data.update().where(*(data.c[key] == row[key] for key in keys))
            for field in fields:
                value = row[field]
                if isinstance(value, str) and not is_encrypted_text(value):
                    aad = f"{name}.{field}"
                    key = get_column_subkey(aad)
                    assert key is not None
                    updates[field] = encrypt_text(value, key, aad=aad)
                    query = query.where(data.c[field] == value)
            if updates:
                result = session.connection().execute(query.values(**updates))
                counts[name] += result.rowcount


def encrypt_existing_records() -> dict[str, int]:
    """Re-encrypt legacy plaintext rows across sensitive SQLite tables.

    Returns:
        Mapping of table name to number of rows encrypted.
    """
    counts = dict.fromkeys(("chat_session", "memory_record", "file_uploads", "media_job", *_PROCEDURES), 0)
    if get_storage_master_key() is None:
        return counts
    with SessionLocal() as session:
        chat_subkey = get_column_subkey("chat_session.chat_history")
        assert chat_subkey is not None
        chat_rows = session.execute(
            text("SELECT chat_session_id, chat_history FROM chat_session")
        ).fetchall()
        for session_id, raw_history in chat_rows:
            if isinstance(raw_history, str) and not is_encrypted_text(raw_history):
                encrypted = encrypt_text(raw_history, chat_subkey, aad="chat_session.chat_history")
                session.execute(
                    text(
                        "UPDATE chat_session SET chat_history = :val "
                        "WHERE chat_session_id = :row_id"
                    ),
                    {"val": encrypted, "row_id": session_id},
                )
                counts["chat_session"] += 1

        if inspect(session.connection()).has_table("media_job"):
            recipe_subkey = get_column_subkey("media_job.recipe")
            assert recipe_subkey is not None
            recipes = session.execute(text("SELECT id, recipe FROM media_job")).fetchall()
            for job_id, raw_recipe in recipes:
                if isinstance(raw_recipe, str) and not is_encrypted_text(raw_recipe):
                    encrypted = encrypt_text(raw_recipe, recipe_subkey, aad="media_job.recipe")
                    session.execute(
                        text("UPDATE media_job SET recipe = :val WHERE id = :row_id"),
                        {"val": encrypted, "row_id": job_id},
                    )
                    counts["media_job"] += 1

        memory_subkey = get_column_subkey("memory_record.content")
        assert memory_subkey is not None
        memory_rows = session.execute(
            text("SELECT memory_id, content FROM memory_record")
        ).fetchall()
        for memory_id, raw_content in memory_rows:
            if isinstance(raw_content, str) and not is_encrypted_text(raw_content):
                encrypted = encrypt_text(raw_content, memory_subkey, aad="memory_record.content")
                session.execute(
                    text("UPDATE memory_record SET content = :val WHERE memory_id = :row_id"),
                    {"val": encrypted, "row_id": memory_id},
                )
                counts["memory_record"] += 1

        file_data_subkey = get_column_subkey("file_uploads.file_data")
        file_text_subkey = get_column_subkey("file_uploads.extracted_text")
        assert file_data_subkey is not None and file_text_subkey is not None
        file_rows = session.execute(
            text("SELECT file_id, file_data, extracted_text FROM file_uploads")
        ).fetchall()
        for file_id, raw_data, raw_text in file_rows:
            changed = False
            next_data = raw_data
            next_text = raw_text
            if isinstance(raw_data, bytes | bytearray) and not is_encrypted_bytes(raw_data):
                next_data = encrypt_bytes(
                    bytes(raw_data),
                    file_data_subkey,
                    aad=b"file_uploads.file_data",
                )
                changed = True
            if isinstance(raw_text, str) and not is_encrypted_text(raw_text):
                next_text = encrypt_text(
                    raw_text,
                    file_text_subkey,
                    aad="file_uploads.extracted_text",
                )
                changed = True
            if changed:
                session.execute(
                    text(
                        "UPDATE file_uploads SET file_data = :data, extracted_text = :txt "
                        "WHERE file_id = :row_id"
                    ),
                    {"data": next_data, "txt": next_text, "row_id": file_id},
                )
                counts["file_uploads"] += 1

        _encrypt_procedures(session, counts)
        session.commit()

    if any(counts.values()):
        logger.info("Encrypted legacy plaintext rows at rest: %s", counts)
    return counts
