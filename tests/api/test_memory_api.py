import importlib
import json

import pytest
from fastapi.testclient import TestClient

from app.models.database.chat_session import ChatSession, update_chat_history
from app.models.database.database import (
    DATABASE_CONFIG,
    Base,
    Session,
    SessionLocal,
    configure_database,
)
from app.models.database.database_config import DatabaseConfig
from app.models.database.geist_user import GeistUser
from app.models.database.memory import MemoryRecord


@pytest.fixture()
def memory_client(tmp_path, monkeypatch):
    original_config = DATABASE_CONFIG
    engine = configure_database(
        DatabaseConfig(
            provider="sqlite",
            database_url=f"sqlite:///{tmp_path / 'memory-api.sqlite3'}",
        )
    )
    importlib.import_module("app.models.database")
    Base.metadata.create_all(bind=engine)
    monkeypatch.setenv("GEIST_JOB_WORKER_ENABLED", "false")
    monkeypatch.setenv("GEIST_MEMORY_IDLE_SECONDS", "0")
    with SessionLocal() as session:
        session.add(
            GeistUser(
                user_id=1,
                workspace_key="default",
                username=None,
                name="Local Workspace",
            )
        )
        session.commit()
    from app.main import create_app

    with TestClient(
        create_app(),
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 50000),
    ) as client:
        yield client
    Session.remove()
    Base.metadata.drop_all(bind=engine)
    configure_database(original_config)


def test_folder_and_chat_memory_settings_api(memory_client):
    folder_response = memory_client.post(
        "/api/v1/memory/folders",
        json={"name": "Private research", "color": "mint"},
    )
    assert folder_response.status_code == 201
    folder_id = folder_response.json()["folder_id"]

    update_chat_history(
        "Hello",
        "Hi",
        session_id=71,
        user_id=1,
        status="completed",
        run_id="api-run",
    )
    settings_response = memory_client.patch(
        "/api/v1/memory/chats/71",
        json={"folder_id": folder_id, "memory_mode": "private"},
    )

    assert settings_response.status_code == 200
    assert settings_response.json()["effective_scope"] == "folder"
    folders = memory_client.get("/api/v1/memory/folders").json()
    assert folders[0]["chat_count"] == 1

    renamed = memory_client.patch(
        f"/api/v1/memory/folders/{folder_id}",
        json={"name": "Renamed research"},
    )
    assert renamed.status_code == 200
    assert renamed.json()["name"] == "Renamed research"

    deleted = memory_client.delete(f"/api/v1/memory/folders/{folder_id}")
    assert deleted.status_code == 204
    settings = memory_client.get("/api/v1/memory/chats/71").json()
    assert settings["folder_id"] is None
    assert settings["effective_scope"] == "private"


def test_memory_api_does_not_expose_another_users_chat(memory_client):
    with SessionLocal() as session:
        session.add(
            GeistUser(
                user_id=2,
                username="other",
                name="Other",
                email="other@example.com",
                password="",
            )
        )
        session.commit()
    update_chat_history(
        "Private",
        "Hidden",
        session_id=72,
        user_id=2,
        status="completed",
        run_id="other-run",
    )

    assert memory_client.get("/api/v1/memory/chats/72").status_code == 404


def test_profile_fact_can_be_corrected_and_deleted(memory_client):
    from app.services.memory_processor import process_chat_memory

    chat = update_chat_history(
        "Remember profile-copper.",
        "Saved",
        session_id=73,
        user_id=1,
        status="completed",
        run_id="profile-run",
    )
    process_chat_memory(
        user_id=1,
        chat_session_id=73,
        expected_revision=chat.memory_revision,
    )
    profile = memory_client.get("/api/v1/memory/profile").json()
    memory_id = profile["facts"][0]["memory_id"]

    corrected = memory_client.patch(
        f"/api/v1/memory/records/{memory_id}",
        json={"content": "The user prefers profile-bronze."},
    )
    assert corrected.status_code == 200
    assert memory_client.get("/api/v1/memory/profile").json()["facts"][0]["origin"] == "edited"
    params = {"memory_id": memory_id, "folder_id": None}
    assert memory_client.post(SOURCE, json=params).status_code == 404
    assert "profile-bronze" in memory_client.get("/api/v1/memory/profile").json()["summary"]
    rejected_secret = memory_client.patch(
        f"/api/v1/memory/records/{memory_id}",
        json={"content": "My API key is never-store-this"},
    )
    assert rejected_secret.status_code == 422

    deleted = memory_client.delete(f"/api/v1/memory/records/{memory_id}")
    assert deleted.status_code == 204
    deleted_profile = memory_client.get("/api/v1/memory/profile").json()
    assert deleted_profile["facts"] == []
    assert deleted_profile["summary"] is None


def _remember(client, folder_id=None):
    from app.services.memory_processor import process_chat_memory

    for text, status in [
        ("Design notes", "completed"),
        ("Remember not to use this", "cancelled"),
        ("For this prototype, I prefer cobalt.", "completed"),
        ("For production, I prefer cobalt.", "completed"),
    ]:
        chat = update_chat_history(
            text, "Acknowledged", session_id=74, user_id=1, folder_id=folder_id, status=status
        )
    process_chat_memory(user_id=1, chat_session_id=74, expected_revision=chat.memory_revision)
    scope = "folder" if folder_id else "user"
    results = client.post(
        "/api/v1/memory/search",
        json={"scope": scope, "folder_id": folder_id, "query": "cobalt"},
    ).json()["results"]
    [fact] = [record for record in results if record["record_type"] == f"{scope}_fact"]
    assert fact["origin"] == "extracted"
    assert any(record["origin"] == "summary" for record in results)
    return {"memory_id": fact["memory_id"], "folder_id": folder_id}


SOURCE = "/api/v1/memory/source"


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Remember that I prefer cobalt.", ["The user asked Geist to remember: I prefer cobalt"]),
        ("Remember x. I prefer cobalt.", []),
    ],
)
def test_first_matching_rule_controls_memory_and_source(memory_client, message, expected):
    from app.services.memory_processor import process_chat_memory

    chat = update_chat_history(message, "OK", session_id=76, user_id=1, status="completed")
    process_chat_memory(user_id=1, chat_session_id=76, expected_revision=chat.memory_revision)
    facts = memory_client.get("/api/v1/memory/profile").json()["facts"]
    assert [fact["content"] for fact in facts] == expected
    if expected:
        params = {"memory_id": facts[0]["memory_id"], "folder_id": None}
        assert memory_client.post(SOURCE, json=params).json()["snippet"] == message


def test_memory_source_verifies_first_extraction_across_non_completed_turns(memory_client):
    params = _remember(memory_client)
    [fact] = memory_client.get("/api/v1/memory/profile").json()["facts"]
    assert fact["origin"] == "extracted"
    assert "prototype" not in fact["content"]
    response = memory_client.post(SOURCE, json=params)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    preview = response.json()
    assert preview["title"] == "Design notes"
    assert preview["role"] == "user" and preview["turn_index"] == 2
    assert preview["snippet"] == "For this prototype, I prefer cobalt."
    assert preview["turn_id"] and preview["timestamp"]
    assert "Acknowledged" not in response.text
    for extra in ({"chat_id": 74}, {"source_id": preview["source_id"]}, {"memory_id": True}):
        assert memory_client.post(SOURCE, json={**params, **extra}).status_code == 422

    with SessionLocal() as session:
        chat = session.get(ChatSession, 74)
        chat.chat_history = json.dumps(json.loads(chat.chat_history)[1:])
        session.commit()
    moved = memory_client.post(SOURCE, json=params).json()
    assert moved["source_id"] == preview["source_id"] and moved["turn_index"] == 1


@pytest.mark.parametrize(
    "change",
    [
        "edited",
        "deleted",
        "disabled",
        "private",
        "local_only",
        "ambiguous",
        "cancelled",
        "other_workspace",
        "legacy",
        "changed_fact",
        "forgotten",
    ],
)
def test_memory_source_rechecks_access_and_identity(memory_client, change):
    params = _remember(memory_client)
    assert memory_client.post(SOURCE, json=params).status_code == 200
    with SessionLocal() as session:
        chat = session.get(ChatSession, 74)
        record = session.get(MemoryRecord, params["memory_id"])
        if change == "disabled":
            chat.memory_enabled = False
        elif change == "private":
            chat.memory_mode = "private"
        elif change == "local_only":
            chat.local_only_taint = True
        elif change == "other_workspace":
            session.add(GeistUser(user_id=2, workspace_key="other", name="Other"))
            session.flush()
            chat.user_id = 2
        elif change == "legacy":
            record.source_message_id = None
        elif change == "changed_fact":
            record.content = "A different fact"
        elif change == "forgotten":
            record.active = False
        else:
            history = json.loads(chat.chat_history)
            if change == "edited":
                history[2]["user"] = "For all projects, I prefer cobalt."
            elif change == "deleted":
                del history[2]
            elif change == "cancelled":
                history[2]["status"] = "cancelled"
            elif change == "ambiguous":
                history.append(history[2])
            chat.chat_history = json.dumps(history)
        session.commit()
    if change == "legacy":
        assert memory_client.get("/api/v1/memory/profile").json()["facts"][0]["origin"] == "unknown"
    response = memory_client.post(SOURCE, json=params)
    assert response.status_code == 404
    assert response.json() == {"detail": "Source unavailable"}
    assert response.headers["cache-control"] == "no-store"


def test_folder_source_requires_current_owned_folder(memory_client):
    folder = memory_client.post("/api/v1/memory/folders", json={"name": "Design"}).json()
    params = _remember(memory_client, folder["folder_id"])
    assert memory_client.post(SOURCE, json=params).status_code == 200
    for folder_id in (None, folder["folder_id"] + 1):
        assert (
            memory_client.post(SOURCE, json={**params, "folder_id": folder_id}).status_code == 404
        )
    with SessionLocal() as session:
        session.get(ChatSession, 74).folder_id = None
        session.commit()
    assert memory_client.post(SOURCE, json=params).status_code == 404


def test_memory_source_rechecks_local_only_mode(memory_client, monkeypatch):
    params = _remember(memory_client)
    with SessionLocal() as session:
        session.get(ChatSession, 74).local_only_taint = True
        session.commit()
    mode = "local_only"
    monkeypatch.setattr("app.services.memory_provenance.get_workspace_privacy_mode", lambda _: mode)
    assert memory_client.post(SOURCE, json=params).json()["local_only"] is True
    mode = "standard"
    assert memory_client.post(SOURCE, json=params).status_code == 404


def test_memory_source_does_not_quote_a_partial_fact_or_sensitive_title(memory_client):
    from app.services.memory_processor import process_chat_memory

    for text in (
        "My password is private.",
        "I prefer cobalt.",
        "Remember blue" + " " * 700 + "sky.",
    ):
        chat = update_chat_history(text, "OK", session_id=75, user_id=1, status="completed")
    process_chat_memory(user_id=1, chat_session_id=75, expected_revision=chat.memory_revision)
    facts = memory_client.get("/api/v1/memory/profile").json()["facts"]
    assert len(facts) == 2
    for fact in facts:
        params = {"memory_id": fact["memory_id"], "folder_id": None}
        result = memory_client.post(SOURCE, json=params)
        if "cobalt" in fact["content"]:
            assert result.json()["title"] == ""
            assert result.json()["snippet"] == "I prefer cobalt."
        else:
            assert result.status_code == 404


def test_memory_edits_do_not_restore_a_cleared_source(memory_client):
    params = _remember(memory_client)
    record_id = params["memory_id"]
    with SessionLocal() as session:
        original = session.get(MemoryRecord, record_id).content
    url = f"/api/v1/memory/records/{record_id}"
    memory_client.patch(url, json={"content": original}).raise_for_status()
    assert memory_client.post(SOURCE, json=params).status_code == 200
    for content in ("The user prefers bronze.", original):
        memory_client.patch(url, json={"content": content}).raise_for_status()
        with SessionLocal() as session:
            record = session.get(MemoryRecord, record_id)
            assert record.user_edited and record.source_message_id is None
        assert memory_client.post(SOURCE, json=params).status_code == 404


def test_memory_source_does_not_disclose_locked_content(memory_client, monkeypatch, caplog):
    from app.security.crypto import DecryptionError

    def locked(*args):
        raise DecryptionError("private failure details")

    monkeypatch.setattr("app.api.v1.endpoints.memory.resolve_memory_source", locked)
    response = memory_client.post(SOURCE, json={"memory_id": 1, "folder_id": None})
    assert "Memory source decryption failed" in caplog.text
    assert "private failure details" not in caplog.text
    assert response.status_code == 404 and response.json() == {"detail": "Source unavailable"}
