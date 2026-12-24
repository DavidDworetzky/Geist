"""Service and tool-registry tests for chat-scoped local artifacts and shared-chat tool ceilings."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
import sqlalchemy as sa

from agents.models.tool_calling import ToolCall, ToolContext
from app.models.database.chat_session import ChatSession
from app.models.database.database import Base
from app.models.database.geist_user import GeistUser
from app.services import chat_artifacts
from app.services.chat_artifacts import (
    ArtifactVersionConflictError,
    create_chat_artifact,
    delete_chat_artifact,
    get_chat_artifact,
    list_chat_artifacts,
    search_chat_artifacts,
    update_chat_artifact,
)
from app.services.chat_collaboration import SHARED_CHAT_ALLOWED_TOOLS
from app.services.tool_registry import build_default_tool_registry


def _utcnow_naive() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


@pytest.fixture
def artifacts_db(tmp_path, monkeypatch):
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'artifacts.db'}")
    Base.metadata.create_all(bind=engine)
    session_factory = sa.orm.sessionmaker(bind=engine)
    monkeypatch.setattr(chat_artifacts, "SessionLocal", session_factory)

    with session_factory() as session:
        user = GeistUser(username="default", email="default@local", password="")
        session.add(user)
        session.flush()
        chat1 = ChatSession(
            chat_history="[]",
            create_date=_utcnow_naive(),
            update_date=_utcnow_naive(),
            user_id=user.user_id,
        )
        chat2 = ChatSession(
            chat_history="[]",
            create_date=_utcnow_naive(),
            update_date=_utcnow_naive(),
            user_id=user.user_id,
        )
        session.add_all([chat1, chat2])
        session.commit()
        return int(chat1.chat_session_id), int(chat2.chat_session_id)


def test_artifact_crud_versioning_and_isolation(artifacts_db) -> None:
    chat1_id, chat2_id = artifacts_db

    created = create_chat_artifact(
        chat1_id,
        title="Release Checklist",
        content="- Verify migrations\n- Run smoke tests",
        kind="markdown",
        actor_sub="pb_owner",
        actor_name="Owner",
    )
    assert created.version == 1
    assert created.mime_type == "text/markdown"
    assert get_chat_artifact(chat1_id, created.artifact_id) == created
    assert get_chat_artifact(chat2_id, created.artifact_id) is None

    updated = update_chat_artifact(
        chat1_id,
        created.artifact_id,
        content="- Verify migrations\n- Run smoke tests\n- Ship PR stack",
        expected_version=1,
        actor_sub="pb_alice",
        actor_name="Alice",
    )
    assert updated.version == 2
    assert updated.updated_by_name == "Alice"

    with pytest.raises(ArtifactVersionConflictError) as conflict:
        update_chat_artifact(
            chat1_id,
            created.artifact_id,
            content="stale overwrite",
            expected_version=1,
        )
    assert conflict.value.expected_version == 1
    assert conflict.value.actual_version == 2

    assert delete_chat_artifact(chat2_id, created.artifact_id) is False
    assert delete_chat_artifact(chat1_id, created.artifact_id, actor_sub="pb_alice") is True
    assert get_chat_artifact(chat1_id, created.artifact_id) is None
    assert list_chat_artifacts(chat1_id) == []


def test_artifact_search_ranks_title_and_extracts_snippets(artifacts_db) -> None:
    chat1_id, chat2_id = artifacts_db

    create_chat_artifact(
        chat1_id,
        title="Pitchblend Protocol Notes",
        content="Noise handshake details and session keys.",
        kind="markdown",
    )
    create_chat_artifact(
        chat1_id,
        title="Scratchpad",
        content="Discussed pitchblend multiplayer presence briefly.",
        kind="text",
    )
    create_chat_artifact(
        chat2_id,
        title="Pitchblend Secret Other Chat",
        content="Must not leak into chat 1 search.",
        kind="markdown",
    )

    matches = search_chat_artifacts(chat1_id, query="pitchblend")
    assert len(matches) == 2
    assert matches[0]["title"] == "Pitchblend Protocol Notes"
    assert "pitchblend" in matches[1]["snippet"].lower()


def test_tool_registry_artifact_tools_and_shared_chat_ceiling(artifacts_db) -> None:
    chat1_id, _chat2_id = artifacts_db
    registry = build_default_tool_registry()

    shared_context = ToolContext(
        workspace_id=1,
        chat_id=chat1_id,
        run_id="run_shared_1",
        actor_sub="pb_alice",
        actor_name="Alice",
        shared_chat=True,
    )
    exposed_names = {d.name for d in registry.definitions_for_context(shared_context)}
    assert exposed_names == SHARED_CHAT_ALLOWED_TOOLS

    blocked = registry.execute(
        ToolCall.create("documents.search", {"query": "secret"}),
        shared_context,
    )
    assert blocked.status == "failed"
    assert blocked.error == "shared_chat_policy_blocked"

    created = registry.execute(
        ToolCall.create(
            "artifacts.create",
            {"title": "Shared Spec", "content": "Initial draft", "kind": "markdown"},
        ),
        shared_context,
    )
    assert created.status == "succeeded"
    artifact_id = json.loads(created.content)["artifact"]["artifact_id"]

    updated = registry.execute(
        ToolCall.create(
            "artifacts.update",
            {"artifact_id": artifact_id, "content": "Updated draft", "expected_version": 1},
        ),
        shared_context,
    )
    assert updated.status == "succeeded"
    assert json.loads(updated.content)["artifact"]["version"] == 2

    # Mutating artifact tools must be registered with side_effect='write'.
    defs_by_name = {d.name: d for d in registry.definitions_for_context(shared_context)}
    assert defs_by_name["artifacts.create"].side_effect == "write"
    assert defs_by_name["artifacts.update"].side_effect == "write"

    # Stale expected_version returns structured version_conflict with actual_version.
    conflict = registry.execute(
        ToolCall.create(
            "artifacts.update",
            {"artifact_id": artifact_id, "content": "Stale draft", "expected_version": 1},
        ),
        shared_context,
    )
    assert conflict.status == "failed"
    assert conflict.error == "version_conflict"
    conflict_body = json.loads(conflict.content)
    assert conflict_body["expected_version"] == 1
    assert conflict_body["actual_version"] == 2

    # Missing artifact returns structured not_found error.
    missing = registry.execute(
        ToolCall.create(
            "artifacts.update",
            {"artifact_id": "art_does_not_exist", "content": "x", "expected_version": 1},
        ),
        shared_context,
    )
    assert missing.status == "failed"
    assert missing.error == "not_found"

    # Empty update (no mutable fields) or missing expected_version fails schema validation.
    empty_update = registry.execute(
        ToolCall.create(
            "artifacts.update",
            {"artifact_id": artifact_id, "expected_version": 2},
        ),
        shared_context,
    )
    assert empty_update.status == "failed"

    unversioned_update = registry.execute(
        ToolCall.create(
            "artifacts.update",
            {"artifact_id": artifact_id, "content": "No version"},
        ),
        shared_context,
    )
    assert unversioned_update.status == "failed"

    searched = registry.execute(
        ToolCall.create("artifacts.search", {"query": "Updated"}),
        shared_context,
    )
    assert searched.status == "succeeded"
    assert len(json.loads(searched.content)["matches"]) == 1
