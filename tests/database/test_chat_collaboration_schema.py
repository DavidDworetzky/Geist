"""Schema and migration tests for collaborative shared sessions and chat artifacts."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError

from app.models.database.chat_collaboration import ChatArtifact, ChatParticipant
from app.models.database.chat_session import (
    ChatSession,
    get_chat_history,
    update_chat_history,
)
from app.models.database.database import Base
from app.models.database.geist_user import GeistUser


def _utcnow_naive() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


def test_collaboration_tables_registered_in_metadata() -> None:
    assert "chat_participant" in Base.metadata.tables
    assert "chat_artifact" in Base.metadata.tables


def test_chat_participant_unique_per_chat_and_subject(tmp_path, monkeypatch) -> None:
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'collab.db'}")
    Base.metadata.create_all(bind=engine)
    session_factory = sa.orm.sessionmaker(bind=engine)

    with session_factory() as session:
        user = GeistUser(username="default", email="default@local", password="")
        session.add(user)
        session.flush()
        chat = ChatSession(
            chat_history="[]",
            create_date=_utcnow_naive(),
            update_date=_utcnow_naive(),
            user_id=user.user_id,
        )
        session.add(chat)
        session.flush()

        session.add(
            ChatParticipant(
                chat_session_id=chat.chat_session_id,
                pitchblend_sub="pb_user_1",
                display_name="Alice",
                role="collaborator",
                added_at=_utcnow_naive(),
            )
        )
        session.commit()

        session.add(
            ChatParticipant(
                chat_session_id=chat.chat_session_id,
                pitchblend_sub="pb_user_1",
                display_name="Alice Duplicate",
                role="collaborator",
                added_at=_utcnow_naive(),
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()


def test_chat_artifact_persists_with_version_and_attribution(tmp_path) -> None:
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'artifact.db'}")
    Base.metadata.create_all(bind=engine)
    session_factory = sa.orm.sessionmaker(bind=engine)

    with session_factory() as session:
        user = GeistUser(username="default", email="default@local", password="")
        session.add(user)
        session.flush()
        chat = ChatSession(
            chat_history="[]",
            create_date=_utcnow_naive(),
            update_date=_utcnow_naive(),
            user_id=user.user_id,
        )
        session.add(chat)
        session.flush()

        artifact = ChatArtifact(
            artifact_id="art_test123",
            chat_session_id=chat.chat_session_id,
            title="Architecture Notes",
            kind="markdown",
            mime_type="text/markdown",
            content_text="# Notes\nShared draft",
            version=1,
            created_by_sub="pb_user_1",
            created_by_name="Alice",
            updated_by_sub="pb_user_1",
            updated_by_name="Alice",
            created_at=_utcnow_naive(),
            updated_at=_utcnow_naive(),
        )
        session.add(artifact)
        session.commit()

        stored = session.query(ChatArtifact).filter(ChatArtifact.artifact_id == "art_test123").one()
        assert stored.title == "Architecture Notes"
        assert stored.content_text == "# Notes\nShared draft"
        assert stored.version == 1
        assert stored.created_by_name == "Alice"


def test_update_chat_history_preserves_optional_author(tmp_path, monkeypatch) -> None:
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'history.db'}")
    Base.metadata.create_all(bind=engine)
    session_factory = sa.orm.sessionmaker(bind=engine)

    from app.models.database import chat_session as chat_session_module

    monkeypatch.setattr(chat_session_module, "SessionLocal", session_factory)

    with session_factory() as session:
        user = GeistUser(username="default", email="default@local", password="")
        session.add(user)
        session.commit()
        user_id = int(user.user_id)

    created = update_chat_history(
        new_user_message="Hello from Alice",
        new_ai_message="Hello Alice!",
        user_id=user_id,
        author={"sub": "pb_alice", "display_name": "Alice", "role": "collaborator"},
    )
    history = get_chat_history(int(created.chat_session_id))
    assert len(history.chat_history) == 1
    assert history.chat_history[0]["user"] == "Hello from Alice"
    assert history.chat_history[0]["author"] == {
        "sub": "pb_alice",
        "display_name": "Alice",
        "role": "collaborator",
    }


def test_chat_artifact_updated_at_refreshes_on_orm_update(tmp_path) -> None:
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'artifact_onupdate.db'}")
    Base.metadata.create_all(bind=engine)
    session_factory = sa.orm.sessionmaker(bind=engine)

    earlier = datetime(2025, 1, 1, 0, 0, 0)
    with session_factory() as session:
        user = GeistUser(username="default", email="default@local", password="")
        session.add(user)
        session.flush()
        chat = ChatSession(
            chat_history="[]",
            create_date=earlier,
            update_date=earlier,
            user_id=user.user_id,
        )
        session.add(chat)
        session.flush()

        artifact = ChatArtifact(
            artifact_id="art_onupdate",
            chat_session_id=chat.chat_session_id,
            title="Initial",
            kind="markdown",
            mime_type="text/markdown",
            content_text="v1",
            version=1,
            created_at=earlier,
            updated_at=earlier,
        )
        session.add(artifact)
        session.commit()

        artifact.title = "Edited"
        session.commit()
        session.refresh(artifact)
        assert artifact.updated_at > earlier


def test_chat_write_lock_skips_new_chats_and_releases_idle_entries() -> None:
    import gc

    from app.models.database import chat_session as chat_session_module

    with chat_session_module._chat_write_lock(None):
        assert -1 not in chat_session_module._CHAT_WRITE_LOCKS

    with chat_session_module._chat_write_lock(999991):
        assert 999991 in chat_session_module._CHAT_WRITE_LOCKS

    gc.collect()
    assert 999991 not in chat_session_module._CHAT_WRITE_LOCKS
