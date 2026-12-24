"""Database models for collaborative shared chat sessions and local chat artifacts."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
)

from app.models.database.database import Base
from app.models.database.encrypted_types import EncryptedText


logger = logging.getLogger(__name__)


def _utcnow_naive() -> datetime:
    """Return a naive UTC timestamp consistent with existing SQLAlchemy columns."""
    return datetime.now(UTC).replace(tzinfo=None)


class ChatParticipant(Base):
    """Represents a Pitchblend login authorized to participate in a specific chat session."""

    __tablename__ = "chat_participant"
    __table_args__ = (
        UniqueConstraint(
            "chat_session_id",
            "pitchblend_sub",
            name="uq_chat_participant_chat_sub",
        ),
        Index("ix_chat_participant_chat_revoked", "chat_session_id", "revoked_at"),
    )

    participant_id = Column(Integer, primary_key=True, autoincrement=True)
    chat_session_id = Column(
        Integer,
        ForeignKey("chat_session.chat_session_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    pitchblend_sub = Column(String(255), nullable=False, index=True)
    display_name = Column(String(255), nullable=False)
    role = Column(String(32), nullable=False, default="collaborator")
    added_by_sub = Column(String(255), nullable=True)
    added_at = Column(DateTime, nullable=False, default=_utcnow_naive)
    revoked_at = Column(DateTime, nullable=True, index=True)


class ChatArtifact(Base):
    """Represents a generable, editable, searchable local artifact scoped to a chat session."""

    __tablename__ = "chat_artifact"
    __table_args__ = (
        Index("ix_chat_artifact_chat_deleted", "chat_session_id", "deleted_at"),
        Index("ix_chat_artifact_chat_updated", "chat_session_id", "updated_at"),
    )

    chat_artifact_id = Column(Integer, primary_key=True, autoincrement=True)
    artifact_id = Column(String(64), nullable=False, unique=True, index=True)
    chat_session_id = Column(
        Integer,
        ForeignKey("chat_session.chat_session_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    title = Column(String(255), nullable=False)
    kind = Column(String(64), nullable=False, default="markdown")
    mime_type = Column(String(128), nullable=False, default="text/markdown")
    content_text = Column(
        EncryptedText(aad="chat_artifact.content_text"),
        nullable=False,
        default="",
    )
    version = Column(Integer, nullable=False, default=1)
    created_by_sub = Column(String(255), nullable=True)
    created_by_name = Column(String(255), nullable=True)
    updated_by_sub = Column(String(255), nullable=True)
    updated_by_name = Column(String(255), nullable=True)
    created_at = Column(DateTime, nullable=False, default=_utcnow_naive)
    updated_at = Column(DateTime, nullable=False, default=_utcnow_naive, onupdate=_utcnow_naive)
    deleted_at = Column(DateTime, nullable=True, index=True)
