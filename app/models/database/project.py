"""Profile-local project preferences and bounded working file preimages."""

from sqlalchemy import Column, DateTime, ForeignKey, Index, Integer, String

from app.models.database.database import Base
from app.models.database.encrypted_types import EncryptedText


class ProjectPreferences(Base):
    __tablename__ = "project_preferences"

    workspace_id = Column(
        Integer, ForeignKey("geist_user.user_id", ondelete="CASCADE"), primary_key=True
    )
    chat_id = Column(
        Integer, ForeignKey("chat_session.chat_session_id", ondelete="CASCADE"), primary_key=True
    )
    root_key = Column(String(64), primary_key=True)
    settings = Column(EncryptedText(aad="project_preferences.settings"), nullable=False)


class ProjectCheckpoint(Base):
    __tablename__ = "project_checkpoint"
    __table_args__ = (
        Index("ix_project_history", "workspace_id", "chat_id", "root_key", "created_at"),
    )

    checkpoint_id = Column(String(32), primary_key=True)
    workspace_id = Column(
        Integer, ForeignKey("geist_user.user_id", ondelete="CASCADE"), nullable=False
    )
    chat_id = Column(
        Integer, ForeignKey("chat_session.chat_session_id", ondelete="CASCADE"), nullable=False
    )
    root_key = Column(String(64), nullable=False)
    created_at = Column(DateTime, nullable=False)
    snapshot = Column(EncryptedText(aad="project_checkpoint.snapshot"), nullable=False)
