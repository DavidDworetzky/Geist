"""Workspace procedures, versioned independently from disposable source links."""

from datetime import datetime

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Integer,
    String,
    UniqueConstraint,
    event,
    inspect,
)
from sqlalchemy.engine import Connection
from sqlalchemy.orm import Mapper

from app.models.database.chat_session import ChatSession
from app.models.database.database import Base
from app.models.database.encrypted_types import EncryptedText


class UserSkill(Base):
    __tablename__ = "user_skill"
    __table_args__ = (UniqueConstraint("workspace_id", "name_key", name="uq_user_skill_name"),)

    skill_id: str = Column(String(32), primary_key=True)
    workspace_id: int = Column(
        Integer, ForeignKey("geist_user.user_id", ondelete="CASCADE"), nullable=False
    )
    name = Column(EncryptedText(aad="user_skill.name"), nullable=False)
    name_key = Column(String(64), nullable=False)
    current_revision: int = Column(Integer, nullable=False)
    enabled: bool = Column(Boolean, nullable=False)
    pinned: bool = Column(Boolean, nullable=False, default=False, server_default="0")
    archived_at = Column(DateTime, nullable=True)
    created_at: datetime = Column(DateTime(timezone=True), nullable=False)


class UserSkillRevision(Base):
    __tablename__ = "user_skill_revision"

    skill_id = Column(
        String(32), ForeignKey("user_skill.skill_id", ondelete="CASCADE"), primary_key=True
    )
    revision = Column(Integer, primary_key=True)
    origin = Column(String(16), nullable=False)
    instructions = Column(EncryptedText(aad="user_skill_revision.instructions"), nullable=False)
    restored_from = Column(Integer, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False)


class UserSkillSource(Base):
    __tablename__ = "user_skill_source"
    __table_args__ = (
        ForeignKeyConstraint(
            ["skill_id", "revision"],
            ["user_skill_revision.skill_id", "user_skill_revision.revision"],
            ondelete="CASCADE",
        ),
    )

    skill_id = Column(String(32), primary_key=True)
    revision = Column(Integer, primary_key=True)
    chat_id = Column(
        Integer,
        ForeignKey("chat_session.chat_session_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    source_ids = Column(EncryptedText(aad="user_skill_source.source_ids"), nullable=False)


@event.listens_for(ChatSession, "after_update")
def _unlink_on_scope_change(_mapper: Mapper, connection: Connection, chat: ChatSession) -> None:
    # Removing a link is permanent, even if the chat later becomes public again.
    scope = ("user_id", "memory_enabled", "memory_mode", "folder_id", "local_only_taint")
    if any(inspect(chat).attrs[key].history.has_changes() for key in scope):
        connection.execute(
            UserSkillSource.__table__.delete().where(
                UserSkillSource.chat_id == chat.chat_session_id
            )
        )
