"""Session-local policy and work. The transcript remains the sole message store."""

from datetime import datetime

from sqlalchemy import JSON, Column, DateTime, ForeignKey, Index, Integer, String
from sqlalchemy.orm import Mapped

from app.models.database.database import Base
from app.models.database.encrypted_types import EncryptedText


class SessionControl(Base):
    __tablename__ = "session_control"

    chat_id: Mapped[int] = Column(
        Integer, ForeignKey("chat_session.chat_session_id", ondelete="CASCADE"), primary_key=True
    )
    user_id: Mapped[int] = Column(
        Integer, ForeignKey("geist_user.user_id", ondelete="CASCADE"), nullable=False
    )
    parent_id: Mapped[int | None] = Column(
        Integer, ForeignKey("chat_session.chat_session_id", ondelete="SET NULL")
    )
    parent_turn: Mapped[int | None] = Column(Integer)
    parent_turn_id: Mapped[str | None] = Column(String(32))
    branch_mode: Mapped[str | None] = Column(String(12))
    budget: Mapped[int | None] = Column(Integer)
    keep_recent: Mapped[int | None] = Column(Integer)
    excluded: Mapped[list[int]] = Column(JSON, nullable=False, default=list)
    pending_run: Mapped[str | None] = Column(String(80))
    pending_kind: Mapped[str | None] = Column(String(12))
    pending_goal: Mapped[str | None] = Column(String(64))
    blocked_goal: Mapped[str | None] = Column(String(64))


class QueuedTurn(Base):
    __tablename__ = "queued_turn"
    __table_args__ = (
        Index("ix_queued_turn_session", "user_id", "chat_id", "position"),
        Index("ix_queued_turn_due", "status", "due_at"),
    )

    item_id: Mapped[str] = Column(String(32), primary_key=True)
    user_id: Mapped[int] = Column(
        Integer, ForeignKey("geist_user.user_id", ondelete="CASCADE"), nullable=False
    )
    chat_id: Mapped[int] = Column(
        Integer, ForeignKey("chat_session.chat_session_id", ondelete="CASCADE"), nullable=False
    )
    position: Mapped[int] = Column(Integer, nullable=False)
    prompt: Mapped[str] = Column(EncryptedText(aad="queued_turn.prompt"), nullable=False)
    destination: Mapped[str] = Column(String(64), nullable=False)
    status: Mapped[str] = Column(String(16), nullable=False)
    reason: Mapped[str | None] = Column(String(32))
    run_id: Mapped[str | None] = Column(String(80))
    interval_seconds: Mapped[int | None] = Column(Integer)
    completed: Mapped[int] = Column(Integer, nullable=False, default=0)
    retries: Mapped[int] = Column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = Column(DateTime, nullable=False)
    updated_at: Mapped[datetime] = Column(DateTime, nullable=False)
    due_at: Mapped[datetime] = Column(DateTime, nullable=False)
    expires_at: Mapped[datetime] = Column(DateTime, nullable=False)
