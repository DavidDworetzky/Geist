"""Local channel pairings and idempotency records. Secrets live in the credential store."""

from datetime import datetime

from sqlalchemy import (
    BigInteger,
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


class ChannelPair(Base):
    __tablename__ = "channel_pair"
    __table_args__ = (
        UniqueConstraint("provider", "account", name="uq_channel_bot"),
        UniqueConstraint("user_id", name="uq_channel_owner"),
    )

    pair_id = Column(String(32), primary_key=True)
    user_id: int = Column(
        Integer, ForeignKey("geist_user.user_id", ondelete="CASCADE"), nullable=False
    )
    provider = Column(String(32), nullable=False)
    account = Column(String(64), nullable=False)
    name = Column(String(64), nullable=False)
    credential: str = Column(String(32), nullable=False)
    challenge = Column(String(64))
    expires_at: int = Column(BigInteger, nullable=False)
    destination = Column(EncryptedText(aad="channel_pair.destination"))
    paired_at = Column(BigInteger)
    cursor = Column(BigInteger)
    last_poll = Column(BigInteger)
    chat_id = Column(Integer, ForeignKey("chat_session.chat_session_id", ondelete="SET NULL"))


class ChannelReceipt(Base):
    """A committed reservation is never retried, even if delivery is uncertain."""

    __tablename__ = "channel_receipt"
    __table_args__ = (Index("ix_channel_owner_time", "user_id", "created_at"),)

    receipt_id = Column(String(64), primary_key=True)
    user_id: int = Column(
        Integer, ForeignKey("geist_user.user_id", ondelete="CASCADE"), nullable=False
    )
    pair_id = Column(String(32), nullable=False)
    direction = Column(String(8), nullable=False)
    status = Column(String(16), nullable=False)
    turn_hash = Column(String(64))
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)


class EventSource(Base):
    __tablename__ = "event_source"
    __table_args__ = (Index("ix_event_source_owner", "user_id"),)

    source_id = Column(String(32), primary_key=True)
    user_id: int = Column(
        Integer, ForeignKey("geist_user.user_id", ondelete="CASCADE"), nullable=False
    )
    credential: str = Column(String(32), nullable=False)
    sender = Column(String(64), nullable=False)
    event_type = Column(String(64), nullable=False)
    routine_id: int = Column(
        Integer, ForeignKey("agent_routine.routine_id", ondelete="CASCADE"), nullable=False
    )
    binding = Column(String(64), nullable=False)


class RoutineEvent(Base):
    """The signed payload is discarded. Only the ID and bound source enter the queue."""

    __tablename__ = "routine_event"
    __table_args__ = (
        UniqueConstraint("source_id", "event_id", name="uq_routine_event_identity"),
        Index("ix_routine_event_due", "status", "received_at"),
    )

    receipt_id = Column(String(32), primary_key=True)
    source_id = Column(
        String(32), ForeignKey("event_source.source_id", ondelete="CASCADE"), nullable=False
    )
    event_id = Column(String(64), nullable=False)
    received_at = Column(DateTime, nullable=False)
    status = Column(String(16), nullable=False)
    run_id = Column(Integer)
