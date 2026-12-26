"""Local-only execution metadata. Prompts and results stay in their original chats."""

from datetime import datetime
from uuid import uuid4

from sqlalchemy import BigInteger, Column, DateTime, ForeignKey, Index, Integer, String

from app.models.database.database import Base


class RunUsage(Base):
    __tablename__ = "run_usage"
    __table_args__ = (Index("ix_run_usage_workspace_time", "user_id", "started_at"),)

    run_id = Column(String(64), primary_key=True)
    user_id = Column(Integer, ForeignKey("geist_user.user_id", ondelete="CASCADE"), nullable=False)
    routine_id = Column(Integer)
    occurrence_id = Column(Integer)
    model = Column(String(255))
    started_at = Column(DateTime, nullable=False)
    duration_ms = Column(BigInteger, nullable=False)
    outcome = Column(String(24), nullable=False)
    stop_reason = Column(String(32))
    turns = Column(Integer, nullable=False)
    tools = Column(Integer, nullable=False)
    input_tokens = Column(BigInteger)
    output_tokens = Column(BigInteger)
    cost_microusd = Column(BigInteger)


class RoutineDelivery(Base):
    """One local receipt and one independently acknowledged desktop alert per occurrence."""

    __tablename__ = "routine_delivery"
    __table_args__ = (
        Index("ix_delivery_workspace_time", "user_id", "delivery_id"),
        {"sqlite_autoincrement": True},
    )

    delivery_id = Column(Integer, primary_key=True, autoincrement=True)
    reference = Column(String(32), nullable=False, unique=True, default=lambda: uuid4().hex)
    user_id = Column(Integer, ForeignKey("geist_user.user_id", ondelete="CASCADE"), nullable=False)
    run_id = Column(
        Integer,
        ForeignKey("agent_routine_run.run_id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    kind = Column(String(16), nullable=False)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    read_at = Column(DateTime)
    notification = Column(String(16), nullable=False, default="off")
    attempt = Column(Integer, nullable=False, default=0)
