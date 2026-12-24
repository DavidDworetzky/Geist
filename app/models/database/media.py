"""One durable row per generation, retained as a gallery entry on success."""

from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.models.database.database import Base
from app.models.database.encrypted_types import EncryptedText


class MediaJob(Base):
    __tablename__ = "media_job"
    __table_args__ = (UniqueConstraint("user_id", "request_key", name="uq_media_submission"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("geist_user.user_id"), nullable=False, index=True
    )
    request_key: Mapped[str] = mapped_column(String(64), nullable=False)
    request_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    model: Mapped[str] = mapped_column(String, nullable=False)
    recipe: Mapped[str] = mapped_column(EncryptedText(aad="media_job.recipe"), nullable=False)
    chat_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    run_id: Mapped[str | None] = mapped_column(String, nullable=True)
    status: Mapped[str] = mapped_column(String, nullable=False, index=True)
    created: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    error: Mapped[str | None] = mapped_column(String, nullable=True)
    size: Mapped[int | None] = mapped_column(Integer, nullable=True)
