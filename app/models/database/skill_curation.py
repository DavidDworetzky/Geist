"""Local, opt-in skill aggregates and pending changes, separate from approved revisions."""

from datetime import datetime

from sqlalchemy import Column, DateTime, ForeignKey, Index, Integer, String

from app.models.database.database import Base
from app.models.database.encrypted_types import EncryptedText


class SkillCurationSettings(Base):
    """Only opted-in profiles have a row. Opting out removes its dependent data."""

    __tablename__ = "skill_curation_settings"
    __table_args__ = (Index("ix_curation_next", "next_review_at"),)

    workspace_id: int = Column(
        Integer, ForeignKey("geist_user.user_id", ondelete="CASCADE"), primary_key=True
    )
    enabled_at: datetime = Column(DateTime, nullable=False)
    next_review_at: datetime = Column(DateTime, nullable=False)
    last_review_at = Column(DateTime)


class SkillUsage(Base):
    __tablename__ = "skill_usage"
    __table_args__ = (Index("ix_skill_usage_owner", "workspace_id", "last_reviewed_at"),)

    skill_id: str = Column(
        String(32), ForeignKey("user_skill.skill_id", ondelete="CASCADE"), primary_key=True
    )
    workspace_id: int = Column(
        Integer,
        ForeignKey("skill_curation_settings.workspace_id", ondelete="CASCADE"),
        nullable=False,
    )
    use_count: int = Column(Integer, nullable=False, default=0)
    last_used_at = Column(DateTime)
    last_reviewed_at = Column(DateTime)
    dismissed_revision = Column(Integer)


class SkillProposal(Base):
    """One unresolved suggestion per skill. Only the explicit approval path appends a revision."""

    __tablename__ = "skill_proposal"
    __table_args__ = (Index("ix_skill_proposal_owner", "workspace_id"),)

    proposal_id: str = Column(String(32), primary_key=True)
    workspace_id: int = Column(
        Integer,
        ForeignKey("skill_curation_settings.workspace_id", ondelete="CASCADE"),
        nullable=False,
    )
    skill_id: str = Column(
        String(32),
        ForeignKey("user_skill.skill_id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    base_revision: int = Column(Integer, nullable=False)
    kind: str = Column(String(16), nullable=False)
    instructions = Column(EncryptedText(aad="skill_proposal.instructions"))
    created_at: datetime = Column(DateTime, nullable=False)
