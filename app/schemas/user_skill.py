"""Only plain instructions are portable. Pins, approval and provenance are local."""

from datetime import UTC, datetime
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


MAX_SKILLS = 8
MAX_INSTRUCTIONS = 12_000
MAX_BUNDLE_CHARS = 24_000
Revision = Annotated[int, Field(gt=0, le=2**31 - 1)]
ChatId = Annotated[int, Field(gt=0, le=2**63 - 1)]
SkillId = Annotated[str, Field(pattern="^[a-f0-9]{32}$")]
SourceId = Annotated[str, Field(pattern="^[a-f0-9]{64}$")]
TurnId = Annotated[str, Field(pattern="^[A-Za-z0-9_-]{1,128}$")]
Origin = Literal["manual", "chat", "import", "edit", "rollback", "curation"]


class _Request(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class SkillPin(_Request):
    skill_id: SkillId
    revision: Revision


class SkillSelection(_Request):
    chat_id: ChatId
    turn_ids: list[TurnId] = Field(min_length=1, max_length=12)


class SkillSource(SkillSelection):
    source_ids: list[SourceId] = Field(min_length=1, max_length=12)


class SkillDraft(BaseModel):
    instructions: str
    source: SkillSource
    omitted: int


class SkillSourcePreview(BaseModel):
    chat_id: int
    turn_id: str | None
    turn_index: int
    snippet: str


class SkillContent(_Request):
    name: str = Field(min_length=1, max_length=80)
    instructions: str = Field(min_length=1, max_length=MAX_INSTRUCTIONS)

    @field_validator("name", "instructions")
    @classmethod
    def trim(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Blank skill text")
        return value.strip()


class _Approval(_Request):
    approved: bool

    @field_validator("approved")
    @classmethod
    def require_approval(cls, approved: bool) -> bool:
        if not approved:
            raise ValueError("Review and approve before saving")
        return approved


class SkillCreate(SkillContent, _Approval):
    source: SkillSource | None = None


class SkillEdit(SkillContent, _Approval):
    expected_revision: Revision


class SkillRollback(_Approval):
    expected_revision: Revision
    revision: Revision


class SkillState(_Request):
    enabled: bool


class SkillBundle(_Request):
    format: Literal["geist-skills-v1"]
    skills: list[SkillContent] = Field(min_length=1, max_length=MAX_SKILLS)

    @model_validator(mode="after")
    def check_length(self) -> Self:
        if sum(len(skill.instructions) for skill in self.skills) > MAX_BUNDLE_CHARS:
            raise ValueError("Skill bundle is too large")
        return self


class SkillImport(_Approval):
    bundle: SkillBundle


class SkillExport(_Request):
    skills: list[SkillPin] = Field(min_length=1, max_length=MAX_SKILLS)


class _Timestamped(BaseModel):
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def utc_timestamp(cls, created_at: datetime) -> datetime:
        # SQLite drops the offset from stored UTC timestamps.
        return created_at if created_at.tzinfo else created_at.replace(tzinfo=UTC)


class SkillSummary(_Timestamped):
    skill_id: str
    name: str
    current_revision: int
    enabled: bool
    pinned: bool = False
    archived: bool = False
    origin: Origin


class SkillRevision(_Timestamped):
    revision: int
    instructions: str
    origin: Origin
    restored_from: int | None
    has_source: bool


class SkillDetail(SkillSummary):
    revisions: list[SkillRevision]


class SkillCurationPreference(_Request):
    enabled: bool


class CurationOverview(BaseModel):
    enabled: bool
    last_review_at: datetime | None = None
    pending: list[str] = Field(default_factory=list)


class SkillCorrection(_Request):
    expected_revision: Revision
    correction: str = Field(min_length=1, max_length=2000)
    replacing: str | None = Field(default=None, min_length=1, max_length=2000)


class SkillDecision(_Request):
    expected_revision: Revision
    proposal_id: SkillId
    decision: Literal["accept", "reject"]


class SkillRetention(_Request):
    expected_revision: Revision
    action: Literal["pin", "unpin", "archive", "restore"]


class ProposalPreview(BaseModel):
    proposal_id: str
    base_revision: int
    action: Literal["revise", "archive"]
    reason: str
    diff: str
    created_at: datetime


class SkillReviewState(BaseModel):
    use_count: int = 0
    last_used_at: datetime | None = None
    scheduled_revisions: list[int]
    proposal: ProposalPreview | None = None
