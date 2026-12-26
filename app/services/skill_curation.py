"""Profile-local curation. Only a reviewed, explicit decision changes a saved skill."""

import logging
import re
from datetime import UTC, datetime
from difflib import unified_diff
from uuid import uuid4

from sqlalchemy.orm import Session

from app.models.database.agent_routine import AgentRoutine
from app.models.database.chat_session import ChatSession
from app.models.database.database import SessionLocal
from app.models.database.skill_curation import SkillCurationSettings, SkillProposal, SkillUsage
from app.models.database.user_skill import UserSkill, UserSkillRevision
from app.schemas.user_skill import (
    MAX_INSTRUCTIONS,
    CurationOverview,
    ProposalPreview,
    SkillCorrection,
    SkillDecision,
    SkillDetail,
    SkillPin,
    SkillRetention,
    SkillReviewState,
)
from app.services.user_skill_sources import unsafe_text
from app.services.user_skills import (
    SkillConflictError,
    SkillUnavailableError,
    _detail,
    _owned,
    _write,
    append_revision,
)


_REASONS = {
    "append": "Your correction adds a new instruction to this revision.",
    "replace": "Your correction replaces the exact passage you selected.",
    "duplicate": "After at least three uses, a review found adjacent duplicate instructions.",
    "archive": "No eligible use or revision was recorded in at least 90 days.",
}
_PROTECTED = re.compile(
    r"(?im)(?:^\s*(?:---\s*(?:end of )?file:|tool(?: output| result)?\s*:|assistant\s*:|user\s*:)"
    r"|[\"'](?:tool_calls|tool_call_id|chat_history|transcript)[\"']\s*:"
    r"|[\"']role[\"']\s*:\s*[\"'](?:user|assistant|tool|system)[\"']"
    r"|(?:sk-|AIza|eyJ)[A-Za-z0-9_.-]{16,}|[0-9]{5,16}:[A-Za-z0-9_-]{20,})"
)


def safe_instructions(value: str) -> bool:
    return (
        0 < len(value) <= MAX_INSTRUCTIONS
        and not unsafe_text(value)
        and not _PROTECTED.search(value)
    )


def _utc(value: datetime | None) -> datetime | None:
    return value.replace(tzinfo=UTC) if value else None


def _settings(db: Session, owner: int) -> SkillCurationSettings | None:
    return db.query(SkillCurationSettings).filter_by(workspace_id=owner).with_for_update().first()


def _consented(db: Session, owner: int) -> SkillCurationSettings:
    settings = _settings(db, owner)
    if not settings:
        raise SkillConflictError("Enable local skill review in this profile first.")
    return settings


def overview(owner: int) -> CurationOverview:
    with SessionLocal() as db:
        settings = db.get(SkillCurationSettings, owner)
        if not settings:
            return CurationOverview(enabled=False)
        rows = db.query(SkillProposal.skill_id).filter_by(workspace_id=owner)
        return CurationOverview(
            enabled=True,
            last_review_at=_utc(settings.last_review_at),
            pending=[key for (key,) in rows.order_by(SkillProposal.created_at)],
        )


def configure(owner: int, enabled: bool) -> CurationOverview:
    with _write() as db:
        settings = _settings(db, owner)
        if enabled and not settings:
            now = datetime.utcnow()
            db.add(SkillCurationSettings(workspace_id=owner, enabled_at=now, next_review_at=now))
        if not enabled and settings:
            db.query(SkillProposal).filter_by(workspace_id=owner).delete(synchronize_session=False)
            db.query(SkillUsage).filter_by(workspace_id=owner).delete(synchronize_session=False)
            db.delete(settings)
    return overview(owner)


def _usage(db: Session, skill: UserSkill) -> SkillUsage:
    row = db.get(SkillUsage, skill.skill_id)
    if row and row.workspace_id != skill.workspace_id:
        raise SkillUnavailableError()
    if not row:
        row = SkillUsage(skill_id=skill.skill_id, workspace_id=skill.workspace_id, use_count=0)
        db.add(row)
    return row


def proposals(db: Session, skill: UserSkill):
    return db.query(SkillProposal).filter_by(
        workspace_id=skill.workspace_id, skill_id=skill.skill_id
    )


def record_use(owner: int, pins: list[SkillPin], chat_id: int, started_at: datetime) -> None:
    """Called once after successful persistence. Never read prompts, tools, or model output."""
    try:
        with SessionLocal() as check:
            if not pins or not check.get(SkillCurationSettings, owner):
                return
        with _write() as db:
            settings = _settings(db, owner)
            if not settings or started_at < settings.enabled_at:
                return
            public = (
                db.query(ChatSession.chat_session_id)
                .filter_by(
                    user_id=owner,
                    chat_session_id=chat_id,
                    memory_enabled=True,
                    memory_mode="public",
                    folder_id=None,
                    local_only_taint=False,
                )
                .first()
            )
            if not public:
                return
            for pin in sorted(pins, key=lambda value: value.skill_id):
                skill = _owned(db, owner, pin.skill_id, lock=True)
                if skill.archived_at is not None or not skill.enabled:
                    continue
                revision = (
                    db.query(UserSkillRevision.revision)
                    .filter_by(skill_id=pin.skill_id, revision=pin.revision)
                    .first()
                )
                if revision:
                    row = _usage(db, skill)
                    row.use_count = min(2**31 - 1, row.use_count + 1)
                    row.last_used_at = datetime.utcnow()
                    proposals(db, skill).filter_by(kind="archive").delete(synchronize_session=False)
    except Exception:
        # Optional local statistics must neither fail the chat nor disclose its data.
        logging.getLogger(__name__).warning("Skipped an optional skill usage update.")


def scheduled_revisions(db: Session, skill: UserSkill) -> list[int]:
    rows = (
        db.query(AgentRoutine.skill_revision)
        .filter_by(user_id=skill.workspace_id, skill_id=skill.skill_id)
        .filter(
            AgentRoutine.approval_status != "dismissed", AgentRoutine.skill_revision.isnot(None)
        )
        .distinct()
        .order_by(AgentRoutine.skill_revision)
    )
    return [revision for (revision,) in rows]


def current_text(db: Session, skill: UserSkill) -> str:
    row = db.get(UserSkillRevision, (skill.skill_id, skill.current_revision))
    if not row or not isinstance(row.instructions, str):
        raise SkillUnavailableError()
    return row.instructions


def _diff(before: str, after: str) -> str:
    original, proposed = before.splitlines(), after.splitlines()
    if len(original) + len(proposed) > 512:
        # Keep diff generation linear even for thousands of short, repeated lines.
        return "\n".join(["- " + text for text in original] + ["+ " + text for text in proposed])
    return "\n".join(unified_diff(original, proposed, "Current", "Proposed", lineterm=""))


def preview(db: Session, skill: UserSkill, proposal: SkillProposal) -> ProposalPreview:
    archive = proposal.kind == "archive"
    if archive:
        diff = "- Active in the library\n+ Archived, all revisions retained"
    elif isinstance(proposal.instructions, str) and safe_instructions(proposal.instructions):
        diff = _diff(current_text(db, skill), proposal.instructions)
    else:
        raise SkillConflictError("The proposed instructions are unavailable.")
    return ProposalPreview(
        proposal_id=proposal.proposal_id,
        base_revision=proposal.base_revision,
        action="archive" if archive else "revise",
        reason=_REASONS[proposal.kind],
        diff=diff,
        created_at=proposal.created_at.replace(tzinfo=UTC),
    )


def review_state(owner: int, skill_id: str) -> SkillReviewState:
    with SessionLocal() as db:
        skill = _owned(db, owner, skill_id)
        state = SkillReviewState(scheduled_revisions=scheduled_revisions(db, skill))
        if db.get(SkillCurationSettings, owner):
            usage = db.query(SkillUsage).filter_by(workspace_id=owner, skill_id=skill_id).first()
            if usage:
                state.use_count = usage.use_count
                state.last_used_at = _utc(usage.last_used_at)
            proposal = proposals(db, skill).first()
            if proposal:
                state.proposal = preview(db, skill, proposal)
        return state


def _check_revision(skill: UserSkill, expected: int) -> None:
    if expected != skill.current_revision:
        raise SkillConflictError("Reopen this skill to review its current revision.")


def propose(
    db: Session, skill: UserSkill, kind: str, instructions: str | None = None
) -> SkillProposal:
    proposal = SkillProposal(
        proposal_id=uuid4().hex,
        workspace_id=skill.workspace_id,
        skill_id=skill.skill_id,
        base_revision=skill.current_revision,
        kind=kind,
        instructions=instructions,
        created_at=datetime.utcnow(),
    )
    db.add(proposal)
    return proposal


def correct(owner: int, skill_id: str, request: SkillCorrection) -> ProposalPreview:
    with _write() as db:
        _consented(db, owner)
        skill = _owned(db, owner, skill_id, lock=True)
        _check_revision(skill, request.expected_revision)
        if skill.archived_at is not None or not skill.enabled:
            raise SkillConflictError("Restore and enable the skill before proposing a change.")
        if proposals(db, skill).first():
            raise SkillConflictError("Accept or reject the existing proposal first.")
        text, correction = current_text(db, skill), request.correction.strip()
        if not correction or not safe_instructions(correction) or not safe_instructions(text):
            raise ValueError("Use plain instructions without sensitive values or chat transcripts.")
        if request.replacing is None:
            updated = text + "\n" + correction
            kind = "append"
        else:
            if not request.replacing.strip() or text.count(request.replacing) != 1:
                raise ValueError("Choose one unique passage in the current instructions.")
            updated = text.replace(request.replacing, correction, 1).strip()
            kind = "replace"
        if updated == text or not safe_instructions(updated):
            raise ValueError("Use a distinct revision of up to 12,000 safe characters.")
        return preview(db, skill, propose(db, skill, kind, updated))


def _archive(db: Session, skill: UserSkill) -> None:
    if skill.pinned or scheduled_revisions(db, skill):
        raise SkillConflictError(
            "Unpin the skill and remove routine references before archiving it."
        )
    skill.archived_at = datetime.utcnow()
    proposals(db, skill).delete(synchronize_session=False)


def retain(owner: int, skill_id: str, request: SkillRetention) -> SkillDetail:
    with _write() as db:
        skill = _owned(db, owner, skill_id, lock=True)
        _check_revision(skill, request.expected_revision)
        if request.action == "restore":
            if skill.archived_at is None:
                raise SkillConflictError("This skill is already in the library.")
            skill.archived_at = None
            usage = db.get(SkillUsage, skill.skill_id)
            if usage:
                usage.dismissed_revision = skill.current_revision
        elif skill.archived_at is not None:
            raise SkillConflictError("Restore the archived skill first.")
        elif request.action == "archive":
            _archive(db, skill)
        else:
            skill.pinned = request.action == "pin"
            if skill.pinned:
                proposals(db, skill).filter_by(kind="archive").delete(synchronize_session=False)
        return _detail(db, skill)


def decide(owner: int, skill_id: str, request: SkillDecision) -> SkillDetail:
    with _write() as db:
        _consented(db, owner)
        skill = _owned(db, owner, skill_id, lock=True)
        _check_revision(skill, request.expected_revision)
        row = (
            proposals(db, skill)
            .filter_by(proposal_id=request.proposal_id, base_revision=request.expected_revision)
            .first()
        )
        if not row:
            raise SkillConflictError("This proposal is no longer available. Refresh the library.")
        if request.decision == "reject":
            _usage(db, skill).dismissed_revision = skill.current_revision
            db.delete(row)
        elif skill.archived_at is not None or not skill.enabled:
            raise SkillConflictError("Restore and enable the skill before accepting changes.")
        elif row.kind == "archive":
            _archive(db, skill)
        else:
            if not isinstance(row.instructions, str) or not safe_instructions(row.instructions):
                raise SkillConflictError("Review the proposed instructions again.")
            return append_revision(db, skill, row.instructions, "curation")
        return _detail(db, skill)
