"""Bounded local review. The idle path can propose changes but cannot apply them."""

import logging
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from app.models.database.database import SessionLocal
from app.models.database.geist_user import profile_scope
from app.models.database.skill_curation import SkillCurationSettings, SkillProposal, SkillUsage
from app.models.database.user_skill import UserSkill, UserSkillRevision
from app.services.skill_curation import (
    _consented,
    _usage,
    propose,
    safe_instructions,
    scheduled_revisions,
)
from app.services.user_skills import _write


BATCH_LIMIT = 12
REVIEW_INTERVAL = timedelta(hours=1)
UNUSED = timedelta(days=90)
BUDGET_SECONDS = 0.5


def _naive(value: datetime) -> datetime:
    return value.astimezone(UTC).replace(tzinfo=None) if value.tzinfo else value


def _deduplicate(instructions: str) -> str:
    lines: list[str] = []
    for line in instructions.split("\n"):
        if lines and line.strip() and line == lines[-1]:
            continue
        lines.append(line)
    return "\n".join(lines)


def review_batch(
    owner: int,
    *,
    now: datetime | None = None,
    busy: Callable[[], bool] | None = None,
) -> int:
    """Consider the least recently reviewed skills first, at most one proposal per skill."""
    timestamp = now or datetime.utcnow()
    deadline = time.monotonic() + BUDGET_SECONDS
    inspected = 0
    with _write() as db:
        settings = _consented(db, owner)
        if busy and (busy() or timestamp < settings.next_review_at):
            return 0
        rows = (
            db.query(UserSkill, UserSkillRevision)
            .join(
                UserSkillRevision,
                (UserSkillRevision.skill_id == UserSkill.skill_id)
                & (UserSkillRevision.revision == UserSkill.current_revision),
            )
            .outerjoin(SkillUsage, SkillUsage.skill_id == UserSkill.skill_id)
            .outerjoin(SkillProposal, SkillProposal.skill_id == UserSkill.skill_id)
            .filter(
                UserSkill.workspace_id == owner,
                UserSkill.archived_at.is_(None),
                UserSkill.enabled.is_(True),
                SkillProposal.proposal_id.is_(None),
            )
            .order_by(SkillUsage.last_reviewed_at.asc().nullsfirst(), UserSkill.skill_id)
            .limit(BATCH_LIMIT)
            .with_for_update(of=UserSkill)
            .all()
        )
        for skill, revision in rows:
            if time.monotonic() >= deadline or (busy and busy()):
                break
            inspected += 1
            usage = _usage(db, skill)
            usage.last_reviewed_at = timestamp
            if usage.dismissed_revision == skill.current_revision:
                continue
            relevant = max(
                settings.enabled_at,
                _naive(revision.created_at),
                usage.last_used_at or datetime.min,
            )
            if (
                timestamp - relevant >= UNUSED
                and not skill.pinned
                and not scheduled_revisions(db, skill)
            ):
                propose(db, skill, "archive")
            elif usage.use_count >= 3 and safe_instructions(revision.instructions):
                proposed = _deduplicate(revision.instructions)
                if proposed != revision.instructions and safe_instructions(proposed):
                    propose(db, skill, "duplicate", proposed)
        if inspected or not rows:
            settings.last_review_at = timestamp
            settings.next_review_at = timestamp + REVIEW_INTERVAL
    return inspected


class SkillReviewWorker:
    """One opted-in profile per idle check. No model calls or access to chat content."""

    def __init__(self, active: Callable[[], bool]) -> None:
        self._active = active
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="geist-skill-review", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1)

    def _busy(self) -> bool:
        return self._stop.is_set() or self._active()

    def tick(self) -> int:
        if self._busy():
            return 0
        with SessionLocal() as db:
            due = (
                db.query(SkillCurationSettings.workspace_id)
                .filter(SkillCurationSettings.next_review_at <= datetime.utcnow())
                .order_by(SkillCurationSettings.next_review_at, SkillCurationSettings.workspace_id)
                .first()
            )
        if not due or self._busy():
            return 0
        with profile_scope(due[0]):
            return review_batch(due[0], busy=self._busy)

    def _run(self) -> None:
        while not self._stop.wait(60):
            try:
                self.tick()
            except Exception:
                logging.getLogger(__name__).warning("Skipped an optional skill review pass.")
