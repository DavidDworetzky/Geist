"""Approved workspace instructions. No plugin files or executable capabilities."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import or_, tuple_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, load_only

from app.models.database.agent_routine import AgentRoutine, pause_for_review
from app.models.database.database import SessionLocal
from app.models.database.skill_curation import SkillProposal
from app.models.database.user_skill import UserSkill, UserSkillRevision, UserSkillSource
from app.schemas.user_skill import (
    MAX_BUNDLE_CHARS,
    MAX_SKILLS,
    SkillBundle,
    SkillContent,
    SkillCreate,
    SkillDetail,
    SkillDraft,
    SkillEdit,
    SkillImport,
    SkillPin,
    SkillRevision,
    SkillRollback,
    SkillSelection,
    SkillSource,
    SkillSourcePreview,
    SkillSummary,
)
from app.services.plugin_loader import get_plugin_registry
from app.services.user_skill_sources import (
    SourceUnavailableError,
    draft_from_chat,
    unsafe_text,
    verify_source,
)


class SkillUnavailableError(ValueError):
    def __init__(self) -> None:
        super().__init__("A selected skill or revision is disabled or no longer available.")


class SkillConflictError(ValueError):
    pass


@contextmanager
def _write() -> Iterator[Session]:
    try:
        with SessionLocal.begin() as session:
            connection = session.connection()
            if connection.dialect.name == "sqlite" and not getattr(
                connection.connection.driver_connection, "in_transaction", False
            ):
                # SQLite ignores FOR UPDATE. Lock before checking revision and source.
                connection.exec_driver_sql("BEGIN IMMEDIATE")
            yield session
    except IntegrityError:
        raise SkillConflictError("The library changed. Refresh and try again.") from None


def _name_key(name: str) -> str:
    normalized = unicodedata.normalize("NFKC", name).casefold()
    canonical = re.sub(r"[\s_-]+", "-", normalized.strip())
    return hashlib.sha256(canonical.encode()).hexdigest()


def _validate_content(
    session: Session, workspace_id: int, content: SkillContent, *, exclude_id: str | None = None
) -> str:
    normalized = unicodedata.normalize("NFKC", content.name)
    if any(char in normalized for char in ":/\\\r\n\t") or not any(
        char.isalnum() for char in normalized
    ):
        raise ValueError("Use a plain skill name without paths or a plugin prefix.")
    if unsafe_text(content.name) or unsafe_text(content.instructions):
        raise ValueError("Remove sensitive values and hidden control characters before saving.")
    key = _name_key(content.name)
    for skill in get_plugin_registry().skills():
        if key in (_name_key(skill.name), _name_key(skill.qualified_name)):
            raise SkillConflictError("An installed skill uses that name. Choose a different name.")
    existing = session.query(UserSkill.skill_id).filter_by(workspace_id=workspace_id, name_key=key)
    if exclude_id is not None:
        existing = existing.filter(UserSkill.skill_id != exclude_id)
    if existing.first():
        raise SkillConflictError("A workspace skill uses that name. Choose a different name.")
    return key


def _owned(session: Session, workspace_id: int, skill_id: str, *, lock: bool = False) -> UserSkill:
    query = session.query(UserSkill).filter_by(workspace_id=workspace_id, skill_id=skill_id)
    skill = (query.with_for_update() if lock else query).one_or_none()
    if skill is None:
        raise SkillUnavailableError()
    return skill


def _summary(skill: UserSkill, origin: str) -> SkillSummary:
    return SkillSummary.model_validate(
        {
            "skill_id": skill.skill_id,
            "name": skill.name,
            "current_revision": skill.current_revision,
            "enabled": skill.enabled and skill.archived_at is None,
            "pinned": skill.pinned,
            "archived": skill.archived_at is not None,
            "origin": origin,
            "created_at": skill.created_at,
        }
    )


def list_skills(workspace_id: int) -> list[SkillSummary]:
    with SessionLocal() as session:
        rows = (
            session.query(UserSkill, UserSkillRevision.origin)
            .join(UserSkillRevision, UserSkill.skill_id == UserSkillRevision.skill_id)
            .filter(UserSkill.workspace_id == workspace_id, UserSkillRevision.revision == 1)
            .order_by(UserSkill.pinned.desc(), UserSkill.created_at, UserSkill.skill_id)
        )
        return [_summary(skill, origin) for skill, origin in rows]


def _detail(session: Session, skill: UserSkill) -> SkillDetail:
    revisions = (
        session.query(UserSkillRevision, UserSkillSource.skill_id)
        .outerjoin(UserSkillSource)
        .filter(UserSkillRevision.skill_id == skill.skill_id)
        .order_by(UserSkillRevision.revision.desc())
        .all()
    )
    if not revisions or revisions[0][0].revision != skill.current_revision:
        raise SkillUnavailableError()
    return SkillDetail(
        **_summary(skill, revisions[-1][0].origin).model_dump(),
        revisions=[
            SkillRevision.model_validate(
                {
                    "revision": item.revision,
                    "origin": item.origin,
                    "instructions": item.instructions,
                    "created_at": item.created_at,
                    "restored_from": item.restored_from,
                    "has_source": source_id is not None,
                }
            )
            for item, source_id in revisions
        ],
    )


def get_skill(workspace_id: int, skill_id: str) -> SkillDetail:
    with SessionLocal() as session:
        return _detail(session, _owned(session, workspace_id, skill_id))


def draft_skill(workspace_id: int, selection: SkillSelection) -> SkillDraft:
    with SessionLocal() as session:
        return draft_from_chat(session, workspace_id, selection)


def skill_source(workspace_id: int, skill_id: str, revision: int) -> list[SkillSourcePreview]:
    with SessionLocal() as session:
        _owned(session, workspace_id, skill_id)
        link = session.get(UserSkillSource, (skill_id, revision))
        if link is None or not isinstance(link.source_ids, str):
            raise SourceUnavailableError()
        source = SkillSource.model_validate_json(link.source_ids)
        if source.chat_id != link.chat_id:
            raise SourceUnavailableError()
        return verify_source(session, workspace_id, source)


def _create(
    session: Session,
    workspace_id: int,
    content: SkillContent,
    origin: str,
    source: SkillSource | None = None,
) -> UserSkill:
    key = _validate_content(session, workspace_id, content)
    if source:
        verify_source(session, workspace_id, source, lock=True)
    now = datetime.now(UTC)
    skill = UserSkill(
        skill_id=uuid4().hex,
        workspace_id=workspace_id,
        name=content.name,
        name_key=key,
        enabled=True,
        current_revision=1,
        created_at=now,
    )
    session.add(skill)
    session.flush()
    session.add(
        UserSkillRevision(
            skill_id=skill.skill_id,
            revision=1,
            origin=origin,
            instructions=content.instructions,
            created_at=now,
        )
    )
    session.flush()
    if source:
        session.add(
            UserSkillSource(
                skill_id=skill.skill_id,
                revision=1,
                chat_id=source.chat_id,
                source_ids=source.model_dump_json(),
            )
        )
        session.flush()
    return skill


def create_skill(workspace_id: int, request: SkillCreate) -> SkillDetail:
    with _write() as session:
        origin = "chat" if request.source else "manual"
        skill = _create(session, workspace_id, request, origin, request.source)
        return _detail(session, skill)


def import_skills(workspace_id: int, request: SkillImport) -> list[SkillSummary]:
    with _write() as session:
        return [
            _summary(_create(session, workspace_id, skill, "import"), "import")
            for skill in request.bundle.skills
        ]


def append_revision(
    session: Session,
    skill: UserSkill,
    instructions: str,
    origin: str,
    *,
    restored_from: int | None = None,
) -> SkillDetail:
    """Keep existing pins immutable and retire proposals against the old revision."""
    if skill.archived_at is not None:
        raise SkillConflictError("Restore the archived skill before editing it.")
    session.query(SkillProposal).filter_by(
        workspace_id=skill.workspace_id, skill_id=skill.skill_id
    ).delete(synchronize_session=False)
    skill.current_revision += 1
    session.add(
        UserSkillRevision(
            skill_id=skill.skill_id,
            revision=skill.current_revision,
            instructions=instructions,
            origin=origin,
            restored_from=restored_from,
            created_at=datetime.now(UTC),
        )
    )
    session.flush()
    return _detail(session, skill)


def revise_skill(
    workspace_id: int, skill_id: str, request: SkillEdit | SkillRollback
) -> SkillDetail:
    with _write() as session:
        skill = _owned(session, workspace_id, skill_id, lock=True)
        if request.expected_revision != skill.current_revision:
            raise SkillConflictError(
                "This skill has changed. Reopen it and review the latest revision."
            )
        restored_from = None
        if isinstance(request, SkillRollback):
            restored_from = request.revision
            previous = session.get(UserSkillRevision, (skill_id, restored_from))
            if previous is None or restored_from >= skill.current_revision:
                raise SkillUnavailableError()
            instructions = previous.instructions
        else:
            skill.name_key = _validate_content(session, workspace_id, request, exclude_id=skill_id)
            skill.name = request.name
            instructions = request.instructions
        if not isinstance(instructions, str):
            raise SkillUnavailableError()
        return append_revision(
            session,
            skill,
            instructions,
            "rollback" if restored_from else "edit",
            restored_from=restored_from,
        )


def _pause_pinned_routines(session: Session, skill: UserSkill) -> None:
    """Re-enabling a skill must not revive queued work or an in-flight grant."""
    routines = (
        session.query(AgentRoutine)
        .options(load_only(AgentRoutine.routine_id))
        .filter_by(user_id=skill.workspace_id, skill_id=skill.skill_id, approval_status="approved")
        .filter(
            or_(
                AgentRoutine.enabled.is_(True),
                AgentRoutine.run_once_requested.is_(True),
                AgentRoutine.last_status == "running",
            )
        )
        .with_for_update()
        .all()
    )
    for routine in routines:
        pause_for_review(routine)


def set_enabled(workspace_id: int, skill_id: str, enabled: bool) -> SkillDetail:
    with _write() as session:
        skill = _owned(session, workspace_id, skill_id, lock=True)
        if skill.archived_at is not None:
            raise SkillConflictError("Restore the archived skill before changing its status.")
        if not enabled:
            _pause_pinned_routines(session, skill)
        skill.enabled = enabled
        return _detail(session, skill)


def delete_skill(workspace_id: int, skill_id: str) -> None:
    with _write() as session:
        skill = _owned(session, workspace_id, skill_id, lock=True)
        if skill.pinned:
            raise SkillConflictError("Unpin the skill before deleting it.")
        _pause_pinned_routines(session, skill)
        session.delete(skill)


def _pinned(
    workspace_id: int, pins: list[SkillPin], *, require_enabled: bool
) -> list[SkillContent]:
    if not 1 <= len(pins) <= MAX_SKILLS or len({pin.skill_id for pin in pins}) != len(pins):
        raise ValueError("Choose between one and eight distinct skills.")
    keys = [(pin.skill_id, pin.revision) for pin in pins]
    with SessionLocal() as session:
        rows = (
            session.query(UserSkill.skill_id, UserSkill.name, UserSkillRevision.instructions)
            .join(UserSkillRevision, UserSkill.skill_id == UserSkillRevision.skill_id)
            .filter(
                UserSkill.workspace_id == workspace_id,
                tuple_(UserSkillRevision.skill_id, UserSkillRevision.revision).in_(keys),
            )
        )
        if require_enabled:
            rows = rows.filter(UserSkill.enabled.is_(True), UserSkill.archived_at.is_(None))
        found = {key: SkillContent(name=name, instructions=body) for key, name, body in rows}
    if len(found) != len(pins):
        raise SkillUnavailableError()
    if sum(len(item.instructions) for item in found.values()) > MAX_BUNDLE_CHARS:
        raise ValueError("Select fewer skills to stay under 24,000 characters.")
    return [found[pin.skill_id] for pin in pins]


def export_skills(workspace_id: int, pins: list[SkillPin]) -> SkillBundle:
    return SkillBundle(
        format="geist-skills-v1", skills=_pinned(workspace_id, pins, require_enabled=False)
    )


def resolve_skills(workspace_id: int, pins: list[SkillPin]) -> list[str]:
    """Resolve the complete bundle in one database read, preserving selection order."""
    return [item.instructions for item in _pinned(workspace_id, pins, require_enabled=True)]


def resolve_skill(workspace_id: int, skill_id: str, revision: int) -> str:
    return resolve_skills(workspace_id, [SkillPin(skill_id=skill_id, revision=revision)])[0]
