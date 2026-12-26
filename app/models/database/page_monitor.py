"""Workspace-owned page versions and approved routine dependencies."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC
from typing import TYPE_CHECKING

from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Index, Integer, String
from sqlalchemy.orm import Session, deferred

from app.models.database.agent_routine import AgentRoutine, AgentRoutineModel, AgentRoutineRun
from app.models.database.chat_session import ChatSession
from app.models.database.database import Base
from app.models.database.encrypted_types import EncryptedString
from app.models.database.geist_user import GeistUser
from app.models.database.user_settings import UserSettings


if TYPE_CHECKING:
    from app.services.public_pages import PublicPage


class PageVersion(Base):
    """Only the baseline and successful changes are persisted."""

    __tablename__ = "page_version"
    __table_args__ = (Index("ix_page_version_history", "routine_id", "run_id"),)

    run_id = Column(
        Integer, ForeignKey("agent_routine_run.run_id", ondelete="CASCADE"), primary_key=True
    )
    routine_id = Column(
        Integer, ForeignKey("agent_routine.routine_id", ondelete="CASCADE"), nullable=False
    )
    user_id = Column(Integer, ForeignKey("geist_user.user_id"), nullable=False)
    source_url = Column(EncryptedString(aad="page_version.source_url"), nullable=False)
    retrieved_at = Column(DateTime, nullable=False)
    byte_count = Column(Integer, nullable=False)
    digest = Column(String(64), nullable=False)
    page_text = deferred(Column(EncryptedString(aad="page_version.page_text"), nullable=False))
    is_baseline = Column(Boolean, nullable=False)

    @property
    def text(self) -> str:
        # JSON quoting prevents arbitrary page text from masquerading as an
        # encrypted envelope when bound through the legacy-aware column type.
        return json.loads(self.page_text)


@dataclass(frozen=True)
class PendingPage:
    page: PublicPage
    prior_run_id: int | None
    refresh: bool = False


@dataclass(frozen=True)
class PendingPredecessor:
    run_id: int
    chat_id: int
    allow_local_only: bool
    excerpt: str = field(repr=False)


def _lock_workspace(session: Session, user_id: int) -> None:
    """Serialize graph edits, including two simultaneous opposite edges."""
    connection = session.connection()
    if (
        connection.dialect.name == "sqlite"
        and not connection.connection.driver_connection.in_transaction
    ):
        connection.exec_driver_sql("BEGIN IMMEDIATE")
    session.query(GeistUser.user_id).filter_by(user_id=user_id).with_for_update().one()


def _check_dependency(
    session: Session, user_id: int, routine_id: int | None, predecessor: int | None
) -> None:
    if predecessor is None:
        return
    edges = dict(
        session.query(AgentRoutine.routine_id, AgentRoutine.predecessor_routine_id)
        .filter_by(user_id=user_id, approval_status="approved")
        .all()
    )
    seen = {routine_id}
    while predecessor is not None:
        if predecessor in seen:
            raise ValueError("This predecessor would create a routine cycle.")
        if predecessor not in edges:
            raise ValueError("Choose an approved predecessor in this workspace.")
        seen.add(predecessor)
        predecessor = edges[predecessor]


def validate_routine_sources(
    session: Session,
    routine: AgentRoutine,
    *,
    page_approved: bool = False,
    predecessor_approved: bool = False,
) -> None:
    """Run after applying requested fields, before flushing the routine."""
    from app.services.public_pages import validate_page_url

    if routine.page_url is not None:
        routine.page_url = validate_page_url(routine.page_url)
    with session.no_autoflush:
        _lock_workspace(session, routine.user_id)
        previous = (
            session.query(
                AgentRoutine.page_url,
                AgentRoutine.predecessor_routine_id,
                AgentRoutine.approval_status,
                AgentRoutine.agent_type,
                AgentRoutine.model,
                AgentRoutine.source_revision,
            )
            .filter_by(user_id=routine.user_id, routine_id=routine.routine_id)
            .one_or_none()
        )
        new_approval = (
            previous is None
            or previous.approval_status != "approved"
            or previous.agent_type != routine.agent_type
            or previous.model != routine.model
        )
        if routine.approval_status in (None, "approved"):
            if (
                routine.page_url is not None
                and (new_approval or previous.page_url != routine.page_url)
                and page_approved is not True
            ):
                raise ValueError("Approve this public page before scheduling reads.")
            if (
                routine.predecessor_routine_id is not None
                and (
                    new_approval
                    or previous.predecessor_routine_id != routine.predecessor_routine_id
                )
                and predecessor_approved is not True
            ):
                raise ValueError("Approve sharing the selected routine's result.")
        _check_dependency(
            session, routine.user_id, routine.routine_id, routine.predecessor_routine_id
        )
        if previous is not None and (
            new_approval
            or previous.page_url != routine.page_url
            or previous.predecessor_routine_id != routine.predecessor_routine_id
        ):
            # Returning to an earlier URL must not restore a superseded claim
            # or make an old summary eligible for a downstream routine.
            routine.source_revision = previous.source_revision + 1
        if previous is not None and previous.page_url != routine.page_url:
            session.query(PageVersion).filter_by(
                routine_id=routine.routine_id, user_id=routine.user_id
            ).delete(synchronize_session=False)


def delete_routine_sources(session: Session, routine: AgentRoutine) -> None:
    _lock_workspace(session, routine.user_id)
    if (
        session.query(AgentRoutine.routine_id)
        .filter_by(user_id=routine.user_id, predecessor_routine_id=routine.routine_id)
        .first()
    ):
        raise ValueError("Remove this routine from its dependents before deleting it.")
    # Page versions belong to their run rows and cascade with them.


def routine_output(
    session: Session, run: AgentRoutineRun, *, allow_local_only: bool = True
) -> str | None:
    """Reopen the original turn, never a later reply or a cached copy of a deleted result."""
    if run.status != "succeeded" or run.chat_id is None:
        return None
    chats = session.query(ChatSession.chat_history).filter_by(
        user_id=run.user_id,
        chat_session_id=run.chat_id,
        memory_enabled=True,
        memory_mode="public",
        folder_id=None,
    )
    if not allow_local_only:
        chats = chats.filter_by(local_only_taint=False)
    try:
        turns = json.loads(chats.scalar() or "[]")
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(turns, list) or not turns or not isinstance(turns[0], dict):
        return None
    turn = turns[0]
    user, ai = turn.get("user"), turn.get("ai")
    if (
        turn.get("status") != "completed"
        or not isinstance(user, str)
        or not user.startswith(f"[Scheduled routine #{run.routine_id}:")
        or not isinstance(ai, str)
        or not ai.strip()
    ):
        return None
    return ai.strip()


def predecessor_result(
    session: Session, routine: AgentRoutineModel, *, allow_local_only: bool
) -> PendingPredecessor:
    predecessor = routine.predecessor_routine_id
    _check_dependency(session, routine.user_id, routine.routine_id, predecessor)
    source = (
        session.query(AgentRoutine.page_url, AgentRoutine.source_revision)
        .filter_by(user_id=routine.user_id, routine_id=predecessor, approval_status="approved")
        .one_or_none()
    )
    if source is None:
        raise ValueError("Choose an approved predecessor in this workspace.")
    runs = session.query(AgentRoutineRun).filter_by(
        user_id=routine.user_id,
        routine_id=predecessor,
        source_revision=source.source_revision,
        status="succeeded",
    )
    if source.page_url:
        # A successful no-op poll has no output. Only consider changes to the
        # currently approved page, even if another page used to be monitored.
        runs = runs.join(PageVersion, PageVersion.run_id == AgentRoutineRun.run_id).filter(
            PageVersion.user_id == routine.user_id,
            PageVersion.routine_id == predecessor,
            PageVersion.is_baseline.is_(False),
        )
    latest = runs.order_by(AgentRoutineRun.run_id.desc()).first()
    if latest is not None:
        value = routine_output(session, latest, allow_local_only=allow_local_only)
        if value is not None:
            return PendingPredecessor(
                latest.run_id,
                latest.chat_id,
                allow_local_only,
                value[:3000] + ("…" if len(value) > 3000 else ""),
            )
    raise ValueError("The approved predecessor has no accessible successful result.")


def active_sources(session: Session, routine: AgentRoutineModel) -> bool:
    """Recheck the claimed input before network access and before publishing."""
    stored = (
        session.query(AgentRoutine.page_url)
        .filter_by(
            user_id=routine.user_id,
            routine_id=routine.routine_id,
            approval_status="approved",
            source_revision=routine.source_revision,
            predecessor_routine_id=routine.predecessor_routine_id,
            prompt=routine.prompt,
            skill_id=routine.skill_id,
            skill_revision=routine.skill_revision,
            last_run_at=routine.last_run_at,
        )
        .one_or_none()
    )
    return stored is not None and stored.page_url == routine.page_url


def latest_version(session: Session, routine: AgentRoutineModel) -> PageVersion | None:
    return (
        session.query(PageVersion)
        .filter_by(user_id=routine.user_id, routine_id=routine.routine_id)
        .order_by(PageVersion.run_id.desc())
        .first()
    )


def needs_manual_refresh(session: Session, routine: AgentRoutineModel, prior: PageVersion) -> bool:
    """Only a manual claim can regenerate a summary under newly approved inputs."""
    return (
        session.query(AgentRoutineRun.run_id)
        .filter_by(
            run_id=prior.run_id,
            user_id=routine.user_id,
            routine_id=routine.routine_id,
            status="succeeded",
        )
        .filter(AgentRoutineRun.source_revision < routine.source_revision)
        .first()
        is not None
    )


def _predecessor_current(session: Session, routine: AgentRoutineModel) -> bool:
    if routine.predecessor_routine_id is None:
        return True
    prepared = routine.pending_predecessor
    if prepared is None:
        return False
    if prepared.allow_local_only:
        mode = session.query(UserSettings.privacy_mode).filter_by(user_id=routine.user_id).scalar()
        if mode != "local_only":
            return False
    try:
        return prepared == predecessor_result(
            session, routine, allow_local_only=prepared.allow_local_only
        )
    except ValueError:
        return False


def finalize_routine_sources(
    session: Session,
    routine: AgentRoutineModel,
    run: AgentRoutineRun,
    *,
    chat_id: int | None,
) -> None:
    """Set the receipt outcome and publish its version in the same winning transaction."""
    if chat_id is not None:
        # The conversation may have been deleted between generation and completion.
        run.chat_id = (
            session.query(ChatSession.chat_session_id)
            .filter_by(user_id=routine.user_id, chat_session_id=chat_id)
            .with_for_update()
            .scalar()
        )
    if run.status != "succeeded":
        return

    pending = routine.pending_page
    current = latest_version(session, routine) if routine.page_url else None
    if (
        not active_sources(session, routine)
        or (routine.page_url and pending is None)
        or (pending and (current.run_id if current else None) != pending.prior_run_id)
    ):
        run.status = "cancelled"
        run.error = "The approved inputs changed. Run again with the current settings."
        run.chat_id = None
        return

    baseline = pending is not None and current is None
    if pending and current and current.digest == pending.page.digest:
        if not pending.refresh:
            run.page_status = "unchanged"
            return
        if run.trigger_type != "manual" or not needs_manual_refresh(session, routine, current):
            run.status = "cancelled"
            run.error = "The page no longer needs a fresh summary."
            run.chat_id = None
            return
    if not baseline:
        if not _predecessor_current(session, routine):
            run.status = "cancelled"
            run.error = (
                "The approved predecessor result changed. Run again to use its latest result."
            )
            run.chat_id = None
            return
        if routine_output(session, run) is None:
            run.status = "failed"
            run.error = "No accessible summary was saved. The previous result is unchanged."
            run.chat_id = None
            return
    if pending is None:
        return

    if baseline:
        run.page_status = "baseline"
    elif pending.refresh:
        run.page_status = "refreshed"
    page = pending.page
    session.add(
        PageVersion(
            run_id=run.run_id,
            routine_id=routine.routine_id,
            user_id=routine.user_id,
            source_url=page.source_url,
            retrieved_at=page.retrieved_at.astimezone(UTC).replace(tzinfo=None),
            byte_count=page.byte_count,
            digest=page.digest,
            page_text=json.dumps(page.text, ensure_ascii=False),
            is_baseline=baseline,
        )
    )
