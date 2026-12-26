"""AgentRoutine database models: user-defined recurring agent prompts and run history."""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    or_,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.database.database import Base, SessionLocal
from app.models.database.encrypted_types import EncryptedText
from app.schemas.routine import RoutineAccess, RoutineCreate, RoutineSchedule, RoutineUpdate
from app.services.cron_schedule import last_fire_at_or_before, next_fire_after


if TYPE_CHECKING:
    from app.models.database.page_monitor import PendingPage, PendingPredecessor


_REQUIRED_FIELDS = frozenset(
    {
        "name",
        "prompt",
        "interval_minutes",
        "enabled",
        "timezone",
        "missed_policy",
        "max_turns",
        "max_tool_calls",
        "timeout_seconds",
    }
)
_APPROVAL_FIELDS = {"page_approved", "predecessor_approved"}
_TIMING_FIELDS = {"interval_minutes", "cron_expression", "timezone", "run_at"}
_CLAIM_FIELDS = (RoutineCreate.model_fields.keys() - _APPROVAL_FIELDS) | {
    "source_revision",
    "next_run_at",
    "scheduled_resume_at",
    "scheduled_count",
    "run_once_requested",
}
_MISSED_GRACE = datetime.timedelta(minutes=2)
_SKILL_UNAVAILABLE = "Pinned skill unavailable. Review the skill and its revision before resuming."
_ACCOUNT_UNAVAILABLE = (
    "A selected connection changed or is unavailable. Review the routine's accounts."
)


class AgentRoutine(Base):
    """A prompt the agent runs on an interval or cron schedule without a user present."""

    __tablename__ = "agent_routine"
    __table_args__ = (Index("ix_agent_routine_next_run", "enabled", "next_run_at"),)

    routine_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("geist_user.user_id"), nullable=False)
    name = Column(String, nullable=False)
    prompt = Column(String, nullable=False)
    interval_minutes = Column(Integer, nullable=False, default=60)
    cron_expression = Column(String(100), nullable=True)
    timezone = Column(String(100), nullable=False, default="UTC", server_default="UTC")
    agent_type = Column(String(32), nullable=True)
    model = Column(String(255), nullable=True)
    run_at = Column(DateTime, nullable=True)
    repeat_count = Column(Integer, nullable=True)
    scheduled_count = Column(Integer, nullable=False, default=0, server_default="0")
    missed_policy = Column(String(8), nullable=False, default="latest", server_default="latest")
    scheduled_resume_at = Column(DateTime, nullable=True)
    approval_status = Column(
        String(16), nullable=False, default="approved", server_default="approved"
    )
    skill_id = Column(String(32), nullable=True)
    skill_revision = Column(Integer, nullable=True)
    max_turns = Column(Integer, nullable=False, default=8, server_default="8")
    max_tool_calls = Column(Integer, nullable=False, default=8, server_default="8")
    timeout_seconds = Column(Integer, nullable=False, default=300, server_default="300")
    allowed_tools = Column(JSON(none_as_null=True), nullable=True)
    access_policy = Column(EncryptedText(aad="agent_routine.access_policy"), nullable=True)
    page_url = Column(EncryptedText(aad="agent_routine.page_url"), nullable=True)
    source_revision = Column(Integer, nullable=False, default=0, server_default="0")
    predecessor_routine_id = Column(
        Integer, ForeignKey("agent_routine.routine_id", ondelete="RESTRICT"), nullable=True
    )
    enabled = Column(Boolean, nullable=False, default=True)
    run_once_requested = Column(Boolean, nullable=False, default=False)
    last_run_at = Column(DateTime, nullable=True)
    last_status = Column(String(32), nullable=True)
    last_error = Column(String(500), nullable=True)
    next_run_at = Column(DateTime, nullable=True)
    create_date = Column(DateTime, default=datetime.datetime.utcnow)
    update_date = Column(
        DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow
    )

    @property
    def access(self) -> RoutineAccess | None:
        if self.access_policy is None:
            return None
        return RoutineAccess.model_validate_json(self.access_policy)

    @access.setter
    def access(self, value: RoutineAccess | dict | None) -> None:
        self.access_policy = (
            RoutineAccess.model_validate(value).model_dump_json() if value is not None else None
        )


class AgentRoutineRun(Base):
    """Recorded execution attempt for an agent routine."""

    __tablename__ = "agent_routine_run"
    __table_args__ = (
        UniqueConstraint(
            "routine_id",
            "scheduled_for",
            name="uq_agent_routine_run_occurrence",
        ),
        Index("ix_agent_routine_run_routine_started", "routine_id", "started_at"),
        {"sqlite_autoincrement": True},
    )

    run_id = Column(Integer, primary_key=True, autoincrement=True)
    routine_id = Column(
        Integer,
        ForeignKey("agent_routine.routine_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id = Column(Integer, ForeignKey("geist_user.user_id"), nullable=False, index=True)
    trigger_type = Column(String(16), nullable=False, default="schedule", server_default="schedule")
    scheduled_for = Column(DateTime, nullable=False)
    started_at = Column(DateTime, nullable=False, default=datetime.datetime.utcnow)
    deadline_at = Column(DateTime, nullable=True)
    page_status = Column(String(16), nullable=True)
    source_revision = Column(Integer, nullable=False, default=0, server_default="0")
    finished_at = Column(DateTime, nullable=True)
    status = Column(String(32), nullable=False, default="running", server_default="running")
    error = Column(String(500), nullable=True)
    skill_id = Column(String(32), nullable=True)
    skill_revision = Column(Integer, nullable=True)
    missed_from = Column(DateTime, nullable=True)
    missed_through = Column(DateTime, nullable=True)
    chat_id = Column(
        Integer,
        ForeignKey("chat_session.chat_session_id", ondelete="SET NULL"),
        nullable=True,
    )


@dataclass
class AgentRoutineModel:
    routine_id: int
    user_id: int
    name: str
    prompt: str
    interval_minutes: int
    enabled: bool
    last_run_at: datetime.datetime | None
    next_run_at: datetime.datetime | None
    create_date: datetime.datetime
    update_date: datetime.datetime
    run_once_requested: bool = False
    last_status: str | None = None
    last_error: str | None = None
    cron_expression: str | None = None
    timezone: str = "UTC"
    agent_type: str | None = None
    model: str | None = None
    active_run_id: int | None = None
    run_at: datetime.datetime | None = None
    repeat_count: int | None = None
    scheduled_count: int = 0
    missed_policy: str = "latest"
    scheduled_resume_at: datetime.datetime | None = None
    approval_status: str = "approved"
    skill_id: str | None = None
    skill_revision: int | None = None
    skill_instructions: str | None = None
    max_turns: int = 8
    max_tool_calls: int = 8
    timeout_seconds: int = 300
    allowed_tools: list[str] | None = None
    access: RoutineAccess | None = field(default=None, repr=False)
    page_url: str | None = None
    predecessor_routine_id: int | None = None
    source_revision: int = 0
    pending_page: PendingPage | None = field(default=None, repr=False)
    pending_predecessor: PendingPredecessor | None = field(default=None, repr=False)
    event_receipt: str | None = field(default=None, repr=False)


@dataclass
class AgentRoutineRunModel:
    run_id: int
    routine_id: int
    user_id: int
    trigger_type: str
    scheduled_for: datetime.datetime
    started_at: datetime.datetime
    finished_at: datetime.datetime | None
    status: str
    error: str | None = None
    chat_id: int | None = None
    skill_id: str | None = None
    skill_revision: int | None = None
    missed_from: datetime.datetime | None = None
    missed_through: datetime.datetime | None = None


def _to_model(routine: AgentRoutine) -> AgentRoutineModel:
    return AgentRoutineModel(
        routine_id=routine.routine_id,
        user_id=routine.user_id,
        name=routine.name,
        prompt=routine.prompt,
        interval_minutes=routine.interval_minutes,
        cron_expression=routine.cron_expression,
        timezone=routine.timezone or "UTC",
        agent_type=routine.agent_type,
        model=routine.model,
        run_at=routine.run_at,
        repeat_count=routine.repeat_count,
        scheduled_count=routine.scheduled_count,
        missed_policy=routine.missed_policy,
        scheduled_resume_at=routine.scheduled_resume_at,
        approval_status=routine.approval_status,
        skill_id=routine.skill_id,
        skill_revision=routine.skill_revision,
        max_turns=routine.max_turns,
        max_tool_calls=routine.max_tool_calls,
        timeout_seconds=routine.timeout_seconds,
        allowed_tools=routine.allowed_tools,
        access=routine.access,
        page_url=routine.page_url,
        source_revision=routine.source_revision,
        predecessor_routine_id=routine.predecessor_routine_id,
        enabled=routine.enabled,
        run_once_requested=routine.run_once_requested,
        last_run_at=routine.last_run_at,
        last_status=routine.last_status,
        last_error=routine.last_error,
        next_run_at=routine.next_run_at,
        create_date=routine.create_date,
        update_date=routine.update_date,
    )


def _to_run_model(run: AgentRoutineRun) -> AgentRoutineRunModel:
    return AgentRoutineRunModel(
        run_id=run.run_id,
        routine_id=run.routine_id,
        user_id=run.user_id,
        trigger_type=run.trigger_type,
        scheduled_for=run.scheduled_for,
        started_at=run.started_at,
        finished_at=run.finished_at,
        status=run.status,
        error=run.error,
        chat_id=run.chat_id,
        skill_id=run.skill_id,
        skill_revision=run.skill_revision,
        missed_from=run.missed_from,
        missed_through=run.missed_through,
    )


def _validate_model_selection(
    user_id: int,
    agent_type: str | None,
    model: str | None,
) -> None:
    """Validate that an explicit routine model matches agent_type and workspace constraints."""
    if model is None:
        return

    from agents.architectures.registry import get_model_by_id, provider_to_string
    from agents.model_catalog import default_local_model_id
    from agents.model_ids import canonicalize_local_model_id
    from app.models.database.user_settings import get_user_settings

    settings = get_user_settings(user_id)
    raw_default_local = (
        (getattr(settings, "default_local_model", None) or "").strip()
        if settings is not None
        else ""
    )
    active_local = canonicalize_local_model_id(raw_default_local or default_local_model_id())

    spec = get_model_by_id(model)
    if spec is None:
        canonical_candidate = canonicalize_local_model_id(model)
        if canonical_candidate != model:
            spec = get_model_by_id(canonical_candidate)

    if spec is not None:
        provider_name = provider_to_string(spec.provider)
        is_local_spec = bool(spec.local or provider_name == "offline")
        if agent_type == "local" and not is_local_spec:
            raise ValueError(
                f"Model '{model}' is an online model and cannot be used with agent_type='local'"
            )
        if agent_type == "online" and is_local_spec:
            raise ValueError(
                f"Model '{model}' is a local model and cannot be used with agent_type='online'"
            )
        if is_local_spec and canonicalize_local_model_id(model) != active_local:
            raise ValueError(
                f"Local routine model '{model}' must match the active workspace local model "
                f"'{active_local}'; leave model unset to follow the workspace default."
            )
        return

    effective_type = agent_type or (
        (getattr(settings, "default_agent_type", None) or "local")
        if settings is not None
        else "local"
    )
    if effective_type == "local":
        if canonicalize_local_model_id(model) != active_local:
            raise ValueError(
                f"Unknown or non-active local model '{model}'. Local routines must use the "
                f"active workspace local model '{active_local}' or leave model unset."
            )
        return

    workspace_online_default = (
        (getattr(settings, "default_online_model", None) or "").strip()
        if settings is not None
        else ""
    )
    if model != workspace_online_default:
        raise ValueError(
            f"Unknown online model '{model}'. Select a model from the catalog or leave model "
            "unset to use the workspace default."
        )


def _distinct_manual_scheduled_for(
    session,
    routine: AgentRoutine,
    candidate: datetime.datetime,
) -> datetime.datetime:
    """Reserve a distinct timestamp even when a test coincides with a missed interval."""
    latest_run = (
        session.query(AgentRoutineRun.scheduled_for)
        .filter_by(routine_id=routine.routine_id)
        .order_by(AgentRoutineRun.scheduled_for.desc())
        .first()
    )
    tick = datetime.timedelta(microseconds=1)
    if latest_run and candidate <= latest_run[0]:
        candidate = latest_run[0] + tick
    # Cron uses whole minutes. Every possible catch-up interval preserves the
    # microsecond of its original due time, including the latest missed one.
    reserved = routine.scheduled_resume_at or routine.next_run_at
    while candidate.microsecond == 0 or (
        reserved is not None and candidate.microsecond == reserved.microsecond
    ):
        candidate += tick
    return candidate


def _as_naive_utc(value: datetime.datetime) -> datetime.datetime:
    if value.tzinfo is None:
        return value
    try:
        return value.astimezone(datetime.UTC).replace(tzinfo=None)
    except OverflowError as error:
        raise ValueError("Timestamp outside the supported range") from error


def _next_occurrence(
    schedule: RoutineSchedule | AgentRoutine | AgentRoutineModel, now: datetime.datetime
) -> datetime.datetime:
    if schedule.run_at is not None:
        run_at = _as_naive_utc(schedule.run_at)
        if run_at <= now:
            raise ValueError("Choose a future date and time for this one-time run")
        return run_at
    if schedule.cron_expression:
        return next_fire_after(schedule.cron_expression, now, schedule.timezone)
    return now + datetime.timedelta(minutes=schedule.interval_minutes)


def preview_routine(
    schedule: RoutineSchedule, *, now: datetime.datetime | None = None
) -> list[datetime.datetime]:
    """Calculate upcoming UTC instants without persisting or claiming a routine."""
    current = _as_naive_utc(now or datetime.datetime.utcnow())
    count = 1 if schedule.run_at is not None else min(schedule.repeat_count or 3, 3)
    upcoming = []
    for _ in range(count):
        current = _next_occurrence(schedule, current)
        upcoming.append(current)
    return upcoming


def resolve_routine_skill(routine: AgentRoutine | AgentRoutineModel) -> str | None:
    if routine.skill_id is None and routine.skill_revision is None:
        return None
    if not routine.skill_id or routine.skill_revision is None:
        raise ValueError("Choose both a skill and its revision")

    from app.services.user_skills import resolve_skill

    try:
        return resolve_skill(routine.user_id, routine.skill_id, routine.skill_revision)
    except ValueError as error:
        raise ValueError(_SKILL_UNAVAILABLE) from error


def validate_routine_accounts(session: Session, routine: AgentRoutine | AgentRoutineModel) -> None:
    """Never transfer a saved account selection to a replacement connection with the same ID."""
    access = routine.access
    if access is None or not access.accounts:
        return
    from app.models.database.mcp_server import McpServer

    versions = {account.id: account.version for account in access.accounts}
    with session.no_autoflush:
        rows = (
            session.query(McpServer.mcp_server_id, McpServer.update_date)
            .filter_by(workspace_id=routine.user_id, enabled=True)
            .filter(McpServer.mcp_server_id.in_(list(versions)))
            .all()
        )
    if versions != {key: updated.isoformat() for key, updated in rows if updated is not None}:
        raise ValueError(_ACCOUNT_UNAVAILABLE)


def _validate_sources(
    session,
    routine: AgentRoutine,
    approvals: dict,
    *,
    changed: bool = False,
) -> None:
    if not (changed or routine.page_url or routine.predecessor_routine_id):
        return
    from app.models.database.page_monitor import validate_routine_sources

    validate_routine_sources(session, routine, **approvals)


def _lock_routine(
    session, routine_id: int, *, user_id: int | None = None, status: str = "approved"
) -> AgentRoutine | None:
    # A write acquires the row before we compare mutable fields, including JSON tool
    # selections. SQLite ignores SELECT FOR UPDATE, and PostgreSQL JSON has no '='.
    query = session.query(AgentRoutine).filter_by(routine_id=routine_id, approval_status=status)
    if user_id is not None:
        query = query.filter_by(user_id=user_id)
    if (
        query.update(
            {AgentRoutine.update_date: AgentRoutine.update_date}, synchronize_session=False
        )
        != 1
    ):
        return None
    return query.one()


def create_routine(
    user_id: int,
    name: str,
    prompt: str,
    interval_minutes: int = 60,
    enabled: bool = True,
    *,
    now: datetime.datetime | None = None,
    suggestion: bool = False,
    **options,
) -> AgentRoutineModel:
    """Validate all entry points, including callers outside the HTTP API."""
    values = RoutineCreate(
        name=name, prompt=prompt, interval_minutes=interval_minutes, enabled=enabled, **options
    )
    _validate_model_selection(user_id, values.agent_type, values.model)
    next_run = _next_occurrence(values, _as_naive_utc(now or datetime.datetime.utcnow()))
    routine = AgentRoutine(
        user_id=user_id,
        **values.model_dump(exclude=_APPROVAL_FIELDS),
        approval_status="pending" if suggestion else "approved",
    )
    if routine.run_at is not None:
        routine.run_at = next_run
        routine.repeat_count = 1
    if suggestion:
        routine.enabled = False
    routine.next_run_at = next_run if routine.enabled else None
    resolve_routine_skill(routine)
    with SessionLocal() as session:
        validate_routine_accounts(session, routine)
        _validate_sources(session, routine, values.model_dump(include=_APPROVAL_FIELDS))
        session.add(routine)
        session.commit()
        session.refresh(routine)
        return _to_model(routine)


def list_routines(user_id: int, *, suggestions: bool = False) -> list[AgentRoutineModel]:
    """Return approved routines or pending suggestions, scoped to one workspace."""
    with SessionLocal() as session:
        routines = (
            session.query(AgentRoutine)
            .filter_by(user_id=user_id, approval_status="pending" if suggestions else "approved")
            .order_by(AgentRoutine.routine_id)
            .all()
        )
        return [_to_model(routine) for routine in routines]


def get_routine(routine_id: int) -> AgentRoutineModel | None:
    with SessionLocal() as session:
        routine = (
            session.query(AgentRoutine)
            .filter_by(routine_id=routine_id, approval_status="approved")
            .first()
        )
        return _to_model(routine) if routine else None


def accept_suggestion(
    user_id: int,
    routine_id: int,
    *,
    page_approved: bool = False,
    predecessor_approved: bool = False,
    now: datetime.datetime | None = None,
) -> AgentRoutineModel | None:
    with SessionLocal() as session:
        routine = _lock_routine(session, routine_id, user_id=user_id, status="pending")
        if routine is None:
            return None
        if routine.page_url and page_approved is not True:
            raise ValueError("Approve the page URL before accepting this suggestion")
        if routine.predecessor_routine_id and predecessor_approved is not True:
            raise ValueError("Approve the predecessor before accepting this suggestion")
        routine.approval_status = "approved"
        _validate_sources(
            session,
            routine,
            {"page_approved": page_approved, "predecessor_approved": predecessor_approved},
        )
        resolve_routine_skill(routine)
        validate_routine_accounts(session, routine)
        _validate_model_selection(user_id, routine.agent_type, routine.model)
        routine.next_run_at = _next_occurrence(
            routine, _as_naive_utc(now or datetime.datetime.utcnow())
        )
        routine.enabled = True
        session.commit()
        session.refresh(routine)
        return _to_model(routine)


def _retire(routine: AgentRoutine) -> None:
    # Retire the ID on SQLite too. A stale approval or usage record must
    # never point to a different procedure after the highest row is removed.
    routine.approval_status = "dismissed"
    routine.enabled = routine.run_once_requested = False
    routine.name = routine.prompt = ""
    routine.agent_type = routine.model = None
    routine.skill_id = routine.skill_revision = None
    routine.page_url = routine.predecessor_routine_id = None
    routine.allowed_tools = None
    routine.access = None
    routine.last_error = routine.last_status = None
    routine.last_run_at = routine.next_run_at = routine.scheduled_resume_at = None
    routine.run_at = routine.cron_expression = routine.repeat_count = None
    routine.timezone = "UTC"


def dismiss_suggestion(user_id: int, routine_id: int) -> bool:
    with SessionLocal() as session:
        routine = _lock_routine(session, routine_id, user_id=user_id, status="pending")
        if routine is None:
            return False
        _retire(routine)
        session.commit()
        return True


def update_routine(
    routine_id: int,
    updates: dict,
    *,
    user_id: int | None = None,
    now: datetime.datetime | None = None,
) -> AgentRoutineModel | None:
    parsed = RoutineUpdate.model_validate(updates)
    changes = parsed.model_dump(exclude_unset=True, exclude=_APPROVAL_FIELDS)
    if "access" in changes:
        changes["access"] = parsed.access
    expected_revision = changes.pop("expected_source_revision", None)
    if any(value is None and field in _REQUIRED_FIELDS for field, value in changes.items()):
        raise ValueError("Invalid routine update fields")
    if changes.get("run_at") is not None:
        changes["run_at"] = _as_naive_utc(changes["run_at"])
    if ("skill_id" in changes) != ("skill_revision" in changes):
        raise ValueError("Update both the skill and revision together")

    current = _as_naive_utc(now or datetime.datetime.utcnow())
    with SessionLocal() as session:
        routine = _lock_routine(session, routine_id, user_id=user_id)
        if routine is None:
            return None
        if expected_revision is not None and routine.source_revision != expected_revision:
            raise ValueError(
                "The sources or model changed. Review the latest routine before saving."
            )
        changed = {field for field in changes if changes[field] != getattr(routine, field)}
        was_enabled = routine.enabled
        for field, value in changes.items():
            setattr(routine, field, value)
        if "run_at" in changed:
            routine.scheduled_count = 0
            if "repeat_count" not in changes:
                routine.repeat_count = None
        if routine.run_at is not None:
            if routine.cron_expression or routine.repeat_count not in (None, 1):
                raise ValueError("A one-time run cannot have a cron expression or repeat")
            routine.repeat_count = 1
        if routine.repeat_count is not None and routine.repeat_count < routine.scheduled_count:
            raise ValueError(
                "The total cannot be less than the number of scheduled runs already claimed"
            )
        if routine.repeat_count is not None and routine.scheduled_count == routine.repeat_count:
            if changes.get("enabled"):
                raise ValueError(
                    "This schedule is complete. Set a new time or raise its total first"
                )
            routine.enabled = False
        if changed & {"agent_type", "model"} or (routine.enabled and not was_enabled):
            _validate_model_selection(routine.user_id, routine.agent_type, routine.model)
        if changed & {"skill_id", "skill_revision"} or (routine.enabled and not was_enabled):
            resolve_routine_skill(routine)
        if "access" in changed or (routine.enabled and not was_enabled):
            validate_routine_accounts(session, routine)
        if changed & {"page_url", "predecessor_routine_id", "agent_type", "model"}:
            _validate_sources(
                session, routine, parsed.model_dump(include=_APPROVAL_FIELDS), changed=True
            )
        timing_changed = bool(changed & _TIMING_FIELDS)
        re_enabled = routine.enabled and not was_enabled
        if timing_changed or re_enabled:
            next_run = _next_occurrence(routine, current)
            if routine.enabled and routine.run_once_requested:
                routine.scheduled_resume_at = next_run
            elif routine.enabled:
                routine.next_run_at = next_run
        if changes.get("enabled") is False or (was_enabled and not routine.enabled):
            routine.next_run_at = None
            routine.scheduled_resume_at = None
            routine.run_once_requested = False
        if re_enabled and routine.last_status == "paused":
            routine.last_error = None
            routine.last_status = None
        routine.update_date = current
        session.commit()
        session.refresh(routine)
        return _to_model(routine)


def delete_routine(routine_id: int, *, user_id: int | None = None) -> bool:
    with SessionLocal() as session:
        routine = _lock_routine(session, routine_id, user_id=user_id)
        if routine is None:
            return False
        dependent = (
            session.query(AgentRoutine.routine_id)
            .filter_by(predecessor_routine_id=routine_id)
            .first()
        )
        if routine.page_url or routine.predecessor_routine_id or dependent is not None:
            from app.models.database.page_monitor import delete_routine_sources

            delete_routine_sources(session, routine)
        session.query(AgentRoutineRun).filter_by(routine_id=routine_id).delete(
            synchronize_session=False
        )
        _retire(routine)
        session.commit()
        return True


def schedule_routine_once(
    routine_id: int,
    *,
    user_id: int | None = None,
    now: datetime.datetime | None = None,
) -> AgentRoutineModel | None:
    """Queue one manual run without shifting the next scheduled occurrence."""
    with SessionLocal() as session:
        routine = _lock_routine(session, routine_id, user_id=user_id)
        if routine is None:
            return None
        if routine.run_once_requested:
            return _to_model(routine)
        resolve_routine_skill(routine)
        validate_routine_accounts(session, routine)
        current = _as_naive_utc(now or datetime.datetime.utcnow())
        routine.scheduled_resume_at = routine.next_run_at if routine.enabled else None
        routine.next_run_at = _distinct_manual_scheduled_for(session, routine, current)
        routine.run_once_requested = True
        session.commit()
        session.refresh(routine)
        return _to_model(routine)


def _scheduled_query(session):
    return (
        session.query(AgentRoutine)
        .filter_by(approval_status="approved")
        .filter(or_(AgentRoutine.enabled.is_(True), AgentRoutine.run_once_requested.is_(True)))
        .filter(AgentRoutine.next_run_at.isnot(None))
        .order_by(AgentRoutine.next_run_at, AgentRoutine.routine_id)
    )


def next_due_at(user_id: int | tuple[int, ...]) -> datetime.datetime | None:
    with SessionLocal() as session:
        row = (
            _scheduled_query(session)
            .filter(AgentRoutine.user_id.in_((user_id,) if isinstance(user_id, int) else user_id))
            .with_entities(AgentRoutine.next_run_at)
            .first()
        )
        return row[0] if row else None


def get_due_routines(
    now: datetime.datetime | None = None, *, limit: int = 8
) -> list[AgentRoutineModel]:
    from app.services.connections.events import due_events

    current = _as_naive_utc(now or datetime.datetime.utcnow())
    limit = max(1, min(limit, 64))
    with SessionLocal() as session:
        routines = (
            _scheduled_query(session).filter(AgentRoutine.next_run_at <= current).limit(limit).all()
        )
        events = due_events(session, current, max(limit - len(routines), limit // 2))
        return [_to_model(routine) for routine in routines[: limit - len(events)]] + events


def _schedule_claim(routine: AgentRoutine, run: AgentRoutineRun, now: datetime.datetime) -> None:
    """Coalesce missed times into one recorded occurrence and advance the schedule."""
    first = routine.next_run_at
    latest = first
    if routine.cron_expression:
        latest = max(first, last_fire_at_or_before(routine.cron_expression, now, routine.timezone))
    elif routine.run_at is None:
        period = datetime.timedelta(minutes=routine.interval_minutes)
        latest = first + ((now - first) // period) * period
    run.scheduled_for = latest

    expired = routine.missed_policy == "skip" and now - latest > _MISSED_GRACE
    if expired:
        run.status = "skipped"
        run.error = "Skipped because the occurrence was more than two minutes late."
        run.finished_at = now
        run.missed_from = first
        run.missed_through = latest
    else:
        routine.scheduled_count += 1
        if first < latest:
            run.missed_from = first
            if routine.cron_expression:
                run.missed_through = last_fire_at_or_before(
                    routine.cron_expression,
                    latest - datetime.timedelta(seconds=1),
                    routine.timezone,
                )
            else:
                run.missed_through = latest - datetime.timedelta(minutes=routine.interval_minutes)

    if routine.run_at is not None or (
        routine.repeat_count is not None and routine.scheduled_count >= routine.repeat_count
    ):
        routine.enabled = False
        routine.next_run_at = None
    else:
        routine.next_run_at = _next_occurrence(routine, now)


def pause_for_review(routine: AgentRoutine, reason: str = _SKILL_UNAVAILABLE) -> None:
    routine.enabled = False
    routine.run_once_requested = False
    routine.next_run_at = None
    routine.scheduled_resume_at = None
    routine.last_status = "paused"
    routine.last_error = reason


def claim_routine_run(
    routine: AgentRoutineModel,
    now: datetime.datetime | None = None,
    *,
    timeout_seconds: float = 3600,
) -> bool:
    """Claim the exact event or schedule snapshot and create its run atomically."""
    current = _as_naive_utc(now or datetime.datetime.utcnow())
    if routine.event_receipt is None and (
        routine.next_run_at is None
        or routine.next_run_at > current
        or not (routine.enabled or routine.run_once_requested)
        or routine.approval_status != "approved"
    ):
        return False
    with SessionLocal() as session:
        stored = _lock_routine(session, routine.routine_id, user_id=routine.user_id)
        if stored is None or any(
            getattr(stored, field) != getattr(routine, field) for field in _CLAIM_FIELDS
        ):
            return False
        receipt = None
        if routine.event_receipt is not None:
            from app.services.connections.events import claim_event

            receipt = claim_event(session, stored, routine.event_receipt, current)
            if receipt is None:
                return False
        try:
            routine.skill_instructions = resolve_routine_skill(stored)
            validate_routine_accounts(session, stored)
        except ValueError as error:
            if receipt is not None:
                receipt.status = "expired"
            pause_for_review(stored, str(error))
            session.commit()
            return False
        run = AgentRoutineRun(
            routine_id=routine.routine_id,
            user_id=routine.user_id,
            trigger_type="manual" if stored.run_once_requested else "schedule",
            scheduled_for=stored.next_run_at,
            started_at=current,
            deadline_at=current
            + datetime.timedelta(seconds=min(stored.timeout_seconds, timeout_seconds)),
            status="running",
            skill_id=stored.skill_id,
            skill_revision=stored.skill_revision,
            source_revision=stored.source_revision,
        )
        if receipt is not None:
            run.trigger_type = "event"
            run.scheduled_for = _distinct_manual_scheduled_for(session, stored, current)
        elif stored.run_once_requested:
            run.scheduled_for = _distinct_manual_scheduled_for(session, stored, stored.next_run_at)
            stored.run_once_requested = False
            stored.next_run_at = stored.scheduled_resume_at if stored.enabled else None
            stored.scheduled_resume_at = None
            # Requests queued before the separate schedule timestamp was introduced.
            if stored.enabled and stored.next_run_at is None:
                stored.next_run_at = _next_occurrence(stored, current)
        else:
            if stored.repeat_count is not None and stored.scheduled_count >= stored.repeat_count:
                stored.enabled = False
                stored.next_run_at = None
                session.commit()
                return False
            _schedule_claim(stored, run, current)
        stored.last_run_at = current
        stored.last_status = run.status
        stored.last_error = run.error
        session.add(run)
        try:
            session.flush()
            run_id = run.run_id
            run_status = run.status
            if receipt is not None:
                receipt.run_id = run_id
            session.commit()
        except IntegrityError:
            session.rollback()
            return False
        routine.last_run_at = current
        routine.active_run_id = run_id
        routine.last_status = run_status
        return run_status == "running"


def finish_routine_run(
    routine: AgentRoutineModel,
    status: str,
    error: str | None = None,
    *,
    chat_id: int | None = None,
) -> bool:
    """Return true only to the first writer of the terminal outcome."""
    if routine.last_run_at is None and routine.active_run_id is None:
        return False
    truncated_error = error[:500] if error else None
    with SessionLocal() as session:
        run_updates: dict = {
            AgentRoutineRun.status: status,
            AgentRoutineRun.error: truncated_error,
            AgentRoutineRun.finished_at: datetime.datetime.utcnow(),
        }
        has_sources = bool(routine.page_url or routine.predecessor_routine_id)
        if chat_id is not None and not has_sources:
            run_updates[AgentRoutineRun.chat_id] = chat_id

        run_query = session.query(AgentRoutineRun).filter_by(
            routine_id=routine.routine_id, user_id=routine.user_id
        )
        if routine.active_run_id is not None:
            run_query = run_query.filter_by(run_id=routine.active_run_id)
        else:
            run_query = run_query.filter_by(started_at=routine.last_run_at)
        if (
            run_query.filter_by(status="running").update(run_updates, synchronize_session=False)
            != 1
        ):
            return False
        stored = (
            session.query(AgentRoutine)
            .filter_by(
                routine_id=routine.routine_id,
                user_id=routine.user_id,
                last_run_at=routine.last_run_at,
                last_status="running",
            )
            .with_for_update()
            .first()
        )
        if has_sources:
            from app.models.database.page_monitor import finalize_routine_sources

            run = run_query.one()
            finalize_routine_sources(session, routine, run, chat_id=chat_id)
            status, truncated_error = run.status, run.error
        if stored is not None:
            stored.last_status = status
            stored.last_error = truncated_error
            if (
                status == "paused"
                and stored.skill_id == routine.skill_id
                and stored.skill_revision == routine.skill_revision
                and stored.access == routine.access
            ):
                pause_for_review(stored, truncated_error or _SKILL_UNAVAILABLE)
        session.commit()
        # Publication can replace an apparent success with a cancellation or
        # failure. Report the durable outcome to the scheduler after commit.
        routine.last_status = status
        routine.last_error = truncated_error
        return True


def attach_interrupted_chat(routine: AgentRoutineModel, chat_id: int) -> bool:
    """Link a late partial conversation without republishing a terminal outcome."""
    from app.models.database.chat_session import ChatSession

    if routine.active_run_id is None:
        return False
    with SessionLocal() as session:
        owned = session.query(ChatSession).filter_by(
            chat_session_id=chat_id, user_id=routine.user_id
        )
        linked = (
            session.query(AgentRoutineRun)
            .filter_by(
                user_id=routine.user_id,
                routine_id=routine.routine_id,
                run_id=routine.active_run_id,
                chat_id=None,
            )
            .filter(AgentRoutineRun.status.in_(("cancelled", "timed_out")), owned.exists())
            .update({AgentRoutineRun.chat_id: chat_id}, synchronize_session=False)
        )
        session.commit()
        return linked == 1


def list_routine_runs(
    routine_id: int,
    user_id: int,
    *,
    limit: int = 20,
) -> list[AgentRoutineRunModel]:
    """List recorded runs for one workspace-owned routine, newest first."""
    bounded_limit = max(1, min(limit, 100))
    with SessionLocal() as session:
        runs = (
            session.query(AgentRoutineRun)
            .filter_by(routine_id=routine_id, user_id=user_id)
            .order_by(AgentRoutineRun.started_at.desc(), AgentRoutineRun.run_id.desc())
            .limit(bounded_limit)
            .all()
        )
        return [_to_run_model(run) for run in runs]
