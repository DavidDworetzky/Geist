"""AgentRoutine database models: user-defined recurring agent prompts and run history."""

from __future__ import annotations

import datetime
from dataclasses import dataclass

from sqlalchemy import (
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

from app.models.database.database import Base, SessionLocal
from app.services.cron_schedule import next_fire_after, parse_cron, validate_timezone


_VALID_AGENT_TYPES = frozenset({"local", "online"})
_NON_NULLABLE_UPDATE_FIELDS = frozenset({"name", "prompt", "interval_minutes", "enabled", "timezone"})
_NULLABLE_UPDATE_FIELDS = frozenset({"cron_expression", "agent_type", "model"})
_ALLOWED_UPDATE_FIELDS = _NON_NULLABLE_UPDATE_FIELDS | _NULLABLE_UPDATE_FIELDS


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
    finished_at = Column(DateTime, nullable=True)
    status = Column(String(32), nullable=False, default="running", server_default="running")
    error = Column(String(500), nullable=True)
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
    )


def _normalize_cron_expression(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    return parse_cron(stripped).expression


def _normalize_timezone(value: str | None) -> str:
    normalized = (value or "").strip()
    validate_timezone(normalized)
    return normalized


def _normalize_agent_type(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if not normalized:
        return None
    if normalized not in _VALID_AGENT_TYPES:
        raise ValueError("agent_type must be 'local' or 'online'")
    return normalized


def _normalize_model(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip()
    if not normalized:
        return None
    if len(normalized) > 255:
        raise ValueError("model must be at most 255 characters")
    return normalized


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
        (getattr(settings, "default_agent_type", None) or "local") if settings is not None else "local"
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
    routine_id: int,
    candidate: datetime.datetime,
) -> datetime.datetime:
    """Return a distinct non-zero-microsecond timestamp so manual runs never collide."""
    scheduled_for = candidate
    if scheduled_for.microsecond == 0:
        scheduled_for += datetime.timedelta(microseconds=1)
    latest_run = (
        session.query(AgentRoutineRun.scheduled_for)
        .filter_by(routine_id=routine_id)
        .order_by(AgentRoutineRun.scheduled_for.desc())
        .first()
    )
    if latest_run is not None and latest_run[0] is not None and scheduled_for <= latest_run[0]:
        scheduled_for = latest_run[0] + datetime.timedelta(microseconds=1)
        if scheduled_for.microsecond == 0:
            scheduled_for += datetime.timedelta(microseconds=1)
    return scheduled_for


def _compute_next_run_at(
    now: datetime.datetime,
    *,
    interval_minutes: int,
    cron_expression: str | None,
    timezone: str,
) -> datetime.datetime:
    if cron_expression:
        return next_fire_after(cron_expression, now, timezone)
    return now + datetime.timedelta(minutes=interval_minutes)


def _truncate_error(error: str | None) -> str | None:
    if error is None:
        return None
    return error[:500]


def create_routine(
    user_id: int,
    name: str,
    prompt: str,
    interval_minutes: int = 60,
    enabled: bool = True,
    *,
    cron_expression: str | None = None,
    timezone: str = "UTC",
    agent_type: str | None = None,
    model: str | None = None,
    now: datetime.datetime | None = None,
) -> AgentRoutineModel:
    """Create a routine using either an interval or a five-field cron expression."""
    normalized_cron = _normalize_cron_expression(cron_expression)
    normalized_tz = _normalize_timezone(timezone)
    normalized_agent_type = _normalize_agent_type(agent_type)
    normalized_model = _normalize_model(model)
    _validate_model_selection(user_id, normalized_agent_type, normalized_model)
    current_time = now or datetime.datetime.utcnow()
    # Validate cron feasibility via next_fire_after even when the routine starts disabled.
    computed_next_run_at = (
        _compute_next_run_at(
            current_time,
            interval_minutes=interval_minutes,
            cron_expression=normalized_cron,
            timezone=normalized_tz,
        )
        if (enabled or normalized_cron is not None)
        else None
    )
    next_run_at = computed_next_run_at if enabled else None
    with SessionLocal() as session:
        routine = AgentRoutine(
            user_id=user_id,
            name=name,
            prompt=prompt,
            interval_minutes=interval_minutes,
            cron_expression=normalized_cron,
            timezone=normalized_tz,
            agent_type=normalized_agent_type,
            model=normalized_model,
            enabled=enabled,
            # First run happens on the next scheduled occurrence, not immediately:
            # creating a routine should not instantly fire an unattended run.
            next_run_at=next_run_at,
        )
        session.add(routine)
        session.commit()
        session.refresh(routine)
        return _to_model(routine)


def list_routines(user_id: int) -> list[AgentRoutineModel]:
    """List all routines owned by the given workspace."""
    with SessionLocal() as session:
        routines = (
            session.query(AgentRoutine)
            .filter_by(user_id=user_id)
            .order_by(AgentRoutine.routine_id)
            .all()
        )
        return [_to_model(routine) for routine in routines]


def get_routine(routine_id: int) -> AgentRoutineModel | None:
    """Return one routine by ID, or None when absent."""
    with SessionLocal() as session:
        routine = session.query(AgentRoutine).filter_by(routine_id=routine_id).first()
        return _to_model(routine) if routine else None


def update_routine(routine_id: int, updates: dict) -> AgentRoutineModel | None:
    """Update validated fields on a routine and recompute next_run_at when timing changes."""
    if set(updates) - _ALLOWED_UPDATE_FIELDS:
        raise ValueError("Invalid routine update fields")
    if any(
        field in _NON_NULLABLE_UPDATE_FIELDS and value is None for field, value in updates.items()
    ):
        raise ValueError("Invalid routine update fields")

    normalized_updates = dict(updates)
    if "cron_expression" in normalized_updates:
        normalized_updates["cron_expression"] = _normalize_cron_expression(
            normalized_updates["cron_expression"]
        )
    if "timezone" in normalized_updates:
        normalized_updates["timezone"] = _normalize_timezone(normalized_updates["timezone"])
    if "agent_type" in normalized_updates:
        normalized_updates["agent_type"] = _normalize_agent_type(normalized_updates["agent_type"])
    if "model" in normalized_updates:
        normalized_updates["model"] = _normalize_model(normalized_updates["model"])

    with SessionLocal() as session:
        routine = session.query(AgentRoutine).filter_by(routine_id=routine_id).first()
        if not routine:
            return None
        previous_interval = routine.interval_minutes
        previous_cron = routine.cron_expression
        previous_timezone = routine.timezone or "UTC"
        previous_enabled = routine.enabled
        for field, value in normalized_updates.items():
            setattr(routine, field, value)
        _validate_model_selection(routine.user_id, routine.agent_type, routine.model)
        now = datetime.datetime.utcnow()
        timing_changed = (
            routine.interval_minutes != previous_interval
            or routine.cron_expression != previous_cron
            or (routine.timezone or "UTC") != previous_timezone
        )
        re_enabled = routine.enabled and not previous_enabled
        if routine.cron_expression is not None and (
            timing_changed
            or "cron_expression" in normalized_updates
            or "timezone" in normalized_updates
        ):
            next_fire_after(routine.cron_expression, now, routine.timezone or "UTC")
        if normalized_updates.get("enabled") is False:
            routine.next_run_at = None
            routine.run_once_requested = False
        elif (
            routine.enabled
            and not routine.run_once_requested
            and (timing_changed or re_enabled or routine.next_run_at is None)
        ):
            routine.next_run_at = _compute_next_run_at(
                now,
                interval_minutes=routine.interval_minutes,
                cron_expression=routine.cron_expression,
                timezone=routine.timezone or "UTC",
            )
        routine.update_date = now
        session.commit()
        session.refresh(routine)
        return _to_model(routine)


def delete_routine(routine_id: int) -> bool:
    """Delete a routine and its recorded run history."""
    with SessionLocal() as session:
        routine = session.query(AgentRoutine).filter_by(routine_id=routine_id).first()
        if not routine:
            return False
        session.query(AgentRoutineRun).filter_by(routine_id=routine_id).delete(
            synchronize_session=False
        )
        session.delete(routine)
        session.commit()
        return True


def schedule_routine_once(routine_id: int) -> AgentRoutineModel | None:
    """Mark a routine due immediately for one manual run without changing enabled state."""
    with SessionLocal() as session:
        routine = session.query(AgentRoutine).filter_by(routine_id=routine_id).first()
        if routine is None:
            return None
        routine.next_run_at = _distinct_manual_scheduled_for(
            session, routine_id, datetime.datetime.utcnow()
        )
        routine.run_once_requested = True
        session.commit()
        session.refresh(routine)
        return _to_model(routine)


def get_due_routines(
    now: datetime.datetime | None = None, *, limit: int = 8
) -> list[AgentRoutineModel]:
    """Return routines whose next_run_at is due for execution."""
    now = now or datetime.datetime.utcnow()
    with SessionLocal() as session:
        routines = (
            session.query(AgentRoutine)
            .filter(or_(AgentRoutine.enabled.is_(True), AgentRoutine.run_once_requested.is_(True)))
            .filter(AgentRoutine.next_run_at.isnot(None))
            .filter(AgentRoutine.next_run_at <= now)
            .order_by(AgentRoutine.next_run_at)
            .limit(max(1, min(limit, 64)))
            .all()
        )
        return [_to_model(routine) for routine in routines]


def claim_routine_run(
    routine: AgentRoutineModel,
    now: datetime.datetime | None = None,
) -> bool:
    """Atomically claim one due occurrence, record a run row, and schedule its next run.

    The due timestamp, schedule fields, and model fields are part of the
    compare-and-swap so another scheduler process or a concurrent user edit
    wins cleanly instead of launching a duplicate or stale occurrence.
    """
    if routine.next_run_at is None or not (routine.enabled or routine.run_once_requested):
        return False
    now = now or datetime.datetime.utcnow()
    scheduled_for = routine.next_run_at
    trigger_type = "manual" if routine.run_once_requested else "schedule"
    next_run_at = (
        _compute_next_run_at(
            now,
            interval_minutes=routine.interval_minutes,
            cron_expression=routine.cron_expression,
            timezone=routine.timezone or "UTC",
        )
        if routine.enabled
        else None
    )
    with SessionLocal() as session:
        claimed = (
            session.query(AgentRoutine)
            .filter(AgentRoutine.routine_id == routine.routine_id)
            .filter(AgentRoutine.enabled == routine.enabled)
            .filter(AgentRoutine.run_once_requested == routine.run_once_requested)
            .filter(AgentRoutine.user_id == routine.user_id)
            .filter(AgentRoutine.prompt == routine.prompt)
            .filter(AgentRoutine.name == routine.name)
            .filter(AgentRoutine.next_run_at == routine.next_run_at)
            .filter(AgentRoutine.next_run_at <= now)
            .filter(AgentRoutine.interval_minutes == routine.interval_minutes)
            .filter(AgentRoutine.cron_expression == routine.cron_expression)
            .filter(AgentRoutine.timezone == (routine.timezone or "UTC"))
            .filter(AgentRoutine.agent_type == routine.agent_type)
            .filter(AgentRoutine.model == routine.model)
            .update(
                {
                    AgentRoutine.last_run_at: now,
                    AgentRoutine.last_status: "running",
                    AgentRoutine.last_error: None,
                    AgentRoutine.run_once_requested: False,
                    AgentRoutine.next_run_at: next_run_at,
                },
                synchronize_session=False,
            )
        )
        if claimed != 1:
            session.rollback()
            return False

        run_scheduled_for = scheduled_for
        if trigger_type == "manual":
            existing_collision = (
                session.query(AgentRoutineRun.run_id)
                .filter_by(routine_id=routine.routine_id, scheduled_for=run_scheduled_for)
                .first()
            )
            if existing_collision is not None or run_scheduled_for.microsecond == 0:
                run_scheduled_for = _distinct_manual_scheduled_for(
                    session, routine.routine_id, run_scheduled_for
                )

        run_row = AgentRoutineRun(
            routine_id=routine.routine_id,
            user_id=routine.user_id,
            trigger_type=trigger_type,
            scheduled_for=run_scheduled_for,
            started_at=now,
            status="running",
        )
        session.add(run_row)
        try:
            session.flush()
            session.commit()
        except IntegrityError:
            session.rollback()
            return False

        routine.last_run_at = now
        routine.active_run_id = run_row.run_id
        return True


def finish_routine_run(
    routine: AgentRoutineModel,
    status: str,
    error: str | None = None,
    *,
    chat_id: int | None = None,
) -> None:
    """Record the terminal status for the claimed occurrence on both routine and run history."""
    if routine.last_run_at is None and routine.active_run_id is None:
        return
    truncated_error = _truncate_error(error)
    finished_at = datetime.datetime.utcnow()
    with SessionLocal() as session:
        if routine.last_run_at is not None:
            session.query(AgentRoutine).filter_by(
                routine_id=routine.routine_id,
                user_id=routine.user_id,
                last_run_at=routine.last_run_at,
                last_status="running",
            ).update(
                {
                    AgentRoutine.last_status: status,
                    AgentRoutine.last_error: truncated_error,
                },
                synchronize_session=False,
            )

        run_updates: dict = {
            AgentRoutineRun.status: status,
            AgentRoutineRun.error: truncated_error,
            AgentRoutineRun.finished_at: finished_at,
        }
        if chat_id is not None:
            run_updates[AgentRoutineRun.chat_id] = chat_id

        run_query = session.query(AgentRoutineRun).filter_by(
            routine_id=routine.routine_id,
            user_id=routine.user_id,
            status="running",
        )
        if routine.active_run_id is not None:
            run_query = run_query.filter_by(run_id=routine.active_run_id)
        elif routine.last_run_at is not None:
            run_query = run_query.filter_by(started_at=routine.last_run_at)
        run_query.update(run_updates, synchronize_session=False)
        session.commit()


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
