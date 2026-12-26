"""Recheck the exact policy accepted for a claimed occurrence before each effect."""

from app.models.database.agent_routine import (
    AgentRoutine,
    AgentRoutineModel,
    AgentRoutineRun,
    resolve_routine_skill,
    validate_routine_accounts,
)
from app.models.database.database import SessionLocal


_EXECUTION_FIELDS = (
    "prompt",
    "agent_type",
    "model",
    "allowed_tools",
    "access",
    "max_turns",
    "max_tool_calls",
    "timeout_seconds",
    "page_url",
    "source_revision",
    "predecessor_routine_id",
    "skill_id",
    "skill_revision",
)


class RoutineExecutionError(RuntimeError):
    """Raised when a routine run fails after optionally persisting a chat session."""

    def __init__(self, message: str, *, chat_id: int | None = None) -> None:
        super().__init__(message)
        self.chat_id = chat_id


class RoutineSkillRevokedError(RoutineExecutionError):
    """The claimed skill became unavailable during execution."""


class RoutineAccountRevokedError(RoutineExecutionError):
    """An approved account changed between claim and dispatch."""


def check_routine_access(routine: AgentRoutineModel) -> None:
    if routine.approval_status != "approved":
        raise RoutineExecutionError("Review and approve this suggestion before running it.")
    if routine.active_run_id is not None:
        with SessionLocal() as session:
            active = (
                session.query(AgentRoutineRun.run_id)
                .filter_by(
                    run_id=routine.active_run_id,
                    user_id=routine.user_id,
                    routine_id=routine.routine_id,
                    status="running",
                )
                .first()
            )
            stored = (
                session.query(AgentRoutine)
                .filter_by(
                    routine_id=routine.routine_id,
                    user_id=routine.user_id,
                    approval_status="approved",
                    last_run_at=routine.last_run_at,
                )
                .one_or_none()
            )
            if (
                active is None
                or stored is None
                or any(getattr(stored, key) != getattr(routine, key) for key in _EXECUTION_FIELDS)
            ):
                raise RoutineExecutionError(
                    "This run was stopped or its approved settings changed."
                )
            if routine.event_receipt is not None:
                from app.services.connections.events import event_active

                if not event_active(session, stored, routine.event_receipt, routine.active_run_id):
                    raise RoutineExecutionError("The event source was revoked or changed.")
            # A disable/re-enable cycle can restore the skill before the next
            # effect. Only a fresh claim may restore the running marker.
            if routine.skill_id and stored.last_status != "running":
                raise RoutineSkillRevokedError("The approved skill was revoked during this run.")
            try:
                validate_routine_accounts(session, stored)
            except ValueError as exc:
                raise RoutineAccountRevokedError(str(exc)) from exc
    if routine.skill_id:
        try:
            resolve_routine_skill(routine)
        except ValueError as exc:
            raise RoutineSkillRevokedError("The approved skill is no longer available.") from exc
