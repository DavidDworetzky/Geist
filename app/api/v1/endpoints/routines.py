"""API endpoints for scheduled agent routines."""

from __future__ import annotations

import datetime
import logging

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from app.api.utils import get_current_workspace
from app.models.database.agent_routine import (
    AgentRoutineRun,
    accept_suggestion,
    create_routine,
    delete_routine,
    dismiss_suggestion,
    get_routine,
    list_routine_runs,
    list_routines,
    preview_routine,
    schedule_routine_once,
    update_routine,
)
from app.models.database.database import SessionLocal
from app.models.database.geist_user import DEFAULT_WORKSPACE_KEY, get_default_workspace
from app.schemas.routine import (
    RoutineCreate,
    RoutinePreview,
    RoutineResponse,
    RoutineRunResponse,
    RoutineSchedule,
    RoutineUpdate,
    SchedulerHealth,
    SourceApprovals,
)
from app.security.operator import OperatorCapability, OperatorPrincipal, require_operator_capability
from app.services.run_inbox import RECONCILIATION_GRACE


logger = logging.getLogger(__name__)

router = APIRouter()
_require_execution = require_operator_capability(OperatorCapability.TOOLS_EXECUTE)
_OUTCOME_UNKNOWN_MESSAGE = (
    "No confirmed outcome within the execution budget. "
    "The server may have restarted; check the chat or logs before retrying."
)


def _owned_routine_or_404(routine_id: int, user_id: int):
    routine = get_routine(routine_id)
    if routine is None or routine.user_id != user_id:
        raise HTTPException(status_code=404, detail="Routine not found")
    return routine


def _local_scheduler_operator(operator: OperatorPrincipal = Depends(_require_execution)):
    if not operator.is_local_operator:
        raise HTTPException(status_code=403, detail="Scheduler controls require a local operator")
    return operator


def _device_scheduler_operator(operator: OperatorPrincipal = Depends(_local_scheduler_operator)):
    if get_default_workspace().workspace_key != DEFAULT_WORKSPACE_KEY:
        raise HTTPException(status_code=403, detail="Use Personal to manage the shared scheduler.")
    return operator


@router.get("/scheduler/health", response_model=SchedulerHealth)
def scheduler_health(request: Request, operator=Depends(_local_scheduler_operator)):
    return request.app.state.routine_scheduler.health(operator.workspace_id)


@router.post("/scheduler/pause", response_model=SchedulerHealth)
def pause_scheduler(request: Request, operator=Depends(_device_scheduler_operator)):
    scheduler = request.app.state.routine_scheduler
    scheduler.pause()
    return scheduler.health(operator.workspace_id)


@router.post("/scheduler/resume", response_model=SchedulerHealth)
def resume_scheduler(request: Request, operator=Depends(_device_scheduler_operator)):
    scheduler = request.app.state.routine_scheduler
    try:
        scheduler.resume()
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return scheduler.health(operator.workspace_id)


@router.post("/scheduler/drain", response_model=SchedulerHealth)
def drain_scheduler(
    request: Request,
    timeout_seconds: float = Query(default=5, ge=0, le=30, allow_inf_nan=False),
    operator=Depends(_device_scheduler_operator),
):
    scheduler = request.app.state.routine_scheduler
    scheduler.drain(timeout=timeout_seconds)
    return scheduler.health(operator.workspace_id)


@router.post("/scheduler/cancel", response_model=SchedulerHealth)
def cancel_active_run(
    request: Request,
    run_id: int = Query(ge=1),
    operator=Depends(_local_scheduler_operator),
):
    scheduler = request.app.state.routine_scheduler
    scheduler.cancel_active(run_id=run_id, owners=(operator.workspace_id,))
    return scheduler.health(operator.workspace_id)


@router.post("/preview", response_model=RoutinePreview, dependencies=[Depends(_require_execution)])
def preview_schedule(params: RoutineSchedule):
    try:
        return {"occurrences": preview_routine(params)}
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.get("/suggestions", response_model=list[RoutineResponse])
def pending_suggestions(current_workspace=Depends(get_current_workspace)):
    return list_routines(current_workspace.workspace_id, suggestions=True)


@router.post(
    "/suggestions", response_model=RoutineResponse, dependencies=[Depends(_require_execution)]
)
def suggest_routine(params: RoutineCreate, current_workspace=Depends(get_current_workspace)):
    try:
        return create_routine(
            user_id=current_workspace.workspace_id, suggestion=True, **params.model_dump()
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post(
    "/suggestions/{routine_id}/accept",
    response_model=RoutineResponse,
    dependencies=[Depends(_require_execution)],
)
def approve_suggestion(
    routine_id: int,
    approvals: SourceApprovals | None = None,
    current_workspace=Depends(get_current_workspace),
):
    try:
        routine = accept_suggestion(
            current_workspace.workspace_id,
            routine_id,
            **(approvals or SourceApprovals()).model_dump(),
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if routine is None:
        raise HTTPException(status_code=404, detail="Suggestion not found")
    return routine


@router.post("/suggestions/{routine_id}/dismiss", dependencies=[Depends(_require_execution)])
def reject_suggestion(routine_id: int, current_workspace=Depends(get_current_workspace)):
    if not dismiss_suggestion(current_workspace.workspace_id, routine_id):
        raise HTTPException(status_code=404, detail="Suggestion not found")
    return {"dismissed": routine_id}


def _overdue_claims(
    user_id: int,
    starts: dict[int, datetime.datetime],
    legacy_timeout: float,
    *,
    history: bool = False,
) -> set[int]:
    """Project interrupted runs without rewriting claims or waiting for an inbox read."""
    if not starts:
        return set()
    now = datetime.datetime.utcnow()
    cutoff = now - datetime.timedelta(seconds=legacy_timeout)
    overdue = {key for key, started in starts.items() if started < cutoff}
    # The scheduler's current timeout is only a fallback for pre-deadline rows.
    # Match the start as well as the routine ID so a later claim cannot replace it.
    key_column = AgentRoutineRun.run_id if history else AgentRoutineRun.routine_id
    with SessionLocal() as db:
        claims = db.query(
            key_column, AgentRoutineRun.started_at, AgentRoutineRun.deadline_at
        ).filter(
            AgentRoutineRun.user_id == user_id,
            key_column.in_(list(starts)),
            AgentRoutineRun.status == "running",
            AgentRoutineRun.deadline_at.is_not(None),
        )
        for key, started, deadline in claims:
            if starts[key] != started:
                continue
            if deadline < now - RECONCILIATION_GRACE:
                overdue.add(key)
            else:
                overdue.discard(key)
    return overdue


@router.get("/", response_model=list[RoutineResponse])
def get_routines(request: Request, current_workspace=Depends(get_current_workspace)):
    try:
        scheduler = request.app.state.routine_scheduler
        routines = list_routines(current_workspace.workspace_id)
        overdue = _overdue_claims(
            current_workspace.workspace_id,
            {
                item.routine_id: item.last_run_at
                for item in routines
                if item.last_status == "running" and item.last_run_at is not None
            },
            scheduler.run_timeout_seconds,
        )
        result = []
        for routine in routines:
            response = RoutineResponse.model_validate(routine)
            response.scheduler_blocked = scheduler.blocked
            if routine.routine_id in overdue:
                response.last_status = "outcome_unknown"
                response.last_error = _OUTCOME_UNKNOWN_MESSAGE
            result.append(response)
        return result
    except Exception as error:
        logger.error(f"Error listing routines: {error}")
        raise HTTPException(status_code=500, detail="Internal server error") from error


@router.post("/", response_model=RoutineResponse, dependencies=[Depends(_require_execution)])
def create_routine_endpoint(
    params: RoutineCreate, current_workspace=Depends(get_current_workspace)
):
    try:
        return create_routine(user_id=current_workspace.workspace_id, **params.model_dump())
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        logger.error(f"Error creating routine: {error}")
        raise HTTPException(status_code=500, detail="Internal server error") from error


@router.put(
    "/{routine_id}", response_model=RoutineResponse, dependencies=[Depends(_require_execution)]
)
def update_routine_endpoint(
    routine_id: int, params: RoutineUpdate, current_workspace=Depends(get_current_workspace)
):
    _owned_routine_or_404(routine_id, current_workspace.workspace_id)
    try:
        updated = update_routine(
            routine_id,
            params.model_dump(exclude_unset=True),
            user_id=current_workspace.workspace_id,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if updated is None:
        raise HTTPException(status_code=404, detail="Routine not found")
    return updated


@router.delete("/{routine_id}", dependencies=[Depends(_require_execution)])
def delete_routine_endpoint(routine_id: int, current_workspace=Depends(get_current_workspace)):
    _owned_routine_or_404(routine_id, current_workspace.workspace_id)
    try:
        if not delete_routine(routine_id, user_id=current_workspace.workspace_id):
            raise HTTPException(status_code=404, detail="Routine not found")
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return {"deleted": routine_id}


@router.post(
    "/{routine_id}/run_now",
    response_model=RoutineResponse,
    dependencies=[Depends(_require_execution)],
)
def run_routine_now(routine_id: int, current_workspace=Depends(get_current_workspace)):
    """Schedule the routine for the scheduler's next poll (within a minute)."""
    _owned_routine_or_404(routine_id, current_workspace.workspace_id)
    try:
        updated = schedule_routine_once(routine_id, user_id=current_workspace.workspace_id)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if updated is None:
        raise HTTPException(status_code=404, detail="Routine not found")
    return updated


@router.get("/{routine_id}/runs", response_model=list[RoutineRunResponse])
def get_routine_runs(
    routine_id: int,
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    current_workspace=Depends(get_current_workspace),
):
    """Return recorded runs for one workspace-owned routine, newest first."""
    _owned_routine_or_404(routine_id, current_workspace.workspace_id)
    try:
        scheduler = request.app.state.routine_scheduler
        runs = list_routine_runs(routine_id, current_workspace.workspace_id, limit=limit)
        overdue = _overdue_claims(
            current_workspace.workspace_id,
            {run.run_id: run.started_at for run in runs if run.status == "running"},
            scheduler.run_timeout_seconds,
            history=True,
        )
        result = []
        for run in runs:
            response = RoutineRunResponse.model_validate(run)
            if run.chat_id is not None:
                response.chat_url = f"/chat/{run.chat_id}"
            if run.run_id in overdue:
                response.status = "outcome_unknown"
                response.error = _OUTCOME_UNKNOWN_MESSAGE
            result.append(response)
        return result
    except Exception as error:
        logger.error(f"Error listing runs for routine {routine_id}: {error}")
        raise HTTPException(status_code=500, detail="Internal server error") from error
