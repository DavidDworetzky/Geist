"""Device-wide counts and fixed actions for the authenticated native supervisor."""

from __future__ import annotations

import asyncio
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict

from app.api.v1.endpoints.activity import (
    DeliveryAck,
    DeliveryRequest,
    Reference,
    acknowledge,
    claim_alerts,
    notification_access,
)
from app.models.database.agent_profile import profile_keys
from app.models.database.database import SessionLocal
from app.models.database.geist_user import DEFAULT_WORKSPACE_KEY, get_default_workspace
from app.models.database.run_activity import RoutineDelivery
from app.schemas.routine import SchedulerHealth
from app.security.operator import OperatorCapability, OperatorPrincipal, require_operator_capability
from app.services.execution.processes import process_manager


def _supervisor(
    request: Request,
    response: Response,
    principal: OperatorPrincipal = Depends(
        require_operator_capability(OperatorCapability.WORKSPACE_READ)
    ),
) -> dict[int, str]:
    if (
        principal.authentication_method != "wrapper-token"
        or not principal.is_loopback
        or principal.subject != "pitchblend-managed"
        or get_default_workspace().workspace_key != DEFAULT_WORKSPACE_KEY
        or request.headers.get("origin") is not None
        or request.headers.get("sec-fetch-site") is not None
        or request.headers.get("x-geist-profile") is not None
        or "__geist_profile" in request.query_params
    ):
        raise HTTPException(403, "The managed desktop is required.")
    response.headers["Cache-Control"] = "no-store"
    return profile_keys()


Profiles = Annotated[dict[int, str], Depends(_supervisor)]
router = APIRouter()
_write = [Depends(require_operator_capability(OperatorCapability.WORKSPACE_WRITE))]
_control = [*_write, Depends(require_operator_capability(OperatorCapability.TOOLS_MANAGE))]


def _receipt_owner(profiles: dict[int, str], reference: str) -> int:
    with SessionLocal() as db:
        owner = db.query(RoutineDelivery.user_id).filter_by(reference=reference).scalar()
    if owner not in profiles:
        raise HTTPException(404, "Result unavailable.")
    notification_access(reference, owner)
    return int(owner)


@router.get("/{reference}/access")
def access(reference: Reference, profiles: Profiles):
    return {"available": True, "profile": profiles[_receipt_owner(profiles, reference)]}


@router.post("/claim", dependencies=_write)
def claim(command: DeliveryRequest, profiles: Profiles):
    return claim_alerts(command, tuple(profiles))


@router.post("/{reference}/ack", dependencies=_write)
def ack(reference: Reference, command: DeliveryAck, profiles: Profiles):
    return acknowledge(reference, command, _receipt_owner(profiles, reference))


class WorkAction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    action: Literal[
        "pause_queue",
        "resume_queue",
        "cancel_queue",
        "stop_listeners",
        "disconnect_messaging",
        "stop_browsers",
        "wake",
    ]


def _health(request: Request, owners: tuple[int, ...]):
    state = request.app.state
    scheduler = SchedulerHealth.model_validate(state.routine_scheduler.health(owners))
    return {
        **scheduler.model_dump(mode="json"),
        "work": {
            "profiles": len(owners),
            "queue": state.session_worker.status(owners),
            "processes": process_manager.status(),
            "browsers": state.browser_sessions.status(),
            "connections": state.connections.counts(owners),
        },
    }


@router.get("/scheduler/health")
def health(request: Request, profiles: Profiles):
    return _health(request, tuple(profiles))


@router.post("/scheduler/{action}", dependencies=_control)
def scheduler_control(
    request: Request,
    profiles: Profiles,
    action: Literal["pause", "resume", "drain", "cancel"],
    run_id: int | None = Query(default=None, ge=1),
    timeout_seconds: float = Query(default=5, ge=0, le=5, allow_inf_nan=False),
):
    scheduler = request.app.state.routine_scheduler
    if action == "pause":
        scheduler.pause()
    elif action == "resume":
        try:
            scheduler.resume()
        except ValueError:
            raise HTTPException(409, "Wait for active work to finish.") from None
    elif action == "drain":
        # Stop new prompts immediately, even if a routine takes the full drain timeout.
        request.app.state.session_worker.pause()
        scheduler.drain(timeout=timeout_seconds)
    elif action == "cancel":
        if run_id is None:
            raise HTTPException(422, "A run identifier is required.")
        scheduler.cancel_active(run_id=run_id, owners=tuple(profiles))
    return _health(request, tuple(profiles))


@router.post("/control", dependencies=_control)
def control(request: Request, profiles: Profiles, command: WorkAction):
    state = request.app.state
    queue = state.session_worker
    if command.action == "pause_queue":
        queue.pause()
    elif command.action == "resume_queue":
        queue.resume()
    elif command.action == "wake":
        queue.wake()
        state.routine_scheduler.wake()
    elif command.action == "stop_browsers":
        if state.browser_sessions.stop_all():
            raise HTTPException(503, "Could not confirm that all managed browsers stopped.")
    else:
        for owner in profiles:
            if command.action == "cancel_queue":
                queue.cancel_all(owner)
            elif command.action == "stop_listeners":
                state.connections.stop_listener(owner)
            elif command.action == "disconnect_messaging":
                state.connections.disconnect(owner)
    return _health(request, tuple(profiles))


@router.post("/shutdown", dependencies=_control)
async def shutdown(request: Request, profiles: Profiles):
    """The host still closes stdin if any component cannot confirm a clean stop."""
    state = request.app.state
    state.routine_scheduler.pause()
    state.session_worker.pause()
    stops = [
        process_manager.shutdown,
        state.connections.shutdown,
        state.session_worker.stop,
        state.browser_sessions.shutdown,
    ]
    results = await asyncio.gather(
        *(asyncio.to_thread(stop) for stop in stops), return_exceptions=True
    )
    processes, _, _, browser_stops = results
    if (
        not isinstance(processes, dict)
        or type(browser_stops) is not int
        or any(isinstance(result, BaseException) for result in results)
    ):
        raise HTTPException(503, "Some owned work did not confirm shutdown.")
    return {"version": 1, "orphaned": processes["orphaned"] + browser_stops}
