"""Workspace-local receipts, native notification acknowledgements and aggregate usage."""

from datetime import date, datetime, time, timedelta
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select

from app.api.utils import get_current_workspace
from app.models.database.agent_routine import AgentRoutine, AgentRoutineRun
from app.models.database.chat_session import ChatSession
from app.models.database.database import SessionLocal
from app.models.database.geist_user import WorkspaceModel
from app.models.database.run_activity import RoutineDelivery, RunUsage
from app.security.operator import OperatorCapability, OperatorPrincipal, require_operator_capability
from app.services.run_inbox import reconcile_inbox, utc


_read = require_operator_capability(OperatorCapability.WORKSPACE_READ)
_write = require_operator_capability(OperatorCapability.WORKSPACE_WRITE)
Reference = Annotated[str, Path(pattern="^[a-f0-9]{32}$")]
Kind = Literal["result", "failure"]
_EPOCH = datetime(1970, 1, 1)


def local_workspace(
    response: Response,
    workspace: WorkspaceModel = Depends(get_current_workspace),
    principal: OperatorPrincipal = Depends(_read),
) -> int:
    if not principal.is_local_operator:
        raise HTTPException(403, "Activity is available on the local device only.")
    response.headers["Cache-Control"] = "no-store"
    return workspace.workspace_id


Workspace = Annotated[int, Depends(local_workspace)]
router = APIRouter()
_writes = [Depends(_write)]


def _receipts(workspace: int):
    return (
        select(RoutineDelivery, AgentRoutineRun, AgentRoutine.name, ChatSession.chat_session_id)
        .join(AgentRoutineRun, AgentRoutineRun.run_id == RoutineDelivery.run_id)
        .join(AgentRoutine, AgentRoutine.routine_id == AgentRoutineRun.routine_id)
        .outerjoin(
            ChatSession,
            (ChatSession.chat_session_id == AgentRoutineRun.chat_id)
            & (ChatSession.user_id == workspace),
        )
        .where(
            RoutineDelivery.user_id == workspace,
            AgentRoutineRun.user_id == workspace,
            AgentRoutine.user_id == workspace,
        )
    )


def _item(row):
    delivery, run, name, chat_id = row
    return {
        "reference": delivery.reference,
        "kind": delivery.kind,
        "read": delivery.read_at is not None,
        "routine_id": run.routine_id,
        "name": name,
        "status": run.status,
        "page_status": run.page_status,
        "trigger": run.trigger_type,
        "scheduled_for": utc(run.scheduled_for),
        "finished_at": utc(run.finished_at),
        "chat_id": chat_id,
        "notification": delivery.notification,
        "attempt": delivery.attempt,
    }


@router.get("/inbox")
def inbox(
    workspace: Workspace,
    kind: Kind | None = None,
    include_checks: bool = True,
    before: int | None = Query(default=None, gt=0, le=2**63 - 1),
    limit: int = Query(default=30, ge=1, le=100),
):
    reconcile_inbox(workspace)
    with SessionLocal() as db:
        query = _receipts(workspace)
        if not include_checks:
            query = query.where(RoutineDelivery.notification != "silent")
        if kind:
            query = query.where(RoutineDelivery.kind == kind)
        if before:
            query = query.where(RoutineDelivery.run_id < before)
        rows = db.execute(query.order_by(RoutineDelivery.run_id.desc()).limit(limit + 1)).all()
        return {
            "items": [_item(row) for row in rows[:limit]],
            "next": rows[limit - 1][0].run_id if len(rows) > limit else None,
        }


@router.get("/inbox/{reference}")
def result(reference: Reference, workspace: Workspace):
    with SessionLocal() as db:
        row = db.execute(
            _receipts(workspace).where(RoutineDelivery.reference == reference)
        ).one_or_none()
        if row is None:
            raise HTTPException(404, "Result unavailable.")
        item = _item(row)
        run = row[1]
        item["error"] = run.error
        item["output"] = None
        if item["chat_id"] is not None and run.status == "succeeded":
            from app.models.database.page_monitor import routine_output

            text = routine_output(db, run)
            if text:
                item["output"] = text[:6000]
        return item


@router.post("/inbox/{reference}/read", dependencies=_writes)
def mark_read(reference: Reference, workspace: Workspace):
    with SessionLocal() as db:
        changed = (
            db.query(RoutineDelivery)
            .filter_by(reference=reference, user_id=workspace)
            .update({"read_at": datetime.utcnow()})
        )
        if not changed:
            raise HTTPException(404, "Result unavailable.")
        db.commit()
        return {"read": True}


class ReceiptAttempt(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    attempt: int = Field(ge=1, le=2**31 - 1)


@router.post("/inbox/{reference}/retry", dependencies=_writes)
def retry(reference: Reference, command: ReceiptAttempt, workspace: Workspace):
    with SessionLocal() as db:
        changed = (
            db.query(RoutineDelivery)
            .filter_by(reference=reference, user_id=workspace, attempt=command.attempt)
            .filter(RoutineDelivery.notification.in_(("failed", "uncertain")))
            .update({"notification": "queued"})
        )
        if not changed:
            raise HTTPException(409, "This attempt can no longer be retried.")
        db.commit()
        return {"notification": "queued"}


@router.get("/notifications/head")
def head(workspace: Workspace):
    # Use completion time, including receipts reconciled *after* the user opts in.
    # Otherwise an upgrade with a large backlog would alert for older results.
    return {"cursor": (datetime.utcnow() - _EPOCH) // timedelta(microseconds=1)}


@router.get("/notifications/{reference}/access")
def notification_access(reference: Reference, workspace: Workspace):
    with SessionLocal() as db:
        allowed = _receipts(workspace).where(RoutineDelivery.reference == reference)
        if not db.scalar(allowed.exists().select()):
            raise HTTPException(404, "Result unavailable.")
        return {"available": True}


class DeliveryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    after: int = Field(ge=0, le=2**53 - 1)
    kind: Kind
    limit: int = Field(default=5, ge=1, le=5)


@router.post("/notifications/claim", dependencies=_writes)
def claim(command: DeliveryRequest, workspace: Workspace):
    """Only an opaque, single-attempt receipt crosses into the notification host."""
    return claim_alerts(command, (workspace,))


def claim_alerts(command: DeliveryRequest, owners: tuple[int, ...]):
    for owner in owners:
        reconcile_inbox(owner)
    with SessionLocal() as db:
        pending = (RoutineDelivery.notification == "queued") | (
            (RoutineDelivery.notification == "off")
            & (RoutineDelivery.created_at > _EPOCH + timedelta(microseconds=command.after))
        )
        rows = db.execute(
            select(
                RoutineDelivery.delivery_id, RoutineDelivery.reference,
                RoutineDelivery.attempt, RoutineDelivery.user_id,
            )
            .where(
                RoutineDelivery.user_id.in_(owners), RoutineDelivery.kind == command.kind, pending
            )
            .order_by(RoutineDelivery.delivery_id)
            .limit(command.limit)
        ).all()
        items = []
        for key, reference, attempt, workspace in rows:
            changed = (
                db.query(RoutineDelivery)
                .filter_by(user_id=workspace, delivery_id=key, reference=reference, attempt=attempt)
                .filter(pending)
                .update(
                    {"notification": "uncertain", "attempt": attempt + 1}, synchronize_session=False
                )
            )
            if changed:
                items.append({"reference": reference, "attempt": attempt + 1})
        # A host crash after this commit leaves a reviewable attempt, never an automatic resend.
        db.commit()
        return {"items": items}


class DeliveryAck(ReceiptAttempt):
    outcome: Literal["sent", "failed"]


@router.post("/notifications/{reference}/ack", dependencies=_writes)
def acknowledge(reference: Reference, command: DeliveryAck, workspace: Workspace):
    with SessionLocal() as db:
        changed = (
            db.query(RoutineDelivery)
            .filter_by(
                user_id=workspace,
                reference=reference,
                attempt=command.attempt,
                notification="uncertain",
            )
            .update({"notification": command.outcome})
        )
        if not changed:
            raise HTTPException(409, "This notification attempt is no longer current.")
        db.commit()
        return {"notification": command.outcome}


_COUNTED = ("input_tokens", "output_tokens", "cost_microusd")
_MEASURES = ("duration_ms", "turns", "tools", *_COUNTED)


@router.get("/usage")
def usage(
    workspace: Workspace,
    start: date | None = None,
    end: date | None = None,
    routine_id: int | None = Query(default=None, gt=0, le=2**31 - 1),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=2**31 - 1),
):
    end = end or datetime.utcnow().date()
    if end.year < 2 or end.year > 9998:
        raise HTTPException(422, "Choose a valid end date.")
    start = start or (end - timedelta(days=29))
    if end < start or (end - start).days >= 366:
        raise HTTPException(422, "Choose a range of 1 to 366 UTC days.")
    conditions = [
        RunUsage.user_id == workspace,
        RunUsage.started_at >= datetime.combine(start, time.min),
        RunUsage.started_at < datetime.combine(end + timedelta(days=1), time.min),
    ]
    if routine_id:
        conditions.append(RunUsage.routine_id == routine_id)
    day = func.date(RunUsage.started_at)
    groups = (
        select(
            day.label("day"),
            RunUsage.routine_id,
            func.count().label("runs"),
            *(func.sum(getattr(RunUsage, k)).label(k) for k in _MEASURES),
            *(func.count(getattr(RunUsage, k)).label(k + "_known") for k in _COUNTED),
        )
        .where(*conditions)
        .group_by(day, RunUsage.routine_id)
        .order_by(day.desc(), RunUsage.routine_id)
    )
    records = (
        select(RunUsage)
        .where(*conditions)
        .order_by(RunUsage.started_at.desc(), RunUsage.run_id)
        .offset(offset)
        .limit(limit + 1)
    )
    with SessionLocal() as db:
        totals = [dict(row) for row in db.execute(groups).mappings()]
        for group in totals:
            for key in _COUNTED:
                if group.pop(key + "_known") != group["runs"]:
                    group[key] = None
        rows = db.scalars(records).all()
        return {
            "start": start,
            "end": end,
            "groups": totals,
            "next": offset + limit if len(rows) > limit else None,
            "runs": [
                {
                    **{
                        key: getattr(row, key)
                        for key in (
                            "run_id",
                            "routine_id",
                            "occurrence_id",
                            "model",
                            "outcome",
                            "stop_reason",
                            *_MEASURES,
                        )
                    },
                    "started_at": utc(row.started_at),
                }
                for row in rows[:limit]
            ],
        }
