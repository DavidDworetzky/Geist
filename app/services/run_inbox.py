"""Create local receipts only after an occurrence has a durable outcome."""

from datetime import UTC, datetime, timedelta

from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.database.agent_routine import AgentRoutine, AgentRoutineRun
from app.models.database.database import SessionLocal
from app.models.database.run_activity import RoutineDelivery


RECONCILIATION_GRACE = timedelta(seconds=30)


def utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _undelivered():
    return (
        select(AgentRoutineRun)
        .join(AgentRoutine, AgentRoutine.routine_id == AgentRoutineRun.routine_id)
        .where(
            AgentRoutine.user_id == AgentRoutineRun.user_id,
            AgentRoutineRun.finished_at.is_not(None),
            AgentRoutineRun.status != "running",
            ~select(RoutineDelivery.delivery_id)
            .where(RoutineDelivery.run_id == AgentRoutineRun.run_id)
            .exists(),
        )
    )


def _receipt(run: AgentRoutineRun) -> RoutineDelivery:
    informational = run.status == "skipped" or run.page_status in {"baseline", "unchanged"}
    return RoutineDelivery(
        user_id=run.user_id,
        run_id=run.run_id,
        kind="result" if informational or run.status == "succeeded" else "failure",
        notification="silent" if informational else "off",
        read_at=run.finished_at if informational else None,
        created_at=run.finished_at,
    )


def deliver_local(run_id: int) -> None:
    with SessionLocal() as db:
        run = db.scalar(_undelivered().where(AgentRoutineRun.run_id == run_id))
        if run is not None:
            db.add(_receipt(run))
            try:
                db.commit()
            except IntegrityError:
                db.rollback()
                if not db.query(RoutineDelivery).filter_by(run_id=run_id).first():
                    raise


def _recover_interrupted(db: Session, workspace_id: int) -> None:
    # A crashed process cannot report completion. Wait past the immutable
    # claim deadline and allow the supervisor time to commit its final outcome.
    now = datetime.utcnow()
    cutoff = now - RECONCILIATION_GRACE
    rows = db.scalars(
        select(AgentRoutineRun)
        .where(
            AgentRoutineRun.user_id == workspace_id,
            AgentRoutineRun.status == "running",
            AgentRoutineRun.finished_at.is_(None),
            or_(
                AgentRoutineRun.deadline_at < cutoff,
                AgentRoutineRun.deadline_at.is_(None)
                & (AgentRoutineRun.started_at < cutoff - timedelta(hours=1)),
            ),
        )
        .order_by(AgentRoutineRun.run_id)
        .limit(100)
    ).all()
    error = "No confirmed outcome. A previous action may have completed. Review before retrying."
    for row in rows:
        changed = (
            db.query(AgentRoutineRun)
            .filter_by(run_id=row.run_id, user_id=workspace_id, status="running", finished_at=None)
            .update({"status": "outcome_unknown", "error": error, "finished_at": now})
        )
        if changed:
            db.query(AgentRoutine).filter_by(
                user_id=workspace_id,
                routine_id=row.routine_id,
                last_run_at=row.started_at,
                last_status="running",
            ).update({"last_status": "outcome_unknown", "last_error": error})
    if rows:
        db.commit()


def reconcile_inbox(workspace_id: int) -> None:
    # Recover the narrow gap between finishing the run and saving its receipt.
    # Page in id order so old upgraded workspaces never force an unbounded load.
    with SessionLocal() as db:
        _recover_interrupted(db, workspace_id)
        pending = db.scalars(
            _undelivered()
            .where(AgentRoutineRun.user_id == workspace_id)
            .order_by(AgentRoutineRun.run_id.desc())
            .limit(100)
        ).all()
        if not pending:
            return
        run_ids = [item.run_id for item in pending]
        db.add_all([_receipt(item) for item in pending])
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            for run_id in run_ids:
                deliver_local(run_id)
