"""Authenticated local events enqueue fixed, previously approved routine snapshots."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import threading
import time
from datetime import datetime, timedelta
from secrets import token_hex, token_urlsafe

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.database.agent_routine import (
    AgentRoutine,
    AgentRoutineModel,
    _lock_routine,
    _to_model,
    resolve_routine_skill,
    validate_routine_accounts,
)
from app.models.database.connections import EventSource, RoutineEvent
from app.models.database.database import SessionLocal
from app.services.connections.base import (
    ConnectionRequestError,
    forget_secret,
    new_secret,
    read_secret,
)
from app.services.routine_access import _EXECUTION_FIELDS


IDENTIFIER = r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$"
MAX_BYTES = 16_384
MAX_SKEW = 300
MAX_QUEUE_AGE = timedelta(minutes=15)
MAX_PENDING = 32
MAX_RECEIPTS = 10_000
MAX_SOURCES = 8


def _binding(routine: AgentRoutine) -> str:
    settings = {
        key: getattr(routine, key) for key in (*_EXECUTION_FIELDS, "name", "user_id", "routine_id")
    }
    if routine.access is not None:
        settings["access"] = routine.access.model_dump(mode="json")
    stable = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(stable.encode()).hexdigest()


def _enabled(source: EventSource, routine: AgentRoutine | None) -> bool:
    return bool(
        routine
        and routine.user_id == source.user_id
        and routine.routine_id == source.routine_id
        and routine.enabled
        and routine.approval_status == "approved"
        and source.binding == _binding(routine)
    )


def source_status(db: Session, owner: int) -> list[dict]:
    pairs = (
        db.query(EventSource, AgentRoutine)
        .join(AgentRoutine, AgentRoutine.routine_id == EventSource.routine_id)
        .filter(AgentRoutine.user_id == owner, EventSource.user_id == owner)
        .order_by(EventSource.sender, EventSource.source_id)
        .all()
    )
    return [
        {
            "id": source.source_id,
            "sender": source.sender,
            "type": source.event_type,
            "routine_id": routine.routine_id,
            "name": routine.name,
            "active": _enabled(source, routine),
        }
        for source, routine in pairs
    ]


def available_routines(db: Session, owner: int) -> list[dict]:
    rows = db.query(AgentRoutine).filter_by(user_id=owner, enabled=True, approval_status="approved")
    return [
        {
            "id": row.routine_id,
            "name": row.name,
            "binding": _binding(row),
            "prompt": row.prompt,
            "tools": row.allowed_tools,
            "max_turns": row.max_turns,
            "max_tools": row.max_tool_calls,
            "access": row.access.profile if row.access else "workspace",
            "recipients": row.access.recipients if row.access else None,
        }
        for row in rows.order_by(AgentRoutine.name, AgentRoutine.routine_id)
    ]


def create_source(owner: int, sender: str, event_type: str, routine_id: int, binding: str) -> dict:
    if not re.fullmatch(IDENTIFIER, sender) or not re.fullmatch(IDENTIFIER, event_type):
        raise ConnectionRequestError("Use short sender and event identifiers.", 422)
    with SessionLocal() as db:
        routine = _lock_routine(db, routine_id, user_id=owner)
        if not routine or not routine.enabled or _binding(routine) != binding:
            raise ConnectionRequestError("Review the current approved routine before connecting.")
        try:
            resolve_routine_skill(routine)
            validate_routine_accounts(db, routine)
        except ValueError:
            raise ConnectionRequestError(
                "Review this routine's skill and account grants."
            ) from None
        if db.query(EventSource).filter_by(user_id=owner).count() >= MAX_SOURCES:
            raise ConnectionRequestError("Revoke a source before adding another.")
        key, source_id = token_urlsafe(32), token_hex(16)
        with new_secret(key) as credential:
            db.add(
                EventSource(
                    user_id=owner,
                    source_id=source_id,
                    sender=sender,
                    event_type=event_type,
                    credential=credential,
                    routine_id=routine_id,
                    binding=binding,
                )
            )
            db.commit()
        return {"id": source_id, "secret": key}


def revoke_source(owner: int, source_id: str) -> None:
    with SessionLocal() as db:
        source = db.query(EventSource).filter_by(source_id=source_id, user_id=owner).first()
        if not source:
            raise ConnectionRequestError("Event source not found.", 404)
        reference = source.credential
        db.delete(source)
        db.commit()
    forget_secret(reference)


def _distinct_keys(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate field.")
    return fields


def _verify(source: EventSource, raw: bytes, stamp: str, signature: str, now: int) -> str:
    if not re.fullmatch(r"[0-9]{10}", stamp) or abs(int(stamp) - now) > MAX_SKEW:
        raise ConnectionRequestError("Invalid event.", 401)
    if not re.fullmatch(r"v1=[a-f0-9]{64}", signature):
        raise ConnectionRequestError("Invalid event.", 401)
    signed = f"v1.{source.source_id}.{stamp}.".encode("ascii") + raw
    expected = hmac.new(read_secret(source.credential).encode(), signed, "sha256").hexdigest()
    if not hmac.compare_digest(signature[3:], expected):
        raise ConnectionRequestError("Invalid event.", 401)
    try:
        body = json.loads(raw.decode("utf-8"), object_pairs_hook=_distinct_keys)
    except (ValueError, RecursionError):
        raise ConnectionRequestError("Invalid JSON.", 400) from None
    if (
        not isinstance(body, dict)
        or body.keys() - {"id", "sender", "type", "data"}
        or not isinstance(body.get("id"), str)
        or not re.fullmatch(IDENTIFIER, body["id"])
        or body.get("type") != source.event_type
        or body.get("sender") != source.sender
    ):
        raise ConnectionRequestError("Unexpected event.", 403)
    return str(body["id"])


def accept_event(
    owner: int,
    source_id: str,
    raw: bytes,
    stamp: str,
    signature: str,
    *,
    stopped: threading.Event | None = None,
) -> None:
    if not 0 < len(raw) <= MAX_BYTES:
        raise ConnectionRequestError("Invalid event size.", 413)
    with SessionLocal() as db:
        source = db.query(EventSource).filter_by(source_id=source_id, user_id=owner).first()
        if not source:
            raise ConnectionRequestError("Invalid event.", 401)
        routine_id, credential = source.routine_id, source.credential
    event_id = _verify(source, raw, stamp, signature, int(time.time()))
    # A credential unlock may outlive listener stop, expiry or revocation.
    # Reopen the source under the same lock order as an event claim.
    with SessionLocal() as db:
        routine = _lock_routine(db, routine_id, user_id=owner)
        current = (
            db.query(EventSource)
            .filter_by(source_id=source_id, user_id=owner, credential=credential)
            .with_for_update()
            .first()
        )
        if not current or not _enabled(current, routine):
            raise ConnectionRequestError("Review this routine and reconnect its event source.")
        receipts = db.query(RoutineEvent).filter_by(source_id=source_id)
        if receipts.filter_by(event_id=event_id).first():
            raise ConnectionRequestError("Already received.")
        now = datetime.utcnow()
        if (
            receipts.filter_by(status="queued").count() >= MAX_PENDING
            or receipts.filter(RoutineEvent.received_at > now - timedelta(minutes=1)).count() >= 8
        ):
            raise ConnectionRequestError("Event queue busy.", 429)
        if receipts.count() >= MAX_RECEIPTS:
            raise ConnectionRequestError("Rotate this source to continue.", 429)
        if stopped is not None and stopped.is_set():
            raise ConnectionRequestError("The event listener has stopped.", 503)
        if abs(int(stamp) - int(time.time())) > MAX_SKEW:
            raise ConnectionRequestError("Invalid event.", 401)
        db.add(
            RoutineEvent(
                receipt_id=token_hex(16),
                source_id=source_id,
                event_id=event_id,
                received_at=now,
                status="queued",
            )
        )
        try:
            db.commit()
        except IntegrityError:
            raise ConnectionRequestError("No new event.") from None


def due_events(db: Session, now: datetime, limit: int) -> list[AgentRoutineModel]:
    """Reopen the bound routine. Event data is never a prompt, tool grant or destination."""
    rows = (
        db.query(RoutineEvent, EventSource, AgentRoutine)
        .join(EventSource, EventSource.source_id == RoutineEvent.source_id)
        .join(AgentRoutine, AgentRoutine.routine_id == EventSource.routine_id)
        .filter(RoutineEvent.status == "queued")
        .order_by(RoutineEvent.received_at, RoutineEvent.receipt_id)
        .limit(limit)
        .all()
    )
    due = []
    for receipt, source, routine in rows:
        if not _enabled(source, routine) or now - receipt.received_at > MAX_QUEUE_AGE:
            db.query(RoutineEvent).filter_by(receipt_id=receipt.receipt_id, status="queued").update(
                {"status": "expired"}, synchronize_session=False
            )
            continue
        snapshot = _to_model(routine)
        snapshot.event_receipt = receipt.receipt_id
        due.append(snapshot)
    if len(due) < len(rows):
        db.commit()
    return due


def claim_event(
    db: Session, routine: AgentRoutine, receipt_id: str, now: datetime
) -> RoutineEvent | None:
    """Called under the routine write lock, in the same transaction as the run."""
    row = (
        db.query(RoutineEvent, EventSource)
        .join(EventSource, EventSource.source_id == RoutineEvent.source_id)
        .filter(RoutineEvent.receipt_id == receipt_id, RoutineEvent.status == "queued")
        .with_for_update()
        .first()
    )
    if not row or now - row[0].received_at > MAX_QUEUE_AGE or not _enabled(row[1], routine):
        return None
    occurrence: RoutineEvent = row[0]
    occurrence.status = "claimed"
    return occurrence


def event_active(db: Session, routine: AgentRoutine, receipt_id: str, run_id: int) -> bool:
    source = (
        db.query(EventSource)
        .join(RoutineEvent, RoutineEvent.source_id == EventSource.source_id)
        .filter(
            RoutineEvent.receipt_id == receipt_id,
            RoutineEvent.status == "claimed",
            RoutineEvent.run_id == run_id,
        )
        .first()
    )
    return bool(source and _enabled(source, routine))
