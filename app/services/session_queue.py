"""Durable per-chat ordering, expiry and recovery for text-only background turns."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from fastapi import HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.models.database.chat_session import ChatSession, lock_chat_for_append
from app.models.database.database import SessionLocal
from app.models.database.geist_user import get_default_workspace, profile_scope
from app.models.database.session_control import QueuedTurn, SessionControl
from app.models.user_settings import AgentFactoryConfig
from app.services.run_inbox import utc
from app.services.session_context import control_for, owned_chat
from app.services.user_settings_service import UserSettingsService


logger = logging.getLogger(__name__)
ACTIVE = ("queued", "waiting", "running")
OPEN = (*ACTIVE, "review")
MAX_OCCURRENCES = 24


def now_utc() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


def destination(settings: Any) -> str:
    config = AgentFactoryConfig.from_user_settings(settings)
    route = [
        config.agent_type,
        config.model,
        config.endpoint,
        config.device_config.get("artifact_id"),
        settings.default_online_provider if config.agent_type == "online" else None,
    ]
    return hashlib.sha256(json.dumps(route).encode()).hexdigest()


def _session_items(db: Session, owner: int, chat_id: int):
    return db.query(QueuedTurn).filter_by(user_id=owner, chat_id=chat_id)


def _next_position(db: Session, owner: int, chat_id: int) -> int:
    maximum = (
        db.query(func.max(QueuedTurn.position)).filter_by(user_id=owner, chat_id=chat_id).scalar()
    )
    return (maximum or 0) + 1


def add_prompt(
    owner: int, chat_id: int, prompt: str, expires_in: int, interval_seconds: int | None
) -> str:
    settings = UserSettingsService.get_or_create_workspace_settings_by_id(owner)
    route = destination(settings)
    with SessionLocal() as db:
        chat = owned_chat(db, owner, chat_id, lock=True)
        if settings.default_agent_type == "online" and (
            chat.local_only_taint or settings.privacy_mode == "local_only"
        ):
            raise HTTPException(403, "Choose a local model for this conversation.")
        items = _session_items(db, owner, chat_id)
        if items.filter(QueuedTurn.status.in_(OPEN)).count() >= 20:
            raise HTTPException(409, "A conversation can have up to 20 outstanding prompts.")
        if (
            db.query(QueuedTurn)
            .filter(QueuedTurn.user_id == owner, QueuedTurn.status.in_(OPEN))
            .count()
            >= 100
        ):
            raise HTTPException(409, "This profile already has 100 outstanding prompts.")
        # Keep only recent receipts. Terminal transitions erase the prompt copy.
        for old in (
            items.filter(~QueuedTurn.status.in_(OPEN))
            .order_by(QueuedTurn.updated_at.desc())
            .offset(9)
        ):
            db.delete(old)
        now = now_utc()
        item_id = uuid4().hex
        db.add(
            QueuedTurn(
                item_id=item_id,
                user_id=owner,
                chat_id=chat_id,
                prompt=prompt,
                position=_next_position(db, owner, chat_id),
                status="queued",
                destination=route,
                created_at=now,
                updated_at=now,
                due_at=now,
                expires_at=now + timedelta(seconds=expires_in),
                interval_seconds=interval_seconds,
            )
        )
        db.commit()
        return item_id


def move_prompt(owner: int, chat_id: int, item_id: str, direction: str) -> None:
    with SessionLocal() as db:
        owned_chat(db, owner, chat_id, lock=True)
        rows = (
            _session_items(db, owner, chat_id)
            .filter_by(status="queued")
            .order_by(QueuedTurn.position)
            .all()
        )
        for index, row in enumerate(rows):
            if row.item_id == item_id:
                other = index + (1 if direction == "down" else -1)
                if 0 <= other < len(rows):
                    row.position, rows[other].position = rows[other].position, row.position
                    db.commit()
                    return
                break
        raise HTTPException(409, "The queue changed. Refresh it before reordering.")


def session_state(owner: int, chat_id: int, active: bool) -> dict[str, Any]:
    with SessionLocal() as db:
        if (
            not db.query(ChatSession.chat_session_id)
            .filter_by(user_id=owner, chat_session_id=chat_id)
            .first()
        ):
            raise HTTPException(404, "Chat unavailable.")
        policy = control_for(db, owner, chat_id)
        rows = _session_items(db, owner, chat_id).order_by(QueuedTurn.position)
        return {
            "branch": {
                "parent_id": policy.parent_id,
                "turn": policy.parent_turn,
                "mode": policy.branch_mode,
            }
            if policy.branch_mode
            else None,
            "context": {
                "budget": policy.budget,
                "keep_recent": policy.keep_recent,
                "excluded": policy.excluded,
            },
            "interrupted": {
                "run_id": policy.pending_run,
                "kind": policy.pending_kind,
            }
            if policy.pending_run and not active
            else None,
            "items": [
                {
                    "id": row.item_id,
                    "prompt": row.prompt,
                    "status": row.status,
                    "run_id": row.run_id,
                    "reason": row.reason,
                    "completed": row.completed,
                    "retries": row.retries,
                    "interval_seconds": row.interval_seconds,
                    "updated_at": utc(row.updated_at),
                    "due_at": utc(row.due_at),
                    "expires_at": utc(row.expires_at),
                }
                for row in rows
            ],
        }


@dataclass(frozen=True)
class Claim:
    item_id: str
    owner: int
    chat_id: int
    prompt: str
    destination: str
    expires_at: datetime

    def authorize(self) -> Any:
        if get_default_workspace().workspace_id != self.owner:
            raise ValueError("The profile changed.")
        with SessionLocal() as db:
            chat = owned_chat(db, self.owner, self.chat_id)
            current = (
                _session_items(db, self.owner, self.chat_id)
                .filter_by(item_id=self.item_id, status="running")
                .first()
            )
            if current is None or self.expires_at <= now_utc():
                raise ValueError("This prompt is no longer active.")
            settings = UserSettingsService.get_or_create_workspace_settings_by_id(self.owner)
            if destination(settings) != self.destination:
                raise ValueError("The destination changed.")
            if settings.default_agent_type == "online" and (
                chat.local_only_taint or settings.privacy_mode == "local_only"
            ):
                raise ValueError("This chat is local only.")
            return settings


def _ready(rows: list[QueuedTurn], now: datetime) -> QueuedTurn | None:
    # A lost connection blocks later work in this chat. A future repeat does
    # not reserve the chat during the interval between successful ticks.
    if any(row.status in {"review", "running"} for row in rows):
        return None
    for row in rows:
        if row.expires_at <= now:
            continue
        if row.due_at <= now:
            return row
        if row.status == "waiting" or not row.completed:
            break
    return None


def _expire(db: Session, now: datetime) -> None:
    db.query(QueuedTurn).filter(
        QueuedTurn.status.in_(("queued", "waiting")), QueuedTurn.expires_at <= now
    ).update({"status": "expired", "updated_at": now, "prompt": ""})


def _claim(is_active: Callable[[int, int], bool]) -> Claim | None:
    now = now_utc()
    with SessionLocal() as db:
        due = (
            db.query(QueuedTurn.user_id, QueuedTurn.chat_id)
            .filter(
                QueuedTurn.status.in_(("queued", "waiting")),
                (QueuedTurn.due_at <= now) | (QueuedTurn.expires_at <= now),
            )
            .group_by(QueuedTurn.user_id, QueuedTurn.chat_id)
            .order_by(func.min(QueuedTurn.due_at))
            .all()
        )
    for owner, chat_id in due:
        if is_active(owner, chat_id):
            continue
        with SessionLocal() as db:
            if not lock_chat_for_append(db, chat_id, workspace=owner):
                continue
            _expire(db, now)
            rows = (
                _session_items(db, owner, chat_id)
                .filter(QueuedTurn.status.in_(OPEN))
                .order_by(QueuedTurn.position)
                .with_for_update()
                .all()
            )
            item = _ready(rows, now)
            if item is None or control_for(db, owner, chat_id).pending_run:
                db.commit()
                continue
            item.status, item.reason, item.updated_at, item.run_id = "running", None, now, None
            claim = Claim(
                item.item_id, owner, chat_id, item.prompt, item.destination, item.expires_at
            )
            db.commit()
            return claim
    return None


def _finish(claim: Claim, outcome: str, run_id: str | None) -> None:
    with SessionLocal() as db:
        if not lock_chat_for_append(db, claim.chat_id, workspace=claim.owner):
            return
        item = (
            _session_items(db, claim.owner, claim.chat_id)
            .filter_by(item_id=claim.item_id, status="running")
            .with_for_update()
            .first()
        )
        if not item:
            return  # A concurrent stop wins, including future repeats.
        now = now_utc()
        item.updated_at, item.run_id = now, run_id
        if outcome in {"partial", "action", "interrupted", "changed"}:
            item.status, item.reason = "review", outcome
        elif now >= item.expires_at:
            item.status = "expired"
        elif outcome == "completed":
            item.completed += 1
            item.retries = 0
            next_due = now + timedelta(seconds=item.interval_seconds or 0)
            if (
                item.interval_seconds
                and item.completed < MAX_OCCURRENCES
                and next_due < item.expires_at
            ):
                item.position = _next_position(db, claim.owner, claim.chat_id)
                item.due_at = next_due
                item.status = "queued"
            else:
                item.status = "completed"
        elif outcome == "busy":
            item.status = "queued"
            item.due_at = now + timedelta(seconds=2)
        elif outcome == "offline":
            item.retries += 1
            delay = min(300, 5 * 2 ** min(6, item.retries - 1))
            item.due_at = min(now + timedelta(seconds=delay), item.expires_at)
            item.status = "waiting"
        else:
            item.status = "cancelled" if outcome == "cancelled" else "failed"
        if item.status not in OPEN:
            item.prompt = ""
        db.commit()


class SessionWorker:
    """One bounded background stream at a time, independent of interactive steering."""

    def __init__(
        self,
        dispatch: Callable[[Claim, threading.Event], Iterator[Any]],
        is_active: Callable[[int, int], bool],
    ) -> None:
        self.dispatch = dispatch
        self.is_active = is_active
        self._stop = threading.Event()
        self._paused = threading.Event()
        if os.getenv("GEIST_QUEUE_START_PAUSED") == "1":
            self._paused.set()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._active: dict[str, threading.Event] = {}

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self.recover()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="session-queue", daemon=True)
        self._thread.start()

    def recover(self) -> None:
        # Process death can separate the transcript commit from the receipt.
        # Unfinished claims always need review, even without a recorded run ID.
        with SessionLocal() as db:
            now = now_utc()
            _expire(db, now)
            db.query(QueuedTurn).filter_by(status="running").update(
                {
                    "status": "review",
                    "reason": "interrupted",
                    "updated_at": now,
                }
            )
            db.commit()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            try:
                if self.run_due_once():
                    continue
            except Exception:
                logger.exception("Session worker could not advance a queued turn.")
            self._wake.wait(3)

    def pause(self) -> None:
        self._paused.set()

    def resume(self) -> None:
        self._paused.clear()
        self._wake.set()

    def wake(self) -> None:
        self._wake.set()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        with self._lock:
            for event in self._active.values():
                event.set()
        if self._thread:
            self._thread.join(timeout=5)

    def status(self, owners: tuple[int, ...]) -> dict[str, int | bool]:
        return {
            **self.summary(owners),
            "paused": self._paused.is_set(),
            "available": bool(self._thread and self._thread.is_alive() and not self._stop.is_set()),
        }

    def summary(self, workspace_id: int | tuple[int, ...] | None = None) -> dict[str, int]:
        with SessionLocal() as db:
            rows = db.query(QueuedTurn.status, func.count()).filter(QueuedTurn.status.in_(OPEN))
            guards = db.query(SessionControl.user_id, SessionControl.chat_id).filter(
                SessionControl.pending_run.is_not(None)
            )
            if workspace_id is not None:
                owners = (workspace_id,) if isinstance(workspace_id, int) else workspace_id
                rows = rows.filter(QueuedTurn.user_id.in_(owners))
                guards = guards.filter(SessionControl.user_id.in_(owners))
            counts = dict.fromkeys(OPEN, 0)
            for status, count in rows.group_by(QueuedTurn.status):
                counts[status] = count
            counts["review"] += sum(not self.is_active(owner, chat_id) for owner, chat_id in guards)
            return counts

    def cancel_all(self, workspace_id: int | None = None) -> None:
        self.cancel(workspace_id)

    def cancel(
        self, owner: int | None, chat_id: int | None = None, item_id: str | None = None
    ) -> None:
        with SessionLocal() as db:
            if owner is not None and chat_id is not None:
                owned_chat(db, owner, chat_id, lock=True)
            rows = db.query(QueuedTurn).filter(QueuedTurn.status.in_(OPEN if item_id else ACTIVE))
            if owner is not None:
                rows = rows.filter_by(user_id=owner)
            if chat_id is not None:
                rows = rows.filter_by(chat_id=chat_id)
            if item_id is not None:
                rows = rows.filter_by(item_id=item_id)
            ids = [row.item_id for row in rows.with_entities(QueuedTurn.item_id)]
            if item_id and not ids:
                raise HTTPException(409, "This prompt is no longer active.")
            rows.update({"status": "cancelled", "updated_at": now_utc(), "prompt": ""})
            db.commit()
        with self._lock:
            for key in ids:
                event = self._active.get(key)
                if event:
                    event.set()
        self._wake.set()

    def run_due_once(self) -> bool:
        if self._paused.is_set() or self._stop.is_set():
            return False
        claim = _claim(self.is_active)
        if not claim:
            return False
        event = threading.Event()
        with self._lock:
            self._active[claim.item_id] = event
        timer = threading.Timer(max(0, (claim.expires_at - now_utc()).total_seconds()), event.set)
        timer.daemon = True
        timer.start()
        outcome, run_id, observed = "failed", None, None
        try:
            if self._stop.is_set() or self._paused.is_set():
                outcome = "busy"
                return False
            with profile_scope(claim.owner):
                claim.authorize()
                for item in self.dispatch(claim, event):
                    if item.event == "run_started":
                        run_id = item.payload.get("run_id")
                    elif item.event in {"tool_call", "artifact"}:
                        observed = "action"
                    elif item.event == "delta":
                        observed = observed or "partial"
                    elif item.event == "offline":
                        outcome = observed or "offline"
                    elif item.event == "cancelled":
                        outcome = observed or "cancelled"
                    elif item.event == "error":
                        code = item.payload.get("code")
                        outcome = observed or (
                            "busy"
                            if code in {"run_already_active", "run_capacity_reached"}
                            else "failed"
                        )
                    elif item.event == "final":
                        outcome = "completed"
                if observed and outcome != "completed":
                    outcome = observed
        except Exception:
            # Unknown exceptions may follow a committed reply. Do not auto-replay.
            outcome = observed or ("interrupted" if run_id else "changed")
        finally:
            timer.cancel()
            with self._lock:
                self._active.pop(claim.item_id, None)
            _finish(claim, outcome, run_id)
        return True
