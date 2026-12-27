"""One opt-in private thread. Only previously delivered channel turns enter local context."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta

from sqlalchemy.orm import Session

from agents.agent_type import AgentType
from agents.models.tool_calling import ChatMessage, ModelRequestConfig
from app.models.database.chat_session import ChatSession, update_chat_history
from app.models.database.connections import ChannelPair, ChannelReceipt
from app.models.database.database import SessionLocal
from app.services import media
from app.services.connections.base import ConnectionRequestError, read_secret
from app.services.connections.channel import Message
from app.services.connections.messaging import (
    Messaging,
    _pair,
    _read_batch,
    destination,
    fingerprint,
    reserve,
    sent,
)
from app.services.run_usage import RunMeter, save_usage
from app.services.session_context import _size, control_for


_RETRY_CAP_SECONDS = 60
_RATE_WINDOW_SECONDS = 60


class _RetryPollError(ConnectionRequestError):
    """Only repeat a poll. A committed receipt still forbids repeating inference or delivery."""


@contextmanager
def _retryable_read() -> Iterator[None]:
    # Unavailable credentials, transport failures and rate limits can defer a batch.
    # Never apply this rule to a send, which may already have succeeded.
    try:
        yield
    except ConnectionRequestError as error:
        if error.status not in (429, 503):
            raise
        raise _RetryPollError(str(error), error.status) from None


def _context(db: Session, pair: ChannelPair, *, appended: str | None = None) -> list[ChatMessage]:
    if not pair.chat_id:
        return []
    chat = (
        db.query(ChatSession)
        .filter_by(
            chat_session_id=pair.chat_id,
            user_id=pair.user_id,
            memory_enabled=False,
            memory_mode="public",
            folder_id=None,
            local_only_taint=False,
        )
        .first()
    )
    if not chat:
        raise ConnectionRequestError("The paired thread changed. Disconnect and pair again.")
    policy = control_for(db, pair.user_id, pair.chat_id)
    if policy.pending_run:
        raise ConnectionRequestError(
            "Review the interrupted turn in Session tools before replying."
        )
    entries = json.loads(chat.chat_history or "[]")
    excluded = set(policy.excluded)
    if any(index < 1 or index > len(entries) for index in excluded):
        raise ConnectionRequestError("The thread changed. Review its excluded turns.")
    # Count exclusions against the full 1-based transcript, before dropping
    # local turns. Never import summaries, goals or local decisions here.
    visible = [entry for i, entry in enumerate(entries, 1) if i not in excluded]
    if appended is not None:
        if not visible or visible[-1].get("run_id") != appended:
            raise ConnectionRequestError("The paired thread changed before delivery.")
        visible.pop()
    # A user can also write to a chat locally. Do not disclose those extra
    # turns, edited messages or unanswered questions to a remote participant.
    receipts = (
        db.query(ChannelReceipt)
        .filter_by(pair_id=pair.pair_id, user_id=pair.user_id, direction="in", status="sent")
        .order_by(ChannelReceipt.created_at.desc())
        .limit(8)
    )
    verified = {row.receipt_id: row.turn_hash for row in receipts}
    result: list[ChatMessage] = []
    remaining = 8192
    if policy.budget is not None:
        if not policy.keep_recent:
            raise ConnectionRequestError("Review the thread's history budget in Session tools.")
        remaining = min(remaining, policy.budget)
        visible = visible[-policy.keep_recent :]
    for turn in reversed(visible):
        run_id, user, answer = turn.get("run_id"), turn.get("user"), turn.get("ai")
        if not isinstance(user, str) or not isinstance(answer, str):
            continue
        if verified.get(run_id) != fingerprint(user, answer):
            continue
        block = [ChatMessage("user", user), ChatMessage("assistant", answer)]
        remaining -= _size(block)
        if remaining < 0:
            break
        result[0:0] = block
    return result


def _reply(owner: int, receipt: str, messages: list[ChatMessage], stop: threading.Event) -> str:
    from app.main import get_active_agent
    from app.models.database.geist_user import profile_scope

    with profile_scope(owner), media.text_turn(True):
        agent = get_active_agent(AgentType.LOCALAGENT)
        if stop.is_set():
            return ""
        meter = RunMeter.start(receipt, owner, agent, None, None)
        meter.begin_turn(1)
        response = ""
        events = agent.stream_model_turn(messages, [], ModelRequestConfig(max_tokens=768))
        try:
            for event in events:
                if stop.is_set():
                    break
                if event.kind == "turn_complete" and event.turn:
                    if event.turn.usage:
                        meter.measurements.append(event.turn.usage)
                    if not event.turn.tool_calls:
                        response = event.turn.text.strip()
                    break
        finally:
            close = getattr(events, "close", None)
            if callable(close):
                close()
            outcome = "cancelled" if stop.is_set() else ("completed" if response else "failed")
            save_usage(meter.finish(outcome))
        return response


class Inbound:
    def __init__(self, messaging: Messaging, owner: int, pair_id: str) -> None:
        self.messaging, self.owner, self.pair_id = messaging, owner, pair_id
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self._run, daemon=True, name="geist-messages")
        self.started = int(time.time())
        self.error: str | None = None

    def _run(self) -> None:
        backoff = 1
        while not self.stop.is_set():
            try:
                self.poll_once()
            except _RetryPollError as exc:
                delay = _RATE_WINDOW_SECONDS if exc.status == 429 else backoff
                self.error = f"{exc} Next check in {delay}s."
                backoff = min(_RETRY_CAP_SECONDS, delay * 2)
                self.stop.wait(delay)
                continue
            except ConnectionRequestError as exc:
                self.error = str(exc)
                return
            except Exception:
                self.error = "Messaging stopped. Check the local model and the connection."
                return
            self.error = None
            backoff = 1
            self.stop.wait(0.3)

    def poll_once(self) -> None:
        with SessionLocal() as db:
            pair = _pair(db, self.owner, self.pair_id)
        with _retryable_read():
            batch = _read_batch(self.messaging.channel, pair, wait=5, stop=self.stop)
        for message in batch.messages:
            if self.stop.is_set():
                return
            self.receive(message)
        if not self.stop.is_set():
            with self.messaging.operations(self.owner).state, SessionLocal() as db:
                pair = _pair(db, self.owner, self.pair_id)
                # Only a new update resets the provider's inactivity window.
                if batch.cursor != pair.cursor:
                    pair.cursor, pair.last_poll = batch.cursor, int(time.time())
                    db.commit()

    def receive(self, message: Message) -> None:
        now = int(time.time())
        prompt = message.text.strip()
        if (
            self.stop.is_set()
            or not prompt
            or len(prompt) > 4096
            or prompt.startswith("/pair")
            or not max(self.started, now - 300) <= message.sent_at <= now + 15
        ):
            return
        with self.messaging.operations(self.owner).state, SessionLocal() as db:
            pair = _pair(db, self.owner, self.pair_id)
            target = destination(pair)
            if (
                not pair.paired_at
                or message.destination != target
                or message.sent_at < pair.paired_at
            ):
                return
            receipt = fingerprint("in", pair.provider, pair.account, message.event_id)
            if db.get(ChannelReceipt, receipt):
                return
            recent = db.query(ChannelReceipt).filter_by(pair_id=self.pair_id, direction="in")
            if (
                recent.filter(
                    ChannelReceipt.created_at
                    >= datetime.utcnow() - timedelta(seconds=_RATE_WINDOW_SECONDS)
                ).count()
                >= 8
            ):
                raise _RetryPollError("Message limit reached.", 429)
            history = _context(db, pair)
            chat_id = pair.chat_id
            reserve(db, pair, receipt, "in")
        messages = [
            ChatMessage(
                "system",
                "Answer this private message directly. You have no tools or access to files, other conversations or account data.",
            ),
            *history,
            ChatMessage("user", prompt),
        ]
        if self.stop.is_set():
            return
        answer = _reply(self.owner, receipt, messages, self.stop)
        if self.stop.is_set():
            return
        if not answer:
            raise _RetryPollError("Skipped a message because the local model returned no text.")
        # Unlocking a credential may block. Reopen the pair, policy and
        # eligible context after that wait and again before dispatch.
        with SessionLocal() as db:
            credential = _pair(db, self.owner, self.pair_id).credential
        with _retryable_read():
            token = read_secret(credential)
        ops = self.messaging.operations(self.owner)
        with ops.delivery:
            with ops.state:
                if self.stop.is_set():
                    return
                with SessionLocal() as db:
                    pair = _pair(db, self.owner, self.pair_id)
                    if (
                        pair.credential != credential
                        or pair.chat_id != chat_id
                        or target != destination(pair)
                        or _context(db, pair) != history
                    ):
                        raise ConnectionRequestError("The destination or thread changed.")
                if self.stop.is_set():
                    return
                chat = update_chat_history(
                    prompt,
                    answer,
                    session_id=chat_id,
                    user_id=self.owner,
                    run_id=receipt,
                    memory_enabled=False,
                    status="completed",
                    require_existing=chat_id is not None,
                )
                with SessionLocal() as db:
                    pair = _pair(db, self.owner, self.pair_id)
                    if (
                        pair.chat_id != chat_id
                        or pair.credential != credential
                        or target != destination(pair)
                    ):
                        raise ConnectionRequestError("The destination or thread changed.")
                    pair.chat_id = chat.chat_session_id
                    if _context(db, pair, appended=receipt) != history:
                        raise ConnectionRequestError("The paired context changed before delivery.")
                    db.commit()
            if self.stop.is_set():
                return
            self.messaging.channel.send(
                token, target, answer, attachment=len(answer.encode("utf-16-le")) > 8000
            )
            sent(self.owner, receipt, fingerprint(prompt, answer))
