"""Private pairing, reviewed routine digests and durable at-most-once channel sends."""

from __future__ import annotations

import hashlib
import hmac
import json
import threading
import time
from dataclasses import asdict, dataclass, field
from secrets import token_bytes, token_hex, token_urlsafe

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.database.agent_routine import AgentRoutine, AgentRoutineRun
from app.models.database.connections import ChannelPair, ChannelReceipt
from app.models.database.database import SessionLocal
from app.models.database.page_monitor import routine_output
from app.models.database.run_activity import RoutineDelivery
from app.services.connections.base import (
    ConnectionRequestError,
    forget_secret,
    new_secret,
    read_secret,
    require_messaging,
)
from app.services.connections.channel import Batch, Channel, Destination


PAIR_SECONDS = 300
PREVIEW_SECONDS = 300
MAX_DOCUMENT = 64 * 1024


def fingerprint(*values) -> str:
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def destination(pair: ChannelPair) -> Destination:
    if not pair.destination:
        raise ConnectionRequestError("The destination has not been confirmed.", 403)
    return Destination(**json.loads(pair.destination))


def _pair(db: Session, owner: int, pair_id: str, *, paired: bool = True) -> ChannelPair:
    require_messaging(db, owner)
    row = db.query(ChannelPair).filter_by(pair_id=pair_id, user_id=owner).first()
    if row is None or (row.paired_at is not None) != paired:
        raise ConnectionRequestError("Refresh the connection and check its destination.", 403)
    if not paired and row.expires_at <= int(time.time()):
        raise ConnectionRequestError("Pairing expired. Disconnect and try again.")
    return row


def _digest_rows(db: Session, owner: int):
    return (
        db.query(AgentRoutineRun, RoutineDelivery.reference, AgentRoutine.name)
        .join(RoutineDelivery, RoutineDelivery.run_id == AgentRoutineRun.run_id)
        .join(AgentRoutine, AgentRoutine.routine_id == AgentRoutineRun.routine_id)
        .filter(
            RoutineDelivery.kind == "result",
            RoutineDelivery.user_id == owner,
            AgentRoutineRun.user_id == owner,
            AgentRoutine.user_id == owner,
            AgentRoutineRun.status == "succeeded",
        )
    )


def recent_digests(db: Session, owner: int) -> list[dict]:
    recent = _digest_rows(db, owner).order_by(AgentRoutineRun.run_id.desc()).limit(20)
    items = []
    for run, reference, name in recent:
        if not routine_output(db, run, allow_local_only=False):
            continue
        receipt = db.get(ChannelReceipt, fingerprint("out", owner, run.run_id))
        items.append(
            {
                "reference": reference,
                "name": name,
                "run_id": run.run_id,
                "status": receipt.status if receipt else None,
            }
        )
    return items


def _digest(db: Session, owner: int, reference: str, attachment: bool) -> tuple[int, str]:
    entry = _digest_rows(db, owner).filter(RoutineDelivery.reference == reference).first()
    text = routine_output(db, entry[0], allow_local_only=False) if entry else None
    if not text or not entry:
        raise ConnectionRequestError(
            "Choose a completed public result without local-only content.", 403
        )
    if len(text.encode()) > MAX_DOCUMENT:
        raise ConnectionRequestError("The digest is larger than 64 KiB.", 413)
    if not attachment and len(text.encode("utf-16-le")) > 8000:
        raise ConnectionRequestError("This digest is long. Preview it as a text attachment.", 413)
    return entry[0].run_id, text


def reserve(db: Session, pair: ChannelPair, receipt_id: str, direction: str) -> None:
    # Commit uncertainty before a network call or inference. A process crash may
    # leave delivery unknown. An automatic retry could send the message twice.
    db.add(
        ChannelReceipt(
            receipt_id=receipt_id,
            pair_id=pair.pair_id,
            user_id=pair.user_id,
            direction=direction,
            status="unknown",
        )
    )
    try:
        db.commit()
    except IntegrityError:
        raise ConnectionRequestError("This message has already been attempted.") from None


def sent(owner: int, receipt_id: str, turn_hash: str | None = None) -> None:
    with SessionLocal() as db:
        db.query(ChannelReceipt).filter_by(receipt_id=receipt_id, user_id=owner).update(
            {"status": "sent", "turn_hash": turn_hash}
        )
        db.commit()


def _read_batch(
    channel: Channel, pair: ChannelPair, *, wait: int, stop: threading.Event | None = None
) -> Batch:
    if not pair.pair_id:
        raise ConnectionRequestError("The messaging connection is unavailable.", 403)
    token = read_secret(pair.credential)
    # The store may have waited for an unlock. A previously read pair is no
    # longer sufficient authority to contact the remote provider.
    with SessionLocal() as db:
        current = _pair(db, pair.user_id, pair.pair_id, paired=pair.paired_at is not None)
        if current.credential != pair.credential:
            raise ConnectionRequestError("The messaging connection changed.", 403)
        cursor = current.cursor
        last_poll = current.last_poll
    if stop is not None and stop.is_set():
        return Batch(cursor, ())
    # After a week Telegram can assign a random update ID instead of incrementing.
    # Dropping an old cursor is safe because update receipts survive restarts.
    if not last_poll or time.time() - last_poll >= 6 * 86400:
        cursor = None
    return channel.poll(token, cursor, wait=wait)


@dataclass
class _PairOperations:
    # Mutations and dispatch are distinct. Disconnect can revoke queued sends
    # even while the provider is handling an already dispatched request.
    state: threading.RLock = field(default_factory=threading.RLock)
    delivery: threading.Lock = field(default_factory=threading.Lock)
    pending: str | None = None


class Messaging:
    def __init__(self, channel: Channel) -> None:
        self.channel = channel
        self._owners: dict[int, _PairOperations] = {}
        self._guard = threading.Lock()
        self._preview_key = token_bytes(32)

    def operations(self, owner: int) -> _PairOperations:
        # Only trusted profile IDs enter this registry, bounded by the profile cap.
        with self._guard:
            if owner not in self._owners:
                self._owners[owner] = _PairOperations()
            return self._owners[owner]

    def begin(self, owner: int, token: str) -> dict:
        ops = self.operations(owner)
        pair_id = token_hex(16)
        with ops.state, SessionLocal() as db:
            require_messaging(db, owner)
            if ops.pending or db.query(ChannelPair).filter_by(user_id=owner).first():
                raise ConnectionRequestError("Disconnect the current bot first.")
            ops.pending = pair_id
        try:
            bot = self.channel.identify(token)
            with ops.state:
                if ops.pending != pair_id:
                    raise ConnectionRequestError("Pairing cancelled.", 403)
            with new_secret(token) as reference, ops.state, SessionLocal() as db:
                # Both provider lookup and secret storage can block. Disconnect
                # invalidates this attempt, even if another one has since begun.
                if ops.pending != pair_id:
                    raise ConnectionRequestError("Pairing cancelled.", 403)
                require_messaging(db, owner)
                challenge = f"/pair {token_urlsafe(18)}"
                expires_at = int(time.time()) + PAIR_SECONDS
                db.add(
                    ChannelPair(
                        pair_id=pair_id,
                        user_id=owner,
                        provider=self.channel.provider,
                        account=bot.account,
                        name=bot.name,
                        credential=reference,
                        challenge=fingerprint(challenge),
                        expires_at=expires_at,
                    )
                )
                try:
                    db.commit()
                except IntegrityError:
                    raise ConnectionRequestError("This dedicated bot is already in use.") from None
            return {"id": pair_id, "command": challenge, "expires_at": expires_at}
        finally:
            with ops.state:
                if ops.pending == pair_id:
                    ops.pending = None

    def check(self, owner: int, pair_id: str) -> None:
        with SessionLocal() as db:
            pair = _pair(db, owner, pair_id, paired=False)
            if pair.destination:
                return
        batch = _read_batch(self.channel, pair, wait=0)
        with self.operations(owner).state, SessionLocal() as db:
            pair = _pair(db, owner, pair_id, paired=False)
            if pair.destination:
                return
            for message in batch.messages:
                if (
                    pair.expires_at - PAIR_SECONDS <= message.sent_at < pair.expires_at
                    and message.sent_at <= int(time.time()) + 15
                    and pair.challenge
                    and hmac.compare_digest(fingerprint(message.text.strip()), pair.challenge)
                ):
                    pair.destination = json.dumps(asdict(message.destination))
                    pair.challenge = None
                    break
            if batch.cursor != pair.cursor:
                pair.cursor, pair.last_poll = batch.cursor, int(time.time())
            db.commit()

    def confirm(self, owner: int, pair_id: str, recipient: str, thread: int | None) -> None:
        with self.operations(owner).state, SessionLocal() as db:
            pair = _pair(db, owner, pair_id, paired=False)
            if not pair.destination or destination(pair) != Destination(recipient, thread):
                raise ConnectionRequestError(
                    "Review and confirm the private destination first.", 403
                )
            pair.paired_at = int(time.time())
            db.commit()

    def disconnect(self, owner: int) -> None:
        ops = self.operations(owner)
        with ops.state, SessionLocal() as db:
            ops.pending = None
            pair = db.query(ChannelPair).filter_by(user_id=owner).first()
            if not pair:
                return
            reference = pair.credential
            db.delete(pair)
            db.commit()
        forget_secret(reference)

    def _proof(
        self, pair: ChannelPair, reference: str, attachment: bool, text: str, expiry: int
    ) -> str:
        fields = fingerprint(
            pair.user_id, pair.pair_id, pair.destination, reference, attachment, text, expiry
        )
        return hmac.new(self._preview_key, fields.encode(), "sha256").hexdigest()

    def preview(self, owner: int, pair_id: str, reference: str, attachment: bool) -> dict:
        with SessionLocal() as db:
            pair = _pair(db, owner, pair_id)
            run_id, text = _digest(db, owner, reference, attachment)
            if db.get(ChannelReceipt, fingerprint("out", owner, run_id)):
                raise ConnectionRequestError("This digest has already been attempted.")
            expiry = int(time.time()) + PREVIEW_SECONDS
            return {
                "id": pair_id,
                "reference": reference,
                "destination": asdict(destination(pair)),
                "attachment": attachment,
                "text": text,
                "expiry": expiry,
                "proof": self._proof(pair, reference, attachment, text, expiry),
            }

    def approve(
        self, owner: int, pair_id: str, reference: str, attachment: bool, expiry: int, proof: str
    ) -> None:
        def reviewed(db: Session) -> tuple[ChannelPair, int, str]:
            pair = _pair(db, owner, pair_id)
            run_id, text = _digest(db, owner, reference, attachment)
            expected = self._proof(pair, reference, attachment, text, expiry)
            if expiry <= int(time.time()) or not hmac.compare_digest(proof, expected):
                raise ConnectionRequestError("Preview the current result and recipient again.", 403)
            return pair, run_id, text

        with SessionLocal() as db:
            credential = reviewed(db)[0].credential
        # Don't block disconnect while waiting for the credential store. The
        # approved text, destination, expiry and privacy must still match.
        token = read_secret(credential)
        ops = self.operations(owner)
        with ops.delivery:
            with ops.state, SessionLocal() as db:
                pair, run_id, text = reviewed(db)
                if pair.credential != credential:
                    raise ConnectionRequestError("The messaging connection changed.", 403)
                target = destination(pair)
                receipt_id = fingerprint("out", owner, run_id)
                reserve(db, pair, receipt_id, "out")
            self.channel.send(token, target, text, attachment=attachment)
            sent(owner, receipt_id)
