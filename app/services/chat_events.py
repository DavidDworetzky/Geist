"""In-memory per-chat multiplayer event fan-out, cursor replay, and presence."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any


logger = logging.getLogger(__name__)

MAX_BUFFERED_EVENTS_PER_CHAT = 500
MAX_SUBSCRIBER_QUEUE_SIZE = 256
TYPING_TTL_SECONDS = 8.0


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class ChatCollabEvent:
    """One sequenced multiplayer event published for a chat session."""

    seq: int
    chat_id: int
    event: str
    payload: dict[str, Any]
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _Subscriber:
    subscriber_id: str
    participant_sub: str
    display_name: str
    role: str
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[ChatCollabEvent]
    connected_at: str


@dataclass
class _TypingState:
    participant_sub: str
    display_name: str
    role: str
    expires_at: float


class _ChatChannel:
    def __init__(self, chat_id: int) -> None:
        self.chat_id = chat_id
        self.next_seq: int = 1
        self.buffer: deque[ChatCollabEvent] = deque(maxlen=MAX_BUFFERED_EVENTS_PER_CHAT)
        self.subscribers: dict[str, _Subscriber] = {}
        self.typing: dict[str, _TypingState] = {}


class ChatEventBroker:
    """Manages per-chat SSE fan-out, cursor replay, presence, and typing state."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._channels: dict[int, _ChatChannel] = {}

    def _channel(self, chat_id: int) -> _ChatChannel:
        channel = self._channels.get(chat_id)
        if channel is None:
            channel = _ChatChannel(chat_id)
            self._channels[chat_id] = channel
        return channel

    def _prune_typing(self, channel: _ChatChannel, now: float) -> None:
        expired = [sub for sub, state in channel.typing.items() if state.expires_at <= now]
        for sub in expired:
            channel.typing.pop(sub, None)

    def _presence_snapshot_unlocked(self, channel: _ChatChannel) -> list[dict[str, Any]]:
        now = time.monotonic()
        self._prune_typing(channel, now)
        by_sub: dict[str, dict[str, Any]] = {}
        for subscriber in channel.subscribers.values():
            typing_active = subscriber.participant_sub in channel.typing
            existing = by_sub.get(subscriber.participant_sub)
            if existing is None:
                by_sub[subscriber.participant_sub] = {
                    "sub": subscriber.participant_sub,
                    "display_name": subscriber.display_name,
                    "role": subscriber.role,
                    "connections": 1,
                    "is_typing": typing_active,
                    "connected_at": subscriber.connected_at,
                }
            else:
                existing["connections"] += 1
                existing["is_typing"] = existing["is_typing"] or typing_active
        return list(by_sub.values())

    def _publish_unlocked(
        self, channel: _ChatChannel, event_type: str, payload: dict[str, Any]
    ) -> tuple[ChatCollabEvent, list[_Subscriber]]:
        event = ChatCollabEvent(
            seq=channel.next_seq,
            chat_id=channel.chat_id,
            event=event_type,
            payload=payload,
            timestamp=_utcnow_iso(),
        )
        channel.next_seq += 1
        channel.buffer.append(event)
        return event, list(channel.subscribers.values())

    @staticmethod
    def _fan_out(event: ChatCollabEvent, subscribers: list[_Subscriber]) -> None:
        for subscriber in subscribers:
            try:
                subscriber.loop.call_soon_threadsafe(
                    _enqueue_drop_oldest, subscriber.queue, event
                )
            except RuntimeError:
                # Subscriber event loop closed; cleanup happens on disconnect.
                pass

    def publish(self, chat_id: int, event_type: str, payload: dict[str, Any]) -> ChatCollabEvent:
        """Publish an event to all subscribers of chat_id and store it in the replay buffer."""
        with self._lock:
            channel = self._channel(chat_id)
            event, subscribers = self._publish_unlocked(channel, event_type, payload)
        self._fan_out(event, subscribers)
        return event

    def replay_since(self, chat_id: int, after_seq: int = 0) -> list[ChatCollabEvent]:
        """Return buffered events with seq > after_seq."""
        with self._lock:
            channel = self._channels.get(chat_id)
            if channel is None:
                return []
            return [event for event in channel.buffer if event.seq > after_seq]

    def get_presence(self, chat_id: int) -> list[dict[str, Any]]:
        """Return active connected participants and typing status for chat_id."""
        with self._lock:
            channel = self._channels.get(chat_id)
            if channel is None:
                return []
            return self._presence_snapshot_unlocked(channel)

    def set_typing(
        self,
        chat_id: int,
        *,
        participant_sub: str,
        display_name: str,
        role: str,
        is_typing: bool,
    ) -> ChatCollabEvent:
        """Update TTL-bounded typing status and broadcast a typing event."""
        now = time.monotonic()
        with self._lock:
            channel = self._channel(chat_id)
            self._prune_typing(channel, now)
            if is_typing:
                channel.typing[participant_sub] = _TypingState(
                    participant_sub=participant_sub,
                    display_name=display_name,
                    role=role,
                    expires_at=now + TYPING_TTL_SECONDS,
                )
            else:
                channel.typing.pop(participant_sub, None)
            typing_users = [
                {
                    "sub": state.participant_sub,
                    "display_name": state.display_name,
                    "role": state.role,
                }
                for state in channel.typing.values()
            ]
            event, subscribers = self._publish_unlocked(
                channel,
                "typing",
                {
                    "participant_sub": participant_sub,
                    "display_name": display_name,
                    "is_typing": is_typing,
                    "typing_users": typing_users,
                },
            )
        self._fan_out(event, subscribers)
        return event

    async def subscribe(
        self,
        chat_id: int,
        *,
        participant_sub: str,
        display_name: str,
        role: str,
        after_seq: int = 0,
        heartbeat_seconds: float = 20.0,
    ) -> AsyncIterator[ChatCollabEvent | None]:
        """Yield replayed events, presence updates, and live events for a subscriber.

        Yields None on heartbeat intervals so the SSE layer can emit keep-alive comments.
        """
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[ChatCollabEvent] = asyncio.Queue(maxsize=MAX_SUBSCRIBER_QUEUE_SIZE)
        subscriber = _Subscriber(
            subscriber_id=uuid.uuid4().hex,
            participant_sub=participant_sub,
            display_name=display_name,
            role=role,
            loop=loop,
            queue=queue,
            connected_at=_utcnow_iso(),
        )
        with self._lock:
            channel = self._channel(chat_id)
            replay = [event for event in channel.buffer if event.seq > after_seq]
            channel.subscribers[subscriber.subscriber_id] = subscriber
            presence = self._presence_snapshot_unlocked(channel)
            join_event, subscribers = self._publish_unlocked(
                channel, "presence", {"participants": presence}
            )
        self._fan_out(join_event, subscribers)

        last_sent_seq = after_seq
        try:
            for item in replay:
                if item.seq > last_sent_seq:
                    last_sent_seq = item.seq
                    yield item

            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=heartbeat_seconds)
                except asyncio.TimeoutError:
                    yield None
                    continue
                if event.seq > last_sent_seq:
                    last_sent_seq = event.seq
                    yield event
        finally:
            leave_event: ChatCollabEvent | None = None
            remaining: list[_Subscriber] = []
            with self._lock:
                channel = self._channels.get(chat_id)
                if channel is not None:
                    channel.subscribers.pop(subscriber.subscriber_id, None)
                    still_connected = any(
                        s.participant_sub == participant_sub
                        for s in channel.subscribers.values()
                    )
                    if not still_connected:
                        channel.typing.pop(participant_sub, None)
                    presence = self._presence_snapshot_unlocked(channel)
                    leave_event, remaining = self._publish_unlocked(
                        channel, "presence", {"participants": presence}
                    )
            if leave_event is not None and remaining:
                self._fan_out(leave_event, remaining)


def _enqueue_drop_oldest(
    queue: asyncio.Queue[ChatCollabEvent], event: ChatCollabEvent
) -> None:
    if queue.full():
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        queue.put_nowait(event)
    except asyncio.QueueFull:
        pass


chat_event_broker = ChatEventBroker()
