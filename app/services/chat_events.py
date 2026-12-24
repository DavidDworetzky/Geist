"""In-memory per-chat multiplayer event fan-out, cursor replay, and presence.

The default ``ChatEventBroker`` is process-local and intended for Geist's
single-worker host-node runtime (native desktop/CLI or single-process Docker
backend). If an evicted or restarted channel receives a stale ``after_seq``
cursor, ``subscribe()`` resets the cursor and emits a ``stream_reset`` event so
reconnecting clients refresh cleanly and continue receiving live events.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any


logger = logging.getLogger(__name__)

MAX_BUFFERED_EVENTS_PER_CHAT = 500
MAX_SUBSCRIBER_QUEUE_SIZE = 256
TYPING_TTL_SECONDS = 8.0
DEFAULT_CHANNEL_IDLE_TTL_SECONDS = 3600.0
DEFAULT_MAX_CHANNELS = 512

_DISCONNECT_SENTINEL = object()


def _utcnow_iso() -> str:
    return datetime.now(UTC).isoformat()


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
    queue: asyncio.Queue[ChatCollabEvent | object]
    connected_at: str


@dataclass
class _TypingState:
    participant_sub: str
    display_name: str
    role: str
    expires_at: float


class _ChatChannel:
    def __init__(self, chat_id: int, now: float) -> None:
        self.chat_id = chat_id
        self.next_seq: int = 1
        self.buffer: deque[ChatCollabEvent] = deque(maxlen=MAX_BUFFERED_EVENTS_PER_CHAT)
        self.subscribers: dict[str, _Subscriber] = {}
        self.typing: dict[str, _TypingState] = {}
        self.last_activity: float = now


class ChatEventBroker:
    """Manages per-chat SSE fan-out, cursor replay, presence, and typing state.

    Channels with no active subscribers are evicted after ``idle_ttl_seconds`` or
    by LRU once ``max_channels`` is exceeded. Clients reconnecting after channel
    eviction or server restart receive a ``stream_reset`` event and resume from
    the new sequence epoch.
    """

    def __init__(
        self,
        *,
        idle_ttl_seconds: float = DEFAULT_CHANNEL_IDLE_TTL_SECONDS,
        max_channels: int = DEFAULT_MAX_CHANNELS,
    ) -> None:
        self._lock = threading.Lock()
        self._channels: dict[int, _ChatChannel] = {}
        self._idle_ttl_seconds = max(0.0, float(idle_ttl_seconds))
        self._max_channels = max(1, int(max_channels))

    def _prune_idle_channels_unlocked(
        self,
        now: float,
        *,
        keep_chat_id: int | None = None,
    ) -> int:
        evicted = 0
        if self._idle_ttl_seconds > 0:
            expired = [
                chat_id
                for chat_id, channel in self._channels.items()
                if chat_id != keep_chat_id
                and not channel.subscribers
                and (now - channel.last_activity) >= self._idle_ttl_seconds
            ]
            for chat_id in expired:
                self._channels.pop(chat_id, None)
                evicted += 1
        if len(self._channels) > self._max_channels:
            idle_channels = sorted(
                (
                    (channel.last_activity, chat_id)
                    for chat_id, channel in self._channels.items()
                    if chat_id != keep_chat_id and not channel.subscribers
                ),
            )
            excess = len(self._channels) - self._max_channels
            for _, chat_id in idle_channels[:excess]:
                self._channels.pop(chat_id, None)
                evicted += 1
        return evicted

    def prune_idle_channels(self, *, now: float | None = None) -> int:
        """Evict subscriber-less channels that have exceeded idle TTL or max-channel cap."""
        current = time.monotonic() if now is None else now
        with self._lock:
            return self._prune_idle_channels_unlocked(current)

    def _channel(self, chat_id: int, *, now: float | None = None) -> _ChatChannel:
        current = time.monotonic() if now is None else now
        channel = self._channels.get(chat_id)
        if channel is None:
            channel = _ChatChannel(chat_id, current)
            self._channels[chat_id] = channel
        else:
            channel.last_activity = current
        self._prune_idle_channels_unlocked(current, keep_chat_id=chat_id)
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

    def _buffer_event_unlocked(self, channel: _ChatChannel, event: ChatCollabEvent) -> None:
        # Coalesce consecutive text deltas in the replay buffer so per-token
        # streaming does not evict structural events from the bounded buffer.
        if (
            event.event == "delta"
            and channel.buffer
            and channel.buffer[-1].event == "delta"
            and isinstance(channel.buffer[-1].payload.get("text"), str)
            and isinstance(event.payload.get("text"), str)
        ):
            previous = channel.buffer.pop()
            merged_payload = {
                **previous.payload,
                **event.payload,
                "text": f"{previous.payload['text']}{event.payload['text']}",
            }
            channel.buffer.append(
                ChatCollabEvent(
                    seq=event.seq,
                    chat_id=event.chat_id,
                    event=event.event,
                    payload=merged_payload,
                    timestamp=event.timestamp,
                )
            )
            return
        channel.buffer.append(event)

    def _publish_unlocked(
        self, channel: _ChatChannel, event_type: str, payload: dict[str, Any]
    ) -> tuple[ChatCollabEvent, list[_Subscriber]]:
        channel.last_activity = time.monotonic()
        event = ChatCollabEvent(
            seq=channel.next_seq,
            chat_id=channel.chat_id,
            event=event_type,
            payload=payload,
            timestamp=_utcnow_iso(),
        )
        channel.next_seq += 1
        self._buffer_event_unlocked(channel, event)
        return event, list(channel.subscribers.values())

    @staticmethod
    def _fan_out(event: ChatCollabEvent, subscribers: list[_Subscriber]) -> None:
        for subscriber in subscribers:
            with suppress(RuntimeError):
                subscriber.loop.call_soon_threadsafe(_enqueue_drop_oldest, subscriber.queue, event)

    def publish(self, chat_id: int, event_type: str, payload: dict[str, Any]) -> ChatCollabEvent:
        """Publish an event to all subscribers of chat_id and store it in the replay buffer."""
        with self._lock:
            channel = self._channel(chat_id)
            event, subscribers = self._publish_unlocked(channel, event_type, payload)
        self._fan_out(event, subscribers)
        return event

    def disconnect_participant(self, chat_id: int, participant_sub: str) -> int:
        """Immediately terminate all live SSE streams for a revoked participant."""
        normalized_sub = participant_sub.strip()
        if not normalized_sub:
            return 0
        removed: list[_Subscriber] = []
        leave_event: ChatCollabEvent | None = None
        remaining: list[_Subscriber] = []
        with self._lock:
            channel = self._channels.get(chat_id)
            if channel is None:
                return 0
            to_remove = [
                sub_id
                for sub_id, sub in channel.subscribers.items()
                if sub.participant_sub == normalized_sub
            ]
            for sub_id in to_remove:
                removed.append(channel.subscribers.pop(sub_id))
            channel.typing.pop(normalized_sub, None)
            if removed and channel.subscribers:
                presence = self._presence_snapshot_unlocked(channel)
                leave_event, remaining = self._publish_unlocked(
                    channel, "presence", {"participants": presence}
                )
        for subscriber in removed:
            with suppress(RuntimeError):
                subscriber.loop.call_soon_threadsafe(_enqueue_disconnect, subscriber.queue)
        if leave_event is not None and remaining:
            self._fan_out(leave_event, remaining)
        return len(removed)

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
            channel = self._channel(chat_id, now=now)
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
        If ``after_seq`` is ahead of the channel's current sequence (for example after a
        server restart or channel eviction), emits a ``stream_reset`` event and resets
        the cursor to ``0`` so future events are delivered.
        """
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[ChatCollabEvent | object] = asyncio.Queue(
            maxsize=MAX_SUBSCRIBER_QUEUE_SIZE
        )
        subscriber = _Subscriber(
            subscriber_id=uuid.uuid4().hex,
            participant_sub=participant_sub,
            display_name=display_name,
            role=role,
            loop=loop,
            queue=queue,
            connected_at=_utcnow_iso(),
        )
        reset_event: ChatCollabEvent | None = None
        with self._lock:
            channel = self._channel(chat_id)
            effective_after_seq = max(0, int(after_seq))
            if effective_after_seq >= channel.next_seq:
                reset_event = ChatCollabEvent(
                    seq=0,
                    chat_id=chat_id,
                    event="stream_reset",
                    payload={
                        "reason": "stale_cursor",
                        "requested_after_seq": effective_after_seq,
                        "current_seq": channel.next_seq - 1,
                    },
                    timestamp=_utcnow_iso(),
                )
                effective_after_seq = 0
            replay = [event for event in channel.buffer if event.seq > effective_after_seq]
            channel.subscribers[subscriber.subscriber_id] = subscriber
            presence = self._presence_snapshot_unlocked(channel)
            join_event, subscribers = self._publish_unlocked(
                channel, "presence", {"participants": presence}
            )
        self._fan_out(join_event, subscribers)

        last_sent_seq = effective_after_seq
        try:
            if reset_event is not None:
                yield reset_event
            for item in replay:
                if item.seq > last_sent_seq:
                    last_sent_seq = item.seq
                    yield item

            while True:
                try:
                    raw = await asyncio.wait_for(queue.get(), timeout=heartbeat_seconds)
                except TimeoutError:
                    yield None
                    continue
                if raw is _DISCONNECT_SENTINEL:
                    break
                if isinstance(raw, ChatCollabEvent) and raw.seq > last_sent_seq:
                    last_sent_seq = raw.seq
                    yield raw
        finally:
            leave_event: ChatCollabEvent | None = None
            remaining: list[_Subscriber] = []
            with self._lock:
                disconnect_channel = self._channels.get(chat_id)
                if disconnect_channel is not None:
                    was_present = (
                        disconnect_channel.subscribers.pop(subscriber.subscriber_id, None)
                        is not None
                    )
                    disconnect_channel.last_activity = time.monotonic()
                    if was_present:
                        still_connected = any(
                            s.participant_sub == participant_sub
                            for s in disconnect_channel.subscribers.values()
                        )
                        if not still_connected:
                            disconnect_channel.typing.pop(participant_sub, None)
                        presence = self._presence_snapshot_unlocked(disconnect_channel)
                        leave_event, remaining = self._publish_unlocked(
                            disconnect_channel, "presence", {"participants": presence}
                        )
                    self._prune_idle_channels_unlocked(time.monotonic())
            if leave_event is not None and remaining:
                self._fan_out(leave_event, remaining)


def _enqueue_drop_oldest(
    queue: asyncio.Queue[ChatCollabEvent | object], event: ChatCollabEvent
) -> None:
    if queue.full():
        with suppress(asyncio.QueueEmpty):
            queue.get_nowait()
    with suppress(asyncio.QueueFull):
        queue.put_nowait(event)


def _enqueue_disconnect(queue: asyncio.Queue[ChatCollabEvent | object]) -> None:
    while queue.full():
        with suppress(asyncio.QueueEmpty):
            queue.get_nowait()
    with suppress(asyncio.QueueFull):
        queue.put_nowait(_DISCONNECT_SENTINEL)


chat_event_broker = ChatEventBroker()
