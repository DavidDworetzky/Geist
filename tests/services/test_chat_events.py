"""Tests for the per-chat multiplayer event broker, replay cursor, and presence."""

from __future__ import annotations

import asyncio

from app.services.chat_events import ChatEventBroker


def test_event_broker_publishes_replays_and_tracks_presence() -> None:
    async def scenario() -> None:
        broker = ChatEventBroker()
        e1 = broker.publish(10, "turn_started", {"run_id": "r1"})
        e2 = broker.publish(10, "delta", {"text": "hello"})
        assert e1.seq == 1
        assert e2.seq == 2
        assert [e.seq for e in broker.replay_since(10, after_seq=1)] == [2]

        stream = broker.subscribe(
            10,
            participant_sub="pb_alice",
            display_name="Alice",
            role="collaborator",
            after_seq=1,
            heartbeat_seconds=5.0,
        )
        replayed = await anext(stream)
        assert replayed is not None
        assert replayed.seq == 2
        assert replayed.event == "delta"

        presence_event = await anext(stream)
        assert presence_event is not None
        assert presence_event.event == "presence"
        assert presence_event.payload["participants"][0]["sub"] == "pb_alice"

        broker.set_typing(
            10,
            participant_sub="pb_alice",
            display_name="Alice",
            role="collaborator",
            is_typing=True,
        )
        typing_event = await anext(stream)
        assert typing_event is not None
        assert typing_event.event == "typing"
        assert typing_event.payload["is_typing"] is True

        await stream.aclose()
        assert broker.get_presence(10) == []

    asyncio.run(scenario())
