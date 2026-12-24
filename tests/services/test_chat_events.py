"""Tests for the per-chat multiplayer event broker, replay cursor, and presence."""

from __future__ import annotations

import asyncio

import pytest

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


def test_disconnect_participant_closes_open_stream_mid_flight() -> None:
    async def scenario() -> None:
        broker = ChatEventBroker()
        stream = broker.subscribe(
            20,
            participant_sub="pb_bob",
            display_name="Bob",
            role="collaborator",
            after_seq=0,
            heartbeat_seconds=5.0,
        )
        join_event = await anext(stream)
        assert join_event is not None
        assert join_event.event == "presence"

        disconnected = broker.disconnect_participant(20, "pb_bob")
        assert disconnected == 1
        assert broker.get_presence(20) == []

        # Post-revocation events must not reach the disconnected subscriber.
        broker.publish(20, "artifact_updated", {"action": "updated", "artifact_id": "art_secret"})

        with pytest.raises(StopAsyncIteration):
            await anext(stream)

    asyncio.run(scenario())


def test_stale_after_seq_resets_cursor_and_delivers_future_events() -> None:
    async def scenario() -> None:
        broker = ChatEventBroker()
        stream = broker.subscribe(
            30,
            participant_sub="pb_alice",
            display_name="Alice",
            role="collaborator",
            after_seq=999,
            heartbeat_seconds=5.0,
        )
        reset_event = await anext(stream)
        assert reset_event is not None
        assert reset_event.event == "stream_reset"
        assert reset_event.payload["requested_after_seq"] == 999

        join_event = await anext(stream)
        assert join_event is not None
        assert join_event.event == "presence"

        broker.publish(30, "turn_started", {"run_id": "run_after_reset"})
        live_event = await anext(stream)
        assert live_event is not None
        assert live_event.event == "turn_started"
        assert live_event.payload["run_id"] == "run_after_reset"

        await stream.aclose()

    asyncio.run(scenario())


def test_consecutive_deltas_coalesce_and_idle_channels_prune() -> None:
    broker = ChatEventBroker(idle_ttl_seconds=10.0, max_channels=2)
    broker.publish(1, "turn_started", {"run_id": "r1"})
    broker.publish(1, "delta", {"text": "hel"})
    broker.publish(1, "delta", {"text": "lo"})
    replayed = broker.replay_since(1, after_seq=0)
    assert [event.event for event in replayed] == ["turn_started", "delta"]
    assert replayed[1].payload["text"] == "hello"

    # Exceeding max_channels evicts oldest idle channel.
    broker.publish(2, "turn_started", {"run_id": "r2"})
    broker.publish(3, "turn_started", {"run_id": "r3"})
    assert len(broker._channels) <= 2

    # Advancing clock past idle_ttl evicts remaining subscriber-less channels.
    evicted = broker.prune_idle_channels(now=1e12)
    assert evicted >= 1
    assert broker._channels == {}
