import json
from concurrent.futures import CancelledError
from threading import Event

import pytest

from app.models.database.chat_session import ChatSession, update_chat_history
from app.models.database.database import SessionLocal
from app.models.database.memory import MemoryFolder
from app.schemas.conversation_search import RecallParams
from app.services.conversation_search import resolve_recall_source, search_for_recall


def _chat(prompt: str = "needle", user_id: int = 1, **settings) -> int:
    return int(update_chat_history(prompt, None, user_id=user_id, **settings).chat_session_id)


def _set_history(chat_id: int, turns: list) -> None:
    with SessionLocal() as session:
        session.query(ChatSession).filter_by(chat_session_id=chat_id).update(
            {"chat_history": json.dumps(turns)}
        )
        session.commit()


def test_recall_filters_before_counting_and_preserves_explicit_browsing(workspace_client):
    with SessionLocal() as session:
        session.add_all(
            [
                MemoryFolder(folder_id=10, user_id=1, name="A"),
                MemoryFolder(folder_id=11, user_id=1, name="B"),
                MemoryFolder(folder_id=12, user_id=2, name="Foreign"),
            ]
        )
        session.commit()

    public = _chat()
    peer = _chat()
    folder = _chat(folder_id=10)
    sibling = _chat(folder_id=10)
    other = _chat(folder_id=11)
    private = _chat(memory_mode="private")
    disabled = _chat(memory_enabled=False)
    foreign = _chat(user_id=2)
    invalid_folder = _chat(folder_id=12)
    _chat(user_id=2, folder_id=10)
    params = RecallParams(query="needle")
    for destination, allowed in [
        (public, {public, peer}),
        (folder, {folder, sibling}),
        (other, {other}),
        (private, {private}),
        (disabled, set()),
        (foreign, set()),
        (invalid_folder, set()),
        (9999, set()),
    ]:
        page = search_for_recall(1, destination, params)
        assert {hit.chat_id for hit in page.matches} == allowed
        assert page.scanned_chats == len(allowed)
        assert page.before_chat_id is None
        assert not page.truncated

    route = "/agent/chat_sessions/search"
    hits = workspace_client.post(route, json={"query": "needle"}).json()["matches"]
    ids = {hit["chat_id"] for hit in hits}
    assert {disabled, private, folder} <= ids
    assert foreign not in ids
    assert (
        workspace_client.post(
            route, json={"query": "needle", "destination_chat_id": public}
        ).status_code
        == 422
    )


def test_local_only_requires_restricted_destination_and_workspace(workspace_client, monkeypatch):
    dest = _chat("destination")
    local = _chat(local_only_taint=True)
    params = RecallParams(query="needle")
    assert search_for_recall(1, local, params).scanned_chats == 0
    monkeypatch.setattr(
        "app.services.conversation_search.get_workspace_privacy_mode", lambda _: "local_only"
    )
    assert not search_for_recall(1, dest, params).matches
    [hit] = search_for_recall(1, local, params).matches
    assert hit.local_only
    assert resolve_recall_source(1, dest, local, hit.source_id) is None
    location = resolve_recall_source(1, local, local, hit.source_id)
    assert location and location.local_only


def test_resolution_rechecks_both_sides_and_handles_deleted_sources(workspace_client):
    dest = _chat("destination")
    source = _chat()
    [hit] = search_for_recall(1, dest, RecallParams(query="needle")).matches

    def resolve():
        return resolve_recall_source(1, dest, source, hit.source_id)

    assert resolve() is not None
    assert resolve_recall_source(2, dest, source, hit.source_id) is None
    assert resolve_recall_source(1, dest, source, "invented") is None
    with SessionLocal() as session:
        session.add(MemoryFolder(folder_id=10, user_id=1, name="Restricted"))
        session.commit()
        for chat_id in (source, dest):
            row = session.get(ChatSession, chat_id)
            row.folder_id = 10
            session.commit()
            assert resolve() is None
            row.folder_id = None
            row.memory_enabled = False
            session.commit()
            assert resolve() is None
            row.memory_enabled = True
            session.commit()
            assert resolve() is not None
        session.delete(session.get(ChatSession, source))
        session.commit()
    assert resolve() is None


def test_turn_identity_is_role_specific_and_verified_after_reordering(workspace_client):
    source = _chat()
    update_chat_history("needle", "needle", session_id=source)
    params = RecallParams(query="needle")
    page = search_for_recall(1, source, params)
    assert len({hit.source_id for hit in page.matches}) == 3
    hit = next(hit for hit in page.matches if hit.role == "ai")

    def resolve():
        return resolve_recall_source(1, source, source, hit.source_id)

    with SessionLocal() as session:
        turns = json.loads(session.get(ChatSession, source).chat_history)
    assert resolve().turn_index == 1
    _set_history(source, turns[::-1])
    assert resolve().turn_index == 0
    _set_history(source, [turns[1], turns[1]])
    assert resolve() is None
    turns[1]["ai"] = "edited"
    _set_history(source, turns)
    assert resolve() is None


def test_legacy_dates_and_ranked_keyword_matches(workspace_client):
    source = _chat()
    legacy = {"user": "alpha beta legacy"}
    turns = [
        legacy,
        {"user": "Alpha Beta", "timestamp": "2026-01-01T23:59:00Z"},
        {"ai": "beta then alpha", "timestamp": "2026-01-02T12:00:00Z"},
        {"user": "alpha beta newer", "timestamp": "2026-01-02T01:00:00+02:00"},
        {"user": "only alpha", "timestamp": "not-a-date"},
    ]
    _set_history(source, turns)
    params = RecallParams(query="alpha beta")
    hits = search_for_recall(1, source, params).matches
    assert [hit.turn_index for hit in hits] == [1, 3, 0, 2]
    assert hits[2].timestamp is None
    ref = hits[2].source_id
    assert resolve_recall_source(1, source, source, ref).turn_index == 0
    page = search_for_recall(1, source, RecallParams(query="alpha beta", limit=1))
    assert page.truncated and page.matches == hits[:1]
    phrase = search_for_recall(1, source, RecallParams(query="alpha beta", match="phrase"))
    assert phrase.matches == hits[:3]
    route = "/agent/chat_sessions/search"
    body = {"query": "alpha beta", "date_from": "2026-01-01", "date_to": "2026-01-01"}
    results = workspace_client.post(route, json=body).json()["matches"]
    assert [hit["turn_index"] for hit in results] == [3, 1]
    assert workspace_client.post(route, json={**body, "date_to": "2025-01-01"}).status_code == 422
    _set_history(source, [{"user": "new"}] + turns)
    assert resolve_recall_source(1, source, source, ref) is None


def test_recall_pages_over_eligible_chats_only_and_honors_cancellation(workspace_client):
    source = _chat()
    for i in range(32):
        _chat(f"unrelated {i}")
    _chat(memory_enabled=False)
    params = RecallParams(query="needle")
    first = search_for_recall(1, source, params)
    assert first.scanned_chats == 32 and not first.matches
    assert first.before_chat_id is not None
    second = search_for_recall(
        1, source, RecallParams(query="needle", before_chat_id=first.before_chat_id)
    )
    assert [hit.chat_id for hit in second.matches] == [source]
    assert second.before_chat_id is None
    cancellation = Event()
    cancellation.set()
    with pytest.raises(CancelledError):
        search_for_recall(1, source, params, cancellation)
