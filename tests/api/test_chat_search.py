def test_message_search_scopes_and_locates_persisted_turns(workspace_client):
    from app.models.database.chat_session import update_chat_history

    chat = update_chat_history("Unrelated title", "Hello", user_id=1)
    for turn in range(21):
        update_chat_history(str(turn), None, session_id=chat.chat_session_id)
    update_chat_history("user [NEEDLE]", "answer [needle]", session_id=chat.chat_session_id)
    update_chat_history("other [needle]", None, user_id=2)
    update_chat_history("unowned [needle]", None)

    route = "/agent/chat_sessions/search"
    response = workspace_client.post(route, json={"query": "  [needle]  "})
    assert response.status_code == 200
    matches = response.json()["matches"]
    assert [
        (hit["chat_id"], hit["turn_index"], hit["role"], hit["snippet"]) for hit in matches
    ] == [
        (chat.chat_session_id, 22, "user", "user [NEEDLE]"),
        (chat.chat_session_id, 22, "ai", "answer [needle]"),
    ]
    assert (
        workspace_client.post(route, json={"query": "needle", "folder_id": 999}).json()["matches"]
        == []
    )
    assert workspace_client.post(route, json={"query": "  "}).status_code == 422
    history = workspace_client.get(
        f"/agent/chat_history/{chat.chat_session_id}/paginated?page_size=20"
    )
    assert history.json()["total_messages"] == 23

    from app.models.database.database import SessionLocal
    from app.models.database.memory import MemoryFolder

    with SessionLocal() as session:
        session.add(MemoryFolder(folder_id=10, user_id=1, name="Selected"))
        session.commit()
    in_folder = update_chat_history("folder needle", None, user_id=1, folder_id=10)
    scoped = workspace_client.post(route, json={"query": "needle", "folder_id": 10}).json()
    assert [hit["chat_id"] for hit in scoped["matches"]] == [in_folder.chat_session_id]

    for i in range(32):
        update_chat_history(f"newer session {i}", None, user_id=1)
    first = workspace_client.post(route, json={"query": "needle"}).json()
    assert first["matches"] == []
    assert first["before_chat_id"] is not None
    second = workspace_client.post(
        route, json={"query": "needle", "before_chat_id": first["before_chat_id"]}
    ).json()
    assert {hit["chat_id"] for hit in second["matches"]} == {
        chat.chat_session_id,
        in_folder.chat_session_id,
    }


def test_search_skips_unreadable_histories_and_preserves_turn_indexes(workspace_client):
    from app.models.database.chat_session import ChatSession
    from app.models.database.database import SessionLocal

    with SessionLocal() as session:
        for raw in ("{", "null", "{}", '[null, {"user": 42}, {"ai": "find me"}]'):
            session.add(ChatSession(user_id=1, chat_history=raw))
        session.commit()
    response = workspace_client.post("/agent/chat_sessions/search", json={"query": "find me"})
    assert response.status_code == 200
    matches = response.json()["matches"]
    assert [(hit["turn_index"], hit["title"], hit["snippet"]) for hit in matches] == [
        (2, "", "find me")
    ]


def test_drawer_resumes_at_first_unreturned_speaker_and_detects_exact_cap(workspace_client):
    from app.models.database.chat_session import update_chat_history

    route = "/agent/chat_sessions/search"
    older = update_chat_history("old blue", None, user_id=1)
    chat = update_chat_history("blue", "blue", user_id=1)
    for _ in range(24):
        update_chat_history("blue", "blue", session_id=chat.chat_session_id)
    body = {"query": "blue"}
    exact = workspace_client.post(route, json=body).json()
    assert len(exact["matches"]) == 50 and exact["truncated"]
    last = workspace_client.post(route, json={**body, "resume_at": exact["resume_at"]}).json()
    assert [hit["chat_id"] for hit in last["matches"]] == [older.chat_session_id]
    assert not last["truncated"] and last["resume_at"] is None
    first = workspace_client.post(route, json={**body, "page_size": 1}).json()
    assert first["matches"][0]["role"] == "user"
    assert first["resume_at"] == {"chat_id": chat.chat_session_id, "turn_index": 24, "role": "ai"}
    remaining = workspace_client.post(route, json={**body, "resume_at": first["resume_at"]}).json()
    assert len(remaining["matches"]) == 50 and not remaining["truncated"]
    assert remaining["matches"][0]["role"] == "ai"
    assert remaining["matches"][-1]["chat_id"] == older.chat_session_id
    assert remaining["resume_at"] is None


def test_ranked_overflow_never_advances_past_unreturned_hits(workspace_client):
    from app.models.database.chat_session import update_chat_history
    from app.schemas.conversation_search import RecallParams
    from app.services.conversation_search import search_for_recall

    for i in range(33):
        chat = update_chat_history(f"blue {i}", None, user_id=1)
    page = search_for_recall(1, chat.chat_session_id, RecallParams(query="blue", limit=5))
    assert page.scanned_chats == 32 and len(page.matches) == 5
    assert page.truncated and page.before_chat_id is None and page.resume_at is None
