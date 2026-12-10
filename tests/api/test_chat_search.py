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
