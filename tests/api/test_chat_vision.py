import base64
import io
import json

import pytest
from PIL import Image

from agents.models.tool_calling import ChatMessage, ModelEvent, ModelTurn
from agents.online_agent import NativeProviderError, OnlineAgent
from app import main
from app.models.database.chat_session import ChatImage, ChatSession, update_chat_history
from app.models.database.database import SessionLocal
from app.models.database.user_settings import update_user_settings


def picture():
    buf = io.BytesIO()
    Image.new("RGBA", (12, 15), "blue").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class Provider:
    base_url = "https://first.test/v1"
    model = "x-ai/grok-4.6"
    supports_native_tool_calling = True
    _is_anthropic = OnlineAgent._is_anthropic
    _openai_chat_url = OnlineAgent._openai_chat_url

    def __init__(self):
        self.calls = []

    def stream_model_turn(self, messages, tools, config, *, cancellation=None):
        self.calls.append(messages)
        assert not tools
        yield ModelEvent.text_delta("blue")
        yield ModelEvent.turn_complete(ModelTurn(text="blue"))


@pytest.fixture
def chat(workspace_client, monkeypatch):
    agent = Provider()
    monkeypatch.setattr(main, "get_active_agent", lambda _: agent)
    return workspace_client, agent


def preflight(client, chat_id=None, ids=(), temporary=False):
    return client.post(
        "/agent/vision/preflight",
        json={
            "chat_id": chat_id,
            "agent_type": "HTTPAGENT",
            "image_ids": ids,
            "temporary_images": temporary,
        },
    )


def send(client, ticket, chat_id=None, ids=(), temporary=False, stream=False):
    url = "/agent/complete_text" + ("_stream" if stream else "")
    if chat_id:
        url += f"/{chat_id}"
    return client.post(
        url,
        json={
            "prompt": "What color?",
            "agent_type": "HTTPAGENT",
            "images": [] if ids else [picture()],
            "image_ids": ids,
            "image_consent": ticket,
            "temporary_images": temporary,
            "memory_enabled": False,
            "enable_tools": True,
            "agentic_mode": True,
        },
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("foreign", [False, True])
def test_ineligible_chat_cannot_supply_history_to_online_model(chat, stream, foreign):
    client, agent = chat
    entry = update_chat_history(
        "restricted_history", "reply", user_id=1, local_only_taint=not foreign
    )
    if foreign:
        from app.models.database.geist_user import GeistUser

        with SessionLocal.begin() as session:
            session.add(GeistUser(user_id=745, workspace_key="unrelated-owner"))
            session.flush()
            session.get(ChatSession, entry.chat_session_id).user_id = 745
    url = "/agent/complete_text" + ("_stream" if stream else "")
    response = client.post(
        f"{url}/{entry.chat_session_id}", json={"agent_type": "HTTPAGENT", "prompt": "Continue"}
    )
    if stream:
        assert "chat_unavailable" in response.text
    else:
        assert response.status_code == (404 if foreign else 403)
    assert "restricted_history" not in response.text
    assert not agent.calls
    assert preflight(client, entry.chat_session_id).status_code == (404 if foreign else 403)


def test_explicit_id_creation_is_for_text_only(chat):
    text = update_chat_history("hello", "hi", session_id=67543, user_id=1)
    assert text.chat_session_id == 67543
    with pytest.raises(ValueError, match="Chat no longer available"):
        update_chat_history("hello", "hi", session_id=67544, user_id=1, vision=object())
    with pytest.raises(ValueError, match="Chat no longer available"):
        update_chat_history("hello", "hi", session_id=67543, user_id=2)
    with SessionLocal() as db:
        assert db.get(ChatSession, 67544) is None


def test_image_lifecycle_and_destination_binding(chat):
    client, agent = chat
    check = preflight(client)
    assert check.status_code == 200, check.text
    ticket = check.json()["image_consent"]
    reply = send(client, ticket)
    assert reply.status_code == 200, reply.text
    chat_id, ids = reply.json()["chat_id"], reply.json()["image_ids"]
    assert len(ids) == 1
    assert agent.calls[0][-1].images == (picture(),)
    assert "data:image" not in repr(agent.calls[0])
    assert "images" not in agent.calls[0][-1].to_dict()
    path = f"/agent/chat_sessions/{chat_id}/images/{ids[0]}"
    preview = client.get(path)
    assert preview.status_code == 200 and "no-store" in preview.headers["cache-control"]
    assert preview.content == base64.b64decode(picture().split(",")[1])
    with SessionLocal() as db:
        history = db.get(ChatSession, chat_id).chat_history
        assert "data:image" not in history and ticket not in history
        assert json.loads(history)[0]["image_ids"] == ids
    assert send(client, ticket).status_code == 422
    assert not preflight(client, chat_id, ids).json()["consent_required"]
    agent.base_url = "https://second.test/v1"
    check = preflight(client, chat_id, ids).json()
    assert check["consent_required"] and check["provider"] == "second.test"
    assert send(client, None, chat_id, ids).status_code == 422
    agent.base_url += "/changed"
    assert send(client, check["image_consent"], chat_id, ids).status_code == 422
    assert len(agent.calls) == 1
    check = preflight(client, chat_id, ids).json()
    answer = send(client, check["image_consent"], chat_id, ids, stream=True)
    assert "event: final" in answer.text, answer.text
    assert len(agent.calls) == 2 and agent.calls[-1][-1].images == (picture(),)
    assert not preflight(client, chat_id, ids).json()["consent_required"]
    other = update_chat_history("other", "test", user_id=1, memory_enabled=False).chat_session_id
    assert preflight(client, other, ids).status_code == 422
    assert client.get(f"/agent/chat_sessions/{other}/images/{ids[0]}").status_code == 404
    assert client.delete(f"/agent/chat_sessions/{chat_id}").status_code == 204
    assert client.get(path).status_code == 404
    with SessionLocal() as db:
        assert not db.query(ChatImage).count()
        assert db.get(ChatSession, other)
    with pytest.raises(ValueError):
        update_chat_history("late", "write", session_id=chat_id, user_id=1, require_existing=True)


def test_block_invalid_or_changed_route_before_dispatch(chat):
    client, agent = chat
    for image in [
        "file:///tmp/name",
        "data:image/jpeg;base64,AAAA",
        picture().replace("png", "jpeg"),
    ]:
        r = client.post("/agent/complete_text_stream", json={"prompt": "?", "images": [image]})
        assert r.status_code == 422 and image not in r.text
    ticket = preflight(client).json()["image_consent"]
    agent.model = "unknown"
    assert preflight(client).status_code == 422
    assert send(client, ticket).status_code == 422
    agent.model = Provider.model
    update_user_settings(1, {"privacy_mode": "local_only"})
    assert preflight(client).status_code == 422
    assert send(client, ticket).status_code == 422
    assert not agent.calls


def test_temporary_local_image_only_lives_in_request(chat):
    client, agent = chat
    assert preflight(client, temporary=True).status_code == 422
    agent.model_id = "local"
    agent.vision_ready = lambda: True
    ticket = preflight(client, temporary=True).json()["image_consent"]
    response = send(client, ticket, temporary=True)
    assert response.status_code == 200 and response.json()["image_ids"] == []
    assert agent.calls[-1][-1].images
    with SessionLocal() as db:
        assert db.query(ChatImage).count() == 0
        text = db.query(ChatSession).one().chat_history
        assert "data:image" not in text and "image_ids" not in text and "blue" in text


def test_incognito_uses_stored_memory_flag_only_after_creation(chat):
    client, agent = chat
    agent.model_id = "local"
    agent.vision_ready = lambda: True
    preflight(client)
    update_user_settings(1, {"privacy_mode": "local_only"})
    token = preflight(client).json()["image_consent"]
    assert send(client, token).status_code == 422  # New chat with memory off
    private = update_chat_history("private", "test", user_id=1, memory_enabled=False)
    assert preflight(client, private.chat_session_id).status_code == 422
    assert not agent.calls
    regular = update_chat_history("regular", "test", user_id=1, memory_enabled=True)
    token = preflight(client, regular.chat_session_id).json()["image_consent"]
    # A stale request flag cannot override the persisted setting.
    assert send(client, token, regular.chat_session_id).json()["image_ids"]


def test_strict_zdr_allows_https_loopback_but_not_unknown_hosts(chat):
    client, agent = chat
    preflight(client)
    update_user_settings(1, {"privacy_mode": "strict_zdr"})
    agent.base_url = "https://127.0.0.1:443/v1"
    assert preflight(client).status_code == 200
    agent.base_url = "https://127.0.0.1.example.test/v1"
    assert preflight(client).status_code == 403


def test_native_formats_and_no_backup():
    msg = ChatMessage(role="user", content="color?", images=(picture(),))
    assert msg.to_openai()["content"][1]["image_url"]["url"] == picture()
    _, blocks = OnlineAgent._anthropic_payload_messages([msg])
    assert blocks[0]["content"][0]["source"]["data"] == picture().split(",")[1]
    agent = Provider()
    agent.backup_providers = [{"base_url": "https://backup.test/v1"}]
    agent._stream_openai_model_turn = lambda *_: (_ for _ in ()).throw(
        NativeProviderError(picture(), retryable=True)
    )
    with pytest.raises(NativeProviderError, match="Vision request failed") as exc:
        list(OnlineAgent.stream_model_turn(agent, [msg], [], None))
    assert picture() not in str(exc.value)


def test_body_redaction_and_bounds(chat):
    client, agent = chat
    for bad in ([picture()] * 5, [{"payload": picture()}], picture()):
        response = client.post("/agent/complete_text", json={"prompt": "?", "images": bad})
        assert response.status_code == 422
        assert picture() not in response.text
    assert not agent.calls


def test_image_wire_payload_and_strict_policy(workspace_client, monkeypatch):
    import httpx

    from tests.agents.test_native_tool_turns import context

    seen = []

    def upstream(request):
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            text='data: {"choices":[{"delta":{"content":"blue"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
        )

    agent = OnlineAgent(
        context(), base_url="https://openrouter.ai/api/v1", model=Provider.model, api_key="fixture"
    )
    agent.client.close()
    monkeypatch.setattr(main, "get_active_agent", lambda _: agent)
    client = workspace_client
    with httpx.Client(transport=httpx.MockTransport(upstream)) as agent.client:
        old = preflight(client).json()["image_consent"]
        update_user_settings(1, {"privacy_mode": "strict_zdr"})
        assert send(client, old).status_code == 422
        assert not seen
        token = preflight(client).json()["image_consent"]
        assert send(client, token).status_code == 200
        assert len(seen) == 1
        assert seen[0]["messages"][-1]["content"][1]["image_url"]["url"] == picture()
        assert seen[0]["provider"] == {
            "allow_fallbacks": False,
            "zdr": True,
            "data_collection": "deny",
        }
        agent.base_url = "https://second.test/v1"
        assert preflight(client).status_code == 403
        assert len(seen) == 1
