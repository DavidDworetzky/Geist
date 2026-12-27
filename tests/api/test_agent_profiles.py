from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import HTTPException

from app.models.database.agent_profile import available_profiles
from app.models.database.chat_session import get_chat_history, update_chat_history
from app.models.database.geist_user import bound_profile, get_default_workspace, profile_scope
from app.models.database.job import enqueue_job, get_job
from app.services import job_queue
from app.services.provider_credentials import ProviderCredentialService


PROFILES = "/api/v1/profiles/"
SKILLS = "/api/v1/skills/"
HEADER = "X-Geist-Profile"


def _work(client) -> dict[str, str]:
    result = client.post(PROFILES, json={"name": "Work"})
    assert result.status_code == 201, result.text
    return {HEADER: result.json()["key"]}


def test_local_selector_is_checked_without_changing_the_operator(workspace_client):
    client = workspace_client
    work = _work(client)
    expected = [{"key": "default", "name": "Personal"}, {"key": work[HEADER], "name": "Work"}]
    assert client.get(PROFILES).json() == {"active": "default", "profiles": expected}
    result = client.get(PROFILES, headers=work)
    assert result.json() == {"active": work[HEADER], "profiles": expected}
    assert result.headers["cache-control"] == "no-store"
    assert client.get(PROFILES, params={"__geist_profile": work[HEADER]}).json() == result.json()
    assert client.post(PROFILES, json={"name": " WORK "}).status_code == 409
    for name in (" ", "Personal", "Work\u200b"):
        assert client.post(PROFILES, json={"name": name}).status_code == 422
    for key in ("other", "2", "", "a" * 32, work[HEADER].upper()):
        assert client.get(PROFILES, headers={HEADER: key}).status_code == 403
    assert (
        client.get(PROFILES, headers=work, params={"__geist_profile": "default"}).status_code == 403
    )
    assert client.get("/api/v1/internal/memory-sync/status", headers=work).status_code == 403
    assert client.get(PROFILES).json()["active"] == "default"
    assert bound_profile() is None


def test_history_search_append_and_skill_names_are_profile_local(workspace_client):
    from app import main

    client = workspace_client
    work = _work(client)
    personal, agent = available_profiles()
    owners = [(personal, {}), (agent, work)]
    chats = []
    skills = []
    for profile, headers in owners:
        with profile_scope(profile.workspace_id):
            chat = update_chat_history(
                f"{profile.display_name} zephyr", "example", memory_enabled=False
            )
            chats.append(chat.chat_session_id)
        saved = client.post(
            SKILLS,
            headers=headers,
            json={
                "name": "Notes",
                "instructions": f"Write for {profile.display_name}.",
                "approved": True,
            },
        )
        assert saved.status_code == 201, saved.text
        skills.append(saved.json()["skill_id"])

    def check(index):
        profile, headers = owners[index]
        foreign = chats[1 - index]
        for path in ("/agent/chat_sessions", "/agent/chat_sessions/paginated"):
            response = client.get(path, headers=headers)
            assert response.status_code == 200
            assert profile.display_name in response.text
            assert owners[1 - index][0].display_name not in response.text
        for suffix in ("", "/paginated"):
            response = client.get(f"/agent/chat_history/{foreign}{suffix}", headers=headers)
            assert "zephyr" not in response.text
        search = client.post(
            "/agent/chat_sessions/search", json={"query": "zephyr"}, headers=headers
        )
        assert search.status_code == 200
        assert profile.display_name in search.text
        assert owners[1 - index][0].display_name not in search.text
        assert client.get(SKILLS + skills[1 - index], headers=headers).status_code == 404
        assert client.get(SKILLS + skills[index], headers=headers).status_code == 200
        with profile_scope(profile.workspace_id):
            assert not get_chat_history(foreign)
            with pytest.raises(ValueError, match="unavailable|no longer available"):
                update_chat_history("hidden", "x", session_id=foreign)
            with pytest.raises(HTTPException) as exc:
                main._chat_restricted(profile.workspace_id, foreign)
            assert exc.value.status_code == 404
        assert bound_profile() is None

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(check, [0, 1]))


def test_provider_and_cache_cannot_follow_a_profile_switch(workspace_client, monkeypatch):
    from app import main
    from app.environment import provider_setting

    _work(workspace_client)
    personal, agent = available_profiles()
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-personal-key")
    kind = main.AgentType.HTTPAGENT
    monkeypatch.setitem(main.agent_cache, kind, None)
    monkeypatch.setitem(main._agent_cache_signatures, kind, None)
    monkeypatch.setitem(
        main.agent_mappings, kind, lambda: (get_default_workspace().workspace_id, object())
    )
    with profile_scope(personal.workspace_id):
        original = main.get_or_create_agent(kind)
        assert main.get_or_create_agent(kind) is original
        assert (
            ProviderCredentialService.resolve_provider_api_key("openai") == "synthetic-personal-key"
        )
    with profile_scope(agent.workspace_id):
        assert provider_setting("OPENAI_API_KEY") is None
        assert not ProviderCredentialService.get_provider_status("openai").configured
        assert ProviderCredentialService.resolve_provider_api_key("openai") is None
        assert ProviderCredentialService.resolve_provider_api_key("openai", workspace_id=1) is None
        with pytest.raises(HTTPException):
            main._get_cached_agent_or_404("httpagent")
        assert main.get_or_create_agent(kind)[0] == agent.workspace_id
    assert (
        ProviderCredentialService.resolve_provider_api_key(
            "openai", workspace_id=agent.workspace_id
        )
        is None
    )


def test_worker_binds_job_owner_and_never_trusts_payload_ids(workspace_client, monkeypatch):
    _work(workspace_client)
    personal, agent = available_profiles()
    seen = []
    monkeypatch.setitem(
        job_queue._handlers,
        "profile.test",
        lambda data: seen.append(get_default_workspace().workspace_id),
    )
    worker = job_queue.JobWorker()
    for owner in (agent, personal):
        enqueue_job("profile.test", {}, user_id=owner.workspace_id)
        assert worker.run_once()
        assert bound_profile() is None
    bad = enqueue_job(
        "profile.test",
        {"user_id": personal.workspace_id},
        user_id=agent.workspace_id,
        max_attempts=1,
    )
    assert worker.run_once()
    assert get_job(int(bad.job_id)).status == "failed"
    assert seen == [agent.workspace_id, personal.workspace_id]
