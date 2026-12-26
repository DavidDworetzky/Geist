"""Exercise review against the real skills, profiles, orchestrator and routine pinning APIs."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pytest
from sqlalchemy import text

from agents.models.tool_calling import ModelEvent, ModelTurn
from app import main
from app.models.database import encrypted_types
from app.models.database.agent_routine import create_routine, get_routine, resolve_routine_skill
from app.models.database.chat_session import ChatSession
from app.models.database.database import SessionLocal
from app.models.database.skill_curation import SkillCurationSettings, SkillProposal, SkillUsage
from app.models.database.user_skill import UserSkill, UserSkillRevision
from app.schemas.user_skill import SkillDecision, SkillPin
from app.services.skill_curation import decide, record_use
from app.services.skill_review import BATCH_LIMIT, SkillReviewWorker, review_batch
from app.services.user_skills import SkillConflictError, resolve_skill


ROOT = "/api/v1/skills/"
PREF = ROOT + "curation"
ORIGINAL = "Open with a summary.\nList all follow-up actions."
CHANGE = {"expected_revision": 1, "replacing": "all", "correction": "three"}


def add(client, name="Meeting notes", instructions=ORIGINAL, **options):
    response = client.post(
        ROOT, json={"name": name, "instructions": instructions, "approved": True}, **options
    )
    assert response.status_code == 201, response.text
    return response.json()["skill_id"]


def enable(client, **options):
    response = client.put(PREF, json={"enabled": True}, **options)
    assert response.status_code == 200 and response.json()["enabled"]


def path(key):
    return ROOT + key + "/curation"


def correction(client, key):
    response = client.post(path(key) + "/correction", json=CHANGE)
    assert response.status_code == 201, response.text
    return response.json()


def review(proposal, decision="accept"):
    return {
        "proposal_id": proposal["proposal_id"],
        "expected_revision": proposal["base_revision"],
        "decision": decision,
    }


def retention(client, key, action, revision=1):
    return client.post(
        path(key) + "/retention", json={"expected_revision": revision, "action": action}
    )


def test_consent_is_local_opt_out_purges_private_review_data(workspace_client, monkeypatch):
    client = workspace_client
    monkeypatch.setattr(encrypted_types, "get_column_subkey", lambda _: b"b" * 32)
    key = add(client)
    assert not client.get(PREF).json()["enabled"]
    assert client.post(path(key) + "/correction", json=CHANGE).status_code == 409
    assert client.post(PREF + "/review").status_code == 409
    profile = client.post("/api/v1/profiles/", json={"name": "Other"}).json()
    headers = {"X-Geist-Profile": profile["key"]}
    enable(client)
    proposed = correction(client, key)
    assert not client.get(PREF, headers=headers).json()["enabled"]
    assert client.get(path(key), headers=headers).status_code == 404
    enable(client, headers=headers)
    assert (
        client.post(path(key) + "/decision", headers=headers, json=review(proposed)).status_code
        == 404
    )
    assert client.get(PREF).json()["pending"] == [key]
    assert client.get(PREF, headers=headers).json()["pending"] == []
    with SessionLocal() as db:
        raw = db.execute(text("SELECT instructions FROM skill_proposal")).scalar_one()
        assert "three" not in raw and "summary" not in raw
    assert retention(client, key, "pin").json()["pinned"]
    assert not client.put(PREF, json={"enabled": False}).json()["enabled"]
    assert client.get(ROOT + key).json()["pinned"]
    assert client.get(PREF, headers=headers).json()["enabled"]
    with SessionLocal() as db:
        assert db.query(SkillProposal).count() == 0
        assert db.query(SkillUsage).count() == 0
        assert db.query(SkillCurationSettings).count() == 1
    enable(client)
    assert client.post(path(key) + "/decision", json=review(proposed)).status_code == 409


def test_correction_is_a_reviewable_diff_and_never_retargets_scheduled_versions(workspace_client):
    client = workspace_client
    enable(client)
    key = add(client)
    routine = create_routine(
        1, "Weekly", "Plan", 60, skill_id=key, skill_revision=1, allowed_tools=[]
    )
    draft = correction(client, key)
    assert draft["action"] == "revise" and draft["reason"]
    assert "-List all follow-up actions." in draft["diff"]
    assert "+List three follow-up actions." in draft["diff"]
    state = client.get(path(key))
    assert state.headers["cache-control"] == "no-store"
    assert state.json()["scheduled_revisions"] == [1]
    assert state.json()["proposal"] == draft
    assert resolve_skill(1, key, 1) == ORIGINAL
    assert client.post(path(key) + "/correction", json=CHANGE).status_code == 409
    result = client.post(path(key) + "/decision", json=review(draft, "reject")).json()
    assert result["current_revision"] == len(result["revisions"]) == 1
    assert get_routine(routine.routine_id).enabled
    assert client.post(path(key) + "/decision", json=review(draft)).status_code == 409
    draft = correction(client, key)
    accepted = client.post(path(key) + "/decision", json=review(draft)).json()
    assert accepted["current_revision"] == 2 and accepted["revisions"][0]["origin"] == "curation"
    assert resolve_skill(1, key, 2) == ORIGINAL.replace("all", "three")
    assert resolve_skill(1, key, 1) == ORIGINAL
    stored = get_routine(routine.routine_id)
    assert stored.skill_revision == 1 and resolve_routine_skill(stored) == ORIGINAL
    assert retention(client, key, "archive", 2).status_code == 409
    restored = client.post(
        ROOT + key + "/rollback",
        json={
            "revision": 1,
            "expected_revision": 2,
            "approved": True,
        },
    )
    assert restored.json()["current_revision"] == 3 and resolve_skill(1, key, 3) == ORIGINAL
    assert get_routine(routine.routine_id).skill_revision == 1


def test_correction_ignores_stale_or_racing_approval(workspace_client):
    client = workspace_client
    enable(client)
    key = add(client)
    proposal = correction(client, key)
    assert (
        client.put(
            ROOT + key,
            json={
                "approved": True,
                "name": "Notes",
                "instructions": "New revision.",
                "expected_revision": 1,
            },
        ).status_code
        == 200
    )
    assert not client.get(path(key)).json()["proposal"]
    assert client.post(path(key) + "/decision", json=review(proposal)).status_code == 409
    second = client.post(
        path(key) + "/correction",
        json={
            "expected_revision": 2,
            "correction": "Describe the agenda.",
        },
    ).json()

    def accept(_):
        try:
            return decide(1, key, SkillDecision(**review(second))).current_revision
        except SkillConflictError:
            return -1

    with ThreadPoolExecutor(max_workers=3) as pool:
        assert sorted(pool.map(accept, range(3))) == [-1, -1, 3]
    assert resolve_skill(1, key, 3) == "New revision.\nDescribe the agenda."


@pytest.mark.parametrize(
    "value",
    [
        "Authorization: Bearer fake-value",
        "sk-" + "x" * 28,
        "Tool output: internal state",
        '{"role":"assistant","content":"protected"}',
        "--- File: memo ---",
        "Write to private@example.test",
        "Behind\u200bthis",
    ],
)
def test_private_material_is_neither_stored_nor_echoed(workspace_client, value):
    client = workspace_client
    enable(client)
    key = add(client)
    response = client.post(
        path(key) + "/correction", json={"expected_revision": 1, "correction": value}
    )
    assert response.status_code == 422 and value not in response.text
    with SessionLocal() as db:
        assert db.query(SkillProposal).count() == 0


def test_only_opted_in_completed_public_turns_increment_usage_once(workspace_client, monkeypatch):
    client = workspace_client
    key = add(client)

    class Local:
        supports_native_tool_calling = True
        model_id = "fixture/test"

        def stream_model_turn(self, messages, tools, config):
            yield ModelEvent.turn_complete(
                ModelTurn(text="Synthetic response", finish_reason="stop")
            )

    monkeypatch.setattr(main, "get_active_agent", lambda *a, **kw: Local())
    prompt = {
        "prompt": "Hidden chat words",
        "skills": [{"skill_id": key, "revision": 1}],
        "agent_type": "LOCALAGENT",
        "memory_enabled": True,
        "agentic_mode": False,
        "run_options": {"profile": "no_tools"},
    }
    assert client.post("/agent/complete_text", json=prompt).status_code == 200
    assert client.get(path(key)).json()["use_count"] == 0
    enable(client)
    assert client.post(ROOT + "preflight", json={"skills": prompt["skills"]}).status_code == 204
    assert (
        client.post("/agent/complete_text", json={**prompt, "memory_enabled": False}).status_code
        == 200
    )
    assert client.get(path(key)).json()["use_count"] == 0
    response = client.post("/agent/complete_text", json=prompt)
    assert response.status_code == 200, response.text
    assert client.post("/agent/complete_text_stream", json=prompt).status_code == 200
    state = client.get(path(key))
    assert state.json()["use_count"] == 2 and state.json()["last_used_at"]
    assert "Hidden chat" not in state.text and "Synthetic response" not in state.text
    chat_id = response.json()["chat_id"]
    pin = SkillPin(skill_id=key, revision=1)
    with SessionLocal() as db:
        db.get(ChatSession, chat_id).local_only_taint = True
        db.commit()
    record_use(1, [pin], chat_id, datetime.utcnow())
    assert client.get(path(key)).json()["use_count"] == 2
    assert client.put(PREF, json={"enabled": False}).status_code == 200
    with SessionLocal() as db:
        assert db.query(SkillUsage).count() == 0


def test_idle_review_bound_fairness_and_rejection(workspace_client, monkeypatch):
    # Test selection and fairness independently of CI host latency.
    monkeypatch.setattr("app.services.skill_review.BUDGET_SECONDS", 60)
    client = workspace_client
    enable(client)
    for i in range(BATCH_LIMIT + 3):
        add(client, name=f"Review {i}", instructions="Repeat this.\nRepeat this.")
    with SessionLocal() as db:
        for skill in db.query(UserSkill):
            db.add(SkillUsage(skill_id=skill.skill_id, workspace_id=1, use_count=3))
        db.commit()
    assert SkillReviewWorker(lambda: True).tick() == 0
    worker = SkillReviewWorker(lambda: False)
    assert worker.tick() == BATCH_LIMIT
    assert worker.tick() == 0
    status = client.get(PREF).json()
    assert status["last_review_at"] and len(status["pending"]) == BATCH_LIMIT
    key = status["pending"][0]
    draft = client.get(path(key)).json()["proposal"]
    assert "-Repeat this." in draft["diff"] and "three uses" in draft["reason"]
    assert client.post(path(key) + "/decision", json=review(draft, "reject")).status_code == 200
    after = client.post(PREF + "/review").json()
    assert key not in after["pending"] and len(after["pending"]) == BATCH_LIMIT + 2
    assert resolve_skill(1, key, 1) == "Repeat this.\nRepeat this."


def test_archive_requires_approval_respects_pins_and_restores_exact_versions(workspace_client):
    client = workspace_client
    enable(client)
    pinned = add(client, name="Keep")
    scheduled = add(client, name="Scheduled")
    unpinned = add(client, name="Unused")
    new_pin = add(client, name="New pin")
    create_routine(1, "Pinned", "Review", 60, skill_id=scheduled, skill_revision=1, enabled=False)
    assert retention(client, pinned, "pin").json()["pinned"]
    assert retention(client, pinned, "archive").status_code == 409
    assert client.delete(ROOT + pinned).status_code == 409
    assert review_batch(1, now=datetime.utcnow() + timedelta(days=91)) == 4
    assert set(client.get(PREF).json()["pending"]) == {unpinned, new_pin}
    proposed = client.get(path(new_pin)).json()["proposal"]
    assert retention(client, new_pin, "pin").status_code == 200
    assert client.post(path(new_pin) + "/decision", json=review(proposed)).status_code == 409
    assert resolve_skill(1, new_pin, 1) == ORIGINAL
    proposal = client.get(path(unpinned)).json()["proposal"]
    assert proposal["action"] == "archive" and "90 days" in proposal["reason"]
    assert resolve_skill(1, unpinned, 1) == ORIGINAL
    result = client.post(path(unpinned) + "/decision", json=review(proposal)).json()
    assert result["archived"] and not result["enabled"]
    with pytest.raises(ValueError):
        resolve_skill(1, unpinned, 1)
    assert client.patch(ROOT + unpinned, json={"enabled": True}).status_code == 409
    assert retention(client, unpinned, "restore").json()["enabled"]
    assert resolve_skill(1, unpinned, 1) == ORIGINAL
    with SessionLocal() as db:
        assert db.query(UserSkillRevision).count() == 4


def test_new_usage_or_schedule_makes_a_pending_archive_inapplicable(workspace_client):
    client = workspace_client
    enable(client)
    used, scheduled = add(client), add(client, "Summary")
    review_batch(1, now=datetime.utcnow() + timedelta(days=91))
    pending = {key: client.get(path(key)).json()["proposal"] for key in (used, scheduled)}
    with SessionLocal.begin() as db:
        db.add(ChatSession(chat_session_id=141, user_id=1, chat_history="[]"))
    record_use(1, [SkillPin(skill_id=used, revision=1)], 141, datetime.utcnow())
    assert client.get(path(used)).json()["proposal"] is None
    routine = create_routine(1, "Daily", "Review", skill_id=scheduled, skill_revision=1)
    for key in (used, scheduled):
        assert client.post(path(key) + "/decision", json=review(pending[key])).status_code == 409
        assert resolve_skill(1, key, 1) == ORIGINAL
    assert get_routine(routine.routine_id).enabled


def test_review_respects_time_budget_and_opt_in_boundary(workspace_client, monkeypatch):
    client = workspace_client
    key = add(client)
    earlier = datetime.utcnow() - timedelta(minutes=1)
    enable(client)
    with SessionLocal.begin() as db:
        db.add(ChatSession(chat_session_id=142, user_id=1, chat_history="[]"))
    record_use(1, [SkillPin(skill_id=key, revision=1)], 142, earlier)
    monkeypatch.setattr("app.services.skill_review.BUDGET_SECONDS", 0)
    assert review_batch(1) == 0
    with SessionLocal() as db:
        assert db.query(SkillUsage).count() == 0
        assert db.query(SkillProposal).count() == 0
