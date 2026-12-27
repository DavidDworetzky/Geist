"""Round-trip and abuse cases for the local profile archive protocol."""

import json
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime

from sqlalchemy.exc import IntegrityError

from app.models.database.agent_profile import AgentProfile, available_profiles
from app.models.database.agent_routine import AgentRoutine
from app.models.database.chat_session import ChatSession
from app.models.database.database import SessionLocal
from app.models.database.geist_user import GeistUser
from app.models.database.user_settings import UserSettings
from app.models.database.user_skill import UserSkill, UserSkillRevision
from app.schemas.agent_archive import MAX_ARCHIVE_BYTES, OMITTED
from app.schemas.user_skill import SkillCreate, SkillEdit
from app.security.operator import (
    ALL_OPERATOR_CAPABILITIES,
    OperatorPrincipal,
    get_operator_principal,
)
from app.services import agent_archive, user_skills


BASE = "/api/v1/agent-archives/"
EMPTY = {"chats": [], "skills": [], "routines": [], "settings": False}
HEADERS = {"Content-Type": "application/json"}


def populate():
    skill = user_skills.create_skill(
        1, SkillCreate(name="Checklist", instructions="First step", approved=True)
    )
    user_skills.revise_skill(
        1,
        skill.skill_id,
        SkillEdit(expected_revision=1, name="Checklist", instructions="Second step", approved=True),
    )
    history = [
        {
            "turn_id": "old-turn",
            "run_id": "old-run",
            "timestamp": "2026-07-01T12:00:00+00:00",
            "user": "--- File: memo ---\nprivate-file-contents\n--- End of memo ---\n\nUser Query: Review this",
            "ai": "Done",
            "status": "completed",
            "image_ids": ["private-image"],
            "tool_calls": [{"arguments": {"key": "private-call"}}],
            "transcript": [{"role": "tool", "content": "private-tool-output"}],
            "orchestration": {"workspace": "private-workspace"},
            "instructions": [{"text": "private-instruction"}],
        },
        {"user": "password: private-example", "ai": "vault://private-key"},
        {"user": "private-partial", "ai": "private-failed", "status": "failed"},
    ]
    with SessionLocal.begin() as db:
        db.add_all(
            [
                UserSettings(
                    user_id=1,
                    default_temperature=0.7,
                    privacy_mode="strict_zdr",
                    backup_providers=[{"credential": "private-vault"}],
                    agent_permissions={"mode": "auto_approve", "always_allow": ["private-grant"]},
                    ui_preferences={"intentRouterEnabled": True, "custom": "private-settings"},
                    default_file_archives=[11111],
                ),
                ChatSession(
                    chat_session_id=5,
                    user_id=1,
                    chat_history=json.dumps(history),
                    memory_mode="private",
                    local_only_taint=True,
                    create_date=datetime.now(UTC),
                ),
                ChatSession(chat_session_id=6, user_id=1, chat_history="[]", memory_enabled=False),
                ChatSession(chat_session_id=7, user_id=2, chat_history=json.dumps(history)),
                AgentRoutine(
                    routine_id=13,
                    user_id=1,
                    name="Prepare",
                    prompt="Check changes",
                    enabled=True,
                    allowed_tools=["private-connector"],
                    page_url="https://example.org/notes",
                    skill_id=skill.skill_id,
                    skill_revision=1,
                    interval_minutes=120,
                    next_run_at=datetime.now(UTC),
                    run_once_requested=True,
                ),
            ]
        )
        db.flush()
        db.add(
            AgentRoutine(
                routine_id=14,
                user_id=1,
                name="Summarize",
                prompt="Report",
                predecessor_routine_id=13,
                cron_expression="0 12 * * *",
                timezone="UTC",
            )
        )
    return {
        **EMPTY,
        "settings": True,
        "chats": [5],
        "skills": [skill.skill_id],
        "routines": [14, 13],
    }


def export(client, selection):
    response = client.post(BASE + "export", json=selection)
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    assert "attachment" in response.headers["content-disposition"]
    return response.json()


def review(client, archive):
    result = client.post(BASE + "preview", json=archive)
    assert result.status_code == 200, result.text
    return result.json()


def request(archive, approval, name="Restored"):
    return {"name": name, "confirmed": True, "receipt": approval["receipt"], "archive": archive}


def test_export_cannot_reintroduce_excluded_turns_on_restore(workspace_client):
    from app.models.database.session_control import SessionControl

    selection = populate()
    with SessionLocal.begin() as db:
        db.add(SessionControl(user_id=1, chat_id=5, excluded=[1]))
    archive = export(workspace_client, selection)
    assert "Review this" not in json.dumps(archive)
    assert len(archive["chats"][0]["turns"]) == 1


def test_selected_roundtrip_preserves_restrictions_and_remaps_dependencies(workspace_client):
    client = workspace_client
    selection = populate()
    choices = client.get(BASE).json()
    assert [item["id"] for item in choices["chats"]] == [5]
    assert [item["name"] for item in choices["skills"]] == ["Checklist"]
    archive = export(client, selection)
    assert "private-" not in json.dumps(archive)
    assert "old-run" not in json.dumps(archive) and "old-turn" not in json.dumps(archive)
    assert selection["skills"][0] not in json.dumps(archive)
    assert archive["format"] == "geist-agent-v1"
    assert archive["chats"][0]["turns"][0]["user"] == "Review this"
    assert archive["chats"][0]["turns"][1]["ai"] == OMITTED
    approval = review(client, archive)
    assert approval["omitted"] == 2 and approval["privacy_mode"] == "strict_zdr"
    assert len(available_profiles()) == 1
    response = client.post(BASE + "restore", json=request(archive, approval))
    assert response.status_code == 201, response.text
    target = available_profiles()[1]
    assert target.display_name == "Restored"
    assert target.workspace_key == "profile:" + response.json()["key"]
    owner = target.workspace_id
    with SessionLocal() as db:
        restored = db.query(ChatSession).filter_by(user_id=owner).one()
        assert (
            restored.local_only_taint
            and restored.memory_mode == "private"
            and restored.folder_id is None
        )
        restored_turn = json.loads(restored.chat_history)[0]
        assert restored_turn["user"] == "Review this" and restored_turn["turn_id"] != "old-turn"
        assert "tool_calls" not in restored_turn
        settings = db.query(UserSettings).filter_by(user_id=owner).one()
        assert settings.agent_permissions == {"mode": "require_approval", "always_allow": []}
        assert settings.default_temperature == 0.7 and settings.privacy_mode == "strict_zdr"
        assert settings.ui_preferences == {"intentRouterEnabled": True}
        assert settings.backup_providers == [] and settings.default_file_archives == []
        skill = db.query(UserSkill).filter_by(workspace_id=owner).one()
        assert skill.skill_id not in selection["skills"] and not skill.enabled
        assert skill.current_revision == 2
        assert db.get(UserSkillRevision, (skill.skill_id, 2)).instructions == "Second step"
        jobs = db.query(AgentRoutine).filter_by(user_id=owner).all()
        assert len(jobs) == 2
        assert all(
            not row.enabled
            and not row.next_run_at
            and not row.run_once_requested
            and row.approval_status == "pending"
            and row.allowed_tools == []
            and row.access.accounts == []
            and row.access.recipients == []
            for row in jobs
        )
        first = next(job for job in jobs if job.name == "Prepare")
        second = next(job for job in jobs if job.name == "Summarize")
        assert first.skill_id == skill.skill_id and first.skill_revision == 1
        assert first.page_url == "https://example.org/notes" and first.interval_minutes == 120
        assert second.predecessor_routine_id == first.routine_id and first.routine_id != 13
        assert db.query(AgentRoutine).filter_by(routine_id=13).one().enabled
    assert (
        client.post(BASE + "restore", json=request(archive, approval, "Duplicate")).status_code
        == 422
    )
    headers = {"X-Geist-Profile": response.json()["key"]}
    second_profile = client.get(BASE, headers=headers).json()
    assert second_profile["chats"][0]["id"] != 5
    assert client.post(BASE + "export", headers=headers, json=selection).status_code == 422


def test_export_requires_explicit_eligible_and_owned_dependencies(workspace_client):
    client = workspace_client
    selected = populate()
    for bad in [
        EMPTY,
        {**EMPTY, "chats": [6]},
        {**EMPTY, "chats": [7]},
        {**selected, "skills": []},
        {**selected, "routines": [14]},
        {**selected, "chats": [5, 5]},
        {**selected, "settings": 1},
    ]:
        assert client.post(BASE + "export", json=bad).status_code == 422
    chats = export(client, {**EMPTY, "chats": [5]})
    assert not chats["skills"] and not chats["routines"] and not chats["settings"]
    assert chats["privacy_mode"] == "strict_zdr"
    with SessionLocal.begin() as db:
        db.query(UserSettings).filter_by(user_id=1).update({"privacy_mode": "local_only"})
        db.query(ChatSession).filter_by(chat_session_id=5).update({"local_only_taint": False})
    protected = export(client, {**EMPTY, "chats": [5]})
    assert protected["privacy_mode"] == "local_only" and protected["chats"][0]["local_only"]


def test_messaging_credentials_cannot_move_between_profiles_in_free_text(workspace_client):
    selected = populate()
    synthetic = "123456:" + "fake-Only_" * 3
    with SessionLocal.begin() as db:
        row = db.get(ChatSession, 5)
        turns = json.loads(row.chat_history)
        turns[0]["user"] = "Pair with " + synthetic
        row.chat_history = json.dumps(turns)
    archive = export(workspace_client, selected)
    assert archive["chats"][0]["turns"][0]["user"] == OMITTED
    assert synthetic not in json.dumps(archive)
    archive["skills"][0]["revisions"] = ["Use " + synthetic.replace(":", "\uff1a")]
    rejected = workspace_client.post(BASE + "preview", json=archive)
    assert rejected.status_code == 422
    assert "fake-Only" not in rejected.text


def test_invalid_archives_are_rejected_without_echo_or_mutation(workspace_client):
    client = workspace_client
    archive = export(client, populate())
    bad = []
    for mutate in [
        lambda a: a.update(format="geist-agent-v2"),
        lambda a: a.update(credentials="sensitive-echo"),
        lambda a: a["settings"].update(backup_providers=["sensitive-echo"]),
        lambda a: a["settings"].update(agent_permissions={"mode": "auto_approve"}),
        lambda a: a["settings"].update(default_local_model="../sensitive-echo"),
        lambda a: a["routines"][0].update(enabled=True),
        lambda a: a["routines"][0].update(predecessor=1),
        lambda a: a["routines"][1].update(skill_revision=5),
        lambda a: a["routines"][1].update(skill=2),
        lambda a: a["routines"][1].update(page_url="https://example.org/?token=sensitive-echo"),
        lambda a: a["routines"][0].update(cron_expression="invalid"),
        lambda a: a["skills"][0].update(revisions=["vault://sensitive-echo"]),
        lambda a: a["chats"][0]["turns"][0].update(tool_calls=["sensitive-echo"]),
        lambda a: a["chats"][0]["turns"][0].update(ai="Bearer sensitive-echo"),
    ]:
        invalid = deepcopy(archive)
        mutate(invalid)
        bad.append(json.dumps(invalid).encode())
    for payload in [
        *bad,
        b'{"format":"v1","format":"v2"}',
        b'["bad"]',
        b"\xff",
        b'{"max":NaN}',
        b"[" * 1024,
    ]:
        failed = client.post(BASE + "preview", content=payload, headers=HEADERS)
        assert failed.status_code == 422
        assert "sensitive-echo" not in failed.text
    assert (
        client.post(
            BASE + "preview", headers=HEADERS, content=b"x" * (MAX_ARCHIVE_BYTES + 1)
        ).status_code
        == 413
    )
    assert client.post(BASE + "preview", content=b"no media type").status_code == 415
    assert len(available_profiles()) == 1


def test_confirmation_file_owner_and_expiry_are_bound_to_preview(workspace_client, monkeypatch):
    client = workspace_client
    archive = export(client, {**EMPTY, "settings": True})
    approval = review(client, archive)
    data = request(archive, approval)
    for changed in [
        {**data, "receipt": "a" * 32},
        {**data, "confirmed": False},
        {**data, "archive": {**archive, "privacy_mode": "local_only"}},
    ]:
        assert client.post(BASE + "restore", json=changed).status_code == 422
    profile = client.post("/api/v1/profiles/", json={"name": "Other"}).json()
    assert (
        client.post(
            BASE + "restore", json=data, headers={"X-Geist-Profile": profile["key"]}
        ).status_code
        == 422
    )
    monkeypatch.setattr(agent_archive, "REVIEW_SECONDS", 0)
    stale = review(client, archive)
    assert client.post(BASE + "restore", json=request(archive, stale)).status_code == 422
    assert len(available_profiles()) == 2


def test_late_write_failure_rolls_back_everything(workspace_client, monkeypatch):
    client = workspace_client
    archive = export(client, populate())
    approval = review(client, archive)

    def reject(db, owner, archive, skills):
        db.flush()
        assert db.query(AgentProfile).count() == 1
        assert db.query(ChatSession).filter_by(user_id=owner).count() == 1
        raise IntegrityError("synthetic", None, Exception("sensitive-echo"))

    monkeypatch.setattr(agent_archive, "_restore_routines", reject)
    response = client.post(BASE + "restore", json=request(archive, approval))
    assert response.status_code == 409 and "sensitive-echo" not in response.text
    with SessionLocal() as db:
        assert db.query(AgentProfile).count() == 0 and db.query(GeistUser).count() == 2
        assert db.query(UserSettings).count() == 1 and db.query(UserSkill).count() == 1
        assert db.query(ChatSession).count() == 3 and db.query(AgentRoutine).count() == 2


def test_profile_privacy_cannot_weaken_after_preview(workspace_client):
    client = workspace_client
    archive = export(client, {**EMPTY, "settings": True})
    with SessionLocal.begin() as db:
        db.add(UserSettings(user_id=1, privacy_mode="local_only"))
    approval = review(client, archive)
    assert approval["privacy_mode"] == "local_only"
    with SessionLocal.begin() as db:
        db.query(UserSettings).filter_by(user_id=1).update({"privacy_mode": "standard"})
    result = client.post(BASE + "restore", json=request(archive, approval))
    assert result.status_code == 201, result.text
    owner = available_profiles()[1].workspace_id
    with SessionLocal() as db:
        assert db.query(UserSettings).filter_by(user_id=owner).one().privacy_mode == "local_only"


def test_backup_endpoints_reject_remote_and_partial_authority(workspace_client):
    client = workspace_client
    local = OperatorPrincipal("test", "loopback", 1, True, ALL_OPERATOR_CAPABILITIES)
    for denied in [
        replace(local, is_loopback=False),
        replace(local, controller_node_id="remote"),
        replace(local, capabilities=frozenset()),
        replace(local, workspace_id=2),
    ]:
        client.app.dependency_overrides[get_operator_principal] = lambda denied=denied: denied
        assert client.get(BASE).status_code == 403
        for path in ("export", "preview", "restore"):
            assert client.post(BASE + path, json={}).status_code == 403


def test_import_rejects_altered_references_and_private_credential_aliases(workspace_client):
    client = workspace_client
    archive = export(client, populate())
    for value in ["credential_ref = private", "backup:personal", "b" * 32, "keyring://hidden"]:
        changed = deepcopy(archive)
        changed["routines"][0]["prompt"] = value
        assert client.post(BASE + "preview", json=changed).status_code == 422
    archive["chats"][0]["turns"][0]["user"] = "[{" * 10000
    assert review(client, archive)["chats"][0]["turns"] == 2
