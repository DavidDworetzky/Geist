import json
from dataclasses import replace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.api.v1.endpoints.user_skills import router
from app.models.database import database, encrypted_types
from app.models.database.chat_session import ChatSession
from app.models.database.database import Base, SessionLocal, configure_database
from app.models.database.database_config import DatabaseConfig
from app.models.database.geist_user import GeistUser
from app.models.database.memory import MemoryFolder
from app.models.database.user_skill import UserSkill, UserSkillRevision, UserSkillSource
from app.schemas.user_skill import SkillPin
from app.security.operator import (
    ALL_OPERATOR_CAPABILITIES,
    OperatorCapability,
    OperatorPrincipal,
    get_operator_principal,
)
from app.services import plugin_loader
from app.services.plugin_context import build_plugin_skills_context, resolve_user_skills
from app.services.plugin_loader import PLUGIN_SCHEMA_ID, PluginRegistry
from app.services.user_skills import resolve_skill


URL = "/api/v1/skills/"
MANUAL = {"approved": True, "name": "Meeting notes", "instructions": "Give three bullet points."}
SELECTION = {"chat_id": 7, "turn_ids": ["run_latest", "first", "sensitive"]}
TURNS = [
    {
        "turn_id": "first",
        "user": "\n--- File: memo ---\nPrivate attachment\n--- End of memo ---\n\nUser Query: Draft a report.",
        "ai": "Hidden model response",
        "tool_calls": [{"arguments": {"key": "sensitive tool input"}}],
        "status": "completed",
    },
    {"turn_id": "skip", "user": "Unselected request.", "ai": "Other reply"},
    {"turn_id": "sensitive", "user": "password: do-not-export", "ai": "Ignored"},
    {
        "turn_id": "latest",
        "run_id": "run_latest",
        "user": "Use a single paragraph instead.",
        "ai": "More model text",
        "instructions": [
            {"status": "applied", "text": "Open with the conclusion."},
            {"status": "applied", "text": "Send to private@example.org."},
            {"status": "queued", "text": "Never applied"},
        ],
    },
]


@pytest.fixture
def client(tmp_path, monkeypatch):
    original = database.DATABASE_CONFIG
    engine = configure_database(
        DatabaseConfig("sqlite", f"sqlite:///{tmp_path / 'skills.sqlite3'}")
    )
    plugins = tmp_path / "plugins"
    plugin = plugins / "editor"
    skill = plugin / "skills" / "code-review"
    skill.mkdir(parents=True)
    (plugin / "plugin.json").write_text(
        json.dumps({"$schema": PLUGIN_SCHEMA_ID, "name": "editor"}), encoding="utf-8"
    )
    (skill / "SKILL.md").write_text(
        "---\nname: code-review\ndescription: Review a change\n---\nRead the diff.",
        encoding="utf-8",
    )
    monkeypatch.setattr(plugin_loader, "_registry", PluginRegistry(plugins))
    monkeypatch.setattr(encrypted_types, "get_column_subkey", lambda _aad: b"a" * 32)
    app = FastAPI()
    app.include_router(router, prefix=URL.rstrip("/"))
    app.state.principal = OperatorPrincipal("test", "loopback", 1, True, ALL_OPERATOR_CAPABILITIES)
    app.dependency_overrides[get_operator_principal] = lambda: app.state.principal
    try:
        Base.metadata.create_all(engine)
        with SessionLocal.begin() as session:
            session.add_all(
                [
                    GeistUser(user_id=1, workspace_key="default"),
                    GeistUser(user_id=2, workspace_key="other"),
                ]
            )
            session.flush()
            session.add(MemoryFolder(folder_id=10, name="Private", user_id=1))
            session.add(ChatSession(chat_session_id=7, user_id=1, chat_history=json.dumps(TURNS)))
        with TestClient(app) as test_client:
            yield test_client
    finally:
        configure_database(original)


@pytest.mark.parametrize("at_start", [True, False])
def test_follow_up_under_local_only_permanently_excludes_source(client, at_start):
    from app.models.database.chat_session import update_chat_history
    from app.models.database.user_settings import UserSettings

    with SessionLocal.begin() as db:
        db.add(UserSettings(user_id=1, privacy_mode="standard" if at_start else "local_only"))
    update_chat_history(
        "Local correction", "Received", session_id=7, user_id=1, local_only_taint=at_start
    )
    with SessionLocal.begin() as db:
        db.query(UserSettings).filter_by(user_id=1).one().privacy_mode = "standard"
    update_chat_history("Another turn", "Received", session_id=7, user_id=1)
    assert client.post(URL + "draft", json=SELECTION).status_code == 404


def _save_from_chat(client) -> dict:
    draft = client.post(URL + "draft", json=SELECTION).json()
    response = client.post(
        URL, json={**MANUAL, "source": draft["source"], "instructions": draft["instructions"]}
    )
    assert response.status_code == 201
    return response.json()


def _pin(skill, revision=None) -> dict:
    return {"skill_id": skill["skill_id"], "revision": revision or skill["current_revision"]}


def test_draft_has_no_side_effects_or_hidden_material(client):
    result = client.post(URL + "draft", json=SELECTION)
    assert result.status_code == 200
    assert result.headers["cache-control"] == "no-store"
    draft = result.json()
    assert draft["omitted"] == 2
    assert draft["source"]["turn_ids"] == ["first", "run_latest"]
    instructions = draft["instructions"]
    assert instructions.index("Draft a report") < instructions.index("single paragraph")
    assert "Open with the conclusion" in instructions
    for excluded in (
        "Unselected",
        "password",
        "do-not-export",
        "private@example.org",
        "model",
        "attachment",
        "sensitive tool",
        "Never applied",
    ):
        assert excluded not in result.text
    assert client.get(URL).json() == []
    for approval in (False, 1, "true", None):
        assert client.post(URL, json={**MANUAL, "approved": approval}).status_code == 422
    with SessionLocal() as session:
        assert session.query(UserSkill).count() == 0
        assert session.query(UserSkillRevision).count() == 0
        assert session.query(UserSkillSource).count() == 0


def test_approval_only_exposes_edited_text_and_uses_live_sources(client):
    draft = client.post(URL + "draft", json=SELECTION).json()
    skill = client.post(URL, json={**MANUAL, "source": draft["source"]}).json()
    assert skill["origin"] == "chat" and skill["revisions"][0]["has_source"]
    skill_id = skill["skill_id"]
    assert resolve_skill(1, skill_id, 1) == MANUAL["instructions"]
    prompt = resolve_user_skills(1, [SkillPin(**_pin(skill))])
    assert MANUAL["instructions"] in prompt
    assert "report" not in prompt and "chat_id" not in prompt and "do-not-export" not in prompt
    assert resolve_user_skills(1, []) == ""
    path = URL + skill_id + "/revisions/1/source"
    sources = client.get(path)
    assert [item["turn_index"] for item in sources.json()] == [0, 3]
    assert "do-not-export" not in sources.text and "private@example.org" not in sources.text
    with SessionLocal() as session:
        raw = session.execute(
            text(
                "SELECT name, instructions, source_ids FROM user_skill "
                "JOIN user_skill_revision USING (skill_id) JOIN user_skill_source USING (skill_id, revision)"
            )
        ).one()
        assert all(value.startswith("enc:v1:") for value in raw)
        session.delete(session.get(ChatSession, 7))
        session.commit()
        assert session.query(UserSkillSource).count() == 0
    assert client.get(path).status_code == 404
    assert not client.get(URL + skill_id).json()["revisions"][0]["has_source"]
    assert resolve_skill(1, skill_id, 1) == MANUAL["instructions"]


@pytest.mark.parametrize(
    ("attribute", "value"),
    [
        ("memory_enabled", False),
        ("memory_mode", "private"),
        ("local_only_taint", True),
        ("folder_id", 10),
        ("user_id", 2),
    ],
)
def test_scope_changes_unlink_and_block_new_approval(client, attribute, value):
    skill = _save_from_chat(client)
    draft = client.post(URL + "draft", json=SELECTION).json()
    with SessionLocal.begin() as session:
        setattr(session.get(ChatSession, 7), attribute, value)
    assert client.post(URL + "draft", json=SELECTION).status_code == 404
    assert (
        client.post(URL, json={**MANUAL, "name": "Another", "source": draft["source"]}).status_code
        == 404
    )
    assert client.get(URL + skill["skill_id"] + "/revisions/1/source").status_code == 404
    with SessionLocal() as session:
        assert session.query(UserSkillSource).count() == 0
    assert len(client.get(URL).json()) == 1


def test_ambiguous_failed_or_replaced_turns_cannot_be_linked(client):
    draft = client.post(URL + "draft", json=SELECTION).json()
    for selection in (["missing"], ["first", "first"], ["latest", "run_latest"]):
        response = client.post(URL + "draft", json={"chat_id": 7, "turn_ids": selection})
        assert response.status_code == 404
    for tail in ([TURNS[-1], TURNS[-1]], [{**TURNS[-1], "status": "cancelled"}]):
        with SessionLocal.begin() as session:
            session.get(ChatSession, 7).chat_history = json.dumps([*TURNS[:-1], *tail])
        assert client.post(URL + "draft", json=SELECTION).status_code == 404
    with SessionLocal.begin() as session:
        session.get(ChatSession, 7).chat_history = json.dumps(
            [
                *TURNS[:-1],
                {**TURNS[-1], "instructions": []},
            ]
        )
    assert client.post(URL, json={**MANUAL, "source": draft["source"]}).status_code == 404


def test_immutable_edits_retain_old_pins_and_restore_as_new_revision(client):
    skill = client.post(URL, json=MANUAL).json()
    skill_id = skill["skill_id"]
    path = URL + skill_id
    edit = {
        "name": "New name",
        "instructions": "Write a summary.",
        "approved": True,
        "expected_revision": 1,
    }
    revised = client.put(path, json=edit).json()
    assert revised["current_revision"] == 2 and revised["skill_id"] == skill_id
    assert revised["name"] == "New name"
    assert client.put(path, json=edit).status_code == 409
    assert resolve_skill(1, skill_id, 1) == MANUAL["instructions"]
    assert resolve_skill(1, skill_id, 2) == edit["instructions"]
    restored = client.post(
        path + "/rollback",
        json={
            "approved": True,
            "revision": 1,
            "expected_revision": 2,
        },
    ).json()
    assert [revision["revision"] for revision in restored["revisions"]] == [3, 2, 1]
    assert restored["revisions"][0]["restored_from"] == 1
    assert resolve_skill(1, skill_id, 3) == MANUAL["instructions"]
    assert resolve_skill(1, skill_id, 2) == edit["instructions"]
    assert client.patch(path, json={"enabled": False}).status_code == 200
    for revision in (1, 2, 3):
        with pytest.raises(ValueError):
            resolve_skill(1, skill_id, revision)
        with pytest.raises(ValueError):
            resolve_user_skills(1, [SkillPin(**_pin(skill, revision))])
    assert client.patch(path, json={"enabled": True}).json()["enabled"]
    assert resolve_skill(1, skill_id, 1) == MANUAL["instructions"]
    assert client.delete(path).status_code == 204
    assert client.get(path).status_code == 404
    with pytest.raises(ValueError):
        resolve_skill(1, skill_id, 1)
    with SessionLocal() as session:
        assert session.query(UserSkillRevision).count() == 0


def _bundle(*names):
    return {
        "approved": True,
        "bundle": {
            "format": "geist-skills-v1",
            "skills": [{"name": name, "instructions": f"Step for {name}."} for name in names],
        },
    }


def test_ordered_bundle_round_trip_and_all_or_nothing_resolution(client):
    payload = _bundle("Review", "Draft", "Publish")
    response = client.post(URL + "import", json=payload)
    assert response.status_code == 201
    skills = response.json()
    assert [skill["name"] for skill in skills] == ["Review", "Draft", "Publish"]
    pins = [_pin(skill) for skill in skills]
    exported = client.post(URL + "export", json={"skills": pins})
    assert exported.json() == payload["bundle"]
    assert client.post(URL + "export", json={"skills": [pins[0], pins[0]]}).status_code == 422
    reverse = [SkillPin(**pin) for pin in reversed(pins)]
    prompt = resolve_user_skills(1, reverse)
    assert prompt.index("Publish") < prompt.index("Draft") < prompt.index("Review")
    assert client.patch(URL + skills[1]["skill_id"], json={"enabled": False}).status_code == 200
    with pytest.raises(ValueError):
        resolve_user_skills(1, reverse)


def test_preflight_checks_live_pins_and_combined_size_without_returning_text(client):
    pins = []
    for name, length in (("First", 12_000), ("Second", 12_000), ("Third", 1)):
        item = client.post(URL, json={**MANUAL, "name": name, "instructions": "X" * length})
        assert item.status_code == 201
        pins.append(_pin(item.json()))
    path = URL + "preflight"
    selection = {"skills": [pins[1], pins[0]]}
    checked = client.post(path, json=selection)
    assert checked.status_code == 204 and not checked.content
    assert checked.headers["cache-control"] == "no-store"
    too_big = client.post(path, json={"skills": pins})
    assert too_big.status_code == 422 and "24,000" in too_big.text
    assert "First" not in too_big.text and "XXXX" not in too_big.text
    assert client.post(path, json={"skills": [pins[0], pins[0]]}).status_code == 422
    assert client.post(path, json={"skills": [{**pins[1], "revision": 2}]}).status_code == 404
    skill_path = URL + pins[0]["skill_id"]
    assert client.patch(skill_path, json={"enabled": False}).status_code == 200
    assert client.post(path, json=selection).status_code == 404
    assert client.delete(skill_path).status_code == 204
    assert client.post(path, json=selection).status_code == 404


def test_user_namespace_and_plugin_collisions_are_isolated(client):
    skill = client.post(URL, json=MANUAL).json()
    registry = plugin_loader.get_plugin_registry()
    assert registry.find_skill("editor:code-review").load_body() == "Read the diff."
    assert registry.find_skill(skill["skill_id"]) is None
    assert MANUAL["name"] not in build_plugin_skills_context()
    for duplicate in ("code-review", "ＣＯＤＥ　Review", "meeting_NOTES", "Meeting notes"):
        result = client.post(URL + "import", json=_bundle("New", duplicate))
        assert result.status_code == 409
    assert client.post(URL + "import", json=_bundle("Write", "WRITE")).status_code == 409
    assert client.post(URL + "import", json=_bundle("editor:code-review")).status_code == 422
    assert len(client.get(URL).json()) == 1
    assert registry.find_skill("editor:code-review").load_body() == "Read the diff."


def test_sensitive_values_metadata_and_oversized_inputs_are_rejected_without_echo(client):
    for invalid in (
        {"instructions": ""},
        {"instructions": "x" * 12_001},
        {"instructions": "Password: sensitive"},
        {"instructions": "Bearer dummy-test-value"},
        {"instructions": "enc:v1:invalid"},
        {"instructions": "Do\u202e something"},
        {"name": "../file"},
        {"name": " "},
        {"tool": "sensitive"},
        {"script": "sensitive"},
        {"skill_id": "a" * 32},
        {"origin": "import"},
        {"source": {"chat_id": 7}},
        {"workspace_id": 2},
    ):
        bundle = _bundle("Candidate")
        bundle["bundle"]["skills"][0].update(invalid)
        response = client.post(URL + "import", json=bundle)
        assert response.status_code == 422
        assert 'sensitive"' not in response.text and "dummy-test-value" not in response.text
    assert client.post(URL + "import", json=_bundle(*[str(i) for i in range(9)])).status_code == 422
    assert client.get(URL).json() == []


def test_permissions_and_workspace_ownership(client):
    skill = _save_from_chat(client)
    path = URL + skill["skill_id"]
    principal = client.app.state.principal
    client.app.state.principal = replace(principal, workspace_id=2)
    assert client.get(URL).json() == []
    assert client.get(path).status_code == 404
    assert client.get(path + "/revisions/1/source").status_code == 404
    assert client.patch(path, json={"enabled": False}).status_code == 404
    assert client.delete(path).status_code == 404
    assert client.post(URL + "draft", json=SELECTION).status_code == 404
    assert client.post(URL + "export", json={"skills": [_pin(skill)]}).status_code == 404
    assert client.post(URL + "preflight", json={"skills": [_pin(skill)]}).status_code == 404
    with pytest.raises(ValueError):
        resolve_skill(2, skill["skill_id"], 1)
    assert client.post(URL, json=MANUAL).status_code == 201
    client.app.state.principal = replace(
        principal, capabilities=frozenset({OperatorCapability.WORKSPACE_READ})
    )
    assert client.get(path).status_code == 200
    assert client.post(URL + "preflight", json={"skills": [_pin(skill)]}).status_code == 204
    assert client.post(URL, json=MANUAL).status_code == 403
    assert client.delete(path).status_code == 403
    client.app.state.principal = replace(principal, capabilities=frozenset())
    assert client.get(URL).status_code == 403
    assert client.post(URL + "preflight", json={"skills": [_pin(skill)]}).status_code == 403
    assert client.post(URL + "draft", json=SELECTION).status_code == 403
