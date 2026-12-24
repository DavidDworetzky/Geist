from types import SimpleNamespace

from fastapi.testclient import TestClient


def test_catalog_exposes_non_waivable_approval(monkeypatch, tmp_path):
    from app import main
    from app.security import operator as operator_security
    from app.services.tool_registry import build_default_tool_registry

    monkeypatch.setenv("GEIST_EXEC_BACKEND", "local")
    monkeypatch.setenv("GEIST_MARKDOWN_ROOT", str(tmp_path))
    monkeypatch.setenv("GEIST_WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    monkeypatch.setattr(main, "get_default_workspace", lambda: SimpleNamespace(workspace_id=1))
    monkeypatch.setattr(
        operator_security, "get_default_workspace", lambda: SimpleNamespace(workspace_id=1)
    )
    monkeypatch.setattr(
        main, "chat_orchestrator", SimpleNamespace(registry=build_default_tool_registry())
    )
    response = TestClient(main.create_app(), client=("127.0.0.1", 50000)).get("/agent/tools")
    assert response.status_code == 200
    tool = next(tool for tool in response.json()["tools"] if tool["name"] == "terminal.run")
    assert tool["requires_per_call_approval"] is True
    assert tool["requires_approval"] is True
    assert tool["available"] is True
    assert tool["user_disabled"] is False
    assert tool["enabled"] is True


def test_toggle_chat_tool_persists_in_sqlite_and_survives_user_settings_save(monkeypatch, tmp_path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from agents.models.tool_calling import ModelEvent, ModelRequestConfig, ModelTurn
    from app import main
    from app.models.database import database as db_module
    from app.models.database import geist_user as geist_user_module
    from app.models.database import user_settings as user_settings_db
    from app.models.database.database import Base
    from app.models.database.geist_user import DEFAULT_WORKSPACE_KEY, GeistUser
    from app.services.chat_orchestrator import ChatOrchestrator
    from app.services.tool_registry import build_default_tool_registry

    engine = create_engine(
        f"sqlite:///{tmp_path / 'tool-toggles.sqlite3'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    with sessions() as session:
        session.add(
            GeistUser(
                user_id=1,
                workspace_key=DEFAULT_WORKSPACE_KEY,
                username="workspace",
                name="Default Workspace",
                email="workspace@local",
                password="",
            )
        )
        session.commit()

    monkeypatch.setattr(db_module, "SessionLocal", sessions)
    monkeypatch.setattr(geist_user_module, "SessionLocal", sessions)
    monkeypatch.setattr(user_settings_db, "SessionLocal", sessions)
    monkeypatch.setenv("GEIST_EXEC_BACKEND", "local")
    monkeypatch.setenv("GEIST_MARKDOWN_ROOT", str(tmp_path))
    monkeypatch.setenv("GEIST_WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)

    registry = build_default_tool_registry()
    orchestrator = ChatOrchestrator(
        registry,
        history_writer=lambda **kwargs: SimpleNamespace(chat_session_id=1),
    )
    monkeypatch.setattr(main, "chat_orchestrator", orchestrator)

    try:
        client = TestClient(main.create_app(), client=("127.0.0.1", 50000))

        # Disable terminal.run via the Tools catalogue endpoint
        disable_response = client.put("/agent/tools/terminal.run", json={"enabled": False})
        assert disable_response.status_code == 200
        assert disable_response.json() == {
            "name": "terminal.run",
            "enabled": False,
            "available": True,
            "user_disabled": True,
        }

        # Saving Settings without disabled_tools must NOT re-enable it
        settings_update = client.put(
            "/api/v1/user-settings/",
            json={
                "agent_permissions": {
                    "mode": "require_approval",
                    "always_allow": ["web.search"],
                }
            },
        )
        assert settings_update.status_code == 200
        saved_permissions = settings_update.json()["agent_permissions"]
        assert saved_permissions["mode"] == "require_approval"
        assert saved_permissions["always_allow"] == ["web.search"]
        assert saved_permissions["disabled_tools"] == ["terminal.run"]

        # Saving Settings with stale empty or unauthorized disabled_tools must also preserve it
        stale_settings_update = client.put(
            "/api/v1/user-settings/",
            json={
                "agent_permissions": {
                    "mode": "default",
                    "always_allow": ["web.search"],
                    "disabled_tools": [],
                }
            },
        )
        assert stale_settings_update.status_code == 200
        assert stale_settings_update.json()["agent_permissions"]["disabled_tools"] == [
            "terminal.run"
        ]

        inject_settings_update = client.put(
            "/api/v1/user-settings/",
            json={
                "agent_permissions": {
                    "mode": "require_approval",
                    "always_allow": ["web.search"],
                    "disabled_tools": ["agent.plan.update"],
                }
            },
        )
        assert inject_settings_update.status_code == 200
        assert inject_settings_update.json()["agent_permissions"]["disabled_tools"] == [
            "terminal.run"
        ]

        # Catalogue still reflects user_disabled=True
        catalog_after = client.get("/agent/tools").json()["tools"]
        terminal_after = next(tool for tool in catalog_after if tool["name"] == "terminal.run")
        assert terminal_after["enabled"] is False
        assert terminal_after["available"] is True
        assert terminal_after["user_disabled"] is True

        # ChatOrchestrator.stream omits disabled tools from the model's tool list
        seen_tool_names: list[set[str]] = []

        class RecordingBackend:
            supports_native_tool_calling = True

            def stream_model_turn(self, messages, tools, config):
                seen_tool_names.append({tool.name for tool in tools})
                yield ModelEvent.turn_complete(ModelTurn(text="ok"))

        list(
            orchestrator.stream(
                backend=RecordingBackend(),
                prompt="check tools",
                workspace_id=1,
                chat_id=None,
                config=ModelRequestConfig(),
                system_prompt=None,
                enable_tools=True,
            )
        )
        assert len(seen_tool_names) == 1
        assert "terminal.run" not in seen_tool_names[0]
        assert "web.search" in seen_tool_names[0]

        # Re-enabling restores availability and cleans up empty disabled_tools key
        enable_response = client.put("/agent/tools/terminal.run", json={"enabled": True})
        assert enable_response.status_code == 200
        assert enable_response.json() == {
            "name": "terminal.run",
            "enabled": True,
            "available": True,
            "user_disabled": False,
        }

        missing_response = client.put("/agent/tools/nonexistent.tool", json={"enabled": False})
        assert missing_response.status_code == 404
    finally:
        engine.dispose()
