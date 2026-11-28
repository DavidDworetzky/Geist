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


def test_toggle_chat_tool_persists_disabled_state(monkeypatch, tmp_path):
    from app import main
    from app.security import operator as operator_security
    from app.services import agent_permissions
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

    state = {"disabled": set()}

    def fake_load(user_id: int):
        return agent_permissions.AgentPermissions(disabled_tools=frozenset(state["disabled"]))

    def fake_set(workspace_id: int, tool_name: str, *, disabled: bool):
        if disabled:
            state["disabled"].add(tool_name)
        else:
            state["disabled"].discard(tool_name)
        return agent_permissions.AgentPermissions(disabled_tools=frozenset(state["disabled"]))

    monkeypatch.setattr(agent_permissions, "load_agent_permissions", fake_load)
    monkeypatch.setattr(agent_permissions, "set_tool_disabled", fake_set)

    client = TestClient(main.create_app(), client=("127.0.0.1", 50000))

    disable_response = client.put("/agent/tools/terminal.run", json={"enabled": False})
    assert disable_response.status_code == 200
    assert disable_response.json() == {
        "name": "terminal.run",
        "enabled": False,
        "available": True,
        "user_disabled": True,
    }

    catalog_after_disable = client.get("/agent/tools").json()["tools"]
    terminal_after_disable = next(
        tool for tool in catalog_after_disable if tool["name"] == "terminal.run"
    )
    assert terminal_after_disable["enabled"] is False
    assert terminal_after_disable["available"] is True
    assert terminal_after_disable["user_disabled"] is True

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
