"""Unit and OS-level integration tests for native workspace sandboxing & workspace root API."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from agents.models.tool_calling import ToolCall, ToolContext
from app.services.coding_workspace import CodingWorkspace
from app.services.execution.factory import create_execution_environment
from app.services.execution.sandbox import (
    NativeSandboxExecutionEnvironment,
    build_linux_bwrap_args,
    build_macos_seatbelt_profile,
    describe_native_sandbox_capabilities,
)
from app.services.tool_registry import build_default_tool_registry
from app.services.workspace_root_service import (
    WorkspaceRootRegistry,
    validate_workspace_root,
    workspace_root_registry,
)


def test_validate_workspace_root_accepts_project_dir(tmp_path: Path):
    project = tmp_path / "my-project"
    project.mkdir()
    assert validate_workspace_root(str(project)) == str(project.resolve())


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        "/",
        "/etc",
        "/usr",
        "/var",
        "bad\x00path",
    ],
)
def test_validate_workspace_root_rejects_forbidden_roots(bad_path: str):
    with pytest.raises(ValueError):
        validate_workspace_root(bad_path)


def test_validate_workspace_root_rejects_home_root():
    with pytest.raises(ValueError, match="Home directory"):
        validate_workspace_root(str(Path.home()))


def test_validate_workspace_root_rejects_directories_containing_home(monkeypatch, tmp_path: Path):
    homes = tmp_path / "home"
    user_home = homes / "user"
    user_home.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: user_home))
    with pytest.raises(ValueError, match="containing the home directory"):
        validate_workspace_root(str(homes))
    project = user_home / "project"
    project.mkdir()
    assert validate_workspace_root(str(project)) == str(project.resolve())


def test_terminal_run_blocks_when_bound_workspace_vanishes(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("GEIST_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    project = tmp_path / "gone"
    project.mkdir()
    ctx = ToolContext(workspace_id=1, chat_id=5, run_id="r", workspace_root=str(project))
    workspace = CodingWorkspace(None)
    project.rmdir()

    assert workspace.is_available_for(ctx) is False
    result = workspace.run(ctx, "ls", 5)
    assert result.blocked is True
    assert result.exit_code == 126


def test_completion_workspace_root_requires_tools_manage(tmp_path: Path):
    from fastapi import HTTPException
    from starlette.requests import Request

    from app.main import authorize_requested_workspace_root
    from app.models.completion import CompleteTextParams
    from app.security.operator import OperatorCapability, OperatorPrincipal

    principal = OperatorPrincipal(
        subject="scoped",
        authentication_method="test",
        workspace_id=1,
        is_loopback=False,
        capabilities=frozenset({OperatorCapability.TOOLS_EXECUTE}),
    )
    request = Request(
        {"type": "http", "headers": [], "state": {"operator_principal": principal}}
    )
    project = tmp_path / "project"
    project.mkdir()

    authorize_requested_workspace_root(CompleteTextParams(prompt="hi"), request)
    with pytest.raises(HTTPException) as error:
        authorize_requested_workspace_root(
            CompleteTextParams(prompt="hi", workspace_root=str(project)), request
        )
    assert error.value.status_code == 403


def test_validate_workspace_root_rejects_sensitive_subdirs(tmp_path: Path):
    for name in (".ssh", ".aws", ".gnupg", ".config", ".git"):
        target = tmp_path / name
        target.mkdir(parents=True, exist_ok=True)
        with pytest.raises(ValueError, match="Sensitive directory"):
            validate_workspace_root(str(target))


def test_validate_workspace_root_rejects_file_and_symlink_escape(tmp_path: Path):
    file_path = tmp_path / "not_a_dir.txt"
    file_path.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="directory"):
        validate_workspace_root(str(file_path))

    escape_link = tmp_path / "escape_root"
    escape_link.symlink_to("/")
    with pytest.raises(ValueError, match="Filesystem root"):
        validate_workspace_root(str(escape_link))


def test_workspace_root_registry_per_chat_and_default_precedence(monkeypatch, tmp_path: Path):
    state_file = tmp_path / "state.json"
    monkeypatch.setenv("GEIST_WORKSPACE_STATE_PATH", str(state_file))
    monkeypatch.delenv("GEIST_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)

    proj_a = tmp_path / "proj_a"
    proj_b = tmp_path / "proj_b"
    proj_a.mkdir()
    proj_b.mkdir()

    registry = WorkspaceRootRegistry()
    assert registry.resolve_workspace_root(1, chat_id=10) == (None, "none")

    registry.set_workspace_root(1, str(proj_a))
    assert registry.resolve_workspace_root(1, chat_id=10) == (str(proj_a.resolve()), "default")

    registry.set_workspace_root(1, str(proj_b), chat_id=10)
    assert registry.resolve_workspace_root(1, chat_id=10) == (str(proj_b.resolve()), "chat")
    assert registry.resolve_workspace_root(1, chat_id=11) == (str(proj_a.resolve()), "default")

    reloaded = WorkspaceRootRegistry()
    assert reloaded.resolve_workspace_root(1, chat_id=10) == (str(proj_b.resolve()), "chat")
    assert reloaded.resolve_workspace_root(1, chat_id=11) == (str(proj_a.resolve()), "default")

    reloaded.set_workspace_root(1, None, chat_id=10)
    assert reloaded.resolve_workspace_root(1, chat_id=10) == (str(proj_a.resolve()), "default")


def test_macos_seatbelt_profile_confines_writes_and_blocks_secrets(tmp_path: Path):
    workspace = tmp_path / "repo"
    temp_dir = tmp_path / "tmp"
    workspace.mkdir()
    temp_dir.mkdir()

    profile = build_macos_seatbelt_profile(
        str(workspace),
        str(temp_dir),
        network=False,
        home_dir="/Users/tester",
    )
    assert "(deny default)" in profile
    assert "(allow mach-lookup)" not in profile
    assert '(global-name "com.apple.system.logger")' in profile
    assert "LaunchServices" not in profile
    assert '(subpath "/Users/tester/.ssh")' in profile
    assert '(subpath "/Users/tester/.aws")' in profile
    assert '(subpath "/Users/tester/.gnupg")' in profile
    assert '(subpath "/Users/tester/.docker")' in profile
    assert '(subpath "/Users/tester/.kube")' in profile
    assert '(subpath "/Users/tester/Library/Keychains")' in profile
    assert r'(regex #"/\.env$")' in profile
    assert r'(regex #"/\.env\.[^/]+$")' in profile
    assert f'(subpath "{workspace.resolve()}")' in profile
    assert "(allow network*)" not in profile
    assert '(global-name "com.apple.mDNSResponder")' not in profile

    net_profile = build_macos_seatbelt_profile(
        str(workspace),
        str(temp_dir),
        network=True,
        home_dir="/Users/tester",
    )
    assert "(allow network*)" in net_profile
    assert '(global-name "com.apple.mDNSResponder")' in net_profile


def test_linux_bwrap_args_confine_writes_network_and_home_secrets(tmp_path: Path):
    workspace = tmp_path / "repo"
    temp_dir = tmp_path / "tmp"
    fake_home = tmp_path / "home"
    (fake_home / ".ssh").mkdir(parents=True)
    (fake_home / ".netrc").write_text("machine example", encoding="utf-8")
    workspace.mkdir()
    (workspace / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (workspace / ".env.example").write_text("SECRET=example\n", encoding="utf-8")
    nested = workspace / "sub"
    nested.mkdir()
    (nested / ".env.local").write_text("SECRET=2\n", encoding="utf-8")
    temp_dir.mkdir()

    args = build_linux_bwrap_args(
        str(workspace),
        str(temp_dir),
        "echo hi",
        network=False,
        home_dir=str(fake_home),
    )
    assert "--ro-bind" in args
    assert "--unshare-net" in args
    assert "--unshare-pid" in args
    assert "--unshare-ipc" in args
    assert "--bind" in args
    assert str(workspace.resolve()) in args
    assert "--tmpfs" in args
    assert str((fake_home / ".ssh").resolve()) in args
    assert "/dev/null" in args
    assert str((fake_home / ".netrc").resolve()) in args
    assert str((workspace / ".env").resolve()) in args
    assert str((nested / ".env.local").resolve()) in args
    assert str((workspace / ".env.example").resolve()) not in args
    assert args[-3:] == ["bash", "-c", "echo hi"]

    net_args = build_linux_bwrap_args(
        str(workspace),
        str(temp_dir),
        "echo hi",
        network=True,
        home_dir=str(fake_home),
    )
    assert "--unshare-net" not in net_args


def test_linux_fails_closed_when_bwrap_missing(tmp_path: Path):
    with patch("app.services.execution.sandbox._find_linux_bwrap", return_value=None):
        env = NativeSandboxExecutionEnvironment(str(tmp_path), platform_name="linux")
        assert env.is_available() is False
        assert env.requires_per_call_approval is True
        result = env.run("echo hi")
    assert result.blocked is True
    assert result.exit_code == 126
    assert "bubblewrap" in result.stderr


def test_windows_fails_closed_with_capability_report(tmp_path: Path):
    caps = describe_native_sandbox_capabilities("win32")
    assert caps["platform"] == "windows"
    assert caps["available"] is False
    assert caps["requires_per_call_approval"] is True

    env = NativeSandboxExecutionEnvironment(str(tmp_path), platform_name="win32")
    result = env.run("echo hi")
    assert result.blocked is True
    assert result.exit_code == 126


def test_native_sandbox_blocks_hardline_commands(tmp_path: Path):
    env = NativeSandboxExecutionEnvironment(str(tmp_path))
    result = env.run("rm -rf /")
    assert result.blocked is True
    assert result.exit_code == 126
    assert "BLOCKED" in result.stderr


def test_factory_builds_native_sandbox(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("GEIST_EXEC_BACKEND", "sandbox")
    monkeypatch.setenv("GEIST_WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    env = create_execution_environment()
    assert isinstance(env, NativeSandboxExecutionEnvironment)
    assert env.workdir == str(tmp_path.resolve())
    assert env.requires_per_call_approval is True
    assert env.is_sandboxed is False


@pytest.mark.skipif(
    sys.platform != "darwin" or not os.path.isfile("/usr/bin/sandbox-exec"),
    reason="macOS Seatbelt sandbox-exec integration test",
)
def test_macos_seatbelt_allows_workspace_writes_and_blocks_outside_and_secrets(tmp_path: Path):
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()

    secret_fixture = workspace / ".env"
    secret_fixture.write_text("SYNTHETIC_KEY=fixture_only\n", encoding="utf-8")
    template_fixture = workspace / ".env.example"
    template_fixture.write_text("SYNTHETIC_KEY=example\n", encoding="utf-8")

    env = NativeSandboxExecutionEnvironment(str(workspace))

    ok_write = env.run("printf 'hello' > inside.txt && cat inside.txt")
    assert ok_write.exit_code == 0, ok_write.stderr
    assert ok_write.stdout == "hello"
    assert (workspace / "inside.txt").read_text(encoding="utf-8") == "hello"

    outside_target = outside / "escape.txt"
    blocked_write = env.run(f"printf 'nope' > '{outside_target}'")
    assert blocked_write.exit_code != 0
    assert not outside_target.exists()

    blocked_env_read = env.run("cat .env")
    assert blocked_env_read.exit_code != 0
    assert "fixture_only" not in blocked_env_read.stdout

    ok_template = env.run("cat .env.example")
    assert ok_template.exit_code == 0
    assert "example" in ok_template.stdout

    blocked_osascript = env.run('osascript -e \'do shell script "echo escaped"\'')
    assert blocked_osascript.exit_code != 0
    assert "escaped" not in blocked_osascript.stdout

    with patch.dict("os.environ", {"OPENAI_API_KEY": "sk-synthetic-test", "PLAIN_FLAG": "yes"}):
        env_check = env.run("echo key=${OPENAI_API_KEY:-unset} flag=${PLAIN_FLAG:-unset}")
    assert env_check.exit_code == 0
    assert "key=unset" in env_check.stdout
    assert "flag=yes" in env_check.stdout


def test_per_chat_workspace_root_enables_file_and_terminal_tools_without_env(
    monkeypatch, tmp_path: Path
):
    monkeypatch.delenv("GEIST_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    monkeypatch.setenv("GEIST_EXEC_BACKEND", "off")

    project = tmp_path / "chat_project"
    project.mkdir()
    (project / "app.py").write_text("print('hi')\n", encoding="utf-8")

    registry = build_default_tool_registry()

    empty_ctx = ToolContext(workspace_id=1, chat_id=1, run_id="r1")
    empty_names = {tool.name for tool in registry.definitions_for_context(empty_ctx)}
    assert "workspace.read_file" not in empty_names
    assert "terminal.run" not in empty_names

    bound_ctx = ToolContext(
        workspace_id=1,
        chat_id=1,
        run_id="r2",
        workspace_root=str(project),
        permission_mode="auto_approve",
    )
    bound_names = {tool.name for tool in registry.definitions_for_context(bound_ctx)}
    assert "workspace.list_files" in bound_names
    assert "workspace.read_file" in bound_names
    assert "workspace.write_file" in bound_names
    assert "terminal.run" in bound_names

    read_result = registry.execute(
        ToolCall.create("workspace.read_file", {"path": "app.py"}),
        bound_ctx,
    )
    assert read_result.succeeded
    assert "print('hi')" in read_result.content

    write_result = registry.execute(
        ToolCall.create("workspace.write_file", {"path": "new.py", "content": "x = 1\n"}),
        bound_ctx,
    )
    assert write_result.error == "approval_required"
    assert not (project / "new.py").exists()

    term_result = registry.execute(
        ToolCall.create("terminal.run", {"command": "ls"}),
        bound_ctx,
    )
    assert term_result.error == "approval_required"


def test_coding_workspace_prefers_context_workspace_root(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("GEIST_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    workspace = CodingWorkspace(None)
    project = tmp_path / "dynamic"
    project.mkdir()
    ctx = ToolContext(workspace_id=1, chat_id=42, run_id="r1", workspace_root=str(project))
    assert workspace.is_available_for(ctx) is True
    workspace.file_operation(ctx, "write_file", {"path": "hello.txt", "content": "world"})
    assert (project / "hello.txt").read_text(encoding="utf-8") == "world"


def test_workspace_api_get_set_validate_delete(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("GEIST_WORKSPACE_STATE_PATH", str(tmp_path / "ws-state.json"))
    monkeypatch.delenv("GEIST_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    workspace_root_registry.clear_all_in_memory()

    from app.main import create_app
    from app.models.database.database import Base, Engine
    from app.models.database.geist_user import ensure_default_workspace

    Base.metadata.create_all(bind=Engine)
    ensure_default_workspace()

    project = tmp_path / "api_project"
    project.mkdir()

    app = create_app()

    # Non-loopback caller without operator token is rejected
    unauth_client = TestClient(app)
    assert unauth_client.get("/api/v1/workspace").status_code == 401

    client = TestClient(app, client=("127.0.0.1", 50000))

    resp = client.get("/api/v1/workspace")
    assert resp.status_code == 200
    body = resp.json()
    assert body["workspace_root"] is None
    assert body["source"] == "none"
    assert "sandbox" in body

    bad_resp = client.put("/api/v1/workspace", json={"workspace_root": "/"})
    assert bad_resp.status_code == 422

    val_resp = client.post("/api/v1/workspace/validate", json={"workspace_root": str(project)})
    assert val_resp.status_code == 200
    assert val_resp.json()["valid"] is True
    assert client.get("/api/v1/workspace").json()["workspace_root"] is None

    set_resp = client.put(
        "/api/v1/workspace",
        json={"workspace_root": str(project), "chat_id": 77},
    )
    assert set_resp.status_code == 200
    assert set_resp.json()["workspace_root"] == str(project.resolve())
    assert set_resp.json()["source"] == "chat"

    other_resp = client.get("/api/v1/workspace", params={"chat_id": 78})
    assert other_resp.status_code == 200
    assert other_resp.json()["workspace_root"] is None

    del_resp = client.delete("/api/v1/workspace", params={"chat_id": 77})
    assert del_resp.status_code == 200
    assert del_resp.json()["workspace_root"] is None


def test_workspace_root_rejects_state_dir_and_reloads_external_updates(monkeypatch, tmp_path: Path):
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    state_file = state_dir / "ws.json"
    monkeypatch.setenv("GEIST_WORKSPACE_STATE_PATH", str(state_file))
    monkeypatch.setenv("GEIST_WORKSPACE_ROOT", "/etc")
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)

    with pytest.raises(ValueError, match="state directory"):
        validate_workspace_root(str(state_dir))

    proj_a = tmp_path / "proj_a"
    proj_b = tmp_path / "proj_b"
    proj_a.mkdir()
    proj_b.mkdir()

    worker_one = WorkspaceRootRegistry()
    worker_two = WorkspaceRootRegistry()
    assert worker_one.resolve_workspace_root(1) == (None, "none")

    worker_one.set_workspace_root(1, str(proj_a), chat_id=5)
    assert worker_two.resolve_workspace_root(1, chat_id=5) == (str(proj_a.resolve()), "chat")

    worker_two.set_workspace_root(1, str(proj_b), chat_id=5)
    assert worker_one.resolve_workspace_root(1, chat_id=5) == (str(proj_b.resolve()), "chat")


def test_per_chat_workspace_root_forces_per_call_approval_over_docker_defaults(
    monkeypatch, tmp_path: Path
):
    monkeypatch.delenv("GEIST_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    monkeypatch.setenv("GEIST_EXEC_BACKEND", "docker")

    project = tmp_path / "host_proj"
    project.mkdir()

    registry = build_default_tool_registry()
    bound_ctx = ToolContext(
        workspace_id=1,
        chat_id=12,
        run_id="r-docker-override",
        workspace_root=str(project),
        permission_mode="auto_approve",
    )

    for tool_name in ("terminal.run", "workspace.write_file", "workspace.edit_file"):
        definition = registry.get(tool_name, bound_ctx)
        assert definition is not None
        assert definition.requires_approval is True
        assert definition.requires_per_call_approval is True
        assert definition.allows_standing_grant is False

    terminal_def = registry.get("terminal.run", bound_ctx)
    assert terminal_def is not None
    assert terminal_def.source_adapter == "execution.native_sandbox"


def test_per_chat_workspace_root_works_with_default_auto_fallback(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("GEIST_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    monkeypatch.delenv("GEIST_EXEC_BACKEND", raising=False)

    project = tmp_path / "auto_proj"
    project.mkdir()

    with patch("app.services.execution.factory.find_container_runtime", return_value=None):
        registry = build_default_tool_registry()

    empty_ctx = ToolContext(workspace_id=1, chat_id=1, run_id="r-empty")
    empty_names = {tool.name for tool in registry.definitions_for_context(empty_ctx)}
    assert "terminal.run" in empty_names
    assert "workspace.read_file" not in empty_names

    bound_ctx = ToolContext(
        workspace_id=1,
        chat_id=1,
        run_id="r-bound",
        workspace_root=str(project),
        permission_mode="auto_approve",
    )
    bound_names = {tool.name for tool in registry.definitions_for_context(bound_ctx)}
    assert "workspace.read_file" in bound_names
    assert "terminal.run" in bound_names
    terminal_def = registry.get("terminal.run", bound_ctx)
    assert terminal_def is not None
    assert terminal_def.source_adapter == "execution.native_sandbox"
    assert terminal_def.requires_per_call_approval is True

