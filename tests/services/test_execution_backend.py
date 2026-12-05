from unittest.mock import patch

import pytest

from app.services.execution.base import (
    MAX_COMMAND_TIMEOUT_SECONDS,
    ExecutionResult,
    clamp_timeout,
    truncate_output,
)
from app.services.execution.docker import (
    DEFAULT_IMAGE,
    DockerExecutionEnvironment,
    build_docker_run_args,
)
from app.services.execution.factory import create_execution_environment
from app.services.execution.hardline import detect_hardline_command
from app.services.execution.local import LocalExecutionEnvironment, scrub_environment
from app.services.tool_registry import build_default_tool_registry


# ---------------------------------------------------------------------------
# base helpers


def test_clamp_timeout_bounds():
    assert clamp_timeout(None) == 30
    assert clamp_timeout(0) == 1
    assert clamp_timeout(15) == 15
    assert clamp_timeout(10_000) == MAX_COMMAND_TIMEOUT_SECONDS


def test_truncate_output_marks_dropped_content():
    text, truncated = truncate_output("x" * 50, limit=20)
    assert truncated is True
    assert text.endswith("[output truncated]")
    assert len(text) == 20

    text, truncated = truncate_output("short")
    assert truncated is False
    assert text == "short"


# ---------------------------------------------------------------------------
# hardline floor


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf /",
        "sudo rm -fr /*",
        "mkfs.ext4 /dev/sda1",
        "dd if=/dev/zero of=/dev/sda",
        "shutdown -h now",
        "reboot",
        ":(){ :|:& };:",
        "kill -9 -1",
        "echo hi; rm -rf /",
        "echo done > /dev/sda",
        "rm -rf .",
        "rm -rf /workspace",
        "rm -rf /workspace/",
        "git reset --hard HEAD~1",
        "git clean -fdx",
        "git checkout -- .",
        "git restore .",
    ],
)
def test_hardline_blocks_unrecoverable_commands(command):
    assert detect_hardline_command(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "ls -la",
        "rm -rf ./build",
        "rm -rf /tmp/scratch",
        "echo 'rm -rf /' is dangerous",
        "ddgr search",
        "mkdir -p /tmp/x && rm -r /tmp/x",
    ],
)
def test_hardline_allows_ordinary_commands(command):
    assert detect_hardline_command(command) is None


# ---------------------------------------------------------------------------
# local backend


def test_local_runs_command_and_captures_output():
    env = LocalExecutionEnvironment()
    result = env.run("echo hello && echo err >&2 && exit 3")
    assert result.exit_code == 3
    assert result.stdout.strip() == "hello"
    assert result.stderr.strip() == "err"
    assert env.is_sandboxed is False


def test_local_blocks_hardline_before_execution():
    env = LocalExecutionEnvironment()
    result = env.run("rm -rf /")
    assert result.exit_code == 126
    assert "BLOCKED" in result.stderr


def test_local_times_out():
    env = LocalExecutionEnvironment()
    result = env.run("sleep 5", timeout_seconds=1)
    assert result.timed_out is True
    assert result.exit_code == 124


def test_local_scrubs_credentials_from_child_env():
    env = LocalExecutionEnvironment()
    with patch.dict(
        "os.environ",
        {"OPENAI_API_KEY": "sk-secret", "MY_TOKEN": "t", "HARMLESS_VAR": "ok"},
    ):
        result = env.run("echo openai=${OPENAI_API_KEY:-unset} plain=${HARMLESS_VAR:-unset}")
    assert "openai=unset" in result.stdout
    assert "plain=ok" in result.stdout


def test_scrub_environment_name_matching():
    scrubbed = scrub_environment(
        {
            "AWS_SECRET_ACCESS_KEY": "x",
            "DATABASE_URL": "postgres://",
            "GITHUB_TOKEN": "x",
            "PASSWORD": "x",
            "PATH": "/usr/bin",
            "LANG": "C",
        }
    )
    assert set(scrubbed) == {"PATH", "LANG"}


# ---------------------------------------------------------------------------
# docker backend (no runtime required: assert on constructed argv)


def test_docker_run_args_hardening_posture():
    args = build_docker_run_args(image=DEFAULT_IMAGE, command="echo hi")
    joined = " ".join(args)
    assert args[:2] == ["run", "--rm"]
    assert "--cap-drop ALL" in joined
    assert "--read-only" in args
    assert "no-new-privileges" in joined
    assert "--user 65534:65534" in joined
    assert "--network none" in joined
    assert "--pids-limit 256" in joined
    assert "/workspace:rw,nosuid,size=256m,mode=0777" in joined
    assert "--volume" not in joined
    assert args[-4:] == [DEFAULT_IMAGE, "bash", "-c", "echo hi"]


def test_docker_run_args_workspace_mount_replaces_tmpfs():
    args = build_docker_run_args(image=DEFAULT_IMAGE, command="ls", workspace="/home/user/project")
    joined = " ".join(args)
    assert "--mount type=bind,source=/home/user/project,target=/workspace" in joined
    assert "/workspace:rw,nosuid" not in joined


def test_docker_run_args_network_opt_in():
    args = build_docker_run_args(image=DEFAULT_IMAGE, command="curl x", network=True)
    assert "--network" not in args


def test_docker_sandbox_posture_flips_with_workspace(tmp_path):
    sandboxed = DockerExecutionEnvironment()
    assert sandboxed.is_sandboxed is True
    host_reaching = DockerExecutionEnvironment(workspace=str(tmp_path))
    assert host_reaching.is_sandboxed is False
    assert host_reaching.has_host_access is True


def test_docker_network_or_workspace_requires_per_call_approval(tmp_path):
    assert DockerExecutionEnvironment().requires_per_call_approval is False
    assert DockerExecutionEnvironment(network=True).requires_per_call_approval is True
    assert DockerExecutionEnvironment(workspace=str(tmp_path)).requires_per_call_approval is True


def test_host_mounted_docker_blocks_hardline_before_runtime(tmp_path):
    env = DockerExecutionEnvironment(
        workspace=str(tmp_path),
        runtime_path="/usr/bin/docker",
    )
    with patch("subprocess.run") as mock_run:
        result = env.run("git reset --hard")

    assert result.exit_code == 126
    assert "BLOCKED" in result.stderr
    mock_run.assert_not_called()


def test_docker_reports_missing_runtime():
    env = DockerExecutionEnvironment(runtime_path=None)
    with patch("app.services.execution.docker.find_container_runtime", return_value=None):
        result = env.run("echo hi")
    assert result.exit_code == 127
    assert "container runtime" in result.stderr


def test_docker_run_invokes_runtime_with_bounded_command():
    env = DockerExecutionEnvironment(runtime_path="/usr/bin/docker")
    with (
        patch("subprocess.Popen") as mock_run,
        patch(
            "app.services.execution.docker.capture_process",
            return_value=ExecutionResult(0, "hi\n", "", 0.1),
        ) as capture,
    ):
        result = env.run("echo hi", timeout_seconds=10)

    assert result.exit_code == 0
    assert result.stdout == "hi\n"
    argv = mock_run.call_args.args[0]
    assert argv[0] == "/usr/bin/docker"
    assert argv[-1].startswith(
        "export HOME=/tmp XDG_CACHE_HOME=/tmp; timeout --kill-after=1 10 bash -c "
    )
    assert capture.call_args.args[1] == 30  # command bound + overhead
    assert mock_run.call_args.kwargs["bufsize"] == 0


def test_docker_inner_timeout_maps_to_timed_out():
    env = DockerExecutionEnvironment(runtime_path="/usr/bin/docker")
    with (
        patch("subprocess.Popen"),
        patch(
            "app.services.execution.docker.capture_process",
            return_value=ExecutionResult(124, "", "", 0.1),
        ),
    ):
        result = env.run("sleep 999", timeout_seconds=1)
    assert result.timed_out is True
    assert result.exit_code == 124


# ---------------------------------------------------------------------------
# factory


def test_factory_auto_detects_container_runtime_by_default(monkeypatch):
    monkeypatch.delenv("GEIST_EXEC_BACKEND", raising=False)
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    monkeypatch.delenv("GEIST_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("GEIST_EXEC_RUNTIME", raising=False)
    with (
        patch(
            "app.services.execution.factory.find_container_runtime",
            return_value="/usr/bin/docker",
        ) as mock_find,
        patch(
            "app.services.execution.docker.is_container_daemon_responsive",
            return_value=True,
        ) as mock_probe,
    ):
        env = create_execution_environment()
    mock_find.assert_called_once()
    mock_probe.assert_called_once_with("/usr/bin/docker")
    assert isinstance(env, DockerExecutionEnvironment)
    assert env.is_sandboxed is True
    assert env.workspace is None
    assert env.require_running_daemon is True


@pytest.mark.parametrize("backend_value", [None, "auto"])
def test_factory_falls_back_to_local_when_no_container_runtime_found(monkeypatch, backend_value):
    if backend_value is None:
        monkeypatch.delenv("GEIST_EXEC_BACKEND", raising=False)
    else:
        monkeypatch.setenv("GEIST_EXEC_BACKEND", backend_value)
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    monkeypatch.delenv("GEIST_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("GEIST_EXEC_RUNTIME", raising=False)
    with patch("app.services.execution.factory.find_container_runtime", return_value=None):
        env = create_execution_environment()
    assert isinstance(env, LocalExecutionEnvironment)
    assert env.is_sandboxed is False
    assert env.requires_per_call_approval is True
    assert env.workdir is None


def test_factory_falls_back_to_local_when_container_daemon_stopped(monkeypatch):
    monkeypatch.delenv("GEIST_EXEC_BACKEND", raising=False)
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    monkeypatch.delenv("GEIST_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("GEIST_EXEC_RUNTIME", raising=False)
    with (
        patch(
            "app.services.execution.factory.find_container_runtime",
            return_value="/usr/bin/docker",
        ),
        patch(
            "app.services.execution.docker.is_container_daemon_responsive",
            return_value=False,
        ),
    ):
        env = create_execution_environment()
    assert isinstance(env, LocalExecutionEnvironment)
    assert env.is_sandboxed is False
    assert env.requires_per_call_approval is True


@pytest.mark.parametrize("disabled_value", ["off", "none", "disabled", "false", "0"])
def test_factory_explicit_off_disables_even_with_invalid_workspace_and_runtime(
    monkeypatch, tmp_path, disabled_value
):
    monkeypatch.setenv("GEIST_EXEC_BACKEND", disabled_value)
    monkeypatch.setenv("GEIST_WORKSPACE_ROOT", str(tmp_path / "missing-dir"))
    with patch(
        "app.services.execution.factory.find_container_runtime",
        return_value="/usr/bin/docker",
    ) as mock_find:
        assert create_execution_environment() is None
    mock_find.assert_not_called()


def test_factory_unknown_backend_disables(monkeypatch):
    monkeypatch.setenv("GEIST_EXEC_BACKEND", "warpdrive")
    assert create_execution_environment() is None


def test_factory_builds_docker_with_options(monkeypatch, tmp_path):
    monkeypatch.setenv("GEIST_EXEC_BACKEND", "docker")
    monkeypatch.setenv("GEIST_EXEC_DOCKER_IMAGE", "alpine:3")
    monkeypatch.setenv("GEIST_EXEC_DOCKER_NETWORK", "true")
    monkeypatch.setenv("GEIST_EXEC_WORKSPACE", str(tmp_path))
    env = create_execution_environment()
    assert isinstance(env, DockerExecutionEnvironment)
    assert env.image == "alpine:3"
    assert env.network is True
    assert env.workspace == str(tmp_path)
    assert env.is_sandboxed is False


def test_factory_builds_local(monkeypatch):
    monkeypatch.setenv("GEIST_EXEC_BACKEND", "local")
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    env = create_execution_environment()
    assert isinstance(env, LocalExecutionEnvironment)


# ---------------------------------------------------------------------------
# registry wiring


def test_registry_omits_terminal_tool_when_backend_disabled(monkeypatch, tmp_path):
    monkeypatch.setenv("GEIST_EXEC_BACKEND", "off")
    monkeypatch.setenv("GEIST_MARKDOWN_ROOT", str(tmp_path))
    registry = build_default_tool_registry()
    assert registry.get("terminal.run") is None


def test_registry_falls_back_to_host_terminal_when_no_container_runtime(monkeypatch, tmp_path):
    from agents.models.tool_calling import InvocationApproval, ToolCall, ToolContext

    monkeypatch.delenv("GEIST_EXEC_BACKEND", raising=False)
    monkeypatch.delenv("GEIST_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    monkeypatch.setenv("GEIST_MARKDOWN_ROOT", str(tmp_path))
    with patch("app.services.execution.factory.find_container_runtime", return_value=None):
        registry = build_default_tool_registry()
    definition = registry.get("terminal.run")
    assert definition is not None
    assert definition.source_adapter == "execution.local"
    assert definition.requires_approval is True
    assert definition.requires_per_call_approval is True
    assert definition.allows_standing_grant is False

    context = ToolContext(workspace_id=1, chat_id=None, run_id="test")
    names = {tool.name for tool in registry.definitions_for_context(context)}
    assert "terminal.run" in names
    assert "workspace.write_file" not in names

    call = ToolCall.create("terminal.run", {"command": "echo fallback-ok"})
    approved = ToolContext(
        workspace_id=1,
        chat_id=None,
        run_id="test",
        invocation_approval=InvocationApproval(call),
    )
    result = registry.execute(call, approved)
    assert result.status == "succeeded"
    assert "fallback-ok" in result.content


def test_registry_falls_back_to_host_terminal_when_daemon_stopped(monkeypatch, tmp_path):
    from agents.models.tool_calling import ToolContext

    monkeypatch.delenv("GEIST_EXEC_BACKEND", raising=False)
    monkeypatch.delenv("GEIST_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    monkeypatch.setenv("GEIST_MARKDOWN_ROOT", str(tmp_path))
    with (
        patch(
            "app.services.execution.factory.find_container_runtime", return_value="/usr/bin/docker"
        ),
        patch("app.services.execution.docker.is_container_daemon_responsive", return_value=False),
    ):
        registry = build_default_tool_registry()
    definition = registry.get("terminal.run")
    assert definition is not None
    assert definition.source_adapter == "execution.local"
    assert definition.requires_approval is True
    assert definition.requires_per_call_approval is True

    context = ToolContext(workspace_id=1, chat_id=None, run_id="test")
    names = {tool.name for tool in registry.definitions_for_context(context)}
    assert "terminal.run" in names
    assert "workspace.write_file" not in names


def test_registry_sandboxed_docker_tool_needs_no_approval(monkeypatch, tmp_path):
    monkeypatch.setenv("GEIST_EXEC_BACKEND", "docker")
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    monkeypatch.setenv("GEIST_MARKDOWN_ROOT", str(tmp_path))
    registry = build_default_tool_registry()
    definition = registry.get("terminal.run")
    assert definition is not None
    assert definition.requires_approval is False
    assert definition.requires_per_call_approval is False
    assert definition.enabled_by_default is True
    assert definition.side_effect == "process"


def test_registry_host_reaching_backends_require_approval(monkeypatch, tmp_path):
    monkeypatch.setenv("GEIST_MARKDOWN_ROOT", str(tmp_path))
    monkeypatch.setenv("GEIST_WORKSPACE_ROOT", str(tmp_path))

    monkeypatch.setenv("GEIST_EXEC_BACKEND", "local")
    local_definition = build_default_tool_registry().get("terminal.run")
    assert local_definition.requires_approval is True
    assert local_definition.requires_per_call_approval is True

    monkeypatch.setenv("GEIST_EXEC_BACKEND", "docker")
    monkeypatch.setenv("GEIST_EXEC_WORKSPACE", str(tmp_path))
    mounted_definition = build_default_tool_registry().get("terminal.run")
    assert mounted_definition.requires_approval is True
    assert mounted_definition.requires_per_call_approval is True


def test_registry_networked_docker_requires_per_call_approval(monkeypatch, tmp_path):
    monkeypatch.setenv("GEIST_MARKDOWN_ROOT", str(tmp_path))
    monkeypatch.setenv("GEIST_EXEC_BACKEND", "docker")
    monkeypatch.setenv("GEIST_EXEC_DOCKER_NETWORK", "true")
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)

    definition = build_default_tool_registry().get("terminal.run")
    assert definition.requires_approval is True
    assert definition.requires_per_call_approval is True


# ---------------------------------------------------------------------------
# runtime pinning (podman as opt-in sandbox runtime)


def test_find_runtime_prefers_pinned_name_on_path():
    from app.services.execution.docker import find_container_runtime

    with patch("shutil.which", side_effect=lambda name: f"/usr/bin/{name}"):
        assert find_container_runtime("podman") == "/usr/bin/podman"


def test_find_runtime_pinned_missing_fails_closed():
    from app.services.execution.docker import find_container_runtime

    with patch("shutil.which", return_value=None), patch("os.path.isfile", return_value=False):
        # A pinned-but-missing runtime must NOT fall back to docker.
        assert find_container_runtime("podman") is None


def test_find_runtime_accepts_absolute_binary_path():
    from app.services.execution.docker import find_container_runtime

    with (
        patch("shutil.which", return_value=None),
        patch("os.path.isfile", return_value=True),
        patch("os.access", return_value=True),
    ):
        assert find_container_runtime("/opt/podman/bin/podman") == "/opt/podman/bin/podman"


def test_factory_podman_backend_pins_podman(monkeypatch):
    monkeypatch.setenv("GEIST_EXEC_BACKEND", "podman")
    monkeypatch.delenv("GEIST_EXEC_RUNTIME", raising=False)
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    env = create_execution_environment()
    assert isinstance(env, DockerExecutionEnvironment)
    assert env.runtime_preference == "podman"
    assert env.is_sandboxed is True


def test_factory_runtime_env_overrides_backend_alias(monkeypatch):
    monkeypatch.setenv("GEIST_EXEC_BACKEND", "podman")
    monkeypatch.setenv("GEIST_EXEC_RUNTIME", "/opt/podman/bin/podman")
    env = create_execution_environment()
    assert env.runtime_preference == "/opt/podman/bin/podman"

    monkeypatch.setenv("GEIST_EXEC_BACKEND", "docker")
    monkeypatch.setenv("GEIST_EXEC_RUNTIME", "podman")
    env = create_execution_environment()
    assert env.runtime_preference == "podman"


def test_environment_runtime_uses_preference():
    env = DockerExecutionEnvironment(runtime_preference="podman")
    with patch(
        "app.services.execution.docker.find_container_runtime",
        return_value="/usr/bin/podman",
    ) as mock_find:
        assert env.runtime() == "/usr/bin/podman"
    mock_find.assert_called_once_with("podman")
