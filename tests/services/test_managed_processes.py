import json
import os
import shlex
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from dataclasses import replace

import pytest

from agents.models.tool_calling import InvocationApproval, ToolCall, ToolContext
from app.services.agent_permissions import AgentPermissions
from app.services.coding_workspace import CodingWorkspace
from app.services.execution import process_tools, processes
from app.services.execution.docker import DockerExecutionEnvironment
from app.services.execution.local import LocalExecutionEnvironment
from app.services.execution.process_launch import ProcessError, prepare
from app.services.execution.process_tools import ManagedTerminalSource
from app.services.execution.processes import MAX_LOG_BYTES, Owner, ProcessManager
from app.services.execution.sandbox import NativeSandboxExecutionEnvironment
from app.services.task_policy import TaskPolicy
from app.services.tool_registry import ToolRegistry


@pytest.fixture
def terminal(monkeypatch, tmp_path):
    monkeypatch.setenv("GEIST_EXEC_BACKEND", "local")
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    monkeypatch.delenv("GEIST_WORKSPACE_ROOT", raising=False)
    monkeypatch.setenv("GEIST_WORKSPACE_STATE_PATH", str(tmp_path / "state" / "state.json"))
    monkeypatch.setattr(processes, "require_chat", lambda *args: None)
    manager = ProcessManager()
    monkeypatch.setattr(processes, "process_manager", manager)
    monkeypatch.setattr(process_tools, "process_manager", manager)
    yield manager
    assert manager.shutdown() == {"active": 0, "orphaned": 0}


def command(code):
    argv = [sys.executable, "-I", "-S", "-u", "-c", code]
    return subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)


def await_output(manager, owner, handle, text):
    deadline = time.monotonic() + 6
    while time.monotonic() < deadline:
        status = manager.poll(owner, handle, 0.05)
        if text in status["output"]:
            return status
        if status["state"] != "running":
            break
    pytest.fail(f"Missing {text!r} in {status!r}")


def test_owned_progress_input_wait_and_termination(terminal):
    owner = Owner(2, 17, "")
    source = "import time; print('ready'); print('received',input()); time.sleep(60)"
    job = terminal.start(owner, "run", LocalExecutionEnvironment(), command(source), 30, None)
    handle = job["handle"]
    assert await_output(terminal, owner, handle, "ready")["state"] == "running"
    for stranger in [Owner(2, 18, ""), Owner(3, 17, ""), Owner(2, 17, "wrong-root")]:
        assert terminal.jobs(stranger) == []
        with pytest.raises(ProcessError):
            terminal.poll(stranger, handle)
        with pytest.raises(ProcessError):
            terminal.send(stranger, handle, "x\n")
        with pytest.raises(ProcessError):
            terminal.terminate(stranger, handle)
    terminal.send(owner, handle, "sample\n")
    await_output(terminal, owner, handle, "received sample")
    assert terminal.status()["active"] == 1
    assert terminal.terminate(owner, handle)["state"] == "terminated"
    assert terminal.status() == {"active": 0, "orphaned": 0}


def test_bounded_output_eof_timeout_and_input(terminal):
    owner = Owner(2, 17, "")
    source = "import sys; print('a'*100000); print('marker'); print(sys.stdin.read())"
    job = terminal.start(owner, "run", LocalExecutionEnvironment(), command(source), 20, None)
    handle = job["handle"]
    seen = await_output(terminal, owner, handle, "marker")
    assert seen["truncated"] and len(seen["output"]) <= MAX_LOG_BYTES
    with pytest.raises(ProcessError):
        terminal.send(owner, handle, "a" * 4097)
    terminal.send(owner, handle, "goodbye", eof=True)
    done = terminal.poll(owner, handle, 4)
    assert done["state"] == "exited" and done["exit_code"] == 0
    assert "goodbye" in done["output"]
    timeout = terminal.start(owner, "run", LocalExecutionEnvironment(), command("input()"), 1, None)
    assert terminal.poll(owner, timeout["handle"], 5)["state"] == "timed_out"


def test_cancel_root_switch_shutdown_and_restart(terminal, tmp_path):
    owner = Owner(2, 17, "")
    cancellation = threading.Event()
    env = LocalExecutionEnvironment()
    job = terminal.start(owner, "run", env, command("input()"), 20, cancellation)
    cancellation.set()
    assert terminal.poll(owner, job["handle"], 5)["state"] == "cancelled"
    active = terminal.start(owner, "other", env, command("input()"), 20, None)
    processes.workspace_root_registry.set_workspace_root(2, str(tmp_path), chat_id=17)
    with pytest.raises(ProcessError):
        terminal.poll(owner, active["handle"], 5)
    assert terminal.jobs(owner) == []
    processes.workspace_root_registry.set_workspace_root(2, None, chat_id=17)
    job = terminal.start(owner, "quit", env, command("input()"), 20, None)
    assert terminal.shutdown() == {"active": 0, "orphaned": 0}
    with pytest.raises(ProcessError):
        terminal.start(owner, "stale", env, command("input()"), 20, None)
    terminal.startup()
    assert terminal.jobs(owner) == []
    with pytest.raises(ProcessError):
        terminal.poll(owner, job["handle"])


@pytest.mark.parametrize("replacement", [False, True])
def test_watcher_revokes_a_removed_or_replaced_project(terminal, tmp_path, replacement):
    root = tmp_path / "active"
    root.mkdir()
    processes.workspace_root_registry.set_workspace_root(2, str(root), chat_id=17)
    owner = Owner.current(2, 17)
    source = "import time; print('ready'); time.sleep(30)"
    job = terminal.start(owner, "run", LocalExecutionEnvironment(), command(source), 20, None)
    await_output(terminal, owner, job["handle"], "ready")
    root.rename(tmp_path / "moved")
    if replacement:
        root.mkdir()
    deadline = time.monotonic() + 5
    while terminal.status()["active"] and time.monotonic() < deadline:
        time.sleep(0.05)
    assert terminal.status() == {"active": 0, "orphaned": 0}
    assert terminal.jobs(owner) == []
    with pytest.raises(ProcessError):
        terminal.poll(owner, job["handle"])


def test_registry_requires_fresh_approval_and_obeys_task_policy(terminal):
    registry = ToolRegistry()
    registry.add_source(ManagedTerminalSource(CodingWorkspace(LocalExecutionEnvironment())))
    context = ToolContext(
        workspace_id=2,
        chat_id=17,
        run_id="live",
        permission_mode="auto_approve",
        local_operator=True,
        operator_capabilities=frozenset({"tools.execute"}),
        task_policy=TaskPolicy(lambda _: AgentPermissions(mode="auto_approve")),
    )
    assert not registry.catalog(replace(context, local_operator=False))
    assert not registry.catalog(replace(context, disabled_tools=frozenset({"terminal.run"})))
    assert not registry.catalog(
        replace(context, task_policy=replace(context.task_policy, unattended=True))
    )
    call = ToolCall.create("terminal.start", {"command": command("print(input())")})
    assert registry.execute(call, context).error == "approval_required"
    approved = replace(context, invocation_approval=InvocationApproval(call))
    result = registry.execute(call, approved)
    assert result.status == "succeeded"
    assert registry.execute(call, approved).error == "approval_required"
    handle = json.loads(result.content)["handle"]
    send = ToolCall.create("terminal.input", {"handle": handle, "text": "approved\n"})
    assert registry.execute(send, context).error == "approval_required"
    disabled = AgentPermissions(mode="auto_approve", disabled_tools=frozenset({"terminal.start"}))
    revoked = replace(
        context,
        invocation_approval=InvocationApproval(send),
        task_policy=TaskPolicy(lambda _: disabled),
    )
    assert registry.execute(send, revoked).error == "workspace_unavailable"
    result = registry.execute(send, replace(context, invocation_approval=InvocationApproval(send)))
    assert result.status == "succeeded"
    wait = ToolCall.create("terminal.wait", {"handle": handle})
    done = json.loads(registry.execute(wait, context).content)
    assert done["exit_code"] == 0 and "approved" in done["output"]
    registry.shutdown()


def test_backend_selection_and_blocked_commands(terminal, tmp_path):
    with ExitStack() as stack:
        with pytest.raises(ProcessError):
            prepare(LocalExecutionEnvironment(), "git reset --hard", "1", 10, stack)
        sandbox = NativeSandboxExecutionEnvironment(str(tmp_path), platform_name="win32")
        with pytest.raises(ProcessError):
            prepare(sandbox, "echo example", "1", 10, stack)
        container = DockerExecutionEnvironment(runtime_path="docker")
        launch = prepare(container, "echo example", "abc", 600, stack)
        assert launch.argv[:3] == ["docker", "run", "--interactive"]
        assert "--read-only" in launch.argv and "--cap-drop" in launch.argv
        assert launch.argv[launch.argv.index("--network") + 1] == "none"
        assert launch.container == "geist-job-abc" and "timeout " in launch.argv[-1]


def test_shutdown_terminates_inheriting_descendants_and_rejects_late_start(terminal):
    owner = Owner(2, 17, "")
    child = (
        "import subprocess,sys,time; "
        "subprocess.Popen([sys.executable,'-I','-S','-c','import time;time.sleep(60)']); "
        "print('child started');time.sleep(60)"
    )
    job = terminal.start(owner, "run", LocalExecutionEnvironment(), command(child), 20, None)
    await_output(terminal, owner, job["handle"], "child started")
    # The inherited output pipe stays open until both parent and descendant stop.
    assert terminal.shutdown() == {"active": 0, "orphaned": 0}
    with pytest.raises(ProcessError):
        terminal.start(owner, "late", LocalExecutionEnvironment(), command("input()"), 20, None)
