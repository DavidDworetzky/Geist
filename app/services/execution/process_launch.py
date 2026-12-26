"""Build interactive commands using the selected execution environment's boundaries."""

from __future__ import annotations

import os
import shlex
import signal
import subprocess  # nosec B404 - approved execution environments only
import sys
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from tempfile import TemporaryDirectory

from app.services.execution.base import ExecutionEnvironment
from app.services.execution.docker import DockerExecutionEnvironment, build_docker_run_args
from app.services.execution.hardline import detect_hardline_command
from app.services.execution.local import LocalExecutionEnvironment, scrub_environment
from app.services.execution.sandbox import (
    NativeSandboxExecutionEnvironment,
    build_linux_bwrap_args,
    build_macos_seatbelt_profile,
)


class ProcessError(ValueError):
    """Safe error for the local operator or calling model."""


def supported(environment: ExecutionEnvironment | None) -> bool:
    if isinstance(environment, DockerExecutionEnvironment):
        return environment.is_available()
    if isinstance(environment, NativeSandboxExecutionEnvironment):
        return sys.platform != "win32" and environment.is_available()
    if isinstance(environment, LocalExecutionEnvironment):
        # Windows has no local shell fallback in the synchronous runner.
        return (
            sys.platform != "win32"
            or os.getenv("GEIST_EXEC_BACKEND", "").strip().lower() == "local"
        )
    return False


@dataclass
class Launch:
    argv: list[str]
    cwd: str | None
    env: dict[str, str]
    container: str | None = None


def prepare(
    environment: ExecutionEnvironment, command: str, handle: str, lifetime: int, stack: ExitStack
) -> Launch:
    if (
        not command.strip()
        or len(command) > 4096
        or "\0" in command
        or detect_hardline_command(command)
    ):
        raise ProcessError("Command blocked by terminal policy.")
    if not supported(environment):
        raise ProcessError("This execution backend cannot host managed jobs.")
    env = scrub_environment(dict(os.environ))
    if isinstance(environment, DockerExecutionEnvironment):
        runtime = environment.runtime()
        if not runtime:
            raise ProcessError("The container runtime is unavailable.")
        container = f"geist-job-{handle}"
        # A private container and an internal deadline prevent a lost CLI
        # connection from leaving an unbounded background command.
        args = build_docker_run_args(
            image=environment.image,
            network=environment.network,
            workspace=environment.workspace,
            container_name=container,
            command=(
                "export HOME=/tmp XDG_CACHE_HOME=/tmp; "
                f"exec timeout --foreground --kill-after=1 {lifetime} bash -c {shlex.quote(command)}"
            ),
        )
        args.insert(1, "--interactive")
        return Launch([runtime, *args], None, env, container)
    if isinstance(environment, LocalExecutionEnvironment):
        if sys.platform == "win32":
            cmd = os.path.join(os.environ["SYSTEMROOT"], "System32", "cmd.exe")
            return Launch([cmd, "/d", "/s", "/c", command], environment.workdir, env)
        return Launch(["bash", "-c", command], environment.workdir, env)
    if isinstance(environment, NativeSandboxExecutionEnvironment):
        caps = environment.capabilities()
        temp = stack.enter_context(TemporaryDirectory(prefix="geist-job-"))
        env.update(HOME=temp, TMPDIR=temp, XDG_CACHE_HOME=temp)
        binary = str(caps["binary"])
        if caps["platform"] == "darwin":
            profile = build_macos_seatbelt_profile(
                environment.workdir, temp, network=environment.network
            )
            argv = [binary, "-p", profile, "/bin/bash", "-c", command]
        elif caps["platform"] == "linux":
            argv = [
                binary,
                *build_linux_bwrap_args(
                    environment.workdir, temp, command, network=environment.network
                ),
            ]
        else:
            raise ProcessError("Native sandbox is unavailable.")
        return Launch(argv, environment.workdir, env)
    raise ProcessError("Unsupported terminal backend.")


def _remove_container(launch: Launch) -> bool:
    try:
        runtime, name = launch.argv[0], launch.container
        assert name
        result = subprocess.run(  # nosec B603 - internal random name only
            [runtime, "rm", "--force", name],
            env=launch.env,
            timeout=3,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if result.returncode == 0:
            return True
        # --rm may have won the race. A failed daemon probe is not proof of cleanup.
        check = subprocess.run(  # nosec B603 - internal random name only
            [runtime, "ps", "-aq", "--filter", f"name=^{name}$"],
            env=launch.env,
            timeout=2,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        return check.returncode == 0 and not check.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return False


def spawn(launch: Launch) -> tuple[subprocess.Popen[bytes], Callable[[], bool]]:
    if sys.platform == "win32":
        from app.services.execution.windows_job import spawn_in_job

        process, stop = spawn_in_job(launch.argv, launch.cwd, launch.env)
    else:
        process = subprocess.Popen(  # nosec B603 - command passed through the selected backend
            launch.argv,
            cwd=launch.cwd,
            env=launch.env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            start_new_session=True,
        )

        def stop() -> bool:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                return False
            return True

    def cleanup() -> bool:
        stopped = stop()
        if launch.container:
            return _remove_container(launch) and stopped
        return stopped

    return process, cleanup
