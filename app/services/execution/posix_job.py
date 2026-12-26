"""Own a terminal process group independently of the Geist server's lifetime."""

from __future__ import annotations

import json
import os
import selectors
import signal
import socket
import subprocess  # nosec B404 - only the previously approved backend argv
import sys
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path


_START_TIMEOUT = 5
_MAX_LAUNCH = 1024 * 1024


def _guard_command(fd: int) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "--terminal-guard", str(fd)]
    return [sys.executable, "-I", "-S", str(Path(__file__).resolve()), str(fd)]


def spawn_in_job(
    argv: list[str], cwd: str | None, env: dict[str, str], lifetime: int
) -> tuple[subprocess.Popen[bytes], Callable[[], bool]]:
    # Only Geist owns the writing end. An abrupt exit closes it even if the
    # terminal doesn't consume stdin or its descendants keep stdio open.
    control, guard = socket.socketpair()
    process = None
    try:
        with guard:
            process = subprocess.Popen(  # nosec B603 - fixed private guard entry point
                _guard_command(guard.fileno()),
                pass_fds=(guard.fileno(),),
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=0,
                start_new_session=True,
            )
        control.settimeout(_START_TIMEOUT)
        control.sendall(json.dumps([argv, cwd, lifetime]).encode("ascii") + b"\n")
        if control.recv(1) != b"R":
            raise OSError("Unable to start the terminal guard.")
    except BaseException:
        control.close()
        if process:
            if process.stdin:
                process.stdin.close()
            if process.stdout:
                process.stdout.close()
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=2)
        raise

    def stop() -> bool:
        with control:
            with suppress(OSError):
                control.shutdown(socket.SHUT_WR)
            try:
                return control.recv(1) == b"K"
            except OSError:
                return False

    return process, stop


def _kill_group(pid: int) -> None:
    if sys.platform == "win32":
        raise OSError("POSIX process groups are unavailable.")
    with suppress(ProcessLookupError):
        os.killpg(pid, signal.SIGKILL)


def _supervise(control: socket.socket) -> int:
    control.settimeout(_START_TIMEOUT)
    with control.makefile("rb") as stream:
        request = stream.readline(_MAX_LAUNCH)
    if not request.endswith(b"\n"):
        return 1
    argv, cwd, lifetime = json.loads(request)
    if not (
        isinstance(argv, list)
        and argv
        and all(isinstance(arg, str) for arg in argv)
        and (cwd is None or isinstance(cwd, str))
        and isinstance(lifetime, int)
        and 1 <= lifetime <= 3600
    ):
        return 1
    deadline = time.monotonic() + lifetime
    with selectors.DefaultSelector() as events:
        events.register(control, selectors.EVENT_READ)
        if events.select(0):
            return 1  # The owner exited before launch.
        # A new group inside our private session lets us kill inherited
        # descendants even when the foreground command has already exited.
        child = subprocess.Popen(argv, cwd=cwd, process_group=0)  # nosec B603
        try:
            control.sendall(b"R")
            while child.poll() is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or events.select(min(0.05, remaining)):
                    break
        finally:
            _kill_group(child.pid)
            code = child.wait(timeout=2)
        control.sendall(b"K")
        return code if code >= 0 else 128 - code


def guard_main(fd: str) -> int:
    """Private frozen/source entry. No command or network address is accepted via CLI."""
    if sys.platform == "win32":
        return 1
    try:
        if int(fd) < 3:
            return 1
        with socket.socket(fileno=int(fd)) as control:
            if control.family != socket.AF_UNIX or control.getpeername():
                return 1

            def request_stop(*_args: object) -> None:
                with suppress(OSError):
                    control.shutdown(socket.SHUT_RD)

            signal.signal(signal.SIGTERM, request_stop)
            signal.signal(signal.SIGHUP, request_stop)
            return _supervise(control)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return 1


if __name__ == "__main__":
    raise SystemExit(guard_main(sys.argv[1]))
