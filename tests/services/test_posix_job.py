import io
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from app import cli
from app.services.execution import posix_job
from app.services.execution.local import scrub_environment


def test_frozen_entry_passes_only_the_private_descriptor(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    guard = Mock(return_value=9)
    monkeypatch.setattr(posix_job, "guard_main", guard)
    executable, *args = posix_job._guard_command(42)
    assert executable == sys.executable
    assert cli.main(args) == 9
    guard.assert_called_once_with("42")


@pytest.mark.parametrize("lost_before_launch", [True, False])
def test_owner_eof_prevents_launch_or_stops_the_owned_group(monkeypatch, lost_before_launch):
    command = ["/synthetic/approved/sandbox", "--", "echo sample"]
    control = Mock()
    launch = json.dumps([command, "/synthetic/project", 10])
    control.makefile.return_value = io.BytesIO((launch + "\n").encode())
    events = MagicMock()
    events.select.side_effect = [[1]] if lost_before_launch else [[], [1]]
    selector = MagicMock()
    selector.__enter__.return_value = events
    monkeypatch.setattr(posix_job.selectors, "DefaultSelector", lambda: selector)
    child = SimpleNamespace(pid=123, poll=Mock(return_value=None), wait=Mock(return_value=-9))
    start = Mock(return_value=child)
    kill = Mock()
    monkeypatch.setattr(posix_job.subprocess, "Popen", start)
    monkeypatch.setattr(posix_job, "_kill_group", kill)
    posix_job._supervise(control)
    if lost_before_launch:
        start.assert_not_called()
        kill.assert_not_called()
    else:
        start.assert_called_once_with(command, cwd="/synthetic/project", process_group=0)
        kill.assert_called_once_with(child.pid)
        child.wait.assert_called_once()


@pytest.mark.skipif(os.name != "posix", reason="requires Unix process groups")
def test_guard_survives_abrupt_server_exit_and_stops_descendants(tmp_path):
    import fcntl

    # Both the command and its descendant hold the lock. Neither reads
    # stdin, so closing regular stdio alone cannot stop this job.
    command = """
import fcntl, subprocess, sys, time
with open("lease", "a") as lease:
    fcntl.flock(lease, fcntl.LOCK_EX)
    subprocess.Popen(
        [sys.executable, "-I", "-S", "-c", "import time; time.sleep(15)"],
        pass_fds=(lease.fileno(),),
    )
    print("ready", flush=True)
    time.sleep(15)
"""
    owner = """
import os, runpy, sys
guard = runpy.run_path(sys.argv[1])
job, stop = guard["spawn_in_job"](
    [sys.executable, "-I", "-S", "-c", sys.argv[2]], os.getcwd(), dict(os.environ), 30
)
os._exit(0 if job.stdout.readline().strip() == b"ready" else 1)
"""
    subprocess.run(
        [sys.executable, "-I", "-S", "-c", owner, posix_job.__file__, command],
        cwd=tmp_path,
        env=scrub_environment(dict(os.environ)),
        check=True,
        timeout=8,
    )
    deadline = time.monotonic() + 4
    with (tmp_path / "lease").open("r+b") as lease:
        while True:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    pytest.fail("A descendant survived the owner's exit")
                time.sleep(0.05)


@pytest.mark.skipif(os.name != "posix", reason="requires Unix process groups")
def test_guard_enforces_deadline_without_server_watcher(tmp_path):
    child, stop = posix_job.spawn_in_job(
        [sys.executable, "-I", "-S", "-c", "import time; time.sleep(12)"],
        str(tmp_path),
        scrub_environment(dict(os.environ)),
        1,
    )
    try:
        assert child.wait(timeout=5) != 0
    finally:
        assert stop()
