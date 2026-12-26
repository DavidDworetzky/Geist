"""Chat-owned, bounded interactive processes. Handles never survive a restart."""

from __future__ import annotations

import logging
import queue
import subprocess  # nosec B404 - Popen type and timeout errors for owned children
import threading
import time
import uuid
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from typing import Any

from app.services.execution.base import ExecutionEnvironment
from app.services.execution.hardline import detect_hardline_command
from app.services.execution.process_launch import ProcessError, prepare, spawn
from app.services.project_scope import require_chat, root_identity
from app.services.workspace_root_service import workspace_root_registry


logger = logging.getLogger(__name__)
MAX_LOG_BYTES = 12000
MAX_PROCESSES = 8
MAX_PER_CHAT = 3
MAX_HISTORY = 32
RETAIN_SECONDS = 900
ROOT_CHECK_SECONDS = 0.5


@dataclass(frozen=True)
class Owner:
    workspace_id: int
    chat_id: int
    root_key: str

    @classmethod
    def current(cls, workspace_id: int, chat_id: int) -> Owner:
        require_chat(workspace_id, chat_id)
        root, _ = workspace_root_registry.resolve_workspace_root(workspace_id, chat_id)
        return cls(workspace_id, chat_id, root_identity(root))

    def root_is_current(self) -> bool:
        try:
            root, _ = workspace_root_registry.resolve_workspace_root(
                self.workspace_id, self.chat_id
            )
            return root_identity(root) == self.root_key
        except (OSError, ValueError):
            return False


class _Job:
    def __init__(
        self, owner: Owner, run_id: str, cancellation: threading.Event | None, lifetime: int
    ) -> None:
        self.owner, self.run_id = owner, run_id
        self.handle = uuid.uuid4().hex
        self.cancellation = cancellation
        self.started = time.monotonic()
        self.lifetime = lifetime
        self.finished: float | None = None
        self.orphaned = False
        self.stop = threading.Event()
        self.done = threading.Event()
        self.lock = threading.Lock()
        self.output = bytearray()
        self.written = 0
        self.state = "running"
        self.stdin_closed = False
        self.revoked = False
        self.code: int | None = None
        self.input: queue.Queue[bytes] = queue.Queue(maxsize=4)
        self.resources = ExitStack()

    def start(self, environment: ExecutionEnvironment, command: str) -> None:
        with ExitStack() as stack:
            launch = prepare(environment, command, self.handle, self.lifetime, stack)
            if self.cancellation and self.cancellation.is_set():
                raise ProcessError("This turn was cancelled.")
            self.child, self.cleanup = spawn(launch, self.lifetime)
            self.resources = stack.pop_all()
        try:
            threading.Thread(target=self._watch, daemon=True, name="geist-terminal").start()
        except RuntimeError:
            self.cleanup()
            self.child.wait(timeout=2)
            self.resources.close()
            raise

    def _read(self) -> None:
        assert self.child.stdout
        with self.child.stdout as stream, suppress(OSError, ValueError):
            while chunk := stream.read(4096):
                with self.lock:
                    self.written += len(chunk)
                    self.output.extend(chunk)
                    del self.output[:-MAX_LOG_BYTES]

    def _write(self) -> None:
        assert self.child.stdin
        with self.child.stdin as stream, suppress(OSError, ValueError):
            while not self.stop.is_set():
                try:
                    chunk = self.input.get(timeout=0.1)
                except queue.Empty:
                    continue
                if not chunk:
                    return
                while chunk and not self.stop.is_set():
                    count = stream.write(chunk)
                    if not count:
                        return
                    chunk = chunk[count:]

    def _watch(self) -> None:
        reader = threading.Thread(target=self._read, daemon=True, name="geist-terminal-read")
        writer = threading.Thread(target=self._write, daemon=True, name="geist-terminal-write")
        state = "exited"
        try:
            reader.start()
            writer.start()
            next_check = self.started
            while True:
                if self.cancellation and self.cancellation.is_set():
                    state = "cancelled"
                    break
                now = time.monotonic()
                if now - self.started >= self.lifetime:
                    state = "timed_out"
                    break
                if self.child.poll() is not None:
                    break
                if now >= next_check:
                    next_check = now + ROOT_CHECK_SECONDS
                    if not self.owner.root_is_current():
                        self.revoked = True
                        state = "terminated"
                        break
                if self.stop.wait(0.05):
                    state = "terminated"
                    break
        finally:
            self.stop.set()
            self.orphaned = True
            try:
                clean = self.cleanup()
                self.code = self.child.wait(timeout=2)
                if reader.ident:
                    reader.join(1)
                if writer.ident:
                    writer.join(1)
                self.orphaned = not clean or reader.is_alive() or writer.is_alive()
            except (OSError, subprocess.TimeoutExpired):
                logger.warning("Could not confirm terminal cleanup")
            with suppress(OSError):
                self.resources.close()
            self.state = "orphaned" if self.orphaned else state
            self.finished = time.monotonic()
            self.done.set()

    def snapshot(self, *, logs: bool = True) -> dict[str, Any]:
        with self.lock:
            return {
                "handle": self.handle,
                "state": self.state,
                "exit_code": self.code,
                "elapsed_seconds": int((self.finished or time.monotonic()) - self.started),
                "lifetime_seconds": self.lifetime,
                "truncated": self.written > MAX_LOG_BYTES,
                "bytes": self.written,
                **({"output": self.output.decode("utf-8", errors="replace")} if logs else {}),
            }


class ProcessManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._closed = False
        self._jobs: dict[str, _Job] = {}

    def _prune(self) -> None:
        now = time.monotonic()
        finished = [job for job in self._jobs.values() if job.done.is_set() and not job.orphaned]
        for index, job in enumerate(finished):
            if (
                job.revoked
                or (job.finished and now - job.finished >= RETAIN_SECONDS)
                or index < len(finished) - MAX_HISTORY
            ):
                self._jobs.pop(job.handle, None)

    def start(
        self,
        owner: Owner,
        run_id: str,
        environment: ExecutionEnvironment,
        command: str,
        lifetime: int,
        cancellation: threading.Event | None,
    ) -> dict[str, Any]:
        if not 1 <= lifetime <= 3600:
            raise ProcessError("Choose a lifetime between one second and one hour.")
        with self._lock:
            if self._closed:
                raise ProcessError("Managed terminals are shutting down.")
            if owner != Owner.current(owner.workspace_id, owner.chat_id):
                raise ProcessError("The project changed. Request fresh approval.")
            self._prune()
            active = [job for job in self._jobs.values() if not job.done.is_set() or job.orphaned]
            if (
                len(active) >= MAX_PROCESSES
                or sum(job.owner == owner for job in active) >= MAX_PER_CHAT
            ):
                raise ProcessError("Stop an existing terminal before starting another.")
            job = _Job(owner, run_id, cancellation, lifetime)
            job.start(environment, command)
            self._jobs[job.handle] = job
            return job.snapshot()

    def jobs(self, owner: Owner) -> list[dict[str, Any]]:
        with self._lock:
            self._prune()
            return [
                job.snapshot(logs=False)
                for job in self._jobs.values()
                if job.owner == owner and not job.revoked
            ]

    def _find(self, owner: Owner, handle: str) -> _Job:
        with self._lock:
            self._prune()
            job = self._jobs.get(handle)
            if job is None or job.owner != owner or job.revoked:
                raise ProcessError("Terminal unavailable in this chat.")
            return job

    def poll(
        self,
        owner: Owner,
        handle: str,
        wait: float = 0,
        cancellation: threading.Event | None = None,
    ) -> dict[str, Any]:
        job = self._find(owner, handle)
        deadline = time.monotonic() + min(wait, 10)
        while (remaining := deadline - time.monotonic()) > 0:
            if (cancellation and cancellation.is_set()) or job.done.wait(min(0.1, remaining)):
                break
        return self._find(owner, handle).snapshot()

    def send(self, owner: Owner, handle: str, text: str, *, eof: bool = False) -> dict[str, Any]:
        job = self._find(owner, handle)
        data = text.encode("utf-8")
        if (
            (not data and not eof)
            or len(data) > 4096
            or "\0" in text
            or detect_hardline_command(text)
        ):
            raise ProcessError("Terminal input was blocked or exceeded 4096 bytes.")
        with self._lock:
            if not owner.root_is_current():
                job.revoked = True
                job.stop.set()
            if (
                self._closed
                or job.stop.is_set()
                or job.stdin_closed
                or not job.child.stdin
                or job.child.stdin.closed
            ):
                raise ProcessError("This terminal is no longer accepting input.")
            if job.input.qsize() + bool(data) + eof > job.input.maxsize:
                raise ProcessError("Wait for this terminal to consume previous input.")
            if data:
                job.input.put_nowait(data)
            if eof:
                job.stdin_closed = True
                job.input.put_nowait(b"")
        return job.snapshot()

    def terminate(self, owner: Owner, handle: str) -> dict[str, Any]:
        job = self._find(owner, handle)
        job.stop.set()
        job.done.wait(8)
        return job.snapshot()

    def cancel_run(self, workspace_id: int, run_id: str) -> None:
        with self._lock:
            for job in self._jobs.values():
                if job.owner.workspace_id == workspace_id and job.run_id == run_id:
                    job.stop.set()

    def close_chat(
        self, workspace_id: int, chat_id: int | None, *, changed_only: bool = False
    ) -> None:
        with self._lock:
            for job in list(self._jobs.values()):
                owner = job.owner
                if owner.workspace_id != workspace_id or (chat_id and owner.chat_id != chat_id):
                    continue
                if changed_only and owner.root_is_current():
                    continue
                job.revoked = True
                job.stop.set()
                if job.done.is_set() and not job.orphaned:
                    del self._jobs[job.handle]

    def status(self) -> dict[str, int]:
        with self._lock:
            self._prune()
            active = sum(not job.done.is_set() for job in self._jobs.values())
            orphaned = sum(job.done.is_set() and job.orphaned for job in self._jobs.values())
            return {"active": active, "orphaned": orphaned}

    def shutdown(self) -> dict[str, int]:
        with self._lock:
            self._closed = True
            jobs = list(self._jobs.values())
            for job in jobs:
                job.stop.set()
        deadline = time.monotonic() + 9
        for job in jobs:
            job.done.wait(max(0, deadline - time.monotonic()))
        with self._lock:
            self._jobs = {job.handle: job for job in jobs if not job.done.is_set() or job.orphaned}
            return {"active": 0, "orphaned": len(self._jobs)}

    def startup(self) -> None:
        with self._lock:
            if self._closed and self._jobs:
                raise ProcessError("Previous terminal shutdown could not be confirmed.")
            self._closed = False


process_manager = ProcessManager()
