"""Supervise one unattended routine worker and persist each claimed outcome.

The injected runner invokes the orchestrator with ``interactive=False``. Tools
that require a person are denied immediately.
"""

from __future__ import annotations

import datetime
import logging
import math
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future

from app.models.database.agent_routine import (
    AgentRoutineModel,
    attach_interrupted_chat,
    claim_routine_run,
    finish_routine_run,
    get_due_routines,
    next_due_at,
    resolve_routine_skill,
)
from app.services.media import MediaBusyError
from app.services.privacy_policy import PrivacyPolicyError
from app.services.routine_access import (
    RoutineAccountRevokedError,
    RoutineExecutionError,
    RoutineSkillRevokedError,
    check_routine_access,
)


logger = logging.getLogger(__name__)

DEFAULT_POLL_INTERVAL_SECONDS = 60.0
MAX_ROUTINE_ERROR_LENGTH = 500

RoutineRunner = Callable[[AgentRoutineModel, threading.Event], int | None]
RoutineClaimer = Callable[[AgentRoutineModel], bool]
WorkerResult = tuple[str, str | None, int | None]


class RoutineScheduler:
    def __init__(
        self,
        runner: RoutineRunner,
        *,
        poll_interval_seconds: float | None = None,
        run_timeout_seconds: float | None = None,
        enabled: bool | None = None,
        batch_size: int = 8,
        due_loader: Callable[[], list[AgentRoutineModel]] | None = None,
        routine_claimer: RoutineClaimer | None = None,
        on_finalized: Callable[[int], None] | None = None,
    ):
        self.runner = runner
        self.on_finalized = on_finalized
        self.poll_interval_seconds = (
            float(os.getenv("GEIST_ROUTINE_POLL_SECONDS") or DEFAULT_POLL_INTERVAL_SECONDS)
            if poll_interval_seconds is None
            else poll_interval_seconds
        )
        self.run_timeout_seconds = (
            float(os.getenv("GEIST_ROUTINE_RUN_TIMEOUT_SECONDS") or "600")
            if run_timeout_seconds is None
            else run_timeout_seconds
        )
        if any(
            not math.isfinite(value) or value <= 0
            for value in (
                self.poll_interval_seconds,
                self.run_timeout_seconds,
            )
        ):
            raise ValueError("Routine scheduler deadlines must be finite and positive")
        if not 1 <= batch_size <= 64:
            raise ValueError("Routine batch size must be between 1 and 64")
        self.batch_size = batch_size
        self.enabled = (
            os.getenv("GEIST_ROUTINE_SCHEDULER_ENABLED", "1").lower() in {"1", "true", "yes"}
            if enabled is None
            else enabled
        )
        self.due_loader = due_loader or (
            lambda: get_due_routines(datetime.datetime.utcnow(), limit=self.batch_size)
        )
        self.routine_claimer = routine_claimer or (
            lambda row: claim_routine_run(row, timeout_seconds=self.run_timeout_seconds)
        )
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._cycle_lock = threading.Lock()
        self._active_run: threading.Thread | None = None
        self._run_cancellation = threading.Event()

        self._control_lock = threading.RLock()
        self._wake = threading.Event()
        # A supervisor can replace an unexpectedly lost process while Pause
        # is still in effect. Take that decision before starting any claims.
        self._paused = os.getenv("GEIST_ROUTINE_START_PAUSED") == "1"
        self._drain_waiters = 0
        self._active_run_id: int | None = None
        self._active_owner: int | None = None
        self._claimed = False
        self._last_poll_at: datetime.datetime | None = None
        self._poll_failed = False

    @property
    def blocked(self) -> bool:
        return bool(
            self._active_run and self._active_run.is_alive() and self._run_cancellation.is_set()
        )

    def health(self, workspace_id: int | tuple[int, ...]) -> dict:
        due_at = next_due_at(workspace_id)
        with self._control_lock:
            running = bool(
                self._thread and self._thread.is_alive() and not self._stop_event.is_set()
            )
            active = self._claimed or bool(self._active_run and self._active_run.is_alive())
            owners = (workspace_id,) if isinstance(workspace_id, int) else workspace_id
            active = active and self._active_owner in owners
            return {
                "enabled": self.enabled,
                "running": running,
                "paused": self._paused,
                "draining": self._drain_waiters > 0,
                "blocked": self.blocked,
                "healthy": self.enabled and running and not self.blocked and not self._poll_failed,
                "active_run_id": self._active_run_id if active else None,
                "next_due_at": due_at,
                "last_poll_at": self._last_poll_at,
            }

    def wake(self) -> None:
        """Promptly consider a queued occurrence without overriding Pause or Drain."""
        self._wake.set()

    def pause(self) -> None:
        """Serialize with claiming. Already claimed work can finish normally."""
        with self._control_lock:
            self._paused = True

    def resume(self) -> None:
        with self._control_lock:
            if self._drain_waiters or self._stop_event.is_set():
                raise ValueError("The scheduler is draining or stopping")
            self._paused = False
            self._wake.set()

    def cancel_active(self, *, run_id: int | None = None, owners: tuple[int, ...] | None = None) -> bool:
        with self._control_lock:
            if owners is not None and self._active_owner not in owners:
                return False
            if not self._claimed or (run_id is not None and self._active_run_id != run_id):
                return False
            self._run_cancellation.set()
            return True

    def drain(self, timeout: float = 5.0) -> bool:
        """Leave claims paused and wait at most timeout seconds, including detached workers."""
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("Drain timeout must be finite and nonnegative")
        deadline = time.monotonic() + timeout
        with self._control_lock:
            self._paused = True
            self._drain_waiters += 1
        try:
            if not self._cycle_lock.acquire(timeout=max(0, deadline - time.monotonic())):
                return False
            try:
                worker = self._active_run
                if worker and worker.is_alive():
                    worker.join(timeout=max(0, deadline - time.monotonic()))
                return not (worker and worker.is_alive())
            finally:
                self._cycle_lock.release()
        finally:
            with self._control_lock:
                self._drain_waiters -= 1

    def _notify_finalized(self, run_id: int | None) -> None:
        if self.on_finalized is not None and run_id is not None:
            try:
                self.on_finalized(run_id)
            except Exception:
                logger.exception("Could not notify result service for routine run %s", run_id)

    def _record_outcome(
        self,
        routine: AgentRoutineModel,
        status: str,
        error: str | None = None,
        chat_id: int | None = None,
    ) -> bool:
        try:
            if finish_routine_run(routine, status, error, chat_id=chat_id):
                self._notify_finalized(routine.active_run_id)
                return True
        except Exception:
            self._poll_failed = True
            logger.exception("Could not record outcome for routine %s", routine.routine_id)
        return False

    def _run_worker(
        self, routine: AgentRoutineModel, cancellation: threading.Event
    ) -> WorkerResult:
        outcome = self._invoke_runner(routine, cancellation)
        pinned = routine.skill_id or (routine.access and routine.access.accounts)
        if pinned and outcome[0] in {"succeeded", "failed"} and not cancellation.is_set():
            # A provider can return after revocation, or translate a revoked
            # tool call into a generic error. Preserve the claim and its chat.
            try:
                check_routine_access(routine)
            except (RoutineSkillRevokedError, RoutineAccountRevokedError) as error:
                return "paused", str(error), outcome[2]
            except RoutineExecutionError as error:
                return "failed", str(error), outcome[2]
            except Exception:
                logger.exception("Could not verify access for routine %s", routine.routine_id)
                return "outcome_unknown", "Unable to verify access after execution.", outcome[2]
        return outcome

    def _invoke_runner(
        self, routine: AgentRoutineModel, cancellation: threading.Event
    ) -> WorkerResult:
        try:
            if routine.skill_id is not None:
                try:
                    routine.skill_instructions = resolve_routine_skill(routine)
                except ValueError as error:
                    return "paused", str(error), None
            if cancellation.is_set():
                return "cancelled", "Stopped before execution began.", None
            result = self.runner(routine, cancellation)
            chat_id = result if isinstance(result, int) and not isinstance(result, bool) else None
            return "succeeded", None, chat_id
        except MediaBusyError as error:
            return "failed", str(error)[:MAX_ROUTINE_ERROR_LENGTH], None
        except Exception as error:
            logger.exception("Routine %s failed", routine.routine_id)
            chat_id = getattr(error, "chat_id", None)
            if not isinstance(chat_id, int) or isinstance(chat_id, bool):
                chat_id = None
            message = "Routine failed. Check its chat history or server logs."
            if isinstance(error, PrivacyPolicyError | RoutineExecutionError):
                message = str(error).strip()[:MAX_ROUTINE_ERROR_LENGTH] or message
            return "failed", message, chat_id

    def _execute(self, routine: AgentRoutineModel) -> bool:
        cancellation = self._run_cancellation
        if self._stop_event.is_set() or cancellation.is_set():
            cancellation.set()
            self._record_outcome(routine, "cancelled", "Stopped before execution began.")
            return False

        outcome: Future[WorkerResult] = Future()

        def execute() -> None:
            outcome.set_result(self._run_worker(routine, cancellation))

        def link_partial_chat(result: Future[WorkerResult]) -> None:
            chat_id = result.result()[2]
            if chat_id is not None:
                try:
                    attach_interrupted_chat(routine, chat_id)
                except Exception:
                    logger.exception(
                        "Could not link partial chat for run %s", routine.active_run_id
                    )

        deadline = time.monotonic() + min(self.run_timeout_seconds, routine.timeout_seconds)
        self._active_run = threading.Thread(target=execute, name="geist-routine-run", daemon=True)
        self._active_run.start()
        # Only the supervisor writes terminal outcomes. A late worker cannot replace
        # cancellation with success or advance a monitor after its deadline.
        while self._active_run.is_alive() and not cancellation.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0 or self._stop_event.is_set():
                break
            self._active_run.join(timeout=min(0.1, remaining))

        if cancellation.is_set() or self._stop_event.is_set() or self._active_run.is_alive():
            cancelled = cancellation.is_set() or self._stop_event.is_set()
            cancellation.set()
            ready = outcome.done()
            recorded = self._record_outcome(
                routine,
                "cancelled" if cancelled else "timed_out",
                ("Execution cancelled." if cancelled else "Execution time limit reached.")
                + " An action may already have completed. Review the result before retrying.",
                outcome.result()[2] if ready else None,
            )
            if recorded and not ready:
                # Also runs immediately if the worker saved a chat during finalization.
                outcome.add_done_callback(link_partial_chat)
            return False
        if not outcome.done():
            self._record_outcome(routine, "outcome_unknown", "Worker exited without a result.")
            return False
        status, error, chat_id = outcome.result()
        self._record_outcome(routine, status, error, chat_id)
        if routine.active_run_id is not None:
            return routine.last_status == "succeeded"
        return status == "succeeded"

    def run_due_once(self) -> int:
        if not self.enabled or not self._cycle_lock.acquire(blocking=False):
            return 0
        try:
            with self._control_lock:
                if self._paused or self._stop_event.is_set():
                    return 0
                if self._active_run and self._active_run.is_alive():
                    return 0
                self._last_poll_at = datetime.datetime.utcnow()
                self._poll_failed = False
            return self._run_due_batch()
        finally:
            self._cycle_lock.release()

    def _run_due_batch(self) -> int:
        try:
            due = self.due_loader()
        except Exception:
            self._poll_failed = True
            logger.exception("Could not load due routines")
            return 0

        ran = 0
        for routine in due[: self.batch_size]:
            try:
                with self._control_lock:
                    if not self.enabled or self._paused or self._stop_event.is_set():
                        break
                    claimed = self.routine_claimer(routine)
                    if claimed:
                        self._run_cancellation = threading.Event()
                        self._active_run_id = routine.active_run_id
                        self._active_owner = getattr(routine, "user_id", None)
                        self._claimed = True
            except Exception:
                self._poll_failed = True
                logger.exception("Could not claim routine %s", routine.routine_id)
                continue
            if not claimed:
                if routine.last_status == "skipped" and routine.active_run_id is not None:
                    self._notify_finalized(routine.active_run_id)
                continue
            try:
                if self._execute(routine):
                    ran += 1
                if self._active_run and self._active_run.is_alive():
                    break
            except Exception:
                self._poll_failed = True
                logger.exception("Routine %s failed", routine.routine_id)
                self._record_outcome(routine, "outcome_unknown", "Unable to confirm execution.")
            finally:
                with self._control_lock:
                    self._claimed = False
        return ran

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self._wake.clear()
            self.run_due_once()
            if not self._stop_event.is_set():
                self._wake.wait(self.poll_interval_seconds)

    def start(self) -> None:
        with self._control_lock:
            if not self.enabled or (self._thread and self._thread.is_alive()):
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop, name="geist-routine-scheduler", daemon=True
            )
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        with self._control_lock:
            self._stop_event.set()
            self._run_cancellation.set()
            self._wake.set()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
            with self._control_lock:
                if not thread.is_alive() and self._thread is thread:
                    self._thread = None
