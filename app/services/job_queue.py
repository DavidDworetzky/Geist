"""
Compact, durable job queue on the application database.

Jobs are rows in the `job` table (see app.models.database.job). A single
worker thread claims one job at a time and dispatches it to a handler looked
up by the job's `kind`. Handlers take the payload dict and return a
JSON-serializable result. Failures requeue with exponential backoff until
max_attempts, then land in the terminal failed state.

No broker, no new dependencies: SQLite gets a safe single-writer queue, and
PostgreSQL claiming uses FOR UPDATE SKIP LOCKED so several workers can share
one queue if ever needed.
"""

import logging
import os
import threading
from collections.abc import Callable
from typing import Any

from app.models.database.job import (
    Job,
    claim_next_job,
    enqueue_job,
    enqueue_or_reschedule_job,
    mark_job_failed,
    mark_job_succeeded,
    recover_stale_jobs,
)


logger = logging.getLogger(__name__)

JobHandler = Callable[[dict[str, Any]], Any]

_handlers: dict[str, JobHandler] = {}


def register_job_handler(kind: str, handler: JobHandler) -> None:
    """Register the callable that executes jobs of the given kind."""
    if kind in _handlers:
        logger.warning(f"Job handler for kind '{kind}' is being replaced")
    _handlers[kind] = handler


def job_handler(kind: str) -> Callable[[JobHandler], JobHandler]:
    """Decorator form of register_job_handler."""

    def decorator(handler: JobHandler) -> JobHandler:
        register_job_handler(kind, handler)
        return handler

    return decorator


def registered_kinds() -> list:
    """Kinds that currently have a handler."""
    return sorted(_handlers.keys())


def enqueue(
    kind: str,
    payload: dict[str, Any] | None = None,
    max_attempts: int = 3,
    delay_seconds: int = 0,
    user_id: int | None = None,
    dedupe_key: str | None = None,
) -> Job:
    """Queue one job for background execution."""
    return enqueue_job(
        kind,
        payload=payload,
        max_attempts=max_attempts,
        delay_seconds=delay_seconds,
        user_id=user_id,
        dedupe_key=dedupe_key,
    )


def enqueue_or_reschedule(
    kind: str,
    payload: dict[str, Any],
    *,
    user_id: int,
    dedupe_key: str,
    max_attempts: int = 3,
    delay_seconds: int = 0,
) -> Job:
    """Queue the latest version of one logical delayed job."""
    return enqueue_or_reschedule_job(
        kind,
        payload,
        user_id=user_id,
        dedupe_key=dedupe_key,
        max_attempts=max_attempts,
        delay_seconds=delay_seconds,
    )


class JobWorker:
    """Single-threaded queue consumer."""

    def __init__(
        self,
        poll_interval: float = 1.0,
        retry_backoff_seconds: int = 30,
        *,
        include_kinds: set[str] | None = None,
        exclude_kinds: set[str] | None = None,
        thread_name: str = "geist-job-worker",
    ):
        self.poll_interval = poll_interval
        self.retry_backoff_seconds = retry_backoff_seconds
        self.include_kinds = include_kinds
        self.exclude_kinds = exclude_kinds
        self.thread_name = thread_name
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def run_once(self) -> bool:
        """Claim and execute at most one job. Returns True if one was processed."""
        job = claim_next_job(
            include_kinds=self.include_kinds,
            exclude_kinds=self.exclude_kinds,
        )
        if job is None:
            return False

        if job.job_id is None or job.kind is None:
            raise RuntimeError("Claimed job is missing its persisted id or kind")
        job_id = int(job.job_id)
        kind = str(job.kind)

        handler = _handlers.get(kind)
        if handler is None:
            logger.error(f"No handler registered for job kind '{kind}' (job_id={job_id})")
            mark_job_failed(
                job_id,
                f"No handler registered for kind '{kind}'",
                retry_backoff_seconds=self.retry_backoff_seconds,
            )
            return True

        try:
            result = handler(job.to_dict()["payload"])
        except Exception as e:
            logger.exception(f"Job {job_id} ({kind}) failed on attempt {job.attempts}")
            mark_job_failed(job_id, str(e), retry_backoff_seconds=self.retry_backoff_seconds)
            return True

        mark_job_succeeded(job_id, result)
        logger.info(f"Job {job_id} ({kind}) succeeded on attempt {job.attempts}")
        return True

    def _run_loop(self) -> None:
        logger.info("Job worker started")
        while not self._stop_event.is_set():
            try:
                processed = self.run_once()
            except Exception:
                # Claiming itself failed (e.g. transient DB error); back off.
                logger.exception("Job worker loop error")
                processed = False
            if not processed:
                self._stop_event.wait(self.poll_interval)
        logger.info("Job worker stopped")

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=self.thread_name,
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None


_worker: JobWorker | None = None
_inference_worker: JobWorker | None = None


def start_worker() -> JobWorker | None:
    """
    Start the process-wide worker thread unless disabled via
    GEIST_JOB_WORKER_ENABLED=false. Poll cadence comes from
    GEIST_JOB_POLL_INTERVAL (seconds, default 1.0).
    """
    global _worker, _inference_worker
    enabled = os.getenv("GEIST_JOB_WORKER_ENABLED", "true").strip().lower() not in (
        "false",
        "0",
        "no",
    )
    if not enabled:
        logger.info("Job worker disabled via GEIST_JOB_WORKER_ENABLED")
        return None
    if _worker is None:
        try:
            poll_interval = float(os.getenv("GEIST_JOB_POLL_INTERVAL", "1.0"))
        except ValueError:
            poll_interval = 1.0
        _worker = JobWorker(
            poll_interval=poll_interval,
            exclude_kinds={"prompt.inference"},
        )
        _inference_worker = JobWorker(
            poll_interval=poll_interval,
            include_kinds={"prompt.inference"},
            thread_name="geist-inference-worker",
        )
        try:
            lease_seconds = int(os.getenv("GEIST_JOB_LEASE_SECONDS", "300"))
        except ValueError:
            lease_seconds = 300
        recovered = recover_stale_jobs(lease_seconds=max(1, lease_seconds))
        if recovered:
            logger.warning("Recovered %s stale jobs", recovered)
    _worker.start()
    if _inference_worker is not None:
        _inference_worker.start()
    return _worker


def stop_worker() -> None:
    """Stop the process-wide worker thread if it is running."""
    global _worker, _inference_worker
    if _inference_worker is not None:
        _inference_worker.stop()
        _inference_worker = None
    if _worker is not None:
        _worker.stop()
        _worker = None


@job_handler("tool.call")
def _run_tool_call_job(payload: dict[str, Any]) -> Any:
    """
    Execute an @async_tool adapter action in the background.

    Payload: {"adapter": str, "function": str, "arguments": dict}, enqueued
    exclusively by ToolDispatcher._dispatch_async after schema validation.
    The adapter is re-initialized in the worker from the environment, and
    only public actions marked @async_tool are executed.
    """
    # Imported here to keep module import light and avoid circular imports.
    from adapters.adapter_registry import init_adapter_class
    from adapters.async_tool import is_async_tool
    from app.environment import load_environment_dictionary

    adapter_name = payload["adapter"]
    function_name = payload["function"]
    arguments = payload.get("arguments") or {}

    if function_name.startswith("_"):
        raise ValueError(f"Refusing to run non-public adapter action '{function_name}'")

    wrapper = init_adapter_class(adapter_name, load_environment_dictionary())
    if wrapper is None:
        raise ValueError(f"Adapter '{adapter_name}' could not be initialized in the worker")

    method = getattr(wrapper.instance, function_name, None)
    if not callable(method):
        raise ValueError(f"Adapter '{adapter_name}' has no callable action '{function_name}'")
    if not is_async_tool(method):
        raise ValueError(f"Adapter action '{adapter_name}.{function_name}' is not an @async_tool")

    return method(**arguments)


@job_handler("workflow.run")
def _run_workflow_job(payload: dict[str, Any]) -> dict[str, Any]:
    """
    Execute a stored workflow in the background.

    Payload: {"workflow_id": int, "user_id": int, "input_data": dict}.
    Returns the WorkflowRun summary so the job row carries the run outcome.
    """
    # Imported here to keep module import light and avoid circular imports.
    from sqlalchemy.orm import selectinload

    from app.models.database.database import SessionLocal
    from app.models.database.workflow import Workflow
    from app.services.workflow_execution import WorkflowExecutor

    workflow_id = payload["workflow_id"]
    user_id = payload["user_id"]
    input_data = payload.get("input_data") or {}

    with SessionLocal() as session:
        workflow = (
            session.query(Workflow)
            .options(selectinload(Workflow.steps))
            .filter(Workflow.workflow_id == workflow_id, Workflow.user_id == user_id)
            .first()
        )
        if workflow is None:
            raise ValueError(f"Workflow {workflow_id} not found for user {user_id}")
        session.expunge_all()

    run = WorkflowExecutor().execute_workflow(
        workflow=workflow, user_id=user_id, input_data=input_data
    )
    return {
        "run_id": run.run_id,
        "workflow_id": workflow_id,
        "status": run.status,
        "error_message": run.error_message,
    }


@job_handler("prompt.inference")
def _run_prompt_inference_job(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute a scheduled prompt on the dedicated inference worker."""
    from app.services.inference import run_prompt_inference

    return run_prompt_inference(
        prompt=payload["prompt"],
        inference_config=payload.get("inference_config"),
        user_id=payload.get("user_id"),
    )


@job_handler("file.process")
def _run_file_processing_job(payload: dict[str, Any]) -> dict[str, Any]:
    from app.models.database.file_upload import get_file_upload_by_id
    from app.services.file_processor import FileProcessingService

    file_id = int(payload["file_id"])
    uploaded = get_file_upload_by_id(file_id)
    if uploaded is None or uploaded.user_id != payload["user_id"]:
        raise ValueError("File not found in this workspace")
    if payload.get("reprocess"):
        result = FileProcessingService.reprocess_file(file_id, force=bool(payload.get("force")))
    else:
        result = FileProcessingService.process_file_sync(file_id)
    if not result["success"]:
        raise RuntimeError(result.get("error", "File processing failed"))
    # Extracted content lives in the file table, not a second copy in the queue.
    return {"file_id": file_id, "success": True}


_file_enqueue_lock = threading.Lock()


def enqueue_file_processing(file_id: int, user_id: int) -> Job:
    """Reuse queued/running extraction on the single-process local server."""
    from app.models.database.database import SessionLocal
    from app.models.database.job import JobStatus

    key = f"file.process:{file_id}"
    with _file_enqueue_lock:
        with SessionLocal() as session:
            existing = (
                session.query(Job)
                .filter(
                    Job.kind == "file.process",
                    Job.user_id == user_id,
                    Job.dedupe_key == key,
                    Job.status.in_([JobStatus.QUEUED.value, JobStatus.RUNNING.value]),
                )
                .first()
            )
            if existing is not None:
                session.expunge(existing)
                return existing
        return enqueue(
            "file.process",
            payload={"file_id": file_id, "user_id": user_id},
            user_id=user_id,
            max_attempts=1,
            dedupe_key=key,
        )
