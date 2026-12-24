"""Device-local recall preference and one cancellable maintenance worker."""

import logging
from concurrent.futures import CancelledError
from threading import Condition, Event, Thread
from typing import NamedTuple

from sqlalchemy import Engine
from sqlalchemy.exc import SQLAlchemyError

from app.models.database.geist_user import DEFAULT_WORKSPACE_KEY
from app.security import storage_key
from app.services import history_index, local_models, semantic_history_index, semantic_recall


logger = logging.getLogger(__name__)
_MODEL = local_models.HISTORY_ENCODER
_INTERVAL = 30
_STOP_TIMEOUT = 1.0


class Progress(NamedTuple):
    phase: str
    completed: int = 0
    total: int = 0
    deferred: int = 0


class RecallConflictError(RuntimeError):
    pass


class RecallRuntime:
    def __init__(self, engine: Engine):
        self.engine = engine
        self._lock = Condition()
        self._stopping = False
        self._restart: tuple[int, bool] | None = None
        self._store: local_models.LocalModelManager | None = None
        self._worker: Thread | None = None
        self._cancel = Event()
        self._progress = Progress("idle")

    def start(self) -> None:
        # A legacy environment opt-in enables retrieval only. Never silently
        # backfill a database until the local operator has enabled maintenance.
        if self.engine.dialect.name != "sqlite":
            return
        try:
            with self._lock, self.engine.connect() as conn:
                if not conn.exec_driver_sql(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='history_recall_setting'"
                ).first():
                    return
                workspace = conn.exec_driver_sql(
                    "SELECT user_id FROM geist_user WHERE workspace_key=?", (DEFAULT_WORKSPACE_KEY,)
                ).scalar_one_or_none()
                if workspace is None or not semantic_recall.preference(conn, workspace):
                    return
                if self._stopping:
                    # Resume after release without clearing a valid index or
                    # superseding an explicitly requested rebuild.
                    if self._restart is None:
                        self._restart = (workspace, False)
                elif self._worker is None:
                    self._start(workspace)
        except SQLAlchemyError:
            # An optional cache must not block application startup.
            self._progress = Progress("error")

    def _start(self, workspace: int, *, rebuild: bool = False) -> None:
        self._cancel = Event()
        self._progress = Progress("starting")
        self._worker = Thread(
            target=self._maintain,
            args=(workspace, self._cancel, rebuild),
            name="history-index",
            daemon=True,
        )
        self._worker.start()

    def _stop(self, *, rebuild: int | None = None) -> None:
        # A native encoder call cannot be interrupted. Keep controls responsive
        # while waiting for both the writer and any active query to release it.
        self._restart = (rebuild, True) if rebuild is not None else None
        if self._stopping:
            return
        self._stopping = True
        self._cancel.set()
        worker = self._worker

        def finish() -> None:
            if worker is not None:
                worker.join()
            try:
                semantic_recall.close_encoder()
            finally:
                with self._lock:
                    self._worker = None
                    self._progress = Progress("idle")
                    self._stopping = False
                    if self._restart is not None:
                        workspace, rebuild_index = self._restart
                        self._restart = None
                        self._start(workspace, rebuild=rebuild_index)
                    self._lock.notify_all()

        Thread(target=finish, name="history-release", daemon=True).start()
        self._lock.wait_for(lambda: not self._stopping, timeout=_STOP_TIMEOUT)

    def shutdown(self) -> None:
        with self._lock:
            self._stop()
            if self._store is not None:
                self._store.shutdown()
                self._store = None

    def _maintain(self, workspace: int, cancel: Event, rebuild: bool) -> None:
        previous = None
        while not cancel.is_set():
            try:
                key = storage_key.get_column_subkey(history_index.Cache.SEMANTIC.purpose)
                if key is None:
                    self._progress = Progress("locked")
                else:
                    if rebuild and not cancel.is_set():
                        history_index.clear_index(self.engine, history_index.Cache.SEMANTIC)
                        rebuild = False
                    self._sweep(workspace, cancel, incremental=key == previous)
                previous = key
            except CancelledError:
                return
            except Exception as error:
                # No paths, transcript data or native runtime errors in diagnostics.
                if self._progress.phase != "error":
                    logger.warning("Recall maintenance failed (%s)", type(error).__name__)
                self._progress = Progress("error")
                previous = None
            if cancel.wait(_INTERVAL):
                return

    def _sweep(self, workspace: int, cancel: Event, *, incremental: bool) -> None:
        if cancel.is_set():
            return
        encoder = semantic_recall.shared_encoder(cancel)
        if cancel.is_set():
            return
        # Only a full pass needs a denominator. Do not count eligible rows
        # every 30 seconds, or present stale counts after a deletion.
        total = 0 if incremental else history_index.eligible_count(self.engine, workspace)
        if not incremental:
            self._progress = Progress("filtering", total=total)
        for _ in history_index.build_index(
            self.engine, workspace, cancel=cancel, incremental=incremental
        ):
            pass
        completed = deferred = 0
        for batch in semantic_history_index.build_semantic_index(
            self.engine, workspace, encoder, cancel=cancel, incremental=incremental
        ):
            completed += batch.built + batch.current
            deferred += batch.deferred
            self._progress = Progress(
                "updating" if incremental else "indexing", completed, total, deferred
            )
        self._progress = Progress("partial" if deferred else "ready", completed, total, deferred)

    def _save(self, workspace: int, enabled: bool) -> None:
        with self.engine.begin() as conn:
            conn.exec_driver_sql(
                "CREATE TABLE IF NOT EXISTS history_recall_setting ("
                "workspace_id INTEGER PRIMARY KEY REFERENCES geist_user(user_id) ON DELETE CASCADE,"
                "enabled INTEGER NOT NULL CHECK (enabled IN (0, 1)))"
            )
            conn.exec_driver_sql(
                "INSERT INTO history_recall_setting VALUES (?, ?) "
                "ON CONFLICT(workspace_id) DO UPDATE SET enabled=excluded.enabled",
                (workspace, int(enabled)),
            )

    def _model(self, action: str) -> dict:
        try:
            if self._store is None:
                self._store = local_models.history_encoder_store()
            store = self._store
            if action == "download":
                store.request_download(_MODEL.id)
            elif action == "cancel":
                store.cancel_download(_MODEL.id)
            elif action == "remove":
                store.remove_artifact(_MODEL.id)
            return store.status(_MODEL.id)
        except Exception as error:
            # Broken inventory must not strand the operator with recall enabled.
            if action not in {"disable", "clear", "status"}:
                raise
            logger.warning("Recall model store unavailable (%s)", type(error).__name__)
            return {"status": "unavailable", "runtime_ready": False}

    def control(self, workspace: int, action: str = "status") -> dict:
        # Serialize model operations with stopping or replacing the worker.
        with self._lock:
            if self.engine.dialect.name != "sqlite":
                raise RecallConflictError("Semantic recall requires local SQLite.")
            with self.engine.connect() as conn:
                enabled = semantic_recall.enabled(conn, workspace)
                automatic = semantic_recall.preference(conn, workspace) is True
            if self._stopping and action not in {"status", "disable"}:
                raise RecallConflictError("Wait for the active encoder to stop.")
            if action == "disable":
                self._save(workspace, False)
                self._stop()
                enabled = automatic = False
            if action in {"remove", "clear", "download"} and enabled:
                raise RecallConflictError("Turn off semantic recall first.")
            if action == "clear":
                history_index.clear_index(self.engine, history_index.Cache.SEMANTIC)

            state = self._model(action)
            unlocked = storage_key.get_storage_master_key() is not None
            if action in {"enable", "rebuild"}:
                if not unlocked or state["status"] != "installed" or not state["runtime_ready"]:
                    raise RecallConflictError(
                        "Unlock storage and install the local encoder and runtime first."
                    )
                if action == "rebuild" and not enabled:
                    raise RecallConflictError("Enable semantic recall before rebuilding.")
                self._save(workspace, True)
                if action == "rebuild":
                    self._stop(rebuild=workspace)
                elif self._worker is None:
                    self._start(workspace)
                enabled = automatic = True
            return {
                "enabled": enabled,
                "automatic": automatic,
                "unlocked": unlocked,
                "model": _MODEL.display_name,
                "size": _MODEL.size_bytes,
                "runtime_ready": bool(state["runtime_ready"]),
                "status": state["status"],
                "downloaded": state.get("bytes_downloaded") or 0,
                **(Progress("stopping") if self._stopping else self._progress)._asdict(),
            }
