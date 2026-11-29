"""Per-turn and per-call file snapshot & revert service for host workspace edits."""

from __future__ import annotations

import hashlib
import os
import tempfile
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from adapters.workspace_file_adapter import WorkspaceFileAdapter


MAX_TRACKED_RUNS = 200
MAX_SNAPSHOT_BYTES = 5_000_000


class FileRevertConflictError(RuntimeError):
    """Raised when a file changed externally after the recorded edit."""


@dataclass
class FileEditSnapshot:
    workspace_id: int
    run_id: str
    call_id: str
    workspace_root: str
    relative_path: str
    existed_before: bool
    before_bytes: bytes | None
    before_sha256: str | None
    after_sha256: str
    reverted: bool = False


class FileRevertRegistry:
    """Bounded, thread-safe in-memory store of pre-mutation snapshots for revert."""

    def __init__(self, max_runs: int = MAX_TRACKED_RUNS) -> None:
        self._lock = threading.RLock()
        self._max_runs = max_runs
        self._runs: OrderedDict[tuple[int, str], list[FileEditSnapshot]] = OrderedDict()

    def record(
        self,
        *,
        workspace_id: int,
        run_id: str,
        call_id: str,
        workspace_root: str,
        relative_path: str,
        existed_before: bool,
        before_bytes: bytes | None,
        before_sha256: str | None,
        after_sha256: str,
    ) -> None:
        if before_bytes is not None and len(before_bytes) > MAX_SNAPSHOT_BYTES:
            return
        snapshot = FileEditSnapshot(
            workspace_id=workspace_id,
            run_id=run_id,
            call_id=call_id,
            workspace_root=str(Path(workspace_root).expanduser().resolve()),
            relative_path=relative_path,
            existed_before=existed_before,
            before_bytes=before_bytes,
            before_sha256=before_sha256,
            after_sha256=after_sha256,
        )
        key = (workspace_id, run_id)
        with self._lock:
            entries = self._runs.setdefault(key, [])
            entries.append(snapshot)
            self._runs.move_to_end(key)
            while len(self._runs) > self._max_runs:
                self._runs.popitem(last=False)

    def has_snapshot(self, workspace_id: int, run_id: str, call_id: str | None = None) -> bool:
        with self._lock:
            entries = self._runs.get((workspace_id, run_id)) or []
            if call_id is None:
                return any(not item.reverted for item in entries)
            return any(item.call_id == call_id and not item.reverted for item in entries)

    def revert(
        self,
        workspace_id: int,
        run_id: str,
        *,
        call_id: str | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Restore pre-edit contents for one call or an entire run in reverse order."""
        with self._lock:
            entries = list(self._runs.get((workspace_id, run_id)) or [])
            if call_id is not None:
                targets = [item for item in entries if item.call_id == call_id]
            else:
                targets = list(reversed(entries))
            if not targets:
                raise KeyError("No file snapshots found for this run/call")

            pending = [item for item in targets if not item.reverted]
            if not pending:
                return {
                    "run_id": run_id,
                    "reverted": [],
                    "already_reverted": True,
                }

            # Verify all post-edit hashes before mutating any file (all-or-nothing)
            resolved_targets: list[tuple[FileEditSnapshot, Path]] = []
            for snapshot in pending:
                adapter = WorkspaceFileAdapter(snapshot.workspace_root)
                target = adapter._resolve(snapshot.relative_path, allow_missing=True)
                if target.is_symlink():
                    raise FileRevertConflictError(
                        f"Refusing to revert symlinked path: {snapshot.relative_path}"
                    )
                if not force:
                    if not target.exists():
                        raise FileRevertConflictError(
                            f"Cannot revert {snapshot.relative_path}: file was deleted externally"
                        )
                    current_sha = hashlib.sha256(target.read_bytes()).hexdigest()
                    if current_sha != snapshot.after_sha256:
                        raise FileRevertConflictError(
                            f"Cannot revert {snapshot.relative_path}: file was modified externally "
                            "(pass force=true to override)"
                        )
                resolved_targets.append((snapshot, target))

            reverted: list[dict[str, Any]] = []
            for snapshot, target in resolved_targets:
                if snapshot.existed_before:
                    assert snapshot.before_bytes is not None
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(
                        mode="wb",
                        dir=target.parent,
                        delete=False,
                    ) as temporary:
                        temporary.write(snapshot.before_bytes)
                        temp_path = Path(temporary.name)
                    try:
                        os.replace(temp_path, target)
                    finally:
                        if temp_path.exists():
                            temp_path.unlink()
                    action = "restored"
                else:
                    if target.exists():
                        target.unlink()
                    action = "deleted"
                snapshot.reverted = True
                reverted.append(
                    {
                        "call_id": snapshot.call_id,
                        "path": snapshot.relative_path,
                        "action": action,
                        "restored_sha256": snapshot.before_sha256,
                    }
                )
            return {
                "run_id": run_id,
                "reverted": reverted,
                "already_reverted": False,
            }

    def clear(self) -> None:
        with self._lock:
            self._runs.clear()


file_revert_registry = FileRevertRegistry()
