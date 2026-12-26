"""Local, selective before-turn snapshots of explicitly covered tracked files."""

from __future__ import annotations

import json
import subprocess  # nosec B404 - errors from the workspace adapter's read-only Git queries
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from adapters.workspace_file_adapter import WorkspaceFileAdapter
from agents.models.tool_calling import ToolContext
from app.models.database.database import SessionLocal
from app.models.database.project import ProjectCheckpoint
from app.services.project_scope import Project, ProjectError, project_lock, sha256


MAX_FILES = 16
MAX_BYTES = 1024 * 1024
# A restart forgets in-flight leases. Persisted hashes are still mandatory.
_active: dict[str, Project] = {}


def _tracked(project: Project, paths: list[str]) -> set[str]:
    if not paths:
        return set()
    if len(paths) > MAX_FILES or any(not name or len(name) > 400 for name in paths):
        raise ProjectError("Select up to sixteen project-relative files.")
    # Validate paths first. A directory or wildcard must never expand the Git query.
    for path in paths:
        project.path(path)
    adapter = WorkspaceFileAdapter(project.root)
    base = ["--literal-pathspecs", "ls-files", "--cached", "-z"]
    try:
        indexed = adapter._run_git([*base, "--stage", "--", *paths])
        ignored = adapter._run_git([*base, "--ignored", "--exclude-standard", "--", *paths])
    except (OSError, subprocess.SubprocessError, RuntimeError, UnicodeError) as error:
        raise ProjectError("A local Git checkout is required for checkpoints.") from error
    if indexed.returncode or ignored.returncode:
        raise ProjectError("Cannot verify tracked project files with Git.")
    eligible = set()
    for line in indexed.stdout.split("\0"):
        header, _, path = line.partition("\t")
        if header.startswith(("100644 ", "100755 ")) and header.endswith(" 0"):
            eligible.add(path)
    return eligible.difference(ignored.stdout.split("\0"))


def _snapshot(project: Project, paths: list[str]) -> dict[str, dict[str, str]]:
    if len(set(paths)) != len(paths) or _tracked(project, paths) != set(paths):
        raise ProjectError("Choose distinct tracked text files outside ignored or private paths.")
    total = 0
    files = {}
    for path in paths:
        before = project.read(path)
        total += len(before.encode("utf-8"))
        if total > MAX_BYTES:
            raise ProjectError("Selected files exceed the 1 MiB per-turn limit.")
        files[path] = {"before": before, "after": sha256(before)}
    return files


def _trim(project: Project, retain: int) -> None:
    with SessionLocal.begin() as session:
        rows = (
            session.query(ProjectCheckpoint.checkpoint_id)
            .filter_by(**project.owner())
            .order_by(ProjectCheckpoint.created_at.desc(), ProjectCheckpoint.checkpoint_id.desc())
        )
        finished = [str(row[0]) for row in rows if row[0] not in _active]
        if expired := finished[retain:]:
            session.query(ProjectCheckpoint).filter(
                ProjectCheckpoint.checkpoint_id.in_(expired)
            ).delete(synchronize_session=False)


def configure(project: Project, paths: list[str], retain: int) -> None:
    if not 1 <= retain <= 20:
        raise ProjectError("Keep between one and twenty checkpoints.")
    with project_lock:
        _snapshot(project, paths)
        prefs = project.preferences()
        prefs.covered = paths
        prefs.retain = retain
        project.save(prefs)
        _trim(project, retain)


def history(project: Project) -> list[dict[str, Any]]:
    with SessionLocal() as session:
        rows = (
            session.query(ProjectCheckpoint.checkpoint_id, ProjectCheckpoint.created_at)
            .filter_by(**project.owner())
            .order_by(ProjectCheckpoint.created_at.desc())
            .limit(21)
        )
        return [
            {"id": row[0], "created_at": row[1].isoformat() + "Z", "active": row[0] in _active}
            for row in rows
        ]


def clear_history(project: Project) -> None:
    with project_lock:
        if project in _active.values():
            raise ProjectError("Wait for the current turn to finish.")
        with SessionLocal.begin() as session:
            session.query(ProjectCheckpoint).filter_by(**project.owner()).delete()


def begin(project: Project, run_id: str, paths: list[str]) -> None:
    if not paths:
        return
    with project_lock:
        project.check_current()
        checkpoint_id = sha256(run_id)[:32]
        try:
            files = _snapshot(project, paths)
        except (ValueError, OSError) as error:
            raise ProjectError(
                "Review checkpoint coverage in Project controls before continuing."
            ) from error
        with SessionLocal.begin() as session:
            session.add(
                ProjectCheckpoint(
                    checkpoint_id=checkpoint_id,
                    **project.owner(),
                    created_at=datetime.now(UTC).replace(tzinfo=None),
                    snapshot=json.dumps(files, ensure_ascii=False),
                )
            )
        _active[checkpoint_id] = project


def finish(run_id: str) -> None:
    checkpoint_id = sha256(run_id)[:32]
    with project_lock:
        if not (project := _active.pop(checkpoint_id, None)):
            return
        with SessionLocal.begin() as session:
            row = session.get(ProjectCheckpoint, checkpoint_id)
            if row and all(
                sha256(item["before"]) == item["after"]
                for item in json.loads(str(row.snapshot)).values()
            ):
                session.delete(row)
        _trim(project, project.preferences().retain)


def _load(project: Project, checkpoint_id: str) -> dict[str, dict[str, str]]:
    with SessionLocal() as session:
        row = (
            session.query(ProjectCheckpoint)
            .filter_by(checkpoint_id=checkpoint_id, **project.owner())
            .one_or_none()
        )
        if not row:
            raise ProjectError("Checkpoint is unavailable in this project.")
        files: dict[str, dict[str, str]] = json.loads(str(row.snapshot))
        return files


def _digest(project: Project, path: str) -> str | None:
    try:
        return sha256(project.read(path))
    except (OSError, ValueError):
        return None


@contextmanager
def record_changes(context: ToolContext, path: str | None = None) -> Iterator[dict[str, Any]]:
    """Only a file tool's matching write receipt can authorize a later restore."""
    key = sha256(context.run_id)[:32]
    with project_lock:
        project = _active.get(key)
        if project:
            if (project.workspace_id, project.chat_id, project.root) != (
                context.workspace_id,
                context.chat_id,
                context.workspace_root,
            ):
                raise ProjectError("The workspace changed.")
            project.check_current()
            files = _load(project, key)
            candidates = {
                name: item["after"]
                for name, item in files.items()
                if (path is None or name == path) and _digest(project, name) == item["after"]
            }
    edit: dict[str, Any] = {}
    if not project:
        yield edit
        return
    try:
        yield edit
    finally:
        with project_lock:
            if key in _active and candidates:
                _record_results(project, key, candidates, path, edit)


def _record_results(
    project: Project, key: str, candidates: dict[str, str], path: str | None, edit: dict[str, Any]
) -> None:
    updates = {}
    for name, expected in candidates.items():
        if path is None:
            # Even a failed or read-only command can overlap a user's save.
            # Keep the snapshot for review without claiming that change.
            if _digest(project, name) != expected:
                updates[name] = "unavailable"
        elif edit.get("before_sha256") == expected:
            updates[name] = edit["after_sha256"]
    if not updates:
        return
    with SessionLocal.begin() as session:
        row = session.get(ProjectCheckpoint, key)
        if row:
            latest = json.loads(str(row.snapshot))
            for name, after in updates.items():
                if latest[name]["after"] == candidates[name]:
                    latest[name]["after"] = after
            row.snapshot = json.dumps(latest, ensure_ascii=False)


def _inspect(project: Project, files: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    results = []
    candidates = []
    for path in files:
        try:
            project.path(path)
        except (OSError, ValueError):
            continue
        candidates.append(path)
    try:
        tracked = _tracked(project, candidates)
    except (OSError, ValueError):
        tracked = set()
    for path, item in files.items():
        actual = _digest(project, path) if path in tracked else None
        original = sha256(item["before"])
        if actual == original:
            status = "unchanged"
        elif actual is not None and actual == item["after"]:
            status = "restorable"
        else:
            status = "conflict"
        results.append(
            {"path": path, "status": status, "restore_bytes": len(item["before"].encode("utf-8"))}
        )
    return results


def preview(project: Project, checkpoint_id: str) -> dict[str, Any]:
    with project_lock:
        if project in _active.values():
            raise ProjectError("Wait for the current turn to finish.")
        files = _load(project, checkpoint_id)
        impact = _inspect(project, files)
        return {
            "files": impact,
            "revision": sha256(json.dumps([project.owner(), checkpoint_id, impact])),
        }


def restore(project: Project, checkpoint_id: str, revision: str, paths: list[str]) -> list[str]:
    with project_lock:
        project.check_current()
        impact = preview(project, checkpoint_id)
        eligible = {item["path"] for item in impact["files"] if item["status"] == "restorable"}
        if not paths or len(set(paths)) != len(paths) or not set(paths) <= eligible:
            raise ProjectError("Choose changed files with no conflicts.")
        if impact["revision"] != revision:
            raise ProjectError("The impact changed. Preview again before restoring.")
        files = _load(project, checkpoint_id)
        adapter = WorkspaceFileAdapter(project.root)
        restored: list[str] = []
        for path in paths:
            try:
                project.check_current()
                item = files[path]
                if _digest(project, path) != item["after"]:
                    raise ProjectError("The file changed.")
                adapter.write_file(path, item["before"], expected_sha256=item["after"])
                restored.append(path)
            except (OSError, ValueError) as error:
                raise ProjectError(
                    f"Restore stopped after {len(restored)} files. Review the current impact."
                ) from error
        return restored
