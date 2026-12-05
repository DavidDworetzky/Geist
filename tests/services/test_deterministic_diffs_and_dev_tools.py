"""Tests for SHA-256 preimage guards, unified diffs, file revert, regex search, and git tools."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from adapters.workspace_file_adapter import WorkspaceFileAdapter
from agents.models.tool_calling import InvocationApproval, ToolCall, ToolContext
from app.services.file_revert_service import FileRevertConflictError, file_revert_registry
from app.services.tool_registry import build_default_tool_registry
from app.services.workspace_root_service import workspace_root_registry


def _init_git_repo(repo_dir: Path) -> None:
    subprocess.run(
        ["git", "-C", str(repo_dir), "init", "-b", "main"],
        check=True,
        capture_output=True,
        timeout=30,
    )
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.email", "test@example.com"],
        check=True,
        capture_output=True,
        timeout=30,
    )
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.name", "Test User"],
        check=True,
        capture_output=True,
        timeout=30,
    )


# ---------------------------------------------------------------------------
# SHA-256 preimage guard & unified diffs


def test_read_write_edit_sha256_preimage_guard_and_unified_diff(tmp_path: Path):
    adapter = WorkspaceFileAdapter(str(tmp_path))
    target = tmp_path / "hello.py"
    target.write_text("line1\nline2\nline3\n", encoding="utf-8")

    read_result = adapter.read_file("hello.py")
    original_sha = read_result["sha256"]
    assert original_sha == hashlib.sha256(b"line1\nline2\nline3\n").hexdigest()

    # Dry-run preview does not mutate file
    preview = adapter.preview_edit(
        "hello.py",
        old_text="line2",
        new_text="line2_updated",
        expected_sha256=original_sha,
    )
    assert preview["before_sha256"] == original_sha
    assert "-line2" in preview["diff"]
    assert "+line2_updated" in preview["diff"]
    assert target.read_text(encoding="utf-8") == "line1\nline2\nline3\n"

    # Mismatched expected_sha256 fails atomically without mutation
    with pytest.raises(ValueError, match="Preimage hash mismatch"):
        adapter.edit_file(
            "hello.py",
            old_text="line2",
            new_text="should_not_apply",
            expected_sha256="0" * 64,
        )
    assert target.read_text(encoding="utf-8") == "line1\nline2\nline3\n"

    # Matching expected_sha256 applies cleanly and returns before/after hashes & diff
    edit_result = adapter.edit_file(
        "hello.py",
        old_text="line2",
        new_text="line2_updated",
        expected_sha256=original_sha,
    )
    assert edit_result["before_sha256"] == original_sha
    assert (
        edit_result["after_sha256"] == hashlib.sha256(b"line1\nline2_updated\nline3\n").hexdigest()
    )
    assert "-line2" in edit_result["diff"]
    assert "+line2_updated" in edit_result["diff"]
    assert target.read_text(encoding="utf-8") == "line1\nline2_updated\nline3\n"

    # Stale hash on write_file also fails closed
    with pytest.raises(ValueError, match="Preimage hash mismatch"):
        adapter.write_file("hello.py", "overwrite\n", expected_sha256=original_sha)
    assert target.read_text(encoding="utf-8") == "line1\nline2_updated\nline3\n"

    # Empty expected_sha256 asserts file is new
    with pytest.raises(ValueError, match="already exists"):
        adapter.write_file("hello.py", "nope\n", expected_sha256="")

    created = adapter.write_file("brand_new.py", "x = 1\n", expected_sha256="")
    assert created["existed_before"] is False
    assert created["before_sha256"] is None
    assert "+x = 1" in created["diff"]


# ---------------------------------------------------------------------------
# Per-turn & per-call file revert


def test_file_revert_restores_modified_and_deletes_created_files(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("GEIST_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    monkeypatch.delenv("GEIST_EXEC_BACKEND", raising=False)
    file_revert_registry.clear()

    existing = tmp_path / "app.py"
    existing.write_text("value = 1\n", encoding="utf-8")

    registry = build_default_tool_registry()
    edit_call = ToolCall.create(
        "workspace.edit_file",
        {"path": "app.py", "old_text": "value = 1", "new_text": "value = 2"},
    )
    ctx_edit = ToolContext(
        workspace_id=1,
        chat_id=5,
        run_id="run-revert-1",
        workspace_root=str(tmp_path),
        invocation_approval=InvocationApproval(edit_call),
    )
    res_edit = registry.execute(edit_call, ctx_edit)
    assert res_edit.succeeded
    assert res_edit.preview is not None
    assert res_edit.preview["revertible"] is True
    assert existing.read_text(encoding="utf-8") == "value = 2\n"

    create_call = ToolCall.create(
        "workspace.write_file",
        {"path": "created.txt", "content": "hello\n"},
    )
    ctx_create = ToolContext(
        workspace_id=1,
        chat_id=5,
        run_id="run-revert-1",
        workspace_root=str(tmp_path),
        invocation_approval=InvocationApproval(create_call),
    )
    res_create = registry.execute(create_call, ctx_create)
    assert res_create.succeeded
    assert (tmp_path / "created.txt").exists()

    # Revert whole run: deletes created.txt and restores app.py
    reverted = file_revert_registry.revert(1, "run-revert-1")
    assert reverted["already_reverted"] is False
    assert len(reverted["reverted"]) == 2
    assert not (tmp_path / "created.txt").exists()
    assert existing.read_text(encoding="utf-8") == "value = 1\n"

    # Second revert is idempotent
    second = file_revert_registry.revert(1, "run-revert-1")
    assert second["already_reverted"] is True


def test_file_revert_detects_external_modification_and_supports_force(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("GEIST_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    monkeypatch.delenv("GEIST_EXEC_BACKEND", raising=False)
    file_revert_registry.clear()

    target = tmp_path / "notes.txt"
    target.write_text("original\n", encoding="utf-8")

    registry = build_default_tool_registry()
    call = ToolCall.create(
        "workspace.write_file",
        {"path": "notes.txt", "content": "agent edit\n"},
    )
    ctx = ToolContext(
        workspace_id=1,
        chat_id=5,
        run_id="run-conflict",
        workspace_root=str(tmp_path),
        invocation_approval=InvocationApproval(call),
    )
    assert registry.execute(call, ctx).succeeded

    # External modification after agent edit
    target.write_text("user manual edit\n", encoding="utf-8")
    with pytest.raises(FileRevertConflictError, match="modified externally"):
        file_revert_registry.revert(1, "run-conflict", call_id=call.id)
    assert target.read_text(encoding="utf-8") == "user manual edit\n"

    # Force override succeeds
    reverted = file_revert_registry.revert(1, "run-conflict", call_id=call.id, force=True)
    assert len(reverted["reverted"]) == 1
    assert target.read_text(encoding="utf-8") == "original\n"


def test_revert_api_endpoint_and_workspace_files_endpoint(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("GEIST_WORKSPACE_STATE_PATH", str(tmp_path / "ws.json"))
    monkeypatch.delenv("GEIST_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    workspace_root_registry.clear_all_in_memory()
    file_revert_registry.clear()

    from app.main import create_app
    from app.models.database.database import Base, Engine
    from app.models.database.geist_user import ensure_default_workspace

    try:
        Base.metadata.create_all(bind=Engine)
        workspace = ensure_default_workspace()

        project = tmp_path / "proj"
        project.mkdir()
        (project / "src").mkdir()
        (project / "src" / "main.py").write_text("print('v1')\n", encoding="utf-8")
        (project / "README.md").write_text("# Docs\n", encoding="utf-8")
        (project / ".env").write_text("SYNTHETIC_SECRET=1\n", encoding="utf-8")

        app = create_app()
        client = TestClient(app, client=("127.0.0.1", 50000))

        # Bind workspace root and test /api/v1/workspace/files
        assert (
            client.put("/api/v1/workspace", json={"workspace_root": str(project)}).status_code == 200
        )

        files_resp = client.get("/api/v1/workspace/files", params={"query": "main"})
        assert files_resp.status_code == 200
        assert files_resp.json()["files"] == ["src/main.py"]

        all_files = client.get("/api/v1/workspace/files").json()["files"]
        assert "README.md" in all_files
        assert ".env" not in all_files

        # Record a snapshot and revert via POST /agent/runs/{run_id}/revert
        (project / "src" / "main.py").write_text("print('v2')\n", encoding="utf-8")
        file_revert_registry.record(
            workspace_id=workspace.workspace_id,
            run_id="api-run-1",
            call_id="call-1",
            workspace_root=str(project),
            relative_path="src/main.py",
            existed_before=True,
            before_bytes=b"print('v1')\n",
            before_sha256=hashlib.sha256(b"print('v1')\n").hexdigest(),
            after_sha256=hashlib.sha256(b"print('v2')\n").hexdigest(),
        )

        revert_resp = client.post("/agent/runs/api-run-1/revert", json={"call_id": "call-1"})
        assert revert_resp.status_code == 200
        assert revert_resp.json()["reverted"][0]["action"] == "restored"
        assert (project / "src" / "main.py").read_text(encoding="utf-8") == "print('v1')\n"

        # Unknown run returns 404
        missing_resp = client.post("/agent/runs/unknown-run/revert", json={})
        assert missing_resp.status_code == 404
    finally:
        workspace_root_registry.clear_all_in_memory()
        file_revert_registry.clear()


# ---------------------------------------------------------------------------
# Regex & context search


def test_search_supports_regex_and_context_lines_and_excludes_secrets(tmp_path: Path):
    (tmp_path / "code.py").write_text(
        "alpha = 1\ndef compute_total(items):\n    return sum(items)\nomega = 2\n",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text("compute_total=secret\n", encoding="utf-8")

    adapter = WorkspaceFileAdapter(str(tmp_path))
    matches = adapter.search_text(
        r"def\s+compute_\w+",
        is_regex=True,
        context_lines=1,
    )
    assert len(matches) == 1
    hit = matches[0]
    assert hit["path"] == "code.py"
    assert hit["line"] == 2
    assert hit["context_before"] == [{"line": 1, "text": "alpha = 1"}]
    assert hit["context_after"] == [{"line": 3, "text": "    return sum(items)"}]

    with pytest.raises(ValueError, match="Invalid regular expression"):
        adapter.search_text("[unclosed", is_regex=True)


# ---------------------------------------------------------------------------
# Read-only git_status & git_diff tools


def test_git_status_and_git_diff_redact_sensitive_files(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("GEIST_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    monkeypatch.delenv("GEIST_EXEC_BACKEND", raising=False)

    _init_git_repo(tmp_path)
    (tmp_path / "main.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SYNTHETIC_TOKEN=before\n", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(tmp_path), "add", "main.py", ".env"],
        check=True,
        timeout=30,
    )
    subprocess.run(
        ["git", "-C", str(tmp_path), "commit", "-m", "initial"],
        check=True,
        capture_output=True,
        timeout=30,
    )

    # Modify both main.py and .env
    (tmp_path / "main.py").write_text("x = 2\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SYNTHETIC_TOKEN=after\n", encoding="utf-8")

    registry = build_default_tool_registry()
    ctx = ToolContext(workspace_id=1, chat_id=1, run_id="git-run", workspace_root=str(tmp_path))

    status_res = registry.execute(ToolCall.create("workspace.git_status", {}), ctx)
    assert status_res.succeeded
    status_data = json.loads(status_res.content)
    paths = [entry["path"] for entry in status_data["entries"]]
    assert "main.py" in paths
    assert ".env" not in paths

    diff_res = registry.execute(ToolCall.create("workspace.git_diff", {}), ctx)
    assert diff_res.succeeded
    diff_data = json.loads(diff_res.content)
    assert "+x = 2" in diff_data["diff"]
    assert "SYNTHETIC_TOKEN" not in diff_data["diff"]

    # Explicit request for .env fails closed
    bad_diff = registry.execute(ToolCall.create("workspace.git_diff", {"path": ".env"}), ctx)
    assert not bad_diff.succeeded


def _write_with_approval(registry, tmp_path: Path, run_id: str, path: str, content: str):
    call = ToolCall.create("workspace.write_file", {"path": path, "content": content})
    context = ToolContext(
        workspace_id=1,
        chat_id=9,
        run_id=run_id,
        workspace_root=str(tmp_path),
        invocation_approval=InvocationApproval(call),
    )
    result = registry.execute(call, context)
    assert result.succeeded, result.content
    return result


def test_whole_run_revert_handles_repeated_edits_and_preserves_mode(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("GEIST_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    monkeypatch.delenv("GEIST_EXEC_BACKEND", raising=False)
    file_revert_registry.clear()

    script = tmp_path / "run.sh"
    script.write_text("echo v1\n", encoding="utf-8")
    script.chmod(0o755)

    registry = build_default_tool_registry()
    _write_with_approval(registry, tmp_path, "run-multi", "run.sh", "echo v2\n")
    _write_with_approval(registry, tmp_path, "run-multi", "run.sh", "echo v3\n")

    reverted = file_revert_registry.revert(1, "run-multi")

    assert len(reverted["reverted"]) == 2
    assert script.read_text(encoding="utf-8") == "echo v1\n"
    assert script.stat().st_mode & 0o777 == 0o755


def test_write_file_overwrites_non_utf8_file(tmp_path: Path):
    legacy = tmp_path / "legacy.txt"
    legacy.write_bytes("caf\xe9\n".encode("latin-1"))
    adapter = WorkspaceFileAdapter(str(tmp_path))

    preview = adapter.preview_write("legacy.txt", "cafe\n")
    assert preview["existed_before"] is True
    assert "+cafe" in preview["diff"]

    result = adapter.write_file("legacy.txt", "cafe\n")

    assert legacy.read_text(encoding="utf-8") == "cafe\n"
    assert result["existed_before"] is True


def test_git_tools_only_report_paths_inside_workspace_subdirectory(tmp_path: Path):
    _init_git_repo(tmp_path)
    sub = tmp_path / "sub"
    sub.mkdir()
    (tmp_path / "outside.txt").write_text("outside\n", encoding="utf-8")
    (sub / "inside.txt").write_text("inside\n", encoding="utf-8")
    (sub / "my secret.pem").write_text("PRIVATE-KEY-V1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True, timeout=30)
    subprocess.run(
        ["git", "-C", str(tmp_path), "commit", "-m", "initial"],
        check=True,
        capture_output=True,
        timeout=30,
    )
    (tmp_path / "outside.txt").write_text("outside changed\n", encoding="utf-8")
    (sub / "inside.txt").write_text("inside changed\n", encoding="utf-8")
    (sub / "new file.txt").write_text("spaced\n", encoding="utf-8")
    (sub / "my secret.pem").write_text("PRIVATE-KEY-V2\n", encoding="utf-8")

    adapter = WorkspaceFileAdapter(str(sub))
    status = adapter.git_status()
    diff = adapter.git_diff()

    paths = sorted(entry["path"] for entry in status["entries"])
    assert paths == ["inside.txt", "new file.txt"]
    assert status["entries_truncated"] is False
    assert "inside changed" in diff["diff"]
    assert "outside" not in diff["diff"]
    assert "PRIVATE-KEY" not in diff["diff"]

    capped = adapter.git_status(max_entries=1)
    assert len(capped["entries"]) == 1
    assert capped["entries_truncated"] is True
    assert capped["omitted_entries"] == 1

    with pytest.raises(ValueError, match="begin with '-'"):
        adapter.git_diff(path="--output=evil")
    with pytest.raises(ValueError, match="escapes"):
        adapter.git_diff(path="../outside.txt")


def test_search_rejects_nested_quantifier_redos_and_finds_hidden_config(tmp_path: Path):
    (tmp_path / ".eslintrc").write_text('{"root": true}\n', encoding="utf-8")
    adapter = WorkspaceFileAdapter(str(tmp_path))

    hits = adapter.search_text("root")
    assert any(hit["path"] == ".eslintrc" for hit in hits)

    with pytest.raises(ValueError, match="Nested regex quantifiers"):
        adapter.search_text("(a+)+$", is_regex=True)
    with pytest.raises(ValueError, match="backreferences"):
        adapter.search_text(r"(foo)\1", is_regex=True)


def test_expected_sha256_argument_rejects_non_hex_values(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("GEIST_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("GEIST_EXEC_WORKSPACE", raising=False)
    monkeypatch.delenv("GEIST_EXEC_BACKEND", raising=False)

    registry = build_default_tool_registry()
    call = ToolCall.create(
        "workspace.write_file",
        {"path": "a.txt", "content": "hi", "expected_sha256": "not-a-sha"},
    )
    ctx = ToolContext(
        workspace_id=1,
        chat_id=1,
        run_id="bad-sha",
        workspace_root=str(tmp_path),
        invocation_approval=InvocationApproval(call),
    )
    result = registry.execute(call, ctx)
    assert result.error == "invalid_arguments"
