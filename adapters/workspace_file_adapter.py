"""Contained, text-only workspace primitives for coding agents."""

from __future__ import annotations

import difflib
import fnmatch
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess  # nosec B404 - argv-only read-only rg/git invocations
import tempfile
import time
from pathlib import Path
from typing import Any


DEFAULT_IGNORED_DIRECTORIES = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
}
ALLOWED_ENV_TEMPLATES = {".env.example", ".env.sample", ".env.template"}
SENSITIVE_FILENAMES = {
    ".env",
    ".envrc",
    "id_dsa",
    "id_ed25519",
    "id_rsa",
    ".aws",
    ".ssh",
    ".gnupg",
    ".git-credentials",
    ".npmrc",
    ".netrc",
    ".pgpass",
    "secrets",
}
SENSITIVE_SUFFIXES = {".key", ".p12", ".pem"}
MAX_SEARCH_FILE_BYTES = 1_000_000
MAX_EDIT_FILE_BYTES = 5_000_000
MAX_DIFF_CHARS = 50_000
MAX_REGEX_LENGTH = 500
MAX_CONTEXT_LINES = 10
MAX_GIT_STATUS_ENTRIES = 500
PYTHON_SEARCH_TIMEOUT_SECONDS = 5.0
GIT_COMMAND_TIMEOUT_SECONDS = 15


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _decode_preimage_for_diff(before_bytes: bytes) -> str:
    """Decode pre-mutation bytes for unified diffs without failing on binary/large files."""
    if len(before_bytes) > MAX_EDIT_FILE_BYTES:
        return "[previous content too large to diff]\n"
    return before_bytes.decode("utf-8", errors="replace")


def _reject_unsafe_regex(pattern: str) -> None:
    """Reject regex patterns prone to catastrophic backtracking in Python's re engine."""
    in_char_class = False
    escaped = False
    group_has_quantifier: list[bool] = []
    index = 0
    length = len(pattern)

    while index < length:
        ch = pattern[index]
        if escaped:
            if not in_char_class and ch in "123456789":
                raise ValueError("Regex backreferences are not supported in workspace search")
            escaped = False
            index += 1
            continue
        if ch == "\\":
            escaped = True
            index += 1
            continue
        if in_char_class:
            if ch == "]":
                in_char_class = False
            index += 1
            continue
        if ch == "[":
            in_char_class = True
            index += 1
            continue
        if ch == "(":
            if pattern[index : index + 4] == "(?P=":
                raise ValueError("Regex backreferences are not supported in workspace search")
            group_has_quantifier.append(False)
            index += 1
            continue
        if ch == ")":
            contained_quantifier = group_has_quantifier.pop() if group_has_quantifier else False
            next_ch = pattern[index + 1] if index + 1 < length else ""
            if contained_quantifier and next_ch in {"+", "*", "{"}:
                raise ValueError("Nested regex quantifiers are not supported in workspace search")
            if contained_quantifier and group_has_quantifier:
                group_has_quantifier[-1] = True
            index += 1
            continue
        if ch in {"+", "*", "{"} and group_has_quantifier:
            group_has_quantifier[-1] = True
        index += 1


def _build_unified_diff(
    relative_path: str,
    before_text: str,
    after_text: str,
    *,
    existed_before: bool,
    max_chars: int = MAX_DIFF_CHARS,
) -> tuple[str, bool]:
    """Generate a bounded unified diff between before_text and after_text."""
    from_label = f"a/{relative_path}" if existed_before else "/dev/null"
    to_label = f"b/{relative_path}"
    before_lines = before_text.splitlines(keepends=True) if existed_before else []
    after_lines = after_text.splitlines(keepends=True)
    diff_lines = list(
        difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=from_label,
            tofile=to_label,
            lineterm="\n",
        )
    )
    rendered = "".join(diff_lines)
    if len(rendered) <= max_chars:
        return rendered, False
    marker = "\n... [diff truncated]\n"
    return rendered[: max(0, max_chars - len(marker))] + marker, True


def _validate_expected_sha256(
    expected_sha256: str | None,
    *,
    existed_before: bool,
    before_sha256: str | None,
) -> None:
    if expected_sha256 is None:
        return
    normalized = expected_sha256.strip().lower()
    if not normalized:
        if existed_before:
            raise ValueError(
                "Preimage hash mismatch: expected new file, but target already exists; "
                "file was not changed"
            )
        return
    if not existed_before or before_sha256 is None:
        raise ValueError("Preimage hash mismatch: target file does not exist; file was not changed")
    if before_sha256 != normalized:
        raise ValueError(
            f"Preimage hash mismatch: expected {normalized}, found {before_sha256}; "
            "file was not changed"
        )


class WorkspaceFileAdapter:
    """Read and mutate UTF-8 text files beneath one configured root."""

    def __init__(self, file_root: str = ".") -> None:
        self.file_root = Path(file_root).expanduser().resolve()
        if not self.file_root.is_dir():
            raise ValueError(f"Workspace root is not a directory: {file_root}")

    def list_files(
        self,
        path: str = "",
        pattern: str = "*",
        limit: int = 200,
    ) -> list[str]:
        search_root = self._resolve(path or ".", require_file=False)
        if not search_root.is_dir():
            raise NotADirectoryError(f"Not a directory: {path or '.'}")

        files: list[str] = []
        for root, directories, filenames in os.walk(search_root, followlinks=False):
            directories[:] = sorted(
                directory
                for directory in directories
                if directory not in DEFAULT_IGNORED_DIRECTORIES
                and not self._is_sensitive(directory)
                and not (Path(root) / directory).is_symlink()
            )
            for filename in sorted(filenames):
                candidate = Path(root) / filename
                if candidate.is_symlink():
                    continue
                relative = candidate.relative_to(self.file_root).as_posix()
                if self._is_sensitive(relative) or not fnmatch.fnmatch(relative, pattern):
                    continue
                files.append(relative)
                if len(files) >= limit:
                    return files
        return files

    def read_file(
        self,
        path: str,
        start_line: int = 1,
        end_line: int | None = None,
        max_chars: int = 100_000,
    ) -> dict[str, Any]:
        target = self._resolve(path, require_file=True)
        if end_line is not None and end_line < start_line:
            raise ValueError("end_line must be greater than or equal to start_line")

        raw_bytes = target.read_bytes()
        file_sha256 = _sha256_bytes(raw_bytes)
        text = raw_bytes.decode("utf-8")

        selected: list[str] = []
        selected_end = start_line - 1
        character_count = 0
        for line_number, line in enumerate(text.splitlines(keepends=True), start=1):
            if line_number < start_line:
                continue
            if end_line is not None and line_number > end_line:
                break
            remaining = max_chars - character_count
            if remaining <= 0:
                break
            selected.append(line[:remaining])
            character_count += min(len(line), remaining)
            selected_end = line_number
            if len(line) > remaining:
                break
        return {
            "path": self._relative(target),
            "start_line": start_line,
            "end_line": selected_end,
            "content": "".join(selected),
            "truncated": character_count >= max_chars,
            "sha256": file_sha256,
        }

    def search_text(
        self,
        query: str,
        path: str = "",
        pattern: str = "*",
        case_sensitive: bool = False,
        limit: int = 100,
        is_regex: bool = False,
        context_lines: int = 0,
    ) -> list[dict[str, Any]]:
        bounded_context = max(0, min(int(context_lines), MAX_CONTEXT_LINES))
        if is_regex:
            if len(query) > MAX_REGEX_LENGTH:
                raise ValueError(
                    f"Regex pattern exceeds maximum length of {MAX_REGEX_LENGTH} characters"
                )
            _reject_unsafe_regex(query)

        flags = 0 if case_sensitive else re.IGNORECASE
        regex_source = query if is_regex else re.escape(query)
        try:
            expression = re.compile(regex_source, flags)
        except re.error as error:
            raise ValueError(f"Invalid regular expression: {error}") from error

        if pattern == "*" and bounded_context == 0:
            rg_matches = self._search_with_ripgrep(
                query=query,
                path=path,
                case_sensitive=case_sensitive,
                limit=limit,
                is_regex=is_regex,
            )
            if rg_matches is not None:
                return rg_matches

        deadline = time.monotonic() + PYTHON_SEARCH_TIMEOUT_SECONDS
        matches: list[dict[str, Any]] = []
        for relative in self.list_files(path=path, pattern=pattern, limit=10_000):
            if time.monotonic() > deadline:
                break
            target = self._resolve(relative, require_file=True)
            if target.stat().st_size > MAX_SEARCH_FILE_BYTES:
                continue
            try:
                lines = target.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                continue
            for idx, line in enumerate(lines):
                if idx % 256 == 0 and time.monotonic() > deadline:
                    return matches
                match = expression.search(line)
                if match is None:
                    continue
                entry: dict[str, Any] = {
                    "path": relative,
                    "line": idx + 1,
                    "column": match.start() + 1,
                    "text": line[:1000],
                }
                if bounded_context > 0:
                    start_before = max(0, idx - bounded_context)
                    end_after = min(len(lines), idx + 1 + bounded_context)
                    entry["context_before"] = [
                        {"line": line_idx + 1, "text": lines[line_idx][:1000]}
                        for line_idx in range(start_before, idx)
                    ]
                    entry["context_after"] = [
                        {"line": line_idx + 1, "text": lines[line_idx][:1000]}
                        for line_idx in range(idx + 1, end_after)
                    ]
                matches.append(entry)
                if len(matches) >= limit:
                    return matches
        return matches

    def _search_with_ripgrep(
        self,
        *,
        query: str,
        path: str,
        case_sensitive: bool,
        limit: int,
        is_regex: bool,
    ) -> list[dict[str, Any]] | None:
        rg_binary = shutil.which("rg")
        if rg_binary is None:
            return None
        search_root = self._resolve(path or ".", require_file=False)
        argv = [
            rg_binary,
            "--json",
            "--hidden",
            "--no-ignore",
            "--no-follow",
            "--max-filesize",
            str(MAX_SEARCH_FILE_BYTES),
            "--color",
            "never",
        ]
        if not case_sensitive:
            argv.append("--ignore-case")
        if not is_regex:
            argv.append("--fixed-strings")
        for ignored in sorted(DEFAULT_IGNORED_DIRECTORIES):
            argv.extend(["--glob", f"!{ignored}/**"])
        argv.extend(["--", query, str(search_root)])
        try:
            proc = subprocess.run(  # nosec B603 - argv-only rg invocation
                argv,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if proc.returncode not in (0, 1):
            return None

        matches: list[dict[str, Any]] = []
        for raw_line in proc.stdout.splitlines():
            if not raw_line:
                continue
            try:
                event = json.loads(raw_line)
            except ValueError:
                continue
            if event.get("type") != "match":
                continue
            data = event.get("data") or {}
            file_text = (data.get("path") or {}).get("text")
            if not isinstance(file_text, str):
                continue
            candidate = Path(file_text).resolve(strict=False)
            if os.path.commonpath([self.file_root, candidate]) != str(self.file_root):
                continue
            relative = candidate.relative_to(self.file_root).as_posix()
            if self._is_sensitive(relative) or any(
                part.lower() in DEFAULT_IGNORED_DIRECTORIES for part in Path(relative).parts
            ):
                continue
            submatches = data.get("submatches") or []
            raw_line_text = str((data.get("lines") or {}).get("text") or "")
            byte_start = int(submatches[0].get("start", 0)) if submatches else 0
            column = (
                len(raw_line_text.encode("utf-8")[:byte_start].decode("utf-8", errors="ignore")) + 1
            )
            line_text = raw_line_text.rstrip("\r\n")[:1000]
            matches.append(
                {
                    "path": relative,
                    "line": int(data.get("line_number") or 1),
                    "column": column,
                    "text": line_text,
                }
            )
            if len(matches) >= limit:
                break
        return matches

    def preview_write(
        self,
        path: str,
        content: str,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Compute a dry-run unified diff and preimage/postimage hashes without writing."""
        target = self._resolve(path, allow_missing=True)
        if target.is_symlink():
            raise ValueError("Refusing to write through a symlink")
        existed_before = target.exists()
        if existed_before:
            before_bytes = target.read_bytes()
            before_sha256: str | None = _sha256_bytes(before_bytes)
            before_text = _decode_preimage_for_diff(before_bytes)
        else:
            before_sha256 = None
            before_text = ""

        _validate_expected_sha256(
            expected_sha256,
            existed_before=existed_before,
            before_sha256=before_sha256,
        )
        relative = self._relative(target)
        after_bytes = content.encode("utf-8")
        after_sha256 = _sha256_bytes(after_bytes)
        diff_text, diff_truncated = _build_unified_diff(
            relative,
            before_text,
            content,
            existed_before=existed_before,
        )
        return {
            "path": relative,
            "existed_before": existed_before,
            "before_sha256": before_sha256,
            "after_sha256": after_sha256,
            "diff": diff_text,
            "diff_truncated": diff_truncated,
        }

    def preview_edit(
        self,
        path: str,
        old_text: str,
        new_text: str,
        expected_replacements: int = 1,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Compute a dry-run unified diff for an exact edit without mutating the file."""
        target = self._resolve(path, require_file=True)
        if target.is_symlink():
            raise ValueError("Refusing to edit through a symlink")
        if target.stat().st_size > MAX_EDIT_FILE_BYTES:
            raise ValueError("file is too large for an exact workspace edit")
        before_bytes = target.read_bytes()
        before_sha256 = _sha256_bytes(before_bytes)
        _validate_expected_sha256(
            expected_sha256,
            existed_before=True,
            before_sha256=before_sha256,
        )
        content = before_bytes.decode("utf-8")
        actual_replacements = content.count(old_text)
        if actual_replacements != expected_replacements:
            raise ValueError(
                f"Expected {expected_replacements} matching block(s), found "
                f"{actual_replacements}; file was not changed"
            )
        updated = content.replace(old_text, new_text)
        relative = self._relative(target)
        after_sha256 = _sha256_bytes(updated.encode("utf-8"))
        diff_text, diff_truncated = _build_unified_diff(
            relative,
            content,
            updated,
            existed_before=True,
        )
        return {
            "path": relative,
            "existed_before": True,
            "before_sha256": before_sha256,
            "after_sha256": after_sha256,
            "replacements": actual_replacements,
            "diff": diff_text,
            "diff_truncated": diff_truncated,
        }

    def write_file(
        self,
        path: str,
        content: str,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        target = self._resolve(path, allow_missing=True)
        if target.is_symlink():
            raise ValueError("Refusing to write through a symlink")
        existed_before = target.exists()
        if existed_before:
            before_bytes = target.read_bytes()
            before_sha256: str | None = _sha256_bytes(before_bytes)
            before_text = _decode_preimage_for_diff(before_bytes)
            previous_mode: int | None = stat.S_IMODE(target.stat().st_mode)
        else:
            before_sha256 = None
            before_text = ""
            previous_mode = None

        _validate_expected_sha256(
            expected_sha256,
            existed_before=existed_before,
            before_sha256=before_sha256,
        )

        target.parent.mkdir(parents=True, exist_ok=True)
        after_bytes = content.encode("utf-8")
        after_sha256 = _sha256_bytes(after_bytes)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            delete=False,
        ) as temporary:
            temporary.write(after_bytes)
            temporary_path = Path(temporary.name)
        try:
            if previous_mode is not None:
                temporary_path.chmod(previous_mode)
            if target.is_symlink():
                raise ValueError("Refusing to write through a symlink")
            os.replace(temporary_path, target)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

        relative = self._relative(target)
        diff_text, diff_truncated = _build_unified_diff(
            relative,
            before_text,
            content,
            existed_before=existed_before,
        )
        return {
            "path": relative,
            "characters_written": len(content),
            "existed_before": existed_before,
            "before_sha256": before_sha256,
            "after_sha256": after_sha256,
            "diff": diff_text,
            "diff_truncated": diff_truncated,
        }

    def edit_file(
        self,
        path: str,
        old_text: str,
        new_text: str,
        expected_replacements: int = 1,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        target = self._resolve(path, require_file=True)
        if target.is_symlink():
            raise ValueError("Refusing to edit through a symlink")
        if target.stat().st_size > MAX_EDIT_FILE_BYTES:
            raise ValueError("file is too large for an exact workspace edit")
        before_bytes = target.read_bytes()
        before_sha256 = _sha256_bytes(before_bytes)
        _validate_expected_sha256(
            expected_sha256,
            existed_before=True,
            before_sha256=before_sha256,
        )
        content = before_bytes.decode("utf-8")
        actual_replacements = content.count(old_text)
        if actual_replacements != expected_replacements:
            raise ValueError(
                f"Expected {expected_replacements} matching block(s), found "
                f"{actual_replacements}; file was not changed"
            )
        result = self.write_file(
            self._relative(target),
            content.replace(old_text, new_text),
            expected_sha256=before_sha256,
        )
        result["replacements"] = actual_replacements
        return result

    def _run_git(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        git_binary = shutil.which("git")
        if git_binary is None:
            raise RuntimeError("git executable was not found on PATH")
        env = dict(os.environ)
        env["GIT_TERMINAL_PROMPT"] = "0"
        env["GIT_CONFIG_NOSYSTEM"] = "1"
        hardening = [
            "-c",
            "core.quotePath=false",
            "-c",
            "core.fsmonitor=false",
            "-c",
            f"core.hooksPath={os.devnull}",
        ]
        return subprocess.run(  # nosec B603 - argv-only read-only git invocation
            [git_binary, "-C", str(self.file_root), *hardening, *args],
            capture_output=True,
            text=True,
            timeout=GIT_COMMAND_TIMEOUT_SECONDS,
            env=env,
            check=False,
        )

    def _git_prefix(self) -> str:
        """Return the workspace root's path inside its repository (e.g. ``sub/``)."""
        proc = self._run_git(["rev-parse", "--show-prefix"])
        if proc.returncode != 0:
            raise ValueError(proc.stderr.strip() or "Not a git repository")
        return proc.stdout.strip()

    def git_status(self, max_entries: int = MAX_GIT_STATUS_ENTRIES) -> dict[str, Any]:
        """Return read-only git branch and porcelain status with sensitive paths filtered out.

        Only paths under the workspace root are reported, relative to that root.
        """
        prefix = self._git_prefix()
        proc = self._run_git(["status", "--porcelain=v1", "-b", "-z", "--", "."])
        if proc.returncode != 0:
            raise ValueError(proc.stderr.strip() or "Not a git repository")
        branch = ""
        entries: list[dict[str, str]] = []
        omitted_entries = 0
        bounded_limit = max(1, int(max_entries))
        records = proc.stdout.split("\0")
        index = 0
        while index < len(records):
            record = records[index]
            index += 1
            if record.startswith("## "):
                branch = record[3:].strip()
                continue
            if len(record) < 4:
                continue
            status_code = record[:2]
            paths = [record[3:]]
            if "R" in status_code or "C" in status_code:
                if index < len(records):
                    paths.append(records[index])
                index += 1
            relative_paths = [
                path[len(prefix) :] if prefix and path.startswith(prefix) else path
                for path in paths
            ]
            if any(self._is_sensitive(path) for path in relative_paths):
                continue
            if len(entries) >= bounded_limit:
                omitted_entries += 1
                continue
            display = (
                f"{relative_paths[1]} -> {relative_paths[0]}"
                if len(relative_paths) == 2
                else relative_paths[0]
            )
            entries.append({"status": status_code, "path": display})
        return {
            "branch": branch,
            "clean": len(entries) == 0 and omitted_entries == 0,
            "entries": entries,
            "entries_truncated": omitted_entries > 0,
            "omitted_entries": omitted_entries,
        }

    def git_diff(
        self,
        path: str = "",
        staged: bool = False,
        max_chars: int = MAX_DIFF_CHARS,
    ) -> dict[str, Any]:
        """Return a bounded read-only git diff with sensitive file sections redacted."""
        argv = ["diff", "--no-ext-diff", "--no-textconv", "--relative"]
        if staged:
            argv.append("--staged")
        resolved_relative = ""
        pathspec = ["."]
        if path:
            if path.startswith("-"):
                raise ValueError("path must not begin with '-'")
            target = self._resolve(path, allow_missing=True)
            resolved_relative = self._relative(target)
            pathspec = [resolved_relative]
        names = self._run_git([*argv, "--name-only", "-z", "--", *pathspec])
        if names.returncode != 0:
            raise ValueError(names.stderr.strip() or "Could not compute git diff")
        # Exclude sensitive files by pathspec so quoted or unusual names cannot slip
        # past the header-based redaction below.
        excluded = [
            f":(exclude,literal){name}"
            for name in names.stdout.split("\0")
            if name and self._is_sensitive(name)
        ]
        proc = self._run_git([*argv, "--", *pathspec, *excluded])
        if proc.returncode != 0:
            raise ValueError(proc.stderr.strip() or "Could not compute git diff")

        filtered_sections: list[str] = []
        current_section: list[str] = []
        skip_section = False

        def flush() -> None:
            if current_section and not skip_section:
                filtered_sections.append("".join(current_section))

        for line in proc.stdout.splitlines(keepends=True):
            if line.startswith("diff --git "):
                flush()
                current_section = [line]
                # Parse "diff --git a/<p1> b/<p2>"
                parts = line.strip().split()
                touched = [p[2:] if p.startswith(("a/", "b/")) else p for p in parts[2:4]]
                skip_section = any(self._is_sensitive(item) for item in touched)
            else:
                current_section.append(line)
        flush()

        diff_text = "".join(filtered_sections)
        truncated = len(diff_text) > max_chars
        if truncated:
            marker = "\n... [diff truncated]\n"
            diff_text = diff_text[: max(0, max_chars - len(marker))] + marker

        return {
            "path": resolved_relative or None,
            "staged": staged,
            "diff": diff_text,
            "truncated": truncated,
        }

    def _resolve(
        self,
        path: str,
        *,
        require_file: bool = False,
        allow_missing: bool = False,
    ) -> Path:
        candidate_path = Path(path)
        if candidate_path.is_absolute():
            raise ValueError("path must be relative to the workspace root")
        candidate = (self.file_root / candidate_path).resolve(strict=False)
        if os.path.commonpath([self.file_root, candidate]) != str(self.file_root):
            raise ValueError("path escapes the workspace root")
        relative = self._relative(candidate)
        if self._is_sensitive(relative) or any(
            part.lower() in DEFAULT_IGNORED_DIRECTORIES for part in Path(relative).parts
        ):
            raise ValueError("sensitive credential files are not available to workspace tools")
        if not allow_missing and not candidate.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if require_file and not candidate.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        return candidate

    def _relative(self, path: Path) -> str:
        return path.relative_to(self.file_root).as_posix()

    @staticmethod
    def _is_sensitive(path: str) -> bool:
        for part in Path(path).parts:
            lowered = part.lower()
            if lowered in ALLOWED_ENV_TEMPLATES:
                continue
            if lowered in SENSITIVE_FILENAMES or lowered.startswith(".env."):
                return True
            if fnmatch.fnmatch(lowered, "service-account*.json"):
                return True
            if Path(lowered).suffix in SENSITIVE_SUFFIXES:
                return True
        return False
