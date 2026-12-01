# Plan 181: In-App Code Editing MVP & Native Workspace Sandbox (PHA-109)

## Existing Implementation

- `adapters/workspace_file_adapter.py`: Contained UTF-8 file primitives (`list_files`, `read_file`, `search_text`, `write_file`, `edit_file`) with path-traversal and sensitive-file filtering, bound to a single root.
- `app/services/coding_workspace.py`: Bridges `WorkspaceFileAdapter` and `ExecutionEnvironment` (`DockerExecutionEnvironment` / `LocalExecutionEnvironment`), currently driven only by startup environment variables (`GEIST_WORKSPACE_ROOT`, `GEIST_EXEC_WORKSPACE`, `GEIST_EXEC_BACKEND`).
- `app/services/execution/`: Abstract `ExecutionEnvironment`, `DockerExecutionEnvironment`, `LocalExecutionEnvironment` (unsandboxed with env scrubbing + hardline blocklist), and `factory.py`.
- `app/services/tool_registry.py` & `app/services/chat_orchestrator.py`: Native tool catalog, approval fingerprinting, and per-call approval enforcement.
- `client/geist/src/Components/ChatTextArea.tsx` & `EnhancedChatInput.tsx`: Tool call approval UI (currently raw JSON arguments) and chat input with `@` mentions.

## Architecture & 3-PR Stack

### PR 1: Per-Chat Workspace Root API & Docker-Free Native OS Sandboxing
- **`app/services/execution/sandbox.py`**: Zero-dependency `NativeSandboxExecutionEnvironment` wrapping local process execution:
  - **macOS (`darwin`)**: Generates strict Seatbelt SBPL profiles for `sandbox-exec -p` confining writes to `workspace_root` and a dedicated per-run temp dir, denying network by default, and denying reads of sensitive host credential paths (`~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.config`, `~/.netrc`, `~/.git-credentials`, `~/.npmrc`, Keychains, `.env` / `.env.*`).
  - **Linux (`linux`)**: Uses `bwrap` (bubblewrap) with read-only `/` bind, writable `workspace_root`, isolated `/tmp`, `--unshare-net` by default, and masked `$HOME` credential paths; fails closed if `bwrap` is unavailable.
  - **Windows / other**: Fails closed with explicit capability reporting.
  - Preserves `scrub_environment()`, `detect_hardline_command()`, and mandatory `requires_per_call_approval = True`.
- **`app/services/workspace_root_service.py` & `app/api/v1/endpoints/workspace.py`**:
  - Validates candidate workspace directories (rejects `/`, system directories, bare `$HOME`, sensitive credential directories, non-directories, symlink escapes).
  - Persists per-chat and workspace-default active `workspace_root` bindings without requiring startup env vars.
  - Exposes `GET/PUT/DELETE /api/v1/workspace` and `POST /api/v1/workspace/validate` gated by `OperatorCapability.TOOLS_MANAGE`.
- **Context & Registry Threading**:
  - Adds `workspace_root: str | None` to `ToolContext` and `CompleteTextParams`.
  - Threads per-chat `workspace_root` through `ChatOrchestrator`, `CodingWorkspace`, and `ToolRegistry` (including dynamic `terminal.run` via `NativeWorkspaceToolSource` when a chat binds a host workspace).

### PR 2: Deterministic Preimage-Guarded Edits, Per-Turn Revert & Developer Workspace Tools
- **Preimage Guard & Unified Diffs**:
  - Adds optional `expected_sha256` verification to `WorkspaceFileAdapter.write_file` and `edit_file` (atomic fail-closed on mismatch).
  - Returns before/after SHA-256 hashes and bounded unified diffs (`difflib.unified_diff`) on mutations and dry-run previews.
- **Per-Turn Revert Service & Endpoint**:
  - Records pre-mutation file snapshots per `(workspace_id, run_id, call_id)` and exposes `POST /agent/runs/{run_id}/revert` (gated by `OperatorCapability.TOOLS_EXECUTE`) with post-edit hash verification and optional `force` override.
- **Developer Workspace Tools**:
  - Upgrades `workspace.search` with `is_regex` and `context_lines` (using `rg` when available with pure-Python fallback, always enforcing ignore & sensitive filters).
  - Adds read-only `workspace.git_status` and `workspace.git_diff` tools (argv-only `git -C`, `--no-ext-diff --no-textconv`, redacting sensitive paths).
  - Adds `GET /api/v1/workspace/files` for bounded `@file` autocomplete listing.

### PR 3: Inline Diff Approval Cards, Revert UI, Workspace Picker & `@file` Autocomplete
- **`ChatTextArea.tsx`**: Renders unified diff cards (`+` / `-` / `@@` hunks) on `workspace.write_file` / `workspace.edit_file` proposals and completed edits, plus a per-edit **Revert** button.
- **`EnhancedChatInput.tsx`**: Adds active workspace folder badge/picker (supporting `window.geistDesktop?.selectDirectory` with browser path modal fallback) and `@path/to/file` autocomplete backed by `/api/v1/workspace/files`.

## Verification
- Backend unit tests for Seatbelt SBPL generation, Linux `bwrap` args, Windows fail-closed, workspace root validation/API, and macOS `sandbox-exec` integration tests verifying out-of-workspace writes and `~/.ssh`/`.env` reads are blocked.
- Backend unit tests for SHA-256 preimage mismatch, unified diff previews, per-turn revert, regex/context search, and read-only git tools.
- Frontend React tests for diff cards, revert trigger, workspace picker, and `@file` autocomplete.
