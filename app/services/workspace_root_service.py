"""Validated per-chat and default workspace root management."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

from app.services.execution.factory import configured_workspace_root


logger = logging.getLogger(__name__)

_FORBIDDEN_EXACT_DIRS = frozenset(
    {
        "/",
        "/Applications",
        "/bin",
        "/boot",
        "/dev",
        "/etc",
        "/lib",
        "/lib64",
        "/Library",
        "/opt",
        "/private",
        "/private/etc",
        "/private/tmp",
        "/private/var",
        "/proc",
        "/root",
        "/sbin",
        "/sys",
        "/System",
        "/tmp",  # nosec B108 - rejecting bare /tmp as a workspace root
        "/usr",
        "/var",
    }
)

_SENSITIVE_DIR_SEGMENTS = frozenset(
    {
        ".aws",
        ".config",
        ".git",
        ".gnupg",
        ".ssh",
        "keychains",
    }
)


def _sqlite_database_dir() -> Path | None:
    """Return the resolved parent directory of a file-backed SQLite DB, if active."""
    try:
        from sqlalchemy.engine import make_url

        from app.models.database.database import DATABASE_CONFIG

        parsed = make_url(DATABASE_CONFIG.database_url)
        if (
            parsed.get_backend_name() == "sqlite"
            and parsed.database
            and parsed.database != ":memory:"
        ):
            return Path(parsed.database).expanduser().resolve(strict=False).parent
    except Exception:
        logger.debug("Could not resolve SQLite database directory", exc_info=True)
    return None


def _workspace_state_dir() -> Path | None:
    """Return the resolved parent directory of GEIST_WORKSPACE_STATE_PATH, if configured."""
    override = os.getenv("GEIST_WORKSPACE_STATE_PATH", "").strip()
    if override:
        return Path(override).expanduser().resolve(strict=False).parent
    return None


def validate_workspace_root(raw_path: str) -> str:
    """Validate and normalize a candidate host workspace directory.

    Rejects missing paths, non-directories, filesystem roots, OS system
    directories, bare ``$HOME``, sensitive credential directories, and
    symlinks whose target escapes into forbidden locations.
    """
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("Workspace root path must not be empty")
    if "\x00" in raw_path or "\n" in raw_path or "\r" in raw_path:
        raise ValueError("Workspace root path contains invalid control characters")

    expanded = Path(raw_path.strip()).expanduser()
    try:
        resolved = expanded.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError(f"Workspace root does not exist: {raw_path}") from error

    if not resolved.is_dir():
        raise ValueError(f"Workspace root must be a directory: {raw_path}")

    resolved_str = str(resolved)
    if resolved == resolved.parent:
        raise ValueError("Filesystem root cannot be used as a workspace root")

    normalized_posix = resolved.as_posix()
    for forbidden in _FORBIDDEN_EXACT_DIRS:
        if normalized_posix == forbidden:
            raise ValueError(f"System directory cannot be used as a workspace root: {resolved_str}")
        if forbidden in {"/etc", "/private/etc", "/proc", "/sys", "/dev", "/System", "/root"} and (
            normalized_posix.startswith(forbidden + "/")
        ):
            raise ValueError(f"System directory cannot be used as a workspace root: {resolved_str}")

    try:
        home_dir = Path.home().resolve(strict=False)
    except RuntimeError:
        home_dir = None
    if home_dir is not None and resolved == home_dir:
        raise ValueError(
            "Home directory cannot be used directly as a workspace root; choose a project subdirectory"
        )
    if home_dir is not None and home_dir.is_relative_to(resolved):
        raise ValueError(
            "Directories containing the home directory cannot be used as a workspace root"
        )

    lowered_parts = [part.lower() for part in resolved.parts]
    for segment in _SENSITIVE_DIR_SEGMENTS:
        if segment in lowered_parts:
            raise ValueError(f"Sensitive directory '{segment}' cannot be used as a workspace root")
    if (
        home_dir is not None
        and len(resolved.parts) >= len(home_dir.parts) + 1
        and resolved.parts[: len(home_dir.parts)] == home_dir.parts
    ):
        rel_parts = [part.lower() for part in resolved.parts[len(home_dir.parts) :]]
        if rel_parts[:2] == ["library", "keychains"] or rel_parts[:2] == ["library", "cookies"]:
            raise ValueError(
                "Sensitive macOS Library credential directory cannot be a workspace root"
            )

    db_dir = _sqlite_database_dir()
    if db_dir is not None and (
        resolved == db_dir
        or (db_dir.name in {"data", ".geist"} and resolved.is_relative_to(db_dir))
    ):
        raise ValueError(
            "Geist database directory cannot be used as a workspace root"
        )
    state_dir = _workspace_state_dir()
    if state_dir is not None and resolved == state_dir:
        raise ValueError(
            "Geist workspace state directory cannot be used as a workspace root"
        )

    return resolved_str


def _revalidated_root(stored: str | None) -> str | None:
    """Return a persisted root only if it still passes validation (it may have been swapped)."""
    if not stored:
        return None
    try:
        return validate_workspace_root(stored)
    except ValueError:
        return None


def _validated_env_workspace_root() -> str | None:
    """Return the env-configured workspace root only if it passes standard validation."""
    try:
        candidate = configured_workspace_root()
        return validate_workspace_root(candidate) if candidate else None
    except ValueError:
        return None


class _SuppressInvalidInt:
    """Context manager ignoring ValueError when parsing persisted integer keys."""

    def __enter__(self) -> None:
        return None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: Any,
    ) -> bool:
        return exc_type is ValueError


class WorkspaceRootRegistry:
    """Thread-safe store for per-chat and default active workspace roots.

    Persists cleanly beside the configured SQLite database file (or stays
    in-memory for ``:memory:`` databases) so per-chat workspace selections
    survive restarts while remaining isolated in tests.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._defaults: dict[int, str] = {}
        self._chats: dict[tuple[int, int], str] = {}
        self._loaded_path: Path | None = None
        self._loaded_stat: tuple[int, int] | None = None
        self._cached_db_url: str | None = None
        self._cached_db_state_path: Path | None = None

    def _state_file_path(self) -> Path | None:
        override = os.getenv("GEIST_WORKSPACE_STATE_PATH", "").strip()
        if override:
            return Path(override).expanduser().resolve()
        try:
            from app.models.database.database import DATABASE_CONFIG

            db_url = DATABASE_CONFIG.database_url
            if db_url == self._cached_db_url:
                return self._cached_db_state_path
            from sqlalchemy.engine import make_url

            parsed = make_url(db_url)
            resolved_path: Path | None = None
            if (
                parsed.get_backend_name() == "sqlite"
                and parsed.database
                and parsed.database != ":memory:"
            ):
                db_path = Path(parsed.database).expanduser().resolve()
                resolved_path = db_path.with_suffix(".workspaces.json")
            self._cached_db_url = db_url
            self._cached_db_state_path = resolved_path
            return resolved_path
        except Exception:
            logger.debug(
                "Could not resolve workspace state file from DATABASE_CONFIG", exc_info=True
            )
        return None

    @staticmethod
    def _file_stat_token(path: Path | None) -> tuple[int, int] | None:
        if path is None:
            return None
        try:
            st = path.stat()
            return (st.st_mtime_ns, st.st_ino)
        except OSError:
            return None

    def _ensure_loaded_locked(self) -> None:
        state_path = self._state_file_path()
        current_stat = self._file_stat_token(state_path)
        if state_path == self._loaded_path and current_stat == self._loaded_stat:
            return
        self._defaults.clear()
        self._chats.clear()
        self._loaded_path = state_path
        self._loaded_stat = current_stat
        if state_path is None or current_stat is None:
            return
        try:
            raw = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning("Could not read workspace state file %s; starting empty", state_path)
            return
        if not isinstance(raw, dict):
            return
        for key, value in (raw.get("defaults") or {}).items():
            if isinstance(value, str) and value:
                with _SuppressInvalidInt():
                    self._defaults[int(key)] = value
        for key, value in (raw.get("chats") or {}).items():
            if isinstance(value, str) and value and ":" in str(key):
                ws_part, chat_part = str(key).split(":", 1)
                with _SuppressInvalidInt():
                    self._chats[(int(ws_part), int(chat_part))] = value

    def _persist_locked(self) -> None:
        state_path = self._state_file_path()
        if state_path is None:
            return
        payload = {
            "defaults": {str(ws_id): path for ws_id, path in self._defaults.items()},
            "chats": {f"{ws_id}:{chat_id}": path for (ws_id, chat_id), path in self._chats.items()},
        }
        try:
            state_path.parent.mkdir(parents=True, exist_ok=True)
            fd, temp_name = tempfile.mkstemp(
                prefix=".workspaces.",
                suffix=".tmp",
                dir=state_path.parent,
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle, indent=2, sort_keys=True)
                os.replace(temp_name, state_path)
                self._loaded_path = state_path
                self._loaded_stat = self._file_stat_token(state_path)
            finally:
                if os.path.exists(temp_name):
                    os.unlink(temp_name)
        except OSError:
            logger.warning("Could not persist workspace state file %s", state_path, exc_info=True)

    def set_workspace_root(
        self,
        workspace_id: int,
        workspace_root: str | None,
        *,
        chat_id: int | None = None,
    ) -> str | None:
        """Set or clear a validated workspace root for a chat or operator workspace."""
        validated = (
            validate_workspace_root(workspace_root)
            if workspace_root is not None and workspace_root.strip()
            else None
        )
        with self._lock:
            self._ensure_loaded_locked()
            if chat_id is not None:
                if validated is None:
                    self._chats.pop((workspace_id, chat_id), None)
                else:
                    self._chats[(workspace_id, chat_id)] = validated
            else:
                if validated is None:
                    self._defaults.pop(workspace_id, None)
                else:
                    self._defaults[workspace_id] = validated
            self._persist_locked()
        from app.services.execution.processes import process_manager

        if self is workspace_root_registry:
            process_manager.close_chat(workspace_id, chat_id, changed_only=True)
        return validated

    def get_chat_workspace_root(self, workspace_id: int, chat_id: int) -> str | None:
        """Return the chat-specific workspace root if still valid, else None."""
        with self._lock:
            self._ensure_loaded_locked()
            stored = self._chats.get((workspace_id, chat_id))
        return _revalidated_root(stored)

    def get_default_workspace_root(self, workspace_id: int) -> str | None:
        """Return the operator-selected default workspace root if still valid."""
        with self._lock:
            self._ensure_loaded_locked()
            stored = self._defaults.get(workspace_id)
        return _revalidated_root(stored)

    def resolve_workspace_root(
        self,
        workspace_id: int,
        chat_id: int | None = None,
    ) -> tuple[str | None, str]:
        """Resolve active workspace root and its source ('chat'|'default'|'environment'|'none')."""
        if chat_id is not None:
            chat_root = self.get_chat_workspace_root(workspace_id, chat_id)
            if chat_root is not None:
                return chat_root, "chat"
        default_root = self.get_default_workspace_root(workspace_id)
        if default_root is not None:
            return default_root, "default"
        env_root = _validated_env_workspace_root()
        if env_root is not None:
            return env_root, "environment"
        return None, "none"

    def describe(self, workspace_id: int, chat_id: int | None = None) -> dict[str, Any]:
        """Return structured workspace root state for API responses."""
        active_root, source = self.resolve_workspace_root(workspace_id, chat_id)
        chat_root = (
            self.get_chat_workspace_root(workspace_id, chat_id) if chat_id is not None else None
        )
        default_root = self.get_default_workspace_root(workspace_id)
        env_root = _validated_env_workspace_root()
        return {
            "workspace_root": active_root,
            "chat_id": chat_id,
            "chat_workspace_root": chat_root,
            "default_workspace_root": default_root,
            "env_workspace_root": env_root,
            "source": source,
        }

    def clear_all_in_memory(self) -> None:
        """Reset cached state (for tests)."""
        with self._lock:
            self._defaults.clear()
            self._chats.clear()
            self._loaded_path = None
            self._loaded_stat = None
            self._cached_db_url = None
            self._cached_db_state_path = None


workspace_root_registry = WorkspaceRootRegistry()
