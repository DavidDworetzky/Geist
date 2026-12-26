"""Resolve a project from the saved chat and local workspace registry only."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import TypedDict

from adapters.workspace_file_adapter import WorkspaceFileAdapter
from app.models.database.chat_session import ChatSession
from app.models.database.database import SessionLocal
from app.models.database.project import ProjectPreferences
from app.services.workspace_root_service import workspace_root_registry


project_lock = threading.RLock()
_PRIVATE_NAME = re.compile(
    r"(?:^|[-_. ])(?:secrets?|credentials?|private|tokens?|passwords?|passwd|api[-_]?keys?|"
    r"auth|cookies?|keychain|id_rsa|id_ed25519)(?:$|[-_. ])",
    re.I,
)
_PRIVATE_CONTENT = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|"
    r"(?:api[ _-]?key|password|passwd|secret|token|authorization|credential|access[ _-]?key)"
    r"[\w.-]*[\"']?\s*[:=]\s*\S|"
    r"\b(?:bearer\s+[A-Za-z0-9._/-]{8,}|sk-[A-Za-z0-9_-]{12,}|"
    r"gh[pousr]_[A-Za-z0-9]{12,}|github_pat_\w+|AKIA[A-Z0-9]{16}|eyJ[\w-]+\.[\w-]+\.)|"
    r"://[^\s/]+:[^\s/]+@",
    re.I,
)


class ProjectOwner(TypedDict):
    workspace_id: int
    chat_id: int
    root_key: str


class ProjectError(ValueError):
    """Operator-facing project refusal with no host paths or file content."""


def sha256(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def root_identity(root: str | None) -> str:
    if not root:
        return ""
    info = Path(root).stat()
    return sha256(json.dumps([root, info.st_dev, info.st_ino]))


def require_chat(workspace_id: int, chat_id: int) -> None:
    with SessionLocal() as session:
        if (
            not session.query(ChatSession.chat_session_id)
            .filter_by(user_id=workspace_id, chat_session_id=chat_id)
            .first()
        ):
            raise ProjectError("Select a saved chat in the current profile.")


@dataclass
class Preferences:
    directory: str = ""
    trusted_revision: str | None = None
    last_used: list[str] = field(default_factory=list)
    covered: list[str] = field(default_factory=list)
    retain: int = 5


@dataclass(frozen=True)
class Project:
    workspace_id: int
    chat_id: int
    root: str
    root_key: str

    @classmethod
    def current(cls, workspace_id: int, chat_id: int) -> Project:
        require_chat(workspace_id, chat_id)
        root, _ = workspace_root_registry.resolve_workspace_root(workspace_id, chat_id)
        if not root:
            raise ProjectError("Choose a workspace folder for this chat first.")
        return cls(workspace_id, chat_id, root, root_identity(root))

    def check_current(self) -> None:
        if self != self.current(self.workspace_id, self.chat_id):
            raise ProjectError("The active workspace changed. Review this project again.")

    def owner(self) -> ProjectOwner:
        return {
            "workspace_id": self.workspace_id,
            "chat_id": self.chat_id,
            "root_key": self.root_key,
        }

    def preferences(self) -> Preferences:
        with SessionLocal() as session:
            row = session.get(ProjectPreferences, self.owner())
            return Preferences(**json.loads(str(row.settings))) if row else Preferences()

    def save(self, prefs: Preferences) -> None:
        self.check_current()
        with SessionLocal.begin() as session:
            session.merge(ProjectPreferences(**self.owner(), settings=json.dumps(asdict(prefs))))

    def path(self, relative: str, *, directory: bool = False) -> Path:
        """Reject hidden, ambiguous, filtered and linked paths at every level."""
        parts = PurePosixPath(relative).parts
        if not relative and directory:
            return Path(self.root)
        if (
            not parts
            or len(parts) > 16
            or "/".join(parts) != relative
            or re.search(r"[\x00-\x1f\\:]", relative)
            or any(
                part.startswith((".", "/"))
                or part.endswith((" ", "."))
                or _PRIVATE_NAME.search(part)
                for part in parts
            )
        ):
            raise ProjectError("Choose an ordinary project-relative path.")
        candidate = Path(self.root)
        for part in parts:
            candidate /= part
            info = candidate.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & getattr(
                stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0
            ):
                raise ProjectError("Links are excluded from projects.")
        adapter = WorkspaceFileAdapter(self.root)
        if adapter._resolve(relative) != candidate or candidate.is_dir() != directory:
            raise ProjectError("The selected path is unavailable.")
        return candidate

    def read(self, relative: str, *, limit: int = 131072) -> str:
        candidate = self.path(relative)
        expected = candidate.lstat()
        if not stat.S_ISREG(expected.st_mode) or expected.st_nlink != 1 or expected.st_size > limit:
            raise ProjectError("Only small, unlinked UTF-8 text files are eligible.")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        flags |= getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(candidate, flags), "rb") as handle:
            opened = os.fstat(handle.fileno())
            if not os.path.samestat(expected, opened) or opened.st_nlink != 1:
                raise ProjectError("A project file changed while opening it.")
            data = handle.read(limit + 1)
            if len(data) > limit or len(data) != expected.st_size or b"\0" in data:
                raise ProjectError("The file is too large, binary or changing.")
        value = data.decode("utf-8")
        if _PRIVATE_CONTENT.search(value):
            raise ProjectError("A file contains credential-like text.")
        return value
