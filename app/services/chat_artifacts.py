"""Chat-scoped local artifact CRUD, optimistic concurrency, and search."""

from __future__ import annotations

import logging
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from app.models.database.chat_collaboration import ChatArtifact
from app.models.database.chat_session import ChatSession
from app.models.database.database import SessionLocal


logger = logging.getLogger(__name__)

MAX_ARTIFACT_TITLE_LENGTH = 255
MAX_ARTIFACT_CONTENT_CHARS = 500_000
MAX_ARTIFACT_KIND_LENGTH = 64
MAX_ARTIFACT_MIME_LENGTH = 128

_DEFAULT_MIME_BY_KIND: dict[str, str] = {
    "markdown": "text/markdown",
    "text": "text/plain",
    "code": "text/plain",
    "json": "application/json",
    "html": "text/html",
    "csv": "text/csv",
}


def _utcnow_naive() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class ArtifactVersionConflictError(RuntimeError):
    """Raised when an artifact update specifies a stale expected_version."""

    def __init__(self, artifact_id: str, expected_version: int, actual_version: int) -> None:
        super().__init__(
            f"Artifact {artifact_id} version conflict: expected {expected_version}, "
            f"actual {actual_version}"
        )
        self.artifact_id = artifact_id
        self.expected_version = expected_version
        self.actual_version = actual_version


@dataclass(frozen=True)
class ChatArtifactRecord:
    """Serialized view of a local chat-scoped artifact."""

    artifact_id: str
    chat_session_id: int
    title: str
    kind: str
    mime_type: str
    content: str
    version: int
    created_by_sub: str | None
    created_by_name: str | None
    updated_by_sub: str | None
    updated_by_name: str | None
    created_at: str
    updated_at: str

    def to_dict(self, *, include_content: bool = True) -> dict[str, Any]:
        payload = asdict(self)
        if not include_content:
            payload.pop("content", None)
        return payload


def _to_record(row: ChatArtifact) -> ChatArtifactRecord:
    if row.chat_session_id is None:
        raise ValueError("Persisted chat artifact is missing its chat identity")
    return ChatArtifactRecord(
        artifact_id=str(row.artifact_id),
        chat_session_id=row.chat_session_id,
        title=str(row.title),
        kind=str(row.kind or "markdown"),
        mime_type=str(row.mime_type or "text/markdown"),
        content=str(row.content_text or ""),
        version=int(row.version or 1),
        created_by_sub=str(row.created_by_sub) if row.created_by_sub is not None else None,
        created_by_name=str(row.created_by_name) if row.created_by_name is not None else None,
        updated_by_sub=str(row.updated_by_sub) if row.updated_by_sub is not None else None,
        updated_by_name=str(row.updated_by_name) if row.updated_by_name is not None else None,
        created_at=row.created_at.isoformat() if row.created_at else "",
        updated_at=row.updated_at.isoformat() if row.updated_at else "",
    )


def _normalize_title(title: str) -> str:
    cleaned = title.strip()
    if not cleaned or len(cleaned) > MAX_ARTIFACT_TITLE_LENGTH:
        raise ValueError(f"title must be between 1 and {MAX_ARTIFACT_TITLE_LENGTH} characters")
    return cleaned


def _normalize_kind(kind: str | None) -> str:
    cleaned = (kind or "markdown").strip().lower()
    if not cleaned or len(cleaned) > MAX_ARTIFACT_KIND_LENGTH:
        raise ValueError(f"kind must be between 1 and {MAX_ARTIFACT_KIND_LENGTH} characters")
    return cleaned


def _normalize_content(content: str) -> str:
    if len(content) > MAX_ARTIFACT_CONTENT_CHARS:
        raise ValueError(f"content exceeds maximum length of {MAX_ARTIFACT_CONTENT_CHARS} chars")
    return content


def create_chat_artifact(
    chat_session_id: int,
    *,
    title: str,
    content: str,
    kind: str = "markdown",
    mime_type: str | None = None,
    actor_sub: str | None = None,
    actor_name: str | None = None,
) -> ChatArtifactRecord:
    """Create a new local artifact scoped to a chat session."""
    normalized_title = _normalize_title(title)
    normalized_kind = _normalize_kind(kind)
    normalized_content = _normalize_content(content)
    resolved_mime = (
        mime_type.strip()
        if mime_type and mime_type.strip()
        else _DEFAULT_MIME_BY_KIND.get(normalized_kind, "text/plain")
    )
    if len(resolved_mime) > MAX_ARTIFACT_MIME_LENGTH:
        raise ValueError(f"mime_type must be at most {MAX_ARTIFACT_MIME_LENGTH} characters")

    now = _utcnow_naive()
    artifact_id = f"art_{uuid.uuid4().hex[:16]}"
    with SessionLocal() as session:
        chat = (
            session.query(ChatSession.chat_session_id)
            .filter(ChatSession.chat_session_id == chat_session_id)
            .first()
        )
        if chat is None:
            raise LookupError(f"Chat session {chat_session_id} not found")

        row = ChatArtifact(
            artifact_id=artifact_id,
            chat_session_id=chat_session_id,
            title=normalized_title,
            kind=normalized_kind,
            mime_type=resolved_mime,
            content_text=normalized_content,
            version=1,
            created_by_sub=actor_sub,
            created_by_name=actor_name,
            updated_by_sub=actor_sub,
            updated_by_name=actor_name,
            created_at=now,
            updated_at=now,
            deleted_at=None,
        )
        session.add(row)
        session.commit()
        session.refresh(row)
        return _to_record(row)


def get_chat_artifact(chat_session_id: int, artifact_id: str) -> ChatArtifactRecord | None:
    """Fetch a single non-deleted artifact scoped to chat_session_id."""
    with SessionLocal() as session:
        row = (
            session.query(ChatArtifact)
            .filter(
                ChatArtifact.chat_session_id == chat_session_id,
                ChatArtifact.artifact_id == artifact_id,
                ChatArtifact.deleted_at.is_(None),
            )
            .first()
        )
        return _to_record(row) if row is not None else None


def list_chat_artifacts(chat_session_id: int) -> list[ChatArtifactRecord]:
    """List all active artifacts in a chat ordered by most recently updated."""
    with SessionLocal() as session:
        rows = (
            session.query(ChatArtifact)
            .filter(
                ChatArtifact.chat_session_id == chat_session_id,
                ChatArtifact.deleted_at.is_(None),
            )
            .order_by(ChatArtifact.updated_at.desc(), ChatArtifact.chat_artifact_id.desc())
            .all()
        )
        return [_to_record(row) for row in rows]


def update_chat_artifact(
    chat_session_id: int,
    artifact_id: str,
    *,
    content: str | None = None,
    title: str | None = None,
    kind: str | None = None,
    mime_type: str | None = None,
    expected_version: int | None = None,
    actor_sub: str | None = None,
    actor_name: str | None = None,
) -> ChatArtifactRecord:
    """Update an existing chat artifact with optional optimistic concurrency check."""
    if content is None and title is None and kind is None and mime_type is None:
        raise ValueError("At least one field (title, content, kind, mime_type) must be provided")

    with SessionLocal() as session:
        row = (
            session.query(ChatArtifact)
            .filter(
                ChatArtifact.chat_session_id == chat_session_id,
                ChatArtifact.artifact_id == artifact_id,
                ChatArtifact.deleted_at.is_(None),
            )
            .first()
        )
        if row is None:
            raise LookupError(f"Artifact {artifact_id} not found in chat {chat_session_id}")

        current_version = int(row.version or 1)
        if expected_version is not None and int(expected_version) != current_version:
            raise ArtifactVersionConflictError(
                artifact_id=artifact_id,
                expected_version=int(expected_version),
                actual_version=current_version,
            )

        if title is not None:
            row.title = _normalize_title(title)
        if kind is not None:
            row.kind = _normalize_kind(kind)
        if mime_type is not None:
            cleaned_mime = mime_type.strip()
            if not cleaned_mime or len(cleaned_mime) > MAX_ARTIFACT_MIME_LENGTH:
                raise ValueError(
                    f"mime_type must be between 1 and {MAX_ARTIFACT_MIME_LENGTH} chars"
                )
            row.mime_type = cleaned_mime
        if content is not None:
            row.content_text = _normalize_content(content)

        row.version = current_version + 1
        row.updated_by_sub = actor_sub
        row.updated_by_name = actor_name
        row.updated_at = _utcnow_naive()
        session.commit()
        session.refresh(row)
        return _to_record(row)


def delete_chat_artifact(
    chat_session_id: int,
    artifact_id: str,
    *,
    actor_sub: str | None = None,
    actor_name: str | None = None,
) -> bool:
    """Soft-delete an artifact scoped to chat_session_id."""
    with SessionLocal() as session:
        row = (
            session.query(ChatArtifact)
            .filter(
                ChatArtifact.chat_session_id == chat_session_id,
                ChatArtifact.artifact_id == artifact_id,
                ChatArtifact.deleted_at.is_(None),
            )
            .first()
        )
        if row is None:
            return False
        now = _utcnow_naive()
        row.deleted_at = now
        row.updated_at = now
        row.updated_by_sub = actor_sub
        row.updated_by_name = actor_name
        session.commit()
        return True


def _build_snippet(text: str, terms: list[str], *, radius: int = 120) -> str:
    if not text:
        return ""
    lowered = text.lower()
    first_pos = -1
    for term in terms:
        pos = lowered.find(term)
        if pos != -1 and (first_pos == -1 or pos < first_pos):
            first_pos = pos
    if first_pos == -1:
        snippet = text[: radius * 2]
        return snippet + ("..." if len(text) > len(snippet) else "")
    start = max(0, first_pos - radius)
    end = min(len(text), first_pos + radius)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{text[start:end]}{suffix}"


def search_chat_artifacts(
    chat_session_id: int,
    *,
    query: str = "",
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Search local artifacts within a chat by title, kind, and decrypted content."""
    bounded_limit = max(1, min(int(limit), 100))
    normalized_query = query.strip().lower()
    terms = [term for term in normalized_query.split() if term]
    artifacts = list_chat_artifacts(chat_session_id)

    if not terms:
        return [
            {
                **artifact.to_dict(include_content=False),
                "snippet": _build_snippet(artifact.content, []),
                "score": 1.0,
            }
            for artifact in artifacts[:bounded_limit]
        ]

    scored: list[tuple[float, ChatArtifactRecord]] = []
    for artifact in artifacts:
        title_lower = artifact.title.lower()
        kind_lower = artifact.kind.lower()
        content_lower = artifact.content.lower()

        score = 0.0
        matched_terms = 0
        for term in terms:
            in_title = term in title_lower
            in_kind = term in kind_lower
            in_content = term in content_lower
            if in_title or in_kind or in_content:
                matched_terms += 1
            if in_title:
                score += 4.0
            if in_kind:
                score += 1.5
            if in_content:
                score += 1.0 + min(3.0, content_lower.count(term) * 0.25)

        if matched_terms == 0:
            continue
        if normalized_query in title_lower:
            score += 5.0
        elif normalized_query in content_lower:
            score += 2.0
        scored.append((score, artifact))

    scored.sort(key=lambda item: (item[0], item[1].updated_at), reverse=True)
    return [
        {
            **artifact.to_dict(include_content=False),
            "snippet": _build_snippet(artifact.content, terms),
            "score": round(score, 2),
        }
        for score, artifact in scored[:bounded_limit]
    ]
