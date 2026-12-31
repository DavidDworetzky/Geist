"""Verify the original user message for an explicit Memory Explorer request."""

from typing import Literal

from app.models.database.chat_session import ChatSession
from app.models.database.database import SessionLocal
from app.models.database.memory import MemoryFolder, MemoryRecord
from app.schemas.conversation_search import CitationPreview
from app.schemas.memory import MemorySourceRequest
from app.services.conversation_search import (
    conversation_history,
    message_source_id,
    message_timestamp,
)
from app.services.memory_extraction import fact_matches, is_secret_like
from app.services.privacy_policy import get_workspace_privacy_mode


def memory_origin(record: MemoryRecord) -> Literal["extracted", "edited", "summary", "unknown"]:
    if record.record_type in {"thread_summary", "folder_summary", "user_profile_summary"}:
        return "summary"
    if record.user_edited:
        return "edited"
    if record.source_message_id and record.source_chat_session_id:
        return "extracted"
    return "unknown"


def resolve_memory_source(
    workspace_id: int, request: MemorySourceRequest
) -> CitationPreview | None:
    """Apply current access policy before loading either encrypted column."""
    with SessionLocal() as session:
        rows = (
            session.query(MemoryRecord, ChatSession)
            .join(ChatSession, ChatSession.chat_session_id == MemoryRecord.source_chat_session_id)
            .filter(
                MemoryRecord.memory_id == request.memory_id,
                MemoryRecord.user_id == workspace_id,
                MemoryRecord.active.is_(True),
                MemoryRecord.user_edited.is_(False),
                MemoryRecord.source_message_id.isnot(None),
                ChatSession.user_id == workspace_id,
                ChatSession.memory_enabled.is_(True),
            )
        )
        if get_workspace_privacy_mode(workspace_id) != "local_only":
            rows = rows.filter(ChatSession.local_only_taint.is_(False))
        if request.folder_id is None:
            rows = rows.filter(
                MemoryRecord.scope == "user",
                MemoryRecord.record_type == "user_fact",
                MemoryRecord.folder_id.is_(None),
                ChatSession.folder_id.is_(None),
                ChatSession.memory_mode == "public",
            )
        else:
            rows = rows.join(MemoryFolder, MemoryFolder.folder_id == ChatSession.folder_id).filter(
                MemoryRecord.scope == "folder",
                MemoryRecord.record_type == "folder_fact",
                MemoryRecord.folder_id == request.folder_id,
                MemoryFolder.folder_id == request.folder_id,
                MemoryFolder.user_id == workspace_id,
            )
        result = rows.one_or_none()
        if result is None:
            return None
        record, chat = result
        return _verified_preview(record, chat)


def _verified_preview(record: MemoryRecord, chat: ChatSession) -> CitationPreview | None:
    """Require one completed match. Duplicate IDs are ambiguous even with a timestamp."""
    if chat.chat_session_id is None:
        return None
    history = conversation_history(chat)
    preview = None
    for index, turn in enumerate(history):
        if not isinstance(turn, dict) or not isinstance(turn.get("user"), str):
            continue
        source_id = message_source_id(chat, turn, index, "user")
        if source_id != record.source_message_id:
            continue
        if preview is not None or turn.get("status", "completed") != "completed":
            return None
        message = turn["user"]
        span = next(
            ((start, end) for fact, start, end in fact_matches(message) if fact == record.content),
            None,
        )
        if span is None:
            return None
        start, end = span
        # Normalization can hide a very long run of whitespace. Never quote
        # only part of the supporting phrase to fit the excerpt budget.
        if end - start > 640:
            return None
        context = min(100, (640 - (end - start)) // 2)
        start = max(0, start - context)
        end = min(len(message), end + context)
        first = history[0].get("user") if isinstance(history[0], dict) else None
        title = ""
        if isinstance(first, str) and not is_secret_like(first):
            title = " ".join(first[:200].split()[:6])
        turn_id = turn.get("turn_id")
        preview = CitationPreview(
            chat_id=chat.chat_session_id,
            turn_index=index,
            turn_id=turn_id if isinstance(turn_id, str) else None,
            role="user",
            title=title,
            snippet=("…" if start else "")
            + message[start:end]
            + ("…" if end < len(message) else ""),
            timestamp=message_timestamp(turn),
            source_id=source_id,
            local_only=bool(chat.local_only_taint),
        )
    return preview
