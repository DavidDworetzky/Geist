"""Bounded history search for explicit browsing and scoped conversation recall."""

from __future__ import annotations

import hashlib
import heapq
import json
import re
from collections.abc import Iterator
from concurrent.futures import CancelledError
from datetime import UTC, datetime
from threading import Event
from typing import Literal

from sqlalchemy import false
from sqlalchemy.orm import Query, Session

from app.models.database.chat_session import ChatSession
from app.models.database.database import SessionLocal
from app.models.database.memory import MemoryFolder
from app.schemas.conversation_search import (
    ChatSearchParams,
    DrawerCursor,
    MessageMatch,
    RecallParams,
    SearchPage,
    SearchParams,
    SourceLocation,
)
from app.services.privacy_policy import get_workspace_privacy_mode


PAGE_SIZE = 32
ROLES: tuple[Literal["user", "ai"], ...] = ("user", "ai")


def _recall_rows(
    session: Session, workspace_id: int, destination_chat_id: int
) -> Query[ChatSession]:
    # Read only metadata until the source policy has been applied in SQL.
    destination = (
        session.query(ChatSession.folder_id, ChatSession.memory_mode, ChatSession.local_only_taint)
        .filter_by(user_id=workspace_id, chat_session_id=destination_chat_id, memory_enabled=True)
        .one_or_none()
    )
    rows = session.query(ChatSession).filter_by(user_id=workspace_id, memory_enabled=True)
    if destination is None:
        return rows.filter(false())
    if destination.local_only_taint:
        if get_workspace_privacy_mode(workspace_id) != "local_only":
            return rows.filter(false())
    else:
        rows = rows.filter_by(local_only_taint=False)
    if destination.folder_id is not None:
        owned = session.query(MemoryFolder.folder_id).filter_by(user_id=workspace_id)
        return rows.filter_by(folder_id=destination.folder_id).filter(
            ChatSession.folder_id.in_(owned)
        )
    if destination.memory_mode == "private":
        return rows.filter_by(chat_session_id=destination_chat_id)
    if destination.memory_mode == "public":
        return rows.filter_by(folder_id=None, memory_mode="public")
    return rows.filter(false())


def _history(row: ChatSession) -> list:
    try:
        history = json.loads(row.chat_history or "[]")
    except (TypeError, ValueError, RecursionError):
        return []
    return history if isinstance(history, list) else []


def _timestamp(turn: dict) -> datetime | None:
    try:
        value = datetime.fromisoformat(turn["timestamp"])
        return value.astimezone(UTC) if value.tzinfo else None
    except (KeyError, ValueError, TypeError, OverflowError):
        return None


def _source_id(row: ChatSession, turn: dict, index: int, role: str) -> str:
    turn_id = turn.get("turn_id")
    identity = turn_id if isinstance(turn_id, str) and turn_id else index
    # Bind legacy positions to the original pair as adjacent turns may repeat a reply.
    fields = [
        row.user_id,
        row.chat_session_id,
        identity,
        role,
        turn.get("timestamp"),
        turn.get("user"),
        turn.get("ai"),
    ]
    return hashlib.sha256(json.dumps(fields, separators=(",", ":")).encode()).hexdigest()


def _check_cancelled(cancellation: Event | None) -> None:
    if cancellation is not None and cancellation.is_set():
        raise CancelledError()


def _message_hits(
    row: ChatSession,
    params: SearchParams,
    phrase: re.Pattern[str],
    terms: list[re.Pattern[str]],
    cancellation: Event | None,
) -> Iterator[tuple[bool, MessageMatch]]:
    chat_id = row.chat_session_id
    if chat_id is None:
        return
    history = _history(row)
    first = history[0] if history and isinstance(history[0], dict) else {}
    prompt = first.get("user")
    title = " ".join(prompt[:200].split()[:6]) if isinstance(prompt, str) else ""
    cursor = params.resume_at if isinstance(params, ChatSearchParams) else None
    if cursor and cursor.chat_id != chat_id:
        cursor = None
    end_index = min(len(history), cursor.turn_index + 1) if cursor else len(history)
    for index in reversed(range(end_index)):
        _check_cancelled(cancellation)
        turn = history[index]
        if not isinstance(turn, dict):
            continue
        timestamp = _timestamp(turn)
        if params.date_from and (not timestamp or timestamp.date() < params.date_from):
            continue
        if params.date_to and (not timestamp or timestamp.date() > params.date_to):
            continue
        for role in ROLES:
            if cursor and index == cursor.turn_index and cursor.role == "ai" and role == "user":
                continue
            message = turn.get(role)
            if not isinstance(message, str):
                continue
            match = phrase.search(message)
            exact = match is not None
            if not match and terms:
                hits = [term.search(message) for term in terms]
                if all(hits):
                    match = min((hit for hit in hits if hit), key=lambda hit: hit.start())
            if not match:
                continue
            start = max(0, match.start() - 40)
            end = min(len(message), match.end() + 60)
            yield (
                exact,
                MessageMatch(
                    chat_id=chat_id,
                    turn_index=index,
                    role=role,
                    title=title,
                    snippet=("…" if start else "")
                    + message[start:end]
                    + ("…" if end < len(message) else ""),
                    source_id=_source_id(row, turn, index, role),
                    timestamp=timestamp,
                    local_only=bool(row.local_only_taint),
                ),
            )


def _scan(
    rows: Query[ChatSession], params: ChatSearchParams | RecallParams, cancellation: Event | None
) -> SearchPage:
    _check_cancelled(cancellation)
    if params.before_chat_id is not None:
        rows = rows.filter(ChatSession.chat_session_id < params.before_chat_id)
    if isinstance(params, ChatSearchParams) and params.resume_at:
        rows = rows.filter(ChatSession.chat_session_id <= params.resume_at.chat_id)
    ordered = rows.order_by(ChatSession.chat_session_id.desc()).limit(PAGE_SIZE)
    phrase = re.compile(re.escape(params.query), re.IGNORECASE)
    terms: list[re.Pattern[str]] = []
    if isinstance(params, RecallParams) and params.match == "keywords":
        terms = [
            re.compile(re.escape(term), re.IGNORECASE)
            for term in dict.fromkeys(params.query.split())
        ]
    scanned = 0
    last_id = None

    def candidates() -> Iterator[tuple[bool, MessageMatch]]:
        nonlocal scanned, last_id
        for row in ordered.yield_per(4):
            _check_cancelled(cancellation)
            scanned += 1
            last_id = row.chat_session_id
            yield from _message_hits(row, params, phrase, terms, cancellation)

    resume_at = None
    if isinstance(params, RecallParams):
        ranked = heapq.nlargest(
            params.limit + 1,
            candidates(),
            key=lambda item: (item[0], item[1].timestamp or datetime.min.replace(tzinfo=UTC)),
        )
        matches = [hit for _, hit in ranked[: params.limit]]
        truncated = len(ranked) > params.limit
    else:
        matches = []
        for _, hit in candidates():
            if len(matches) == params.page_size:
                resume_at = DrawerCursor(
                    chat_id=hit.chat_id, turn_index=hit.turn_index, role=hit.role
                )
                break
            matches.append(hit)
        truncated = resume_at is not None
    _check_cancelled(cancellation)
    return SearchPage(
        matches=matches,
        before_chat_id=last_id if scanned == PAGE_SIZE and not truncated else None,
        resume_at=resume_at,
        scanned_chats=scanned,
        truncated=truncated,
    )


def search_chat_messages(
    workspace_id: int, params: ChatSearchParams, cancellation: Event | None = None
) -> SearchPage:
    """Explicit history browsing only. Never use this entry point for model context."""
    with SessionLocal() as session:
        rows = session.query(ChatSession).filter_by(user_id=workspace_id)
        if params.folder_id is not None:
            rows = rows.filter_by(folder_id=params.folder_id)
        return _scan(rows, params, cancellation)


def search_for_recall(
    workspace_id: int,
    destination_chat_id: int,
    params: RecallParams,
    cancellation: Event | None = None,
    *,
    include_local_only: bool = True,
) -> SearchPage:
    with SessionLocal() as session:
        rows = _recall_rows(session, workspace_id, destination_chat_id)
        if not include_local_only:
            rows = rows.filter_by(local_only_taint=False)
        return _scan(rows, params, cancellation)


def resolve_recall_source(
    workspace_id: int, destination_chat_id: int, chat_id: int, source_id: str
) -> SourceLocation | None:
    """Resolve only an unambiguous, still authorized turn. Never trust a saved offset."""
    with SessionLocal() as session:
        rows = _recall_rows(session, workspace_id, destination_chat_id)
        row = rows.filter_by(chat_session_id=chat_id).one_or_none()
        if row is None:
            return None
        location = None
        for index, turn in enumerate(_history(row)):
            if not isinstance(turn, dict):
                continue
            for role in ROLES:
                if (
                    isinstance(turn.get(role), str)
                    and _source_id(row, turn, index, role) == source_id
                ):
                    if location is not None:
                        return None
                    location = SourceLocation(
                        chat_id=chat_id,
                        turn_index=index,
                        role=role,
                        local_only=bool(row.local_only_taint),
                    )
        return location
