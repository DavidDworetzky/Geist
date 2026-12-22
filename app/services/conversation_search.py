"""Bounded history search for explicit browsing and scoped conversation recall."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from concurrent.futures import CancelledError
from contextlib import suppress
from datetime import UTC, datetime
from threading import Event

from pydantic import ValidationError
from sqlalchemy import false
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Query, Session

from app.models.database.chat_session import ChatSession
from app.models.database.database import SessionLocal
from app.models.database.memory import MemoryFolder
from app.schemas.conversation_search import (
    ChatSearchParams,
    CitationPreview,
    CitationReference,
    CitationRequest,
    DrawerCursor,
    MessageMatch,
    RecallParams,
    SearchPage,
    SearchParams,
    SemanticMatch,
    SemanticReference,
    SourceLocation,
)
from app.services import history_index, recall_ranking, semantic_recall
from app.services.privacy_policy import get_workspace_privacy_mode
from app.services.recall_ranking import (
    ROLES,
    Candidate,
    preferred_occurrence,
    ranked_evidence,
    whole_match,
)


PAGE_SIZE = 32
EVIDENCE_CHAT_LIMIT = 4 * PAGE_SIZE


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


def conversation_history(row: ChatSession) -> list:
    try:
        history = json.loads(row.chat_history or "[]")
    except (TypeError, ValueError, RecursionError):
        return []
    return history if isinstance(history, list) else []


def message_timestamp(turn: dict) -> datetime | None:
    try:
        value = datetime.fromisoformat(turn["timestamp"])
        return value.astimezone(UTC) if value.tzinfo else None
    except (KeyError, ValueError, TypeError, OverflowError):
        return None


def message_source_id(row: ChatSession, turn: dict, index: int, role: str) -> str:
    return recall_ranking.message_source_id(row.user_id, row.chat_session_id, turn, index, role)


def _check_cancelled(cancellation: Event | None) -> None:
    if cancellation is not None and cancellation.is_set():
        raise CancelledError()


def _patterns(params: SearchParams) -> tuple[re.Pattern[str], list[re.Pattern[str]]]:
    phrase = re.compile(re.escape(params.query), re.IGNORECASE)
    terms: list[re.Pattern[str]] = []
    if isinstance(params, RecallParams) and params.match == "keywords":
        terms = [
            re.compile(re.escape(term), re.IGNORECASE)
            for term in dict.fromkeys(params.query.split())
        ]
    return phrase, terms


def _title(history: list) -> str:
    first = history[0] if history and isinstance(history[0], dict) else {}
    prompt = first.get("user")
    return " ".join(prompt[:200].split()[:6]) if isinstance(prompt, str) else ""


def _in_range(timestamp: datetime | None, params: SearchParams) -> bool:
    if params.date_from and (not timestamp or timestamp.date() < params.date_from):
        return False
    return params.date_to is None or (timestamp is not None and timestamp.date() <= params.date_to)


def _semantic_hit(
    row: ChatSession,
    history: list,
    params: RecallParams,
    evidence: semantic_recall.Passage | SemanticReference,
    cancel: Event | None,
) -> Candidate | None:
    """Reopen a unique source in the live transcript, never a neighbor or a stored excerpt."""
    if row.local_only_taint or row.chat_session_id is None:
        return None
    role = evidence.role
    found = None
    for index, turn in enumerate(history):
        _check_cancelled(cancel)
        if not isinstance(turn, dict) or not isinstance(turn.get(role), str):
            continue
        if message_source_id(row, turn, index, role) != evidence.source_id:
            continue
        if found is not None:
            return None
        found = index
    if found is None or (isinstance(evidence, semantic_recall.Passage) and found != evidence.turn):
        return None
    turn = history[found]
    timestamp = message_timestamp(turn)
    message = turn[role]
    start, end = evidence.start, evidence.end
    if not _in_range(timestamp, params) or not 0 <= start < end <= len(message):
        return None
    stop = min(end, start + 300)
    hit = SemanticMatch(
        chat_id=row.chat_session_id,
        role=role,
        turn_index=found,
        local_only=False,
        title=_title(history),
        source_id=evidence.source_id,
        timestamp=timestamp,
        snippet=("\u2026" if start else "")
        + message[start:stop]
        + ("\u2026" if stop < len(message) else ""),
        start=start,
        end=end,
    )
    return Candidate(hit, message, False, False, end - start)


def _message_hits(
    row: ChatSession,
    history: list,
    params: SearchParams,
    phrase: re.Pattern[str],
    terms: list[re.Pattern[str]],
    cancellation: Event | None,
) -> Iterator[Candidate]:
    chat_id = row.chat_session_id
    if chat_id is None:
        return
    title = _title(history)
    cursor = params.resume_at if isinstance(params, ChatSearchParams) else None
    if cursor and cursor.chat_id != chat_id:
        cursor = None
    end_index = min(len(history), cursor.turn_index + 1) if cursor else len(history)
    for index in reversed(range(end_index)):
        _check_cancelled(cancellation)
        turn = history[index]
        if not isinstance(turn, dict):
            continue
        timestamp = message_timestamp(turn)
        if not _in_range(timestamp, params):
            continue
        for role in ROLES:
            if cursor and index == cursor.turn_index and cursor.role == "ai" and role == "user":
                continue
            message = turn.get(role)
            if not isinstance(message, str):
                continue
            match = phrase.search(message)
            exact = match is not None
            if match:
                hits = [match]
            elif terms:
                hits = [hit for term in terms if (hit := term.search(message))]
                if len(hits) != len(terms):
                    continue
            else:
                continue
            if isinstance(params, RecallParams):
                hits = [preferred_occurrence(hit) for hit in hits]
            first_hit = min(hits, key=lambda hit: hit.start())
            last_end = max(hit.end() for hit in hits)
            span = last_end - first_hit.start()
            start = max(0, first_hit.start() - 40)
            end = min(len(message), last_end + 60, start + 300)
            yield Candidate(
                MessageMatch(
                    chat_id=chat_id,
                    turn_index=index,
                    role=role,
                    title=title,
                    snippet=("…" if start else "")
                    + message[start:end]
                    + ("…" if end < len(message) else ""),
                    source_id=message_source_id(row, turn, index, role),
                    timestamp=timestamp,
                    local_only=bool(row.local_only_taint),
                ),
                message,
                exact,
                all(whole_match(hit) for hit in hits),
                span,
            )


def _scan(
    rows: Query[ChatSession],
    params: ChatSearchParams | RecallParams,
    cancellation: Event | None,
    *,
    collect_evidence: bool = False,
    passage: semantic_recall.Passage | None = None,
) -> SearchPage:
    _check_cancelled(cancellation)
    if params.before_chat_id is not None:
        rows = rows.filter(ChatSession.chat_session_id < params.before_chat_id)
    if isinstance(params, ChatSearchParams) and params.resume_at:
        rows = rows.filter(ChatSession.chat_session_id <= params.resume_at.chat_id)
    chat_limit = EVIDENCE_CHAT_LIMIT if collect_evidence else PAGE_SIZE
    ordered = rows.order_by(ChatSession.chat_session_id.desc()).limit(chat_limit)
    phrase, terms = _patterns(params)
    scanned = 0
    last_id = None

    unverified = False

    def candidates() -> Iterator[Candidate]:
        nonlocal scanned, last_id, unverified
        for row in ordered.yield_per(4):
            _check_cancelled(cancellation)
            scanned += 1
            last_id = row.chat_session_id
            history = conversation_history(row)
            yield from _message_hits(row, history, params, phrase, terms, cancellation)
            if passage and passage.chat == row.chat_session_id and isinstance(params, RecallParams):
                semantic = _semantic_hit(row, history, params, passage, cancellation)
                if semantic is None or semantic_recall.near_miss(
                    params.query, semantic.message[passage.start : passage.end]
                ):
                    unverified = True
                else:
                    yield semantic

    resume_at = None
    if isinstance(params, RecallParams):
        ranked = ranked_evidence(candidates(), params.limit, deduplicate=collect_evidence)
        matches = ranked[: params.limit]
        truncated = unverified or len(ranked) > params.limit
    else:
        matches = []
        for candidate in candidates():
            hit = candidate.hit
            if len(matches) == params.page_size:
                resume_at = DrawerCursor(
                    chat_id=hit.chat_id, turn_index=hit.turn_index, role=hit.role
                )
                break
            matches.append(hit)
        truncated = resume_at is not None
    _check_cancelled(cancellation)
    cursor = last_id if scanned == chat_limit and not truncated else None
    if collect_evidence and cursor is not None:
        # Check for another eligible row without decrypting a 129th history.
        older = rows.filter(ChatSession.chat_session_id < cursor)
        if older.with_entities(ChatSession.chat_session_id).first() is None:
            cursor = None
        _check_cancelled(cancellation)
    return SearchPage(
        matches=matches,
        before_chat_id=cursor,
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


def _indexed_recall(
    workspace_id: int, destination_chat_id: int, params: RecallParams, cancellation: Event | None
) -> SearchPage | None:
    terms = [params.query] if params.match == "phrase" else params.query.split()
    lexical = params.query.isascii() and any(len(term) >= 3 for term in terms)
    hybrid = semantic_recall.eligible(params)
    if not lexical and not hybrid:
        return None
    with SessionLocal() as session:
        conn = session.connection()
        hybrid = hybrid and semantic_recall.enabled(conn, workspace_id)
        passage = None
        partial = False
        filters = vectors = None
        read_caches: list[history_index.Cache] = []
        try:
            if lexical:
                read_caches.append(history_index.Cache.FILTER)
                filters = history_index.read_snapshot(conn)
                if filters is None:
                    read_caches.pop()
            if hybrid:
                read_caches.append(history_index.Cache.SEMANTIC)
                with suppress(history_index.UnknownIndexSchemaError):
                    vectors = history_index.read_snapshot(conn, history_index.Cache.SEMANTIC)
                if vectors is None:
                    read_caches.pop()
                partial = vectors is None
            snapshot = filters or vectors
            if snapshot is None:
                return None
            rows = _recall_rows(session, workspace_id, destination_chat_id).filter_by(
                local_only_taint=False
            )
            # Reserve one transcript for a semantic source outside the lexical window.
            lexical_limit = EVIDENCE_CHAT_LIMIT
            if vectors and EVIDENCE_CHAT_LIMIT > 1:
                lexical_limit -= 1
            window = history_index.select_candidates(
                rows, workspace_id, filters, params, lexical_limit, cancellation
            )
            if window is None:
                return None
            _check_cancelled(cancellation)
            if not snapshot.current(conn):
                return None
            if vectors:
                passage, partial = semantic_recall.select(
                    rows,
                    workspace_id,
                    vectors,
                    params,
                    window.covered,
                    cancellation,
                    admissible=_date_admissible(rows, params, cancellation),
                )
                _check_cancelled(cancellation)
                if not vectors.current(conn) or not snapshot.current(conn):
                    return None
                if passage and passage.chat not in window.chat_ids:
                    if len(window.chat_ids) < EVIDENCE_CHAT_LIMIT:
                        window.chat_ids.append(passage.chat)
                    else:
                        passage = None
                        partial = True
        except history_index.UnknownIndexSchemaError:
            return None
        except OperationalError:
            # Only a concurrent removal or redefinition of a cache this search read
            # permits a fallback. Locking and I/O failures must still surface.
            try:
                removed = history_index.removed_since_snapshot(conn, read_caches)
            except OperationalError:
                removed = False
            if removed:
                return None
            raise

        def verify_sources() -> SearchPage:
            _check_cancelled(cancellation)
            scoped = _recall_rows(session, workspace_id, destination_chat_id).filter_by(
                local_only_taint=False
            )
            candidates = scoped.filter(ChatSession.chat_session_id.in_(window.chat_ids))
            return _scan(candidates, params, cancellation, collect_evidence=True, passage=passage)

        page = verify_sources()
        page.truncated |= partial
        version = snapshot.checked_version(conn)
        _check_cancelled(cancellation)
        if version != snapshot.version or page.scanned_chats != len(window.chat_ids):
            # A stale selection can miss new matches, but every returned hit was
            # verified against its live transcript under the current scope.
            if not window.chat_ids:
                # Nothing was read yet, so the unindexed scan stays within budget.
                return None
            if page.scanned_chats + len(window.chat_ids) <= EVIDENCE_CHAT_LIMIT:
                # Recheck the original IDs once, under fresh scope.
                session.expire_all()
                retry = verify_sources()
                if snapshot.checked_version(conn) == version:
                    _check_cancelled(cancellation)
                    page = retry
            page.truncated = True
            page.before_chat_id = None
            return page
        page.scanned_chats = window.covered
        page.before_chat_id = None if page.truncated else window.before_chat_id
        return page


def _date_admissible(
    rows: Query[ChatSession], params: RecallParams, cancel: Event | None
) -> Callable[[semantic_recall.Passage], bool] | None:
    """Reject semantic sources outside the requested dates before choosing a winner."""
    if params.date_from is None and params.date_to is None:
        return None
    timestamps: dict[int, list[datetime | None]] = {}

    def admissible(candidate: semantic_recall.Passage) -> bool:
        _check_cancelled(cancel)
        if candidate.chat not in timestamps:
            row = rows.filter(ChatSession.chat_session_id == candidate.chat).one_or_none()
            history = conversation_history(row) if row is not None else []
            timestamps[candidate.chat] = [
                message_timestamp(turn) if isinstance(turn, dict) else None for turn in history
            ]
        turns = timestamps[candidate.chat]
        return 0 <= candidate.turn < len(turns) and _in_range(turns[candidate.turn], params)

    return admissible


def search_for_recall(
    workspace_id: int,
    destination_chat_id: int,
    params: RecallParams,
    cancellation: Event | None = None,
    *,
    include_local_only: bool = True,
    collect_evidence: bool = False,
) -> SearchPage:
    """Collect distinct model evidence across the budget or browse one ranked page."""
    _check_cancelled(cancellation)
    if collect_evidence:
        indexed = _indexed_recall(workspace_id, destination_chat_id, params, cancellation)
        if indexed is not None:
            return indexed
    with SessionLocal() as session:
        rows = _recall_rows(session, workspace_id, destination_chat_id)
        if collect_evidence or not include_local_only:
            rows = rows.filter_by(local_only_taint=False)
        page = _scan(rows, params, cancellation, collect_evidence=collect_evidence)
        if (
            collect_evidence
            and semantic_recall.eligible(params)
            and semantic_recall.enabled(session.connection(), workspace_id)
        ):
            page.truncated = True
        return page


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
        for index, turn in enumerate(conversation_history(row)):
            if not isinstance(turn, dict):
                continue
            for role in ROLES:
                if (
                    isinstance(turn.get(role), str)
                    and message_source_id(row, turn, index, role) == source_id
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


def _saved_citation(
    destination: ChatSession, request: CitationRequest
) -> tuple[CitationReference, RecallParams] | None:
    turns = [
        turn
        for turn in conversation_history(destination)
        if isinstance(turn, dict) and turn.get("run_id") == request.run_id
    ]
    if len(turns) != 1 or turns[0].get("status") != "completed":
        return None
    calls = turns[0].get("tool_calls")
    if not isinstance(calls, list):
        return None
    searches = [
        call for call in calls if isinstance(call, dict) and call.get("name") == "history.search"
    ]
    if len(searches) != 1 or searches[0].get("status") != "succeeded":
        return None
    call = searches[0]
    preview = call.get("preview")
    sources = preview.get("sources") if isinstance(preview, dict) else None
    if not isinstance(sources, list) or not request.number <= len(sources) <= 10:
        return None
    try:
        refs = [
            SemanticReference.model_validate(source)
            if isinstance(source, dict) and "version" in source
            else CitationReference.model_validate(source)
            for source in sources
        ]
        query = RecallParams.model_validate(call.get("arguments"))
    except ValidationError:
        return None
    if any(ref.number != number for number, ref in enumerate(refs, 1)):
        return None
    return refs[request.number - 1], query


def resolve_citation(workspace_id: int, request: CitationRequest) -> CitationPreview | None:
    """Only the persisted tool record can associate an answer number with a source."""
    with SessionLocal() as session:
        rows = _recall_rows(session, workspace_id, request.destination_chat_id)
        destination = rows.filter_by(chat_session_id=request.destination_chat_id).one_or_none()
        if destination is None:
            return None
        saved = _saved_citation(destination, request)
        if saved is None:
            return None
        ref, query = saved
        source = rows.filter_by(chat_session_id=ref.chat_id, local_only_taint=False).one_or_none()
        if source is None:
            return None
        history = conversation_history(source)
        if isinstance(ref, SemanticReference):
            if not semantic_recall.authentic(
                workspace_id, request.destination_chat_id, request.run_id, query, ref
            ):
                return None
            semantic = _semantic_hit(source, history, query, ref, None)
            if semantic is None:
                return None
            hit = semantic.hit
            turn_id = history[hit.turn_index].get("turn_id")
            return CitationPreview(
                **hit.model_dump(exclude={"start", "end"}),
                turn_id=turn_id if isinstance(turn_id, str) else None,
            )
        phrase, terms = _patterns(query)
        result = None
        for candidate in _message_hits(source, history, query, phrase, terms, None):
            hit = candidate.hit
            if hit.source_id != ref.source_id:
                continue
            if result is not None:
                return None
            turn_id = history[hit.turn_index].get("turn_id")
            result = CitationPreview(
                **hit.model_dump(), turn_id=turn_id if isinstance(turn_id, str) else None
            )
        return result
