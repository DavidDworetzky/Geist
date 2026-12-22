"""Optional local E5 shortlist for an already approved history search."""

import hmac
import json
import os
import re
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass
from threading import Event, Lock
from typing import Literal

from sqlalchemy import Connection, case, column, func, table
from sqlalchemy.orm import Query

from app.models.database.chat_session import ChatSession
from app.schemas.conversation_search import RecallParams, SemanticMatch, SemanticReference
from app.security import storage_key
from app.security.crypto import DecryptionError
from app.services import history_encoder, history_index, semantic_history_index
from app.services.embedding_service import cosine_similarity
from app.services.recall_ranking import ROLES


_CHAT_LIMIT = 1000
_PASSAGE_LIMIT = 4096
_MIN_SCORE = 0.835
_STRONG_SCORE = 0.85
_NEGATIONS = {"not", "no", "never", "without", "except", "neither", "nor"}
_SIBILANTS = ("s", "x", "z", "ch", "sh")
# Function words carry no subject, action or qualifier for near_miss.
_STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be been before being
    below between both but by can could did do does doing down during each few for from
    further had has have having he her here hers herself him himself his how i if in into
    is it its itself just me might more most must my myself of off on once only or other
    our ours ourselves out over own same shall she should so some such than that the their
    theirs them themselves then there these they this those through to too under until up
    very was we were what when where which while who whom why will with would you your
    yours yourself yourselves
    """.split()
)
_TABLE = table(
    "history_semantic",
    column("chat_id"),
    column("workspace_id"),
    column("generation"),
    column("version"),
    column("payload"),
)
_lock = Lock()
_encoder: history_encoder.HistoryEncoder | None = None


def preference(conn: Connection, workspace: int) -> bool | None:
    """Keep opt-in local to the SQLite workspace, outside synchronized UI preferences."""
    if conn.dialect.name != "sqlite":
        return None
    if not conn.exec_driver_sql(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='history_recall_setting'"
    ).first():
        return None
    value = conn.exec_driver_sql(
        "SELECT enabled FROM history_recall_setting WHERE workspace_id = ?", (workspace,)
    ).scalar_one_or_none()
    return None if value is None else value == 1


def enabled(conn: Connection, workspace: int) -> bool:
    saved = preference(conn, workspace)
    return os.environ.get("GEIST_SEMANTIC_RECALL") == "1" if saved is None else saved


def eligible(params: RecallParams) -> bool:
    # Single tokens, codes and mixed punctuation need literal evidence.
    terms = params.query.split()
    return (
        params.match == "keywords"
        and len(terms) >= 2
        and _NEGATIONS.isdisjoint(params.query.casefold().split())
        and all(term.isalpha() and not (len(term) > 1 and term.isupper()) for term in terms)
    )


def _stem(word: str) -> str:
    """Fold common English inflections so "decided" and "decide" share a term."""
    if len(word) > 5 and word.endswith("ing"):
        word = word[:-3]
    elif len(word) > 4 and word.endswith("ed"):
        word = word[:-2]
    elif len(word) > 4 and word.endswith("es") and word[:-2].endswith(_SIBILANTS):
        word = word[:-2]
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    return word[:-1] if len(word) > 3 and word.endswith("e") else word


def _content_words(text: str) -> set[str]:
    return {_stem(word) for word in re.findall(r"\w+", text.casefold()) if word not in _STOPWORDS}


def near_miss(query: str, excerpt: str) -> bool:
    """High content-word overlap can hide a changed subject, action or qualifier."""
    words = _content_words(query)
    shared = words & _content_words(excerpt)
    # If most of the query was copied, require the remaining terms too.
    return len(shared) >= 2 and len(words) / 2 < len(shared) < len(words)


def close_encoder() -> None:
    global _encoder
    with _lock:
        if _encoder is not None:
            _encoder.close()
            _encoder = None


def _check(cancel: Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise CancelledError()


def shared_encoder(cancel: Event | None) -> history_encoder.HistoryEncoder:
    global _encoder
    while not _lock.acquire(timeout=0.1):
        _check(cancel)
    try:
        _check(cancel)
        if _encoder is None:
            _encoder = semantic_history_index.managed_encoder()
        return _encoder
    finally:
        _lock.release()


def _query_vector(query: str, cancel: Event | None) -> list[float]:
    return shared_encoder(cancel).encode([query], "query", cancel)[0]


@dataclass(frozen=True)
class Passage:
    chat: int
    source_id: str
    turn: int
    role: Literal["user", "ai"]
    start: int
    end: int
    score: float


def select(
    rows: Query[ChatSession],
    workspace: int,
    snapshot: history_index.IndexSnapshot,
    params: RecallParams,
    covered: int,
    cancel: Event | None,
    admissible: Callable[[Passage], bool] | None = None,
) -> tuple[Passage | None, bool]:
    """Score independent of lexical negatives, within the same scoped page.

    ``admissible`` applies request filters, such as a date range, before the
    winner and runner-up are chosen, so an out-of-range passage never hides an
    in-range one.
    """
    if not covered:
        return None, False
    if not enabled(rows.session.connection(), workspace):
        return None, True
    try:
        vector = _query_vector(params.query, cancel)
    except (history_encoder.EncoderUnavailableError, history_encoder.InputTooLongError):
        return None, True
    _check(cancel)
    if not snapshot.current(rows.session.connection()):
        return None, True
    v = _TABLE.c
    chat_id = ChatSession.chat_session_id
    if params.before_chat_id is not None:
        rows = rows.filter(chat_id < params.before_chat_id)
    # Bound even a malformed blob before SQLite returns it to the process.
    bounded = case((func.length(v.payload) <= 2 * 1024 * 1024, v.payload))
    query = (
        rows.outerjoin(_TABLE, (v.chat_id == chat_id) & (v.workspace_id == ChatSession.user_id))
        .with_entities(chat_id, v.generation, v.version, bounded)
        .order_by(chat_id.desc())
        .limit(min(covered, _CHAT_LIMIT))
    )
    partial = covered > _CHAT_LIMIT
    best: dict[str, Passage] = {}
    rejected = False
    remaining = _PASSAGE_LIMIT
    for chat, generation, version, payload in query.yield_per(4):
        _check(cancel)
        if not remaining:
            partial = True
            break
        records = semantic_history_index.open_vectors(
            payload, snapshot.key, workspace, chat, generation, version
        )
        if records is None:
            partial = True
            continue
        for source, turn, role, start, end, values in semantic_history_index.passages(records):
            _check(cancel)
            if not remaining:
                partial = True
                break
            remaining -= 1
            score = cosine_similarity(vector, values)
            if (source in best and score <= best[source].score) or (
                source not in best
                and len(best) == 2
                and score <= min(p.score for p in best.values())
            ):
                continue
            candidate = Passage(chat, source, turn, ROLES[role], start, end, score)
            if admissible is not None and not admissible(candidate):
                rejected = True
                continue
            best[source] = candidate
            if len(best) > 2:
                del best[min(best, key=lambda k: best[k].score)]
    top = sorted(best.values(), key=lambda p: p.score, reverse=True)
    if rejected and len(top) < 2:
        partial = True
    _check(cancel)
    if not top or top[0].score < _MIN_SCORE:
        return None, partial
    # Require stronger separation for borderline scores. A lone passage
    # has no runner-up and must independently meet the strong cutoff.
    if len(top) == 1 and top[0].score < _STRONG_SCORE:
        return None, partial
    margin = 0.02 if top[0].score >= _STRONG_SCORE else 0.05
    if len(top) > 1 and top[0].score - top[1].score < margin:
        return None, partial
    return top[0], partial


def _signature(
    workspace: int, destination: int, run_id: str, params: RecallParams, ref: SemanticReference
) -> str:
    key = storage_key.get_column_subkey("history.search.semantic-v1")
    if key is None:
        raise DecryptionError("History key unavailable")
    fields = [
        workspace,
        destination,
        run_id,
        params.model_dump(mode="json"),
        ref.model_dump(exclude={"signature"}),
    ]
    data = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
    return hmac.digest(key, data, "sha256").hex()


def reference(
    workspace: int,
    destination: int,
    run_id: str,
    params: RecallParams,
    number: int,
    hit: SemanticMatch,
) -> SemanticReference:
    ref = SemanticReference(
        number=number,
        chat_id=hit.chat_id,
        source_id=hit.source_id,
        version="semantic-v1",
        role=hit.role,
        start=hit.start,
        end=hit.end,
        signature="0" * 64,
    )
    ref.signature = _signature(workspace, destination, run_id, params, ref)
    return ref


def authentic(
    workspace: int, destination: int, run_id: str, params: RecallParams, ref: SemanticReference
) -> bool:
    """A locked storage key cannot vouch for a reference, so treat it as unverified."""
    if params.match != "keywords":
        return False
    try:
        expected = _signature(workspace, destination, run_id, params, ref)
    except DecryptionError:
        return False
    return hmac.compare_digest(ref.signature, expected)
