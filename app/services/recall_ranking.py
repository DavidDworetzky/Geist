"""Message identity and lexical-first ranking for bounded conversation recall."""

import hashlib
import json
import re
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Literal, NamedTuple

from app.schemas.conversation_search import MessageMatch, SemanticMatch


ROLES: tuple[Literal["user", "ai"], ...] = ("user", "ai")


def message_source_id(
    workspace: int | None, chat: int | None, turn: dict, index: int, role: str
) -> str:
    turn_id = turn.get("turn_id")
    identity = turn_id if isinstance(turn_id, str) and turn_id else index
    # Bind legacy positions to the original pair as adjacent turns may repeat a reply.
    fields = [
        workspace,
        chat,
        identity,
        role,
        turn.get("timestamp"),
        turn.get("user"),
        turn.get("ai"),
    ]
    return hashlib.sha256(json.dumps(fields, separators=(",", ":")).encode()).hexdigest()


class Candidate(NamedTuple):
    hit: MessageMatch
    message: str
    exact: bool
    whole: bool
    span: int


def _word(char: str) -> bool:
    return char.isalnum() or char == "_"


def whole_match(match: re.Match[str]) -> bool:
    text = match.string
    left, right = match.span()
    return not (
        (left and _word(text[left - 1]) and _word(text[left]))
        or (right < len(text) and _word(text[right - 1]) and _word(text[right]))
    )


def preferred_occurrence(match: re.Match[str]) -> re.Match[str]:
    """Prefer a standalone occurrence, e.g. the API in 'rapid API changes'."""
    if whole_match(match):
        return match
    prefix = r"(?<!\w)" if _word(match[0][0]) else ""
    suffix = r"(?!\w)" if _word(match[0][-1]) else ""
    return re.search(prefix + match.re.pattern + suffix, match.string, match.re.flags) or match


_Rank = tuple[bool, bool, bool, int, datetime, int, int, bool]


def _rank(candidate: Candidate) -> _Rank:
    hit = candidate.hit
    return (
        not isinstance(hit, SemanticMatch),
        candidate.whole,
        candidate.exact,
        -candidate.span,
        hit.timestamp or datetime.min.replace(tzinfo=UTC),
        hit.chat_id,
        hit.turn_index,
        hit.role == "user",
    )


def _identity(candidate: Candidate) -> tuple[str, bytes]:
    # Identical excerpts can hide different conclusions outside the preview.
    normalized = " ".join(candidate.message.split())
    digest = hashlib.sha256(normalized.encode("utf-8", errors="surrogatepass")).digest()
    return candidate.hit.role, digest


def ranked_evidence(
    candidates: Iterable[Candidate], limit: int, *, deduplicate: bool
) -> list[MessageMatch]:
    """Keep the best citations plus one overflow hit, never all matching messages."""
    best: dict[tuple[str, bytes] | int, tuple[_Rank, MessageMatch]] = {}
    for index, candidate in enumerate(candidates):
        key = _identity(candidate) if deduplicate else index
        previous = best.get(key)
        rank = _rank(candidate)
        if previous is not None and previous[0] >= rank:
            continue
        best[key] = rank, candidate.hit
        if len(best) > limit + 1:
            del best[min(best, key=lambda k: best[k][0])]
    return [hit for _, hit in sorted(best.values(), key=lambda item: item[0], reverse=True)]
