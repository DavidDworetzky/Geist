"""Extract only selected user requests and applied corrections from eligible chats."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.logging_redaction import redact_sensitive_text
from app.models.database.chat_session import ChatSession
from app.schemas.user_skill import (
    MAX_INSTRUCTIONS,
    SkillDraft,
    SkillSelection,
    SkillSource,
    SkillSourcePreview,
)
from app.security.crypto import is_encrypted_text
from app.services.conversation_search import conversation_history, message_source_id
from app.services.memory_extraction import is_secret_like


class SourceUnavailableError(ValueError):
    def __init__(self) -> None:
        super().__init__("The selected chat turns are no longer available for skills.")


_PRIVATE = re.compile(
    r"(?i)\b(?:password|passphrase|passwd|secret|token|api[ _-]?key|authorization|cookie)"
    r"""["']?\s*(?:[:=]|\bis\b)\s*\S"""
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|\b(?:gh[pousr]_|github_pat_|AKIA|xox[baprs]-)[A-Za-z0-9_-]{12,}"
    r"|[0-9]{5,16}:[A-Za-z0-9_-]{20,}"
    r"|\b[\w.+-]{1,128}@[\w.-]{1,255}\.[a-z]{2,}\b"
    r"|\b\d{3}-\d{2}-\d{4}\b"
    r"|\b(?:\d[ -]?){13,19}\b"
    r"|://[^/\s]+:[^/\s]+@"
    r"|data:[^,\s]*;base64,"
)


def unsafe_text(text: str) -> bool:
    if is_encrypted_text(text) or any(
        unicodedata.category(char) in {"Cc", "Cf", "Cs"} and char not in "\n\r\t" for char in text
    ):
        return True
    normalized = unicodedata.normalize("NFKC", text)
    return bool(_PRIVATE.search(normalized)) or redact_sensitive_text(normalized) != normalized


@dataclass
class _Turn:
    identifier: str
    source_id: str
    preview: SkillSourcePreview
    requests: list[str]
    omitted: int


def _selected_turns(
    session: Session, workspace_id: int, selection: SkillSelection, *, lock: bool = False
) -> list[_Turn]:
    identifiers = set(selection.turn_ids)
    if len(identifiers) != len(selection.turn_ids):
        raise SourceUnavailableError()
    query = session.query(ChatSession).filter_by(
        user_id=workspace_id,
        chat_session_id=selection.chat_id,
        memory_enabled=True,
        memory_mode="public",
        folder_id=None,
        local_only_taint=False,
    )
    chat = (query.with_for_update() if lock else query).one_or_none()
    if chat is None:
        raise SourceUnavailableError()

    selected: list[_Turn] = []
    seen: set[str] = set()
    for index, turn in enumerate(conversation_history(chat)):
        if not isinstance(turn, dict):
            continue
        matches = {
            key
            for key in (turn.get("turn_id"), turn.get("run_id"))
            if isinstance(key, str) and key in identifiers
        }
        if not matches:
            continue
        if (
            len(matches) != 1
            or seen.intersection(matches)
            or turn.get("status", "completed") != "completed"
            or not isinstance(turn.get("user"), str)
        ):
            raise SourceUnavailableError()
        seen.update(matches)
        user = turn["user"].strip()
        if user.startswith("--- File:"):
            # Never include the file context prepended by the composer.
            user = user.rpartition("\n\nUser Query: ")[2].strip()
        applied = turn.get("instructions")
        corrections = [
            item["text"].strip()
            for item in (applied if isinstance(applied, list) else [])
            if isinstance(item, dict)
            and item.get("status") == "applied"
            and isinstance(item.get("text"), str)
        ]
        candidates = [user, *corrections]
        safe = [
            text
            for text in candidates
            if text
            and len(text) <= MAX_INSTRUCTIONS
            and not is_secret_like(text)
            and not unsafe_text(text)
        ]
        identity = message_source_id(chat, turn, index, "user")
        digest = hashlib.sha256(json.dumps([identity, corrections]).encode()).hexdigest()
        selected.append(
            _Turn(
                identifier=matches.pop(),
                source_id=digest,
                preview=SkillSourcePreview(
                    chat_id=selection.chat_id,
                    turn_id=turn.get("turn_id") if isinstance(turn.get("turn_id"), str) else None,
                    turn_index=index,
                    snippet=user[:160] if user in safe else "",
                ),
                requests=safe,
                omitted=len(candidates) - len(safe),
            )
        )
    if seen != identifiers:
        raise SourceUnavailableError()
    return selected


def draft_from_chat(session: Session, workspace_id: int, selection: SkillSelection) -> SkillDraft:
    turns = _selected_turns(session, workspace_id, selection)
    steps = [step for turn in turns for step in turn.requests]
    if not steps:
        raise ValueError(
            "No reusable requests remain after privacy filtering. Write a skill manually."
        )
    instructions = "\n\n".join(steps)
    if len(steps) > 1:
        instructions = (
            "Apply these requests in order. Later corrections take precedence.\n\n" + instructions
        )
    if len(instructions) > MAX_INSTRUCTIONS:
        raise ValueError("Select fewer turns to keep the draft under 12,000 characters.")
    included = [turn for turn in turns if turn.requests]
    return SkillDraft(
        instructions=instructions,
        source=SkillSource(
            chat_id=selection.chat_id,
            turn_ids=[turn.identifier for turn in included],
            source_ids=[turn.source_id for turn in included],
        ),
        omitted=sum(turn.omitted for turn in turns),
    )


def verify_source(
    session: Session, workspace_id: int, source: SkillSource, *, lock: bool = False
) -> list[SkillSourcePreview]:
    turns = _selected_turns(session, workspace_id, source, lock=lock)
    if (
        any(not turn.requests for turn in turns)
        or [turn.source_id for turn in turns] != source.source_ids
    ):
        raise SourceUnavailableError()
    return [turn.preview for turn in turns]
