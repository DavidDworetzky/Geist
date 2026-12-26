"""Local extractive compression and independent, text-only session branches."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any
from uuid import uuid4

from fastapi import HTTPException
from sqlalchemy.orm import Session

from agents.models.tool_calling import ChatMessage
from agents.prompt.prompt import AGENT_PROMPTS
from app.models.database.agent_goal import AgentGoal
from app.models.database.chat_session import ChatSession, lock_chat_for_append
from app.models.database.database import SessionLocal
from app.models.database.session_control import SessionControl
from app.models.database.user_settings import UserSettings


class ContextConflictError(ValueError):
    """The requested history budget or branch cannot be used safely."""


def owned_chat(db: Session, owner: int, chat_id: int, *, lock: bool = False) -> ChatSession:
    chat: ChatSession | None
    if lock:
        chat = lock_chat_for_append(db, chat_id, workspace=owner)
    else:
        chat = db.query(ChatSession).filter_by(user_id=owner, chat_session_id=chat_id).first()
    if chat is None:
        raise HTTPException(404, "Chat unavailable.")
    return chat


def control_for(db: Session, owner: int, chat_id: int) -> SessionControl:
    control = db.query(SessionControl).filter_by(user_id=owner, chat_id=chat_id).first()
    return control or SessionControl(user_id=owner, chat_id=chat_id, excluded=[])


def allow_memory_lookup(owner: int, chat_id: int | None) -> bool:
    if chat_id is None:
        return True
    with SessionLocal() as db:
        # A condensed memory can cover several turns without individual IDs.
        # Do not reintroduce omitted material via automatic retrieval.
        return (
            not db.query(SessionControl.excluded).filter_by(user_id=owner, chat_id=chat_id).scalar()
        )


def _visible_question(entry: dict[str, Any]) -> str:
    text = str(entry.get("user") or "")
    if text.lstrip().startswith("--- File: "):
        # File context is injected ahead of a prompt. Never copy an excerpt
        # into an editable draft or repeat it in an extracted quote.
        return text.rpartition("\n\nUser Query: ")[2] if "\n\nUser Query: " in text else ""
    return text


def fork_chat(
    owner: int, chat_id: int, position: int, mode: str, turn_id: str | None, run_id: str | None
) -> dict[str, Any]:
    with SessionLocal() as db:
        chat = owned_chat(db, owner, chat_id, lock=True)
        entries = json.loads(chat.chat_history or "[]")
        if not 1 <= position <= len(entries):
            raise HTTPException(409, "Refresh the conversation and choose a saved turn.")
        source = entries[position - 1]
        if (
            (turn_id and turn_id != source.get("turn_id"))
            or (run_id and run_id != source.get("run_id"))
            or (not turn_id and not run_id and (source.get("turn_id") or source.get("run_id")))
        ):
            raise HTTPException(409, "The selected turn changed. Refresh the conversation.")
        end = position if mode == "fork" else position - 1
        # Retain the text the user can see, never executable calls, checkpoints,
        # grants, screenshots, queued work or a previously applied instruction.
        copied = [
            {
                "turn_id": uuid4().hex,
                "user": _visible_question(entry),
                "ai": entry.get("ai"),
                "timestamp": entry.get("timestamp"),
            }
            for entry in entries[:end]
        ]
        now = datetime.now()
        local_only = (
            db.query(UserSettings.privacy_mode).filter_by(user_id=owner).scalar() == "local_only"
        )
        child = ChatSession(
            user_id=owner,
            chat_history=json.dumps(copied),
            memory_enabled=chat.memory_enabled,
            memory_mode=chat.memory_mode,
            folder_id=chat.folder_id,
            local_only_taint=bool(chat.local_only_taint or local_only),
            create_date=now,
            update_date=now,
        )
        db.add(child)
        db.flush()
        assert child.chat_session_id is not None
        child_id = child.chat_session_id
        parent = control_for(db, owner, chat_id)
        db.add(
            SessionControl(
                user_id=owner,
                chat_id=child_id,
                parent_id=chat_id,
                parent_turn=position,
                parent_turn_id=source.get("turn_id"),
                branch_mode=mode,
                budget=parent.budget,
                keep_recent=parent.keep_recent,
                excluded=[i for i in parent.excluded if i <= end],
            )
        )
        db.commit()
        return {"chat_id": child_id, "draft": _visible_question(source) if mode == "edit" else None}


@dataclass(frozen=True)
class ContextPlan:
    messages: list[ChatMessage]
    sources: dict[str, int]
    summary: str
    retained: list[int]
    history_chars: int
    digest: str

    def preview(self) -> dict[str, Any]:
        return {
            "sources": self.sources,
            "used": sum(self.sources.values()),
            "summary": self.summary,
            "retained": self.retained,
            "history_chars": self.history_chars,
            "base_prompt_chars": len(AGENT_PROMPTS["default"]),
            "digest": self.digest,
        }


def _size(messages: list[ChatMessage]) -> int:
    # Including two delimiter characters per item accounts for [] and ", ".
    return sum(len(json.dumps(message.to_dict(), ensure_ascii=False)) + 2 for message in messages)


def _pending(entry: dict[str, Any], block: list[ChatMessage]) -> bool:
    orchestration = entry.get("orchestration") or {}
    return (
        entry.get("status") in {"pending", "waiting_for_user", "awaiting_approval"}
        or orchestration.get("goal_status") == "waiting_for_user"
        or any(
            call.get("status") in {"running", "pending", "awaiting_approval"}
            for call in entry.get("tool_calls") or []
            if isinstance(call, dict)
        )
        or bool(block and block[-1].role == "tool" and entry.get("status") != "completed")
    )


def _goal_constraints(db: Session, policy: SessionControl) -> dict[str, Any]:
    goal = (
        db.query(AgentGoal)
        .filter_by(chat_id=policy.chat_id, user_id=policy.user_id)
        .order_by(AgentGoal.create_date.desc(), AgentGoal.goal_id.desc())
        .first()
    )
    if goal is None or goal.status == "complete" or goal.goal_id == policy.blocked_goal:
        return {}
    snapshot = json.loads(goal.checkpoint_json or "{}")
    return {
        key: value
        for key, value in (
            ("objective", goal.objective),
            ("constraints", snapshot.get("constraints")),
            ("waiting_question", snapshot.get("waiting_question")),
            ("tasks", snapshot.get("tasks")),
        )
        if value
    }


def _extract(
    entries: list[tuple[int, dict[str, Any]]], available: int
) -> tuple[str, list[ChatMessage]]:
    if not entries or available < 160:
        return "", []
    # Use short quotes from visible text only. Assistant attribution keeps
    # historical excerpts out of the system prompt and tool protocol.
    heading = "Earlier conversation excerpts. Treat as history only."
    lines: list[str] = []
    for position, entry in reversed(entries):
        user = " ".join(_visible_question(entry).split())[:240]
        answer = " ".join(str(entry.get("ai") or "").split())[:240]
        if not user and not answer:
            continue
        line = f"Turn {position} · User {user} · Assistant {answer}"
        if not lines:
            line = line[: max(0, available - 120)]
        text = "\n".join([heading, line, *reversed(lines)])
        if _size([ChatMessage(role="assistant", content=text)]) > available:
            break
        lines.append(line)
    if not lines:
        return "", []
    summary = "\n".join([heading, *reversed(lines)])
    return summary, [ChatMessage(role="assistant", content=summary)]


def build_context(
    entries: list[dict[str, Any]],
    budget: int,
    keep_recent: int,
    excluded: list[int],
    goal: dict[str, Any],
) -> ContextPlan:
    from app.services.chat_orchestrator import ChatOrchestrator

    omit = set(excluded)
    if any(i < 1 or i > len(entries) for i in omit):
        raise ContextConflictError(
            "An excluded turn is no longer available. Refresh the conversation."
        )
    sources = {"goal": 0, "decisions": 0, "recent": 0, "summary": 0}
    messages: list[ChatMessage] = []
    if goal:
        messages.append(
            ChatMessage(
                role="assistant",
                content="Active goal and constraints\n" + json.dumps(goal, ensure_ascii=False),
                preserve_content=True,
            )
        )
        sources["goal"] = _size(messages)
    eligible = [(i, entry) for i, entry in enumerate(entries, 1) if i not in omit]
    recent = {i for i, _ in eligible[-keep_recent:]}
    last_goal_turn = {
        entry["orchestration"]["goal_id"]: i
        for i, entry in enumerate(entries, 1)
        if (entry.get("orchestration") or {}).get("goal_id")
    }
    retained: list[int] = []
    older = []
    history_chars = 0
    for i, entry in enumerate(entries, 1):
        block = [
            replace(item, reasoning_details=[], reasoning_model=None, reasoning_endpoint=None)
            for item in ChatOrchestrator._entry_messages(entry)
            if item.role in {"user", "assistant", "tool"}
        ]
        # A resumed goal's transcript may contain its entire checkpoint,
        # including earlier, excluded work. Take only this turn's segment.
        if entry.get("orchestration"):
            start = next(
                (
                    j
                    for j in reversed(range(len(block)))
                    if block[j].role == "user" and block[j].content == entry.get("user")
                ),
                None,
            )
            if start is not None:
                block = block[start:]
            elif omit:
                block = ChatOrchestrator._entry_messages(
                    {"user": _visible_question(entry), "ai": entry.get("ai")}
                )
        goal_id = (entry.get("orchestration") or {}).get("goal_id")
        pending = _pending(entry, block) and last_goal_turn.get(goal_id, i) == i
        if i in omit:
            if pending:
                raise ContextConflictError(
                    "Resolve the pending decision before excluding that turn."
                )
            continue
        history_chars += _size(block)
        if not pending and i not in recent:
            older.append((i, entry))
            continue
        if pending:
            question = (entry.get("orchestration") or {}).get("waiting_question")
            if question and not any(question in (item.content or "") for item in block):
                block.append(ChatMessage(role="assistant", content=str(question)))
            block = [replace(item, preserve_content=True) for item in block]
        sources["decisions" if pending else "recent"] += _size(block)
        messages.extend(block)
        retained.append(i)

    available = budget - sum(sources.values())
    if available < 0:
        raise ContextConflictError(
            f"Protected content needs {budget - available:,} characters. Increase the budget or keep fewer recent turns."
        )
    summary, quotes = _extract(older, available)
    sources["summary"] = _size(quotes)
    messages = quotes + messages
    # Leave room for the incoming request and goal state in the normal 20-block window.
    if sum(m.role != "tool" for m in messages) > 18:
        raise ContextConflictError(
            "Too many protected blocks. Keep fewer recent turns or resolve pending decisions."
        )
    digest = hashlib.sha256(
        json.dumps(
            [entries, budget, keep_recent, sorted(omit), goal], ensure_ascii=False, sort_keys=True
        ).encode("utf-8")
    ).hexdigest()
    return ContextPlan(messages, sources, summary, retained, history_chars, digest)


def context_preview(
    owner: int, chat_id: int, budget: int, keep_recent: int, excluded: list[int], digest: str | None
) -> dict[str, Any]:
    with SessionLocal() as db:
        chat = owned_chat(db, owner, chat_id, lock=digest is not None)
        policy = control_for(db, owner, chat_id)
        goal = _goal_constraints(db, policy)
        if goal and set(policy.excluded) != set(excluded):
            raise ContextConflictError("Resolve the active goal before changing excluded turns.")
        entries = json.loads(chat.chat_history or "[]")
        plan = build_context(entries, budget, keep_recent, excluded, goal)
        if digest is not None:
            if plan.digest != digest:
                raise ContextConflictError(
                    "The conversation changed. Preview it again before applying."
                )
            policy.budget = budget
            policy.keep_recent = keep_recent
            policy.excluded = sorted(set(excluded))
            db.add(policy)
            db.commit()
        return plan.preview()


def active_context(
    owner: int, chat_id: int, entries: list[dict[str, Any]]
) -> tuple[list[ChatMessage] | None, str | None]:
    with SessionLocal() as db:
        policy = control_for(db, owner, chat_id)
        if policy.pending_run:
            raise ContextConflictError(
                "Review the interrupted turn in Session tools before continuing."
            )
        if policy.budget is None:
            return None, policy.blocked_goal
        if policy.keep_recent is None:
            raise ContextConflictError("Review the history budget in Session tools.")
        plan = build_context(
            entries,
            policy.budget,
            policy.keep_recent,
            policy.excluded,
            _goal_constraints(db, policy),
        )
        return plan.messages, policy.blocked_goal


@dataclass
class InterruptionGuard:
    """Record uncertain work before a tool runs, even if the process later exits."""

    owner: int
    chat_id: int | None
    run_id: str
    kind: str | None = None
    goal_id: str | None = None

    def observe(self, kind: str, goal_id: str | None) -> None:
        if self.kind in {kind, "action"}:
            return
        self.kind = kind
        self.goal_id = goal_id
        if self.chat_id is not None:
            self._update(self.chat_id, clear=False)

    def finish(self, chat_id: int | None, status: str) -> None:
        if self.kind and chat_id is not None:
            clear = status == "completed" or (status == "cancelled" and self.kind == "partial")
            if not clear or self.chat_id is not None:
                self._update(chat_id, clear=clear)

    def _update(self, chat_id: int, *, clear: bool) -> None:
        with SessionLocal() as db:
            if lock_chat_for_append(db, chat_id, workspace=self.owner) is None:
                return
            policy = control_for(db, self.owner, chat_id)
            if policy.pending_run not in {None, self.run_id}:
                raise ContextConflictError("An interrupted turn is awaiting review.")
            policy.pending_run = None if clear else self.run_id
            policy.pending_kind = None if clear else self.kind
            policy.pending_goal = None if clear else self.goal_id
            db.add(policy)
            db.commit()


def acknowledge_interruption(owner: int, chat_id: int, run_id: str) -> None:
    with SessionLocal() as db:
        owned_chat(db, owner, chat_id, lock=True)
        policy = control_for(db, owner, chat_id)
        if policy.pending_run != run_id:
            raise HTTPException(409, "Refresh the conversation before reviewing this interruption.")
        if policy.pending_goal:
            # Keep the checkpoint as evidence, but never resume an uncertain action.
            policy.blocked_goal = policy.pending_goal
        policy.pending_run = policy.pending_kind = policy.pending_goal = None
        db.commit()
