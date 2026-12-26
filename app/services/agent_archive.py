"""Local profile backups. Export from an allowlist, never from a database dump."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import func
from sqlalchemy.orm import Session, load_only

from app.models.database.agent_profile import create_profile, public_key
from app.models.database.agent_routine import AgentRoutine
from app.models.database.chat_session import ChatSession
from app.models.database.database import SessionLocal
from app.models.database.geist_user import get_root_workspace
from app.models.database.session_control import SessionControl
from app.models.database.user_settings import UserSettings
from app.models.database.user_skill import UserSkill, UserSkillRevision
from app.models.user_settings import UserSettingsBase
from app.schemas.agent_archive import (
    FORMAT,
    MAX_ARCHIVE_BYTES,
    MAX_REVISIONS,
    MAX_TURNS,
    OMITTED,
    AgentArchive,
    Restore,
    SavedChat,
    SavedRoutine,
    SavedSettings,
    SavedSkill,
    SavedTurn,
    Selection,
    portable_text,
)
from app.schemas.routine import RoutineAccess
from app.schemas.user_skill import SkillContent
from app.services import user_skills


class ArchiveError(ValueError):
    """Safe local operator message. Never interpolate submitted or stored content."""


PAGE_SIZE = 30
PRIVACY = ("standard", "strict_zdr", "local_only")
REVIEW_SECONDS = 600
_receipts: dict[str, tuple[int, bytes, float, str]] = {}
_lock = threading.Lock()
_MAX_STORED_HISTORY = MAX_ARCHIVE_BYTES * 3
_INACCESSIBLE = "One of the selected items is unavailable. Refresh the list and select again."
_TOO_LARGE = "This backup exceeds 4 MiB. Select fewer items or shorter chats."


def _instant(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat()


def _conversation_text(value: str, *, user: bool = False) -> str:
    if user and value.lstrip().startswith("--- File:"):
        # Geist stores prepared file context and the original user query together.
        value = value.rpartition("\n\nUser Query: ")[2] or OMITTED
    if len(value) > 65536:
        raise ArchiveError("A selected message exceeds 65,536 characters.")
    try:
        return portable_text(value)
    except ValueError:
        return OMITTED


def _chat(db: Session, owner: int, ident: int, local: bool) -> SavedChat:
    row = (
        db.query(ChatSession)
        .filter_by(user_id=owner, chat_session_id=ident, memory_enabled=True)
        .filter(func.length(ChatSession.chat_history) <= _MAX_STORED_HISTORY)
        .one_or_none()
    )
    if row is None:
        raise ArchiveError(_INACCESSIBLE)
    history = json.loads(str(row.chat_history))
    if not isinstance(history, list) or not 1 <= len(history) <= MAX_TURNS:
        raise ArchiveError("Choose saved chats with 1 to 1,000 turns each.")
    excluded = set(
        db.query(SessionControl.excluded).filter_by(user_id=owner, chat_id=ident).scalar() or []
    )
    turns = []
    for index, item in enumerate(history, start=1):
        if index in excluded:
            continue
        if not isinstance(item, dict) or item.get("status", "completed") != "completed":
            continue
        if not isinstance(item.get("user"), str) or not isinstance(item.get("ai"), str):
            continue
        stamp = item.get("timestamp")
        turns.append(
            SavedTurn(
                user=_conversation_text(item["user"], user=True),
                ai=_conversation_text(item["ai"]),
                timestamp=_instant(datetime.fromisoformat(stamp)) if stamp else None,
            )
        )
    if not turns:
        raise ArchiveError("A selected chat has no completed text turns.")
    return SavedChat(
        created_at=_instant(row.create_date or datetime.now(UTC)),
        private=row.folder_id is not None or row.memory_mode != "public",
        local_only=bool(local or row.local_only_taint),
        turns=turns,
    )


def _skill(db: Session, owner: int, ident: str) -> SavedSkill:
    row = db.query(UserSkill).filter_by(workspace_id=owner, skill_id=ident).one_or_none()
    if not row or not row.current_revision or not 1 <= row.current_revision <= MAX_REVISIONS:
        raise ArchiveError("Choose available skills with up to 100 revisions each.")
    versions = (
        db.query(UserSkillRevision)
        .filter_by(skill_id=ident)
        .order_by(UserSkillRevision.revision)
        .limit(MAX_REVISIONS + 1)
        .all()
    )
    if [r.revision for r in versions] != list(range(1, row.current_revision + 1)):
        raise ArchiveError("A selected skill has incomplete revision history.")
    return SavedSkill.model_validate(
        {"name": row.name, "revisions": [r.instructions for r in versions]}
    )


def _routine(db: Session, owner: int, ident: int, selected: Selection) -> SavedRoutine:
    row = (
        db.query(AgentRoutine)
        .filter_by(user_id=owner, routine_id=ident, approval_status="approved")
        .options(
            load_only(
                AgentRoutine.skill_id,
                AgentRoutine.predecessor_routine_id,
                *(
                    getattr(AgentRoutine, name)
                    for name in SavedRoutine.model_fields
                    if name not in {"skill", "predecessor"}
                ),
            )
        )
        .one_or_none()
    )
    if not row:
        raise ArchiveError(_INACCESSIBLE)
    try:
        skill = selected.skills.index(row.skill_id) + 1 if row.skill_id else None
        predecessor = (
            selected.routines.index(row.predecessor_routine_id) + 1
            if row.predecessor_routine_id
            else None
        )
    except ValueError:
        raise ArchiveError("Also select each linked skill and predecessor routine.") from None
    data = {
        name: getattr(row, name)
        for name in SavedRoutine.model_fields
        if name not in {"skill", "predecessor", "run_at"}
    }
    return SavedRoutine(
        **data,
        skill=skill,
        predecessor=predecessor,
        run_at=_instant(row.run_at) if row.run_at else None,
    )


def _privacy(db: Session, owner: int) -> str:
    value = db.query(UserSettings.privacy_mode).filter_by(user_id=owner).scalar() or "standard"
    if value not in PRIVACY:
        raise ArchiveError("Review the profile privacy policy before continuing.")
    return str(value)


def _settings(db: Session, owner: int) -> SavedSettings:
    names = set(SavedSettings.model_fields) - {"intent_router"}
    row = (
        db.query(UserSettings)
        .filter_by(user_id=owner)
        .options(
            load_only(UserSettings.ui_preferences, *(getattr(UserSettings, name) for name in names))
        )
        .first()
    )
    source = row or UserSettingsBase()
    data = {name: getattr(source, name) for name in names}
    return SavedSettings(
        **data, intent_router=(source.ui_preferences or {}).get("intentRouterEnabled") is True
    )


def catalog(owner: int, page: int) -> dict[str, Any]:
    offset = (page - 1) * PAGE_SIZE
    with SessionLocal() as db:
        chats = (
            db.query(
                ChatSession.chat_session_id,
                ChatSession.create_date,
                ChatSession.memory_mode,
                ChatSession.folder_id,
                ChatSession.local_only_taint,
            )
            .filter_by(user_id=owner, memory_enabled=True)
            .order_by(ChatSession.chat_session_id.desc())
            .offset(offset)
            .limit(PAGE_SIZE + 1)
            .all()
        )
        skills = (
            db.query(UserSkill.skill_id, UserSkill.name, UserSkill.current_revision)
            .filter_by(workspace_id=owner)
            .order_by(UserSkill.skill_id)
            .offset(offset)
            .limit(PAGE_SIZE + 1)
            .all()
        )
        routines = (
            db.query(
                AgentRoutine.routine_id,
                AgentRoutine.name,
                AgentRoutine.skill_id,
                AgentRoutine.predecessor_routine_id,
            )
            .filter_by(user_id=owner, approval_status="approved")
            .order_by(AgentRoutine.routine_id.desc())
            .offset(offset)
            .limit(PAGE_SIZE + 1)
            .all()
        )
        return {
            "chats": [
                {
                    "id": row[0],
                    "created_at": _instant(row[1]) if row[1] else None,
                    "private": row[2] != "public" or row[3] is not None,
                    "local_only": bool(row[4]),
                }
                for row in chats[:PAGE_SIZE]
            ],
            "skills": [
                {"id": row[0], "name": _conversation_text(row[1]), "versions": row[2]}
                for row in skills[:PAGE_SIZE]
            ],
            "routines": [
                {
                    "id": row[0],
                    "name": _conversation_text(row[1]),
                    "skill": row[2],
                    "predecessor": row[3],
                }
                for row in routines[:PAGE_SIZE]
            ],
            "more": any(len(rows) > PAGE_SIZE for rows in (chats, skills, routines)),
            "privacy_mode": _privacy(db, owner),
        }


def export(owner: int, selected: Selection) -> bytes:
    size = 0
    with SessionLocal() as db:
        privacy = _privacy(db, owner)
        chats, skills, routines = [], [], []
        for chat_id in selected.chats:
            chat = _chat(db, owner, chat_id, privacy == "local_only")
            size += len(chat.model_dump_json().encode())
            if size > MAX_ARCHIVE_BYTES:
                raise ArchiveError(_TOO_LARGE)
            chats.append(chat)
        for skill_id in selected.skills:
            skill = _skill(db, owner, skill_id)
            size += len(skill.model_dump_json().encode())
            if size > MAX_ARCHIVE_BYTES:
                raise ArchiveError(_TOO_LARGE)
            skills.append(skill)
        for routine_id in selected.routines:
            routines.append(_routine(db, owner, routine_id, selected))
        archive = AgentArchive.model_validate(
            {
                "format": FORMAT,
                "privacy_mode": privacy,
                "settings": _settings(db, owner) if selected.settings else None,
                "chats": chats,
                "skills": skills,
                "routines": routines,
            }
        )
        return _encode(archive)


def _encode(archive: AgentArchive) -> bytes:
    payload = archive.model_dump_json().encode("utf-8")
    if len(payload) > MAX_ARCHIVE_BYTES:
        raise ArchiveError(_TOO_LARGE)
    return payload


def _effective_mode(db: Session, owner: int, archive: AgentArchive) -> str:
    return max((_privacy(db, owner), archive.privacy_mode), key=PRIVACY.index)


def preview(owner: int, archive: AgentArchive) -> dict[str, Any]:
    payload = _encode(archive)
    with SessionLocal() as db:
        mode = _effective_mode(db, owner, archive)
    receipt = uuid4().hex
    now = time.monotonic()
    with _lock:
        for key, (_, _, expires, _) in list(_receipts.items()):
            if expires <= now:
                del _receipts[key]
        if len(_receipts) >= 128:
            del _receipts[next(iter(_receipts))]
        _receipts[receipt] = (owner, hashlib.sha256(payload).digest(), now + REVIEW_SECONDS, mode)
    return {
        "receipt": receipt,
        "format": FORMAT,
        "privacy_mode": mode,
        "settings": archive.settings.model_dump() if archive.settings else None,
        "chats": [
            {
                "created_at": chat.created_at,
                "turns": len(chat.turns),
                "private": chat.private,
                "local_only": chat.local_only or mode == "local_only",
            }
            for chat in archive.chats
        ],
        "omitted": sum(
            text == OMITTED
            for chat in archive.chats
            for turn in chat.turns
            for text in (turn.user, turn.ai)
        ),
        "skills": [{"name": s.name, "versions": len(s.revisions)} for s in archive.skills],
        "routines": [
            {"name": r.name, "page": r.page_url, "skill": r.skill, "predecessor": r.predecessor}
            for r in archive.routines
        ],
    }


def _restore_skill(db: Session, owner: int, item: SavedSkill) -> str:
    content = SkillContent(name=item.name, instructions=item.revisions[0])
    skill = user_skills._create(db, owner, content, "import")
    skill.enabled = False
    for index, instructions in enumerate(item.revisions[1:], start=2):
        db.add(
            UserSkillRevision(
                skill_id=skill.skill_id,
                revision=index,
                origin="import",
                instructions=instructions,
                created_at=datetime.now(UTC),
            )
        )
    skill.current_revision = len(item.revisions)
    db.flush()
    return str(skill.skill_id)


def _restore_routines(db: Session, owner: int, archive: AgentArchive, skills: list[str]) -> None:
    rows = []
    for item in archive.routines:
        row = AgentRoutine(
            user_id=owner,
            **item.model_dump(exclude={"skill", "predecessor", "run_at"}),
            skill_id=skills[item.skill - 1] if item.skill else None,
            run_at=datetime.fromisoformat(item.run_at).astimezone(UTC).replace(tzinfo=None)
            if item.run_at
            else None,
            enabled=False,
            approval_status="pending",
            next_run_at=None,
            run_once_requested=False,
            allowed_tools=[],
        )
        row.access = RoutineAccess(profile="read_only", accounts=[], recipients=[])
        db.add(row)
        rows.append(row)
    db.flush()
    for item, row in zip(archive.routines, rows, strict=True):
        if item.predecessor:
            row.predecessor_routine_id = rows[item.predecessor - 1].routine_id


def restore(owner: int, request: Restore) -> dict[str, str]:
    archive = request.archive
    digest = hashlib.sha256(_encode(archive)).digest()
    with _lock:
        receipt = _receipts.get(request.receipt)
        if (
            not request.confirmed
            or not receipt
            or receipt[0] != owner
            or digest != receipt[1]
            or time.monotonic() >= receipt[2]
        ):
            raise ArchiveError("Preview this file again before restoring.")
        del _receipts[request.receipt]
    root = get_root_workspace()
    with SessionLocal.begin() as db:
        mode = max((_effective_mode(db, owner, archive), receipt[3]), key=PRIVACY.index)
        profile = create_profile(db, root, request.name)
        target = profile.workspace_id
        settings = archive.settings
        db.add(
            UserSettings(
                user_id=target,
                privacy_mode=mode,
                **(settings.model_dump(exclude={"intent_router"}) if settings else {}),
                ui_preferences={"intentRouterEnabled": settings.intent_router} if settings else {},
                agent_permissions={"mode": "require_approval", "always_allow": []},
            )
        )
        for chat in archive.chats:
            turns = []
            for turn in chat.turns:
                record = turn.model_dump(exclude_none=True)
                record.update(turn_id=uuid4().hex, status="completed")
                turns.append(record)
            db.add(
                ChatSession(
                    user_id=target,
                    chat_history=json.dumps(turns, ensure_ascii=False),
                    memory_enabled=True,
                    memory_mode="private" if chat.private else "public",
                    local_only_taint=chat.local_only or mode == "local_only",
                    create_date=datetime.fromisoformat(chat.created_at)
                    .astimezone(UTC)
                    .replace(tzinfo=None),
                    update_date=datetime.now(UTC).replace(tzinfo=None),
                )
            )
        skills = [_restore_skill(db, target, item) for item in archive.skills]
        _restore_routines(db, target, archive, skills)
        return {"key": public_key(profile), "name": profile.display_name or ""}
