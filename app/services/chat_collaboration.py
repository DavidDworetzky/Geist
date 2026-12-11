"""Participant management, chat-scoped share tokens, and shared-session isolation."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from app.models.database.chat_collaboration import ChatParticipant
from app.models.database.chat_session import ChatSession
from app.models.database.database import SessionLocal


logger = logging.getLogger(__name__)

SHARE_TOKEN_SCHEME = "GeistShare"  # nosec B105 -- public authentication scheme name
SHARE_TOKEN_HEADER = "x-geist-share-token"  # nosec B105 -- public HTTP header name
SHARE_TOKEN_SECRET_ENV = "GEIST_SHARE_TOKEN_SECRET"  # nosec B105
DEFAULT_SHARE_TOKEN_TTL_SECONDS = 7 * 24 * 3600
MAX_SHARE_TOKEN_TTL_SECONDS = 30 * 24 * 3600
VALID_PARTICIPANT_ROLES = frozenset({"owner", "collaborator"})

# Only chat-scoped artifact tools are permitted inside a shared chat session.
# Host filesystem, shell, workspace document search, image generation, and MCP
# tools are denied fail-closed to prevent cross-workspace exfiltration and
# indirect prompt-injection side effects.
SHARED_CHAT_ALLOWED_TOOLS: frozenset[str] = frozenset(
    {
        "artifacts.create",
        "artifacts.update",
        "artifacts.read",
        "artifacts.search",
    }
)

_FALLBACK_SIGNING_KEY = secrets.token_bytes(32)


def _utcnow_naive() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


def _share_signing_key() -> bytes:
    """Resolve the HMAC key used to sign and verify chat-scoped share tokens."""
    explicit = os.getenv(SHARE_TOKEN_SECRET_ENV)
    if explicit and explicit.strip():
        return hashlib.sha256(explicit.strip().encode("utf-8")).digest()
    operator_token = os.getenv("GEIST_OPERATOR_TOKEN")
    if operator_token and operator_token.strip():
        return hashlib.sha256(f"geist-share:{operator_token.strip()}".encode()).digest()
    return _FALLBACK_SIGNING_KEY


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(f"{value}{padding}".encode("ascii"))


@dataclass(frozen=True)
class VerifiedShareToken:
    """Decoded claims from a cryptographically valid chat share token."""

    chat_session_id: int
    pitchblend_sub: str
    participant_id: int
    expires_at: datetime


@dataclass(frozen=True)
class ChatParticipantInfo:
    """Public representation of a chat participant."""

    participant_id: int
    chat_session_id: int
    pitchblend_sub: str
    display_name: str
    role: str
    added_by_sub: str | None
    added_at: str
    revoked_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _participant_to_info(row: ChatParticipant) -> ChatParticipantInfo:
    if row.participant_id is None or row.chat_session_id is None:
        raise ValueError("Persisted chat participant is missing its database identity")
    return ChatParticipantInfo(
        participant_id=row.participant_id,
        chat_session_id=row.chat_session_id,
        pitchblend_sub=str(row.pitchblend_sub),
        display_name=str(row.display_name),
        role=str(row.role),
        added_by_sub=str(row.added_by_sub) if row.added_by_sub is not None else None,
        added_at=row.added_at.isoformat() if row.added_at else "",
        revoked_at=row.revoked_at.isoformat() if row.revoked_at else None,
    )


def mint_chat_share_token(
    chat_session_id: int,
    pitchblend_sub: str,
    participant_id: int,
    *,
    ttl_seconds: int = DEFAULT_SHARE_TOKEN_TTL_SECONDS,
) -> str:
    """Mint an HMAC-SHA256 signed token scoped to a single chat and Pitchblend subject."""
    bounded_ttl = max(60, min(int(ttl_seconds), MAX_SHARE_TOKEN_TTL_SECONDS))
    now = int(time.time())
    payload = {
        "chat_id": int(chat_session_id),
        "sub": pitchblend_sub.strip(),
        "pid": int(participant_id),
        "iat": now,
        "exp": now + bounded_ttl,
    }
    encoded_payload = _b64url_encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    signing_input = f"v1.{encoded_payload}".encode("ascii")
    signature = hmac.new(_share_signing_key(), signing_input, hashlib.sha256).digest()
    return f"v1.{encoded_payload}.{_b64url_encode(signature)}"


def verify_chat_share_token(token: str) -> VerifiedShareToken | None:
    """Verify signature and expiry of a chat-scoped share token in constant time."""
    if not token or token.strip() != token or any(ch.isspace() for ch in token):
        return None
    parts = token.split(".")
    if len(parts) != 3 or parts[0] != "v1":
        return None
    _, encoded_payload, encoded_signature = parts
    signing_input = f"v1.{encoded_payload}".encode("ascii")
    expected_sig = _b64url_encode(
        hmac.new(_share_signing_key(), signing_input, hashlib.sha256).digest()
    )
    if not hmac.compare_digest(encoded_signature, expected_sig):
        return None
    try:
        payload = json.loads(_b64url_decode(encoded_payload).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    chat_id = payload.get("chat_id")
    sub = payload.get("sub")
    pid = payload.get("pid")
    exp = payload.get("exp")
    if (
        not isinstance(chat_id, int)
        or chat_id <= 0
        or not isinstance(sub, str)
        or not sub.strip()
        or not isinstance(pid, int)
        or pid <= 0
        or not isinstance(exp, int)
    ):
        return None
    if exp <= int(time.time()):
        return None
    return VerifiedShareToken(
        chat_session_id=chat_id,
        pitchblend_sub=sub.strip(),
        participant_id=pid,
        expires_at=datetime.fromtimestamp(exp, tz=UTC),
    )


def share_chat_with_participant(
    chat_session_id: int,
    *,
    pitchblend_sub: str,
    display_name: str,
    role: str = "collaborator",
    added_by_sub: str | None = None,
    ttl_seconds: int = DEFAULT_SHARE_TOKEN_TTL_SECONDS,
) -> tuple[ChatParticipantInfo, str]:
    """Authorize a Pitchblend login on a chat session and return its share token."""
    normalized_sub = pitchblend_sub.strip()
    normalized_name = display_name.strip()
    normalized_role = role.strip().lower()
    if not normalized_sub or len(normalized_sub) > 255:
        raise ValueError("pitchblend_sub must be between 1 and 255 characters")
    if not normalized_name or len(normalized_name) > 255:
        raise ValueError("display_name must be between 1 and 255 characters")
    if normalized_role not in VALID_PARTICIPANT_ROLES:
        raise ValueError(f"Unsupported participant role: {role}")

    now = _utcnow_naive()
    with SessionLocal() as session:
        chat_session = (
            session.query(ChatSession)
            .filter(ChatSession.chat_session_id == chat_session_id)
            .first()
        )
        if chat_session is None:
            raise LookupError(f"Chat session {chat_session_id} not found")

        existing = (
            session.query(ChatParticipant)
            .filter(
                ChatParticipant.chat_session_id == chat_session_id,
                ChatParticipant.pitchblend_sub == normalized_sub,
            )
            .first()
        )
        if existing is not None:
            existing.display_name = normalized_name
            existing.role = normalized_role
            existing.added_by_sub = added_by_sub
            existing.added_at = now
            existing.revoked_at = None
            participant = existing
        else:
            participant = ChatParticipant(
                chat_session_id=chat_session_id,
                pitchblend_sub=normalized_sub,
                display_name=normalized_name,
                role=normalized_role,
                added_by_sub=added_by_sub,
                added_at=now,
                revoked_at=None,
            )
            session.add(participant)

        if normalized_role == "collaborator" and chat_session.memory_enabled:
            chat_session.memory_enabled = False
            logger.info(
                "Disabled workspace memory on chat %s because a collaborator was added",
                chat_session_id,
            )

        session.commit()
        session.refresh(participant)
        info = _participant_to_info(participant)

    token = mint_chat_share_token(
        chat_session_id=info.chat_session_id,
        pitchblend_sub=info.pitchblend_sub,
        participant_id=info.participant_id,
        ttl_seconds=ttl_seconds,
    )
    return info, token


def revoke_chat_participant(chat_session_id: int, *, pitchblend_sub: str) -> bool:
    """Revoke a Pitchblend login's access to a chat session immediately."""
    normalized_sub = pitchblend_sub.strip()
    if not normalized_sub:
        return False
    with SessionLocal() as session:
        participant = (
            session.query(ChatParticipant)
            .filter(
                ChatParticipant.chat_session_id == chat_session_id,
                ChatParticipant.pitchblend_sub == normalized_sub,
                ChatParticipant.revoked_at.is_(None),
            )
            .first()
        )
        if participant is None:
            return False
        participant.revoked_at = _utcnow_naive()
        session.commit()
        return True


def list_chat_participants(
    chat_session_id: int, *, include_revoked: bool = False
) -> list[ChatParticipantInfo]:
    """List participants authorized for a chat session."""
    with SessionLocal() as session:
        query = session.query(ChatParticipant).filter(
            ChatParticipant.chat_session_id == chat_session_id
        )
        if not include_revoked:
            query = query.filter(ChatParticipant.revoked_at.is_(None))
        rows = query.order_by(ChatParticipant.added_at.asc()).all()
        return [_participant_to_info(row) for row in rows]


def get_active_participant(
    chat_session_id: int, *, pitchblend_sub: str
) -> ChatParticipantInfo | None:
    """Look up an active (non-revoked) participant on the host node."""
    normalized_sub = pitchblend_sub.strip()
    if not normalized_sub:
        return None
    with SessionLocal() as session:
        row = (
            session.query(ChatParticipant)
            .filter(
                ChatParticipant.chat_session_id == chat_session_id,
                ChatParticipant.pitchblend_sub == normalized_sub,
                ChatParticipant.revoked_at.is_(None),
            )
            .first()
        )
        return _participant_to_info(row) if row is not None else None


def is_chat_shared(chat_session_id: int | None) -> bool:
    """Return True when the chat session has at least one active collaborator."""
    if chat_session_id is None:
        return False
    with SessionLocal() as session:
        exists = (
            session.query(ChatParticipant.participant_id)
            .filter(
                ChatParticipant.chat_session_id == chat_session_id,
                ChatParticipant.role == "collaborator",
                ChatParticipant.revoked_at.is_(None),
            )
            .first()
        )
        return exists is not None
