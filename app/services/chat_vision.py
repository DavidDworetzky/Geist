"""Transient vision requests and conversation-owned attachments.

Preflight tickets contain no pixels. A ticket is consumed once, only when the
client submits the turn after any required confirmation.
"""

import base64
import hashlib
import io
import json
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import HTTPException
from PIL import Image
from sqlalchemy import or_, select

from agents.model_catalog import resolve_request_spec
from app.models.database.chat_session import ChatImage, ChatSession, lock_chat_for_append
from app.models.database.database import SessionLocal
from app.services.privacy_policy import (
    PrivacyMode,
    enforce_online_inference_policy,
    is_local_loopback_endpoint,
    is_openrouter_endpoint,
    normalize_privacy_mode,
)
from app.services.user_settings_service import UserSettingsService


MAX_BYTES = 8 * 1024 * 1024
MAX_TOTAL = 2 * MAX_BYTES
MAX_PIXELS = 16_000_000
MAX_IMAGES = 4
TYPES = {"image/png": "PNG", "image/jpeg": "JPEG"}
_UNAVAILABLE = "Select an installed vision-capable chat model or a compatible online model."
_CHANGED = "The model, privacy settings or attachments changed. Review the images and try again."


@dataclass(frozen=True)
class Attachment:
    image_id: str
    media_type: str
    content: bytes = field(repr=False)

    def data_url(self):
        return f"data:{self.media_type};base64," + base64.b64encode(self.content).decode("ascii")


def decode_images(images, ids):
    if (
        len(images) + len(ids) > MAX_IMAGES
        or len(set(ids)) != len(ids)
        or any(not re.fullmatch("[a-f0-9]{32}", key) for key in ids)
    ):
        raise HTTPException(422, "Select up to four distinct screenshots.")
    result = []
    total = 0
    for url in images:
        try:
            if len(url) > 4 * ((MAX_BYTES + 2) // 3) + 32:
                raise ValueError
            header, data = url.split(",", 1)
            media = next(m for m in TYPES if header == f"data:{m};base64")
            raw = base64.b64decode(data, validate=True)
            total += len(raw)
            if len(raw) > MAX_BYTES or total > MAX_TOTAL:
                raise ValueError
            with Image.open(io.BytesIO(raw), formats=[TYPES[media]]) as image:
                if image.width * image.height > MAX_PIXELS or getattr(image, "is_animated", False):
                    raise ValueError
                image.load()
                # Re-encode pixels only, stripping EXIF, text chunks and trailing files.
                clean = image.convert("RGBA" if media == "image/png" else "RGB")
                clean.info.clear()
                output = io.BytesIO()
                clean.save(
                    output,
                    format=TYPES[media],
                    **({"quality": 95} if media == "image/jpeg" else {}),
                )
                if output.tell() > MAX_BYTES:
                    raise ValueError
                result.append(Attachment(uuid4().hex, media, output.getvalue()))
        except Exception:
            raise HTTPException(
                422, "Use a still PNG or JPEG up to 16 MP and 8 MiB each, 16 MiB total."
            ) from None
    return tuple(result)


@dataclass(frozen=True)
class Route:
    provider: str
    model: str
    destination: str
    grant: str | None = None


def local_route(model, ready):
    if not ready or not model:
        raise HTTPException(422, _UNAVAILABLE)
    return Route("Local", model, "This device")


def agent_route(agent):
    if not callable(getattr(agent, "stream_model_turn", None)):
        raise HTTPException(422, _UNAVAILABLE)
    if callable(getattr(agent, "vision_ready", None)):
        return local_route(agent.model_id, agent.vision_ready())
    model = getattr(agent, "model", "")
    spec = resolve_request_spec(model) if model else None
    if not spec or spec.local or not spec.supports_vision:
        raise HTTPException(422, _UNAVAILABLE)
    endpoint = (
        agent._anthropic_messages_url() if agent._is_anthropic() else agent._openai_chat_url()
    )
    url = urlsplit(endpoint)
    if (
        url.scheme != "https"
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
        or "\\" in endpoint
    ):
        raise HTTPException(422, "Select a trusted HTTPS vision provider.")
    origin = f"https://{url.netloc}"
    grant = hashlib.sha256(endpoint.encode()).hexdigest()
    return Route(url.hostname, model, origin, grant)


@dataclass(frozen=True)
class Review:
    workspace: int
    chat: int | None
    ids: tuple[str, ...]
    temporary: bool
    route: Route
    mode: PrivacyMode
    operator: str

    def check_retention(self, memory_enabled: bool) -> None:
        # Incognito combines Local-Only with Memory Off. Either control
        # can also be used independently in a regular chat.
        if self.mode == "local_only" and not memory_enabled and not self.temporary:
            raise HTTPException(422, "Incognito screenshots must be temporary.")

    def check(self, *, new_chat_memory: bool = True):
        if self.route.grant is not None:
            if self.temporary or self.mode == "local_only":
                raise HTTPException(
                    422, "Use a local vision model in Local-Only or Incognito mode."
                )
            enforce_online_inference_policy(self.route.destination, privacy_mode=self.mode)
            if self.mode == "strict_zdr" and not (
                is_openrouter_endpoint(self.route.destination)
                or is_local_loopback_endpoint(self.route.destination)
            ):
                raise HTTPException(422, "This endpoint cannot enforce Strict ZDR for screenshots.")
        if self.chat is None:
            self.check_retention(new_chat_memory)
            if self.ids:
                raise HTTPException(422, "Open the original chat to use a saved image.")
            return False
        with SessionLocal() as session:
            chat = (
                session.query(ChatSession.memory_enabled, ChatSession.local_only_taint)
                .filter_by(user_id=self.workspace, chat_session_id=self.chat)
                .first()
            )
            if chat is None:
                raise HTTPException(404, "Chat unavailable")
            if (
                chat.local_only_taint
                and self.route.grant is not None
                and not is_local_loopback_endpoint(self.route.destination)
            ):
                raise HTTPException(403, "This chat is local-only. Choose a local model.")
            self.check_retention(chat.memory_enabled)
            grants = (
                session.query(ChatImage.grants)
                .filter_by(user_id=self.workspace, chat_id=self.chat)
                .filter(ChatImage.image_id.in_(self.ids))
                .all()
            )
            if len(grants) != len(self.ids):
                raise HTTPException(422, "Saved image unavailable in this chat.")
            return bool(
                self.route.grant and any(self.route.grant not in json.loads(g[0]) for g in grants)
            )


def _privacy(workspace):
    settings = UserSettingsService.get_or_create_workspace_settings_by_id(workspace)
    if not settings.privacy_mode:
        raise HTTPException(422, _CHANGED)
    mode = normalize_privacy_mode(settings.privacy_mode)
    return mode


def review(params, workspace, chat, route, operator):
    return Review(
        workspace,
        chat,
        tuple(params.image_ids),
        params.temporary_images,
        route,
        _privacy(workspace),
        operator,
    )


_tickets: dict[str, tuple[float, Review]] = {}
_lock = threading.Lock()


def preflight(params, workspace, route, operator):
    decode_images([], params.image_ids)
    request = review(params, workspace, params.chat_id, route, operator)
    required = request.check()
    token = secrets.token_urlsafe(32)
    with _lock:
        now = time.monotonic()
        while _tickets:
            first = next(iter(_tickets))
            if _tickets[first][0] > now and len(_tickets) < 512:
                break
            del _tickets[first]
        _tickets[token] = (now + 300, request)
    return {
        "provider": route.provider,
        "model": route.model,
        "destination": route.destination,
        "consent_required": required,
        "image_consent": token,
    }


def _saved(session, workspace, chat, key):
    row = session.query(ChatImage).filter_by(user_id=workspace, chat_id=chat, image_id=key).first()
    if row is None:
        raise HTTPException(404, "Screenshot unavailable")
    return row


def preview(workspace, chat, key):
    with SessionLocal() as session:
        row = _saved(session, workspace, chat, key)
        return Attachment(key, row.media_type, row.content)


@dataclass(frozen=True)
class VisionTurn:
    request: Review
    additions: tuple[Attachment, ...]

    def dispatch(self, agent):
        req = self.request
        if agent_route(agent) != req.route or _privacy(req.workspace) != req.mode:
            raise HTTPException(422, _CHANGED)
        req.check()
        pictures = [preview(req.workspace, req.chat, key) for key in req.ids] + list(self.additions)
        if sum(len(pic.content) for pic in pictures) > MAX_TOTAL:
            raise HTTPException(422, "Screenshots exceed 16 MiB combined.")
        return tuple(pic.data_url() for pic in pictures)

    @property
    def image_ids(self):
        return [] if self.request.temporary else [item.image_id for item in self.additions]

    def save(self, session, chat, entry):
        req = self.request
        if req.temporary:
            return
        req.check_retention(chat.memory_enabled)
        if chat.user_id != req.workspace or (
            req.chat is not None and chat.chat_session_id != req.chat
        ):
            raise ValueError("Image ownership changed")
        grant = req.route.grant
        if grant:
            for key in req.ids:
                row = _saved(session, req.workspace, req.chat, key)
                row.grants = json.dumps(sorted(set(json.loads(row.grants)) | {grant}))
        for image in self.additions:
            session.add(
                ChatImage(
                    user_id=req.workspace,
                    chat_id=chat.chat_session_id,
                    turn_id=entry["turn_id"],
                    image_id=image.image_id,
                    media_type=image.media_type,
                    content=image.content,
                    grants=json.dumps([grant] if grant else []),
                )
            )
        if self.additions:
            entry["image_ids"] = self.image_ids


def authorize(params, workspace, chat, agent):
    if not params.images and not params.image_ids:
        return None
    request = review(params, workspace, chat, agent_route(agent), params._vision_operator)
    with _lock:
        ticket = _tickets.pop(params.image_consent or "", None)
    if not ticket or ticket[0] <= time.monotonic() or request != ticket[1]:
        raise HTTPException(422, _CHANGED)
    request.check(new_chat_memory=params.memory_enabled)
    return VisionTurn(request, params._attachments)


def delete_chat(workspace, chat):
    from app.models.database.agent_goal import AgentGoal
    from app.models.database.agent_routine import AgentRoutineRun
    from app.models.database.memory import MemoryEmbedding, MemoryRecord

    with SessionLocal() as session:
        row = lock_chat_for_append(session, chat, workspace=workspace)
        if row is None:
            raise HTTPException(404, "Chat unavailable")
        session.query(ChatImage).filter_by(chat_id=chat).delete()
        session.query(AgentGoal).filter_by(chat_id=chat).delete()
        session.query(AgentRoutineRun).filter_by(chat_id=chat).update({"chat_id": None})
        linked = or_(
            MemoryRecord.chat_session_id == chat, MemoryRecord.source_chat_session_id == chat
        )
        session.query(MemoryEmbedding).filter(
            MemoryEmbedding.memory_id.in_(select(MemoryRecord.memory_id).where(linked))
        ).delete(synchronize_session=False)
        session.query(MemoryRecord).filter(linked).delete(synchronize_session=False)
        session.delete(row)
        session.commit()
    with _lock:
        for key, (_, item) in list(_tickets.items()):
            if item.workspace == workspace and item.chat == chat:
                del _tickets[key]
