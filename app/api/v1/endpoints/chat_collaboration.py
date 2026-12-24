"""Collaborative shared chat endpoints: participants, SSE events, any-turn runs, and artifacts."""

from __future__ import annotations

import json
import logging
import threading
import uuid
from typing import Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, model_validator

from agents.agent_type import AgentType
from app.models.completion import CompleteTextParams
from app.security.operator import (
    OperatorPrincipal,
    get_operator_principal,
    require_chat_access,
)
from app.services.chat_artifacts import (
    ArtifactVersionConflictError,
    create_chat_artifact,
    delete_chat_artifact,
    get_chat_artifact,
    list_chat_artifacts,
    search_chat_artifacts,
    update_chat_artifact,
)
from app.services.chat_collaboration import (
    DEFAULT_SHARE_TOKEN_TTL_SECONDS,
    is_chat_shared,
    list_chat_participants,
    revoke_chat_participant,
    share_chat_with_participant,
)
from app.services.chat_events import chat_event_broker
from app.services.chat_orchestrator import RunAlreadyActiveError


logger = logging.getLogger(__name__)

router = APIRouter()


class ShareParticipantRequest(BaseModel):
    pitchblend_sub: str = Field(min_length=1, max_length=255)
    display_name: str = Field(min_length=1, max_length=255)
    role: Literal["collaborator"] = "collaborator"
    ttl_seconds: int = Field(default=DEFAULT_SHARE_TOKEN_TTL_SECONDS, ge=60, le=30 * 24 * 3600)


class PresenceUpdateRequest(BaseModel):
    is_typing: bool = False


class CollaborativeTurnRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=200_000)
    instruction_id: str | None = Field(default=None, min_length=1, max_length=128)
    agent_type: AgentType | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    enable_tools: bool = True


class CreateArtifactRequest(BaseModel):
    title: str = Field(min_length=1, max_length=255)
    content: str = Field(default="", max_length=500_000)
    kind: str = Field(default="markdown", min_length=1, max_length=64)
    mime_type: str | None = Field(default=None, max_length=128)


class UpdateArtifactRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=255)
    content: str | None = Field(default=None, max_length=500_000)
    kind: str | None = Field(default=None, min_length=1, max_length=64)
    mime_type: str | None = Field(default=None, max_length=128)
    expected_version: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _require_mutable_field(self) -> UpdateArtifactRequest:
        if (
            self.title is None
            and self.content is None
            and self.kind is None
            and self.mime_type is None
        ):
            raise ValueError("Provide at least one of title, content, kind, or mime_type")
        return self


def _require_owner(principal: OperatorPrincipal) -> None:
    if principal.is_chat_scoped or not principal.is_chat_owner:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the chat owner can manage shared participants",
        )


def _serialize_event_payload(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {k: _serialize_event_payload(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_serialize_event_payload(item) for item in value]
    return value


def _launch_detached_collaborative_run(
    *,
    chat_id: int,
    workspace_id: int,
    reserved_run_id: str,
    params: CompleteTextParams,
    author: dict[str, str],
    shared_chat: bool,
) -> tuple[str, str]:
    """Run a chat turn on a detached daemon thread and publish events to chat_event_broker.

    Uses ``reserved_run_id`` generated and reserved up front in ``run_controls`` so
    concurrent requests cannot race and clients always receive the real run ID.
    Returns ``(run_id, status)`` where ``status`` is ``"running"`` once ``run_started``
    is observed or ``"starting"`` if the model is still warming up past the wait window.
    """
    from app import main as main_module

    started_event = threading.Event()
    finished_event = threading.Event()
    started_run_id: list[str] = []
    start_error: list[Exception] = []

    def _worker() -> None:
        try:
            for stream_event in main_module.stream_chat_events(
                params,
                chat_id=chat_id,
                author=author,
                shared_chat=shared_chat,
                run_id=reserved_run_id,
            ):
                payload = _serialize_event_payload(stream_event.payload)
                if not isinstance(payload, dict):
                    payload = {"value": payload}
                if stream_event.event == "run_started":
                    run_id = str(payload.get("run_id") or reserved_run_id)
                    if run_id and not started_run_id:
                        started_run_id.append(run_id)
                        started_event.set()
                    chat_event_broker.publish(
                        chat_id,
                        "turn_started",
                        {
                            "run_id": run_id,
                            "chat_id": chat_id,
                            "prompt": params.prompt,
                            "author": author,
                        },
                    )
                elif stream_event.event == "delta":
                    chat_event_broker.publish(chat_id, "delta", payload)
                elif stream_event.event == "tool_call":
                    chat_event_broker.publish(chat_id, "tool_call", payload)
                elif stream_event.event == "artifact":
                    chat_event_broker.publish(chat_id, "artifact", payload)
                elif stream_event.event == "final":
                    chat_event_broker.publish(
                        chat_id,
                        "turn_completed",
                        {"author": author, "completion": payload},
                    )
                elif stream_event.event == "error":
                    chat_event_broker.publish(chat_id, "turn_failed", payload)
                elif stream_event.event == "cancelled":
                    chat_event_broker.publish(chat_id, "turn_cancelled", payload)
        except Exception as error:
            logger.exception("Detached collaborative run failed for chat %s", chat_id)
            if not started_event.is_set():
                start_error.append(error)
                started_event.set()
            chat_event_broker.publish(
                chat_id,
                "turn_failed",
                {"chat_id": chat_id, "message": "Collaborative turn failed"},
            )
        finally:
            main_module.run_controls.release_reservation(
                chat_id,
                workspace_id=workspace_id,
                run_id=reserved_run_id,
            )
            finished_event.set()
            if not started_event.is_set():
                started_event.set()

    thread = threading.Thread(
        target=_worker,
        name=f"geist-collab-chat-{chat_id}",
        daemon=True,
    )
    try:
        thread.start()
    except Exception:
        main_module.run_controls.release_reservation(
            chat_id,
            workspace_id=workspace_id,
            run_id=reserved_run_id,
        )
        raise

    started_event.wait(timeout=5.0)
    if start_error:
        raise start_error[0]
    if started_run_id:
        return started_run_id[0], "running"
    if finished_event.is_set():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Collaborative turn exited before starting a run",
        )
    return reserved_run_id, "starting"


@router.get("/{chat_id}/participants")
def get_participants(
    chat_id: int,
    include_revoked: bool = False,
    principal: OperatorPrincipal = Depends(get_operator_principal),
) -> dict[str, Any]:
    require_chat_access(chat_id, principal)
    from app import main as main_module

    participants = list_chat_participants(chat_id, include_revoked=include_revoked)
    presence = chat_event_broker.get_presence(chat_id)
    active_run_id = main_module.run_controls.active_run_id(
        chat_id, workspace_id=principal.workspace_id
    )
    return {
        "chat_id": chat_id,
        "shared": any(p.revoked_at is None for p in participants),
        "participants": [participant.to_dict() for participant in participants],
        "presence": presence,
        "active_run_id": active_run_id,
    }


@router.post("/{chat_id}/participants", status_code=status.HTTP_201_CREATED)
def add_participant(
    chat_id: int,
    payload: ShareParticipantRequest,
    principal: OperatorPrincipal = Depends(get_operator_principal),
) -> dict[str, Any]:
    require_chat_access(chat_id, principal)
    _require_owner(principal)
    try:
        participant, share_token = share_chat_with_participant(
            chat_id,
            pitchblend_sub=payload.pitchblend_sub,
            display_name=payload.display_name,
            role=payload.role,
            added_by_sub=principal.actor_sub or principal.subject,
            ttl_seconds=payload.ttl_seconds,
        )
    except LookupError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)
        ) from error

    chat_event_broker.publish(
        chat_id,
        "participant_changed",
        {"action": "added", "participant": participant.to_dict()},
    )
    return {
        "chat_id": chat_id,
        "participant": participant.to_dict(),
        "share_token": share_token,
        "auth_scheme": "GeistShare",
    }


@router.delete("/{chat_id}/participants/{pitchblend_sub}")
def remove_participant(
    chat_id: int,
    pitchblend_sub: str,
    principal: OperatorPrincipal = Depends(get_operator_principal),
) -> dict[str, Any]:
    require_chat_access(chat_id, principal)
    _require_owner(principal)
    revoked = revoke_chat_participant(chat_id, pitchblend_sub=pitchblend_sub)
    if not revoked:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Active participant not found for this chat",
        )
    chat_event_broker.disconnect_participant(chat_id, pitchblend_sub)
    chat_event_broker.publish(
        chat_id,
        "participant_changed",
        {"action": "revoked", "pitchblend_sub": pitchblend_sub},
    )
    return {"chat_id": chat_id, "pitchblend_sub": pitchblend_sub, "revoked": True}


@router.get("/{chat_id}/events")
async def stream_chat_collab_events(
    chat_id: int,
    after_seq: int = Query(default=0, ge=0),
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
    principal: OperatorPrincipal = Depends(get_operator_principal),
) -> StreamingResponse:
    require_chat_access(chat_id, principal)
    author = principal.author_metadata()
    resolved_after_seq = after_seq
    if resolved_after_seq == 0 and last_event_id:
        try:
            parsed_id = int(last_event_id.strip())
            if parsed_id > 0:
                resolved_after_seq = parsed_id
        except ValueError:
            pass

    async def event_generator():
        async for event in chat_event_broker.subscribe(
            chat_id,
            participant_sub=author["sub"],
            display_name=author["display_name"],
            role=author["role"],
            after_seq=resolved_after_seq,
        ):
            if event is None:
                yield ": keep-alive\n\n"
                continue
            body = json.dumps(event.to_dict(), ensure_ascii=False)
            yield f"id: {event.seq}\nevent: {event.event}\ndata: {body}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/{chat_id}/presence")
def update_presence(
    chat_id: int,
    payload: PresenceUpdateRequest,
    principal: OperatorPrincipal = Depends(get_operator_principal),
) -> dict[str, Any]:
    require_chat_access(chat_id, principal)
    author = principal.author_metadata()
    event = chat_event_broker.set_typing(
        chat_id,
        participant_sub=author["sub"],
        display_name=author["display_name"],
        role=author["role"],
        is_typing=payload.is_typing,
    )
    return {"chat_id": chat_id, "seq": event.seq, "is_typing": payload.is_typing}


@router.post("/{chat_id}/turns")
def submit_collaborative_turn(
    chat_id: int,
    payload: CollaborativeTurnRequest,
    principal: OperatorPrincipal = Depends(get_operator_principal),
) -> dict[str, Any]:
    """Any-turn collaborative entry point: steers an active run or starts a detached turn."""
    require_chat_access(chat_id, principal)
    from app import main as main_module

    author = principal.author_metadata()
    try:
        target_run_id, reserved = main_module.run_controls.reserve_or_get_active(
            chat_id, workspace_id=principal.workspace_id
        )
    except RunAlreadyActiveError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error

    if not reserved:
        instruction_id = payload.instruction_id or f"inst_{uuid.uuid4().hex[:12]}"
        try:
            instruction = main_module.run_controls.enqueue(
                target_run_id,
                principal.workspace_id,
                instruction_id,
                payload.prompt,
                author=author,
            )
        except ValueError as error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)
            ) from error
        if instruction is not None:
            chat_event_broker.publish(
                chat_id,
                "instruction_queued",
                {"run_id": target_run_id, "instruction": instruction, "author": author},
            )
            return {
                "mode": "steered",
                "chat_id": chat_id,
                "run_id": target_run_id,
                "instruction": instruction,
            }
        # The active run sealed between lookup and enqueue; atomically reserve a fresh turn.
        try:
            target_run_id, reserved = main_module.run_controls.reserve_or_get_active(
                chat_id, workspace_id=principal.workspace_id
            )
        except RunAlreadyActiveError as error:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(error),
            ) from error
        if not reserved:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This chat already has an active run; please retry your turn.",
            )

    completion_params = CompleteTextParams(
        prompt=payload.prompt,
        agent_type=payload.agent_type or AgentType.LLAMA,
        max_tokens=payload.max_tokens if payload.max_tokens is not None else 16,
        temperature=payload.temperature if payload.temperature is not None else 1.0,
        top_p=payload.top_p if payload.top_p is not None else 1.0,
        enable_tools=payload.enable_tools,
    )
    shared = principal.is_chat_scoped or is_chat_shared(chat_id)
    run_id, run_status = _launch_detached_collaborative_run(
        chat_id=chat_id,
        workspace_id=principal.workspace_id,
        reserved_run_id=target_run_id,
        params=completion_params,
        author=author,
        shared_chat=shared,
    )
    return {
        "mode": "started",
        "status": run_status,
        "chat_id": chat_id,
        "run_id": run_id,
        "author": author,
        "shared": shared,
    }


@router.get("/{chat_id}/artifacts")
def list_artifacts_endpoint(
    chat_id: int,
    principal: OperatorPrincipal = Depends(get_operator_principal),
) -> dict[str, Any]:
    require_chat_access(chat_id, principal)
    artifacts = list_chat_artifacts(chat_id)
    return {
        "chat_id": chat_id,
        "artifacts": [artifact.to_dict() for artifact in artifacts],
    }


@router.get("/{chat_id}/artifacts/search")
def search_artifacts_endpoint(
    chat_id: int,
    q: str = Query(default="", max_length=512),
    limit: int = Query(default=20, ge=1, le=100),
    principal: OperatorPrincipal = Depends(get_operator_principal),
) -> dict[str, Any]:
    require_chat_access(chat_id, principal)
    matches = search_chat_artifacts(chat_id, query=q, limit=limit)
    return {"chat_id": chat_id, "query": q, "matches": matches}


@router.post("/{chat_id}/artifacts", status_code=status.HTTP_201_CREATED)
def create_artifact_endpoint(
    chat_id: int,
    payload: CreateArtifactRequest,
    principal: OperatorPrincipal = Depends(get_operator_principal),
) -> dict[str, Any]:
    require_chat_access(chat_id, principal)
    author = principal.author_metadata()
    try:
        artifact = create_chat_artifact(
            chat_id,
            title=payload.title,
            content=payload.content,
            kind=payload.kind,
            mime_type=payload.mime_type,
            actor_sub=author["sub"],
            actor_name=author["display_name"],
        )
    except LookupError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)
        ) from error

    chat_event_broker.publish(
        chat_id,
        "artifact_updated",
        {
            "action": "created",
            "artifact": artifact.to_dict(include_content=False),
            "author": author,
        },
    )
    return {"artifact": artifact.to_dict()}


@router.get("/{chat_id}/artifacts/{artifact_id}")
def get_artifact_endpoint(
    chat_id: int,
    artifact_id: str,
    principal: OperatorPrincipal = Depends(get_operator_principal),
) -> dict[str, Any]:
    require_chat_access(chat_id, principal)
    artifact = get_chat_artifact(chat_id, artifact_id)
    if artifact is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found")
    return {"artifact": artifact.to_dict()}


@router.patch("/{chat_id}/artifacts/{artifact_id}")
def update_artifact_endpoint(
    chat_id: int,
    artifact_id: str,
    payload: UpdateArtifactRequest,
    principal: OperatorPrincipal = Depends(get_operator_principal),
) -> dict[str, Any]:
    require_chat_access(chat_id, principal)
    author = principal.author_metadata()
    try:
        artifact = update_chat_artifact(
            chat_id,
            artifact_id,
            content=payload.content,
            title=payload.title,
            kind=payload.kind,
            mime_type=payload.mime_type,
            expected_version=payload.expected_version,
            actor_sub=author["sub"],
            actor_name=author["display_name"],
        )
    except LookupError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from error
    except ArtifactVersionConflictError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": str(error),
                "expected_version": error.expected_version,
                "actual_version": error.actual_version,
            },
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)
        ) from error

    chat_event_broker.publish(
        chat_id,
        "artifact_updated",
        {
            "action": "updated",
            "artifact": artifact.to_dict(include_content=False),
            "author": author,
        },
    )
    return {"artifact": artifact.to_dict()}


@router.delete("/{chat_id}/artifacts/{artifact_id}")
def delete_artifact_endpoint(
    chat_id: int,
    artifact_id: str,
    principal: OperatorPrincipal = Depends(get_operator_principal),
) -> dict[str, Any]:
    require_chat_access(chat_id, principal)
    author = principal.author_metadata()
    deleted = delete_chat_artifact(
        chat_id,
        artifact_id,
        actor_sub=author["sub"],
        actor_name=author["display_name"],
    )
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found")
    chat_event_broker.publish(
        chat_id,
        "artifact_updated",
        {"action": "deleted", "artifact_id": artifact_id, "author": author},
    )
    return {"chat_id": chat_id, "artifact_id": artifact_id, "deleted": True}
