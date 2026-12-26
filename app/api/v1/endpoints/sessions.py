"""Local operator controls for a saved conversation."""

from typing import Annotated, Literal, Self

from fastapi import APIRouter, Depends, HTTPException, Path, Request, Response
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from app.api.utils import get_current_workspace
from app.models.database.database import SessionLocal
from app.models.database.geist_user import WorkspaceModel
from app.security.operator import OperatorCapability, OperatorPrincipal, require_operator_capability
from app.services import session_context, session_queue


router = APIRouter()
_read = require_operator_capability(OperatorCapability.WORKSPACE_READ)
_writes = [Depends(require_operator_capability(OperatorCapability.WORKSPACE_WRITE))]


def local_workspace(
    response: Response,
    workspace: WorkspaceModel = Depends(get_current_workspace),
    principal: OperatorPrincipal = Depends(_read),
) -> int:
    if not principal.is_local_operator:
        raise HTTPException(403, "Session controls are available on the local device only.")
    response.headers["Cache-Control"] = "no-store"
    return workspace.workspace_id


def worker(request: Request) -> session_queue.SessionWorker:
    queue: session_queue.SessionWorker = request.app.state.session_worker
    return queue


Workspace = Annotated[int, Depends(local_workspace)]
Worker = Annotated[session_queue.SessionWorker, Depends(worker)]
ChatId = Annotated[int, Path(gt=0, le=2**63 - 1)]
ItemId = Annotated[str, Path(pattern=r"^[a-f0-9]{32}$")]
TurnNumber = Annotated[int, Field(ge=1, le=2**31 - 1)]


class SessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class QueueRequest(SessionRequest):
    prompt: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20000)]
    expires_in: int = Field(ge=60, le=21600)
    interval_seconds: int | None = Field(default=None, ge=60, le=3600)

    @model_validator(mode="after")
    def interval_before_expiry(self) -> Self:
        if self.interval_seconds is not None and self.interval_seconds >= self.expires_in:
            raise ValueError("Choose an expiry later than the repeat interval.")
        if self.prompt.lower().split(maxsplit=1)[0] in {"/side", "/btw"}:
            raise ValueError("Side questions cannot be queued.")
        return self


class MoveRequest(SessionRequest):
    direction: Literal["up", "down"]


class BranchRequest(SessionRequest):
    position: TurnNumber
    mode: Literal["fork", "edit"]
    turn_id: str | None = Field(default=None, max_length=32)
    run_id: str | None = Field(default=None, max_length=80)


class ContextRequest(SessionRequest):
    budget: int = Field(ge=500, le=60000)
    keep_recent: int = Field(ge=1, le=8)
    excluded: list[TurnNumber] = Field(default_factory=list, max_length=256)


class ApplyContext(ContextRequest):
    digest: str = Field(pattern=r"^[a-f0-9]{64}$")


class ReviewRequest(SessionRequest):
    run_id: str = Field(min_length=1, max_length=80)


@router.get("/{chat_id}")
def state(chat_id: ChatId, workspace: Workspace, queue: Worker) -> dict:
    return session_queue.session_state(workspace, chat_id, queue.is_active(workspace, chat_id))


@router.post("/{chat_id}/queue", dependencies=_writes, status_code=201)
def enqueue(chat_id: ChatId, workspace: Workspace, queue: Worker, body: QueueRequest) -> dict:
    key = session_queue.add_prompt(workspace, chat_id, **body.model_dump())
    queue.wake()
    return {"id": key}


@router.post("/{chat_id}/queue/{item_id}/move", dependencies=_writes, status_code=204)
def reorder(chat_id: ChatId, workspace: Workspace, item_id: ItemId, body: MoveRequest) -> None:
    session_queue.move_prompt(workspace, chat_id, item_id, body.direction)


@router.delete("/{chat_id}/queue/{item_id}", dependencies=_writes, status_code=204)
def stop(chat_id: ChatId, workspace: Workspace, queue: Worker, item_id: ItemId) -> None:
    queue.cancel(workspace, chat_id, item_id)


@router.post("/{chat_id}/review", dependencies=_writes, status_code=204)
def review(chat_id: ChatId, workspace: Workspace, queue: Worker, body: ReviewRequest) -> None:
    if queue.is_active(workspace, chat_id):
        raise HTTPException(409, "The turn is still running.")
    session_context.acknowledge_interruption(workspace, chat_id, body.run_id)
    queue.wake()


@router.post("/{chat_id}/branch", dependencies=_writes, status_code=201)
def branch(chat_id: ChatId, workspace: Workspace, body: BranchRequest) -> dict:
    return session_context.fork_chat(workspace, chat_id, **body.model_dump())


@router.post("/{chat_id}/context/preview")
def preview(chat_id: ChatId, workspace: Workspace, body: ContextRequest) -> dict:
    try:
        return session_context.context_preview(workspace, chat_id, digest=None, **body.model_dump())
    except session_context.ContextConflictError as error:
        raise HTTPException(409, str(error)) from None


@router.put("/{chat_id}/context", dependencies=_writes)
def apply_context(chat_id: ChatId, workspace: Workspace, queue: Worker, body: ApplyContext) -> dict:
    if queue.is_active(workspace, chat_id):
        raise HTTPException(409, "Wait for the current turn before applying context changes.")
    try:
        return session_context.context_preview(workspace, chat_id, **body.model_dump())
    except session_context.ContextConflictError as error:
        raise HTTPException(409, str(error)) from None


@router.delete("/{chat_id}/context", dependencies=_writes, status_code=204)
def reset_context(chat_id: ChatId, workspace: Workspace, queue: Worker) -> None:
    if queue.is_active(workspace, chat_id):
        raise HTTPException(409, "Wait for the current turn before resetting context.")
    with SessionLocal() as db:
        session_context.owned_chat(db, workspace, chat_id, lock=True)
        policy = session_context.control_for(db, workspace, chat_id)
        policy.budget = policy.keep_recent = None
        policy.excluded = []
        db.commit()
