"""Local operator controls only. Signed events are accepted on a different socket."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from app.api.utils import get_current_workspace
from app.models.database.geist_user import WorkspaceModel
from app.security.operator import OperatorCapability, OperatorPrincipal, require_operator_capability
from app.services.connection_runtime import ConnectionRuntime
from app.services.connections.base import ConnectionRequestError
from app.services.connections.events import IDENTIFIER, create_source


router = APIRouter()
_read = require_operator_capability(OperatorCapability.WORKSPACE_READ)
_write = [
    Depends(require_operator_capability(OperatorCapability.WORKSPACE_WRITE)),
    Depends(require_operator_capability(OperatorCapability.SETTINGS_WRITE)),
]
_execute = [*_write, Depends(require_operator_capability(OperatorCapability.TOOLS_EXECUTE))]


def problem_handler(request: Request, error: Exception) -> JSONResponse:
    if not isinstance(error, ConnectionRequestError):
        raise error
    return JSONResponse(
        status_code=error.status,
        content={"detail": str(error)},
        headers={"Cache-Control": "no-store"},
    )


def _owner(
    request: Request,
    response: Response,
    workspace: WorkspaceModel = Depends(get_current_workspace),
    principal: OperatorPrincipal = Depends(_read),
) -> int:
    if not principal.is_local_operator or not principal.is_loopback:
        raise HTTPException(403, "Manage connections on the local device.")
    origin = request.headers.get("origin")
    if request.headers.get("sec-fetch-site") in {"cross-site", "same-site"} or (
        origin and origin != f"{request.url.scheme}://{request.url.netloc}"
    ):
        raise HTTPException(403, "Use the local Geist app.")
    response.headers["Cache-Control"] = "no-store"
    return workspace.workspace_id


def _runtime(request: Request) -> ConnectionRuntime:
    runtime: ConnectionRuntime = request.app.state.connections
    return runtime


Owner = Annotated[int, Depends(_owner)]
Runtime = Annotated[ConnectionRuntime, Depends(_runtime)]
Reference = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class BotInput(_Input):
    token: SecretStr


class PairInput(_Input):
    id: Reference


class ConfirmInput(PairInput):
    recipient: str = Field(pattern=r"^[1-9][0-9]{0,15}$")
    thread: int | None = Field(default=None, gt=0, lt=2**53)


class DigestInput(PairInput):
    reference: Reference
    attachment: bool


class ApprovalInput(DigestInput):
    expiry: int = Field(gt=0, lt=2**53)
    proof: Digest


class SourceInput(_Input):
    sender: str = Field(pattern=IDENTIFIER)
    type: str = Field(pattern=IDENTIFIER)
    routine_id: int = Field(gt=0, lt=2**53)
    binding: Digest


@router.get("/status")
def status(owner: Owner, runtime: Runtime):
    return runtime.status(owner)


@router.get("")
def details(owner: Owner, runtime: Runtime):
    return runtime.status(owner, details=True)


@router.post("/pair", dependencies=_write)
def begin(body: BotInput, owner: Owner, runtime: Runtime):
    return runtime.messaging.begin(owner, body.token.get_secret_value())


@router.post("/pair/check", dependencies=_write, status_code=204)
def check(body: PairInput, owner: Owner, runtime: Runtime):
    runtime.messaging.check(owner, body.id)


@router.post("/pair/confirm", dependencies=_write, status_code=204)
def confirm(body: ConfirmInput, owner: Owner, runtime: Runtime):
    runtime.messaging.confirm(owner, body.id, body.recipient, body.thread)


@router.post("/disconnect", dependencies=_write, status_code=204)
def disconnect(owner: Owner, runtime: Runtime):
    runtime.disconnect(owner)


@router.post("/digest/preview", dependencies=_write)
def preview(body: DigestInput, owner: Owner, runtime: Runtime):
    return runtime.messaging.preview(owner, body.id, body.reference, body.attachment)


@router.post("/digest/send", dependencies=_execute, status_code=204)
def send(body: ApprovalInput, owner: Owner, runtime: Runtime):
    runtime.messaging.approve(
        owner, body.id, body.reference, body.attachment, body.expiry, body.proof
    )


@router.post("/inbound/start", dependencies=_execute, status_code=204)
def start_inbound(body: PairInput, owner: Owner, runtime: Runtime):
    runtime.start_inbound(owner, body.id)


@router.post("/inbound/stop", dependencies=_write, status_code=204)
def stop_inbound(owner: Owner, runtime: Runtime):
    runtime.stop_inbound(owner)


@router.post("/events", dependencies=_execute)
def add_source(body: SourceInput, owner: Owner):
    return create_source(owner, body.sender, body.type, body.routine_id, body.binding)


@router.post("/events/revoke", dependencies=_write, status_code=204)
def revoke_source(body: PairInput, owner: Owner, runtime: Runtime):
    runtime.revoke(owner, body.id)


@router.post("/events/start", dependencies=_execute, status_code=204)
def start_listener(owner: Owner, runtime: Runtime):
    runtime.start_listener(owner)


@router.post("/events/stop", dependencies=_write, status_code=204)
def stop_listener(owner: Owner, runtime: Runtime):
    runtime.stop_listener(owner)
