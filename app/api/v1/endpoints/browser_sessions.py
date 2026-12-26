"""Local operator boundary for isolated, profile-scoped browser readers."""

from collections.abc import Iterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from app.api.utils import get_current_workspace
from app.models.database.agent_profile import PERSONAL, public_key
from app.models.database.geist_user import DEFAULT_WORKSPACE_KEY, WorkspaceModel
from app.security.operator import OperatorCapability, OperatorPrincipal, require_operator_capability
from app.services.browser_reader import BrowserError
from app.services.browser_runtime import trusted_runtime
from app.services.browser_sessions import BrowserSessions, MissingSessionError


router = APIRouter()
_read = require_operator_capability(OperatorCapability.WORKSPACE_READ)
_write = Depends(require_operator_capability(OperatorCapability.WORKSPACE_WRITE))
_execute = Depends(require_operator_capability(OperatorCapability.TOOLS_EXECUTE))


def local(
    request: Request, response: Response, operator: OperatorPrincipal = Depends(_read)
) -> Iterator[BrowserSessions]:
    if not operator.is_local_operator:
        raise HTTPException(403, "Browser sessions are available to the local operator only.")
    response.headers["Cache-Control"] = "no-store"
    try:
        yield request.app.state.browser_sessions
    except MissingSessionError as error:
        raise HTTPException(404, str(error)) from None
    except BrowserError as error:
        raise HTTPException(409, str(error)) from None


Owner = Annotated[WorkspaceModel, Depends(get_current_workspace)]
Sessions = Annotated[BrowserSessions, Depends(local)]
Key = Annotated[str, Path(pattern="^[a-f0-9]{32}$")]


class Navigate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    url: str = Field(min_length=1, max_length=2048)


class OpenSession(Navigate):
    chat_id: int = Field(gt=0, le=2**63 - 1)


@router.get("")
def status(owner: Owner, sessions: Sessions) -> dict:
    runtime = trusted_runtime()
    key = public_key(owner)
    return {
        "available": runtime is not None,
        "package": runtime.package if runtime else None,
        "version": runtime.version if runtime else None,
        "profile": {
            "key": key,
            "name": PERSONAL if key == DEFAULT_WORKSPACE_KEY else owner.display_name,
        },
        "sessions": sessions.list_sessions(owner.workspace_id),
    }


@router.post("", status_code=201, dependencies=[_write, _execute])
def start(owner: Owner, sessions: Sessions, body: OpenSession) -> dict:
    return sessions.open(owner.workspace_id, body.chat_id, body.url)


@router.post("/{key}/select", dependencies=[_write, _execute])
def select(owner: Owner, sessions: Sessions, key: Key) -> dict:
    return sessions.select(owner.workspace_id, key)


@router.post("/{key}/navigate", dependencies=[_write, _execute])
def navigate(owner: Owner, sessions: Sessions, key: Key, body: Navigate) -> dict:
    return sessions.navigate(owner.workspace_id, key, body.url)


@router.post("/{key}/snapshot", dependencies=[_execute])
def snapshot(owner: Owner, sessions: Sessions, key: Key) -> dict:
    return sessions.snapshot(owner.workspace_id, key)


@router.post("/{key}/takeover", dependencies=[_write])
def take_over(owner: Owner, sessions: Sessions, key: Key) -> dict:
    return sessions.take_over(owner.workspace_id, key)


@router.post("/{key}/resume", dependencies=[_write, _execute])
def resume(owner: Owner, sessions: Sessions, key: Key) -> dict:
    return sessions.resume(owner.workspace_id, key)


@router.delete("/{key}", status_code=204, dependencies=[_write])
def stop(owner: Owner, sessions: Sessions, key: Key) -> None:
    sessions.stop(owner.workspace_id, key)
