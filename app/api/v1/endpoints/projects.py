"""Local operator controls for one saved chat. Process creation remains a tool call."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from app.security.operator import OperatorCapability, OperatorPrincipal, get_operator_principal
from app.services import project_checkpoints, project_guidance
from app.services.agent_permissions import build_tool_context, load_execution_permissions
from app.services.execution.process_launch import ProcessError, supported
from app.services.execution.processes import Owner, process_manager
from app.services.project_scope import Project, ProjectError, project_lock
from app.services.workspace_root_service import workspace_root_registry


def _errors(response: Response) -> Iterator[None]:
    response.headers["Cache-Control"] = "no-store"
    try:
        yield
    except (ProjectError, ProcessError) as error:
        raise HTTPException(409, str(error)) from error
    except (OSError, ValueError) as error:
        raise HTTPException(422, "A selected project path is unavailable or excluded.") from error


router = APIRouter(prefix="/projects/{chat_id}", dependencies=[Depends(_errors)])


def _owner(chat_id: int, operator: OperatorPrincipal = Depends(get_operator_principal)) -> Owner:
    required = {
        OperatorCapability.TOOLS_MANAGE,
        OperatorCapability.TOOLS_EXECUTE,
        OperatorCapability.WORKSPACE_READ,
        OperatorCapability.WORKSPACE_WRITE,
    }
    if (
        not operator.is_local_operator
        or operator.controller_node_id
        or not required <= operator.capabilities
    ):
        raise HTTPException(403, "Full local operator access is required.")
    return Owner.current(operator.workspace_id, chat_id)


Scope = Annotated[Owner, Depends(_owner)]
Revision = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Selection = Annotated[
    list[Annotated[str, Field(min_length=1, max_length=400)]], Field(max_length=16)
]


class ProjectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    root_key: Revision


class Trust(ProjectRequest):
    directory: str = Field(default="", max_length=400)
    revision: Revision | None


class Coverage(ProjectRequest):
    paths: Selection
    retain: int = Field(ge=1, le=20)


class Restore(ProjectRequest):
    paths: Selection
    revision: Revision


class TerminalInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(max_length=4096)
    eof: bool = False
    confirmed: Literal[True]


def _project(owner: Owner, expected: str | None = None) -> Project:
    project = Project.current(owner.workspace_id, owner.chat_id)
    if project.root_key != owner.root_key or (expected is not None and expected != owner.root_key):
        raise ProjectError("The workspace changed. Refresh the project.")
    return project


def _backend(request: Request, owner: Owner, root: str | None) -> str | None:
    workspace = getattr(request.app.state, "coding_workspace", None)
    if workspace is not None and workspace.environment is not None:
        context = build_tool_context(
            owner.workspace_id,
            chat_id=owner.chat_id,
            run_id="project",
            workspace_root=root,
            permissions=load_execution_permissions(owner.workspace_id),
        )
        backend = workspace._execution_environment_for_context(context)
        if (
            backend
            and supported(backend)
            and not {"terminal.start", "terminal.run"} & context.disabled_tools
        ):
            return str(backend.name)
    return None


@router.get("")
def status(request: Request, owner: Scope) -> dict[str, Any]:
    root, source = workspace_root_registry.resolve_workspace_root(owner.workspace_id, owner.chat_id)
    result = {
        "workspace_root": root,
        "source": source,
        "root_key": owner.root_key,
        "processes": process_manager.jobs(owner),
        "backend": _backend(request, owner, root),
    }
    if not root:
        return result
    with project_lock:
        project = _project(owner)
        prefs = project.preferences()
        try:
            guidance = project_guidance.review(project)
        except (OSError, ValueError):
            guidance = project_guidance.review(project, "")
        return {
            **result,
            "guidance": guidance,
            "paths": prefs.covered,
            "retain": prefs.retain,
            "checkpoints": project_checkpoints.history(project),
        }


@router.get("/guidance")
def review(owner: Scope, directory: str = Query(default="", max_length=400)) -> dict[str, Any]:
    return project_guidance.review(_project(owner), directory)


@router.put("/guidance")
def trust(owner: Scope, payload: Trust) -> dict[str, Any]:
    project = _project(owner, payload.root_key)
    project_guidance.set_trust(project, payload.directory, payload.revision)
    return project_guidance.review(project)


@router.put("/coverage")
def coverage(owner: Scope, payload: Coverage) -> dict[str, Any]:
    project_checkpoints.configure(_project(owner, payload.root_key), payload.paths, payload.retain)
    return {"paths": payload.paths, "retain": payload.retain}


@router.get("/checkpoints/{checkpoint_id}")
def preview(owner: Scope, checkpoint_id: str) -> dict[str, Any]:
    return project_checkpoints.preview(_project(owner), checkpoint_id)


@router.post("/checkpoints/{checkpoint_id}/restore")
def restore(owner: Scope, checkpoint_id: str, payload: Restore) -> dict[str, Any]:
    paths = project_checkpoints.restore(
        _project(owner, payload.root_key), checkpoint_id, payload.revision, payload.paths
    )
    return {"restored": paths}


@router.delete("/checkpoints")
def clear(owner: Scope, payload: ProjectRequest) -> dict[str, bool]:
    project_checkpoints.clear_history(_project(owner, payload.root_key))
    return {"cleared": True}


@router.get("/processes")
def jobs(owner: Scope) -> list[dict[str, Any]]:
    return process_manager.jobs(owner)


@router.get("/processes/{handle}")
def poll(owner: Scope, handle: str, wait: int = Query(default=0, ge=0, le=10)) -> dict[str, Any]:
    return process_manager.poll(owner, handle, wait)


@router.post("/processes/{handle}/input")
def send_input(owner: Scope, handle: str, payload: TerminalInput) -> dict[str, Any]:
    disabled = load_execution_permissions(owner.workspace_id).disabled_tools
    if {"terminal.run", "terminal.start", "terminal.input"} & disabled:
        raise HTTPException(403, "Terminal input is disabled.")
    return process_manager.send(owner, handle, payload.text, eof=payload.eof)


@router.post("/processes/{handle}/terminate")
def terminate(owner: Scope, handle: str) -> dict[str, Any]:
    return process_manager.terminate(owner, handle)
