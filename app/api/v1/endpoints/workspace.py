"""Workspace root selection and native sandbox capability endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from adapters.workspace_file_adapter import WorkspaceFileAdapter
from app.api.v1.endpoints.projects import router as projects_router
from app.security.operator import (
    OperatorCapability,
    OperatorPrincipal,
    require_operator_capability,
)
from app.services.execution.sandbox import describe_native_sandbox_capabilities
from app.services.workspace_root_service import (
    validate_workspace_root,
    workspace_root_registry,
)


router = APIRouter()
router.include_router(projects_router)
_require_tools_manage = require_operator_capability(OperatorCapability.TOOLS_MANAGE)


class WorkspaceRootUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workspace_root: str | None = Field(default=None, max_length=2048)
    chat_id: int | None = Field(default=None, ge=1)


class WorkspaceRootValidateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workspace_root: str = Field(min_length=1, max_length=2048)


def _workspace_status_payload(workspace_id: int, chat_id: int | None) -> dict[str, Any]:
    payload = workspace_root_registry.describe(workspace_id, chat_id=chat_id)
    payload["sandbox"] = describe_native_sandbox_capabilities()
    return payload


@router.get("")
def get_workspace_root(
    chat_id: int | None = Query(default=None, ge=1),
    operator: OperatorPrincipal = Depends(_require_tools_manage),
) -> dict[str, Any]:
    """Inspect the active workspace root (per-chat or default) and native sandbox capabilities."""
    return _workspace_status_payload(operator.workspace_id, chat_id)


@router.put("")
def set_workspace_root(
    payload: WorkspaceRootUpdateRequest,
    operator: OperatorPrincipal = Depends(_require_tools_manage),
) -> dict[str, Any]:
    """Bind or clear the validated workspace root for a chat or the operator workspace."""
    try:
        workspace_root_registry.set_workspace_root(
            operator.workspace_id,
            payload.workspace_root,
            chat_id=payload.chat_id,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return _workspace_status_payload(operator.workspace_id, payload.chat_id)


@router.delete("")
def clear_workspace_root(
    chat_id: int | None = Query(default=None, ge=1),
    operator: OperatorPrincipal = Depends(_require_tools_manage),
) -> dict[str, Any]:
    """Clear the bound workspace root for a chat or the operator workspace."""
    workspace_root_registry.set_workspace_root(
        operator.workspace_id,
        None,
        chat_id=chat_id,
    )
    return _workspace_status_payload(operator.workspace_id, chat_id)


@router.post("/validate")
def validate_workspace_root_endpoint(
    payload: WorkspaceRootValidateRequest,
    operator: OperatorPrincipal = Depends(_require_tools_manage),
) -> dict[str, Any]:
    """Validate a candidate host directory without mutating active workspace state."""
    del operator
    try:
        resolved = validate_workspace_root(payload.workspace_root)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {
        "valid": True,
        "workspace_root": resolved,
        "sandbox": describe_native_sandbox_capabilities(),
    }


@router.get("/files")
def list_workspace_files_endpoint(
    chat_id: int | None = Query(default=None, ge=1),
    query: str = Query(default="", max_length=256),
    limit: int = Query(default=100, ge=1, le=500),
    operator: OperatorPrincipal = Depends(_require_tools_manage),
) -> dict[str, Any]:
    """Return bounded, sensitive-filtered file paths in the active workspace for @file autocomplete."""
    active_root, _source = workspace_root_registry.resolve_workspace_root(
        operator.workspace_id, chat_id=chat_id
    )
    if not active_root:
        return {"workspace_root": None, "files": []}
    try:
        adapter = WorkspaceFileAdapter(active_root)
        candidates = adapter.list_files(limit=2000 if query.strip() else limit)
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    needle = query.strip().lower()
    if needle:
        filtered = [path for path in candidates if needle in path.lower()][:limit]
    else:
        filtered = candidates[:limit]
    return {"workspace_root": active_root, "files": filtered}
