"""Workspace root selection and native sandbox capability endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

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
