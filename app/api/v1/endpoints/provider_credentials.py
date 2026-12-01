"""Operator-gated API endpoints for online provider API key management.

Secret values are accepted over PUT, stored in OS Keychain or the safeStorage
master-key vault, and NEVER returned in any HTTP response.
"""

from __future__ import annotations

import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel, Field

from app.security.operator import (
    OperatorCapability,
    OperatorPrincipal,
    require_operator_capability,
)
from app.services.provider_credentials import (
    ProviderCredentialError,
    ProviderCredentialService,
    ProviderCredentialStatus,
    describe_credential_backend,
)


logger = logging.getLogger(__name__)
router = APIRouter()

_require_read = require_operator_capability(OperatorCapability.WORKSPACE_READ)
_require_settings_write = require_operator_capability(OperatorCapability.SETTINGS_WRITE)


class ProviderCredentialStatusResponse(BaseModel):
    """Redacted provider credential status."""

    provider_id: str
    display_name: str
    configured: bool
    source: str
    key_hint: str | None = None
    storage_backend: str | None = None
    updated_at: datetime | None = None


class ProviderCredentialsListResponse(BaseModel):
    """List of all supported online providers and active credential storage backend."""

    storage_backend: str
    providers: list[ProviderCredentialStatusResponse]


class ProviderCredentialUpdateRequest(BaseModel):
    """Request body for storing or replacing a provider API key."""

    api_key: str = Field(..., min_length=1, max_length=4096)


def _to_response(item: ProviderCredentialStatus) -> ProviderCredentialStatusResponse:
    return ProviderCredentialStatusResponse(
        provider_id=item.provider_id,
        display_name=item.display_name,
        configured=item.configured,
        source=item.source,
        key_hint=item.key_hint,
        storage_backend=item.storage_backend,
        updated_at=item.updated_at,
    )


def _set_no_store(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"


@router.get("/providers", response_model=ProviderCredentialsListResponse)
def list_provider_credentials_endpoint(
    response: Response,
    principal: OperatorPrincipal = Depends(_require_read),
) -> ProviderCredentialsListResponse:
    """List redacted credential statuses for all supported online providers."""
    _set_no_store(response)
    statuses = ProviderCredentialService.list_provider_statuses(principal.workspace_id)
    return ProviderCredentialsListResponse(
        storage_backend=describe_credential_backend(),
        providers=[_to_response(item) for item in statuses],
    )


@router.put("/providers/{provider}", response_model=ProviderCredentialStatusResponse)
def set_provider_credential_endpoint(
    provider: str,
    payload: ProviderCredentialUpdateRequest,
    response: Response,
    principal: OperatorPrincipal = Depends(_require_settings_write),
) -> ProviderCredentialStatusResponse:
    """Store or replace a provider API key in OS Keychain / vault (never echoed back)."""
    _set_no_store(response)
    try:
        updated = ProviderCredentialService.set_provider_api_key(
            provider,
            payload.api_key,
            workspace_id=principal.workspace_id,
        )
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error
    except ProviderCredentialError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error
    assert isinstance(updated, ProviderCredentialStatus)
    return _to_response(updated)


@router.delete("/providers/{provider}", response_model=ProviderCredentialStatusResponse)
def delete_provider_credential_endpoint(
    provider: str,
    response: Response,
    principal: OperatorPrincipal = Depends(_require_settings_write),
) -> ProviderCredentialStatusResponse:
    """Remove a stored provider API key from OS Keychain / vault and SQLite metadata."""
    _set_no_store(response)
    try:
        updated = ProviderCredentialService.delete_provider_api_key(
            provider,
            workspace_id=principal.workspace_id,
        )
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error
    assert isinstance(updated, ProviderCredentialStatus)
    return _to_response(updated)
