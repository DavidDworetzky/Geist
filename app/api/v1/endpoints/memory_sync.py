from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute

from app.schemas.memory_sync import (
    MemorySyncApplyRequest,
    MemorySyncApplyResponse,
    MemorySyncSnapshotResponse,
)
from app.security.operator import OperatorCapability, OperatorPrincipal, get_operator_principal
from app.services.memory_sync_service import (
    MemorySyncConflictError,
    MemorySyncStorageKeyError,
    apply_memory_sync_batch,
    export_memory_sync_snapshot,
)


class MemorySyncRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError:
                # FastAPI's default validation detail echoes the input, including memory text.
                raise HTTPException(422, "Invalid memory sync request") from None
            except (MemorySyncStorageKeyError, MemorySyncConflictError) as error:
                code = (
                    "storage_key_unavailable"
                    if isinstance(error, MemorySyncStorageKeyError)
                    else "sync_conflict"
                )
                raise HTTPException(409, detail={"code": code, "message": str(error)}) from error

        return handle


router = APIRouter(route_class=MemorySyncRoute)


def _local_operator(
    capability: OperatorCapability,
) -> Callable[[OperatorPrincipal], OperatorPrincipal]:
    def dependency(
        principal: OperatorPrincipal = Depends(get_operator_principal),
    ) -> OperatorPrincipal:
        if (
            not principal.is_local_operator
            or not principal.is_loopback
            or principal.controller_node_id is not None
            or not principal.has_capability(capability)
        ):
            raise HTTPException(403, "Local workspace operator required")
        return principal

    return dependency


@router.get("/snapshot")
def snapshot(
    response: Response,
    principal: OperatorPrincipal = Depends(_local_operator(OperatorCapability.WORKSPACE_READ)),
) -> MemorySyncSnapshotResponse:
    response.headers["Cache-Control"] = "no-store"
    return export_memory_sync_snapshot(principal.workspace_id)


@router.post("/apply")
def apply(
    batch: MemorySyncApplyRequest,
    response: Response,
    principal: OperatorPrincipal = Depends(_local_operator(OperatorCapability.WORKSPACE_WRITE)),
) -> MemorySyncApplyResponse:
    response.headers["Cache-Control"] = "no-store"
    return apply_memory_sync_batch(principal.workspace_id, batch)
