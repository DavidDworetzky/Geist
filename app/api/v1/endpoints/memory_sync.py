from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response, status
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
    export_memory_sync_snapshot_with_etag,
)


_BROWSER_ORIGIN_HEADERS = ("origin", "referer", "sec-fetch-site")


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
) -> Callable[[Request, OperatorPrincipal], OperatorPrincipal]:
    def dependency(
        request: Request,
        principal: OperatorPrincipal = Depends(get_operator_principal),
    ) -> OperatorPrincipal:
        if (
            not principal.is_local_operator
            or not principal.is_loopback
            or principal.controller_node_id is not None
            or not principal.has_capability(capability)
            or any(header in request.headers for header in _BROWSER_ORIGIN_HEADERS)
        ):
            raise HTTPException(403, "Local workspace operator required")
        return principal

    return dependency


@router.get("/snapshot", response_model=MemorySyncSnapshotResponse)
def snapshot(
    response: Response,
    if_none_match: str | None = Header(default=None, alias="If-None-Match"),
    principal: OperatorPrincipal = Depends(_local_operator(OperatorCapability.WORKSPACE_READ)),
) -> MemorySyncSnapshotResponse | Response:
    result, etag = export_memory_sync_snapshot_with_etag(
        principal.workspace_id, if_none_match=if_none_match
    )
    if result is None:
        return Response(
            status_code=status.HTTP_304_NOT_MODIFIED,
            headers={"Cache-Control": "no-store", "ETag": etag},
        )
    response.headers["Cache-Control"] = "no-store"
    response.headers["ETag"] = etag
    return result


@router.post("/apply")
def apply(
    batch: MemorySyncApplyRequest,
    response: Response,
    principal: OperatorPrincipal = Depends(_local_operator(OperatorCapability.WORKSPACE_WRITE)),
) -> MemorySyncApplyResponse:
    response.headers["Cache-Control"] = "no-store"
    return apply_memory_sync_batch(principal.workspace_id, batch)
