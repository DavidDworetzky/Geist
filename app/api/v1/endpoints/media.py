"""Media files stay on the authenticated Geist origin, including range requests."""

import errno
from collections.abc import Callable, Coroutine
from typing import Any, Literal

from fastapi import APIRouter, Depends, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.routing import APIRoute
from pydantic import Field
from sqlalchemy.orm import Session, defer
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.formparsers import MultiPartException
from starlette.requests import Request as HTTPRequest
from starlette.types import Message

from app.models.database.database import SessionLocal
from app.models.database.media import MediaJob
from app.security.operator import OperatorCapability, OperatorPrincipal, require_operator_capability
from app.services import media, video_loras
from app.services import media_runtime as native


_require_workspace_read = require_operator_capability(OperatorCapability.WORKSPACE_READ)
_require_workspace_write = require_operator_capability(OperatorCapability.WORKSPACE_WRITE)
_require_settings_write = require_operator_capability(OperatorCapability.SETTINGS_WRITE)
router = APIRouter(dependencies=[Depends(_require_workspace_read)])

_FORMAT_FILENAMES: dict[str, str] = {
    "jpg": "poster.jpg",
    "png": "image.png",
    "mp4": "video.mp4",
    "webm": "video.webm",
}


class MediaGenerationRequest(native.Options):
    model: Literal["flux-klein-4b", "wan-1.3b"]
    request_id: str = Field(min_length=8, max_length=100)
    chat_id: int | None = Field(default=None, ge=1)


@router.get("/models")
def list_media_models():
    return media.catalog()


def local_manager(
    model: str, operator: OperatorPrincipal = Depends(_require_settings_write)
) -> OperatorPrincipal:
    if not operator.is_local_operator:
        raise HTTPException(403, "Only the local operator can manage LoRAs")
    if model != video_loras.MODEL:
        raise HTTPException(404, "Unknown video model")
    return operator


@router.get("/loras/{model}")
def loras(model: str, operator: OperatorPrincipal = Depends(local_manager)):
    try:
        return video_loras.library(operator.workspace_id, model)
    except video_loras.LibraryUnavailableError as exc:
        raise HTTPException(503, str(exc)) from exc


def _storage_error(exc: OSError) -> HTTPException:
    if exc.errno in {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)} or getattr(
        exc, "winerror", None
    ) in {39, 112}:
        return HTTPException(
            507, "Cannot update the LoRA library. Check available disk space or quota."
        )
    if (
        isinstance(exc, PermissionError)
        or exc.errno in {errno.EACCES, errno.EPERM, errno.EBUSY, errno.EROFS}
        or getattr(exc, "winerror", None) in {32, 33}
    ):
        return HTTPException(
            409,
            "Cannot update the LoRA library. Check library permissions and close any open file before retrying.",
        )
    return HTTPException(500, "Cannot update the LoRA library. Check local storage.")


class _AdapterUploadRoute(APIRoute):
    """Bound multipart spooling before FastAPI constructs the UploadFile."""

    def get_route_handler(self) -> Callable[[HTTPRequest], Coroutine[Any, Any, Response]]:
        handle = super().get_route_handler()

        async def upload(request: HTTPRequest) -> Response:
            # Leave room for the file and name headers. The file itself is
            # checked independently, including for clients without a length.
            if (
                request.headers.get("content-type", "").partition(";")[0].strip().lower()
                != "multipart/form-data"
            ):
                raise HTTPException(415, "Choose a multipart LoRA upload")
            limit = video_loras.MAX_FILE + 64 * 1024
            try:
                length = int(request.headers.get("content-length", "0"))
            except ValueError as exc:
                raise HTTPException(400, "Invalid upload length") from exc
            if length < 0:
                raise HTTPException(400, "Invalid upload length")
            if length > limit:
                raise HTTPException(413, "LoRA upload exceeds the size limit")
            received = 0

            async def receive() -> Message:
                nonlocal received
                message = await request.receive()
                received += len(message.get("body", b""))
                if received > limit:
                    # Starlette closes any partially spooled files on this exception.
                    raise MultiPartException("LoRA upload exceeds the size limit")
                return message

            try:
                return await handle(HTTPRequest(request.scope, receive))
            except StarletteHTTPException as exc:
                if received > limit:
                    raise HTTPException(413, "LoRA upload exceeds the size limit") from exc
                raise

        return upload


def import_adapter(
    model: str,
    file: UploadFile,
    name: str = Form(...),
    operator: OperatorPrincipal = Depends(local_manager),
):
    if not (file.filename or "").lower().endswith(".safetensors"):
        raise HTTPException(422, "Choose a .safetensors file")
    if file.size is not None and file.size > video_loras.MAX_FILE:
        raise HTTPException(413, "LoRA exceeds 2 GiB")
    try:
        return video_loras.import_file(operator.workspace_id, model, name, file.file)
    except video_loras.LibraryUnavailableError as exc:
        raise HTTPException(503, str(exc)) from exc
    except video_loras.AdapterTooLargeError as exc:
        raise HTTPException(413, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except OSError as exc:
        raise _storage_error(exc) from exc


router.add_api_route(
    "/loras/{model}",
    import_adapter,
    methods=["POST"],
    status_code=201,
    route_class_override=_AdapterUploadRoute,
)


@router.put("/loras/{model}")
def save_stack(
    model: str, stack: video_loras.Stack, operator: OperatorPrincipal = Depends(local_manager)
):
    try:
        return video_loras.set_defaults(operator.workspace_id, model, stack)
    except video_loras.LibraryUnavailableError as exc:
        raise HTTPException(503, str(exc)) from exc
    except OSError as exc:
        raise _storage_error(exc) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.delete("/loras/{model}/{identifier}")
def delete_adapter(
    model: str, identifier: str, operator: OperatorPrincipal = Depends(local_manager)
):
    try:
        return media.remove_lora(operator.workspace_id, model, identifier)
    except video_loras.LibraryUnavailableError as exc:
        raise HTTPException(503, str(exc)) from exc
    except OSError as exc:
        raise _storage_error(exc) from exc
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post("/models/{model}/{action}", status_code=202)
def manage_media_model(
    model: str,
    action: Literal["install", "cancel", "remove"],
    operator: OperatorPrincipal = Depends(_require_settings_write),
):
    if not operator.is_local_operator:
        raise HTTPException(403, "Only the local operator can manage media models")
    if model not in native.MODELS:
        raise HTTPException(404, "Unknown model")
    try:
        {"install": media.install, "cancel": media.cancel_install, "remove": media.remove}[action](
            model
        )
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return media.catalog()


@router.post("/jobs", status_code=202)
def create_media_job(
    body: MediaGenerationRequest,
    operator: OperatorPrincipal = Depends(_require_workspace_write),
):
    if body.loras and not operator.is_local_operator:
        raise HTTPException(403, "Only the local operator can select LoRAs")
    try:
        return media.submit(
            operator.workspace_id,
            "direct:" + body.request_id,
            body.model,
            native.Options.model_validate(
                body.model_dump(include=set(native.Options.model_fields))
            ),
            body.chat_id,
            local_operator=operator.is_local_operator,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/jobs")
def list_media_jobs(
    kind: Literal["image", "video"] | None = None,
    offset: int = Query(0, ge=0),
    operator: OperatorPrincipal = Depends(_require_workspace_read),
):
    with SessionLocal() as db:
        query = db.query(MediaJob).filter_by(user_id=operator.workspace_id)
        if kind:
            query = query.filter(
                MediaJob.model.in_(
                    [model_id for model_id, info in native.MODELS.items() if info[0] == kind]
                )
            )
        rows = query.order_by(MediaJob.created.desc(), MediaJob.id).offset(offset).limit(24)
        return [
            media.public(row, detail=True, local=operator.is_local_operator) for row in rows
        ]


def _get_owned_media_job(
    db: Session,
    operator: OperatorPrincipal,
    job_id: str,
    *,
    include_recipe: bool = False,
) -> MediaJob:
    query = db.query(MediaJob)
    if not include_recipe:
        query = query.options(defer(MediaJob.recipe))
    row = query.filter_by(user_id=operator.workspace_id, id=job_id).first()
    if not row:
        raise HTTPException(404, "Media not found")
    return row


@router.get("/jobs/{job_id}")
def get_media_job(job_id: str, operator: OperatorPrincipal = Depends(_require_workspace_read)):
    with SessionLocal() as db:
        return media.public(
            _get_owned_media_job(db, operator, job_id, include_recipe=True),
            detail=True,
            local=operator.is_local_operator,
        )


@router.post("/jobs/{job_id}/cancel")
def cancel_media_job(job_id: str, operator: OperatorPrincipal = Depends(_require_workspace_write)):
    try:
        media.cancel(operator.workspace_id, job_id)
    except KeyError as exc:
        raise HTTPException(404, "Media not found") from exc
    return get_media_job(job_id, operator)


@router.get("/jobs/{job_id}/file/{format}")
def get_media_job_file(
    job_id: str,
    format: Literal["jpg", "png", "mp4", "webm"],
    download: bool = False,
    operator: OperatorPrincipal = Depends(_require_workspace_read),
):
    with SessionLocal() as db:
        row = _get_owned_media_job(db, operator, job_id)
        if row.status != "succeeded":
            raise HTTPException(404, "Media unavailable")
        path = media.output(job_id) / _FORMAT_FILENAMES[format]
        if not path.is_file() or path.is_symlink() or path.parent.is_symlink():
            raise HTTPException(404, "Rendition unavailable")
        return FileResponse(
            path,
            filename=f"geist-{job_id}.{format}" if download else None,
            headers={
                "Cache-Control": "private, no-store",
                "X-Content-Type-Options": "nosniff",
                "Cross-Origin-Resource-Policy": "same-origin",
            },
        )


@router.delete("/jobs/{job_id}", status_code=204)
def delete_media_job(job_id: str, operator: OperatorPrincipal = Depends(_require_workspace_write)):
    try:
        media.delete_job(operator.workspace_id, job_id)
    except KeyError as exc:
        raise HTTPException(404, "Media not found") from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(409, "Close playback and retry deletion") from exc
