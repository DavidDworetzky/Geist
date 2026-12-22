"""Media files stay on the authenticated Geist origin, including range requests."""

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import Field
from sqlalchemy.orm import Session, defer

from app.models.database.database import SessionLocal
from app.models.database.media import MediaJob
from app.security.operator import OperatorCapability, OperatorPrincipal, require_operator_capability
from app.services import media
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
    try:
        return media.submit(
            operator.workspace_id,
            "direct:" + body.request_id,
            body.model,
            native.Options.model_validate(
                body.model_dump(include=set(native.Options.model_fields))
            ),
            body.chat_id,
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
        return [media.public(row, detail=True) for row in rows]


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
    except (ValueError, OSError) as exc:
        raise HTTPException(409, str(exc)) from exc
