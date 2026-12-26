"""Explicit page previews and read-only monitor history."""

from datetime import UTC

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy.orm import undefer

from app.api.utils import get_current_workspace
from app.models.database.agent_routine import AgentRoutine, AgentRoutineRun
from app.models.database.database import SessionLocal
from app.models.database.geist_user import WorkspaceModel
from app.models.database.page_monitor import PageVersion, routine_output
from app.schemas.public_pages import PageHistoryEntry, PagePreview, PageReadRequest
from app.security.operator import OperatorCapability, require_operator_capability
from app.services.privacy_policy import PrivacyPolicyError
from app.services.public_pages import PageReadError, read_public_page


router = APIRouter()


@router.post(
    "/read",
    response_model=PagePreview,
    dependencies=[Depends(require_operator_capability(OperatorCapability.TOOLS_EXECUTE))],
)
def preview_page(
    params: PageReadRequest,
    response: Response,
    workspace: WorkspaceModel = Depends(get_current_workspace),
) -> PagePreview:
    if not params.approved:
        raise HTTPException(status_code=403, detail="Approve this one-time page read.")
    response.headers["Cache-Control"] = "no-store"
    try:
        return PagePreview.model_validate(read_public_page(params.url, workspace.workspace_id))
    except PrivacyPolicyError as error:
        raise HTTPException(status_code=403, detail=str(error)) from None
    except PageReadError as error:
        raise HTTPException(status_code=422, detail=str(error)) from None


@router.get(
    "/{routine_id}/history",
    dependencies=[Depends(require_operator_capability(OperatorCapability.WORKSPACE_READ))],
)
def page_history(
    routine_id: int,
    response: Response,
    limit: int = Query(default=5, ge=1, le=20),
    before: int | None = Query(default=None, ge=1),
    workspace: WorkspaceModel = Depends(get_current_workspace),
) -> list[PageHistoryEntry]:
    response.headers["Cache-Control"] = "no-store"
    owner = workspace.workspace_id
    with SessionLocal() as session:
        routine = (
            session.query(AgentRoutine.routine_id)
            .filter_by(user_id=owner, routine_id=routine_id, approval_status="approved")
            .first()
        )
        if routine is None:
            raise HTTPException(status_code=404, detail="Routine not found")
        rows = (
            session.query(PageVersion, AgentRoutineRun)
            .join(AgentRoutineRun, AgentRoutineRun.run_id == PageVersion.run_id)
            .options(undefer(PageVersion.page_text))
            .filter(
                PageVersion.user_id == owner,
                PageVersion.routine_id == routine_id,
                AgentRoutineRun.user_id == owner,
                AgentRoutineRun.routine_id == routine_id,
                AgentRoutineRun.status == "succeeded",
            )
        )
        if before is not None:
            rows = rows.filter(PageVersion.run_id < before)
        history = []
        for version, run in rows.order_by(PageVersion.run_id.desc()).limit(limit):
            summary = routine_output(session, run) if not version.is_baseline else None
            history.append(
                PageHistoryEntry(
                    source_url=version.source_url,
                    retrieved_at=version.retrieved_at.replace(tzinfo=UTC),
                    byte_count=version.byte_count,
                    digest=version.digest,
                    text=version.text,
                    run_id=version.run_id,
                    is_baseline=version.is_baseline,
                    is_refresh=run.page_status == "refreshed",
                    summary=summary,
                    chat_id=run.chat_id if summary else None,
                )
            )
        return history
