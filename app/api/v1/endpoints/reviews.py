"""Delegate a bounded review of excerpts from one saved chat."""

import json

from fastapi import APIRouter, Depends, HTTPException, Path, Request, Response
from fastapi.responses import StreamingResponse

from app.schemas.review import ReviewOptions, ReviewRequest
from app.security.operator import OperatorCapability, OperatorPrincipal, require_operator_capability
from app.services.chat_orchestrator import RunAlreadyActiveError
from app.services.independent_review import Review, review_options


def _local(
    operator: OperatorPrincipal = Depends(
        require_operator_capability(OperatorCapability.WORKSPACE_READ)
    ),
) -> OperatorPrincipal:
    if not operator.is_local_operator:
        raise HTTPException(403, "Local operator required.")
    return operator


router = APIRouter()


@router.get("/{chat_id}")
def options(
    request: Request,
    response: Response,
    chat_id: int = Path(gt=0),
    operator: OperatorPrincipal = Depends(_local),
) -> ReviewOptions:
    response.headers["Cache-Control"] = "no-store"
    return review_options(request.app.state.reviewer, operator.workspace_id, chat_id)


@router.post(
    "/{chat_id}",
    dependencies=[
        Depends(require_operator_capability(OperatorCapability.TOOLS_EXECUTE)),
        Depends(require_operator_capability(OperatorCapability.WORKSPACE_WRITE)),
    ],
)
def run(
    request: Request,
    selection: ReviewRequest,
    chat_id: int = Path(gt=0),
    operator: OperatorPrincipal = Depends(_local),
) -> StreamingResponse:
    review = Review.prepare(
        request.app.state.reviewer,
        operator.workspace_id,
        chat_id,
        selection,
        request.app.state.review_backend,
    )
    try:
        events = review.start()
    except RunAlreadyActiveError:
        raise HTTPException(409, "Finish or cancel the active run first.") from None

    async def stream():
        try:
            async for event in events:
                yield json.dumps(event, ensure_ascii=False) + "\n"
        finally:
            await events.aclose()

    return StreamingResponse(
        stream(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"}
    )
