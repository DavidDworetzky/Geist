"""Local operator controls for the pinned history encoder and derived data."""

import logging
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict

from app.security.operator import OperatorCapability, OperatorPrincipal, require_operator_capability
from app.services.local_models import InsufficientStorageError
from app.services.recall_runtime import RecallConflictError, RecallRuntime


logger = logging.getLogger(__name__)
router = APIRouter()
_manage = require_operator_capability(OperatorCapability.SETTINGS_WRITE)


class RecallCommand(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    action: Literal["enable", "disable", "download", "cancel", "remove", "rebuild", "clear"]
    consent: bool = False


def _control(
    request: Request, response: Response, operator: OperatorPrincipal, action: str
) -> dict:
    if not operator.is_local_operator:
        raise HTTPException(403, "Only the local operator can manage semantic recall.")
    response.headers["Cache-Control"] = "no-store"
    try:
        runtime: RecallRuntime = request.app.state.recall
        return runtime.control(operator.workspace_id, action)
    except RecallConflictError as error:
        raise HTTPException(409, str(error)) from None
    except InsufficientStorageError:
        raise HTTPException(507, "Free disk space before downloading the encoder.") from None
    except Exception as error:
        logger.warning("Recall control %s failed (%s)", action, type(error).__name__)
        raise HTTPException(
            503, "Local recall controls are unavailable. Check storage and retry."
        ) from None


@router.get("")
def status(request: Request, response: Response, operator: OperatorPrincipal = Depends(_manage)):
    return _control(request, response, operator, "status")


@router.post("")
def update(
    command: RecallCommand,
    request: Request,
    response: Response,
    operator: OperatorPrincipal = Depends(_manage),
):
    if command.action == "download" and not command.consent:
        raise HTTPException(400, "Confirm the model download first.")
    return _control(request, response, operator, command.action)
