"""Review, approve and manage instruction-only workspace skills."""

from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Path, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import ValidationError

from app.schemas.user_skill import (
    SkillBundle,
    SkillCreate,
    SkillDetail,
    SkillDraft,
    SkillEdit,
    SkillExport,
    SkillId,
    SkillImport,
    SkillRollback,
    SkillSelection,
    SkillSourcePreview,
    SkillState,
    SkillSummary,
)
from app.security.crypto import DecryptionError
from app.security.operator import OperatorCapability, OperatorPrincipal, require_operator_capability
from app.services import user_skills
from app.services.plugin_loader import get_plugin_registry
from app.services.user_skill_sources import SourceUnavailableError


class _SkillRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            try:
                response = await handler(request)
                response.headers["Cache-Control"] = "no-store"
                return response
            except (RequestValidationError, ValidationError):
                # FastAPI's normal validation errors echo submitted text.
                raise HTTPException(
                    422, "Invalid skill request. Check the format and limits."
                ) from None
            except (user_skills.SkillUnavailableError, SourceUnavailableError) as error:
                raise HTTPException(404, str(error)) from None
            except user_skills.SkillConflictError as error:
                raise HTTPException(409, str(error)) from None
            except DecryptionError:
                raise HTTPException(409, "The skill library or chat history is locked.") from None
            except ValueError as error:
                raise HTTPException(422, str(error)) from None

        return handle


_read = require_operator_capability(OperatorCapability.WORKSPACE_READ)
_write = require_operator_capability(OperatorCapability.WORKSPACE_WRITE)
router = APIRouter(route_class=_SkillRoute, dependencies=[Depends(_read)])


@router.get("/")
def list_skills(operator: OperatorPrincipal = Depends(_read)) -> list[SkillSummary]:
    return get_plugin_registry().user_skills(operator.workspace_id)


@router.post("/draft")
def draft_skill(
    request: SkillSelection, operator: OperatorPrincipal = Depends(_read)
) -> SkillDraft:
    return user_skills.draft_skill(operator.workspace_id, request)


@router.post("/", status_code=201)
def create_skill(
    request: SkillCreate, operator: OperatorPrincipal = Depends(_write)
) -> SkillDetail:
    return user_skills.create_skill(operator.workspace_id, request)


@router.post("/import", status_code=201)
def import_skills(
    request: SkillImport, operator: OperatorPrincipal = Depends(_write)
) -> list[SkillSummary]:
    return user_skills.import_skills(operator.workspace_id, request)


@router.post("/export")
def export_skills(
    request: SkillExport, operator: OperatorPrincipal = Depends(_read)
) -> SkillBundle:
    return user_skills.export_skills(operator.workspace_id, request.skills)


@router.post("/preflight", status_code=204)
def preflight(request: SkillExport, operator: OperatorPrincipal = Depends(_read)) -> None:
    """Check the exact ordered pins before changing chats. Dispatch revalidates them."""
    get_plugin_registry().load_user_skills(operator.workspace_id, request.skills)


@router.get("/{skill_id}")
def get_skill(skill_id: SkillId, operator: OperatorPrincipal = Depends(_read)) -> SkillDetail:
    return user_skills.get_skill(operator.workspace_id, skill_id)


@router.get("/{skill_id}/revisions/{revision}/source")
def skill_source(
    skill_id: SkillId,
    revision: int = Path(gt=0, le=2**31 - 1),
    operator: OperatorPrincipal = Depends(_read),
) -> list[SkillSourcePreview]:
    return user_skills.skill_source(operator.workspace_id, skill_id, revision)


@router.put("/{skill_id}")
def edit_skill(
    skill_id: SkillId, request: SkillEdit, operator: OperatorPrincipal = Depends(_write)
) -> SkillDetail:
    return user_skills.revise_skill(operator.workspace_id, skill_id, request)


@router.post("/{skill_id}/rollback")
def rollback(
    skill_id: SkillId, request: SkillRollback, operator: OperatorPrincipal = Depends(_write)
) -> SkillDetail:
    return user_skills.revise_skill(operator.workspace_id, skill_id, request)


@router.patch("/{skill_id}")
def set_enabled(
    skill_id: SkillId, request: SkillState, operator: OperatorPrincipal = Depends(_write)
) -> SkillDetail:
    return user_skills.set_enabled(operator.workspace_id, skill_id, request.enabled)


@router.delete("/{skill_id}", status_code=204)
def delete_skill(skill_id: SkillId, operator: OperatorPrincipal = Depends(_write)) -> None:
    user_skills.delete_skill(operator.workspace_id, skill_id)
