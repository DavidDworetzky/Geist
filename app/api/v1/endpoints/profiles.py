"""Select a local agent without changing the authenticated operator or device."""

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.exc import IntegrityError

from app.models.database.agent_profile import available_profiles, create_profile, public_key
from app.models.database.database import SessionLocal
from app.models.database.geist_user import get_default_workspace, get_root_workspace
from app.security.operator import OperatorCapability, OperatorPrincipal, require_operator_capability


_read = require_operator_capability(OperatorCapability.WORKSPACE_READ)
_write = require_operator_capability(OperatorCapability.SETTINGS_WRITE)


def local_operator(response: Response, operator: OperatorPrincipal = Depends(_read)) -> None:
    response.headers["Cache-Control"] = "no-store"
    if not operator.is_local_operator:
        raise HTTPException(403, "Local operator required")


router = APIRouter(dependencies=[Depends(local_operator)])


class ProfileCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(min_length=1, max_length=64)


class Profile(BaseModel):
    key: str
    name: str


class ProfileList(BaseModel):
    active: str
    profiles: list[Profile]


@router.get("/")
def profiles() -> ProfileList:
    return ProfileList(
        active=public_key(get_default_workspace()),
        profiles=[
            Profile(key=public_key(p), name=p.display_name or "") for p in available_profiles()
        ],
    )


@router.post("/", status_code=201, dependencies=[Depends(_write)])
def add(request: ProfileCreate) -> Profile:
    try:
        with SessionLocal.begin() as db:
            owner = create_profile(db, get_root_workspace(), request.name)
            return Profile(key=public_key(owner), name=owner.display_name or "")
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    except IntegrityError:
        raise HTTPException(409, "That profile name is already in use.") from None
