"""Local child profiles use existing ownership keys without granting another login."""

import hashlib
import re
import unicodedata
from uuid import uuid4

from sqlalchemy import Column, ForeignKey, Integer, String, UniqueConstraint, select
from sqlalchemy.orm import Session

from app.models.database.database import Base, SessionLocal
from app.models.database.encrypted_types import EncryptedText
from app.models.database.geist_user import (
    DEFAULT_WORKSPACE_KEY,
    GeistUser,
    WorkspaceModel,
    get_root_workspace,
)


PREFIX = "profile:"
PERSONAL = "Personal"
PROFILE_KEY = re.compile("[a-f0-9]{32}")
MAX_PROFILES = 32


class AgentProfile(Base):
    __tablename__ = "agent_profile"
    __table_args__ = (UniqueConstraint("parent_id", "name_key", name="uq_agent_profile_name"),)

    profile_key = Column(String(32), primary_key=True)
    parent_id = Column(Integer, ForeignKey("geist_user.user_id"), nullable=False)
    owner_id = Column(Integer, ForeignKey("geist_user.user_id"), nullable=False, unique=True)
    name = Column(EncryptedText(aad="agent_profile.name"), nullable=False)
    name_key = Column(String(64), nullable=False)


def public_key(owner: WorkspaceModel) -> str:
    if owner.workspace_key == DEFAULT_WORKSPACE_KEY:
        return DEFAULT_WORKSPACE_KEY
    key = owner.workspace_key.removeprefix(PREFIX)
    if not owner.workspace_key.startswith(PREFIX) or not PROFILE_KEY.fullmatch(key):
        raise ValueError("Unknown agent profile")
    return key


def _owner(row: AgentProfile) -> WorkspaceModel:
    return WorkspaceModel(int(row.owner_id), PREFIX + row.profile_key, row.name)


def _profiles(root: WorkspaceModel):
    return (
        select(AgentProfile)
        .join(GeistUser, GeistUser.user_id == AgentProfile.owner_id)
        .where(
            AgentProfile.parent_id == root.workspace_id,
            GeistUser.workspace_key == PREFIX + AgentProfile.profile_key,
        )
    )


def profile_keys() -> dict[int, str]:
    """Trusted host routing must not read or expose private profile names."""
    root = get_root_workspace()
    with SessionLocal() as db:
        rows = db.execute(
            _profiles(root).with_only_columns(AgentProfile.owner_id, AgentProfile.profile_key)
        )
        return {
            root.workspace_id: DEFAULT_WORKSPACE_KEY,
            **{int(owner): key for owner, key in rows},
        }


def available_profiles() -> list[WorkspaceModel]:
    root = get_root_workspace()
    with SessionLocal() as db:
        rows = db.scalars(_profiles(root).order_by(AgentProfile.owner_id))
        return [
            WorkspaceModel(root.workspace_id, DEFAULT_WORKSPACE_KEY, PERSONAL),
            *map(_owner, rows),
        ]


def selected_profile(root: WorkspaceModel, key: str) -> WorkspaceModel:
    if root.workspace_key != DEFAULT_WORKSPACE_KEY:
        raise ValueError("Profile selection requires the operator workspace")
    if key == DEFAULT_WORKSPACE_KEY:
        return root
    if PROFILE_KEY.fullmatch(key):
        with SessionLocal() as db:
            row = db.scalar(_profiles(root).where(AgentProfile.profile_key == key))
            if row is not None:
                return _owner(row)
    raise ValueError("Unknown agent profile")


def owner_workspace(owner_id: int) -> WorkspaceModel:
    root = get_root_workspace()
    if owner_id == root.workspace_id:
        return root
    with SessionLocal() as db:
        row = db.scalar(_profiles(root).where(AgentProfile.owner_id == owner_id))
        if row is not None:
            return _owner(row)
    raise ValueError("Unknown agent profile")


def create_profile(db: Session, root: WorkspaceModel, name: str) -> WorkspaceModel:
    """Create within the caller's transaction, including for all-or-nothing restores."""
    if root.workspace_key != DEFAULT_WORKSPACE_KEY:
        raise ValueError("Profiles belong to the operator workspace")
    name = unicodedata.normalize("NFKC", name).strip()
    if (
        not 1 <= len(name) <= 64
        or name.casefold() == PERSONAL.casefold()
        or any(unicodedata.category(c).startswith("C") for c in name)
    ):
        raise ValueError("Choose a different profile name of 1 to 64 visible characters.")
    if db.query(AgentProfile).filter_by(parent_id=root.workspace_id).count() >= MAX_PROFILES - 1:
        raise ValueError("The local profile limit has been reached.")
    key = uuid4().hex
    owner = GeistUser(workspace_key=PREFIX + key)
    db.add(owner)
    db.flush()
    profile = AgentProfile(
        owner_id=owner.user_id,
        profile_key=key,
        parent_id=root.workspace_id,
        name=name,
        name_key=hashlib.sha256(name.casefold().encode()).hexdigest(),
    )
    db.add(profile)
    db.flush()
    return _owner(profile)
