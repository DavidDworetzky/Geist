"""Database model for non-secret provider API credential metadata.

Raw API keys are NEVER stored in SQLite; only opaque credential references,
display hints (last 4 characters), and backend metadata live here.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass

from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, UniqueConstraint

from app.models.database.database import Base, SessionLocal


class ProviderCredential(Base):
    """Non-secret metadata pointing to a provider API key in OS Keychain or vault."""

    __tablename__ = "provider_credential"

    credential_id = Column(Integer, primary_key=True, autoincrement=True)
    workspace_id = Column(Integer, ForeignKey("geist_user.user_id"), nullable=False, index=True)
    provider_id = Column(String(64), nullable=False, index=True)
    credential_ref = Column(String(64), nullable=False, unique=True)
    key_hint = Column(String(16), nullable=True)
    storage_backend = Column(String(32), nullable=False)
    created_at = Column(DateTime, nullable=False, default=datetime.datetime.utcnow)
    updated_at = Column(
        DateTime,
        nullable=False,
        default=datetime.datetime.utcnow,
        onupdate=datetime.datetime.utcnow,
    )

    __table_args__ = (
        UniqueConstraint(
            "workspace_id",
            "provider_id",
            name="uq_provider_credential_workspace_provider",
        ),
    )


@dataclass(frozen=True)
class ProviderCredentialMetadata:
    """Detached metadata record for a stored provider credential."""

    credential_id: int
    workspace_id: int
    provider_id: str
    credential_ref: str
    key_hint: str | None
    storage_backend: str
    created_at: datetime.datetime
    updated_at: datetime.datetime


def _to_metadata(row: ProviderCredential) -> ProviderCredentialMetadata:
    return ProviderCredentialMetadata(
        credential_id=int(row.credential_id),
        workspace_id=int(row.workspace_id),
        provider_id=str(row.provider_id),
        credential_ref=str(row.credential_ref),
        key_hint=str(row.key_hint) if row.key_hint is not None else None,
        storage_backend=str(row.storage_backend),
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def get_provider_credential(
    workspace_id: int,
    provider_id: str,
) -> ProviderCredentialMetadata | None:
    """Fetch credential metadata for a workspace and provider ID."""
    with SessionLocal() as session:
        row = (
            session.query(ProviderCredential)
            .filter_by(workspace_id=workspace_id, provider_id=provider_id)
            .first()
        )
        return _to_metadata(row) if row is not None else None


def list_provider_credentials(workspace_id: int) -> list[ProviderCredentialMetadata]:
    """List all stored credential metadata rows for a workspace."""
    with SessionLocal() as session:
        rows = (
            session.query(ProviderCredential)
            .filter_by(workspace_id=workspace_id)
            .order_by(ProviderCredential.provider_id.asc())
            .all()
        )
        return [_to_metadata(row) for row in rows]


def upsert_provider_credential(
    *,
    workspace_id: int,
    provider_id: str,
    credential_ref: str,
    key_hint: str | None,
    storage_backend: str,
) -> ProviderCredentialMetadata:
    """Insert or update non-secret credential metadata for a workspace provider."""
    now = datetime.datetime.utcnow()
    with SessionLocal() as session:
        row = (
            session.query(ProviderCredential)
            .filter_by(workspace_id=workspace_id, provider_id=provider_id)
            .first()
        )
        if row is None:
            row = ProviderCredential(
                workspace_id=workspace_id,
                provider_id=provider_id,
                credential_ref=credential_ref,
                key_hint=key_hint,
                storage_backend=storage_backend,
                created_at=now,
                updated_at=now,
            )
            session.add(row)
        else:
            row.credential_ref = credential_ref
            row.key_hint = key_hint
            row.storage_backend = storage_backend
            row.updated_at = now
        session.commit()
        session.refresh(row)
        return _to_metadata(row)


def delete_provider_credential(workspace_id: int, provider_id: str) -> str | None:
    """Delete metadata for a provider credential and return its previous reference."""
    with SessionLocal() as session:
        row = (
            session.query(ProviderCredential)
            .filter_by(workspace_id=workspace_id, provider_id=provider_id)
            .first()
        )
        if row is None:
            return None
        previous_ref = str(row.credential_ref)
        session.delete(row)
        session.commit()
        return previous_ref
