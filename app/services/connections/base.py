"""Shared failure modes and secret storage. Never persist provider secrets in application data."""

import logging
from contextlib import contextmanager
from secrets import token_hex

from sqlalchemy.orm import Session

from app.models.database.geist_user import GeistUser
from app.models.database.user_settings import UserSettings
from app.services import provider_credentials


class ConnectionRequestError(Exception):
    """A user-safe failure. Never include provider responses or secret values."""

    def __init__(self, detail: str, status: int = 409) -> None:
        super().__init__(detail)
        self.status = status


def messaging_allowed(db: Session, owner: int) -> bool:
    # No settings row is the normal state of a new standard workspace. On a
    # database failure propagate the error instead of defaulting to standard.
    if db.get(GeistUser, owner) is None:
        return False
    return all(
        mode == "standard"
        for (mode,) in db.query(UserSettings.privacy_mode).filter_by(user_id=owner)
    )


def require_messaging(db: Session, owner: int) -> None:
    if not messaging_allowed(db, owner):
        raise ConnectionRequestError("Messaging requires Standard privacy mode.", 403)


def read_secret(reference: str) -> str:
    try:
        value = provider_credentials.get_credential_backend().get_secret(reference)
    except Exception:
        value = None
    if not value:
        raise ConnectionRequestError("Unlock the credential store or reconnect.", 503)
    return value


def forget_secret(reference: str) -> None:
    try:
        provider_credentials.get_credential_backend().delete_secret(reference)
    except Exception:
        raise ConnectionRequestError(
            "Connection revoked. The credential store could not remove the saved secret.", 503
        ) from None


@contextmanager
def new_secret(value: str):
    reference = token_hex(16)
    try:
        provider_credentials.get_credential_backend().set_secret(reference, value)
    except Exception:
        raise ConnectionRequestError("The credential store is unavailable.", 503) from None
    try:
        yield reference
    except Exception:
        try:
            forget_secret(reference)
        except ConnectionRequestError:
            logging.getLogger(__name__).warning("Unused connection secret could not be removed.")
        raise
