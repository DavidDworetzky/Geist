from __future__ import annotations

import ipaddress
import os
import secrets
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path

from fastapi import Depends, HTTPException, status
from starlette.requests import HTTPConnection

from app.models.database.geist_user import get_default_workspace


OPERATOR_TOKEN_ENVIRONMENT_VARIABLE = "GEIST_OPERATOR_TOKEN"  # nosec B105
OPERATOR_TOKEN_FILE_ENVIRONMENT_VARIABLE = "GEIST_OPERATOR_TOKEN_FILE"  # nosec B105
OPERATOR_AUTHENTICATION_SCHEME = "GeistOperator"
MINIMUM_OPERATOR_TOKEN_LENGTH = 32


class OperatorCapability(str, Enum):
    WORKSPACE_READ = "workspace.read"
    WORKSPACE_WRITE = "workspace.write"
    SETTINGS_WRITE = "settings.write"
    TOOLS_MANAGE = "tools.manage"
    TOOLS_EXECUTE = "tools.execute"


ALL_OPERATOR_CAPABILITIES = frozenset(OperatorCapability)


@dataclass(frozen=True)
class OperatorPrincipal:
    subject: str
    authentication_method: str
    workspace_id: int
    is_loopback: bool
    capabilities: frozenset[OperatorCapability]
    controller_node_id: str | None = None
    target_node_id: str | None = None
    audience: str | None = None
    expires_at: datetime | None = None
    credential_id: str | None = None
    scoped_chat_id: int | None = None
    actor_sub: str | None = None
    actor_name: str | None = None
    chat_role: str | None = None

    def has_capability(self, capability: OperatorCapability) -> bool:
        return capability in self.capabilities

    @property
    def is_local_operator(self) -> bool:
        return not self.is_chat_scoped and (
            self.is_loopback or self.authentication_method == "local-token-file"
        )

    @property
    def is_chat_scoped(self) -> bool:
        return self.scoped_chat_id is not None

    @property
    def is_chat_owner(self) -> bool:
        return not self.is_chat_scoped

    def can_access_chat(self, chat_session_id: int) -> bool:
        if self.scoped_chat_id is None:
            return True
        return int(self.scoped_chat_id) == int(chat_session_id)

    def author_metadata(self) -> dict[str, str]:
        return {
            "sub": self.actor_sub or self.subject,
            "display_name": self.actor_name or ("Host" if self.is_chat_owner else self.subject),
            "role": self.chat_role or ("owner" if self.is_chat_owner else "collaborator"),
        }


@dataclass(frozen=True)
class OperatorAuthentication:
    """Authenticator output before it is bound to the local workspace."""

    subject: str
    authentication_method: str
    capabilities: frozenset[OperatorCapability]
    controller_node_id: str | None = None
    target_node_id: str | None = None
    audience: str | None = None
    expires_at: datetime | None = None
    credential_id: str | None = None
    scoped_chat_id: int | None = None
    actor_sub: str | None = None
    actor_name: str | None = None
    chat_role: str | None = None


class OperatorAuthenticator(ABC):
    """Pluggable request authentication boundary for local and remote clients."""

    @abstractmethod
    def authenticate(
        self, connection: HTTPConnection, *, is_loopback: bool
    ) -> OperatorAuthentication | None:
        """Return an authentication result or None when this method is not configured."""


class ConfiguredTokenAuthenticator(OperatorAuthenticator):
    """Authenticate wrapper launch tokens and server-only local token files."""

    def authenticate(
        self, connection: HTTPConnection, *, is_loopback: bool
    ) -> OperatorAuthentication | None:
        del is_loopback
        configured_token, token_source = _configured_operator_token()
        if configured_token is None:
            return None
        if (
            len(configured_token) < MINIMUM_OPERATOR_TOKEN_LENGTH
            or configured_token.strip() != configured_token
            or any(character.isspace() for character in configured_token)
        ):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Geist operator authentication is misconfigured",
            )
        supplied_token = _operator_token_from_request(connection)
        if supplied_token is None or not secrets.compare_digest(supplied_token, configured_token):
            raise _not_authenticated()
        return OperatorAuthentication(
            subject=(
                "pitchblend-managed"
                if token_source == "wrapper-token"  # nosec B105
                else "local-managed"
            ),
            authentication_method=token_source,
            capabilities=ALL_OPERATOR_CAPABILITIES,
        )


class LoopbackAuthenticator(OperatorAuthenticator):
    """Authorize standalone requests only when the peer is loopback."""

    def authenticate(
        self, connection: HTTPConnection, *, is_loopback: bool
    ) -> OperatorAuthentication | None:
        del connection
        if not is_loopback:
            return None
        return OperatorAuthentication(
            subject="local-standalone",
            authentication_method="loopback",
            capabilities=ALL_OPERATOR_CAPABILITIES,
        )


COLLABORATOR_CHAT_CAPABILITIES = frozenset(
    {
        OperatorCapability.WORKSPACE_READ,
        OperatorCapability.WORKSPACE_WRITE,
    }
)


class CollaboratorShareTokenAuthenticator(OperatorAuthenticator):
    """Authenticate Pitchblend-bound, single-chat collaborator share tokens."""

    def authenticate(
        self, connection: HTTPConnection, *, is_loopback: bool
    ) -> OperatorAuthentication | None:
        del is_loopback
        token = _share_token_from_request(connection)
        if token is None:
            return None

        from app.services.chat_collaboration import (
            get_active_participant,
            verify_chat_share_token,
        )

        verified = verify_chat_share_token(token)
        if verified is None:
            raise _not_authenticated()

        participant = get_active_participant(
            verified.chat_session_id,
            pitchblend_sub=verified.pitchblend_sub,
        )
        if participant is None or participant.participant_id != verified.participant_id:
            raise _not_authenticated()

        if participant.added_at:
            try:
                added_at = datetime.fromisoformat(participant.added_at)
            except ValueError:
                raise _not_authenticated() from None
            if added_at.tzinfo is None:
                added_at = added_at.replace(tzinfo=UTC)
            if verified.issued_at < added_at:
                raise _not_authenticated()

        return OperatorAuthentication(
            subject=f"pitchblend:{participant.pitchblend_sub}",
            authentication_method="chat-share-token",
            capabilities=COLLABORATOR_CHAT_CAPABILITIES,
            expires_at=verified.expires_at,
            credential_id=f"participant:{participant.participant_id}",
            scoped_chat_id=participant.chat_session_id,
            actor_sub=participant.pitchblend_sub,
            actor_name=participant.display_name,
            chat_role=participant.role,
        )


DEFAULT_OPERATOR_AUTHENTICATORS: tuple[OperatorAuthenticator, ...] = (
    CollaboratorShareTokenAuthenticator(),
    ConfiguredTokenAuthenticator(),
    LoopbackAuthenticator(),
)


def authenticate_operator(
    connection: HTTPConnection,
    authenticators: Sequence[OperatorAuthenticator] = DEFAULT_OPERATOR_AUTHENTICATORS,
) -> OperatorPrincipal:
    """Authenticate a connection and bind it to this node's singleton workspace."""
    cached_principal = getattr(connection.state, "operator_principal", None)
    if isinstance(cached_principal, OperatorPrincipal):
        return cached_principal

    client_host = connection.client.host if connection.client else None
    is_loopback = bool(client_host and _is_loopback_address(client_host))
    authentication = next(
        (
            result
            for authenticator in authenticators
            if (result := authenticator.authenticate(connection, is_loopback=is_loopback))
            is not None
        ),
        None,
    )
    if authentication is None:
        raise _not_authenticated()

    workspace = get_default_workspace()
    principal = OperatorPrincipal(
        subject=authentication.subject,
        authentication_method=authentication.authentication_method,
        workspace_id=workspace.workspace_id,
        is_loopback=is_loopback,
        capabilities=authentication.capabilities,
        controller_node_id=authentication.controller_node_id,
        target_node_id=authentication.target_node_id,
        audience=authentication.audience,
        expires_at=authentication.expires_at,
        credential_id=authentication.credential_id,
        scoped_chat_id=authentication.scoped_chat_id,
        actor_sub=authentication.actor_sub,
        actor_name=authentication.actor_name,
        chat_role=authentication.chat_role,
    )
    connection.state.operator_principal = principal
    return principal


def get_operator_principal(connection: HTTPConnection) -> OperatorPrincipal:
    """FastAPI dependency for the authenticated local-server request principal."""
    return authenticate_operator(connection)


def require_workspace_operator(
    principal: OperatorPrincipal = Depends(get_operator_principal),
) -> OperatorPrincipal:
    """Require a non-chat-scoped workspace owner principal."""
    if principal.is_chat_scoped:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Workspace owner access is required",
        )
    return principal


def require_chat_access(
    chat_session_id: int,
    principal: OperatorPrincipal,
) -> OperatorPrincipal:
    """Verify the principal is allowed to access the specified chat session."""
    if not principal.can_access_chat(chat_session_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized for this chat session",
        )
    return principal


def require_operator_capability(
    capability: OperatorCapability,
) -> Callable[[OperatorPrincipal], OperatorPrincipal]:
    def dependency(
        principal: OperatorPrincipal = Depends(get_operator_principal),
    ) -> OperatorPrincipal:
        if not principal.has_capability(capability):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Operator capability is required",
            )
        return principal

    return dependency


def _share_token_from_request(connection: HTTPConnection) -> str | None:
    """Extract an explicit GeistShare token from Authorization or X-Geist-Share-Token."""
    from app.services.chat_collaboration import SHARE_TOKEN_HEADER, SHARE_TOKEN_SCHEME

    explicit_headers: list[str] = [
        value.decode("latin-1").strip()
        for name, value in connection.scope.get("headers", [])
        if name.lower() == SHARE_TOKEN_HEADER.encode("ascii")
    ]
    if explicit_headers:
        return explicit_headers[0] if len(explicit_headers) == 1 else ""

    authorization_headers: list[str] = [
        value.decode("latin-1").strip()
        for name, value in connection.scope.get("headers", [])
        if name.lower() == b"authorization"
    ]
    if len(authorization_headers) == 1:
        scheme, separator, token = authorization_headers[0].partition(" ")
        if scheme == SHARE_TOKEN_SCHEME and separator == " ":
            return token
    return None


def _operator_token_from_request(connection: HTTPConnection) -> str | None:
    authorization_headers: list[str] = [
        value.decode("latin-1").strip()
        for name, value in connection.scope.get("headers", [])
        if name.lower() == b"authorization"
    ]
    if len(authorization_headers) != 1:
        return None
    scheme, separator, token = authorization_headers[0].partition(" ")
    if (
        scheme != OPERATOR_AUTHENTICATION_SCHEME
        or separator != " "
        or not token
        or token.strip() != token
        or any(character.isspace() for character in token)
    ):
        return None
    return token


def _configured_operator_token() -> tuple[str | None, str]:
    environment_token = os.getenv(OPERATOR_TOKEN_ENVIRONMENT_VARIABLE)
    token_file = os.getenv(OPERATOR_TOKEN_FILE_ENVIRONMENT_VARIABLE)
    file_token: str | None = None
    if token_file:
        try:
            with Path(token_file).open("rb") as handle:
                payload = handle.read(4097)
        except OSError as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Geist operator authentication is misconfigured",
            ) from error
        if len(payload) > 4096:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Geist operator authentication is misconfigured",
            )
        try:
            file_token = payload.decode("utf-8")
        except UnicodeDecodeError as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Geist operator authentication is misconfigured",
            ) from error
        if file_token.endswith("\n"):
            file_token = file_token[:-1]
        if not file_token:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Geist operator authentication is misconfigured",
            )
    if (
        environment_token
        and file_token
        and not secrets.compare_digest(
            environment_token,
            file_token,
        )
    ):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Geist operator authentication is misconfigured",
        )
    if environment_token:
        return environment_token, "wrapper-token"
    if file_token:
        return file_token, "local-token-file"
    return None, "loopback"


def _is_loopback_address(value: str) -> bool:
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return value.rstrip(".").lower() == "localhost"
    if address.is_loopback:
        return True
    return bool(
        isinstance(address, ipaddress.IPv6Address)
        and address.ipv4_mapped is not None
        and address.ipv4_mapped.is_loopback
    )


def _not_authenticated() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Operator authentication is required",
        headers={"WWW-Authenticate": OPERATOR_AUTHENTICATION_SCHEME},
    )
