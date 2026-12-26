"""Local operator only. Never echo submitted backup data in validation errors."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from app.models.database.geist_user import get_default_workspace
from app.schemas.agent_archive import MAX_ARCHIVE_BYTES, AgentArchive, Restore, Selection
from app.security.crypto import DecryptionError
from app.security.operator import OperatorCapability, OperatorPrincipal, get_operator_principal
from app.services import agent_archive
from app.services.user_skills import SkillConflictError


def _owner(
    response: Response, operator: OperatorPrincipal = Depends(get_operator_principal)
) -> Iterator[int]:
    required = {
        OperatorCapability.WORKSPACE_READ,
        OperatorCapability.WORKSPACE_WRITE,
        OperatorCapability.SETTINGS_WRITE,
        OperatorCapability.TOOLS_MANAGE,
    }
    if (
        not operator.is_local_operator
        or operator.controller_node_id
        or not required <= operator.capabilities
        or operator.workspace_id != get_default_workspace().workspace_id
    ):
        raise HTTPException(403, "Backup and restore require the local profile operator.")
    response.headers["Cache-Control"] = "no-store"
    try:
        yield operator.workspace_id
    except agent_archive.ArchiveError as error:
        raise HTTPException(422, str(error)) from None
    except (IntegrityError, SkillConflictError):
        raise HTTPException(
            409, "Profile or skill name unavailable. Review and try another name."
        ) from None
    except (SQLAlchemyError, DecryptionError):
        raise HTTPException(
            409, "Profile storage is unavailable. No profile was restored."
        ) from None
    except (ValueError, TypeError, RecursionError, OverflowError):
        raise HTTPException(
            422,
            "Invalid or sensitive backup data. Check the version, names, references, limits and public page addresses.",
        ) from None


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Repeated key")
    return result


def _invalid_number(_value: str) -> None:
    raise ValueError("Non-finite number")


async def _bounded_body(request: Request) -> bytes:
    if (
        request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json"
        or request.headers.get("content-encoding", "identity") != "identity"
    ):
        raise HTTPException(415, "Choose an uncompressed JSON backup file.")
    suffix = request.url.path.rsplit("/", 1)[-1]
    limit = {"export": 32768, "preview": MAX_ARCHIVE_BYTES, "restore": MAX_ARCHIVE_BYTES + 2048}[
        suffix
    ]
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > limit:
            raise HTTPException(413, "The backup or selection exceeds the size limit.")
        data.extend(chunk)
    return bytes(data)


def _decode(data: bytes) -> dict[str, Any]:
    # Cap token expansion before parsing hostile arrays or deeply nested objects.
    depth = records = separators = 0
    quoted = escaped = False
    for byte in data:
        if escaped:
            escaped = False
        elif quoted and byte == 92:
            escaped = True
        elif byte == 34:
            quoted = not quoted
        elif not quoted:
            if byte in b"[{":
                depth += 1
                records += 1
                if depth > 12 or records > 100000:
                    raise ValueError("Archive nesting or record limit exceeded.")
            elif byte in b"]}":
                depth -= 1
            elif byte == 44:
                separators += 1
                if separators > 350000:
                    raise ValueError("Archive record limit exceeded.")
    value = json.loads(
        data.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_invalid_number
    )
    if not isinstance(value, dict):
        raise ValueError("Invalid document")
    return value


router = APIRouter()
Owner = Annotated[int, Depends(_owner)]
Payload = Annotated[bytes, Depends(_bounded_body)]


@router.get("/")
def catalog(owner: Owner, page: int = Query(default=1, ge=1, le=10000)) -> dict[str, Any]:
    return agent_archive.catalog(owner, page)


@router.post("/export")
def download(owner: Owner, data: Payload) -> Response:
    selection = Selection.model_validate(_decode(data))
    content = agent_archive.export(owner, selection)
    return Response(
        content,
        media_type="application/json",
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": 'attachment; filename="geist-agent-v1.json"',
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post("/preview")
def preview(owner: Owner, data: Payload) -> dict[str, Any]:
    return agent_archive.preview(owner, AgentArchive.model_validate(_decode(data)))


@router.post("/restore", status_code=201)
def restore(owner: Owner, data: Payload) -> dict[str, str]:
    return agent_archive.restore(owner, Restore.model_validate(_decode(data)))
