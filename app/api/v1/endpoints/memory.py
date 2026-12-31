import logging

from fastapi import APIRouter, Depends, HTTPException, Response, status

from app.models.database.geist_user import get_default_workspace
from app.schemas.conversation_search import CitationPreview
from app.schemas.memory import (
    ChatMemoryUpdate,
    FolderCreate,
    FolderUpdate,
    MemoryRecordUpdate,
    MemorySearchRequest,
    MemorySourceRequest,
)
from app.security.crypto import DecryptionError
from app.security.operator import (
    OperatorCapability,
    OperatorPrincipal,
    require_operator_capability,
)
from app.services.memory_provenance import resolve_memory_source
from app.services.memory_service import (
    create_folder,
    delete_folder,
    delete_memory_record,
    get_chat_memory_settings,
    get_profile,
    list_folders,
    search_memories,
    update_chat_memory_settings,
    update_folder,
    update_memory_record,
)


logger = logging.getLogger(__name__)
router = APIRouter()


def _workspace_id() -> int:
    return get_default_workspace().workspace_id


@router.get("/folders")
def folders():
    return list_folders(_workspace_id())


@router.post("/folders", status_code=status.HTTP_201_CREATED)
def add_folder(payload: FolderCreate):
    try:
        return create_folder(_workspace_id(), payload.name, payload.color)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.patch("/folders/{folder_id}")
def edit_folder(folder_id: int, payload: FolderUpdate):
    try:
        folder = update_folder(
            _workspace_id(),
            folder_id,
            **payload.model_dump(exclude_none=True),
        )
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    if folder is None:
        raise HTTPException(status_code=404, detail="Folder not found")
    return folder


@router.delete("/folders/{folder_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_folder(folder_id: int):
    if not delete_folder(_workspace_id(), folder_id):
        raise HTTPException(status_code=404, detail="Folder not found")


@router.get("/chats/{chat_session_id}")
def chat_memory(chat_session_id: int):
    settings = get_chat_memory_settings(_workspace_id(), chat_session_id)
    if settings is None:
        raise HTTPException(status_code=404, detail="Chat not found")
    return settings


@router.patch("/chats/{chat_session_id}")
def edit_chat_memory(chat_session_id: int, payload: ChatMemoryUpdate):
    try:
        settings = update_chat_memory_settings(
            _workspace_id(),
            chat_session_id,
            **payload.model_dump(),
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if settings is None:
        raise HTTPException(status_code=404, detail="Chat not found")
    return settings


@router.get("/profile")
def profile():
    return get_profile(_workspace_id())


@router.patch("/records/{memory_id}")
def edit_memory_record(memory_id: int, payload: MemoryRecordUpdate):
    try:
        record = update_memory_record(_workspace_id(), memory_id, payload.content)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if record is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    return record


@router.delete("/records/{memory_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_memory_record(memory_id: int):
    if not delete_memory_record(_workspace_id(), memory_id):
        raise HTTPException(status_code=404, detail="Memory not found")


@router.post("/source")
def memory_source(
    payload: MemorySourceRequest,
    response: Response,
    operator: OperatorPrincipal = Depends(
        require_operator_capability(OperatorCapability.WORKSPACE_READ)
    ),
) -> CitationPreview:
    try:
        preview = resolve_memory_source(operator.workspace_id, payload)
    except DecryptionError:
        logger.warning("Memory source decryption failed")
        preview = None
    if preview is None:
        raise HTTPException(
            status_code=404, detail="Source unavailable", headers={"Cache-Control": "no-store"}
        )
    response.headers["Cache-Control"] = "no-store"
    return preview


@router.post("/search")
def search(payload: MemorySearchRequest):
    try:
        return {
            "results": search_memories(
                _workspace_id(),
                payload.query,
                scope=payload.scope,
                folder_id=payload.folder_id,
                chat_session_id=payload.chat_session_id,
                limit=payload.limit,
            )
        }
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
