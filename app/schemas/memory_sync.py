from collections.abc import Sized
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.security.crypto import is_encrypted_text
from app.services.memory_service import FOLDER_COLORS


LocalId = Annotated[int, Field(gt=0, le=2**63 - 1)]
Scope = Literal["user", "folder"]
Score = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
EntityId = Annotated[str, Field(max_length=256, pattern=r"\S")]
MAX_CONTENT_BYTES = 64 * 1024


class MemorySyncFolderSnapshot(BaseModel):
    local_folder_id: int
    name: str
    color: str
    revision: int
    created_at: str
    updated_at: str


class MemorySyncRecordSnapshot(BaseModel):
    local_memory_id: int
    scope: Scope
    record_type: str
    content: str
    local_folder_id: int | None
    importance: float
    confidence: float
    active: bool
    created_at: str
    updated_at: str


class MemorySyncSnapshotResponse(BaseModel):
    api_version: Literal[1] = 1
    workspace_id: int
    storage_encrypted: bool
    folders: list[MemorySyncFolderSnapshot]
    memories: list[MemorySyncRecordSnapshot]


class MemorySyncFolderUpsert(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    entity_id: EntityId
    local_folder_id: LocalId | None = None
    name: str = Field(max_length=120, pattern=r"\S")
    color: str = Field(min_length=1, max_length=20)

    @model_validator(mode="after")
    def validate_color(self) -> Self:
        if self.color not in FOLDER_COLORS:
            raise ValueError("Unknown folder color")
        return self


class MemorySyncRecordUpsert(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    entity_id: EntityId
    local_memory_id: LocalId | None = None
    scope: Scope
    record_type: str = Field(min_length=1, max_length=40)
    # The character bound rejects oversized text before the UTF-8 byte check below.
    content: str = Field(max_length=MAX_CONTENT_BYTES)
    folder_entity_id: EntityId | None = None
    local_folder_id: LocalId | None = None
    importance: Score
    confidence: Score
    active: bool
    conflict_of: EntityId | None = None

    @model_validator(mode="after")
    def validate_record(self) -> Self:
        if not self.content.strip() or len(self.content.encode("utf-8")) > MAX_CONTENT_BYTES:
            raise ValueError("Memory text must be nonblank and at most 64 KiB")
        if is_encrypted_text(self.content.lstrip()):
            raise ValueError("Expected plaintext memory")
        has_folder = self.local_folder_id is not None or self.folder_entity_id is not None
        if has_folder != (self.scope == "folder"):
            raise ValueError("Folder references must match memory scope")
        return self


class MemorySyncApplyRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    folders: list[MemorySyncFolderUpsert] = Field(default_factory=list)
    memories: list[MemorySyncRecordUpsert] = Field(default_factory=list)
    delete_memory_ids: list[LocalId] = Field(default_factory=list)
    delete_folder_ids: list[LocalId] = Field(default_factory=list)
    bound_local_folder_ids: list[LocalId] = Field(default_factory=list)
    bound_local_memory_ids: list[LocalId] = Field(default_factory=list)
    recover_unbound_mappings: bool = False

    @model_validator(mode="after")
    def validate_batch(self) -> Self:
        mutations: tuple[Sized, ...] = (
            self.folders,
            self.memories,
            self.delete_memory_ids,
            self.delete_folder_ids,
        )
        if sum(map(len, mutations)) > 5000:
            raise ValueError("Sync batch exceeds 5000 mutations")
        if len(self.bound_local_folder_ids) > 100_000 or len(self.bound_local_memory_ids) > 100_000:
            raise ValueError("Bound local ID list exceeds 100000 items")
        ids = [folder.entity_id for folder in self.folders]
        ids.extend(record.entity_id for record in self.memories)
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate entity ID")
        return self


class MemorySyncEntityBinding(BaseModel):
    entity_id: str
    local_id: int


class MemorySyncApplyResponse(BaseModel):
    inserted_folders: int
    updated_folders: int
    deleted_folders: int
    inserted_memories: int
    updated_memories: int
    deactivated_memories: int
    folder_bindings: list[MemorySyncEntityBinding]
    memory_bindings: list[MemorySyncEntityBinding]
    replaced_memory_local_ids: list[int]
    deleted_folder_local_ids: list[int]
    removed_child_memory_local_ids: list[int]
