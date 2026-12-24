from datetime import date, datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SearchParams(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    query: str = Field(min_length=1, max_length=200)
    date_from: date | None = None
    date_to: date | None = None

    @model_validator(mode="after")
    def check_range(self) -> Self:
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from must not exceed date_to")
        return self


class DrawerCursor(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    chat_id: int = Field(gt=0, le=2**63 - 1)
    turn_index: int = Field(ge=0)
    role: Literal["user", "ai"]


class ChatSearchParams(SearchParams):
    before_chat_id: int | None = Field(default=None, gt=0, le=2**63 - 1)
    resume_at: DrawerCursor | None = None
    page_size: int = Field(default=50, ge=1, le=50)
    folder_id: int | None = Field(default=None, gt=0, le=2**63 - 1)


class RecallQuery(SearchParams):
    limit: int = Field(default=5, ge=1, le=10)
    match: Literal["keywords", "phrase"] = "keywords"


class RecallParams(RecallQuery):
    before_chat_id: int | None = Field(default=None, gt=0, le=2**63 - 1)


class SourceLocation(BaseModel):
    chat_id: int
    turn_index: int
    role: Literal["user", "ai"]
    local_only: bool


class MessageMatch(SourceLocation):
    title: str
    snippet: str
    source_id: str
    timestamp: datetime | None


class SemanticMatch(MessageMatch):
    start: int
    end: int


class SearchPage(BaseModel):
    matches: list[MessageMatch]
    before_chat_id: int | None
    scanned_chats: int
    truncated: bool
    resume_at: DrawerCursor | None = None


class CitationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    destination_chat_id: int = Field(gt=0, le=2**63 - 1)
    run_id: str = Field(min_length=1, max_length=128)
    number: int = Field(ge=1, le=10)


class CitationReference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    number: int = Field(ge=1, le=10)
    chat_id: int = Field(gt=0, le=2**63 - 1)
    source_id: str = Field(pattern=r"^[0-9a-f]{64}$")


class SemanticReference(CitationReference):
    version: Literal["semantic-v1"]
    role: Literal["user", "ai"]
    start: int = Field(ge=0, le=2**32 - 1)
    end: int = Field(gt=0, le=2**32 - 1)
    signature: str = Field(pattern=r"^[0-9a-f]{64}$")


class CitationPreview(MessageMatch):
    turn_id: str | None
