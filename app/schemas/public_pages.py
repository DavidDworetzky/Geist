"""Public page previews and workspace-owned monitor history."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, StrictBool


class PageReadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=1, max_length=2_048)
    approved: StrictBool


class PagePreview(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    source_url: str
    retrieved_at: datetime
    byte_count: int
    digest: str
    text: str


class PageHistoryEntry(PagePreview):
    run_id: int
    is_baseline: bool
    is_refresh: bool = False
    summary: str | None
    chat_id: int | None
