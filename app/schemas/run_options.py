"""Narrower per-task limits. No field can grant a tool or authorize an action."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


ToolName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]
Recipient = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=320)]
Account = Annotated[int, Field(strict=True, gt=0, le=2**31 - 1)]


class RunOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    profile: Literal["workspace", "read_only", "no_tools"] = "workspace"
    allowed_tools: list[ToolName] | None = Field(default=None, max_length=256)
    allowed_accounts: list[Account] | None = Field(default=None, max_length=128)
    allowed_recipients: list[Recipient] | None = Field(default=None, max_length=128)
    max_turns: int | None = Field(default=None, ge=1, le=200)
    max_tool_calls: int | None = Field(default=None, ge=0, le=256)
    timeout_seconds: int | None = Field(default=None, ge=1, le=3600)
