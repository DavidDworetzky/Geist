"""Request and response contracts for scheduled agent routines."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    StrictBool,
    model_validator,
)

from app.schemas.run_options import Account, Recipient
from app.services.cron_schedule import parse_cron, validate_timezone


def _timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.isoformat()


def _required_text(value: str) -> str:
    if not value.strip():
        raise ValueError("Value cannot be blank")
    return value.strip()


def _timezone(value: str) -> str:
    validate_timezone(value)
    return value.strip()


def _cron(value: str | None) -> str | None:
    return parse_cron(value).expression if value and value.strip() else None


def _absolute_time(value: object) -> object:
    if not isinstance(value, str | datetime):
        raise ValueError("Choose a date and time with a time zone offset")
    return value


Timestamp = Annotated[datetime, PlainSerializer(_timestamp)]
RunAt = Annotated[AwareDatetime, BeforeValidator(_absolute_time)]
Interval = Annotated[int, Field(strict=True, ge=5, le=7 * 24 * 60)]
Cron = Annotated[Annotated[str, Field(max_length=100)] | None, AfterValidator(_cron)]
TimeZone = Annotated[str, Field(min_length=1, max_length=100), AfterValidator(_timezone)]
RepeatCount = Annotated[int, Field(strict=True, ge=1, le=10_000)]
MissedPolicy = Literal["latest", "skip"]
Name = Annotated[str, Field(min_length=1, max_length=200), AfterValidator(_required_text)]
Prompt = Annotated[str, Field(min_length=1, max_length=8_000), AfterValidator(_required_text)]
Model = Annotated[
    Annotated[str, Field(max_length=255)] | None,
    AfterValidator(lambda value: (value or "").strip() or None),
]
SkillID = Annotated[str, Field(pattern="^[a-f0-9]{32}$")]
PositiveID = Annotated[int, Field(strict=True, ge=1, le=2_147_483_647)]
PageURL = Annotated[str, Field(max_length=2048), AfterValidator(_required_text)]
Turns = Annotated[int, Field(strict=True, ge=1, le=24)]
ToolCalls = Annotated[int, Field(strict=True, ge=0, le=48)]
Timeout = Annotated[int, Field(strict=True, ge=5, le=3600)]
ToolName = Annotated[str, Field(max_length=256, pattern=r"^[a-zA-Z0-9_][a-zA-Z0-9_.:-]*$")]
ToolList = Annotated[list[ToolName], Field(max_length=256)]


class RoutineSchedule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    interval_minutes: Interval = 60
    cron_expression: Cron = None
    timezone: TimeZone = "UTC"
    run_at: RunAt | None = None
    repeat_count: RepeatCount | None = None
    missed_policy: MissedPolicy = "latest"

    @model_validator(mode="after")
    def check_schedule(self):
        if self.run_at is not None and (self.cron_expression or self.repeat_count not in (None, 1)):
            raise ValueError("A one-time run cannot have a cron expression or repeat")
        return self


class SourceApprovals(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page_approved: StrictBool = False
    predecessor_approved: StrictBool = False


class RoutineAccount(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    id: Account
    version: str = Field(min_length=1, max_length=64)


class RoutineAccess(BaseModel):
    """Replace the entire scope on explicit edits. Empty lists block every match."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    profile: Literal["workspace", "read_only"]
    accounts: list[RoutineAccount] | None = Field(max_length=128)
    recipients: list[Recipient] | None = Field(max_length=128)

    @model_validator(mode="after")
    def check_access(self):
        if self.accounts and len({account.id for account in self.accounts}) != len(self.accounts):
            raise ValueError("Select each connection only once")
        if self.recipients and any(
            not re.fullmatch(r"[^@<>,;\s]+@[^@<>,;\s]+", email) for email in self.recipients
        ):
            raise ValueError("Specify individual email addresses")
        return self


class RoutineCreate(RoutineSchedule, SourceApprovals):
    name: Name
    prompt: Prompt
    agent_type: Literal["local", "online"] | None = None
    model: Model = None
    enabled: StrictBool = True
    skill_id: SkillID | None = None
    skill_revision: PositiveID | None = None
    max_turns: Turns = 8
    max_tool_calls: ToolCalls = 8
    timeout_seconds: Timeout = 300
    allowed_tools: ToolList | None = None
    access: RoutineAccess | None = None
    page_url: PageURL | None = None
    predecessor_routine_id: PositiveID | None = None

    @model_validator(mode="after")
    def check_pin(self):
        if (self.skill_id is None) != (self.skill_revision is None):
            raise ValueError("Choose both a skill and its revision")
        return self


class RoutineUpdate(SourceApprovals):
    expected_source_revision: int | None = Field(default=None, strict=True, ge=0)
    name: Name | None = None
    prompt: Prompt | None = None
    interval_minutes: Interval | None = None
    cron_expression: Cron = None
    timezone: TimeZone | None = None
    run_at: RunAt | None = None
    repeat_count: RepeatCount | None = None
    missed_policy: MissedPolicy | None = None
    agent_type: Literal["local", "online"] | None = None
    model: Model = None
    enabled: StrictBool | None = None
    skill_id: SkillID | None = None
    skill_revision: PositiveID | None = None
    max_turns: Turns | None = None
    max_tool_calls: ToolCalls | None = None
    timeout_seconds: Timeout | None = None
    allowed_tools: ToolList | None = None
    access: RoutineAccess | None = None
    page_url: PageURL | None = None
    predecessor_routine_id: PositiveID | None = None


class RoutinePreview(BaseModel):
    occurrences: list[Timestamp]


class RoutineResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    source_revision: int = 0
    routine_id: int
    user_id: int
    name: str
    prompt: str
    interval_minutes: int
    cron_expression: str | None = None
    timezone: str = "UTC"
    run_at: Timestamp | None = None
    repeat_count: int | None = None
    scheduled_count: int = 0
    missed_policy: MissedPolicy = "latest"
    agent_type: Literal["local", "online"] | None = None
    model: str | None = None
    enabled: bool
    run_once_requested: bool = False
    scheduled_resume_at: Timestamp | None = None
    last_status: str | None = None
    last_error: str | None = None
    scheduler_blocked: bool = False
    approval_status: Literal["approved", "pending"] = "approved"
    skill_id: str | None = None
    skill_revision: int | None = None
    max_turns: int = 8
    max_tool_calls: int = 8
    timeout_seconds: int = 300
    allowed_tools: list[str] | None = None
    access: RoutineAccess | None = None
    page_url: str | None = None
    predecessor_routine_id: int | None = None
    last_run_at: Timestamp | None
    next_run_at: Timestamp | None
    create_date: Timestamp
    update_date: Timestamp


class RoutineRunResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    run_id: int
    routine_id: int
    trigger_type: str
    scheduled_for: Timestamp
    started_at: Timestamp
    finished_at: Timestamp | None = None
    status: str
    error: str | None = None
    chat_id: int | None = None
    chat_url: str | None = None
    skill_id: str | None = None
    skill_revision: int | None = None
    missed_from: Timestamp | None = None
    missed_through: Timestamp | None = None


class SchedulerHealth(BaseModel):
    version: Literal[1] = 1
    enabled: bool
    running: bool
    paused: bool
    draining: bool
    blocked: bool
    healthy: bool
    active_run_id: int | None
    next_due_at: Timestamp | None
    last_poll_at: Timestamp | None
