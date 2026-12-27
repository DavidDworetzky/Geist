"""Portable profile content. References are one-based indexes inside this file only."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime
from typing import Annotated, Literal, Self
from urllib.parse import unquote, urlsplit

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.routine import (
    Cron,
    Interval,
    MissedPolicy,
    Name,
    PositiveID,
    Prompt,
    RepeatCount,
    RoutineSchedule,
    Timeout,
    TimeZone,
    ToolCalls,
    Turns,
)
from app.schemas.user_skill import MAX_INSTRUCTIONS, ChatId, SkillId
from app.services.public_pages import validate_page_url
from app.services.user_skill_sources import unsafe_text


MAX_ARCHIVE_BYTES = 4 * 1024 * 1024
MAX_ITEMS = 100
MAX_REVISIONS = 100
MAX_TURNS = 1000
FORMAT = "geist-agent-v1"
OMITTED = "[Sensitive text omitted]"
_PRIVATE = re.compile(
    r"(?i)\b(?:vault|keyring|secret|credential|file)://|"
    r"\b(?:vault|keyring|credential|secret|provider)[-_ ]?(?:id|key|ref(?:erence)?|handle|token)\b"
    r"""["']?\s*[:=]|"""
    r"\b(?:authorization|client_secret|refresh_token|access_token|access_key|password|api_key|"
    r"""bearer|session_token|token|secret)\b["']?\s*(?:[:=]|\bis\b)\s*\S|"""
    r"\beyJ[\w-]+\.[\w-]+\.[\w-]+|\b(?:gh[pousr]_|github_pat_|sk-)[\w-]{10,}|"
    r"\b(?:[a-f0-9]{32,}|backup:[\w-]{1,64})\b|"
    r"---\s*File:|data:[^,\s]{0,96};base64,|[?&](?:code|key|sig|signature|token|auth|password)="
)


def portable_text(value: str) -> str:
    if unsafe_text(value) or _PRIVATE.search(unicodedata.normalize("NFKC", value)):
        raise ValueError("Sensitive values are excluded from backups.")
    return value


def timestamp(value: str) -> str:
    parsed = datetime.fromisoformat(value)
    if not parsed.tzinfo:
        raise ValueError("Expected an absolute timestamp.")
    return value


class Strict(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, hide_input_in_errors=True
    )


Text = Annotated[str, Field(max_length=65536), AfterValidator(portable_text)]
Instant = Annotated[str, Field(max_length=40), AfterValidator(timestamp)]
ModelName = Annotated[
    str,
    Field(
        max_length=255, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.+-]*(/[A-Za-z0-9][A-Za-z0-9_.+-]*){0,3}$"
    ),
    AfterValidator(portable_text),
]


class Selection(Strict):
    chats: list[ChatId] = Field(max_length=MAX_ITEMS)
    skills: list[SkillId] = Field(max_length=MAX_ITEMS)
    routines: list[PositiveID] = Field(max_length=MAX_ITEMS)
    settings: bool

    @model_validator(mode="after")
    def check_selected(self) -> Self:
        if not (self.chats or self.skills or self.routines or self.settings):
            raise ValueError("Select at least one item.")
        if any(len(items) != len(set(items)) for items in (self.chats, self.skills, self.routines)):
            raise ValueError("Select each item once.")
        return self


class SavedTurn(Strict):
    user: Text
    ai: Text
    timestamp: Instant | None


class SavedChat(Strict):
    created_at: Instant
    private: bool
    local_only: bool
    turns: list[SavedTurn] = Field(min_length=1, max_length=MAX_TURNS)


class SavedSettings(Strict):
    default_agent_type: Literal["online", "local"]
    default_local_model: ModelName
    default_online_model: ModelName
    default_online_provider: Annotated[
        str, Field(pattern=r"^[a-z][a-z0-9_-]{0,39}$"), AfterValidator(portable_text)
    ]
    default_max_tokens: int = Field(ge=1, le=1048576)
    default_temperature: float = Field(ge=0, le=4)
    default_top_p: float = Field(ge=0, le=1)
    default_frequency_penalty: float = Field(ge=-2, le=2)
    default_presence_penalty: float = Field(ge=-2, le=2)
    enable_rag_by_default: bool
    agentic_mode_enabled: bool
    intent_router: bool


class SavedSkill(Strict):
    name: Annotated[str, Field(min_length=1, max_length=80), AfterValidator(portable_text)]
    revisions: list[
        Annotated[
            str, Field(min_length=1, max_length=MAX_INSTRUCTIONS), AfterValidator(portable_text)
        ]
    ] = Field(min_length=1, max_length=MAX_REVISIONS)

    @model_validator(mode="after")
    def check_content(self) -> Self:
        name = unicodedata.normalize("NFKC", self.name)
        if (
            any(char in name for char in ":/\\\r\n\t")
            or not any(char.isalnum() for char in name)
            or any(not value.strip() for value in self.revisions)
        ):
            raise ValueError("Invalid skill.")
        return self


class SavedRoutine(Strict):
    name: Annotated[Name, AfterValidator(portable_text)]
    prompt: Annotated[Prompt, AfterValidator(portable_text)]
    interval_minutes: Interval
    cron_expression: Cron
    timezone: TimeZone
    run_at: Instant | None
    repeat_count: RepeatCount | None
    missed_policy: MissedPolicy
    agent_type: Literal["local", "online"] | None
    model: ModelName | None
    max_turns: Turns
    max_tool_calls: ToolCalls
    timeout_seconds: Timeout
    skill: PositiveID | None
    skill_revision: PositiveID | None
    predecessor: PositiveID | None
    page_url: Annotated[str, Field(max_length=2048)] | None

    @field_validator("page_url")
    @classmethod
    def public_page(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parts = urlsplit(value)
        if parts.query or parts.fragment or parts.username or parts.password:
            raise ValueError(
                "Only public URLs without credentials, fragments or queries are portable."
            )
        portable_text(unquote(value))
        return validate_page_url(value)

    @model_validator(mode="after")
    def check_schedule(self) -> Self:
        RoutineSchedule.model_validate(self.model_dump(include=set(RoutineSchedule.model_fields)))
        if (self.skill is None) != (self.skill_revision is None):
            raise ValueError("Incomplete skill pin.")
        return self


class AgentArchive(Strict):
    format: Literal["geist-agent-v1"]
    privacy_mode: Literal["standard", "strict_zdr", "local_only"]
    settings: SavedSettings | None
    chats: list[SavedChat] = Field(max_length=MAX_ITEMS)
    skills: list[SavedSkill] = Field(max_length=MAX_ITEMS)
    routines: list[SavedRoutine] = Field(max_length=MAX_ITEMS)

    @model_validator(mode="after")
    def check_references(self) -> Self:
        if not (self.chats or self.skills or self.routines or self.settings):
            raise ValueError("The archive is empty.")
        names = {
            re.sub(r"[\s_-]+", "-", unicodedata.normalize("NFKC", item.name).strip().casefold())
            for item in self.skills
        }
        if len(names) != len(self.skills):
            raise ValueError("Repeated skill name.")
        for index, item in enumerate(self.routines, 1):
            if item.skill is not None and (
                item.skill > len(self.skills)
                or not item.skill_revision
                or item.skill_revision > len(self.skills[item.skill - 1].revisions)
            ):
                raise ValueError("Missing skill version.")
            visited = {index}
            predecessor = item.predecessor
            while predecessor is not None:
                if predecessor in visited or predecessor > len(self.routines):
                    raise ValueError("Missing or cyclic routine predecessor.")
                visited.add(predecessor)
                predecessor = self.routines[predecessor - 1].predecessor
        return self


class Restore(Strict):
    archive: AgentArchive
    receipt: str = Field(pattern=r"^[0-9a-f]{32}$")
    confirmed: bool
    name: str = Field(min_length=1, max_length=64)
