"""DTO models for agent routines API."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator

from app.services.cron_schedule import parse_cron, validate_timezone


class RoutineCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    prompt: str = Field(min_length=1, max_length=8_000)
    interval_minutes: int = Field(default=60, ge=5, le=7 * 24 * 60)
    cron_expression: str | None = Field(default=None, max_length=100)
    timezone: str = Field(default="UTC", min_length=1, max_length=100)
    agent_type: Literal["local", "online"] | None = None
    model: str | None = Field(default=None, max_length=255)
    enabled: bool = True

    @field_validator("name", "prompt")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Value cannot be blank")
        return stripped

    @field_validator("cron_expression")
    @classmethod
    def validate_cron_expression(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            return None
        return parse_cron(stripped).expression

    @field_validator("timezone")
    @classmethod
    def validate_timezone_name(cls, value: str) -> str:
        normalized = value.strip()
        validate_timezone(normalized)
        return normalized

    @field_validator("model")
    @classmethod
    def normalize_model(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None


class RoutineUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=200)
    prompt: str | None = Field(default=None, min_length=1, max_length=8_000)
    interval_minutes: int | None = Field(default=None, ge=5, le=7 * 24 * 60)
    cron_expression: str | None = Field(default=None, max_length=100)
    timezone: str | None = Field(default=None, min_length=1, max_length=100)
    agent_type: Literal["local", "online"] | None = None
    model: str | None = Field(default=None, max_length=255)
    enabled: bool | None = None

    @field_validator("name", "prompt")
    @classmethod
    def strip_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("Value cannot be blank")
        return stripped

    @field_validator("cron_expression")
    @classmethod
    def validate_optional_cron(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            return None
        return parse_cron(stripped).expression

    @field_validator("timezone")
    @classmethod
    def validate_optional_timezone(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        validate_timezone(normalized)
        return normalized

    @field_validator("model")
    @classmethod
    def normalize_optional_model(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None


class RoutineResponse(BaseModel):
    routine_id: int
    user_id: int
    name: str
    prompt: str
    interval_minutes: int
    cron_expression: str | None = None
    timezone: str = "UTC"
    agent_type: Literal["local", "online"] | None = None
    model: str | None = None
    enabled: bool
    run_once_requested: bool = False
    last_status: str | None = None
    last_error: str | None = None
    scheduler_blocked: bool = False
    last_run_at: datetime | None
    next_run_at: datetime | None
    create_date: datetime
    update_date: datetime

    @field_serializer("last_run_at", "next_run_at", "create_date", "update_date")
    def serialize_timestamp(self, value: datetime | None) -> str | None:
        if value is None:
            return None
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return value.isoformat()

    model_config = ConfigDict(from_attributes=True)


class RoutineRunResponse(BaseModel):
    run_id: int
    routine_id: int
    trigger_type: str
    scheduled_for: datetime
    started_at: datetime
    finished_at: datetime | None = None
    status: str
    error: str | None = None
    chat_id: int | None = None
    chat_url: str | None = None

    @field_serializer("scheduled_for", "started_at", "finished_at")
    def serialize_run_timestamp(self, value: datetime | None) -> str | None:
        if value is None:
            return None
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return value.isoformat()

    model_config = ConfigDict(from_attributes=True)
