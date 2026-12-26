"""Account only for measured model turns, never store transcript fragments."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from threading import Event
from typing import Any

from agents.models.tool_calling import ModelEvent, ModelUsage
from app.models.database.database import SessionLocal
from app.models.database.run_activity import RunUsage


# Model registries use owner/repo, provider:model and model:tag. Require
# nonempty identifier segments and exclude drive letters and URI schemes.
_MODEL_ID = re.compile(
    r"(?!(?:[a-z]|https?|file|data|mailto|ftp):)[\w-][\w.+-]*(?:[/:][\w-][\w.+-]*)*",
    re.IGNORECASE,
)


@dataclass
class RunMeter:
    run_id: str
    user_id: int
    model: str | None
    routine_id: int | None = None
    occurrence_id: int | None = None
    started_at: datetime = field(default_factory=datetime.utcnow)
    started: float = field(default_factory=time.monotonic)
    turns: int = 0
    tools: int = 0
    measurements: list[ModelUsage] = field(default_factory=list)
    stop_reason: str | None = None

    @classmethod
    def start(
        cls,
        run_id: str,
        user_id: int,
        backend: Any,
        routine_id: int | None,
        occurrence_id: int | None,
    ) -> RunMeter:
        model = getattr(backend, "model_id", None) or getattr(backend, "model", None)
        # A runner may expose a filesystem path, a URL, or the model object.
        if not isinstance(model, str) or not _MODEL_ID.fullmatch(model):
            model = None
        return cls(run_id, user_id, model[:255] if model else None, routine_id, occurrence_id)

    def begin_turn(self, limit: int | None) -> None:
        if limit is not None and self.turns >= limit:
            self.stop_reason = "turn_limit"
            raise RuntimeError(f"Model/tool round limit exceeded ({limit})")
        self.turns += 1

    def _total(self, field_name: str) -> int | None:
        values = [getattr(item, field_name) for item in self.measurements]
        if len(values) != self.turns or None in values or not values:
            return None
        return sum(int(n) for n in values)

    def finish(self, outcome: str) -> RunUsage:
        return RunUsage(
            run_id=self.run_id,
            user_id=self.user_id,
            model=self.model,
            routine_id=self.routine_id,
            occurrence_id=self.occurrence_id,
            started_at=self.started_at,
            duration_ms=max(0, round((time.monotonic() - self.started) * 1000)),
            outcome=outcome,
            stop_reason=self.stop_reason,
            turns=self.turns,
            tools=self.tools,
            input_tokens=self._total("input_tokens"),
            output_tokens=self._total("output_tokens"),
            cost_microusd=self._total("cost_microusd"),
        )


@dataclass
class AuxiliaryModel:
    """Share the run's budget and authority with classification and MCP inspection."""

    backend: Any
    meter: RunMeter
    limit: int | None
    check_access: Callable[[], None]
    cancellation: Event

    def __getattr__(self, name: str) -> Any:
        return getattr(self.backend, name)

    def stream_model_turn(self, messages: Any, tools: Any, config: Any) -> Iterator[ModelEvent]:
        self.check_access()
        if self.cancellation.is_set():
            raise RuntimeError("Run cancelled")
        self.meter.begin_turn(self.limit)
        kwargs = (
            {"cancellation": self.cancellation}
            if getattr(self.backend, "supports_cancellation", False) is True
            else {}
        )
        responses = self.backend.stream_model_turn(messages, tools, config, **kwargs)
        try:
            for event in responses:
                if self.cancellation.is_set():
                    raise RuntimeError("Run cancelled")
                if isinstance(event, ModelEvent) and event.kind == "turn_complete" and event.turn:
                    self.meter.measurements.append(event.turn.usage)
                yield event
        finally:
            close = getattr(responses, "close", None)
            if callable(close):
                close()


def save_usage(row: RunUsage) -> None:
    with SessionLocal() as session:
        session.add(row)
        session.commit()
