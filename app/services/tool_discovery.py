"""A run-local view of the inspected catalog. Search never dispatches a tool."""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agents.models.tool_calling import (
    ToolCall,
    ToolContext,
    ToolDefinition,
    ToolExecutionOutput,
    ToolResult,
)
from app.services.task_policy import TaskDeniedError


if TYPE_CHECKING:
    from app.services.tool_registry import ToolRegistry


EAGER_LIMIT = 24
MAX_SELECTED = 4
SEARCH = "tools.search"
SCHEMA = "tools.schema"
CORE = frozenset(
    {
        "skills.load",
        "history.search",
        "documents.search",
        "web.search",
        "workspace.list_files",
        "workspace.read_file",
        "workspace.search",
        "agent.plan.update",
        "agent.goal.complete",
        "agent.goal.wait",
    }
)


class Search(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=160)
    offset: int = Field(default=0, ge=0, le=10000)


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=256)


def _metadata_only(context: ToolContext, arguments: Any) -> ToolExecutionOutput:
    raise TaskDeniedError


def _metadata(name: str, description: str, model: type[BaseModel]) -> ToolDefinition:
    return ToolDefinition(
        name=name,
        description=description,
        arguments_model=model,
        handler=_metadata_only,
        approval_exempt=True,
        allows_standing_grant=False,
    )


_METADATA = {
    SEARCH: _metadata(
        SEARCH,
        "Search other available tools by words or * to list. Use tools.schema before calling a match.",
        Search,
    ),
    SCHEMA: _metadata(
        SCHEMA,
        "Look up an exact tool name and make its schema available on the next turn. This does not execute or approve it.",
        Schema,
    ),
}


def _identity(tool: ToolDefinition) -> tuple[Any, ...]:
    return (
        tool.approval_fingerprint(),
        tool.description,
        tool.requires_approval,
        tool.security_source_id,
        tool.untrusted_external,
        tool.recipient_allowlist,
        tool.max_writes_per_hour,
    )


class DeferredCatalog:
    def __init__(self, tools: list[ToolDefinition], registry: ToolRegistry, context: ToolContext):
        self._registry = registry
        self._context = context
        self._identities = {tool.name: _identity(tool) for tool in tools}
        self._selected: OrderedDict[str, None] = OrderedDict()

    @classmethod
    def create(
        cls, tools: list[ToolDefinition], registry: ToolRegistry, context: ToolContext
    ) -> DeferredCatalog | None:
        policy = context.task_policy
        if (
            len(tools) <= EAGER_LIMIT
            or not policy
            or any(
                not policy.offers(tool) or name in context.disabled_tools
                for name, tool in _METADATA.items()
            )
            or any(tool.name in _METADATA for tool in tools)
        ):
            return None
        return cls(tools, registry, context)

    def _current(self) -> dict[str, ToolDefinition]:
        # Never add a tool that was not in the original, filtered, security-inspected set.
        policy = self._context.task_policy
        assert policy is not None
        policy.check_active(self._context)
        try:
            if policy.check_access:
                policy.check_access()
            permissions = policy.permission_loader(self._context.workspace_id)
        except Exception as error:
            raise TaskDeniedError from error
        context = replace(
            self._context, disabled_tools=self._context.disabled_tools | permissions.disabled_tools
        )
        current = self._registry.definitions_for_context(context)
        inspected = {
            tool.name: tool
            for tool in current
            if tool.name in self._identities and self._identities[tool.name] == _identity(tool)
        }
        for name, tool in _METADATA.items():
            if name not in context.disabled_tools and policy.offers(tool):
                inspected[name] = tool
        return inspected

    def offered(self, *, include_history: bool) -> list[ToolDefinition]:
        current = self._current()
        core = [
            tool
            for name, tool in current.items()
            if (name in CORE or tool.approval_exempt)
            and (include_history or name != "history.search")
        ]
        selected = [
            current[name] for name in self._selected if name in current and name not in CORE
        ]
        return [*core, *selected]

    def resolve(self, name: str) -> ToolDefinition | None:
        return self._current().get(name)

    def is_lookup(self, name: str) -> bool:
        return name in _METADATA

    def lookup(self, call: ToolCall) -> ToolResult:
        try:
            current = self._current()
            if call.name not in current or call.name not in _METADATA:
                return ToolResult(
                    call, "failed", "No matching available tool.", error="tool_unavailable"
                )
            deferred = {
                name: tool
                for name, tool in current.items()
                if name not in CORE and not tool.approval_exempt
            }
            if call.name == SEARCH:
                query = Search.model_validate(call.arguments)
                words = re.findall(r"\w+", query.query.casefold().replace("_", " "))
                matches = []
                for name, tool in deferred.items():
                    haystack = f"{name} {tool.description}".casefold()
                    if query.query == "*" or (words and all(w in haystack for w in words)):
                        matches.append(name)
                matches.sort(key=lambda name: (query.query.casefold() not in name.casefold(), name))
                page = matches[query.offset : query.offset + 8]
                end = query.offset + len(page)
                data = {
                    "matches": [
                        {
                            "name": name,
                            "description": deferred[name].description[:160],
                            "effect": deferred[name].side_effect,
                        }
                        for name in page
                    ],
                    "next_offset": end if end < len(matches) else None,
                }
                return ToolResult(
                    call,
                    "succeeded",
                    json.dumps(data, ensure_ascii=False),
                    f"{len(page)} available tools",
                )
            if call.name == SCHEMA:
                name = Schema.model_validate(call.arguments).name
                candidate = deferred.get(name)
                if candidate is not None:
                    description = json.dumps(candidate.to_openai()["function"], ensure_ascii=False)
                    if len(description) > 16000:
                        return ToolResult(
                            call,
                            "failed",
                            "The schema exceeds the lookup limit.",
                            error="schema_too_large",
                        )
                    self._selected[name] = None
                    self._selected.move_to_end(name)
                    if len(self._selected) > MAX_SELECTED:
                        self._selected.popitem(last=False)
                    return ToolResult(call, "succeeded", description, f"Loaded {name}")
        except ValidationError:
            return ToolResult(call, "failed", "Invalid tool lookup.", error="invalid_arguments")
        return ToolResult(call, "failed", "No matching available tool.", error="tool_unavailable")
