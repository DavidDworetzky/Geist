"""A task can only narrow what the workspace and connector already permit."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, TypeVar

from agents.models.tool_calling import ToolContext, ToolDefinition, tool_requires_approval
from app.schemas.run_options import RunOptions
from app.services.agent_permissions import AgentPermissions
from app.services.mcp_security import McpWritePolicy


T = TypeVar("T")


def _intersection(parent: frozenset[T] | None, values: list[T] | None) -> frozenset[T] | None:
    if values is None:
        return parent
    return frozenset(values) if parent is None else parent.intersection(values)


class TaskDeniedError(Exception):
    """Raised before a queued action whose authority has changed."""


@dataclass(frozen=True)
class TaskPolicy:
    permission_loader: Callable[[int], AgentPermissions]
    allowed_tools: frozenset[str] | None = None
    accounts: frozenset[int] | None = None
    recipients: frozenset[str] | None = None
    read_only: bool = False
    unattended: bool = False
    deadline: float | None = None
    check_access: Callable[[], None] | None = None

    def for_child(self, *, unattended: bool, check_access: Callable[[], None] | None) -> TaskPolicy:
        """Child work must keep the parent's live access checks and approval rules."""

        def check_both() -> None:
            if self.check_access is not None:
                self.check_access()
            if check_access is not None:
                check_access()

        return replace(
            self,
            unattended=self.unattended or unattended,
            check_access=check_both,
        )

    def restrict(self, options: RunOptions) -> TaskPolicy:
        recipients = options.allowed_recipients
        deadline = self.deadline
        if options.timeout_seconds is not None:
            end = time.monotonic() + options.timeout_seconds
            deadline = end if deadline is None else min(deadline, end)
        return replace(
            self,
            allowed_tools=_intersection(
                self.allowed_tools, [] if options.profile == "no_tools" else options.allowed_tools
            ),
            read_only=self.read_only or options.profile == "read_only",
            accounts=_intersection(self.accounts, options.allowed_accounts),
            recipients=_intersection(
                self.recipients,
                [address.lower() for address in recipients] if recipients is not None else None,
            ),
            deadline=deadline,
        )

    def allows_name(self, name: str) -> bool:
        return self.allowed_tools is None or name in self.allowed_tools

    def offers(self, tool: ToolDefinition) -> bool:
        if not self.allows_name(tool.name):
            return False
        if self.read_only and tool.side_effect != "read":
            return False
        if tool.side_effect == "external_write" and self.recipients == frozenset():
            return False
        return not (
            self.accounts is not None
            and (tool.untrusted_external or tool.security_source_id is not None)
            and tool.security_source_id not in self.accounts
        )

    def allows_arguments(self, tool: ToolDefinition, arguments: dict[str, Any]) -> bool:
        if not self.offers(tool):
            return False
        if tool.side_effect != "external_write" or self.recipients is None:
            return True
        recipients = McpWritePolicy._recipients(arguments)
        return (
            bool(recipients)
            and "<unknown recipient>" not in recipients
            and recipients.issubset(self.recipients)
        )

    def check_active(self, context: ToolContext) -> None:
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TaskDeniedError
        if context.cancellation is not None and context.cancellation.is_set():
            raise TaskDeniedError

    def check(self, context: ToolContext, tool: ToolDefinition, arguments: dict[str, Any]) -> None:
        self.check_active(context)
        if not self.allows_arguments(tool, arguments):
            raise TaskDeniedError
        try:
            if self.check_access is not None:
                self.check_access()
            current = self.permission_loader(context.workspace_id)
        except Exception as exc:
            raise TaskDeniedError from exc
        self.check_active(context)
        if tool.name in current.disabled_tools and not tool.approval_exempt:
            raise TaskDeniedError
        # Retain the original scope. Reject a withdrawn standing permission
        # or an increased approval requirement even after a queue delay.
        now = replace(
            context, permission_mode=current.mode, always_allow_tools=current.always_allow
        )
        if tool_requires_approval(tool, now) and (
            self.unattended or not tool_requires_approval(tool, context)
        ):
            raise TaskDeniedError
