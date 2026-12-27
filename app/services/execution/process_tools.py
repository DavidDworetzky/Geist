"""Interactive terminal tools, subject to the same approvals as terminal.run."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agents.models.tool_calling import ToolContext, ToolDefinition, ToolExecutionOutput
from app.services.coding_workspace import CodingWorkspace
from app.services.execution.process_launch import ProcessError, supported
from app.services.execution.processes import Owner, process_manager
from app.services.project_scope import root_identity


class Start(BaseModel):
    model_config = ConfigDict(extra="forbid")
    command: str = Field(min_length=1, max_length=4096)
    lifetime_seconds: int = Field(default=600, ge=1, le=3600)


class Handle(BaseModel):
    model_config = ConfigDict(extra="forbid")
    handle: str = Field(pattern=r"^[a-f0-9]{32}$")


class Wait(Handle):
    seconds: int = Field(default=5, ge=1, le=10)


class Input(Handle):
    text: str = Field(max_length=4096)
    eof: bool = False


class ManagedTerminalSource:
    name = "managed_terminal"

    def __init__(self, workspace: CodingWorkspace):
        self.workspace = workspace

    def _available(self, context: ToolContext) -> bool:
        if (
            not (
                context.chat_id
                and context.local_operator
                and "tools.execute" in context.operator_capabilities
            )
            or "terminal.run" in context.disabled_tools
        ):
            return False
        policy = context.task_policy
        return not (policy and (policy.unattended or not policy.allows_name("terminal.run")))

    def definitions(self, context: ToolContext | None = None) -> list[ToolDefinition]:
        if not context or not self._available(context):
            return []
        environment = self.workspace._execution_environment_for_context(context)
        if not environment or not supported(environment):
            return []
        backend = environment.describe()
        revision = backend + ":" + root_identity(context.workspace_root)

        def handler(ctx: ToolContext, arguments: Any) -> ToolExecutionOutput:
            if not self._available(ctx) or not ctx.chat_id:
                raise ProcessError("Local terminal access is unavailable.")
            blocked = {"terminal.run"}
            if isinstance(arguments, Input):
                blocked.update(("terminal.start", "terminal.input"))
            if blocked & ctx.disabled_tools:
                raise ProcessError("Terminal execution was disabled.")
            if ctx.task_policy:
                current = ctx.task_policy.permission_loader(ctx.workspace_id)
                if blocked & current.disabled_tools:
                    raise ProcessError("Terminal execution was disabled.")
            owner = Owner.current(ctx.workspace_id, ctx.chat_id)
            if owner.root_key != root_identity(ctx.workspace_root):
                raise ProcessError("The workspace changed. Request new approval.")
            if isinstance(arguments, Start):
                result = process_manager.start(
                    owner,
                    ctx.run_id,
                    environment,
                    arguments.command,
                    arguments.lifetime_seconds,
                    ctx.cancellation,
                )
            elif isinstance(arguments, Input):
                result = process_manager.send(
                    owner, arguments.handle, arguments.text, eof=arguments.eof
                )
            elif isinstance(arguments, Wait):
                result = process_manager.poll(
                    owner, arguments.handle, arguments.seconds, ctx.cancellation
                )
            elif isinstance(arguments, Terminate):
                result = process_manager.terminate(owner, arguments.handle)
            else:
                result = process_manager.poll(owner, arguments.handle)
            return ToolExecutionOutput(
                content=json.dumps(result, ensure_ascii=False),
                summary=f"Terminal {result['handle'][:8]} · {result['state']}",
            )

        tools: list[tuple[str, type[BaseModel], str]] = [
            (
                "start",
                Start,
                f"Start a bounded interactive process in {backend}. This chat owns the returned handle. Requires approval. Do not send secrets.",
            ),
            (
                "input",
                Input,
                "Send text to this chat's process, including a newline if needed. Requires approval. Never send credentials.",
            ),
            (
                "terminate",
                Terminate,
                "Stop this chat's process and its children. Requires approval.",
            ),
            (
                "poll",
                Handle,
                "Read current status and the bounded recent output for this chat's terminal handle.",
            ),
            (
                "wait",
                Wait,
                "Wait up to ten seconds for this chat's process and return its status and recent output.",
            ),
        ]
        return [
            ToolDefinition(
                name=f"terminal.{name}",
                description=description,
                arguments_model=model,
                handler=handler,
                side_effect="process" if effect else "read",
                requires_approval=effect,
                requires_per_call_approval=effect,
                allows_standing_grant=False,
                source_adapter="execution.managed",
                source_revision=revision,
                availability=self._available,
            )
            for name, model, description in tools
            for effect in [name not in {"poll", "wait"}]
        ]


class Terminate(Handle):
    pass
