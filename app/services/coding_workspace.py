"""A shared file/terminal workspace for one execution environment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from adapters import workspace_file_adapter
from adapters.workspace_file_adapter import WorkspaceFileAdapter
from agents.models.tool_calling import ToolContext
from app.services.execution.base import ExecutionEnvironment, ExecutionResult
from app.services.execution.docker import DockerExecutionEnvironment
from app.services.execution.factory import configured_workspace_root, create_session_manager
from app.services.execution.local import LocalExecutionEnvironment
from app.services.execution.sandbox import NativeSandboxExecutionEnvironment
from app.services.workspace_root_service import validate_workspace_root


class WorkspaceOperationError(RuntimeError):
    """Safe, actionable workspace error that may be returned to the model."""


class CodingWorkspace:
    def __init__(self, environment: ExecutionEnvironment | None) -> None:
        self.environment = environment
        root = configured_workspace_root()
        if isinstance(environment, DockerExecutionEnvironment) and environment.workspace != root:
            raise ValueError(
                "Construct the execution environment with the configured workspace root"
            )
        if isinstance(environment, LocalExecutionEnvironment) and environment.workdir != root:
            raise ValueError(
                "Construct the execution environment with the configured workspace root"
            )
        if (
            isinstance(environment, NativeSandboxExecutionEnvironment)
            and environment.workdir != root
        ):
            raise ValueError(
                "Construct the execution environment with the configured workspace root"
            )
        self.files = WorkspaceFileAdapter(root) if root else None
        self.sessions = None
        self.namespace = ""
        if isinstance(environment, DockerExecutionEnvironment):
            self.sessions = create_session_manager(environment, required=True)
            config = json.dumps(
                [environment.image, environment.workspace, environment.network, "readonly-v1"]
            )
            self.namespace = hashlib.sha256(config.encode()).hexdigest()[:16]

    @property
    def available(self) -> bool:
        return self.sessions is not None or self.files is not None

    def is_available_for(self, context: ToolContext | None = None) -> bool:
        """Return True when either a static workspace/session or a valid per-chat host root is active."""
        if context is not None and context.workspace_root:
            try:
                validate_workspace_root(context.workspace_root)
                return True
            except ValueError:
                return False
        return self.available

    @property
    def requires_per_call_approval(self) -> bool:
        return self.sessions is None or bool(
            isinstance(self.environment, DockerExecutionEnvironment)
            and self.environment.has_host_access
        )

    def requires_per_call_approval_for(self, context: ToolContext | None = None) -> bool:
        if context is not None and context.workspace_root:
            return True
        return self.requires_per_call_approval

    def uses_native_sandbox_for(self, context: ToolContext | None = None) -> bool:
        """Return True when terminal execution for ``context`` runs in NativeSandboxExecutionEnvironment."""
        if context is None or not context.workspace_root:
            return False
        try:
            resolved_root = validate_workspace_root(context.workspace_root)
        except ValueError:
            return False
        return not (
            isinstance(self.environment, DockerExecutionEnvironment)
            and self.environment.workspace == resolved_root
        )

    def scope(self, context: ToolContext) -> str:
        identity = (
            context.coding_workspace_id
            or f"workspace-{context.workspace_id}-chat-{context.chat_id or context.run_id}"
        )
        return f"{self.namespace}-{identity}"

    def _adapter_for_context(self, context: ToolContext) -> WorkspaceFileAdapter | None:
        if context.workspace_root:
            try:
                return WorkspaceFileAdapter(context.workspace_root)
            except ValueError as error:
                raise WorkspaceOperationError(str(error)) from error
        return self.files

    def file_operation(
        self, context: ToolContext, operation: str, arguments: dict[str, Any]
    ) -> Any:
        if operation not in {"list_files", "read_file", "search_text", "write_file", "edit_file"}:
            raise ValueError("Unsupported workspace operation")

        # Per-chat host workspace roots always operate directly on the bound
        # host directory rather than a mountless container tmpfs.
        if context.workspace_root:
            adapter = self._adapter_for_context(context)
            assert adapter is not None
            return getattr(adapter, operation)(**arguments)

        if self.sessions is None:
            if self.files is None:
                raise WorkspaceOperationError(
                    "Select a workspace folder or GEIST_WORKSPACE_ROOT to use host file tools."
                )
            return getattr(self.files, operation)(**arguments)
        # Send the same standard-library adapter over stdin; large edits never
        # become shell arguments, and model input is decoded strictly as JSON.
        source = Path(workspace_file_adapter.__file__).read_text(encoding="utf-8")
        payload = json.dumps({"operation": operation, "arguments": arguments})
        source += "\nimport json\nrequest = json.loads(" + repr(payload) + ")\n"
        source += "print(json.dumps(getattr(WorkspaceFileAdapter('/workspace'), request['operation'])(**request['arguments'])))\n"
        result = self.sessions.run_in_session(
            self.scope(context), "python -", input_text=source, output_limit=1_500_000
        )
        if result.exit_code == 127:
            raise WorkspaceOperationError(
                "Workspace file tools require Python in GEIST_EXEC_DOCKER_IMAGE; use a Python-capable image."
            )
        if result.exit_code != 0 or result.truncated:
            raise WorkspaceOperationError(
                "Workspace operation failed. Check the sandbox configuration, file path and output size."
            )
        return json.loads(result.stdout)

    def _execution_environment_for_context(
        self, context: ToolContext
    ) -> ExecutionEnvironment | None:
        if context.workspace_root:
            resolved_root = validate_workspace_root(context.workspace_root)
            if (
                isinstance(self.environment, DockerExecutionEnvironment)
                and self.environment.workspace == resolved_root
            ):
                return self.environment
            if (
                isinstance(self.environment, NativeSandboxExecutionEnvironment)
                and self.environment.workdir == resolved_root
            ):
                return self.environment
            return NativeSandboxExecutionEnvironment(workdir=resolved_root)
        return self.environment

    def run(self, context: ToolContext, command: str, timeout_seconds: int) -> ExecutionResult:
        try:
            environment = self._execution_environment_for_context(context)
        except ValueError:
            # The bound workspace root was moved or deleted after it was selected.
            return ExecutionResult(
                exit_code=126,
                stdout="",
                stderr="BLOCKED: The selected workspace folder is no longer available.",
                duration_seconds=0.0,
                blocked=True,
            )
        if environment is None:
            raise RuntimeError("Terminal execution is not configured")
        if environment is self.environment and self.sessions:
            return self.sessions.run_in_session(self.scope(context), command, timeout_seconds)
        return environment.run(command, timeout_seconds)
