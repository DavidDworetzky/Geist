"""Native tool execution backends.

Pluggable environments for running agent-issued shell commands, modeled on
Hermes-agent's ``tools/environments`` layer: one abstract interface, a
hardened Docker sandbox, and an unsandboxed local fallback. Backend selection
is config-driven via ``GEIST_EXEC_BACKEND`` (unset/``auto`` prefers a container
sandbox when available and falls back to host ``local`` execution; ``off``
disables execution).

Mount-free, network-disabled Docker can run without per-call approval. Host or
network access requires fresh approval that standing grants cannot waive.
"""

from app.services.execution.base import ExecutionEnvironment, ExecutionResult
from app.services.execution.docker import DockerExecutionEnvironment
from app.services.execution.factory import (
    create_execution_environment,
    create_session_manager,
)
from app.services.execution.local import LocalExecutionEnvironment
from app.services.execution.sandbox import (
    NativeSandboxExecutionEnvironment,
    describe_native_sandbox_capabilities,
)


__all__ = [
    "DockerExecutionEnvironment",
    "ExecutionEnvironment",
    "ExecutionResult",
    "LocalExecutionEnvironment",
    "NativeSandboxExecutionEnvironment",
    "create_execution_environment",
    "create_session_manager",
    "describe_native_sandbox_capabilities",
]
