"""Config-driven selection of the tool execution backend.

Environment variables (all optional):

- ``GEIST_EXEC_BACKEND``: ``auto`` (default when unset) | ``docker`` |
  ``podman`` | ``local`` | ``sandbox`` | ``off``. When unset or ``auto``, Geist
  probes for a local Docker or Podman runtime and enables the hardened container
  sandbox if one is available and responding; otherwise execution falls back to
  host ``local`` execution (with per-call approval) rather than failing closed.
  Set ``off``/``none``/``disabled``/``false``/``0`` to disable execution even
  when a container runtime is installed. ``podman`` is the docker backend pinned
  to the podman CLI — same sandbox hardening, daemonless runtime. ``sandbox``
  (also ``native_sandbox``/``native``) selects OS-native workspace sandboxing.
- ``GEIST_EXEC_RUNTIME``: pin the container runtime CLI (a PATH name like
  ``podman`` or an absolute binary path), mirroring Hermes-agent's
  ``HERMES_DOCKER_BINARY``. When the pinned runtime is missing, sandbox
  execution is unavailable rather than silently using another runtime.
- ``GEIST_EXEC_DOCKER_IMAGE``: sandbox image (default ``python:3.11-slim``).
- ``GEIST_EXEC_DOCKER_NETWORK``: ``1``/``true`` to give the sandbox network
  access (default: no network). Networked commands require per-call approval.
- ``GEIST_EXEC_WORKSPACE``: host directory. For the docker backend this is
  bind-mounted at /workspace and makes the environment host-reaching (the
  tool then requires per-call approval); for the local backend it is the working
  directory.
- ``GEIST_EXEC_PERSISTENT``: ``1``/``true`` to keep one long-lived sandbox
  container per chat session (docker backend only), so filesystem state
  survives between calls for legacy execution clients. Chat coding tools always
  share a session so file operations and terminal commands see the same files.
- ``GEIST_EXEC_SESSION_TTL_SECONDS``: idle lifetime for persistent session
  containers (default 1800).
- ``GEIST_EXEC_MAX_SESSIONS``: maximum tracked persistent sessions (default 8,
  maximum 64). Temporary containers self-expire after 24 hours even after a crash.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

from app.services.execution import docker as docker_backend
from app.services.execution.base import ExecutionEnvironment
from app.services.execution.docker import (
    DEFAULT_IMAGE,
    DockerExecutionEnvironment,
    find_container_runtime,
)
from app.services.execution.local import LocalExecutionEnvironment
from app.services.execution.sandbox import NativeSandboxExecutionEnvironment


if TYPE_CHECKING:
    from app.services.execution.session import DockerSessionManager


logger = logging.getLogger(__name__)

_TRUE_VALUES = {"1", "true", "yes", "on"}
_DISABLED_BACKENDS = {"0", "false", "no", "off", "none", "disabled"}


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in _TRUE_VALUES


def is_container_runtime_ready(runtime_preference: str | None = None) -> bool:
    """Return True when a Docker/Podman CLI is installed and its daemon responds."""
    runtime = find_container_runtime(runtime_preference)
    if runtime is None:
        return False
    return docker_backend.is_container_daemon_responsive(runtime)


def configured_workspace_root() -> str | None:
    roots = [
        str(Path(value).expanduser().resolve())
        for name in ("GEIST_WORKSPACE_ROOT", "GEIST_EXEC_WORKSPACE")
        if (value := os.getenv(name, "").strip())
    ]
    if len(set(roots)) > 1:
        raise ValueError(
            "GEIST_WORKSPACE_ROOT and GEIST_EXEC_WORKSPACE must identify the same workspace"
        )
    if roots and not Path(roots[0]).is_dir():
        raise ValueError("The configured workspace root must be an existing directory")
    return roots[0] if roots else None


def create_execution_environment() -> ExecutionEnvironment | None:
    """Build the execution backend, preferring a container sandbox with host fallback."""
    backend = os.getenv("GEIST_EXEC_BACKEND", "").strip().lower()
    if backend in _DISABLED_BACKENDS:
        return None

    workspace = configured_workspace_root()
    if backend in ("", "auto"):
        runtime_preference = os.getenv("GEIST_EXEC_RUNTIME", "").strip() or None
        runtime_path = find_container_runtime(runtime_preference)
        if runtime_path is not None and docker_backend.is_container_daemon_responsive(runtime_path):
            env = DockerExecutionEnvironment(
                image=os.getenv("GEIST_EXEC_DOCKER_IMAGE", "").strip() or DEFAULT_IMAGE,
                network=_env_flag("GEIST_EXEC_DOCKER_NETWORK"),
                workspace=workspace,
                runtime_path=runtime_path,
                runtime_preference=runtime_preference,
                require_running_daemon=True,
            )
            logger.info("Auto-detected container execution backend (%s)", env.describe())
            return env
        if runtime_path is None:
            logger.info(
                "No container runtime (docker/podman) found on PATH; "
                "falling back to local host execution"
            )
        else:
            logger.info(
                "Container runtime %s is not responding; falling back to local host execution",
                runtime_path,
            )
        return LocalExecutionEnvironment(workdir=workspace)

    if backend in ("docker", "podman"):
        runtime_preference = os.getenv("GEIST_EXEC_RUNTIME", "").strip() or None
        if backend == "podman" and runtime_preference is None:
            runtime_preference = "podman"
        return DockerExecutionEnvironment(
            image=os.getenv("GEIST_EXEC_DOCKER_IMAGE", "").strip() or DEFAULT_IMAGE,
            network=_env_flag("GEIST_EXEC_DOCKER_NETWORK"),
            workspace=workspace,
            runtime_preference=runtime_preference,
        )
    if backend == "local":
        return LocalExecutionEnvironment(workdir=workspace)
    if backend in ("sandbox", "native_sandbox", "native"):
        if not workspace:
            logger.warning(
                "GEIST_EXEC_BACKEND=%s requires a configured workspace root; "
                "native sandbox disabled until a workspace is selected",
                backend,
            )
            return None
        return NativeSandboxExecutionEnvironment(
            workdir=workspace,
            network=_env_flag("GEIST_EXEC_SANDBOX_NETWORK"),
        )
    logger.warning(
        "Unknown GEIST_EXEC_BACKEND %r; tool execution disabled "
        "(valid: auto, docker, podman, local, sandbox, off)",
        backend,
    )
    return None


def create_session_manager(
    environment: ExecutionEnvironment | None, *, required: bool = False
) -> DockerSessionManager | None:
    """Build the persistent-session manager when configured (docker only)."""
    if not required and not _env_flag("GEIST_EXEC_PERSISTENT"):
        return None
    if not isinstance(environment, DockerExecutionEnvironment):
        if environment is not None:
            logger.warning(
                "GEIST_EXEC_PERSISTENT requires the docker backend; " "persistent sessions disabled"
            )
        return None
    from app.services.execution.session import (
        DEFAULT_SESSION_TTL_SECONDS,
        DockerSessionManager,
    )

    try:
        ttl = float(os.getenv("GEIST_EXEC_SESSION_TTL_SECONDS") or DEFAULT_SESSION_TTL_SECONDS)
        limit = int(os.getenv("GEIST_EXEC_MAX_SESSIONS") or "8")
        return DockerSessionManager(environment, ttl_seconds=ttl, max_sessions=limit)
    except ValueError:
        logger.warning("Invalid persistent session limits; using one-shot execution")
        return None
