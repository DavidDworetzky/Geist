"""Docker-free native OS sandboxing for host workspace command execution.

Confines local shell commands to a validated workspace root using native OS
primitives when available:

- macOS (``darwin``): Seatbelt ``sandbox-exec -p <profile>`` confining writes
  to the workspace root and a per-run temp directory, restricting Mach lookups
  to an explicit CLI allowlist, denying network by default, and denying reads
  of sensitive host credential paths and ``.env`` files. Note: Seatbelt uses
  write confinement plus a sensitive-path read denylist rather than
  default-deny host reads; use Docker/Podman when full filesystem isolation is
  required.
- Linux (``linux``): ``bwrap`` (bubblewrap) with a read-only root bind,
  writable workspace bind, isolated ``/tmp``, ``--unshare-pid``,
  ``--unshare-ipc``, ``--unshare-net`` by default, masked sensitive ``$HOME``
  credential paths, and masked workspace ``.env`` / ``.env.*`` files (excluding
  ``.env.example`` / ``.env.sample`` / ``.env.template``). Fails closed when
  ``bwrap`` is unavailable.
- Windows (``win32``) / other platforms: Fails closed with clear capability
  reporting rather than running unsandboxed.

Host workspace files remain reachable inside the selected directory, so
``is_sandboxed`` is False and ``requires_per_call_approval`` is always True.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess  # nosec B404 - argv-only native OS sandbox invocation
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

from app.services.execution.base import (
    DEFAULT_COMMAND_TIMEOUT_SECONDS,
    ExecutionEnvironment,
    ExecutionResult,
    clamp_timeout,
)
from app.services.execution.capture import capture_process
from app.services.execution.hardline import detect_hardline_command
from app.services.execution.local import scrub_environment


_HOME_SENSITIVE_RELATIVE_PATHS: tuple[str, ...] = (
    ".ssh",
    ".aws",
    ".azure",
    ".gcloud",
    ".gnupg",
    ".config",
    ".docker",
    ".kube",
    ".netrc",
    ".git-credentials",
    ".gitconfig",
    ".npmrc",
    ".pypirc",
    ".pgpass",
    ".terraform.d",
    ".vault-token",
    ".bash_history",
    ".zsh_history",
    ".env",
    ".envrc",
    "Library/Keychains",
    "Library/Cookies",
)

_MACOS_ALLOWED_MACH_SERVICES: tuple[str, ...] = (
    "com.apple.system.logger",
    "com.apple.system.notification_center",
    "com.apple.system.opendirectoryd.libinfo",
    "com.apple.system.DirectoryService.libinfo_v1",
    "com.apple.bsd.dirhelper",
)

_MACOS_NETWORK_MACH_SERVICES: tuple[str, ...] = (
    "com.apple.mDNSResponder",
    "com.apple.trustd.agent",
)

_ALLOWED_ENV_TEMPLATES: frozenset[str] = frozenset(
    {
        ".env.example",
        ".env.sample",
        ".env.template",
    }
)

_ENV_WALK_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        "dist",
        "build",
        "target",
    }
)

_MAX_WORKSPACE_ENV_WALK_DIRS = 2000
_MAX_WORKSPACE_ENV_MASKS = 128


def _is_secret_env_filename(name: str) -> bool:
    """Return True for ``.env`` / ``.env.*`` secret files, excluding template examples."""
    lowered = name.lower()
    if lowered in _ALLOWED_ENV_TEMPLATES:
        return False
    return lowered == ".env" or lowered.startswith(".env.")


def _workspace_env_files(workspace_root: str) -> list[str]:
    """Discover bounded workspace ``.env`` files so Linux ``bwrap`` can mask them."""
    discovered: list[str] = []
    visited_dirs = 0
    for root, dirs, files in os.walk(workspace_root, followlinks=False):
        visited_dirs += 1
        dirs[:] = sorted(d for d in dirs if d not in _ENV_WALK_SKIP_DIRS)
        for filename in sorted(files):
            if not _is_secret_env_filename(filename):
                continue
            candidate = os.path.join(root, filename)
            if os.path.isfile(candidate):
                discovered.append(candidate)
                if len(discovered) >= _MAX_WORKSPACE_ENV_MASKS:
                    return discovered
        if visited_dirs >= _MAX_WORKSPACE_ENV_WALK_DIRS:
            break
    return discovered


def _escape_sbpl_string(value: str) -> str:
    """Escape a path string for safe embedding in a Seatbelt SBPL literal."""
    if "\x00" in value or "\n" in value or "\r" in value:
        raise ValueError("Sandbox path cannot contain NUL or newline characters")
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _path_variants(raw_path: str) -> list[str]:
    """Return both lexical and symlink-resolved forms of a path (deduplicated)."""
    variants: list[str] = []
    expanded = os.path.abspath(os.path.expanduser(raw_path))
    variants.append(expanded)
    try:
        resolved = str(Path(expanded).resolve(strict=False))
    except OSError:
        resolved = expanded
    if resolved not in variants:
        variants.append(resolved)
    return variants


def _find_macos_sandbox_exec() -> str | None:
    """Locate the macOS ``sandbox-exec`` binary."""
    default_binary = "/usr/bin/sandbox-exec"
    if os.path.isfile(default_binary) and os.access(default_binary, os.X_OK):
        return default_binary
    return shutil.which("sandbox-exec")


def _find_linux_bwrap() -> str | None:
    """Locate the Linux ``bwrap`` (bubblewrap) binary."""
    return shutil.which("bwrap")


def describe_native_sandbox_capabilities(platform_name: str | None = None) -> dict[str, Any]:
    """Report native OS sandbox availability and isolation posture for this host."""
    target_platform = (platform_name or sys.platform).lower()
    if target_platform == "darwin":
        binary = _find_macos_sandbox_exec()
        available = binary is not None
        return {
            "platform": "darwin",
            "mechanism": "seatbelt",
            "available": available,
            "binary": binary,
            "enforces_filesystem_isolation": available,
            "enforces_network_isolation": available,
            "requires_per_call_approval": True,
            "reason": None if available else "macOS sandbox-exec binary was not found",
        }
    if target_platform.startswith("linux"):
        binary = _find_linux_bwrap()
        available = binary is not None
        return {
            "platform": "linux",
            "mechanism": "bubblewrap",
            "available": available,
            "binary": binary,
            "enforces_filesystem_isolation": available,
            "enforces_network_isolation": available,
            "requires_per_call_approval": True,
            "reason": (
                None
                if available
                else "bubblewrap (bwrap) is not installed; native sandbox fails closed"
            ),
        }
    if target_platform in {"win32", "cygwin", "msys"}:
        return {
            "platform": "windows",
            "mechanism": "restricted",
            "available": False,
            "binary": None,
            "enforces_filesystem_isolation": False,
            "enforces_network_isolation": False,
            "requires_per_call_approval": True,
            "reason": (
                "Native OS filesystem sandboxing is not yet supported on Windows; "
                "use Docker/Podman or fail-closed approval mode"
            ),
        }
    return {
        "platform": target_platform,
        "mechanism": "unsupported",
        "available": False,
        "binary": None,
        "enforces_filesystem_isolation": False,
        "enforces_network_isolation": False,
        "requires_per_call_approval": True,
        "reason": f"Unsupported native sandbox platform: {target_platform}",
    }


def build_macos_seatbelt_profile(
    workspace_root: str,
    temp_dir: str,
    *,
    network: bool = False,
    home_dir: str | None = None,
) -> str:
    """Build a strict macOS Seatbelt SBPL profile for one workspace run."""
    workspace_variants = _path_variants(workspace_root)
    temp_variants = _path_variants(temp_dir)
    resolved_home = home_dir if home_dir is not None else str(Path.home())
    home_variants = _path_variants(resolved_home) if resolved_home else []

    deny_read_clauses: list[str] = []
    for base_home in home_variants:
        for rel in _HOME_SENSITIVE_RELATIVE_PATHS:
            target = os.path.join(base_home, rel)
            escaped = _escape_sbpl_string(target)
            deny_read_clauses.append(f'    (subpath "{escaped}")')
            deny_read_clauses.append(f'    (literal "{escaped}")')

    write_allow_clauses: list[str] = [
        '    (literal "/dev/null")',
        '    (literal "/dev/zero")',
        '    (literal "/dev/tty")',
        '    (regex #"^/dev/fd/")',
    ]
    for path in [*workspace_variants, *temp_variants]:
        write_allow_clauses.append(f'    (subpath "{_escape_sbpl_string(path)}")')

    mach_services = list(_MACOS_ALLOWED_MACH_SERVICES)
    if network:
        mach_services.extend(_MACOS_NETWORK_MACH_SERVICES)
    mach_allow_clauses = [f'    (global-name "{service}")' for service in mach_services]

    lines: list[str] = [
        "(version 1)",
        "(deny default)",
        "(allow process-exec)",
        "(allow process-fork)",
        "(allow signal (target self))",
        "(allow signal (target same-sandbox))",
        "(allow sysctl-read)",
        "(allow mach-lookup",
        *mach_allow_clauses,
        ")",
        "(allow ipc-posix-shm-read-data)",
        "(allow ipc-posix-shm-write-data)",
        "(allow file-read*)",
        "(deny file-read*",
        *deny_read_clauses,
        '    (regex #"/\\.env$")',
        '    (regex #"/\\.env\\.[^/]+$")',
        ")",
        "(allow file-read*",
        '    (regex #"/\\.env\\.(example|sample|template)$")',
        ")",
        "(allow file-write*",
        *write_allow_clauses,
        ")",
        "(deny file-write*",
        '    (regex #"/\\.env$")',
        '    (regex #"/\\.env\\.[^/]+$")',
        ")",
    ]
    if network:
        lines.append("(allow network*)")
    return "\n".join(lines) + "\n"


def build_linux_bwrap_args(
    workspace_root: str,
    temp_dir: str,
    command: str,
    *,
    network: bool = False,
    home_dir: str | None = None,
) -> list[str]:
    """Build ``bwrap`` (bubblewrap) argv for a Linux native-sandboxed run."""
    resolved_workspace = str(Path(workspace_root).expanduser().resolve())
    sandbox_tmp = "/tmp"  # nosec B108 - isolated bwrap tmpfs/bind mount, not host /tmp
    args: list[str] = [
        "--die-with-parent",
        "--new-session",
        "--unshare-pid",
        "--unshare-ipc",
        "--ro-bind",
        "/",
        "/",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--tmpfs",
        sandbox_tmp,
        "--bind",
        temp_dir,
        sandbox_tmp,
        "--bind",
        resolved_workspace,
        resolved_workspace,
        "--chdir",
        resolved_workspace,
        "--setenv",
        "HOME",
        sandbox_tmp,
        "--setenv",
        "TMPDIR",
        sandbox_tmp,
        "--setenv",
        "XDG_CACHE_HOME",
        sandbox_tmp,
    ]
    if not network:
        args.append("--unshare-net")

    resolved_home = home_dir if home_dir is not None else str(Path.home())
    if resolved_home:
        home_path = Path(resolved_home).expanduser().resolve(strict=False)
        for rel in _HOME_SENSITIVE_RELATIVE_PATHS:
            target = home_path / rel
            if target.is_dir():
                args.extend(["--tmpfs", str(target)])
            elif target.is_file():
                args.extend(["--ro-bind", "/dev/null", str(target)])

    for env_file in _workspace_env_files(resolved_workspace):
        args.extend(["--ro-bind", "/dev/null", env_file])

    args.extend(["--", "bash", "-c", command])
    return args


class NativeSandboxExecutionEnvironment(ExecutionEnvironment):
    """OS-native sandboxed command runner bound to a single workspace root."""

    name = "native_sandbox"

    def __init__(
        self,
        workdir: str,
        *,
        network: bool = False,
        platform_name: str | None = None,
        sandbox_binary: str | None = None,
    ) -> None:
        resolved = Path(workdir).expanduser().resolve()
        if not resolved.is_dir():
            raise ValueError(f"Sandbox workspace must be an existing directory: {workdir}")
        self.workdir = str(resolved)
        self.network = network
        self._platform_name = (platform_name or sys.platform).lower()
        self._sandbox_binary = sandbox_binary

    @property
    def is_sandboxed(self) -> bool:
        """Host workspace files are reachable, so this is host-reaching."""
        return False

    @property
    def requires_per_call_approval(self) -> bool:
        """Host-reaching native execution always requires fresh approval."""
        return True

    def command_rejection_reason(self, command: str) -> str | None:
        return detect_hardline_command(command)

    def capabilities(self) -> dict[str, Any]:
        caps = describe_native_sandbox_capabilities(self._platform_name)
        if self._sandbox_binary is not None:
            caps["binary"] = self._sandbox_binary
            caps["available"] = bool(self._sandbox_binary)
        return caps

    def is_available(self) -> bool:
        return bool(self.capabilities().get("available"))

    def describe(self) -> str:
        caps = self.capabilities()
        mechanism = caps.get("mechanism", "unknown")
        net_label = "; network enabled" if self.network else "; network disabled"
        return f"{self.name} [host-confined:{mechanism}]; workspace={self.workdir}{net_label}"

    def run(
        self,
        command: str,
        timeout_seconds: int = DEFAULT_COMMAND_TIMEOUT_SECONDS,
    ) -> ExecutionResult:
        hardline = self.command_rejection_reason(command)
        if hardline is not None:
            return ExecutionResult(
                exit_code=126,
                stdout="",
                stderr=f"BLOCKED: refusing unrecoverable command ({hardline})",
                duration_seconds=0.0,
                timed_out=False,
                blocked=True,
            )

        caps = self.capabilities()
        if not caps.get("available"):
            reason = caps.get("reason") or "Native OS sandbox is unavailable on this platform"
            return ExecutionResult(
                exit_code=126,
                stdout="",
                stderr=f"BLOCKED: {reason}",
                duration_seconds=0.0,
                timed_out=False,
                blocked=True,
            )

        binary = str(caps["binary"])
        timeout = clamp_timeout(timeout_seconds)
        started = time.monotonic()

        with tempfile.TemporaryDirectory(prefix="geist-sandbox-") as temp_dir:
            child_env = scrub_environment(dict(os.environ))
            child_env["HOME"] = temp_dir
            child_env["TMPDIR"] = temp_dir
            child_env["XDG_CACHE_HOME"] = temp_dir

            if caps["platform"] == "darwin":
                profile = build_macos_seatbelt_profile(
                    self.workdir,
                    temp_dir,
                    network=self.network,
                )
                argv = [binary, "-p", profile, "/bin/bash", "-c", command]
            elif caps["platform"] == "linux":
                bwrap_args = build_linux_bwrap_args(
                    self.workdir,
                    temp_dir,
                    command,
                    network=self.network,
                )
                argv = [binary, *bwrap_args]
            else:
                return ExecutionResult(
                    exit_code=126,
                    stdout="",
                    stderr="BLOCKED: Unsupported native sandbox platform",
                    duration_seconds=0.0,
                    blocked=True,
                )

            if sys.platform == "win32":
                return ExecutionResult(
                    exit_code=126,
                    stdout="",
                    stderr="BLOCKED: Native sandbox requires POSIX process groups",
                    duration_seconds=0.0,
                    blocked=True,
                )
            try:
                process = subprocess.Popen(  # nosec B603 - argv-only native OS sandbox
                    argv,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                    start_new_session=True,
                    cwd=self.workdir,
                    env=child_env,
                )
            except OSError as error:
                return ExecutionResult(127, "", str(error), time.monotonic() - started)

            def terminate() -> None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)

            return capture_process(process, timeout, terminate)
