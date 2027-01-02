"""Native, one-shot diffusion and video encoding. No model code or network server."""

import contextlib
import hashlib
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.runtime_config import default_data_dir
from app.services import video_loras
from app.services.media_pins import PINS


logger = logging.getLogger(__name__)

MODELS = {
    "flux-klein-4b": ("image", "FLUX.2 Klein 4B", ("flux", "flux_vae", "qwen")),
    "wan-1.3b": ("video", "Wan 2.1 T2V 1.3B", ("wan", "wan_vae", "umt5")),
}
SYSTEM = platform.system().lower()
EXE = ".exe" if SYSTEM == "windows" else ""
RUNTIME = (SYSTEM, SYSTEM + "_ffmpeg") + (("cuda",) if SYSTEM == "windows" else ())
CHUNK = 4 * 1024 * 1024
VERSION = "da36a8e"
VIDEO_NEGATIVE = (
    "static shot, still image, bright oversaturated colors, overexposed, blurry details, "
    "text, subtitles, watermark, painting, illustration, animation, worst quality, low quality, "
    "JPEG artifacts, distorted, blurry, disfigured, deformed, motionless, messy background, checkerboard, flicker"
)
_verified_lock = threading.Lock()
_verified_cache: dict[tuple[str, str, str], tuple[int, int, int]] = {}
_runtime_lock = threading.Lock()
_active_runtimes: dict[Path, int] = {}


class Prompt(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    prompt: str = Field(min_length=1, max_length=4000)
    seed: int | None = Field(
        default=None, ge=0, le=2147483647, description="Omit for a new random seed."
    )

    @field_validator("prompt", "negative_prompt", check_fields=False)
    @classmethod
    def clean(cls, value: str | None, info):
        if value is None:
            return None
        if "\0" in value or (info.field_name == "prompt" and not value.strip()):
            raise ValueError("Invalid prompt")
        if "<lora:" in value.lower():
            raise ValueError("Native adapter directives are not allowed in prompts")
        return value.strip()


class KleinOptions(Prompt):
    size: Literal["1024x1024", "768x768", "1024x768", "768x1024"] = "1024x1024"
    steps: int = Field(4, ge=1, le=50)
    sampler: Literal["euler", "dpm++2m"] = "euler"


class WanBase(Prompt):
    size: Literal["832x480", "480x832"] = "832x480"
    seconds: Literal[1, 3, 5] = 5
    steps: int = Field(28, ge=1, le=50)
    guidance: float = Field(4.0, ge=1, le=12)
    negative_prompt: str = Field(VIDEO_NEGATIVE, max_length=4000)
    sampler: Literal["euler", "dpm++2m"] = "dpm++2m"
    scheduler: Literal["simple", "discrete"] = "simple"
    flow_shift: float = Field(5.0, ge=1, le=10)


class WanOptions(WanBase):
    loras: list[video_loras.Adapter] | None = Field(
        None,
        max_length=4,
        description="Omit for saved defaults, [] to disable, or replace with up to four local adapters.",
    )


class OnlineWanOptions(WanBase):
    disable_loras: bool = Field(
        False, description="Use the saved local stack unless asked to disable it for this render."
    )


PROFILES: dict[str, type[Prompt]] = {"flux-klein-4b": KleinOptions, "wan-1.3b": WanOptions}


class Options(Prompt):
    """Transport for direct requests. Resolve against the same profiles exposed to tools."""

    negative_prompt: str | None = Field(default=None, max_length=4000)
    size: str | None = None
    steps: int | None = None
    guidance: float | None = None
    seconds: int | None = None
    sampler: str | None = None
    scheduler: str | None = None
    flow_shift: float | None = None
    loras: list[video_loras.Adapter] | None = Field(None, max_length=4)


def defaults(model: str) -> dict:
    return PROFILES[model](prompt="preview").model_dump(exclude={"prompt"})


def recipe(model: str, options: Prompt, seed: int) -> dict:
    kind = MODELS[model][0]
    resolved = PROFILES[model].model_validate(options.model_dump(exclude_none=True))
    return {
        **resolved.model_dump(exclude={"loras"}),
        **(
            {"loras": video_loras.Stack(loras=resolved.loras).model_dump()["loras"]}
            if isinstance(resolved, WanOptions) and resolved.loras
            else {}
        ),
        "model": model,
        "kind": kind,
        "seed": resolved.seed if resolved.seed is not None else seed,
        "runtime": VERSION,
        "fps": 16 if kind == "video" else None,
        "components": {k: PINS[k][2] for k in MODELS[model][2]},
    }


def root() -> Path:
    return default_data_dir() / "media"


def component(key: str) -> Path:
    return root() / "downloads" / PINS[key][2]


def supported() -> bool:
    arch = platform.machine().lower()
    return (SYSTEM == "darwin" and arch == "arm64") or (
        SYSTEM in ("linux", "windows")
        and arch in ("amd64", "x86_64")
        and shutil.which("nvidia-smi") is not None
    )


def components(model: str) -> tuple[str, ...]:
    return RUNTIME + MODELS[model][2]


def ready(model: str) -> bool:
    return (
        model in MODELS
        and supported()
        and all(
            component(k).is_file() and component(k).stat().st_size == PINS[k][1]
            for k in components(model)
        )
    )


def check(cancel: threading.Event) -> None:
    if cancel.is_set():
        raise InterruptedError("Cancelled")


def verify(path: Path, key: str, cancel: threading.Event) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(CHUNK):
            check(cancel)
            digest.update(block)
    if digest.hexdigest() != PINS[key][2]:
        raise ValueError("Component verification failed. Repair the model in Settings.")


def _file_signature(path: Path) -> tuple[int, int, int] | None:
    try:
        if path.is_symlink():
            return None
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_size, stat.st_mtime_ns, stat.st_ino)


def _verified_manifest_path() -> Path:
    return root() / "downloads" / ".verified.json"


def _load_verified_manifest() -> dict[str, list[int]]:
    manifest_path = _verified_manifest_path()
    try:
        if manifest_path.is_symlink() or not manifest_path.is_file():
            return {}
        raw = json.loads(manifest_path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    entries: dict[str, list[int]] = {}
    for entry_key, entry_val in raw.items():
        if (
            isinstance(entry_key, str)
            and isinstance(entry_val, list)
            and len(entry_val) == 3
            and all(isinstance(part, int) for part in entry_val)
        ):
            entries[entry_key] = entry_val
    return entries


def _save_verified_manifest(entries: dict[str, list[int]]) -> None:
    manifest_path = _verified_manifest_path()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(".json.tmp")
    try:
        tmp_path.write_text(json.dumps(entries, sort_keys=True), encoding="utf8")
        tmp_path.replace(manifest_path)
    except OSError:
        tmp_path.unlink(missing_ok=True)


def _record_verified(path: Path, key: str) -> None:
    signature = _file_signature(path)
    expected_size, expected_digest = PINS[key][1], PINS[key][2]
    if signature is None or signature[0] != expected_size:
        return
    cache_key = (str(path), key, expected_digest)
    with _verified_lock:
        _verified_cache[cache_key] = signature
        if path.parent == root() / "downloads":
            manifest = _load_verified_manifest()
            manifest[f"{key}:{expected_digest}"] = list(signature)
            _save_verified_manifest(manifest)


def invalidate_verified(key: str) -> None:
    expected_digest = PINS[key][2]
    target = component(key)
    with _verified_lock:
        _verified_cache.pop((str(target), key, expected_digest), None)
        manifest = _load_verified_manifest()
        manifest_key = f"{key}:{expected_digest}"
        if manifest_key in manifest:
            manifest.pop(manifest_key, None)
            _save_verified_manifest(manifest)


def ensure_verified(path: Path, key: str, cancel: threading.Event) -> None:
    """Verify a pinned component, skipping full SHA-256 hashing when its file signature is unchanged."""
    check(cancel)
    signature = _file_signature(path)
    expected_size, expected_digest = PINS[key][1], PINS[key][2]
    if signature is not None and signature[0] == expected_size:
        cache_key = (str(path), key, expected_digest)
        with _verified_lock:
            cached = _verified_cache.get(cache_key)
            if cached == signature:
                return
            if path.parent == root() / "downloads":
                manifest = _load_verified_manifest()
                persisted = manifest.get(f"{key}:{expected_digest}")
                if persisted is not None and tuple(persisted) == signature:
                    _verified_cache[cache_key] = signature
                    return
    verify(path, key, cancel)
    _record_verified(path, key)


def download(key: str, cancel: threading.Event, progress: Callable[[int], None]) -> None:
    url, size, _ = PINS[key]
    dest = component(key)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        try:
            verify(dest, key, cancel)
            _record_verified(dest, key)
            progress(size)
            return
        except ValueError:
            invalidate_verified(key)
            dest.unlink()
    part = dest.with_suffix(".part")
    offset = part.stat().st_size if part.exists() else 0
    if offset > size:
        part.unlink(missing_ok=True)
        offset = 0
    elif offset == size:
        try:
            verify(part, key, cancel)
            part.replace(dest)
            _record_verified(dest, key)
            progress(size)
            return
        except ValueError:
            part.unlink(missing_ok=True)
            offset = 0
    if offset < size:
        headers = {"Accept-Encoding": "identity"}
        if offset > 0:
            headers["Range"] = f"bytes={offset}-"
        with httpx.stream(
            "GET",
            url,
            headers=headers,
            follow_redirects=True,
            timeout=60,
        ) as response:
            response.raise_for_status()
            if response.status_code == 200:
                offset = 0
            elif (
                offset == 0
                or response.headers.get("content-range") != f"bytes {offset}-{size-1}/{size}"
            ):
                raise ValueError("Invalid download range")
            if offset > 0:
                progress(offset)
            with part.open("ab" if offset else "wb") as handle:
                for block in response.iter_bytes(CHUNK):
                    check(cancel)
                    offset += len(block)
                    if offset > size:
                        raise ValueError("Unexpected download size")
                    handle.write(block)
                    progress(offset)
    if offset < size:
        raise ValueError("Incomplete download")
    try:
        verify(part, key, cancel)
    except ValueError:
        part.unlink(missing_ok=True)
        raise
    part.replace(dest)
    _record_verified(dest, key)


def _file_sha256(path: Path, cancel: threading.Event) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(CHUNK):
            check(cancel)
            digest.update(block)
    return digest.hexdigest()


def _extract_member(
    archive: zipfile.ZipFile,
    item: zipfile.ZipInfo,
    dest: Path,
    cancel: threading.Event,
) -> None:
    """Extract an archive member safely without failing on duplicate filenames across archives."""
    fd, raw_tmp = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.")
    tmp_path = Path(raw_tmp)
    digest = hashlib.sha256()
    written = 0
    try:
        with os.fdopen(fd, "wb") as target, archive.open(item) as src:
            while block := src.read(CHUNK):
                check(cancel)
                target.write(block)
                digest.update(block)
                written += len(block)
        if dest.exists() or dest.is_symlink():
            if dest.is_symlink() or dest.is_dir():
                raise ValueError("Invalid archive extraction target")
            if (
                dest.stat().st_size == written
                and _file_sha256(dest, cancel) == digest.hexdigest()
            ):
                tmp_path.unlink(missing_ok=True)
                return
            logger.warning("Overwriting duplicate runtime archive entry %s", dest.name)
        tmp_path.chmod(0o700)
        tmp_path.replace(dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def unpack(folder: Path, cancel: threading.Event) -> None:
    # Always create a private runtime from pinned archives. Never search PATH for executables.
    for key in RUNTIME:
        source = component(key)
        verify(source, key, cancel)
        _record_verified(source, key)
        with zipfile.ZipFile(source) as archive:
            for item in archive.infolist():
                check(cancel)
                if item.is_dir():
                    continue
                name = Path(item.filename).name
                if key.endswith("_ffmpeg"):
                    if not item.filename.startswith("imageio_ffmpeg/binaries/ffmpeg-"):
                        continue
                    name = "ffmpeg" + EXE
                elif not (
                    name == "sd-cli" + EXE
                    or name.endswith((".dll", ".dylib", ".metal", ".metallib"))
                    or ".so" in name
                ):
                    continue
                if not name or name in (".", "..") or ":" in name:
                    raise ValueError("Invalid archive entry")
                _extract_member(archive, item, folder / name, cancel)


def _runtime_pins() -> dict[str, str]:
    return {key: PINS[key][2] for key in RUNTIME}


def _runtime_cache_key() -> str:
    joined = ":".join(f"{key}={PINS[key][2]}" for key in RUNTIME)
    digest = hashlib.sha256(f"{VERSION}:{SYSTEM}:{joined}".encode()).hexdigest()[:16]
    return f"{VERSION}-{digest}"


def _is_runtime_cache_valid(runtime_dir: Path, cancel: threading.Event) -> bool:
    if runtime_dir.is_symlink() or not runtime_dir.is_dir():
        return False
    marker_path = runtime_dir / ".ready.json"
    if marker_path.is_symlink() or not marker_path.is_file():
        return False
    try:
        marker = json.loads(marker_path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return False
    if not isinstance(marker, dict) or marker.get("pins") != _runtime_pins():
        return False
    files = marker.get("files")
    source_signatures = marker.get("source_signatures")
    if not isinstance(files, dict) or not files or not isinstance(source_signatures, dict):
        return False
    for filename, expected_size in files.items():
        if not isinstance(filename, str) or not isinstance(expected_size, int):
            return False
        target = runtime_dir / filename
        if target.is_symlink() or not target.is_file():
            return False
        try:
            if target.stat().st_size != expected_size:
                return False
        except OSError:
            return False
    for key in RUNTIME:
        expected_sig = source_signatures.get(key)
        current_sig = _file_signature(component(key))
        if (
            current_sig is None
            or not isinstance(expected_sig, list)
            or len(expected_sig) != 3
            or tuple(expected_sig) != current_sig
        ):
            return False
        ensure_verified(component(key), key, cancel)
    return True


def _prune_unused_runtimes_locked(runtime_root: Path, *, keep: Path) -> None:
    if not runtime_root.is_dir():
        return
    for sibling in runtime_root.iterdir():
        if sibling.name == keep.name or sibling.name.startswith(".staging-"):
            continue
        if _active_runtimes.get(sibling.resolve(), 0) > 0:
            continue
        if sibling.is_symlink() or sibling.is_file():
            sibling.unlink(missing_ok=True)
        elif sibling.is_dir():
            shutil.rmtree(sibling, ignore_errors=True)


def _release_runtime_locked(runtime_dir: Path, key: Path) -> None:
    remaining = _active_runtimes.get(key, 0) - 1
    if remaining > 0:
        _active_runtimes[key] = remaining
        return
    _active_runtimes.pop(key, None)
    runtime_root = root() / "runtime"
    if runtime_dir.parent.resolve() == runtime_root.resolve() and all(k in PINS for k in RUNTIME):
        current = runtime_root / _runtime_cache_key()
        if key != current.resolve() and current.is_dir():
            _prune_unused_runtimes_locked(runtime_root, keep=current)


def _ensure_runtime_locked(cancel: threading.Event) -> Path:
    runtime_root = root() / "runtime"
    runtime_dir = runtime_root / _runtime_cache_key()
    if _is_runtime_cache_valid(runtime_dir, cancel):
        return runtime_dir
    runtime_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=runtime_root, prefix=".staging-"))
    staging.chmod(0o700)
    try:
        unpack(staging, cancel)
        extracted_files = {
            entry.name: entry.stat().st_size
            for entry in staging.iterdir()
            if entry.is_file() and not entry.is_symlink()
        }
        source_signatures: dict[str, list[int]] = {}
        for key in RUNTIME:
            sig = _file_signature(component(key))
            if sig is not None:
                source_signatures[key] = list(sig)
        if extracted_files and len(source_signatures) == len(RUNTIME):
            (staging / ".ready.json").write_text(
                json.dumps(
                    {
                        "pins": _runtime_pins(),
                        "files": extracted_files,
                        "source_signatures": source_signatures,
                    },
                    sort_keys=True,
                ),
                encoding="utf8",
            )
        if runtime_dir.is_symlink():
            runtime_dir.unlink()
        elif runtime_dir.exists():
            shutil.rmtree(runtime_dir)
        staging.replace(runtime_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    _prune_unused_runtimes_locked(runtime_root, keep=runtime_dir)
    return runtime_dir


def ensure_runtime(cancel: threading.Event) -> Path:
    """Return a cached private runtime directory, unpacking pinned archives only on cache miss."""
    with _runtime_lock:
        return _ensure_runtime_locked(cancel)


_DEFAULT_ENSURE_RUNTIME = ensure_runtime


@contextlib.contextmanager
def _pin_runtime(runtime_dir: Path) -> Iterator[None]:
    key = runtime_dir.resolve()
    with _runtime_lock:
        _active_runtimes[key] = _active_runtimes.get(key, 0) + 1
    try:
        yield
    finally:
        with _runtime_lock:
            _release_runtime_locked(runtime_dir, key)


@contextlib.contextmanager
def _acquire_runtime(cancel: threading.Event) -> Iterator[Path]:
    """Ensure and pin a runtime directory so concurrent cache updates cannot delete it mid-use."""
    if ensure_runtime is _DEFAULT_ENSURE_RUNTIME:
        with _runtime_lock:
            runtime_dir = _ensure_runtime_locked(cancel)
            key = runtime_dir.resolve()
            _active_runtimes[key] = _active_runtimes.get(key, 0) + 1
    else:
        runtime_dir = ensure_runtime(cancel)
        key = runtime_dir.resolve()
        with _runtime_lock:
            _active_runtimes[key] = _active_runtimes.get(key, 0) + 1
    try:
        yield runtime_dir
    finally:
        with _runtime_lock:
            _release_runtime_locked(runtime_dir, key)


def worker_environment(folder: Path) -> dict[str, str]:
    # Do not pass operator credentials or provider keys to native tools.
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper()
        in {"SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR", "HOME", "PATH", "CUDA_VISIBLE_DEVICES"}
    }
    if SYSTEM == "linux":
        env["LD_LIBRARY_PATH"] = str(folder)
    elif SYSTEM == "darwin":
        env["GGML_METAL_PATH_RESOURCES"] = str(folder)
    return env


class DeviceUnavailableError(RuntimeError):
    pass


def has_text_headroom() -> bool:
    # Only reuse an already-resident text model with a full render budget free.
    # Multiple GPUs and unified memory need per-runner accounting first.
    if SYSTEM not in ("windows", "linux"):
        return False
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False
    try:
        result = subprocess.run(
            [smi, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            env=worker_environment(root()),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            timeout=4,
            check=True,
        )
        devices = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        return len(devices) == 1 and int(devices[0]) >= 16 * 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def device(folder: Path) -> str:
    """Require the selected native backend, even on machines with nvidia-smi but no Vulkan."""
    backend = {"windows": "cuda", "darwin": "metal", "linux": "vulkan"}[SYSTEM]
    # The pinned arm64 CLI advertises Metal devices as MTL0, MTL1, etc.
    device_pattern = r"(?:metal|mtl)" if SYSTEM == "darwin" else backend
    try:
        result = subprocess.run(
            [str(folder / ("sd-cli" + EXE)), "--list-devices"],
            cwd=folder,
            env=worker_environment(folder),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            timeout=30,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise DeviceUnavailableError(
            "Could not start the native GPU runtime. Check system and driver compatibility."
        ) from exc
    for line in result.stdout.decode("utf8", errors="replace").splitlines():
        name, _, description = line.partition("\t")
        if re.fullmatch(device_pattern + r"[0-9]*", name.lower()) and (
            SYSTEM == "darwin" or "nvidia" in description.lower()
        ):
            return name.lower()
    if SYSTEM == "darwin":
        raise DeviceUnavailableError(
            "Geist could not access a Metal GPU. Run Geist natively on an Apple silicon Mac "
            "with GPU access."
        )
    raise DeviceUnavailableError(
        f"No compatible {backend.upper()} GPU found. Check your graphics drivers."
    )


def check_runtime(cancel: threading.Event) -> None:
    with _acquire_runtime(cancel) as runtime_dir:
        check(cancel)
        device(runtime_dir)


# A report consists of one short diagnostic and a staged file path.
# Retain at most one path-sized fragment across pipe reads, never the full log.
_MAX_RECORD = 128 * 1024
_ADAPTER_RECORD = re.compile(
    rb"\((\d{1,9}) / (\d{1,9})\) LoRA tensors have been applied, lora_file_path = [^\r\n]*?(adapter\d{1,2}\.safetensors)"
)


class _AdapterReport:
    def __init__(self, expected: set[str]) -> None:
        self.expected = expected
        self.counts: dict[str, tuple[int, int]] = {}
        self.fragment = b""

    def feed(self, chunk: bytes) -> None:
        # CR progress updates and pipe boundaries need not coincide with lines.
        data = self.fragment + chunk
        end = 0
        for match in _ADAPTER_RECORD.finditer(data):
            name = match[3].decode()
            if name in self.expected:
                self.counts[name] = (int(match[1]), int(match[2]))
            end = match.end()
        start = max(end, data.rfind(b"\n") + 1, data.rfind(b"\r") + 1, len(data) - _MAX_RECORD)
        self.fragment = data[start:] if b"(" in data[start:] else b""

    def verify(self) -> None:
        applied = {name for name, (used, total) in self.counts.items() if used and used == total}
        if not self.expected or applied != self.expected:
            logging.getLogger(__name__).error(
                "LoRA verification failed for sd-cli %s: expected %d files, applied %d, tensor counts %s",
                VERSION,
                len(self.expected),
                len(applied),
                sorted(self.counts.values()),
            )
            raise RuntimeError("The runtime could not apply every LoRA. Check model compatibility.")


def _pipe_available(fd: int) -> int:
    # This worker is the only reader. Snapshot the buffered bytes so an
    # inherited writer cannot keep the final drain alive after sd-cli exits.
    if sys.platform == "win32":
        import _winapi
        import msvcrt

        try:
            return int(_winapi.PeekNamedPipe(msvcrt.get_osfhandle(fd), 0)[0])
        except BrokenPipeError:
            return 0

    import fcntl
    import termios
    from array import array

    pending = array("i", [0])
    fcntl.ioctl(fd, termios.FIONREAD, pending)
    return pending[0]


def execute(
    folder: Path,
    args: list[str],
    cancel: threading.Event,
    timeout: int,
    *,
    runtime_dir: Path | None = None,
) -> None:
    check(cancel)
    binary_dir = runtime_dir or folder
    report = None
    if args[0] == "sd-cli" and "--lora-model-dir" in args:
        report = _AdapterReport({p.name for p in folder.glob("adapter*.safetensors")})
    pin: contextlib.AbstractContextManager[None] = (
        _pin_runtime(runtime_dir) if runtime_dir is not None else contextlib.nullcontext()
    )
    with (
        pin,
        subprocess.Popen(
            [str(binary_dir / (args[0] + EXE)), *args[1:]],
            cwd=folder,
            env=worker_environment(binary_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE if report else subprocess.DEVNULL,
            stderr=subprocess.STDOUT if report else subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as process,
    ):
        deadline = time.monotonic() + timeout
        try:
            # Poll the direct child, not EOF. Popen closes our read handle
            # on success, failure, timeout and cancellation.
            fd = process.stdout.fileno() if process.stdout is not None else None
            while True:
                check(cancel)
                if time.monotonic() > deadline:
                    raise TimeoutError("Native worker timed out")
                finished = process.poll() is not None
                buffered = _pipe_available(fd) if fd is not None else 0
                if fd is not None and report is not None:
                    remaining = buffered
                    while remaining:
                        chunk = os.read(fd, min(remaining, 65536))
                        if not chunk:
                            break
                        report.feed(chunk)
                        remaining -= len(chunk)
                if finished:
                    break
                # Back off while idle, but let a verbose worker drain its small OS pipe.
                cancel.wait(0.001 if buffered else 0.1 if fd is not None else 0.25)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        if process.returncode:
            logger.error("Native media command %s exited with code %d", args[0], process.returncode)
            raise RuntimeError(
                f"{args[0]} failed ({process.returncode}). Check GPU memory and drivers."
            )

        if report is not None:
            report.verify()


def render(
    spec: dict,
    output: Path,
    cancel: threading.Event,
    stage: Callable[[str], None],
    *,
    workspace: int | None = None,
) -> None:
    model = spec["model"]
    if spec != recipe(
        model,
        Options.model_validate({k: spec[k] for k in PROFILES[model].model_fields if k in spec}),
        spec["seed"],
    ):
        raise ValueError("Model profile changed. Submit a new generation.")
    if shutil.disk_usage(root()).free < 5 * 1024**3:
        raise ValueError("Free at least 5 GB for native generation.")
    video = spec["kind"] == "video"
    width, height = spec["size"].split("x")
    with _acquire_runtime(cancel) as runtime_dir:
        backend = device(runtime_dir)
        weights, vae, encoder = MODELS[model][2]
        for component_key in (weights, vae, encoder):
            ensure_verified(component(component_key), component_key, cancel)
        with tempfile.TemporaryDirectory(dir=root()) as tmp:
            work_dir = Path(tmp)
            prompt = spec["prompt"]
            if spec.get("loras"):
                if workspace is None:
                    raise ValueError("Missing local workspace")
                stack = video_loras.Stack(loras=spec["loras"])
                prompt += " " + video_loras.stage(workspace, model, stack, work_dir, cancel)
            (work_dir / "prompt.txt").write_text(prompt, encoding="utf8")
            args = [
                "sd-cli",
                "--backend",
                backend,
                "-M",
                "vid_gen" if video else "img_gen",
                "--diffusion-model",
                str(component(weights)),
                "--vae",
                str(component(vae)),
                "--t5xxl" if video else "--llm",
                str(component(encoder)),
                "--prompt-file",
                "prompt.txt",
                "-W",
                width,
                "-H",
                height,
                "--seed",
                str(spec["seed"]),
                "--steps",
                str(spec["steps"]),
                "--cfg-scale",
                str(spec.get("guidance", 1)),
                "--sampling-method",
                spec["sampler"],
                "--disable-image-metadata",
                "-o",
                "frame_%03d.png" if video else "image.png",
            ]
            if spec.get("loras"):
                args.extend(["--lora-model-dir", "."])
            if video:
                args.extend(
                    [
                        "--video-frames",
                        str(spec["seconds"] * 16 + 1),
                        "--fps",
                        "16",
                        "--flow-shift",
                        str(spec["flow_shift"]),
                        "--rng",
                        "cpu",
                        "--scheduler",
                        spec["scheduler"],
                    ]
                )
                if spec["seconds"] > 1:
                    args.extend(
                        [
                            "--temporal-tiling",
                            "--extra-tiling-args",
                            "temporal_tile_frames=4,temporal_tile_overlap=1",
                        ]
                    )
                if spec["negative_prompt"]:
                    (work_dir / "negative.txt").write_text(spec["negative_prompt"], encoding="utf8")
                    args.extend(["--negative-prompt-file", "negative.txt"])
            else:
                args.extend(["--offload-to-cpu", "--vae-tiling", "--attn-type", "flash"])
            stage("generating")
            execute(work_dir, args, cancel, 3600, runtime_dir=runtime_dir)
            stage("encoding")
            output.mkdir(mode=0o700)
            if video:
                if len(list(work_dir.glob("frame_*.png"))) != spec["seconds"] * 16 + 1:
                    raise ValueError("Incomplete video frames")
                execute(
                    work_dir,
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-xerror",
                        "-framerate",
                        "16",
                        "-i",
                        "frame_%03d.png",
                        "-pix_fmt",
                        "yuv420p",
                        "-c:v",
                        "libvpx-vp9",
                        "-row-mt",
                        "1",
                        "-speed",
                        "4",
                        "-crf",
                        "22",
                        "-b:v",
                        "0",
                        str(output / "video.webm"),
                        "-pix_fmt",
                        "yuv420p",
                        "-c:v",
                        "libx264",
                        "-movflags",
                        "+faststart",
                        str(output / "video.mp4"),
                    ],
                    cancel,
                    600,
                    runtime_dir=runtime_dir,
                )
                source = sorted(work_dir.glob("frame_*.png"))[0]
            else:
                source = output / "image.png"
                (work_dir / "image.png").replace(source)
            execute(
                work_dir,
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-xerror",
                    "-i",
                    str(source),
                    "-vf",
                    "scale=384:-2",
                    "-frames:v",
                    "1",
                    str(output / "poster.jpg"),
                ],
                cancel,
                60,
                runtime_dir=runtime_dir,
            )
