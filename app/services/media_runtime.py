"""Native, one-shot diffusion and video encoding. No model code or network server."""

import hashlib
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
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.runtime_config import default_data_dir
from app.services import video_loras
from app.services.media_pins import PINS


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
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            check(cancel)
            digest.update(block)
    if digest.hexdigest() != PINS[key][2]:
        raise ValueError("Component verification failed. Repair the model in Settings.")


def download(key: str, cancel: threading.Event, progress: Callable[[int], None]) -> None:
    url, size, _ = PINS[key]
    dest = component(key)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        try:
            verify(dest, key, cancel)
            progress(size)
            return
        except ValueError:
            dest.unlink()
    part = dest.with_suffix(".part")
    offset = part.stat().st_size if part.exists() else 0
    if offset < size:
        with httpx.stream(
            "GET",
            url,
            headers={"Range": f"bytes={offset}-", "Accept-Encoding": "identity"},
            follow_redirects=True,
            timeout=60,
        ) as response:
            response.raise_for_status()
            if response.status_code == 200:
                offset = 0
            elif response.headers.get("content-range") != f"bytes {offset}-{size-1}/{size}":
                raise ValueError("Invalid download range")
            with part.open("ab" if offset else "wb") as f:
                for block in response.iter_bytes(CHUNK):
                    check(cancel)
                    offset += len(block)
                    if offset > size:
                        raise ValueError("Unexpected download size")
                    f.write(block)
                    progress(offset)
    try:
        verify(part, key, cancel)
    except ValueError:
        part.unlink()
        raise
    part.replace(dest)


def unpack(folder: Path, cancel: threading.Event) -> None:
    # Always create a private runtime from pinned archives. Never search PATH for executables.
    for key in RUNTIME:
        source = component(key)
        verify(source, key, cancel)
        with zipfile.ZipFile(source) as archive:
            for item in archive.infolist():
                check(cancel)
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
                if item.is_dir() or not name or name in (".", "..") or ":" in name:
                    raise ValueError("Invalid archive entry")
                dest = folder / name
                with archive.open(item) as src, dest.open("xb") as target:
                    shutil.copyfileobj(src, target, CHUNK)
                dest.chmod(0o700)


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
        devices = result.stdout.splitlines()
        return len(devices) == 1 and int(devices[0]) >= 16 * 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def device(folder: Path) -> str:
    """Require the selected native backend, even on machines with nvidia-smi but no Vulkan."""
    backend = {"windows": "cuda", "darwin": "metal", "linux": "vulkan"}[SYSTEM]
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
        if re.fullmatch(backend + r"[0-9]*", name.lower()) and (
            SYSTEM == "darwin" or "nvidia" in description.lower()
        ):
            return name.lower()
    raise DeviceUnavailableError(
        f"No compatible {backend.upper()} GPU found. Check your graphics drivers."
    )


def check_runtime(cancel: threading.Event) -> None:
    with tempfile.TemporaryDirectory(dir=root()) as tmp:
        folder = Path(tmp)
        unpack(folder, cancel)
        check(cancel)
        device(folder)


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


def execute(folder: Path, args: list[str], cancel: threading.Event, timeout: int) -> None:
    check(cancel)
    report = None
    if args[0] == "sd-cli" and "--lora-model-dir" in args:
        report = _AdapterReport({p.name for p in folder.glob("adapter*.safetensors")})
    with subprocess.Popen(
        [str(folder / (args[0] + EXE)), *args[1:]],
        cwd=folder,
        env=worker_environment(folder),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE if report else subprocess.DEVNULL,
        stderr=subprocess.STDOUT if report else subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as process:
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
            logging.getLogger(__name__).error(
                "Native media command %s exited with code %d", args[0], process.returncode
            )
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
    with tempfile.TemporaryDirectory(dir=root()) as tmp:
        folder = Path(tmp)
        unpack(folder, cancel)
        backend = device(folder)
        weights, vae, encoder = MODELS[model][2]
        for k in (weights, vae, encoder):
            verify(component(k), k, cancel)
        prompt = spec["prompt"]
        if spec.get("loras"):
            if workspace is None:
                raise ValueError("Missing local workspace")
            stack = video_loras.Stack(loras=spec["loras"])
            prompt += " " + video_loras.stage(workspace, model, stack, folder, cancel)
        (folder / "prompt.txt").write_text(prompt, encoding="utf8")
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
                (folder / "negative.txt").write_text(spec["negative_prompt"], encoding="utf8")
                args.extend(["--negative-prompt-file", "negative.txt"])
        else:
            args.extend(["--offload-to-cpu", "--vae-tiling", "--attn-type", "flash"])
        stage("generating")
        execute(folder, args, cancel, 3600)
        stage("encoding")
        output.mkdir(mode=0o700)
        if video:
            if len(list(folder.glob("frame_*.png"))) != spec["seconds"] * 16 + 1:
                raise ValueError("Incomplete video frames")
            execute(
                folder,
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
            )
            source = sorted(folder.glob("frame_*.png"))[0]
        else:
            source = output / "image.png"
            (folder / "image.png").replace(source)
        execute(
            folder,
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
        )
