"""Native, one-shot diffusion and video encoding. No model code or network server."""

import hashlib
import os
import platform
import shutil
import subprocess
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


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    prompt: str = Field(min_length=1, max_length=4000)
    negative_prompt: str = Field(default="", max_length=4000)
    size: str | None = None
    seed: int | None = Field(default=None, ge=0, le=2147483647)
    steps: int | None = Field(default=None, ge=1, le=50)
    guidance: float | None = Field(default=None, ge=1, le=12)
    seconds: Literal[1, 3, 5] | None = None

    @field_validator("prompt", "negative_prompt")
    @classmethod
    def clean(cls, value: str, info):
        if "\0" in value or (info.field_name == "prompt" and not value.strip()):
            raise ValueError("Invalid prompt")
        return value.strip()


SIZES = {"image": ["1024x1024", "768x768", "1024x768", "768x1024"], "video": ["832x480", "480x832"]}


def recipe(model: str, options: Options, seed: int) -> dict:
    kind = MODELS[model][0]
    video = kind == "video"
    size = options.size or SIZES[kind][0]
    if size not in SIZES[kind] or (
        not video
        and (options.seconds or options.negative_prompt or options.guidance not in (None, 1))
    ):
        raise ValueError("Unsupported settings for this model")
    return {
        **options.model_dump(),
        "model": model,
        "kind": kind,
        "size": size,
        "seed": options.seed if options.seed is not None else seed,
        "steps": options.steps or (30 if video else 4),
        "guidance": options.guidance or (6 if video else 1),
        "seconds": (options.seconds or 5) if video else None,
        "runtime": VERSION,
        "sampler": "euler",
        "fps": 16 if video else None,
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


def execute(folder: Path, args: list[str], cancel: threading.Event, timeout: int) -> None:
    check(cancel)
    # Do not pass operator credentials or provider keys to native tools.
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper()
        in {"SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR", "HOME", "PATH", "CUDA_VISIBLE_DEVICES"}
    }
    if SYSTEM == "linux":
        env["LD_LIBRARY_PATH"] = str(folder)
    with subprocess.Popen(
        [str(folder / (args[0] + EXE)), *args[1:]],
        cwd=folder,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as process:
        deadline = time.monotonic() + timeout
        try:
            while process.poll() is None:
                if cancel.wait(0.25):
                    raise InterruptedError("Cancelled")
                if time.monotonic() > deadline:
                    raise TimeoutError("Native worker timed out")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        if process.returncode:
            raise RuntimeError(
                f"{args[0]} failed ({process.returncode}). Check GPU memory and drivers."
            )


def render(spec: dict, output: Path, cancel: threading.Event, stage: Callable[[str], None]) -> None:
    model = spec["model"]
    if spec != recipe(model, Options(**{k: spec[k] for k in Options.model_fields}), spec["seed"]):
        raise ValueError("Model profile changed. Submit a new generation.")
    if shutil.disk_usage(root()).free < 5 * 1024**3:
        raise ValueError("Free at least 5 GB for native generation.")
    video = spec["kind"] == "video"
    width, height = spec["size"].split("x")
    with tempfile.TemporaryDirectory(dir=root()) as tmp:
        folder = Path(tmp)
        unpack(folder, cancel)
        weights, vae, encoder = MODELS[model][2]
        for k in (weights, vae, encoder):
            verify(component(k), k, cancel)
        (folder / "prompt.txt").write_text(spec["prompt"], encoding="utf8")
        args = [
            "sd-cli",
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
            str(spec["guidance"]),
            "--sampling-method",
            "euler",
            "--disable-image-metadata",
            "--offload-to-cpu",
            "--vae-tiling",
            "--attn-type",
            "flash",
            "-o",
            "frame_%03d.png" if video else "image.png",
        ]
        if video:
            args.extend(
                [
                    "--video-frames",
                    str(spec["seconds"] * 16 + 1),
                    "--fps",
                    "16",
                    "--flow-shift",
                    "3.0",
                ]
            )
            if spec["negative_prompt"]:
                (folder / "negative.txt").write_text(spec["negative_prompt"], encoding="utf8")
                args.extend(["--negative-prompt-file", "negative.txt"])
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
