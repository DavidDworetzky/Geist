"""Device-local adapter library. Only the native worker sees paths."""

import errno
import hashlib
import json
import logging
import math
import os
import re
import shutil
import struct
import tempfile
import threading
from pathlib import Path
from typing import BinaryIO

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.runtime_config import default_data_dir


MODEL = "wan-1.3b"
MAX_FILE = 2 * 1024**3
MAX_HEADER = 4 * 1024**2
CHUNK = 4 * 1024**2
_lock = threading.RLock()


def settings_error(local_library: bool) -> str:
    disable = '{"loras": []}' if local_library else '{"disable_loras": true}'
    return f"Invalid or unavailable video settings. Check the arguments or use {disable} to disable LoRAs for this render."


class Adapter(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(pattern=r"^[0-9a-f]{64}$")
    weight: float = Field(1.0, ge=-2, le=2, allow_inf_nan=False)


class Stack(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    loras: list[Adapter] = Field(default_factory=list, max_length=4)

    @model_validator(mode="after")
    def unique(self):
        if len({a.id for a in self.loras}) != len(self.loras):
            raise ValueError("Choose each LoRA once")
        if any(a.weight == 0 for a in self.loras):
            raise ValueError("Remove the LoRA instead of setting its strength to zero")
        return self


class Entry(BaseModel):
    id: str = Field(pattern=r"^[0-9a-f]{64}$")
    name: str = Field(min_length=1, max_length=80)
    size: int


class Library(BaseModel):
    entries: list[Entry] = Field(default_factory=list)
    defaults: Stack = Field(default_factory=Stack)

    def resolve(self, requested: list[Adapter] | None) -> list[Adapter]:
        stack = self.defaults if requested is None else Stack(loras=requested)
        known = {e.id for e in self.entries}
        if any(a.id not in known for a in stack.loras):
            raise AdapterUnavailableError(
                "LoRA unavailable. Import the original file again or change the stack."
            )
        return stack.loras


def directory(workspace: int, model: str) -> Path:
    if model != MODEL:
        raise ValueError("Unsupported video model")
    return default_data_dir() / "media" / "loras" / str(int(workspace)) / model


class AdapterUnavailableError(ValueError):
    """A selected adapter has been removed since it was selected."""


class AdapterTooLargeError(ValueError):
    """The import exceeds the per-file size limit."""


class LibraryUnavailableError(ValueError):
    pass


def library(workspace: int, model: str = MODEL, *, display_only: bool = False) -> Library:
    path = directory(workspace, model) / "library.json"
    try:
        return Library.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return Library()
    except (OSError, ValueError) as exc:
        logging.getLogger(__name__).warning("Cannot read LoRA library (%s)", type(exc).__name__)
        if display_only:
            return Library()
        raise LibraryUnavailableError(
            "Cannot read the LoRA library. Check local storage or disable LoRAs."
        ) from None


def save(folder: Path, data: Library) -> None:
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = None
    try:
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False) as tmp:
            path = Path(tmp.name)
            tmp.write(data.model_dump_json().encode())
            tmp.flush()
            os.fsync(tmp.fileno())
        path.replace(folder / "library.json")
        path = None
    finally:
        if path is not None:
            path.unlink(missing_ok=True)
    if os.name == "posix":
        # The rename has committed. Some filesystems do not support directory fsync.
        try:
            fd = os.open(folder, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError as exc:
            logging.getLogger(__name__).warning("LoRA directory sync failed (errno %s)", exc.errno)


def set_defaults(workspace: int, model: str, stack: Stack) -> Library:
    with _lock:
        data = library(workspace, model)
        data.resolve(stack.loras)
        data.defaults = stack
        save(directory(workspace, model), data)
        return data


def remove(workspace: int, model: str, identifier: str) -> Library:
    with _lock:
        data = library(workspace, model)
        entry = next((e for e in data.entries if e.id == identifier), None)
        if entry is None:
            raise LookupError("Unknown LoRA")
        previous = data.model_copy(deep=True)
        data.entries.remove(entry)
        data.defaults.loras = [a for a in data.defaults.loras if a.id != identifier]
        folder = directory(workspace, model)
        save(folder, data)
        try:
            (folder / (entry.id + ".safetensors")).unlink(missing_ok=True)
        except OSError:
            # A locked adapter must stay discoverable so the operator can retry.
            save(folder, previous)
            raise
        return data


def _unique_fields(items: list[tuple]) -> dict:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate safetensors fields")
    return result


# Normalize supported Wan and Diffusers names to the pinned CLI's native keys.
_TARGET = re.compile(
    r"(?:(?:base_model\.model\.)?(?:model\.diffusion_model\.|diffusion_model\.|transformer\.)?)"
    r"blocks\.(\d{1,2})\.(self_attn\.[qkvo]|cross_attn\.[qkvo]|ffn\.[02]|"
    r"attn[12]\.to_(?:[qkv]|out\.0)|ffn\.net\.(?:0\.proj|2))\."
    r"(lora_down\.weight|lora_up\.weight|lora_[AB](?:\.default)?\.weight|alpha)"
)


def _canonical(key: str) -> tuple[str, str, str]:
    match = _TARGET.fullmatch(key)
    if not match or int(match[1]) >= 30:
        raise ValueError("Expected Wan 2.1 1.3B attention or feed-forward LoRA tensors")
    block, layer, suffix = match.groups()
    layer = layer.replace("attn1.to_", "self_attn.").replace("attn2.to_", "cross_attn.")
    layer = (
        layer.replace("out.0", "o").replace("ffn.net.0.proj", "ffn.0").replace("ffn.net.2", "ffn.2")
    )
    if suffix.startswith("lora_A"):
        suffix = "lora_down.weight"
    elif suffix.startswith("lora_B"):
        suffix = "lora_up.weight"
    return f"model.diffusion_model.blocks.{int(block)}.{layer}", layer, suffix


def validate(stream: BinaryIO, size: int) -> bytes:
    """Check every key, dimension and byte span before the native parser runs."""
    raw = stream.read(8)
    length = int.from_bytes(raw, "little")
    if len(raw) != 8 or not 0 < length <= min(MAX_HEADER, size - 8):
        raise ValueError("Invalid safetensors header")
    try:
        header = json.loads(stream.read(length).decode("utf8"), object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid safetensors JSON") from exc
    if not isinstance(header, dict) or len(header) > 1000:
        raise ValueError("Invalid LoRA tensor count")
    header.pop("__metadata__", None)
    result = {}
    spans = []
    pairs: dict[str, dict[str, int]] = {}
    for key, tensor in header.items():
        base, layer, suffix = _canonical(key)
        name = base + "." + suffix
        if name in result or not isinstance(tensor, dict):
            raise ValueError("Invalid or duplicate LoRA tensor")
        dtype, shape, offsets = (tensor.get(k) for k in ("dtype", "shape", "data_offsets"))
        if (
            dtype not in ("F16", "BF16", "F32")
            or not isinstance(shape, list)
            or len(shape) > 2
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(type(i) is int and 0 <= i <= MAX_FILE for i in shape + offsets)
        ):
            raise ValueError("Invalid tensor layout")
        start, end = offsets
        if end - start != math.prod(shape) * (4 if dtype == "F32" else 2):
            raise ValueError("Invalid tensor size")
        spans.append((start, end))
        pair = pairs.setdefault(base, {})
        if suffix == "alpha":
            if shape not in ([], [1]):
                raise ValueError("Invalid LoRA alpha")
        else:
            down = suffix == "lora_down.weight"
            width = 8960 if layer == ("ffn.2" if down else "ffn.0") else 1536
            if len(shape) != 2 or shape[int(down)] != width or not 1 <= shape[int(not down)] <= 512:
                raise ValueError("LoRA dimensions do not match Wan 2.1 1.3B")
            pair[suffix] = shape[int(not down)]
        result[name] = {"dtype": dtype, "shape": shape, "data_offsets": offsets}
    if not pairs or any(len(pair) != 2 or len(set(pair.values())) != 1 for pair in pairs.values()):
        raise ValueError("LoRA needs matching down and up tensors")
    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise ValueError("Invalid tensor offsets")
        cursor = end
    if cursor + 8 + length != size:
        raise ValueError("Truncated or oversized LoRA")
    canonical = json.dumps(result, separators=(",", ":")).encode()
    canonical += b" " * (-len(canonical) % 8)
    return struct.pack("<Q", len(canonical)) + canonical


def import_file(workspace: int, model: str, name: str, source: BinaryIO) -> Library:
    folder = directory(workspace, model)
    folder.mkdir(exist_ok=True, parents=True, mode=0o700)
    if not re.fullmatch(r"[\w .()+-]{1,80}", name) or not name.strip():
        raise ValueError("Use a short LoRA name with letters, numbers, spaces or punctuation")
    # Multipart uploads are already spooled. Check the destination before making a second copy.
    if source.seekable():
        start = source.tell()
        remaining = source.seek(0, os.SEEK_END) - start
        source.seek(start)
        if remaining > MAX_FILE:
            raise AdapterTooLargeError("LoRA exceeds 2 GiB")
        if remaining > shutil.disk_usage(folder).free:
            raise OSError(errno.ENOSPC, "Insufficient space for the LoRA copy")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / "upload"
        size = 0
        digest = hashlib.sha256()
        with path.open("wb") as out:
            while block := source.read(CHUNK):
                size += len(block)
                if size > MAX_FILE:
                    raise AdapterTooLargeError("LoRA exceeds 2 GiB")
                digest.update(block)
                out.write(block)
        with path.open("rb") as stream:
            validate(stream, size)
        identifier = digest.hexdigest()
        with _lock:
            data = library(workspace, model)
            known = next((e for e in data.entries if e.id == identifier), None)
            if known and known.name != name.strip():
                raise ValueError("This LoRA is already in the library under a different name.")
            if not known:
                if len(data.entries) >= 64:
                    raise ValueError("The model library already contains 64 LoRAs")
                data.entries.append(Entry(id=identifier, name=name.strip(), size=size))
            destination = folder / (identifier + ".safetensors")
            if destination.is_file() and not destination.is_symlink():
                # Keep a healthy copy in place while a worker may have it open.
                # A re-import can still repair a damaged copy.
                with destination.open("rb") as stored:
                    if hashlib.file_digest(stored, "sha256").hexdigest() == identifier:
                        if not known:
                            save(folder, data)
                        return data
            path.replace(destination)
            save(folder, data)
            return data


def stage(workspace: int, model: str, stack: Stack, folder: Path, cancel: threading.Event) -> str:
    tags = []
    for index, adapter in enumerate(stack.loras):
        source = directory(workspace, model) / (adapter.id + ".safetensors")
        if source.is_symlink() or not source.is_file():
            raise ValueError("Missing LoRA. Re-import the original file.")
        filename = f"adapter{index}.safetensors"
        with source.open("rb") as stream, (folder / filename).open("xb") as out:
            size = os.fstat(stream.fileno()).st_size
            if size > MAX_FILE:
                raise ValueError("LoRA too large")
            canonical = validate(stream, size)
            data_start = stream.tell()
            stream.seek(0)
            digest = hashlib.sha256(stream.read(data_start))
            out.write(canonical)
            while block := stream.read(CHUNK):
                if cancel.is_set():
                    raise InterruptedError("Cancelled")
                digest.update(block)
                out.write(block)
            if digest.hexdigest() != adapter.id:
                raise ValueError("LoRA contents changed. Re-import the original file.")
        tags.append(f"<lora:{filename}:{adapter.weight:.8f}>")
    return " ".join(tags)
