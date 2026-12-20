"""Opt-in CPU encoder for local conversation recall. Importing this module loads no model."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import stat
from collections.abc import Callable
from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event, Lock
from typing import Literal


MODEL_ID = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
DIMENSIONS = 384
ENCODING_ID = f"{MODEL_ID}@{REVISION}:prefix-mean-l2-v1"
MAX_INPUTS = 32
_BATCH_SIZE = 8
_MAX_CHARS = 8192
_MAX_TOKENS = 512
FILES = {
    "config.json": (655, "69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959"),
    "tokenizer.json": (
        17082730,
        "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    ),
    "tokenizer_config.json": (
        443,
        "a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b",
    ),
    "special_tokens_map.json": (
        167,
        "d05497f1da52c5e09554c0cd874037a083e1dc1b9cfd48034d1c717f1afc07a7",
    ),
    "model.safetensors": (
        470641600,
        "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
    ),
}

Kind = Literal["query", "passage"]
_Batch = Callable[[list[str]], list[list[float]]]


class EncoderUnavailableError(RuntimeError):
    """The caller should keep using lexical retrieval."""


class InvalidEncoderFilesError(EncoderUnavailableError):
    """The supplied model files failed verification before loading."""


class InputTooLongError(ValueError):
    """A caller must split or defer this input, never silently truncate it."""


def runtime_available() -> bool:
    try:
        return all(
            importlib.util.find_spec(module) is not None
            for module in ("torch", "transformers", "safetensors", "tokenizers")
        )
    except (ImportError, ValueError):
        return False


def is_link(path: Path) -> bool:
    """Include Windows junctions, even on Python 3.11 without Path.is_junction."""
    if path.is_symlink():
        return True
    try:
        attrs = getattr(path.lstat(), "st_file_attributes", 0)
    except FileNotFoundError:
        return False
    return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _check(cancel: Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise CancelledError


def verify_layout(directory: Path, *, staging: bool = False) -> None:
    """Check the top level before using a staging directory or reading a managed manifest."""
    if is_link(directory) or not directory.is_dir():
        raise ValueError("Missing local encoder directory")
    allowed = {*FILES, ".cache", ".geist-artifact.json"}
    if staging:
        allowed.update(f"{name}.incomplete" for name in FILES)
    for item in directory.iterdir():
        if is_link(item) or item.name not in allowed:
            raise ValueError("Unexpected file in local encoder snapshot")
        if item.name == ".cache":
            if not item.is_dir():
                raise ValueError("Invalid local encoder cache directory")
        elif not item.is_file():
            raise ValueError("Invalid local encoder file")


def _verify_cache(directory: Path) -> None:
    """Inspect Hub metadata before resume or publication, without following links."""
    pending = [directory / ".cache"] if (directory / ".cache").is_dir() else []
    while pending:
        for entry in pending.pop().iterdir():
            if is_link(entry):
                raise ValueError("Linked encoder cache entry")
            if entry.is_dir():
                pending.append(entry)


def prepare_download(directory: Path) -> None:
    """Keep the Hub cache and discard only recognized, regular partial inputs."""
    try:
        verify_layout(directory, staging=True)
        _verify_cache(directory)
        for name in FILES:
            (directory / f"{name}.incomplete").unlink(missing_ok=True)
    except (OSError, ValueError):
        raise EncoderUnavailableError(
            "Invalid encoder partial download. Run 'geist history-encoder remove' and retry."
        ) from None


def verify_files(directory: Path, cancel: Event | None = None, *, digests: bool = True) -> None:
    """Validate all inputs before Transformers can discover configuration or weights."""
    verify_layout(directory)
    if digests:
        _verify_cache(directory)
    for name, (size, checksum) in FILES.items():
        _check(cancel)
        path = directory / name
        if is_link(path) or not path.is_file() or path.stat().st_size != size:
            raise ValueError("Incomplete local encoder snapshot")
        if not digests:
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(4 * 1024 * 1024):
                _check(cancel)
                digest.update(chunk)
        if digest.hexdigest() != checksum:
            raise ValueError("Local encoder snapshot failed SHA-256 verification")


def _load(directory: Path) -> _Batch:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )
    model = (
        AutoModel.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False, use_safetensors=True
        )
        .to("cpu")
        .eval()
    )

    def encode(texts: list[str]) -> list[list[float]]:
        batch = tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
        if batch.input_ids.shape[1] > _MAX_TOKENS:
            raise InputTooLongError("Encoder input exceeds the token budget")
        with torch.inference_mode():
            hidden = model(**batch).last_hidden_state
            mask = batch.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            vectors: list[list[float]] = torch.nn.functional.normalize(pooled, dim=1).tolist()
        return vectors

    return encode


class HistoryEncoder:
    """One explicitly scoped, lazy model. Serialize load, inference and release."""

    def __init__(self, directory: Path | None = None) -> None:
        self._directory = directory
        self._lock = Lock()
        self._batch: _Batch | None = None

    def _acquire(self, cancel: Event | None) -> None:
        _check(cancel)
        while not self._lock.acquire(timeout=0.1):
            _check(cancel)

    def load(self, cancel: Event | None = None) -> None:
        self._acquire(cancel)
        try:
            self._ensure_loaded(cancel)
        finally:
            self._lock.release()

    def _ensure_loaded(self, cancel: Event | None) -> _Batch:
        _check(cancel)
        if self._directory is None:
            raise EncoderUnavailableError("History encoder disabled")
        if self._batch is None:
            try:
                verify_files(self._directory, cancel)
            except (OSError, ValueError):
                raise InvalidEncoderFilesError(
                    "Invalid encoder files. Use a dedicated directory with only the five pinned inputs."
                ) from None
            _check(cancel)
            try:
                batch = _load(self._directory)
                _check(cancel)
            except CancelledError:
                raise
            except Exception:
                raise EncoderUnavailableError(
                    "Cannot load encoder. Check local-transformers."
                ) from None
            self._batch = batch
        return self._batch

    def close(self) -> None:
        """Wait for active inference before releasing weights. This call blocks."""
        with self._lock:
            self._batch = None
            self._directory = None

    def encode(
        self, texts: list[str], kind: Kind, cancel: Event | None = None
    ) -> list[list[float]]:
        _check(cancel)
        if (
            kind not in ("query", "passage")
            or not isinstance(texts, list)
            or not 1 <= len(texts) <= MAX_INPUTS
        ):
            raise ValueError("Expected a query or passage batch of 1 to 32 inputs")
        texts = texts.copy()
        if any(not isinstance(text, str) for text in texts):
            raise ValueError("Expected nonempty text")
        if any(len(text) > _MAX_CHARS for text in texts):
            raise InputTooLongError("Encoder input exceeds the character budget")

        if any(not text.strip() for text in texts):
            raise ValueError("Expected nonempty text")
        self._acquire(cancel)
        try:
            batch = self._ensure_loaded(cancel)
            result: list[list[float]] = []
            for start in range(0, len(texts), _BATCH_SIZE):
                _check(cancel)
                inputs = [f"{kind}: {text}" for text in texts[start : start + _BATCH_SIZE]]
                vectors = batch(inputs)
                _check(cancel)
                if len(vectors) != len(inputs) or any(
                    len(v) != DIMENSIONS or not math.isclose(math.hypot(*v), 1.0, abs_tol=1e-5)
                    for v in vectors
                ):
                    raise EncoderUnavailableError("Invalid encoder output")
                result.extend(vectors)
            return result
        except (CancelledError, InputTooLongError, EncoderUnavailableError):
            raise
        except Exception:
            raise EncoderUnavailableError("Local history encoding failed") from None
        finally:
            self._lock.release()
