"""
Process-wide cache for heavy local voice models.

Voice WebSocket sessions construct fresh STT/TTS providers per connection;
without sharing, every connection would reload multi-gigabyte weights.
Each cached entry carries a lock because the underlying runtimes (Transformers,
faster-whisper, NeMo, Kokoro) are not documented as safe for concurrent inference.
Stateful models (e.g. Silero VAD's recurrent state) must not be cached here.
"""

import threading
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SharedModel:
    """Cached local model handle paired with a serialization lock."""

    model: Any
    lock: threading.Lock = field(default_factory=threading.Lock)


_models: dict[Hashable, SharedModel] = {}
_models_lock = threading.Lock()
_load_locks: dict[Hashable, threading.Lock] = {}


def get_shared_model(key: Hashable, loader: Callable[[], Any]) -> SharedModel:
    """Return the cached model for `key`, loading it once with `loader` on first use.

    Args:
        key: Hashable cache key uniquely identifying the model configuration.
        loader: Zero-argument callable that loads and returns the model object.

    Returns:
        SharedModel: Cached model handle with its inference lock.
    """
    with _models_lock:
        entry = _models.get(key)
        if entry is not None:
            return entry
        load_lock = _load_locks.setdefault(key, threading.Lock())
    # Loading can take minutes; hold only this key's lock so lookups of other
    # (or already cached) models are never blocked behind it.
    with load_lock:
        with _models_lock:
            entry = _models.get(key)
        if entry is None:
            entry = SharedModel(model=loader())
            with _models_lock:
                _models[key] = entry
        return entry


def clear_shared_models() -> None:
    """Drop every cached model (used by tests and explicit unloads)."""
    with _models_lock:
        _models.clear()
        _load_locks.clear()
