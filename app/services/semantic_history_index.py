"""Offline, opt-in maintenance for encrypted E5 passage vectors."""

import json
import math
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path
from struct import Struct
from threading import Event

from sqlalchemy import Engine

from app.security import crypto, storage_key
from app.services import history_encoder as e5
from app.services.embedding_service import pack_vector, unpack_vector
from app.services.history_index import Cache, Progress, maintain_index
from app.services.recall_ranking import ROLES, message_source_id


VERSION = 1
_MAX_PASSAGES = 1024
_MAX_CHARS = 1536
_BATCH_SIZE = 8
# Source digest, turn position, role index, half-open character span, then float32s.
_HEADER = Struct("<32sIBII")
_RECORD_SIZE = _HEADER.size + 4 * e5.DIMENSIONS


@dataclass(frozen=True, repr=False)
class _Passage:
    source: bytes
    turn: int
    role: int
    start: int
    body: str


def _passages(history: str, workspace: int, chat: int) -> Iterator[_Passage]:
    turns = json.loads(history)
    if not isinstance(turns, list):
        raise ValueError("Invalid history")
    for index, turn in enumerate(turns):
        if not isinstance(turn, dict):
            raise ValueError("Invalid turn")
        for role, name in enumerate(ROLES):
            message = turn.get(name)
            if not isinstance(message, str) or not message.strip():
                continue
            source = bytes.fromhex(message_source_id(workspace, chat, turn, index, name))
            for start in range(0, len(message), _MAX_CHARS):
                body = message[start : start + _MAX_CHARS]
                if body.strip():
                    yield _Passage(source, index, role, start, body)


def _aad(workspace: int, chat: int, generation: bytes) -> bytes:
    label = f"history-semantic:{VERSION}:{e5.ENCODING_ID}:passage:{_MAX_CHARS}:{workspace}:{chat}:"
    return label.encode("ascii") + generation


def _encode(
    batch: list[_Passage],
    encoder: e5.HistoryEncoder,
    key: bytes,
    cancel: Event | None,
    output: bytearray,
) -> None:
    if storage_key.get_column_subkey(Cache.SEMANTIC.purpose) != key:
        raise RuntimeError("Storage key changed during history indexing")
    if len(output) + len(batch) * _RECORD_SIZE > _MAX_PASSAGES * _RECORD_SIZE:
        raise ValueError("Chat exceeds the passage budget")
    try:
        vectors = encoder.encode([item.body for item in batch], "passage", cancel)
    except e5.InputTooLongError:
        # Isolate the over-budget message, then bisect it without losing offsets.
        if len(batch) > 1:
            mid = len(batch) // 2
            _encode(batch[:mid], encoder, key, cancel, output)
            _encode(batch[mid:], encoder, key, cancel, output)
        else:
            item = batch[0]
            mid = len(item.body) // 2
            if not mid:
                raise
            for offset, body in ((0, item.body[:mid]), (mid, item.body[mid:])):
                if body.strip():
                    part = replace(item, start=item.start + offset, body=body)
                    _encode([part], encoder, key, cancel, output)
        return
    for item, vector in zip(batch, vectors, strict=True):
        output.extend(
            _HEADER.pack(item.source, item.turn, item.role, item.start, item.start + len(item.body))
        )
        output.extend(pack_vector(vector))


def open_vectors(
    payload: bytes | None,
    key: bytes | None,
    workspace: int,
    chat: int,
    generation: bytes,
    version: int,
) -> bytes | None:
    """Return authenticated packed records. None means unknown, including stale recipes."""
    if (
        key is None
        or version != VERSION
        or not isinstance(payload, bytes)
        or not isinstance(generation, bytes)
        or len(generation) != 16
    ):
        return None
    try:
        records = crypto.decrypt_bytes(payload, key, aad=_aad(workspace, chat, generation))
    except crypto.DecryptionError:
        return None
    if len(records) % _RECORD_SIZE or len(records) > _MAX_PASSAGES * _RECORD_SIZE:
        return None
    for offset in range(0, len(records), _RECORD_SIZE):
        _, _, role, start, end = _HEADER.unpack_from(records, offset)
        if role >= len(ROLES) or not 0 < end - start <= _MAX_CHARS:
            return None
        packed = records[offset + _HEADER.size : offset + _RECORD_SIZE]
        if not math.isclose(math.hypot(*unpack_vector(packed, e5.DIMENSIONS)), 1.0, abs_tol=1e-5):
            return None
    return records


def passages(records: bytes) -> Iterator[tuple[str, int, int, int, int, list[float]]]:
    """Decode only authenticated records returned by open_vectors."""
    for offset in range(0, len(records), _RECORD_SIZE):
        source, turn, role, start, end = _HEADER.unpack_from(records, offset)
        packed = records[offset + _HEADER.size : offset + _RECORD_SIZE]
        yield source.hex(), turn, role, start, end, unpack_vector(packed, e5.DIMENSIONS)


def build_semantic_index(
    engine: Engine,
    workspace: int,
    encoder: e5.HistoryEncoder,
    *,
    after: int = 0,
    cancel: Event | None = None,
    incremental: bool = False,
) -> Iterator[Progress]:
    def seal(history: str, key: bytes, workspace: int, chat: int, generation: bytes) -> bytes:
        # Reject obviously oversized chats before spending CPU on the first batch.
        passages = list(islice(_passages(history, workspace, chat), _MAX_PASSAGES + 1))
        if len(passages) > _MAX_PASSAGES:
            raise ValueError("Chat exceeds the passage budget")
        records = bytearray()
        for start in range(0, len(passages), _BATCH_SIZE):
            _encode(passages[start : start + _BATCH_SIZE], encoder, key, cancel, records)
        return crypto.encrypt_bytes(bytes(records), key, aad=_aad(workspace, chat, generation))

    return maintain_index(
        engine,
        workspace,
        cache=Cache.SEMANTIC,
        target_version=VERSION,
        batch_size=1,
        open_payload=open_vectors,
        seal=seal,
        after=after,
        cancel=cancel,
        incremental=incremental,
    )


def managed_encoder() -> e5.HistoryEncoder:
    """Use only the encoder managed by history-encoder. Never provision weights here."""
    try:
        from app.services.local_models import HISTORY_ENCODER, history_encoder_store

        store = history_encoder_store()
        try:
            state = store.status(HISTORY_ENCODER.id)
            if state["status"] != "installed" or not state["runtime_ready"]:
                raise e5.EncoderUnavailableError(
                    "History encoder unavailable. Run history-encoder check."
                )
            return e5.HistoryEncoder(Path(state["path"]))
        finally:
            store.shutdown()
    except e5.EncoderUnavailableError:
        raise
    except Exception:
        raise e5.EncoderUnavailableError("Cannot access the local history encoder.") from None


def build_managed_index(engine: Engine, workspace: int) -> Iterator[Progress]:
    encoder = managed_encoder()
    try:
        yield from build_semantic_index(engine, workspace, encoder)
    finally:
        encoder.close()
