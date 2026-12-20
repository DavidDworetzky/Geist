"""Conservative per-chat substring filters for the optional local history index."""

import json
from collections.abc import Iterator
from zlib import crc32

from app.security import crypto


VERSION = 1
FILTER_BYTES = 1024
_SATURATED = b"\xff" * FILTER_BYTES


def _bits(value: str) -> Iterator[tuple[int, int]]:
    data = value.lower().encode("ascii")
    for i in range(len(data) - 2):
        digest = crc32(data[i : i + 3])
        for part in (digest, digest >> 16):
            yield (part >> 3) % FILTER_BYTES, 1 << (part & 7)


def build_filter(history: str) -> bytes:
    """Only index visible message bodies. Unknown case folding must never exclude a hit."""
    turns = json.loads(history)
    if not isinstance(turns, list):
        raise ValueError("Invalid history")
    bits = bytearray(FILTER_BYTES)
    # Bound construction work on unusually long chats. Duplicate replies add no bits.
    remaining = 65_536
    seen: set[str] = set()
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        for role in ("user", "ai"):
            message = turn.get(role)
            if not isinstance(message, str):
                continue
            remaining -= len(message)
            if remaining < 0 or not message.isascii():
                return _SATURATED
            if message in seen:
                continue
            seen.add(message)
            for offset, mask in _bits(message):
                bits[offset] |= mask
    return bytes(bits)


def may_match(bits: bytes | None, query: str, *, phrase: bool = False) -> bool:
    """False proves absence. Always verify possible matches against the original chat."""
    if bits is None or len(bits) != FILTER_BYTES or not query.isascii():
        return True
    terms = [query] if phrase else query.split()
    return all(bits[offset] & mask for term in terms for offset, mask in _bits(term))


def _aad(workspace: int, chat: int, generation: bytes) -> bytes:
    return f"history-filter:{VERSION}:{workspace}:{chat}:".encode("ascii") + generation


def seal_filter(bits: bytes, key: bytes, workspace: int, chat: int, generation: bytes) -> bytes:
    return crypto.encrypt_bytes(bits, key, aad=_aad(workspace, chat, generation))


def open_filter(
    payload: bytes | None,
    key: bytes | None,
    workspace: int,
    chat: int,
    generation: bytes,
    version: int,
) -> bytes | None:
    """Missing, locked, stale and unauthenticated cache entries are unknown."""
    if (
        key is None
        or version != VERSION
        or not isinstance(payload, bytes)
        or not isinstance(generation, bytes)
        or len(generation) != 16
    ):
        return None
    try:
        bits = crypto.decrypt_bytes(payload, key, aad=_aad(workspace, chat, generation))
    except crypto.DecryptionError:
        return None
    return bits if len(bits) == FILTER_BYTES else None
