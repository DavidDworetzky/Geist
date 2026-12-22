"""Hash-chained, body-free audit log for mobile relay operations.

Follows Geist's ``SecurityAuditLog`` pattern: append-only JSONL storing only
metadata, outcomes, and SHA-256 hashes — never raw prompts, chat bodies, or
tool arguments.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Literal

from app.runtime_config import default_data_dir


logger = logging.getLogger(__name__)

RelayAuditEventType = Literal[
    "connect",
    "auth",
    "command",
    "approval",
    "deny",
    "revoke",
    "disconnect",
    "error",
    "rate_limit",
]

GENESIS_HASH = "0" * 64


class RelayAuditLog:
    """Append-only hash-chained JSONL audit log for relay lifecycle and operations."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (default_data_dir() / "relay-audit.log")
        self._lock = threading.Lock()
        self._corrupted = False
        self._last_hash = self._recover_last_hash()

    @property
    def is_corrupted(self) -> bool:
        """Return True when the on-disk audit tail could not be parsed during startup recovery."""
        return self._corrupted

    def _recover_last_hash(self) -> str:
        if not self.path.is_file():
            return GENESIS_HASH
        last_line = ""
        try:
            with self.path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    stripped = line.strip()
                    if stripped:
                        last_line = stripped
            if not last_line:
                return GENESIS_HASH
            parsed = json.loads(last_line)
            if isinstance(parsed, dict) and isinstance(parsed.get("entry_hash"), str):
                return str(parsed["entry_hash"])
            self._corrupted = True
            return hashlib.sha256(last_line.encode("utf-8")).hexdigest()
        except (OSError, json.JSONDecodeError):
            self._corrupted = True
            logger.warning("Unable to recover previous hash from %s", self.path.name)
            return hashlib.sha256(last_line.encode("utf-8")).hexdigest()

    @staticmethod
    def _compute_entry_hash(record_without_hash: dict[str, Any]) -> str:
        canonical = json.dumps(
            record_without_hash,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def record(
        self,
        event: RelayAuditEventType,
        *,
        outcome: str,
        device_id: str | None = None,
        session_id: str | None = None,
        request_id: str | None = None,
        op: str | None = None,
        run_id: str | None = None,
        call_id: str | None = None,
        approval_id: str | None = None,
        tool_name: str | None = None,
        payload_sha256: str | None = None,
        arguments_fingerprint: str | None = None,
        device_tier: str | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Append one hash-chained metadata-only record to the relay audit log."""
        with self._lock:
            entry: dict[str, Any] = {
                "timestamp": time.time(),
                "event": event,
                "outcome": outcome,
                "device_id": device_id,
                "session_id": session_id,
                "request_id": request_id,
                "op": op,
                "run_id": run_id,
                "call_id": call_id,
                "approval_id": approval_id,
                "tool_name": tool_name,
                "payload_sha256": payload_sha256,
                "arguments_fingerprint": arguments_fingerprint,
                "device_tier": device_tier,
                "reason": reason,
                "prev_hash": self._last_hash,
            }
            entry_hash = self._compute_entry_hash(entry)
            entry["entry_hash"] = entry_hash
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
            self._last_hash = entry_hash
            return dict(entry)

    def read_entries(self) -> list[dict[str, Any]]:
        """Read all JSONL audit entries currently stored on disk."""
        if not self.path.is_file():
            return []
        entries: list[dict[str, Any]] = []
        with self._lock, self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    entries.append(json.loads(stripped))
        return entries

    def verify_chain(self) -> bool:
        """Verify that every entry in the audit log links cleanly to its predecessor."""
        try:
            entries = self.read_entries()
        except (OSError, json.JSONDecodeError):
            return False
        expected_prev = GENESIS_HASH
        for entry in entries:
            if not isinstance(entry, dict):
                return False
            if entry.get("prev_hash") != expected_prev:
                return False
            stored_hash = entry.get("entry_hash")
            if not isinstance(stored_hash, str):
                return False
            without_hash = {key: value for key, value in entry.items() if key != "entry_hash"}
            if self._compute_entry_hash(without_hash) != stored_hash:
                return False
            expected_prev = stored_hash
        return True
