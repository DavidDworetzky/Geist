"""Encrypted history.search baselines. See plans/encrypted-history-index.md for the scale run."""

import json
import os
import secrets
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import pytest
from sqlalchemy import URL, Engine, column, create_engine, select, table
from sqlalchemy.orm import sessionmaker

from app.models.database.chat_session import ChatSession
from app.models.database.geist_user import GeistUser
from app.models.database.memory import MemoryFolder
from app.schemas.conversation_search import RecallParams
from app.security import storage_key
from app.security.crypto import is_encrypted_text
from app.services import conversation_search as search


SIZES = (1_000, 10_000, 50_000) if os.getenv("GEIST_RECALL_SCALE") == "1" else (257,)


@pytest.fixture
def encrypted_history(monkeypatch: pytest.MonkeyPatch) -> Iterator[Engine]:
    # Use the real column encryption path without resolving a device key or rebinding Geist.
    key = secrets.token_bytes(32)
    monkeypatch.setattr(storage_key, "get_storage_master_key", lambda: key)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "history.sqlite3"
        engine = create_engine(URL.create("sqlite", database=str(path)), hide_parameters=True)
        try:
            for model in (GeistUser, MemoryFolder, ChatSession):
                model.__table__.create(engine)
            monkeypatch.setattr(search, "SessionLocal", sessionmaker(bind=engine))
            yield engine
        finally:
            engine.dispose()


def _history(chat: int, size: int) -> str:
    # Mix short threads, ordinary work sessions and longer technical discussions.
    count = 64 if chat % 20 == 0 else 12 if chat % 4 == 0 else 4
    turns = [
        {
            "turn_id": f"{chat}-{i}",
            "timestamp": f"2026-01-02T10:{i // 60:02}:{i % 60:02}Z",
            "user": f"Check build {chat}, step {i}. Which services need a restart?",
            "ai": "The worker can drain outstanding jobs while the server processes requests. "
            "Verify the health check before continuing with the next deployment.",
        }
        for i in range(count)
    ]
    if chat % 10 == 0 or chat == size:
        turns[0]["user"] = "Review the release readiness checklist."
    if chat == size - 1:
        turns[-1]["user"] = "Investigate ticket HX-417. Check the archive policy again."
    elif chat == size - 127:
        turns[-1]["ai"] = "The staging alias is blue jay."
    elif chat == size - 128:
        turns[-1]["ai"] = "The production alias is red maple."
    elif chat == size // 2:
        turns[-1]["user"] = "We approved the release checklist."
    elif chat == 1:
        turns[0].update(user="Keep the archive policy.", timestamp="2025-01-01T00:00:00Z")
    return json.dumps(turns)


def _seed(engine: Engine, size: int) -> None:
    with engine.begin() as conn:
        conn.execute(GeistUser.__table__.insert(), [{"user_id": 1}, {"user_id": 2}])
        for start in range(1, size + 1, 100):
            conn.execute(
                ChatSession.__table__.insert(),
                [
                    {"chat_session_id": i, "user_id": 1, "chat_history": _history(i, size)}
                    for i in range(start, min(start + 100, size + 1))
                ],
            )
        for scope in (
            {"user_id": 2},
            {"memory_enabled": False},
            {"memory_mode": "private"},
            {"local_only_taint": True},
        ):
            conn.execute(
                ChatSession.__table__.insert(),
                {
                    "user_id": 1,
                    "chat_history": json.dumps([{"user": "restricted canary"}]),
                    **scope,
                },
            )
        # Bypass the ORM result processor so a plaintext benchmark cannot pass silently.
        raw = conn.exec_driver_sql("SELECT chat_history FROM chat_session")
        assert all(is_encrypted_text(row[0]) for row in raw)


@pytest.mark.parametrize("size", SIZES)
def test_encrypted_history_recall(
    encrypted_history: Engine, size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = perf_counter()
    _seed(encrypted_history, size)
    setup_seconds = perf_counter() - started
    cases = {
        "recent": (RecallParams(query="HX-417"), [size - 1]),
        "last_in_window": (RecallParams(query="blue jay", match="phrase"), [size - 127]),
        "first_outside": (RecallParams(query="red maple", match="phrase"), [size - 128]),
        "older_exact": (RecallParams(query="release checklist"), [size // 2, size]),
        "old_date": (RecallParams(query="archive policy", date_to=date(2025, 1, 1)), [1]),
        "restricted": (RecallParams(query="restricted canary"), []),
    }
    repeats = 1 if size == 257 else 3
    for mode in ("bounded", "exhaustive"):
        latencies = {}
        targets_first = 0
        with monkeypatch.context() as patch:
            if mode == "exhaustive":
                # Counterfactual baseline only. Exercise the identical SQL scope and ranker.
                patch.setattr(search, "EVIDENCE_CHAT_LIMIT", size)
            limit = search.EVIDENCE_CHAT_LIMIT
            for label, (params, targets) in cases.items():
                samples = []
                for _ in range(repeats):
                    started = perf_counter()
                    page = search.search_for_recall(1, size, params, collect_evidence=True)
                    samples.append((perf_counter() - started) * 1000)
                    assert page.scanned_chats == limit
                    assert (page.before_chat_id is not None) == (limit < size)
                    assert not page.truncated
                    ids = [match.chat_id for match in page.matches]
                    assert ids == [target for target in targets if target > size - limit]
                if targets and ids[:1] == targets[:1]:
                    targets_first += 1
                for hit in page.matches:
                    location = search.resolve_recall_source(1, size, hit.chat_id, hit.source_id)
                    assert (
                        location
                        and location.turn_index == hit.turn_index
                        and location.role == hit.role
                    )
                latencies[label] = round(median(samples), 2)
        assert targets_first == (2 if mode == "bounded" else 5)
        print(
            "\n"
            + json.dumps(
                {
                    "eligible": size,
                    "setup_s": round(setup_seconds, 2),
                    "mode": mode,
                    "scanned": limit,
                    "repeats": repeats,
                    "top_1_of_5": targets_first,
                    "median_ms": latencies,
                }
            ),
            flush=True,
        )


@pytest.mark.parametrize("size", SIZES)
def test_history_filter_scale(encrypted_history: Engine, size: int) -> None:
    """Measure local cache maintenance and a selective probe, outside the recall path."""
    from app.services.history_filter import may_match, open_filter
    from app.services.history_index import build_index

    engine = encrypted_history
    _seed(engine, size)
    path = Path(str(engine.url.database))
    before = path.stat().st_size
    started = perf_counter()
    # The private chat can recall itself. Only the public destination must exclude it.
    assert sum(batch.built for batch in build_index(engine, 1)) == size + 1
    built = perf_counter() - started
    growth = path.stat().st_size - before
    started = perf_counter()
    assert sum(batch.current for batch in build_index(engine, 1)) == size + 1
    verify = perf_counter() - started

    key = storage_key.get_column_subkey("history_filter.payload")
    matches = 0
    found = False
    filters = table(
        "history_filter",
        column("chat_id"),
        column("generation"),
        column("version"),
        column("payload"),
        column("workspace_id"),
    )
    scanned = 0
    started = perf_counter()
    with search.SessionLocal() as session:
        eligible = (
            search._recall_rows(session, 1, size)
            .filter_by(local_only_taint=False)
            .with_entities(ChatSession.chat_session_id)
            .subquery()
        )
        rows = session.execute(
            select(filters.c.chat_id, filters.c.generation, filters.c.version, filters.c.payload)
            .join(eligible, eligible.c.chat_session_id == filters.c.chat_id)
            .where(filters.c.workspace_id == 1)
        )
        for chat, generation, version, payload in rows:
            assert chat <= size
            scanned += 1
            bits = open_filter(payload, key, 1, chat, generation, version)
            assert bits is not None
            if may_match(bits, "red maple", phrase=True):
                matches += 1
                found |= chat == size - 128
    probe = perf_counter() - started
    assert scanned == size and found and matches < size
    print(
        json.dumps(
            {
                "eligible": size,
                "growth_bytes": growth,
                "build_s": round(built, 3),
                "verify_s": round(verify, 3),
                "probe_s": round(probe, 3),
                "candidates": matches,
            }
        )
    )
