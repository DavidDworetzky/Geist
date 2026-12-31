import json
import os
import secrets
from concurrent.futures import CancelledError
from pathlib import Path
from statistics import median
from threading import Event
from time import perf_counter
from types import SimpleNamespace

import pytest
from sqlalchemy import column, inspect, select, table
from sqlalchemy.exc import OperationalError

from app import cli
from app.models.database.chat_session import ChatSession
from app.models.database.database_config import DatabaseConfig, create_database_engine
from app.models.database.geist_user import GeistUser
from app.models.database.memory import MemoryFolder
from app.security import crypto, storage_key
from app.services import conversation_search as search
from app.services import history_encoder as e5
from app.services import history_index as index
from app.services import semantic_history_index as semantic
from app.services import semantic_recall as hybrid
from app.services.embedding_service import cosine_similarity, pack_vector, unpack_vector
from app.services.history_filter import VERSION, build_filter, may_match, open_filter


@pytest.fixture
def database(tmp_path, monkeypatch):
    key = secrets.token_bytes(32)
    monkeypatch.setattr(storage_key, "get_storage_master_key", lambda: key)
    engine = create_database_engine(
        DatabaseConfig("sqlite", f"sqlite:///{tmp_path / 'geist.sqlite3'}")
    )
    try:
        with engine.begin() as conn:
            for model in (GeistUser, MemoryFolder, ChatSession):
                model.__table__.create(conn)
            conn.execute(
                GeistUser.__table__.insert(),
                [
                    {"user_id": 1, "workspace_key": "default"},
                    {"user_id": 2, "workspace_key": "other"},
                ],
            )
            conn.execute(
                MemoryFolder.__table__.insert(),
                [{"folder_id": i, "user_id": i, "name": f"notes-{i}"} for i in (1, 2)],
            )
        yield engine
    finally:
        engine.dispose()


def _add(engine, chat=1, message="Blue maple project", **scope):
    with engine.begin() as conn:
        conn.execute(
            ChatSession.__table__.insert(),
            {
                "chat_session_id": chat,
                "user_id": 1,
                "chat_history": json.dumps([{"user": message, "ai": "Release Tuesday"}]),
                **scope,
            },
        )


def _rows(engine):
    with engine.connect() as conn:
        return conn.exec_driver_sql(
            "SELECT chat_id, generation, version, payload FROM history_filter ORDER BY chat_id"
        ).all()


def _read(row):
    chat, generation, version, payload = row
    return open_filter(payload, index._key(), 1, chat, generation, version)


def test_non_ascii_text_never_saturates_the_filter():
    bits = build_filter(
        json.dumps(
            [
                {
                    "user": "We\u2019re shipping the caf\u00e9 dashboard "
                    "\u2014 v2\u2026 \U0001f680",
                    "ai": "\u0130stanbul \u017ftar \u212aelvin r\u00e9sum\u00e9",
                }
            ]
        )
    )
    assert bits != b"\xff" * len(bits)
    for query in ("shipping", "dashboard v2", "We shipping", "istanbul", "STAR", "kelvin", "sum"):
        assert may_match(bits, query)
    assert may_match(bits, "caf\u00e9 dashboard", phrase=True)
    for query in ("absent", "quarterly report", "resume"):
        assert not may_match(bits, query)
    assert not may_match(bits, "shipping dashboard", phrase=True)


def test_filter_is_conservative_and_only_uses_message_bodies():
    bits = build_filter(
        json.dumps(
            [
                {
                    "user": "Rapid API! HX-417",
                    "ai": "Blue Maple",
                    "instructions": "secret",
                    "transcript": "secret",
                    "artifacts": "secret",
                    "tool_calls": "secret",
                }
            ]
        )
    )
    assert may_match(bits, "api")
    assert may_match(bits, "maple HX-417")
    assert may_match(bits, "blue MAPLE", phrase=True)
    assert not may_match(bits, "maple blue", phrase=True)
    assert not may_match(bits, "secret")
    assert may_match(bits, "hi")
    assert may_match(bits, "Δelta")
    assert may_match(None, "absent")
    for message in ("The Kelvin scale", "x" * 70_000 + "kelvin"):
        assert may_match(build_filter(json.dumps([{"ai": message}])), "kelvin")


def test_local_index_is_scoped_encrypted_and_idempotent(database, tmp_path, capsys):
    _add(database)
    _add(database, 2, memory_mode="private")
    _add(database, 3, memory_mode="private", folder_id=1)
    _add(database, 4, folder_id=2)
    _add(database, 5, local_only_taint=True)
    _add(database, 6, memory_enabled=False)
    _add(database, 7, user_id=2)
    assert not inspect(database).has_table("history_filter")
    cmd = ["history-index", "build", "--data-dir", str(tmp_path)]
    assert cli.main(cmd) == 0
    assert json.loads(capsys.readouterr().out) == {"built": 3, "current": 0, "deferred": 0}
    rows = _rows(database)
    assert [r.chat_id for r in rows] == [1, 2, 3]
    assert len({r.payload for r in rows}) == 3
    assert len({len(r.payload) for r in rows}) == 1
    for row in rows:
        assert crypto.is_encrypted_bytes(row.payload)
        assert b"maple" not in row.payload
        bits = _read(row)
        assert bits and may_match(bits, "maple tuesday") and not may_match(bits, "absent")
    assert list(index.build_index(database, 1)) == [index.Progress(cursor=3, current=3)]
    assert _rows(database) == rows
    assert cli.main(["history-index", "clear", "--data-dir", str(tmp_path)]) == 0
    assert not inspect(database).has_table("history_filter")
    _add(database, 8)
    with database.connect() as conn:
        assert "Blue maple" in conn.scalar(
            select(ChatSession.chat_history).where(ChatSession.chat_session_id == 1)
        )


def test_missing_key_never_creates_cache(database, monkeypatch):
    _add(database)
    monkeypatch.setattr(storage_key, "get_storage_master_key", lambda: None)
    with pytest.raises(RuntimeError, match="unlocked"):
        list(index.build_index(database, 1))
    assert not inspect(database).has_table("history_filter")


def test_payload_binding_and_repair(database):
    _add(database)
    _add(database, 2)
    list(index.build_index(database, 1))
    a, b = _rows(database)
    key = index._key()
    assert open_filter(a.payload, key, 2, 1, a.generation, VERSION) is None
    assert open_filter(a.payload, key, 1, 2, a.generation, VERSION) is None
    assert open_filter(a.payload, key, 1, 1, b.generation, VERSION) is None
    assert open_filter(a.payload, key, 1, 1, a.generation, VERSION + 1) is None
    assert open_filter(a.payload, None, 1, 1, a.generation, VERSION) is None
    assert open_filter(b"plaintext", key, 1, 1, a.generation, VERSION) is None
    with database.begin() as conn:
        conn.exec_driver_sql(
            "UPDATE history_filter SET payload = ? WHERE chat_id = 1", (b.payload,)
        )
        conn.exec_driver_sql("UPDATE history_filter SET version = 0 WHERE chat_id = 2")
    assert all(_read(r) is None for r in _rows(database))
    assert next(index.build_index(database, 1)).built == 2
    assert all(_read(r) for r in _rows(database))


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE chat_session SET chat_history = '[]'",
        "UPDATE chat_session SET user_id = 2",
        "UPDATE chat_session SET memory_enabled = 0",
        "UPDATE chat_session SET local_only_taint = 1",
        "UPDATE chat_session SET memory_mode = 'private'",
        "UPDATE chat_session SET folder_id = NULL",
        "UPDATE memory_folder SET user_id = 2 WHERE folder_id = 1",
        "UPDATE geist_user SET workspace_key = 'changed' WHERE user_id = 1",
        "DELETE FROM chat_session",
        "INSERT OR REPLACE INTO chat_session SELECT * FROM chat_session",
    ],
)
def test_changes_invalidate_transactionally(database, statement, encoder):
    _add(database, folder_id=1)
    list(index.build_index(database, 1))
    list(semantic.build_semantic_index(database, 1, encoder))
    with database.connect() as conn:
        conn.exec_driver_sql(statement)
        assert not conn.exec_driver_sql("SELECT 1 FROM history_filter").first()
        assert not conn.exec_driver_sql("SELECT 1 FROM history_semantic").first()
        conn.rollback()
    assert _read(_rows(database)[0])
    assert _vectors(_semantic_rows(database)[0])
    with database.begin() as conn:
        conn.exec_driver_sql(statement)
    assert not _rows(database)
    assert not _semantic_rows(database)


def test_stale_worker_cannot_republish_after_replacement(database, monkeypatch):
    _add(database)

    def replace(history):
        with database.begin() as conn:
            conn.exec_driver_sql("DELETE FROM chat_session")
        _add(database, message="New ticket")
        return build_filter(history)

    monkeypatch.setattr(index, "build_filter", replace)
    assert next(index.build_index(database, 1)).deferred == 1
    assert not _rows(database)
    monkeypatch.setattr(index, "build_filter", build_filter)
    assert next(index.build_index(database, 1)).built == 1
    bits = _read(_rows(database)[0])
    assert bits and may_match(bits, "ticket") and not may_match(bits, "maple")


def test_cancel_and_resume(database, monkeypatch):
    monkeypatch.setattr(index, "_BATCH", 1)
    _add(database)
    _add(database, 2)
    cancel = Event()
    worker = index.build_index(database, 1, cancel=cancel)
    first = next(worker)
    cancel.set()
    with pytest.raises(CancelledError):
        next(worker)
    assert len(_rows(database)) == 1
    assert list(index.build_index(database, 1, after=first.cursor)) == [
        index.Progress(cursor=2, built=1)
    ]
    assert len(_rows(database)) == 2


def test_key_rotation_and_recovery(database, monkeypatch):
    _add(database)
    list(index.build_index(database, 1))
    original = _rows(database)[0]
    rotated = secrets.token_bytes(32)
    monkeypatch.setattr(storage_key, "get_storage_master_key", lambda: rotated)
    assert _read(original) is None
    # Source still uses the old key. Never derive an empty filter from a locked chat.
    assert next(index.build_index(database, 1)).deferred == 1
    assert _rows(database)[0].payload is None
    with database.begin() as conn:
        conn.execute(
            ChatSession.__table__.update().values(
                chat_history=json.dumps([{"user": "Rotated source"}])
            )
        )
    assert next(index.build_index(database, 1)).built == 1
    assert _read(_rows(database)[0]) is not None


def test_lock_during_backfill_prevents_publication(database, monkeypatch):
    _add(database)

    def lock(history):
        monkeypatch.setattr(storage_key, "get_storage_master_key", lambda: None)
        return build_filter(history)

    monkeypatch.setattr(index, "build_filter", lock)
    with pytest.raises(RuntimeError, match="unlocked"):
        list(index.build_index(database, 1))
    assert _rows(database)[0].payload is None
    index.clear_index(database)
    assert not inspect(database).has_table("history_filter")


def test_missing_trigger_rebuilds_cache_and_unreadable_rows_stay_unknown(database):
    _add(database)
    _add(database, 2)
    list(index.build_index(database, 1))
    with database.begin() as conn:
        conn.exec_driver_sql("DROP TRIGGER history_filter_chat_update")
        conn.exec_driver_sql(
            "UPDATE chat_session SET chat_history = 'invalid' WHERE chat_session_id = 1"
        )
    result = next(index.build_index(database, 1))
    assert result.built == 1 and result.deferred == 1
    broken, healthy = _rows(database)
    assert _read(broken) is None and _read(healthy)
    with database.begin() as conn:
        conn.exec_driver_sql("UPDATE chat_session SET memory_enabled = 0")
    assert not _rows(database)


def test_interrupted_reservation_is_retryable(database, monkeypatch):
    _add(database)
    cancel = Event()

    def interrupt(history):
        cancel.set()
        return build_filter(history)

    with monkeypatch.context() as patch:
        patch.setattr(index, "build_filter", interrupt)
        with pytest.raises(CancelledError):
            list(index.build_index(database, 1, cancel=cancel))
    assert _rows(database)[0].payload is None
    assert next(index.build_index(database, 1)).built == 1
    assert _read(_rows(database)[0])


def test_cli_rejects_missing_database(tmp_path, capsys):
    assert cli.main(["history-index", "build", "--data-dir", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert "existing local Geist database" in captured.err
    assert "Traceback" not in captured.err
    assert not (tmp_path / "geist.sqlite3").exists()


def test_unknown_table_is_never_overwritten(database):
    with database.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE history_filter (other TEXT)")
    with pytest.raises(RuntimeError, match="Unrecognized"):
        list(index.build_index(database, 1))
    with pytest.raises(RuntimeError, match="Unrecognized"):
        index.clear_index(database)
    assert inspect(database).has_table("history_filter")


def test_revoked_during_backfill_cannot_publish(database, monkeypatch):
    _add(database)

    def revoke(history):
        with database.begin() as conn:
            conn.exec_driver_sql("UPDATE chat_session SET local_only_taint = 1")
        return build_filter(history)

    monkeypatch.setattr(index, "build_filter", revoke)
    assert next(index.build_index(database, 1)).deferred == 1
    assert not _rows(database)
    assert not list(index.build_index(database, 1))


def test_cli_does_not_print_or_publish_malformed_history(database, tmp_path, capsys):
    _add(database)
    with database.begin() as conn:
        conn.exec_driver_sql("UPDATE chat_session SET chat_history = 'malformed marker'")
    assert cli.main(["history-index", "build", "--data-dir", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"built": 0, "current": 0, "deferred": 1}
    assert "marker" not in captured.err
    assert _rows(database)[0].payload is None


@pytest.fixture
def recall(database, monkeypatch):
    from sqlalchemy.orm import sessionmaker

    from app.schemas.conversation_search import RecallParams
    from app.services import conversation_search as search

    monkeypatch.setattr(search, "SessionLocal", sessionmaker(bind=database))

    def run(query, *, dest=1, cancel=None, **kwargs):
        return search.search_for_recall(
            1, dest, RecallParams(query=query, **kwargs), cancellation=cancel, collect_evidence=True
        )

    return run


def test_index_applies_destination_scope_before_opening_filters(database, recall, monkeypatch):
    _add(database)
    _add(database, 2, memory_mode="private")
    _add(database, 3, folder_id=1)
    _add(database, 4, folder_id=1)
    _add(database, 5, user_id=2)
    _add(database, 6, memory_enabled=False)
    _add(database, 7, local_only_taint=True)
    list(index.build_index(database, 1))
    list(index.build_index(database, 2))
    opened = []

    def record(payload, key, workspace, chat, generation, version):
        opened.append((workspace, chat))
        return open_filter(payload, key, workspace, chat, generation, version)

    monkeypatch.setattr(index, "open_filter", record)
    for dest, expected in [(1, [1]), (2, [2]), (3, [4, 3]), (5, []), (6, [])]:
        opened.clear()
        page = recall("maple", dest=dest)
        assert opened == [(1, chat) for chat in expected]
        assert page.scanned_chats == len(expected)
        assert all(hit.chat_id in expected for hit in page.matches)


def test_unknown_and_saturated_filters_still_verify_sources(database, recall):
    for chat in range(1, 7):
        _add(database, chat, f"maple {chat}")
    _add(database, 7, "Kelvin maple")
    _add(database, 8, "x" * 70_000 + " maple")
    _add(database, 9, "maple out of order")
    list(index.build_index(database, 1))
    with database.begin() as conn:
        conn.exec_driver_sql("UPDATE history_filter SET payload = x'00' WHERE chat_id = 1")
        conn.exec_driver_sql("UPDATE history_filter SET payload = NULL WHERE chat_id = 2")
        conn.exec_driver_sql("DELETE FROM history_filter WHERE chat_id = 3")
        conn.exec_driver_sql("UPDATE history_filter SET version = 0 WHERE chat_id = 4")
        conn.exec_driver_sql(
            "UPDATE history_filter SET generation = randomblob(16) WHERE chat_id = 5"
        )
        conn.execute(
            ChatSession.__table__.update()
            .where(ChatSession.chat_session_id == 6)
            .values(chat_history=json.dumps([{"user": "edited maple"}]))
        )
    assert {hit.chat_id for hit in recall("maple", limit=10).matches} == set(range(1, 10))
    assert [hit.chat_id for hit in recall("Kelvin").matches] == [7]
    assert not recall("order maple", match="phrase").matches
    assert [hit.chat_id for hit in recall("order maple").matches] == [9]


def test_filter_budget_and_source_budget_are_independent(database, recall, monkeypatch):
    monkeypatch.setattr(index, "_READ_BATCH", 2)
    monkeypatch.setattr(index, "FILTER_LIMIT", 4)
    for chat in range(1, 6):
        _add(database, chat, "old target" if chat == 1 else "noise")
    list(index.build_index(database, 1))
    first = recall("target")
    assert not first.matches and first.before_chat_id == 2 and first.scanned_chats == 4
    older = recall("target", before_chat_id=first.before_chat_id)
    assert older.matches[0].chat_id == 1 and older.scanned_chats == 1
    assert older.before_chat_id is None
    assert recall("absent", before_chat_id=5).before_chat_id is None
    overflow = recall("noise", limit=1)
    assert len(overflow.matches) == 1 and overflow.before_chat_id == 2
    assert not overflow.truncated  # Repeated evidence occupies one slot.


def test_disabled_damaged_or_bypassed_index_keeps_e1_path(database, recall, monkeypatch):
    from app.services import conversation_search as search

    monkeypatch.setattr(search, "EVIDENCE_CHAT_LIMIT", 1)
    _add(database, 1, "The old target is π.")
    _add(database, 2, "new")
    assert not recall("target").matches
    assert not inspect(database).has_table("history_filter")
    list(index.build_index(database, 1))
    assert recall("target").matches
    for query in ("π", "an"):
        assert recall(query).before_chat_id == 2
    with database.begin() as conn:
        conn.exec_driver_sql("DROP TRIGGER history_filter_chat_update")
    assert recall("target").before_chat_id == 2
    index.clear_index(database)
    assert recall("target").before_chat_id == 2


@pytest.mark.parametrize(("revoked", "expected"), [(1, []), (2, [1])])
def test_revoke_during_filtering_restarts_with_live_scope(
    database, recall, monkeypatch, revoked, expected
):
    _add(database)
    _add(database, 2, "confidential maple")
    list(index.build_index(database, 1))

    def revoke(*args):
        monkeypatch.setattr(index, "open_filter", open_filter)
        with database.begin() as conn:
            conn.exec_driver_sql(
                "UPDATE chat_session SET memory_enabled = 0 WHERE chat_session_id = ?", (revoked,)
            )
        return open_filter(*args)

    monkeypatch.setattr(index, "open_filter", revoke)
    page = recall("maple")
    assert [hit.chat_id for hit in page.matches] == expected
    assert page.scanned_chats == len(expected)
    assert not page.truncated and page.before_chat_id is None


def test_edit_during_source_verification_discards_evidence(database, recall, monkeypatch):
    from app.services import conversation_search as search

    _add(database)
    list(index.build_index(database, 1))
    rank = search.ranked_evidence

    def edit(*args, **kwargs):
        result = rank(*args, **kwargs)
        with database.begin() as conn:
            conn.exec_driver_sql("UPDATE chat_session SET local_only_taint = 1")
        return result

    monkeypatch.setattr(search, "ranked_evidence", edit)
    page = recall("maple")
    assert not page.matches and page.truncated


@pytest.mark.parametrize(
    ("budget", "writes", "expected_scans", "expected_ids"),
    [(2, 1, 2, [1]), (2, 2, 2, [1]), (1, 1, 1, [1])],
)
def test_unrelated_commit_during_verification(
    database, recall, monkeypatch, budget, writes, expected_scans, expected_ids
):
    from app.services import conversation_search as search

    _add(database)
    list(index.build_index(database, 1))
    monkeypatch.setattr(search, "EVIDENCE_CHAT_LIMIT", budget)
    rank = search.ranked_evidence
    scans = 0

    def write_elsewhere(*args, **kwargs):
        nonlocal scans
        result = rank(*args, **kwargs)
        scans += 1
        if scans <= writes:
            _add(database, scans + 1, user_id=2)
        return result

    monkeypatch.setattr(search, "ranked_evidence", write_elsewhere)
    page = recall("maple")
    assert scans == expected_scans
    assert [hit.chat_id for hit in page.matches] == expected_ids
    assert page.scanned_chats == len(expected_ids)
    assert page.truncated and page.before_chat_id is None


@pytest.mark.parametrize(
    "message",
    [
        "database is locked",
        "disk I/O error",
        "no such table: chat_session",
        # Matching driver text is not evidence that the installed cache changed.
        "no such table: history_filter",
        "no such column: history_filter.payload",
    ],
)
def test_database_failure_during_selection_is_not_retried(database, recall, monkeypatch, message):
    _add(database)
    list(index.build_index(database, 1))

    def fail(*args):
        raise OperationalError("SELECT", {}, RuntimeError(message))

    monkeypatch.setattr(index, "select_candidates", fail)
    with pytest.raises(OperationalError, match=message):
        recall("maple")


def test_cancel_or_lock_during_filtering_never_returns_a_miss(database, recall, monkeypatch):
    _add(database)
    list(index.build_index(database, 1))
    stop = Event()

    def interrupt(*args):
        stop.set()
        return open_filter(*args)

    monkeypatch.setattr(index, "open_filter", interrupt)
    with pytest.raises(CancelledError):
        recall("absent", cancel=stop)

    def lock(*args):
        monkeypatch.setattr(storage_key, "get_storage_master_key", lambda: None)
        return open_filter(*args)

    monkeypatch.setattr(index, "open_filter", lock)
    with pytest.raises(crypto.DecryptionError):
        recall("absent")
    with pytest.raises(crypto.DecryptionError):
        recall("maple")


def test_index_preserves_ordered_evidence_date_bounds_and_overflow(database, recall):
    from datetime import date

    for chat, message in enumerate(
        ["old", "Design API now", "Use the API design", "Rapid API design", "Design API now"], 1
    ):
        _add(database, chat, message)
    with database.begin() as conn:
        conn.execute(
            ChatSession.__table__.update()
            .where(ChatSession.chat_session_id == 1)
            .values(
                chat_history=json.dumps(
                    [
                        {"user": "API design old", "timestamp": "2025-01-01T00:00:00Z"},
                        {"ai": "API design current", "timestamp": "2026-01-01T00:00:00Z"},
                    ]
                )
            )
        )
    options = [{}, {"match": "phrase"}, {"limit": 1}, {"date_from": date(2026, 1, 1)}]
    reference = [recall("api design", **args) for args in options]
    assert reference[2].truncated
    assert [hit.snippet for hit in reference[3].matches] == ["API design current"]
    list(index.build_index(database, 1))
    assert [recall("api design", **args) for args in options] == reference


def test_exact_source_limit_can_still_prove_complete_coverage(database, recall, monkeypatch):
    from app.services import conversation_search as search

    monkeypatch.setattr(search, "EVIDENCE_CHAT_LIMIT", 2)
    _add(database, 1, "unrelated")
    _add(database, 2, "maple orchard")
    _add(database, 3, "maple leaf")
    list(index.build_index(database, 1))
    complete = recall("maple")
    assert complete.scanned_chats == 3 and complete.before_chat_id is None
    with database.begin() as conn:
        conn.exec_driver_sql("DELETE FROM history_filter WHERE chat_id = 1")
    partial = recall("maple")
    assert partial.matches == complete.matches
    assert partial.scanned_chats == 2 and partial.before_chat_id == 2


def test_concurrent_edit_with_empty_window_uses_unindexed_scan(database, recall, monkeypatch):
    _add(database, 1, "noise")
    list(index.build_index(database, 1))
    rank = search.ranked_evidence
    scans = 0

    def edit(*args, **kwargs):
        nonlocal scans
        result = rank(*args, **kwargs)
        scans += 1
        if scans == 1:
            with database.begin() as conn:
                conn.execute(
                    ChatSession.__table__.update()
                    .where(ChatSession.chat_session_id == 1)
                    .values(chat_history=json.dumps([{"user": "maple update"}]))
                )
        return result

    monkeypatch.setattr(search, "ranked_evidence", edit)
    page = recall("maple")
    assert scans == 2
    assert [hit.chat_id for hit in page.matches] == [1]


def test_non_ascii_chats_stay_selective_in_the_index(database, recall, monkeypatch):
    _add(database, 1, "We\u2019re shipping the caf\u00e9 dashboard \u2014 v2\u2026 \U0001f680")
    _add(database, 2, "Plain maple notes")
    list(index.build_index(database, 1))
    select_window = index.select_candidates
    windows = []

    def record(*args):
        window = select_window(*args)
        windows.append(list(window.chat_ids))
        return window

    monkeypatch.setattr(index, "select_candidates", record)
    assert [hit.chat_id for hit in recall("dashboard").matches] == [1]
    assert [hit.chat_id for hit in recall("maple").matches] == [2]
    assert not recall("quarterly report").matches
    assert windows == [[1], [2], []]


def test_concurrent_cache_drop_during_read_snapshot_falls_back(database, recall, monkeypatch):
    _add(database)
    list(index.build_index(database, 1))
    real_read = index.read_snapshot

    def drop_mid_snapshot(conn, cache=index.Cache.FILTER):
        index.clear_index(database, cache)
        raise OperationalError("PRAGMA", {}, RuntimeError("schema changed"))

    monkeypatch.setattr(index, "read_snapshot", drop_mid_snapshot)
    assert recall("maple").matches[0].chat_id == 1
    assert not inspect(database).has_table("history_filter")

    # An OperationalError during read_snapshot while the cache stays intact must still surface.
    list(index.build_index(database, 1))

    def locked_snapshot(conn, cache=index.Cache.FILTER):
        raise OperationalError("PRAGMA", {}, RuntimeError("database is locked"))

    monkeypatch.setattr(index, "read_snapshot", locked_snapshot)
    with pytest.raises(OperationalError, match="database is locked"):
        recall("maple")

    # An absent optional semantic cache must not mask a real OperationalError on an intact filter.
    monkeypatch.setattr(index, "read_snapshot", real_read)
    monkeypatch.setenv("GEIST_SEMANTIC_RECALL", "1")

    def fail_select(*args):
        raise OperationalError("SELECT", {}, RuntimeError("database is locked"))

    monkeypatch.setattr(index, "select_candidates", fail_select)
    with pytest.raises(OperationalError, match="database is locked"):
        recall("blue maple")


def test_concurrent_cache_removal_falls_back_regardless_of_error_text(
    database, recall, monkeypatch
):
    _add(database)
    list(index.build_index(database, 1))

    def clear_then_fail(*args):
        index.clear_index(database)
        raise OperationalError("SELECT", {}, RuntimeError("localized driver message"))

    monkeypatch.setattr(index, "select_candidates", clear_then_fail)
    assert recall("maple").matches[0].chat_id == 1
    assert not inspect(database).has_table("history_filter")


def test_concurrent_clear_falls_back_and_does_not_recreate_index(database, recall, monkeypatch):
    _add(database)
    list(index.build_index(database, 1))
    select_window = index.select_candidates

    def clear_then_select(*args):
        index.clear_index(database)
        return select_window(*args)

    monkeypatch.setattr(index, "select_candidates", clear_then_select)
    assert recall("maple").matches[0].chat_id == 1
    assert not inspect(database).has_table("history_filter")


_UNIT = [0.6, 0.8] + [0.0] * (e5.DIMENSIONS - 2)


@pytest.fixture
def encoder():
    calls = []

    def encode(texts, kind, cancel):
        assert kind == "passage"
        calls.extend(texts)
        return [_UNIT] * len(texts)

    return SimpleNamespace(encode=encode, calls=calls)


def _semantic_rows(engine):
    with engine.connect() as conn:
        return conn.exec_driver_sql(
            "SELECT chat_id, generation, version, payload FROM history_semantic ORDER BY chat_id"
        ).all()


def _vectors(row):
    return semantic.open_vectors(
        row.payload, index._key(index.Cache.SEMANTIC), 1, row.chat_id, row.generation, row.version
    )


def test_semantic_scope_and_source_binding(database, tmp_path, encoder):
    turn = {"turn_id": "stable-id", "user": "Blue maple", "ai": "Tuesday", "tool_calls": "secret"}
    _add(database, chat_history=json.dumps([turn, {"ai": "  ", "artifacts": "private"}]))
    _add(database, 2, memory_mode="private")
    _add(database, 3, folder_id=1)
    _add(database, 4, folder_id=2)
    _add(database, 5, local_only_taint=True)
    _add(database, 6, memory_enabled=False)
    _add(database, 7, user_id=2)
    assert not inspect(database).has_table("history_semantic")
    assert sum(p.built for p in semantic.build_semantic_index(database, 1, encoder)) == 3
    assert (
        encoder.calls == ["Blue maple", "Tuesday"] + ["Blue maple project", "Release Tuesday"] * 2
    )
    rows = _semantic_rows(database)
    assert [r.chat_id for r in rows] == [1, 2, 3]
    assert all(crypto.is_encrypted_bytes(row.payload) for row in rows)
    assert not inspect(database).has_table("history_filter")
    records = _vectors(rows[0])
    assert len(records) == 2 * semantic._RECORD_SIZE
    disk = (tmp_path / "geist.sqlite3").read_bytes()
    assert pack_vector(_UNIT) not in disk and b"Blue maple" not in disk
    for role, name in enumerate(("user", "ai")):
        offset = role * semantic._RECORD_SIZE
        source = bytes.fromhex(
            search.message_source_id(ChatSession(user_id=1, chat_session_id=1), turn, 0, name)
        )
        assert source not in disk
        assert semantic._HEADER.unpack_from(records, offset) == (
            source,
            0,
            role,
            0,
            len(turn[name]),
        )
        assert records[
            offset + semantic._HEADER.size : offset + semantic._RECORD_SIZE
        ] == pack_vector(_UNIT)
    encoder.calls.clear()
    assert sum(p.current for p in semantic.build_semantic_index(database, 1, encoder)) == 3
    assert not encoder.calls and _semantic_rows(database) == rows
    with database.begin() as conn:
        conn.execute(
            ChatSession.__table__.update()
            .where(ChatSession.chat_session_id == 1)
            .values(chat_history=json.dumps([{**turn, "ai": "Wednesday"}]))
        )
    list(semantic.build_semantic_index(database, 1, encoder))
    assert encoder.calls == ["Blue maple", "Wednesday"]
    assert _vectors(_semantic_rows(database)[0])[:32] != records[:32]


def test_semantic_repair_and_recipe_change(database, encoder, monkeypatch):
    _add(database)
    list(semantic.build_semantic_index(database, 1, encoder))
    row = _semantic_rows(database)[0]
    key = index._key(index.Cache.SEMANTIC)
    for workspace, chat, generation, version in [
        (2, 1, row.generation, row.version),
        (1, 2, row.generation, row.version),
        (1, 1, bytes(16), row.version),
        (1, 1, row.generation, row.version + 1),
    ]:
        assert semantic.open_vectors(row.payload, key, workspace, chat, generation, version) is None
    assert (
        semantic.open_vectors(row.payload, index._key(), 1, 1, row.generation, row.version) is None
    )
    monkeypatch.setattr(e5, "ENCODING_ID", "new-revision")
    assert _vectors(row) is None
    assert next(semantic.build_semantic_index(database, 1, encoder)).built == 1
    with database.begin() as conn:
        conn.exec_driver_sql("UPDATE history_semantic SET payload = ?", (row.payload[:-1],))
    assert next(semantic.build_semantic_index(database, 1, encoder)).built == 1
    with database.begin() as conn:
        conn.exec_driver_sql("DROP TRIGGER history_semantic_chat_update")
        conn.exec_driver_sql("UPDATE chat_session SET chat_history = 'invalid'")
    assert next(semantic.build_semantic_index(database, 1, encoder)).deferred == 1
    assert _semantic_rows(database)[0].payload is None


def test_semantic_long_message_offsets_and_whole_chat_budget(database, encoder, monkeypatch):
    _add(database, message="abcdefghij")
    original = encoder.encode

    def limited(texts, kind, cancel):
        if any(len(t) > 8 for t in texts):
            raise e5.InputTooLongError()
        return original(texts, kind, cancel)

    encoder.encode = limited
    monkeypatch.setattr(semantic, "_MAX_PASSAGES", 3)
    assert next(semantic.build_semantic_index(database, 1, encoder)).deferred == 1
    assert _semantic_rows(database)[0].payload is None
    encoder.calls.clear()
    monkeypatch.setattr(semantic, "_MAX_PASSAGES", 4)
    assert next(semantic.build_semantic_index(database, 1, encoder)).built == 1
    assert encoder.calls == ["abcde", "fghij", "Release", " Tuesday"]
    records = _vectors(_semantic_rows(database)[0])
    assert [
        semantic._HEADER.unpack_from(records, i * semantic._RECORD_SIZE)[2:] for i in range(4)
    ] == [(0, 0, 5), (0, 5, 10), (1, 0, 7), (1, 7, 15)]


@pytest.mark.parametrize("action", ["revoke", "lock", "cancel", "fail"])
def test_semantic_interrupt_during_encode(database, encoder, monkeypatch, action):
    _add(database)
    _add(database, 2)
    cancel = Event()
    worker = semantic.build_semantic_index(database, 1, encoder, cancel=cancel)
    first = next(worker)
    assert first.built == 1

    def interrupt(*args):
        if action == "revoke":
            with database.begin() as conn:
                conn.exec_driver_sql(
                    "UPDATE chat_session SET local_only_taint = 1 WHERE chat_session_id = 2"
                )
        elif action == "lock":
            patch.setattr(storage_key, "get_storage_master_key", lambda: None)
        elif action == "cancel":
            cancel.set()
        else:
            raise e5.EncoderUnavailableError()
        return [_UNIT, _UNIT]

    with monkeypatch.context() as patch:
        patch.setattr(encoder, "encode", interrupt)
        if action == "revoke":
            assert next(worker).deferred == 1
            assert len(_semantic_rows(database)) == 1
            return
        with pytest.raises(
            {"lock": RuntimeError, "cancel": CancelledError, "fail": e5.EncoderUnavailableError}[
                action
            ]
        ):
            next(worker)
    assert _semantic_rows(database)[1].payload is None
    assert next(semantic.build_semantic_index(database, 1, encoder, after=first.cursor)).built == 1


def test_semantic_empty_oversize_and_locked(database, monkeypatch, encoder):
    _add(database, chat_history="[]")
    _add(database, 2, chat_history=json.dumps([{"user": "a"}] * (semantic._MAX_PASSAGES + 1)))
    with monkeypatch.context() as patch:
        patch.setattr(storage_key, "get_storage_master_key", lambda: None)
        with pytest.raises(RuntimeError, match="unlocked"):
            list(semantic.build_semantic_index(database, 1, encoder))
    assert not inspect(database).has_table("history_semantic")
    assert list(semantic.build_semantic_index(database, 1, encoder)) == [
        index.Progress(cursor=1, built=1),
        index.Progress(cursor=2, deferred=1),
    ]
    empty, large = _semantic_rows(database)
    assert _vectors(empty) == b"" and _vectors(large) is None
    assert not encoder.calls


def test_semantic_cli_isolated_and_offline(database, tmp_path, capsys, monkeypatch):
    from app.services import local_models

    _add(database)
    list(index.build_index(database, 1))
    original = _rows(database)
    monkeypatch.setenv("GEIST_MODEL_HOME", str(tmp_path / "missing"))
    args = ["--semantic", "--data-dir", str(tmp_path)]
    assert cli.main(["history-index", "build", *args]) == 1
    captured = capsys.readouterr()
    assert "encoder" in captured.err
    assert "Traceback" not in captured.err
    assert not inspect(database).has_table("history_semantic")
    store = SimpleNamespace(
        status=lambda _: {"status": "installed", "runtime_ready": True, "path": str(tmp_path)},
        shutdown=lambda: None,
    )
    monkeypatch.setattr(local_models, "history_encoder_store", lambda: store)
    monkeypatch.setattr(e5, "verify_files", lambda *args: None)
    monkeypatch.setattr(e5, "_load", lambda _: lambda texts: [_UNIT] * len(texts))
    assert cli.main(["history-index", "build", *args]) == 0
    assert json.loads(capsys.readouterr().out) == {"built": 1, "current": 0, "deferred": 0}
    assert _vectors(_semantic_rows(database)[0])
    monkeypatch.setattr(storage_key, "get_storage_master_key", lambda: None)
    monkeypatch.setattr(local_models, "history_encoder_store", lambda: pytest.fail("model access"))
    assert cli.main(["history-index", "clear", *args]) == 0
    assert not inspect(database).has_table("history_semantic")
    assert _rows(database) == original


@pytest.mark.skipif(not os.getenv("GEIST_E5_DIR"), reason="requires a local E5 snapshot")
def test_real_semantic_backfill(database):
    _add(database, message="blue maple " * 900)
    encoder = e5.HistoryEncoder(Path(os.environ["GEIST_E5_DIR"]))
    try:
        assert next(semantic.build_semantic_index(database, 1, encoder)).built == 1
        assert len(_vectors(_semantic_rows(database)[0])) > 2 * semantic._RECORD_SIZE
        assert next(semantic.build_semantic_index(database, 1, encoder)).current == 1
    finally:
        encoder.close()


def test_scoped_semantic_scan(database, encoder):
    """Offline cost baseline only. Never read a payload outside the destination scope."""
    from sqlalchemy.orm import Session

    count = 1000 if os.getenv("GEIST_RECALL_SCALE") == "1" else 8
    with database.begin() as conn:
        conn.execute(
            ChatSession.__table__.insert(),
            [
                {
                    "chat_session_id": chat,
                    "user_id": 1,
                    "chat_history": json.dumps([{"user": "Request", "ai": "Reply"}] * 5),
                }
                for chat in range(1, count + 1)
            ],
        )
    _add(database, count + 1, memory_mode="private")
    _add(database, count + 2, folder_id=1)
    assert sum(p.built for p in semantic.build_semantic_index(database, 1, encoder)) == count + 2
    vectors = table(
        "history_semantic",
        *(column(name) for name in ("workspace_id", "chat_id", "generation", "version", "payload")),
    )
    v = vectors.c
    times = []
    with Session(database) as session:
        for _ in range(3):
            start = perf_counter()
            rows = (
                search._recall_rows(session, 1, 1)
                .join(
                    vectors,
                    (v.chat_id == ChatSession.chat_session_id)
                    & (v.workspace_id == ChatSession.user_id),
                )
                .with_entities(v.chat_id, v.generation, v.version, v.payload)
            )
            scored = size = 0
            for row in rows.yield_per(16):
                assert 1 <= row.chat_id <= count
                payload = _vectors(row)
                size += len(row.payload)
                for offset in range(0, len(payload), semantic._RECORD_SIZE):
                    vector = unpack_vector(
                        payload[offset + semantic._HEADER.size : offset + semantic._RECORD_SIZE],
                        e5.DIMENSIONS,
                    )
                    assert cosine_similarity(_UNIT, vector) == pytest.approx(1.0)
                    scored += 1
            times.append(perf_counter() - start)
            assert scored == count * 10
    print(f"Scoped E5 scan: {scored} passages, {size} encrypted bytes, median {median(times):.3f}s")


@pytest.fixture
def semantic_build(database, monkeypatch):
    monkeypatch.setenv("GEIST_SEMANTIC_RECALL", "1")
    monkeypatch.setattr(hybrid, "_query_vector", lambda query, cancel: _UNIT)

    def build(*related, filters=True):
        def encode(texts, kind, cancel):
            return [
                _UNIT if text in related else [0.0, 0.0, 1.0] + [0.0] * (e5.DIMENSIONS - 3)
                for text in texts
            ]

        if filters:
            list(index.build_index(database, 1))
        list(semantic.build_semantic_index(database, 1, SimpleNamespace(encode=encode)))

    return build


def test_hybrid_scopes_vectors_before_scoring_and_keeps_lexical_first(
    database, recall, semantic_build, monkeypatch
):
    _add(database, 1, "The laptop stays in airplane mode.")
    _add(database, 2, "Offline inference")
    _add(database, 3, memory_mode="private")
    _add(database, 4, folder_id=1)
    _add(database, 5, user_id=2)
    _add(database, 6, local_only_taint=True)
    _add(database, 7, memory_enabled=False)
    semantic_build("The laptop stays in airplane mode.", "Blue maple project")
    opened = []
    original = semantic.open_vectors

    def record(payload, key, workspace, chat, generation, version):
        opened.append(chat)
        return original(payload, key, workspace, chat, generation, version)

    monkeypatch.setattr(semantic, "open_vectors", record)
    page = recall("offline inference")
    assert opened == [2, 1]
    assert [hit.chat_id for hit in page.matches] == [2, 1]
    assert page.scanned_chats == 2 and not page.truncated
    assert [hit.chat_id for hit in recall("offline inference", limit=1).matches] == [2]
    assert [hit.chat_id for hit in recall("offline inference", before_chat_id=2).matches] == [1]
    assert len(recall("airplane mode").matches) == 1
    assert not recall("offline inference", dest=7).matches
    assert not recall("remote inference", dest=3, date_from="2026-01-01").matches


def test_hybrid_requires_explicit_opt_in_and_safe_query(
    database, recall, semantic_build, monkeypatch
):
    from app.schemas.conversation_search import RecallParams

    _add(database)
    semantic_build("Blue maple project")
    monkeypatch.setattr(hybrid, "_query_vector", lambda *_: pytest.fail("unexpected inference"))
    for query in (
        "HX-419",
        "ticket HX-419",
        "missing API",
        "FOO_BAR",
        "maples",
        "publish without approval",
    ):
        assert not recall(query).matches
    assert not recall("cobalt tree", match="phrase").matches
    assert not search.search_for_recall(1, 1, RecallParams(query="cobalt tree")).matches
    monkeypatch.delenv("GEIST_SEMANTIC_RECALL")
    assert not recall("cobalt tree").matches


def test_hybrid_budgets_ambiguity_and_fallback(database, recall, semantic_build, monkeypatch):
    _add(database, 1, "related")
    _add(database, 2, "different")
    _add(database, 3, "literal match")
    semantic_build("related", "different")
    assert not recall("missing terms").matches
    with database.begin() as conn:
        conn.exec_driver_sql("UPDATE history_semantic SET payload = x'00' WHERE chat_id = 2")
    partial = recall("literal match")
    assert [hit.chat_id for hit in partial.matches] == [3, 1] and partial.truncated
    monkeypatch.setattr(search, "EVIDENCE_CHAT_LIMIT", 1)
    limited = recall("literal match")
    assert [hit.chat_id for hit in limited.matches] == [3] and limited.truncated
    monkeypatch.setattr(hybrid, "_PASSAGE_LIMIT", 1)
    assert not recall("missing terms").matches

    def unavailable(*args):
        raise e5.EncoderUnavailableError()

    monkeypatch.setattr(hybrid, "_query_vector", unavailable)
    fallback = recall("literal match")
    assert [hit.chat_id for hit in fallback.matches] == [3] and fallback.truncated
    index.clear_index(database, index.Cache.SEMANTIC)
    assert recall("literal match").matches


def test_hybrid_cancellation_and_revocation_during_scoring(
    database, recall, semantic_build, monkeypatch
):
    _add(database)
    semantic_build("Blue maple project", filters=False)
    assert recall("missing terms").matches
    cancel = Event()
    original = semantic.open_vectors

    def interrupt(*args):
        cancel.set()
        return original(*args)

    monkeypatch.setattr(semantic, "open_vectors", interrupt)
    with pytest.raises(CancelledError):
        recall("missing terms", cancel=cancel)

    def revoke(*args):
        with database.begin() as conn:
            conn.exec_driver_sql("UPDATE chat_session SET local_only_taint = 1")
        return _UNIT

    monkeypatch.setattr(hybrid, "_query_vector", revoke)
    assert not recall("missing terms").matches


def test_saved_semantic_evidence_reopens_only_original_authorized_span(
    database, recall, semantic_build, monkeypatch
):
    from agents.models.tool_calling import ToolContext
    from app.schemas.conversation_search import CitationRequest, RecallQuery
    from app.services.history_search_tool import _search

    body = "before " * 219 + "abc" + "We chose the railway for our trip."
    turn = {"turn_id": "stable", "timestamp": "2026-01-10T12:00:00Z", "ai": body}
    _add(database, 1, chat_history="[]")
    _add(database, 2, chat_history=json.dumps([turn]))
    semantic_build(body[1536:])
    args = RecallQuery(query="travelling by train", date_from="2026-01-01")
    result = _search(ToolContext(workspace_id=1, chat_id=1, run_id="example"), args)
    [item] = json.loads(result.content)["evidence"]
    assert item["match"] == "semantic" and body[1536:] in item["excerpt"]
    assert "source_id" not in item and "signature" not in item
    [ref] = result.preview["sources"]
    assert ref["version"] == "semantic-v1" and ref["start"] == 1536
    request = CitationRequest(destination_chat_id=1, run_id="example", number=1)

    def save(**changes):
        call = {
            "name": "history.search",
            "status": "succeeded",
            "arguments": args.model_dump(mode="json"),
            "preview": {"sources": [{**ref, **changes}]},
        }
        answer = {"run_id": "example", "status": "completed", "tool_calls": [call]}
        update(1, [answer])

    def update(chat, history):
        with database.begin() as conn:
            conn.execute(
                ChatSession.__table__.update()
                .where(ChatSession.chat_session_id == chat)
                .values(chat_history=json.dumps(history))
            )

    save()
    index.clear_index(database, index.Cache.SEMANTIC)
    monkeypatch.delenv("GEIST_SEMANTIC_RECALL")
    monkeypatch.setattr(hybrid, "_query_vector", lambda *_: pytest.fail("citation ran inference"))
    preview = search.resolve_citation(1, request)
    assert preview.snippet == item["excerpt"] and preview.role == "ai"
    for change in [{"start": 0}, {"role": "user"}, {"version": "unknown"}, {"signature": "0" * 64}]:
        save(**change)
        assert search.resolve_citation(1, request) is None
    args.query = "unrelated question"
    save()
    assert search.resolve_citation(1, request) is None
    args.query = "travelling by train"
    save()
    update(2, [{"user": "another"}, turn])
    assert search.resolve_citation(1, request).turn_index == 1
    for invalid in ([turn, turn], [{**turn, "ai": body + "!"}], []):
        update(2, invalid)
        assert search.resolve_citation(1, request) is None
    update(2, [turn])
    with database.begin() as conn:
        conn.exec_driver_sql("UPDATE chat_session SET memory_enabled=0 WHERE chat_session_id=2")
    assert search.resolve_citation(1, request) is None


def test_hybrid_reuses_verified_encoder_until_shutdown(monkeypatch):
    calls = []

    def encode(texts, kind, cancel):
        calls.append((texts, kind))
        return [_UNIT]

    def provision():
        calls.append("load")
        return SimpleNamespace(encode=encode, close=lambda: calls.append("closed"))

    monkeypatch.setattr(hybrid, "_encoder", None)
    monkeypatch.setattr(semantic, "managed_encoder", provision)
    for _ in range(2):
        assert hybrid._query_vector("cold colors", None) == _UNIT
    hybrid.close_encoder()
    assert calls == ["load", (["cold colors"], "query"), (["cold colors"], "query"), "closed"]


def test_verified_semantic_near_miss_reports_partial_coverage(database, recall, semantic_build):
    message = "The meeting is on the second floor."
    _add(database, 1, message)
    semantic_build(message)
    page = recall("parking on the second floor")
    assert not page.matches and page.truncated and page.before_chat_id is None
    assert page.scanned_chats == 1
    assert recall("meeting on the second floor").matches


def test_hybrid_retry_after_unrelated_commit_keeps_semantic_hit(
    database, recall, semantic_build, monkeypatch
):
    _add(database, 1, "The laptop stays in airplane mode.")
    semantic_build("The laptop stays in airplane mode.")
    rank = search.ranked_evidence
    scans = 0

    def write_elsewhere(*args, **kwargs):
        nonlocal scans
        result = rank(*args, **kwargs)
        scans += 1
        if scans == 1:
            _add(database, 2, user_id=2)
        return result

    monkeypatch.setattr(search, "ranked_evidence", write_elsewhere)
    page = recall("offline inference")
    assert scans == 2
    assert [(hit.chat_id, hit.start) for hit in page.matches] == [(1, 0)]
    assert page.truncated and page.before_chat_id is None


def test_full_lexical_window_keeps_verified_semantic_hit(
    database, recall, semantic_build, monkeypatch
):
    # Saturated filters are lexical candidates that never verify.
    _add(database, 1, "x" * 70_000)
    _add(database, 2, "y" * 70_000)
    _add(database, 3, "The laptop stays in airplane mode.")
    semantic_build("The laptop stays in airplane mode.")
    monkeypatch.setattr(search, "EVIDENCE_CHAT_LIMIT", 2)
    opened = []
    scan = search._scan

    def record(rows, *args, **kwargs):
        opened.extend(chat for (chat,) in rows.with_entities(ChatSession.chat_session_id))
        return scan(rows, *args, **kwargs)

    monkeypatch.setattr(search, "_scan", record)
    page = recall("offline inference")
    assert sorted(opened) == [2, 3]
    assert [hit.chat_id for hit in page.matches] == [3]
    assert not page.truncated and page.before_chat_id == 2


def test_semantic_date_range_prefers_in_range_passage(database, recall, monkeypatch):
    from datetime import date

    from app.schemas.conversation_search import SemanticMatch

    old = "We took the train across Europe."
    recent = "Railway trip planning for spring."
    close = [0.95 * value for value in _UNIT]
    close[2] = (1 - 0.95**2) ** 0.5
    vectors = {old: _UNIT, recent: close}
    other = [0.0, 0.0, 0.0, 1.0] + [0.0] * (e5.DIMENSIONS - 4)
    for chat, (message, timestamp) in enumerate(
        [(old, "2025-06-01T00:00:00Z"), (recent, "2026-02-01T00:00:00Z")], 1
    ):
        _add(
            database,
            chat,
            chat_history=json.dumps([{"user": message, "timestamp": timestamp}]),
        )
    monkeypatch.setenv("GEIST_SEMANTIC_RECALL", "1")
    monkeypatch.setattr(hybrid, "_query_vector", lambda query, cancel: _UNIT)
    list(index.build_index(database, 1))
    encoder = SimpleNamespace(
        encode=lambda texts, kind, cancel: [vectors.get(t, other) for t in texts]
    )
    list(semantic.build_semantic_index(database, 1, encoder))
    assert [hit.chat_id for hit in recall("travelling by train").matches] == [1]
    page = recall("travelling by train", date_from=date(2026, 1, 1))
    assert [hit.chat_id for hit in page.matches] == [2]
    assert isinstance(page.matches[0], SemanticMatch) and page.truncated
    empty = recall("travelling by train", date_to=date(2024, 12, 31))
    assert not empty.matches and empty.truncated
    # With two admissible candidates, an out-of-range rejection leaves coverage complete.
    _add(
        database,
        3,
        chat_history=json.dumps([{"user": "Garden notes", "timestamp": "2026-03-01T00:00:00Z"}]),
    )
    list(index.build_index(database, 1))
    list(semantic.build_semantic_index(database, 1, encoder))
    complete = recall("travelling by train", date_from=date(2026, 1, 1))
    assert [hit.chat_id for hit in complete.matches] == [2]
    assert isinstance(complete.matches[0], SemanticMatch) and not complete.truncated


def test_semantic_date_range_keeps_in_range_passage_from_same_chat_and_source(
    database, recall, monkeypatch
):
    from datetime import date

    from sqlalchemy.orm import Session

    from app.schemas.conversation_search import RecallParams, SemanticMatch

    old = "We took the train across Europe."
    recent = "Railway trip planning for spring."
    close = [0.95 * value for value in _UNIT]
    close[2] = (1 - 0.95**2) ** 0.5
    vectors = {old: _UNIT, recent: close}
    other = [0.0, 0.0, 0.0, 1.0] + [0.0] * (e5.DIMENSIONS - 4)
    _add(
        database,
        1,
        chat_history=json.dumps(
            [
                {"user": old, "timestamp": "2025-06-01T00:00:00Z"},
                {"user": recent, "timestamp": "2026-02-01T00:00:00Z"},
            ]
        ),
    )
    monkeypatch.setenv("GEIST_SEMANTIC_RECALL", "1")
    monkeypatch.setattr(hybrid, "_query_vector", lambda query, cancel: _UNIT)
    list(index.build_index(database, 1))
    encoder = SimpleNamespace(
        encode=lambda texts, kind, cancel: [vectors.get(t, other) for t in texts]
    )
    list(semantic.build_semantic_index(database, 1, encoder))
    page = recall("travelling by train", date_from=date(2026, 1, 1))
    assert [(hit.chat_id, hit.turn_index) for hit in page.matches] == [(1, 1)]
    assert isinstance(page.matches[0], SemanticMatch) and page.truncated

    # Even within the same source id, a higher-scoring inadmissible passage cannot displace
    # a lower-scoring admissible passage regardless of passage order.
    same_source = "a" * 64
    for ordered in (
        [(same_source, 0, 0, 0, 10, _UNIT), (same_source, 1, 0, 10, 20, close)],
        [(same_source, 1, 0, 10, 20, close), (same_source, 0, 0, 0, 10, _UNIT)],
    ):
        monkeypatch.setattr(semantic, "passages", lambda _records, items=ordered: iter(items))
        with Session(database) as session:
            snapshot = index.read_snapshot(session.connection(), index.Cache.SEMANTIC)
            assert snapshot is not None
            rows = search._recall_rows(session, 1, 1).filter_by(local_only_taint=False)
            winner, partial = hybrid.select(
                rows,
                1,
                snapshot,
                RecallParams(query="travelling by train"),
                1,
                None,
                admissible=lambda candidate: candidate.turn == 1,
            )
        assert winner is not None and winner.turn == 1 and winner.start == 10
        assert partial is True


def test_semantic_reference_with_locked_key_is_unverified(monkeypatch):
    from app.schemas.conversation_search import RecallParams, SemanticReference

    ref = SemanticReference(
        number=1,
        chat_id=2,
        source_id="a" * 64,
        version="semantic-v1",
        role="ai",
        start=0,
        end=5,
        signature="0" * 64,
    )
    monkeypatch.setattr(storage_key, "get_storage_master_key", lambda: None)
    assert hybrid.authentic(1, 1, "run", RecallParams(query="travelling by train"), ref) is False
