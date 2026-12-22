"""Local controls, worker lifecycle and end-to-end approved recall on synthetic chats."""

import json
import secrets
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

import pytest
from sqlalchemy import inspect

from app.models.database import database
from app.models.database.chat_session import ChatSession
from app.schemas.conversation_search import RecallParams
from app.security import storage_key
from app.security.operator import OperatorCapability, OperatorPrincipal, get_operator_principal
from app.services import (
    conversation_search,
    history_encoder,
    local_models,
    recall_runtime,
    semantic_history_index,
    semantic_recall,
)


URL = "/api/v1/recall"


@pytest.fixture
def controls(workspace_client, monkeypatch):
    key = secrets.token_bytes(32)
    monkeypatch.setattr(storage_key, "get_storage_master_key", lambda: key)
    monkeypatch.delenv("GEIST_SEMANTIC_RECALL", raising=False)
    monkeypatch.setattr(recall_runtime, "_INTERVAL", 0.05)
    calls = []
    state = {
        "status": "installed",
        "runtime_ready": True,
        "path": "private pathname",
        "error": "private error",
    }

    def action(name):
        def record(artifact):
            assert artifact == local_models.HISTORY_ENCODER.id
            calls.append(name)

        return record

    store = SimpleNamespace(
        status=lambda _: state,
        request_download=action("download"),
        cancel_download=action("cancel"),
        remove_artifact=action("remove"),
        shutdown=lambda: None,
    )
    monkeypatch.setattr(local_models, "history_encoder_store", lambda: store)
    return workspace_client, state, calls


def test_recall_download_requires_explicit_local_consent(controls, monkeypatch, caplog):
    client, state, calls = controls
    state["status"] = "not_installed"
    response = client.get(URL)
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    assert not response.json()["enabled"]
    assert "private" not in response.text
    assert not inspect(database.Engine).has_table("history_semantic")
    assert client.post(URL, json={"action": "enable"}).status_code == 409
    assert client.post(URL, json={"action": "download"}).status_code == 400
    for invalid in (
        {"consent": "true"},
        {"consent": True, "model": "other"},
        {"consent": True, "workspace": 2},
    ):
        assert client.post(URL, json={"action": "download", **invalid}).status_code == 422
    assert not calls
    for action in ("download", "cancel", "remove"):
        assert client.post(URL, json={"action": action, "consent": True}).status_code == 200
    assert calls == ["download", "cancel", "remove"]

    def fail(_):
        raise OSError("private path")

    monkeypatch.setattr(client.app.state.recall._store, "request_download", fail)
    response = client.post(URL, json={"action": "download", "consent": True})
    assert response.status_code == 503 and "private" not in response.text
    assert "Recall control download failed (OSError)" in caplog.text
    assert "private path" not in caplog.text


@pytest.mark.parametrize("local,write", [(False, True), (True, False)])
def test_recall_denies_remote_and_read_only_operators(controls, local, write):
    client, _, calls = controls
    principal = OperatorPrincipal(
        "test",
        "test",
        1,
        local,
        frozenset(
            [OperatorCapability.SETTINGS_WRITE] if write else [OperatorCapability.WORKSPACE_READ]
        ),
    )
    client.app.dependency_overrides[get_operator_principal] = lambda: principal
    try:
        assert client.get(URL).status_code == 403
        assert client.post(URL, json={"action": "download", "consent": True}).status_code == 403
        assert not calls
    finally:
        client.app.dependency_overrides.pop(get_operator_principal)


def _add(chat, message, **scope):
    with database.Engine.begin() as conn:
        conn.execute(
            ChatSession.__table__.insert(),
            {
                "user_id": 1,
                "chat_session_id": chat,
                "chat_history": json.dumps([{"user": message}]),
                **scope,
            },
        )


def _wait(client, phase, *, until=lambda: True):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        status = client.get(URL).json()
        if status["phase"] == phase and until():
            return status
        sleep(0.02)
    pytest.fail(f"Unexpected state {status}")


def test_automatic_recall_is_incremental_resumable_and_stops(controls, monkeypatch):
    client, state, calls = controls
    _add(1, "Destination")
    _add(2, "Use the train")
    _add(3, "Should stay private", local_only_taint=True)
    _add(4, "Disabled", memory_enabled=False)
    _add(5, "Foreign", user_id=2)

    def encode(texts, kind, cancel):
        calls.extend(texts)
        target = [1.0] + [0.0] * 383
        other = [0.0, 1.0] + [0.0] * 382
        return [target if kind == "query" or text == "Use the train" else other for text in texts]

    encoder = SimpleNamespace(encode=encode, close=lambda: None)
    monkeypatch.setattr(semantic_history_index, "managed_encoder", lambda: encoder)

    def search():
        return conversation_search.search_for_recall(
            1, 1, RecallParams(query="rail transport"), collect_evidence=True
        )

    assert client.post(URL, json={"action": "enable"}).json()["enabled"]
    _wait(client, "ready", until=lambda: "Use the train" in calls)
    assert [hit.chat_id for hit in search().matches] == [2]
    _add(6, "New conversation")
    _wait(client, "ready", until=lambda: "New conversation" in calls)
    assert calls == ["Destination", "Use the train", "rail transport", "New conversation"]
    assert client.post(URL, json={"action": "remove"}).status_code == 409
    assert client.post(URL, json={"action": "clear"}).status_code == 409
    runtime = client.app.state.recall
    runtime.shutdown()
    runtime.start()
    _wait(client, "ready")
    assert calls.count("Use the train") == 1
    client.post(URL, json={"action": "rebuild"}).raise_for_status()
    _wait(client, "ready", until=lambda: calls.count("Use the train") == 2)
    assert calls.count("Use the train") == 2
    assert not client.post(URL, json={"action": "disable"}).json()["enabled"]
    monkeypatch.setenv("GEIST_SEMANTIC_RECALL", "1")
    assert not search().matches
    assert runtime._worker is None
    client.post(URL, json={"action": "clear"}).raise_for_status()
    assert not inspect(database.Engine).has_table("history_semantic")
    assert inspect(database.Engine).has_table("history_filter")
    assert not client.get(URL).json()["enabled"]
    assert "download" not in calls


def test_disable_cancels_active_backfill(controls, monkeypatch):
    client, _, _ = controls
    _add(1, "Document")
    started = Event()
    stopped = Event()

    def wait(texts, kind, cancel):
        started.set()
        if cancel.wait(4):
            stopped.set()
        raise history_encoder.EncoderUnavailableError()

    monkeypatch.setattr(
        semantic_history_index,
        "managed_encoder",
        lambda: SimpleNamespace(encode=wait, close=lambda: None),
    )
    with monkeypatch.context() as patch:
        patch.setattr(storage_key, "get_storage_master_key", lambda: None)
        assert client.post(URL, json={"action": "enable"}).status_code == 409
    client.post(URL, json={"action": "enable"}).raise_for_status()
    assert started.wait(3)
    client.post(URL, json={"action": "disable"}).raise_for_status()
    assert stopped.is_set()
    with database.Engine.connect() as conn:
        assert conn.exec_driver_sql("SELECT payload FROM history_semantic").scalar_one() is None


@pytest.mark.parametrize(
    "query,message",
    [
        ("we now send invoices by email", "We now send receipts by email."),
        ("parking on the second floor", "The meeting is on the second floor."),
        (
            "remove employee records after seven years",
            "Archive customer records after seven years.",
        ),
        ("move violin practice to the afternoon", "Move choir practice to the afternoon."),
    ],
)
def test_rejects_shared_phrases_with_different_subjects(query, message):
    assert semantic_recall.near_miss(query, message)
    assert not semantic_recall.near_miss(query, query)
    assert not semantic_recall.near_miss(query, "A completely different paraphrase")


@pytest.mark.parametrize(
    "query,message",
    [
        ("how do we back up the database", "We back up our database every night to the NAS."),
        (
            "when is the team offsite in spring",
            "The team offsite is scheduled for the spring retreat at the lake.",
        ),
        (
            "what did we decide about the backups for our servers",
            "We decided the server backup runs hourly.",
        ),
        ("move standup to the afternoon", "The standup moved to the afternoon."),
    ],
)
def test_keeps_paraphrases_that_share_only_function_words(query, message):
    assert not semantic_recall.near_miss(query, message)


@pytest.mark.parametrize(
    "singular,plural",
    [
        ("process", "processes"),
        ("business", "businesses"),
        ("class", "classes"),
        ("address", "addresses"),
        ("box", "boxes"),
        ("watch", "watches"),
        ("crash", "crashes"),
        ("quiz", "quizes"),
        ("invoice", "invoices"),
        ("release", "releases"),
    ],
)
def test_stem_aligns_sibilant_plurals(singular, plural):
    assert semantic_recall._stem(singular) == semantic_recall._stem(plural)


def test_near_miss_handles_sibilant_plurals():
    assert semantic_recall.near_miss(
        "update billing processes for enterprise",
        "Update onboarding process for enterprise.",
    )
    assert semantic_recall.near_miss(
        "audit business class fares",
        "Audit economy classes fares.",
    )
    assert not semantic_recall.near_miss(
        "review process for small business",
        "Review processes for small businesses.",
    )


def test_real_manager_with_synthetic_local_download(workspace_client, tmp_path, monkeypatch):
    import hashlib
    from pathlib import Path

    import huggingface_hub

    monkeypatch.setenv("GEIST_MODEL_HOME", str(tmp_path / "models"))
    monkeypatch.delenv("GEIST_SEMANTIC_RECALL", raising=False)
    key = secrets.token_bytes(32)
    monkeypatch.setattr(storage_key, "get_storage_master_key", lambda: key)
    files = {
        name: (len(name), hashlib.sha256(name.encode()).hexdigest())
        for name in history_encoder.FILES
    }
    monkeypatch.setattr(history_encoder, "FILES", files)
    monkeypatch.setattr(history_encoder, "runtime_available", lambda: True)
    monkeypatch.setattr(
        history_encoder, "_load", lambda _: lambda batch: [[1.0] + [0.0] * 383 for _ in batch]
    )
    requests = []

    def download(**kwargs):
        requests.append(kwargs)
        for name in files:
            (Path(kwargs["local_dir"]) / name).write_bytes(name.encode())

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    client = workspace_client
    _add(1, "A long train ride")
    assert client.get(URL).json()["status"] == "not_installed"
    assert not requests
    client.post(URL, json={"action": "download", "consent": True}).raise_for_status()
    deadline = monotonic() + 5
    while monotonic() < deadline:
        if client.get(URL).json()["status"] == "installed":
            break
        sleep(0.02)
    assert client.get(URL).json()["status"] == "installed"
    assert len(requests) == 1 and requests[0]["token"] is False
    assert requests[0]["revision"] == history_encoder.REVISION
    assert not inspect(database.Engine).has_table("history_semantic")
    client.post(URL, json={"action": "enable"}).raise_for_status()
    _wait(client, "ready")
    client.post(URL, json={"action": "disable"}).raise_for_status()
    assert client.post(URL, json={"action": "remove"}).json()["status"] == "not_installed"
    assert len(requests) == 1


def test_unavailable_model_store_does_not_prevent_disabling_or_clearing(controls, monkeypatch):
    client, _, _ = controls
    monkeypatch.setenv("GEIST_SEMANTIC_RECALL", "1")

    def broken():
        raise OSError("private path")

    monkeypatch.setattr(local_models, "history_encoder_store", broken)
    status = client.get(URL).json()
    assert status["enabled"] and status["status"] == "unavailable"
    assert not client.post(URL, json={"action": "disable"}).json()["enabled"]
    client.post(URL, json={"action": "clear"}).raise_for_status()


def test_stalled_inference_keeps_status_responsive_and_blocks_overlapping_work(
    controls, monkeypatch
):
    client, _, _ = controls
    monkeypatch.setattr(recall_runtime, "_STOP_TIMEOUT", 0.05)
    _add(1, "Text")
    active, release, closed = Event(), Event(), Event()

    def stall(texts, kind, cancel):
        active.set()
        release.wait(5)
        return [[1.0] + [0.0] * 383]

    monkeypatch.setattr(
        semantic_history_index,
        "managed_encoder",
        lambda: SimpleNamespace(encode=stall, close=closed.set),
    )
    client.post(URL, json={"action": "enable"}).raise_for_status()
    assert active.wait(2)
    try:
        assert client.post(URL, json={"action": "rebuild"}).json()["phase"] == "stopping"
        assert client.get(URL).json()["phase"] == "stopping"
        # A later disable supersedes a queued restart.
        assert not client.post(URL, json={"action": "disable"}).json()["enabled"]
        for action in ("enable", "clear", "remove"):
            assert client.post(URL, json={"action": action}).status_code == 409
        assert not closed.is_set()
    finally:
        release.set()
    assert closed.wait(2)
    _wait(client, "idle")
    assert client.app.state.recall._worker is None


def test_restart_during_slow_shutdown_keeps_one_tracked_worker(controls, monkeypatch):
    client, _, _ = controls
    runtime = client.app.state.recall
    monkeypatch.setattr(recall_runtime, "_STOP_TIMEOUT", 0.05)
    release, restarted = Event(), Event()
    workers = []

    def maintain(workspace, cancel, rebuild):
        workers.append((workspace, cancel, rebuild))
        if len(workers) == 1:
            release.wait(5)
        else:
            restarted.set()
            cancel.wait(5)

    monkeypatch.setattr(runtime, "_maintain", maintain)
    client.post(URL, json={"action": "enable"}).raise_for_status()
    original = runtime._worker
    try:
        runtime.shutdown()
        runtime.start()
        runtime.start()
        assert runtime._worker is original
    finally:
        release.set()
    assert restarted.wait(2)
    runtime.start()
    assert runtime._worker is not original and not original.is_alive()
    client.post(URL, json={"action": "disable"}).raise_for_status()
    assert runtime._worker is None
    assert len(workers) == 2
    assert all(
        workspace == 1 and cancel.is_set() and not rebuild for workspace, cancel, rebuild in workers
    )


def test_missing_runtime_returns_sanitized_error(controls, monkeypatch, caplog):
    client, _, _ = controls
    with monkeypatch.context() as patch:
        patch.delattr(client.app.state, "recall")
        response = client.get(URL)
    assert response.status_code == 503
    assert "AttributeError" not in response.text
    assert "Recall control status failed (AttributeError)" in caplog.text


def test_incremental_sweep_skips_eligibility_count(controls, monkeypatch):
    client, _, _ = controls
    runtime = client.app.state.recall
    monkeypatch.setattr(semantic_recall, "shared_encoder", lambda _: None)
    monkeypatch.setattr(
        recall_runtime.history_index, "eligible_count", lambda *_: pytest.fail("unnecessary count")
    )
    runtime._sweep(1, Event(), incremental=True)
    monkeypatch.setattr(semantic_recall, "shared_encoder", lambda _: pytest.fail("cancelled"))
    stopped = Event()
    stopped.set()
    runtime._sweep(1, stopped, incremental=False)


def test_environment_opt_in_remains_visible_when_index_not_supported(monkeypatch):
    other = SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))
    monkeypatch.setenv("GEIST_SEMANTIC_RECALL", "1")
    assert semantic_recall.preference(other, 1) is None
    assert semantic_recall.enabled(other, 1)
