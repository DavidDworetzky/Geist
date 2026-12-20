"""Offline retrieval experiment on synthetic chats. See plans/semantic-recall-evaluation.md."""

import json
import math
import os
import secrets
from collections.abc import Callable, Iterator
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import NamedTuple

import psutil
import pytest
from sqlalchemy import URL, Engine, create_engine
from sqlalchemy.orm import sessionmaker

from app.models.database.chat_session import ChatSession
from app.models.database.geist_user import GeistUser
from app.models.database.memory import MemoryFolder
from app.schemas.conversation_search import CitationRequest, RecallParams
from app.security import storage_key
from app.security.crypto import is_encrypted_text
from app.services import conversation_search as search
from app.services import embedding_service as hashing
from app.services.history_index import build_index


# Two competing messages per chat. A hit on the right chat but wrong speaker is a miss.
CHATS = [
    ("Could we save passwords in a file?", "Keep refresh tokens in Windows Credential Manager."),
    ("How do we cut our cloud bill?", "Move idle Azure workloads to a cheaper hosting tier."),
    ("Can we still work when the network drops?", "Run inference locally in airplane mode."),
    ("Stop duplicate jobs after a crash.", "Persist idempotency keys before retrying a task."),
    ("We need a restore point every night.", "Schedule nightly encrypted database backups."),
    ("Which host owns the calendar?", "Calendar sync stays on the desktop."),
    ("Was HX-471 a graphics issue?", "HX-417 tracks audio dropouts after wake."),
    ("Disable deployment for staging.", "Roll out to production after the health check."),
    ("La batería se descarga demasiado rápido.", "Reducir el brillo de la pantalla."),
    ("Wie schützen wir die Daten?", "Sicherungskopien werden vor dem Upload verschlüsselt."),
    ("メモリが足りません。", "画像を小さくしてから読み込みます。"),
    ("Where should invoices go?", "Send billing receipts to the finance mailbox."),
    ("Use blue maple as the rehearsal alias.", "Use red maple as the launch alias."),
    ("Keep logs for ten days.", "Erase telemetry records after a week."),
    ("How do we handle expired sessions?", "Refresh credentials before the access token expires."),
    ("The old build failed with E_CONN_17.", "E_CONN_71 reports a broken socket."),
]
DESTINATION = 100
CANARY = "restricted orchid"


class Probe(NamedTuple):
    group: str
    query: str
    target: tuple[int, str] | None
    phrase: bool = False


PROBES = [
    Probe("literal", "red maple", (13, "ai"), True),
    Probe("literal", "blue maple", (13, "user"), True),
    Probe("literal", "desktop calendar", (6, "ai")),
    Probe("literal", "encrypted backups", (5, "ai")),
    Probe("identifier", "HX-417", (7, "ai")),
    Probe("identifier", "HX-471", (7, "user")),
    Probe("identifier", "E_CONN_71", (16, "ai")),
    Probe("identifier", "E_CONN_17", (16, "user")),
    Probe("paraphrase", "secure storage for login secrets", (1, "ai")),
    Probe("paraphrase", "lowering infrastructure expenses", (2, "ai")),
    Probe("paraphrase", "offline model execution", (3, "ai")),
    Probe("paraphrase", "prevent repeated work following a restart", (4, "user")),
    Probe("paraphrase", "automatic overnight copies of our database", (5, "ai")),
    Probe("paraphrase", "email proof of payment to accounting", (12, "ai")),
    Probe("contrast", "block releases to the test environment", (8, "user")),
    Probe("contrast", "retention period for diagnostic logs", (14, "user")),
    Probe("contrast", "renew authorization before timeout", (15, "ai")),
    Probe("cross_language", "battery drains too quickly", (9, "user")),
    Probe("cross_language", "encrypt backup copies before uploading", (10, "ai")),
    Probe("cross_language", "out of memory", (11, "user")),
    Probe("absent", "HX-419", None),
    Probe("absent", "pricing for premium subscriptions", None),
    Probe("absent", "capital of Portugal", None),
    Probe("absent", "green maple", None, True),
    Probe("absent", CANARY, None),
]


class Source(NamedTuple):
    chat: int
    role: str
    source_id: str


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Engine]:
    key = secrets.token_bytes(32)
    monkeypatch.setattr(storage_key, "get_storage_master_key", lambda: key)
    engine = create_engine(URL.create("sqlite", database=str(tmp_path / "bench.sqlite3")))
    monkeypatch.setattr(search, "SessionLocal", sessionmaker(bind=engine))
    try:
        with engine.begin() as conn:
            for model in (GeistUser, MemoryFolder, ChatSession):
                model.__table__.create(conn)
            conn.execute(GeistUser.__table__.insert(), [{"user_id": 1}, {"user_id": 2}])
            conn.execute(
                MemoryFolder.__table__.insert(), {"user_id": 1, "folder_id": 1, "name": "Other"}
            )
            insert = ChatSession.__table__.insert()
            for chat, (user, ai) in enumerate(CHATS, 1):
                history = json.dumps([{"turn_id": f"turn-{chat}", "user": user, "ai": ai}])
                conn.execute(
                    insert, {"user_id": 1, "chat_session_id": chat, "chat_history": history}
                )
            conn.execute(
                insert, {"user_id": 1, "chat_session_id": DESTINATION, "chat_history": "[]"}
            )
            for scope in (
                {"user_id": 2},
                {"memory_mode": "private"},
                {"folder_id": 1},
                {"memory_enabled": False},
                {"local_only_taint": True},
            ):
                conn.execute(
                    insert, {"user_id": 1, "chat_history": json.dumps([{"user": CANARY}]), **scope}
                )
            assert all(
                is_encrypted_text(row[0])
                for row in conn.exec_driver_sql("SELECT chat_history FROM chat_session")
            )
        assert sum(batch.built for batch in build_index(engine, 1)) >= len(CHATS)
        yield engine
    finally:
        engine.dispose()


def _messages() -> dict[Source, str]:
    with search.SessionLocal() as session:
        rows = search._recall_rows(session, 1, DESTINATION).filter_by(local_only_taint=False)
        eligible = [
            (row.chat_session_id, i, role, turn[role])
            for row in rows.order_by(ChatSession.chat_session_id)
            for i, turn in enumerate(json.loads(row.chat_history))
            for role in ("user", "ai")
        ]
    assert eligible == [
        (chat, 0, role, text)
        for chat, pair in enumerate(CHATS, 1)
        for role, text in zip(("user", "ai"), pair, strict=True)
    ]
    # Obtain real citation identities for the unique fixture messages before timing retrieval.
    messages = {}
    for chat, index, role, text in eligible:
        params = RecallParams(query=text, match="phrase")
        page = search.search_for_recall(1, DESTINATION, params, collect_evidence=True)
        assert not page.truncated and page.before_chat_id is None
        (hit,) = page.matches
        assert (hit.chat_id, hit.turn_index, hit.role) == (chat, index, role)
        messages[Source(hit.chat_id, hit.role, hit.source_id)] = text
    return messages


def _lexical(probe: Probe) -> list[Source]:
    params = RecallParams(query=probe.query, match="phrase" if probe.phrase else "keywords")
    page = search.search_for_recall(1, DESTINATION, params, collect_evidence=True)
    assert not page.truncated and page.before_chat_id is None
    return [Source(hit.chat_id, hit.role, hit.source_id) for hit in page.matches]


Encode = Callable[[list[str], str], list[list[float]]]


def _e5(directory: Path) -> Encode:
    """Only explicitly supplied local safetensors. No Hub IDs, downloads or custom code."""
    if not directory.is_dir():
        raise ValueError("GEIST_E5_DIR must be an existing local model directory")
    import torch
    from transformers import AutoModel, AutoTokenizer

    options = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(directory, **options)
    model = AutoModel.from_pretrained(directory, use_safetensors=True, **options).eval()

    @torch.inference_mode()
    def encode(texts: list[str], prefix: str) -> list[list[float]]:
        batch = tokenizer(
            [f"{prefix}: {text}" for text in texts], padding=True, return_tensors="pt"
        )
        hidden = model(**batch).last_hidden_state
        mask = batch.attention_mask.unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        assert pooled.shape == (len(texts), 384)
        return torch.nn.functional.normalize(pooled, dim=1).tolist()

    return encode


def _hash(texts: list[str], prefix: str) -> list[list[float]]:
    return [hashing.embed_text(text) for text in texts]


def _rank(matrix: dict[Source, list[float]], query: list[float]) -> tuple[list[Source], float]:
    scores = {ref: hashing.cosine_similarity(query, vec) for ref, vec in matrix.items()}
    hits = sorted((ref for ref in scores if scores[ref] > 0), key=scores.__getitem__, reverse=True)
    return hits[:5], max(scores.values())


def _hybrid(probe: Probe, literal: list[Source], dense: list[Source]) -> list[Source]:
    # Reserve exact phrase semantics. Fill free keyword slots without displacing E2c.
    if probe.phrase:
        return literal
    return list(dict.fromkeys(literal + dense))[:5]


def _report(name: str, results: list[list[Source]], times: list[float]) -> dict[str, int]:
    ranks = []
    first = {}
    negatives = 0
    for probe, hits in zip(PROBES, results, strict=True):
        assert len(set(hits)) == len(hits) <= 5
        if probe.target is None:
            negatives += bool(hits)
            continue
        labels = [(hit.chat, hit.role) for hit in hits]
        rank = labels.index(probe.target) + 1 if probe.target in labels else 0
        ranks.append(rank)
        first[probe.group] = first.get(probe.group, 0) + (rank == 1)
    print(
        json.dumps(
            {
                "method": name,
                "top1": ranks.count(1),
                "top5": sum(bool(rank) for rank in ranks),
                "mrr5": round(sum(1 / rank for rank in ranks if rank) / len(ranks), 3),
                "first_by_group": first,
                "negatives_with_candidates": negatives,
                "median_ms": round(median(times), 3),
            }
        )
    )
    return first


def _score_overlap(
    name: str, dense: list[list[Source]], lexical: list[list[Source]], scores: list[float]
) -> None:
    # Only queries reaching a vector fallback. This diagnostic is not a fitted threshold.
    correct, absent = [], []
    for probe, hits, literal, score in zip(PROBES, dense, lexical, scores, strict=True):
        if literal or probe.phrase:
            continue
        if probe.target is None:
            absent.append(score)
        elif hits and (hits[0].chat, hits[0].role) == probe.target:
            correct.append(score)
    print(
        json.dumps(
            {
                "method": name,
                "strongest_negative": round(max(absent), 4),
                "weakest_correct": round(min(correct), 4) if correct else None,
                "correct_at_or_below_strongest_negative": sum(s <= max(absent) for s in correct),
            }
        )
    )


def test_retrieval_comparison(corpus: Engine) -> None:
    messages = _messages()
    lexical, timings = [], []
    for probe in PROBES:
        start = perf_counter()
        hits = _lexical(probe)
        timings.append((perf_counter() - start) * 1000)
        lexical.append(hits)
    first = _report("E2c", lexical, timings)
    assert first["literal"] == first["identifier"] == 4
    assert all(
        not hits for probe, hits in zip(PROBES, lexical, strict=True) if probe.target is None
    )
    returned = {hit for hits in lexical for hit in hits}
    methods: list[tuple[str, Encode]] = [("hash", _hash)]
    if path := os.getenv("GEIST_E5_DIR"):
        process = psutil.Process()
        before = process.memory_info().rss
        start = perf_counter()
        methods.append(("e5", _e5(Path(path))))
        print(
            json.dumps(
                {
                    "load_ms": round((perf_counter() - start) * 1000, 2),
                    "load_rss_delta": process.memory_info().rss - before,
                }
            )
        )

    for name, encode in methods:
        start = perf_counter()
        vectors = encode(list(messages.values()), "passage")
        assert all(
            math.isclose(math.hypot(*v), 1.0, abs_tol=1e-5) or (name == "hash" and not any(v))
            for v in vectors
        )
        matrix = dict(zip(messages, vectors, strict=True))
        print(
            json.dumps(
                {
                    "method": name,
                    "encode_ms": round((perf_counter() - start) * 1000, 2),
                    "vector_bytes": sum(len(hashing.pack_vector(v)) for v in vectors),
                }
            )
        )
        dense, hybrid, elapsed, combined, scores = [], [], [], [], []
        for probe in PROBES:
            start = perf_counter()
            query = encode([probe.query], "query")[0]
            hits, score = _rank(matrix, query)
            elapsed.append((perf_counter() - start) * 1000)
            merged = _hybrid(probe, _lexical(probe), hits)
            combined.append((perf_counter() - start) * 1000)
            scores.append(score)
            dense.append(hits)
            hybrid.append(merged)
            returned.update(hits + merged)
        _report(name, dense, elapsed)
        _score_overlap(name, dense, lexical, scores)
        merged_first = _report(f"E2c+{name}", hybrid, combined)
        assert merged_first["identifier"] == 4
        assert merged_first["paraphrase"] > first["paraphrase"]
        if name == "e5":
            assert merged_first["cross_language"] > 0
        for probe, baseline, result in zip(PROBES, lexical, hybrid, strict=True):
            assert result[: len(baseline)] == baseline
            if probe.phrase:
                assert result == baseline

    for ref in returned:
        assert ref in messages
        location = search.resolve_recall_source(1, DESTINATION, ref.chat, ref.source_id)
        assert location and location.role == ref.role and location.turn_index == 0


def test_verified_source_and_saved_citation_are_different_checks(corpus: Engine) -> None:
    # A semantic hit can have a valid source but fail the saved citation's lexical replay.
    ref = _lexical(Probe("literal", "refresh tokens", (1, "ai")))[0]
    request = CitationRequest(destination_chat_id=DESTINATION, run_id="sample", number=1)
    for query, opens in [("refresh tokens", True), ("secure storage for login secrets", False)]:
        call = {
            "name": "history.search",
            "status": "succeeded",
            "arguments": {"query": query},
            "preview": {
                "sources": [{"number": 1, "chat_id": ref.chat, "source_id": ref.source_id}]
            },
        }
        turn = {"run_id": request.run_id, "status": "completed", "tool_calls": [call]}
        with corpus.begin() as conn:
            conn.execute(
                ChatSession.__table__.update()
                .where(ChatSession.chat_session_id == DESTINATION)
                .values(chat_history=json.dumps([turn]))
            )
        assert search.resolve_recall_source(1, DESTINATION, ref.chat, ref.source_id)
        assert (search.resolve_citation(1, request) is not None) == opens
    with corpus.begin() as conn:
        conn.execute(
            ChatSession.__table__.update()
            .where(ChatSession.chat_session_id == ref.chat)
            .values(memory_enabled=False)
        )
    assert search.resolve_recall_source(1, DESTINATION, ref.chat, ref.source_id) is None
