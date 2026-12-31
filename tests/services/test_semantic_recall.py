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
from app.services.history_encoder import MAX_INPUTS, HistoryEncoder, Kind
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


def _retrieve(probe: Probe) -> list[Source]:
    params = RecallParams(query=probe.query, match="phrase" if probe.phrase else "keywords")
    page = search.search_for_recall(1, DESTINATION, params, collect_evidence=True)
    assert not page.truncated and page.before_chat_id is None
    return [Source(hit.chat_id, hit.role, hit.source_id) for hit in page.matches]


Encode = Callable[[list[str], Kind], list[list[float]]]


def _encode_passages(encode: Encode, texts: list[str]) -> list[list[float]]:
    vectors = []
    for start in range(0, len(texts), MAX_INPUTS):
        vectors.extend(encode(texts[start : start + MAX_INPUTS], "passage"))
    return vectors


def test_passage_batches_preserve_order_across_provider_limit() -> None:
    def encode(texts, kind):
        assert kind == "passage" and 0 < len(texts) <= MAX_INPUTS
        return [[float(text)] for text in texts]

    texts = [str(i) for i in range(MAX_INPUTS + 1)]
    assert _encode_passages(encode, texts) == [[float(i)] for i in range(len(texts))]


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


def test_retrieval_comparison(corpus: Engine, request: pytest.FixtureRequest) -> None:
    messages = _messages()
    lexical, timings = [], []
    for probe in PROBES:
        start = perf_counter()
        hits = _retrieve(probe)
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
        encoder = HistoryEncoder(Path(path))
        request.addfinalizer(encoder.close)
        encoder.load()
        methods.append(("e5", encoder.encode))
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
        vectors = _encode_passages(encode, list(messages.values()))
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
            merged = _hybrid(probe, _retrieve(probe), hits)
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
    ref = _retrieve(Probe("literal", "refresh tokens", (1, "ai")))[0]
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


# Separate synthetic calibration and holdout sets. Each target has a related near miss.
CALIBRATION = [
    (
        "We agreed to archive the old contract after the audit.",
        "save the agreement once the review finishes",
        "delete the agreement before the audit",
    ),
    (
        "Grocery deliveries arrive at the side entrance.",
        "where does the food shipment go",
        "where is the pharmacy delivery",
    ),
    (
        "The broken dishwasher is leaking on the kitchen floor.",
        "water spilling from a faulty appliance",
        "repair costs for the refrigerator",
    ),
    (
        "El tren sale de la estacion al amanecer.",
        "rail departure at sunrise",
        "bus arrival this evening",
    ),
    (
        "Return rented laptops to IT before leaving the company.",
        "give back borrowed computers when resigning",
        "purchase new computers for hiring",
    ),
    (
        "The rent payment moved to the first business day.",
        "when is the lease due",
        "when is the car loan due",
    ),
    (
        "The cache was poisoning the build so we turned it off.",
        "disabled caching after compilation failed",
        "enabled caching to fix compilation",
    ),
    (
        "Nach dem Unfall blieb die Autobahn gesperrt.",
        "motorway closure after a crash",
        "railway closure after a strike",
    ),
    (
        "Do not publish until legal approves the draft.",
        "wait for counsel to sign off before release",
        "publish without legal approval",
    ),
    (
        "The dog needs his vaccines before the next trip.",
        "shots for our pet prior to travel",
        "veterinary certificate for the cat",
    ),
    (
        "Use the blue badge for the downtown garage.",
        "parking access card in the city center",
        "parking access card at the airport",
    ),
    (
        "Sunday is the day to update the servers.",
        "weekend machine maintenance",
        "Friday server maintenance",
    ),
]

FOLLOW_UP = [
    (
        "My bicycle has a flat rear tire.",
        "puncture in the back wheel of my bike",
        "puncture in the front wheel of my car",
    ),
    (
        "We cancelled the hotel reservation after the conference moved online.",
        "lodging was dropped for a virtual event",
        "booking a room for an upcoming conference",
    ),
    (
        "The clinic opens early for blood tests.",
        "morning lab appointments",
        "late night pharmacy hours",
    ),
    ("Le chat dort sur le canape.", "cat sleeping on the sofa", "puppy sleeping on the bed"),
    (
        "Compost bins are emptied every other Tuesday.",
        "schedule for organic waste pickup",
        "Thursday recycling schedule",
    ),
    (
        "Optamos por guardar las fotos en un disco externo.",
        "store photos on an external drive",
        "share photos over the network",
    ),
    (
        "The art gallery waived admission for students.",
        "free museum tickets for learners",
        "senior discount at the cinema",
    ),
    (
        "We switched the office lights to LEDs to save energy.",
        "efficient lighting at work",
        "energy use for heating at work",
    ),
    (
        "The editor rejected the article after peer review.",
        "paper declined after refereeing",
        "journal accepted the paper",
    ),
    (
        "We must renew our passports before the wedding in Rome.",
        "travel documents for the Italian ceremony",
        "travel insurance for the French ceremony",
    ),
    (
        "Bakery orders should be collected by noon.",
        "pick up pastries before lunch",
        "evening table reservation",
    ),
    (
        "Please mute notifications while presenting.",
        "silence alerts during a talk",
        "allow alerts while recording",
    ),
    (
        "Our garden needs more water during the drought.",
        "irrigation in dry weather",
        "protecting the garden from frost",
    ),
    (
        "Please shut down the staging server on weekends.",
        "stop the test host on Saturday",
        "stop the production host on Saturday",
    ),
    (
        "The piano lesson was rescheduled to Wednesday.",
        "new time for keyboard tutoring",
        "guitar lesson on Monday",
    ),
    (
        "The flood closed both riverside footpaths.",
        "walking routes blocked by high water",
        "walking routes blocked by snow",
    ),
]


# Kept out of both threshold selection and the follow-up error analysis.
HELD_OUT = [
    (
        "The printer ran out of black ink.",
        "empty ink cartridge in the printer",
        "printer paper tray jammed",
    ),
    (
        "We chose the train instead of flying to Paris.",
        "travelling to the French capital by rail",
        "flight purchase to London",
    ),
    (
        "Archive customer records after seven years.",
        "how long do we retain client files",
        "remove employee records after seven years",
    ),
    (
        "El restaurante permanece cerrado los lunes.",
        "restaurant closed on Mondays",
        "bakery open on Mondays",
    ),
    (
        "The meeting is on the second floor.",
        "which level for our appointment",
        "parking on the second floor",
    ),
    (
        "We locked the front door and left a spare key with the neighbor.",
        "where did we leave the extra house key",
        "where is the office key",
    ),
    (
        "We stopped accepting payments in cash.",
        "cash payments were discontinued",
        "cash payments were reinstated",
    ),
    (
        "On a deplace le serveur vers Berlin.",
        "server relocation to Berlin",
        "server relocation to Madrid",
    ),
    (
        "Schedule the backup job after midnight.",
        "overnight backup schedule",
        "overnight malware scan schedule",
    ),
    (
        "Travel receipts go to the finance department.",
        "send expense documentation to accounting",
        "send expense documentation to marketing",
    ),
    (
        "The package was delivered to a locker.",
        "where was the parcel dropped off",
        "where is the missing suitcase",
    ),
    (
        "We changed our minds and postponed the launch.",
        "decision to delay the release",
        "decision to release early",
    ),
    (
        "Fahrkarten gibt es nur am Automaten.",
        "buying train tickets from a machine",
        "buying groceries from a machine",
    ),
    (
        "The patient portal is offline during maintenance.",
        "medical website unavailable during updates",
        "patient portal logo design",
    ),
    (
        "Turn the hallway thermostat down at night.",
        "reduce heating after dark",
        "reduce lighting after dark",
    ),
    (
        "Emergency exits are along the east wall.",
        "where to leave in a fire",
        "location of fire extinguishers",
    ),
]


# New probes written after the E3e shared-phrase guard.
ADDITIONAL = [
    (
        "The spare cables are in the storage cabinet.",
        "where are the backup cords",
        "chargers in the storage cabinet",
    ),
    (
        "The neighbors are watering our plants while we travel.",
        "garden care during vacation",
        "feeding our pets while we travel",
    ),
    (
        "The heating system failed during the storm.",
        "heater broke in bad weather",
        "power failed during the storm",
    ),
    (
        "Children travel for free on weekends.",
        "weekend fares for kids",
        "adults travel for free on weekends",
    ),
    (
        "El vuelo se cancelo por la niebla.",
        "flight cancelled because of fog",
        "flight delayed due to wind",
    ),
    ("We now send receipts by email.", "electronic receipts", "we now send invoices by email"),
    (
        "The winter coats are in the attic.",
        "warm jackets stored upstairs",
        "sleeping bags in the attic",
    ),
    (
        "Call the building manager if the lift breaks.",
        "who handles a broken elevator",
        "who handles broken plumbing",
    ),
]


@pytest.mark.skipif(not os.getenv("GEIST_E5_DIR"), reason="requires the pinned local E5 snapshot")
def test_hybrid_with_real_encoder(corpus, monkeypatch):
    from app.services import semantic_history_index, semantic_recall

    encoder = HistoryEncoder(Path(os.environ["GEIST_E5_DIR"]))
    monkeypatch.setenv("GEIST_SEMANTIC_RECALL", "1")
    monkeypatch.setattr(semantic_recall, "_encoder", encoder)
    try:
        list(semantic_history_index.build_semantic_index(corpus, 1, encoder))
        results, timings = [], []
        for probe in PROBES:
            start = perf_counter()
            results.append(_retrieve(probe))
            timings.append((perf_counter() - start) * 1000)
        first = _report("E3e", results, timings)
        assert first.get("paraphrase", 0) and first.get("cross_language", 0)
        assert not any(
            hits for probe, hits in zip(PROBES, results, strict=True) if not probe.target
        )
        for name, data in [
            ("calibration", CALIBRATION),
            ("follow-up", FOLLOW_UP),
            ("E3d holdout", HELD_OUT),
            ("E3e new", ADDITIONAL),
        ]:
            with corpus.begin() as conn:
                conn.execute(
                    ChatSession.__table__.delete().where(ChatSession.chat_session_id < DESTINATION)
                )
                for i, (message, _, _) in enumerate(data, 1):
                    turns = [{"turn_id": str(i), "user": message}]
                    if i == len(data):
                        turns = [{"user": "Earlier unrelated notes. " * 80}, *turns]
                    conn.execute(
                        ChatSession.__table__.insert(),
                        {"user_id": 1, "chat_session_id": i, "chat_history": json.dumps(turns)},
                    )
            list(build_index(corpus, 1))
            list(semantic_history_index.build_semantic_index(corpus, 1, encoder))
            hits = wrong = false_returns = 0
            for i, (_, positive, negative) in enumerate(data, 1):
                for query in [positive, negative]:
                    page = search.search_for_recall(
                        1, DESTINATION, RecallParams(query=query), collect_evidence=True
                    )
                    if page.matches:
                        if query == negative:
                            false_returns += 1
                        elif page.matches[0].chat_id == i:
                            hits += 1
                        else:
                            wrong += 1
            print(
                name, "positive hits", hits, "wrong sources", wrong, "false returns", false_returns
            )
            assert hits > 0 and not wrong
            # The new multilingual probes measure generalization beyond copied
            # phrases. Report any false hits, including the cross-language flight case.
            if name == "E3e new":
                assert hits >= 4 and false_returns <= 1
            else:
                assert not false_returns
    finally:
        encoder.close()
