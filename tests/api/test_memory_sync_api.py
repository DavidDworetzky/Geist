import logging
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.schemas.memory_sync import MemorySyncApplyRequest
from app.security.operator import OperatorCapability, OperatorPrincipal, get_operator_principal
from tests.fixtures.memory_sync import memory, set_key
from tests.fixtures.memory_sync import sync_database as sync_database


BASE = "/api/v1/internal/memory-sync"
TOKEN = "test-sync-operator-" * 3
AUTH = {"Authorization": f"GeistOperator {TOKEN}"}


@pytest.fixture()
def client(sync_db, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    from app.main import create_app

    monkeypatch.setenv("GEIST_OPERATOR_TOKEN", TOKEN)
    test_client = TestClient(create_app(), client=("127.0.0.1", 50000), headers=AUTH)
    try:
        yield test_client
    finally:
        test_client.close()


def test_apply_and_snapshot_no_body_logging(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="sqlalchemy.engine")
    value = "plaintext canary for log check"
    applied = client.post(BASE + "/apply", json={"memories": [memory("id", value)]})
    assert applied.status_code == 200
    assert applied.headers["Cache-Control"] == "no-store"
    assert applied.json()["memory_bindings"] == [{"entity_id": "id", "local_id": 1}]
    snapshot = client.get(BASE + "/snapshot")
    assert snapshot.status_code == 200
    assert snapshot.headers["Cache-Control"] == "no-store"
    data = snapshot.json()
    assert data["workspace_id"] == 7 and data["api_version"] == 1
    assert data["memories"][0]["content"] == value
    assert "INSERT INTO memory_record" in caplog.text
    assert value not in caplog.text


@pytest.mark.parametrize("token", [None, "GeistOperator wrong"])
def test_requires_operator_token(client: TestClient, token: str | None) -> None:
    del client.headers["Authorization"]
    if token:
        client.headers["Authorization"] = token
    for response in (client.get(BASE + "/snapshot"), client.post(BASE + "/apply", json={})):
        assert response.status_code == 401
        assert response.headers["Cache-Control"] == "no-store"


def test_remote_token_forbidden(client: TestClient) -> None:
    remote = TestClient(client.app, client=("192.0.2.10", 50000), headers=AUTH)
    try:
        assert remote.get(BASE + "/snapshot").status_code == 403
        assert remote.post(BASE + "/apply", json={}).status_code == 403
    finally:
        remote.close()


@pytest.mark.parametrize(
    ("controller", "loopback", "capabilities", "read", "write"),
    [
        ("remote", True, list(OperatorCapability), 403, 403),
        (None, False, list(OperatorCapability), 403, 403),
        (None, True, [OperatorCapability.WORKSPACE_READ], 200, 403),
        (None, True, [OperatorCapability.WORKSPACE_WRITE], 403, 200),
    ],
)
def test_principal_boundary(
    client: TestClient,
    controller: str | None,
    loopback: bool,
    capabilities: list[OperatorCapability],
    read: int,
    write: int,
) -> None:
    principal = OperatorPrincipal(
        subject="test",
        authentication_method="local-token-file",
        workspace_id=7,
        is_loopback=loopback,
        capabilities=frozenset(capabilities),
        controller_node_id=controller,
    )
    client.app.dependency_overrides[get_operator_principal] = lambda: principal
    assert client.get(BASE + "/snapshot").status_code == read
    assert client.post(BASE + "/apply", json={}).status_code == write


@pytest.mark.parametrize("key", [None, "b" * 32])
def test_key_failure(client: TestClient, monkeypatch: pytest.MonkeyPatch, key: str | None) -> None:
    set_key(monkeypatch, "a" * 32)
    payload = {"memories": [memory("a")]}
    assert client.post(BASE + "/apply", json=payload).status_code == 200
    snapshot = client.get(BASE + "/snapshot").json()
    assert snapshot["storage_encrypted"] is True
    assert snapshot["memories"][0]["content"] == "Straße  West"
    set_key(monkeypatch, key)
    for response in (
        client.get(BASE + "/snapshot"),
        client.post(BASE + "/apply", json=payload),
        client.post(BASE + "/apply", json={"delete_memory_ids": [1]}),
        client.post(
            BASE + "/apply", json={"memories": [memory("a", "changed", local_memory_id=1)]}
        ),
    ):
        assert response.status_code == 409
        assert response.json()["detail"]["code"] == "storage_key_unavailable"
        assert response.headers["Cache-Control"] == "no-store"
        assert "enc:v1:" not in response.text and "Straße" not in response.text
    set_key(monkeypatch, "a" * 32)
    assert client.get(BASE + "/snapshot").json() == snapshot


def test_sync_conflict_and_envelope_rejection(client: TestClient) -> None:
    invalid = client.post(BASE + "/apply", json={"memories": [memory("a", "  enc:v1:secret")]})
    assert invalid.status_code == 422
    assert invalid.headers["Cache-Control"] == "no-store"
    assert "secret" not in invalid.text
    stale = client.post(BASE + "/apply", json={"memories": [memory("a", local_memory_id=99)]})
    assert stale.status_code == 409
    assert stale.json()["detail"]["code"] == "sync_conflict"


FOLDER = {"entity_id": "a", "name": "Work", "color": "violet"}


@pytest.mark.parametrize(
    "payload",
    [
        {"folders": [FOLDER], "memories": [memory("a")]},
        {"folders": [FOLDER, FOLDER]},
        {"memories": [memory("a"), memory("a")]},
        {"delete_folder_ids": [1] * 5000, "delete_memory_ids": [1]},
        {"bound_local_folder_ids": [0]},
        {"bound_local_memory_ids": [-1]},
        {"delete_folder_ids": [-1]},
        {"delete_memory_ids": [0]},
        *[
            {"folders": [FOLDER | fields]}
            for fields in (
                {"name": "  "},
                {"name": "n" * 121},
                {"color": ""},
                {"color": "c" * 21},
                {"color": "#zzz"},
                {"color": "<script>"},
                {"local_folder_id": 0},
                {"entity_id": "e" * 257},
            )
        ],
        *[
            {"memories": [memory("a") | fields]}
            for fields in (
                {"content": " "},
                {"content": "é" * 32769},
                {"content": "a" * 65537},
                {"entity_id": "e" * 257},
                {"conflict_of": "e" * 257},
                {"scope": "folder", "folder_entity_id": "e" * 257},
                {"record_type": ""},
                {"record_type": "t" * 41},
                {"confidence": float("inf")},
                {"importance": float("nan")},
                {"importance": -0.1},
                {"confidence": 1.1},
                {"scope": "folder"},
                {"folder_entity_id": "a"},
                {"local_folder_id": 1},
                {"local_memory_id": -1},
                {"scope": "folder", "local_folder_id": 0},
                {"scope": "chat"},
            )
        ],
    ],
)
def test_invalid_batch(payload: dict) -> None:
    with pytest.raises(ValidationError):
        MemorySyncApplyRequest.model_validate(payload)


def test_valid_limits() -> None:
    MemorySyncApplyRequest.model_validate(
        {
            "folders": [FOLDER | {"name": "n" * 120, "color": "slate", "entity_id": "f" * 256}],
            "memories": [
                memory("b", "é" * 32768, record_type="t" * 40, importance=0, confidence=1),
                memory("m" * 256, "a" * 65536, conflict_of="c" * 256),
                memory("d", scope="folder", folder_entity_id="f" * 256),
            ],
            "bound_local_memory_ids": list(range(1, 6001)),
        }
    )


@pytest.mark.parametrize(
    "header",
    [
        {"Origin": "http://127.0.0.1:8000"},
        {"Referer": "http://127.0.0.1:8000/"},
        {"Sec-Fetch-Site": "same-origin"},
    ],
)
def test_browser_origin_headers_forbidden(client: TestClient, header: dict[str, str]) -> None:
    assert client.get(BASE + "/snapshot", headers=header).status_code == 403
    assert client.post(BASE + "/apply", json={}, headers=header).status_code == 403


def test_snapshot_etag_not_modified_and_key_probe(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_key(monkeypatch, "a" * 32)
    assert client.post(BASE + "/apply", json={"memories": [memory("a")]}).status_code == 200
    first = client.get(BASE + "/snapshot")
    assert first.status_code == 200
    etag = first.headers["ETag"]
    assert etag

    cached = client.get(BASE + "/snapshot", headers={"If-None-Match": etag})
    assert cached.status_code == 304
    assert cached.headers["ETag"] == etag
    assert cached.headers["Cache-Control"] == "no-store"

    # Key loss must still fail closed even when ETag matches.
    set_key(monkeypatch, None)
    locked = client.get(BASE + "/snapshot", headers={"If-None-Match": etag})
    assert locked.status_code == 409
    assert locked.json()["detail"]["code"] == "storage_key_unavailable"

    # Restoring key and mutating invalidates the ETag.
    set_key(monkeypatch, "a" * 32)
    assert (
        client.post(BASE + "/apply", json={"memories": [memory("b", "second")]}).status_code == 200
    )
    refreshed = client.get(BASE + "/snapshot", headers={"If-None-Match": etag})
    assert refreshed.status_code == 200
    assert refreshed.headers["ETag"] != etag
