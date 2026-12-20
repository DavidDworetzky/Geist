from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy.engine import Engine

from app.models.database import database
from app.models.database.database_config import DatabaseConfig
from app.models.database.geist_user import GeistUser
from app.security.storage_key import reset_storage_key_cache


def set_key(monkeypatch: pytest.MonkeyPatch, key: str | None) -> None:
    monkeypatch.setenv("GEIST_AT_REST_ENCRYPTION", "1" if key else "0")
    if key:
        monkeypatch.setenv("GEIST_MASTER_KEY", key)
    reset_storage_key_cache()


@pytest.fixture(name="sync_db")
def sync_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Engine]:
    original = database.DATABASE_CONFIG
    monkeypatch.delenv("GEIST_STORAGE_KEY_B64", raising=False)
    monkeypatch.delenv("GEIST_OPERATOR_TOKEN_FILE", raising=False)
    set_key(monkeypatch, None)
    engine = database.configure_database(
        DatabaseConfig("sqlite", f"sqlite:///{tmp_path / 'sync.db'}")
    )
    try:
        database.Base.metadata.create_all(engine)
        with database.SessionLocal.begin() as session:
            session.add_all([GeistUser(user_id=7, workspace_key="default"), GeistUser(user_id=8)])
        yield engine
    finally:
        reset_storage_key_cache()
        database.configure_database(original)


def memory(entity_id: str, content: str = "Straße  West", **fields: object) -> dict:
    return {
        "entity_id": entity_id,
        "content": content,
        "scope": "user",
        "record_type": "user_fact",
        "active": True,
        "importance": 0.5,
        "confidence": 1.0,
    } | fields
