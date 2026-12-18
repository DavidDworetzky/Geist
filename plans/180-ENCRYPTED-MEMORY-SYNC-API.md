# Design A: Host-Only Transactional Memory Sync API (Encrypted-DB Compatible)

## Problem

Pitchblend Desktop's peer-to-peer memory sync currently reads and writes
`geist.sqlite3` directly via `GeistSqliteAdapter`. After `PHA-110` (Geist PR #426)
introduced transparent SQLAlchemy column encryption (`EncryptedText` with
HKDF-SHA256 subkeys and `table.column` AAD on `memory_record.content`), direct
SQLite access cannot safely decrypt or re-encrypt encrypted workspaces. As a
result, Pitchblend PR #108 had to fail closed and pause memory sync whenever
at-rest SQLite encryption is enabled.

## Goal

Allow Pitchblend Desktop memory sync and Geist at-rest SQLite encryption (both
transparent column encryption and optional SQLCipher) to work simultaneously by
moving sync persistence behind a host-only transactional Geist HTTP API owned by
Geist's SQLAlchemy ORM.

- Each Geist node keeps its own local at-rest storage key (OS keychain /
  `GEIST_STORAGE_KEY_B64`); no storage key is ever shared across devices or
  returned over HTTP.
- Peer-to-peer transport stays end-to-end encrypted in Pitchblend Desktop
  (ephemeral P-256 ECDH + HKDF-SHA256 + AES-256-GCM) and the local sync journal
  remains encrypted at rest via Electron `safeStorage`.
- Future Geist schema migrations (e.g., `PHA-107` incognito/topic memory
  separation, `#431` immutable event log) remain encapsulated inside Geist's ORM.

## Security & Authorization Boundary

Mount routes under `/api/v1/internal/memory-sync`:

- `GET /api/v1/internal/memory-sync/snapshot`
- `POST /api/v1/internal/memory-sync/apply`

Access control:

1. Require `OperatorPrincipal` via `get_operator_principal`.
2. Require `principal.is_local_operator` and `principal.controller_node_id is None`
   (explicitly rejects non-loopback or remote/relay principals with HTTP `403`).
3. Require `OperatorCapability.WORKSPACE_READ` for `snapshot` and
   `OperatorCapability.WORKSPACE_WRITE` for `apply`.
4. Set `Cache-Control: no-store` on all responses.
5. Never log decrypted memory content or request payload bodies.

## API & Service Contracts

### Files in Geist

- `app/schemas/memory_sync.py` — Pydantic v2 request/response models with strict
  bounds (`content` <= 64 KiB, `name` <= 120 chars, `color` in `FOLDER_COLORS`,
  `record_type` <= 40 chars, `entity_id` / `folder_entity_id` / `conflict_of`
  <= 256 chars, `importance` and `confidence` in `[0.0, 1.0]`,
  duplicate `entity_id` rejection, and `enc:v1:` prefix rejection on incoming
  memory text).
- `app/services/memory_sync_service.py` — `export_memory_sync_snapshot()` and
  `apply_memory_sync_batch()` running inside single SQLAlchemy transactions via
  `SessionLocal()`.
- `app/api/v1/endpoints/memory_sync.py` — FastAPI router wired in `app/main.py`
  under `/api/v1/internal/memory-sync`.

### `GET /api/v1/internal/memory-sync/snapshot`

Returns:

- `api_version`: `1`
- `workspace_id`: `int`
- `storage_encrypted`: `bool`
- `folders`: ordered by `folder_id` (`local_folder_id`, `name`, `color`,
  `revision`, `created_at`, `updated_at`)
- `memories`: ordered by `memory_id`, `scope IN ('user', 'folder')`
  (`local_memory_id`, `scope`, `record_type`, `content`, `local_folder_id`,
  `importance`, `confidence`, `active`, `created_at`, `updated_at`)

Error handling:

- If SQLAlchemy raises `DecryptionError` (for example, encrypted rows exist
  without an active storage key or with a mismatched key), return HTTP `409`
  with structured detail `{"code": "storage_key_unavailable", "message": ...}`.
- Defense in depth: if any decrypted row still begins with `enc:v1:`, fail closed
  with HTTP `409` (`storage_key_unavailable`).

### `POST /api/v1/internal/memory-sync/apply`

Request:

- `folders`: list of folder upserts (`entity_id`, `local_folder_id`, `name`, `color`)
- `memories`: list of memory upserts (`entity_id`, `local_memory_id`, `scope`,
  `record_type`, `content`, `folder_entity_id`, `local_folder_id`, `importance`,
  `confidence`, `active`, `conflict_of`)
- `delete_memory_ids`: list of local `memory_id`s to deactivate (`active = False`)
- `delete_folder_ids`: list of local `folder_id`s to delete (detaches
  `ChatSession`s to `folder_id=None, memory_mode='private'`, removes child
  `MemoryRecord`s and the `MemoryFolder`)
- `bound_local_folder_ids`: optional list of local folder IDs already mapped by
  the wrapper (used for `recover_unbound_mappings`)
- `bound_local_memory_ids`: optional list of local memory IDs already mapped by
  the wrapper (used for `conflict_of` + `recover_unbound_mappings` dedup parity)
- `recover_unbound_mappings`: `bool` (default `False`)

Transactional semantics (all-or-nothing in one `SessionLocal()` transaction):

1. Upsert folders first (allocating unique local folder names with stable
   `entity_id` hex suffix when needed; supporting `recover_unbound_mappings`),
   flushing so newly assigned `folder_id`s are available in the same batch.
2. Upsert memories: resolve `local_folder_id` (or newly upserted
   `folder_entity_id`), handle updates (`409` if mapped local row missing),
   normalized deduplication (matching Pitchblend's `normalizeMemoryText` rules
   and `conflict_of` handling), compute `sha256(clean_content)`, upsert
   `MemoryEmbedding` via `app.services.embedding_service`, and let
   `EncryptedText` encrypt `MemoryRecord.content` transparently on commit.
   Hashes and embeddings are computed before the write lock is taken; rows
   whose fields and embedding are unchanged are not rewritten. Dedup never
   binds a new entity to a row listed in `delete_memory_ids`, and folder
   recovery never binds to a folder listed in `delete_folder_ids`.
3. Deactivate memories in `delete_memory_ids` (only `scope IN ('user', 'folder')`).
4. Delete folders in `delete_folder_ids`, recording removed child `memory_id`s.
5. Commit atomically; roll back completely on any error. SQLite lock
   contention (`SQLITE_BUSY` / `SQLITE_LOCKED`) returns HTTP `409`
   `sync_conflict` so the caller can retry.

Response:

- Exact `GeistImportResult` counts (`inserted_folders`, `updated_folders`,
  `deleted_folders`, `inserted_memories`, `updated_memories`,
  `deactivated_memories`)
- `folder_bindings`: `[{entity_id, local_id}]`
- `memory_bindings`: `[{entity_id, local_id}]`
- `replaced_memory_local_ids`: `[int]`
- `deleted_folder_local_ids`: `[int]`
- `removed_child_memory_local_ids`: `[int]`

## Pitchblend Desktop Integration (Companion PR)

- Extract an async `GeistMemoryStore` interface shared by `GeistSqliteAdapter`
  and a new `GeistApiSyncAdapter` (backed by `GeistClient`).
- When the supervised Geist process is running and exposes
  `/api/v1/internal/memory-sync/*`, use `GeistApiSyncAdapter` for both
  encrypted and plaintext workspaces.
- Retain `GeistSqliteAdapter` for legacy/plaintext fallback and preserve
  fail-closed pause when an encrypted workspace is accessed in background-only
  mode before Geist starts.

## Validation Plan

- Geist contract & service unit tests (`tests/api/test_memory_sync_api.py`,
  `tests/services/test_memory_sync_service.py`) covering:
  - plaintext round-trip (folders, profile & folder memories, embeddings,
    normalized dedup, conflict copies, folder cascade delete, rollback on error)
  - at-rest encrypted round-trip (confirm raw SQLite `memory_record.content`
    starts with `enc:v1:` while snapshot returns decrypted plaintext and apply
    transparently re-encrypts)
  - missing/wrong key returns `409 storage_key_unavailable`
  - auth enforcement (rejects missing/wrong operator token, remote/relay
    principals, and insufficient capabilities; sets `Cache-Control: no-store`)
- Run focused pytest suite in Docker (`cd /opt/geist && PYTHONPATH=/opt/geist pytest`),
  plus `docker compose up -d`, container log check, and `curl` against
  `localhost:3000`.
- Pitchblend Desktop unit & integration tests verifying `GeistApiSyncAdapter`
  and `MemorySyncRuntime` against both mock HTTP responses and a real encrypted
  Geist SQLite/API round-trip.
