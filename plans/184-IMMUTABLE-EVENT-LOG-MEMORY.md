# Immutable Event-Log Memory Architecture

## Overview
Replace mutable, lossy-first chat memory storage with a layered memory hierarchy built on an append-only, hash-chained event log (`memory_event`):

- **L2 (Event Log)**: Lossless, append-only source of truth per user (`memory_event` + encrypted companion payload/key tables).
- **L1 (Index)**: High-scent pointers into L2 (SQLite FTS5 / PostgreSQL `tsvector` and optional episode summaries referencing `event_id`s).
- **L0 (Hot Cache / Projections)**: Rebuildable derived views (`memory_record`, `memory_embedding`, profile/folder summaries) carrying `source_event_ids` for provenance and invalidation.

Privacy isolation from `plans/153-DEBOUNCED-HIERARCHICAL-CHAT-MEMORY.md` and at-rest encryption from `plans/182-PRIVACY-KEYCHAIN-AT-REST-ZDR.md` remain hard invariants.

## Existing Implementation
- **Memory tables (`app/models/database/memory.py`)**: `MemoryFolder`, `MemoryRecord` (mutable `active` flag, `ondelete="CASCADE"` on chat/folder FKs, `EncryptedText` content), and `MemoryEmbedding` (256-d feature-hash vectors).
- **Chat storage (`app/models/database/chat_session.py`)**: `chat_history` stored as a single encrypted JSON string without per-turn IDs or timestamps; tracks `memory_enabled`, `memory_mode`, `folder_id`, `memory_revision`, `memory_processed_revision`, and `local_only_taint`.
- **Memory services (`app/services/memory_*.py`)**: Debounced `chat.memory.digest` jobs (`memory_scheduler.py` -> `memory_processor.py`), regex/extractive distillation (`memory_extraction.py`), open-loop prompt injection (`memory_context.py`), and `/api/v1/memory/*` endpoints (`app/api/v1/endpoints/memory.py`).
- **Orchestration & tools (`app/services/chat_orchestrator.py`, `tool_registry.py`, `tool_approvals.py`)**: Single terminal `persist_turn` chokepoint; in-memory approval registry without durable audit logs.
- **At-rest encryption (`app/security/crypto.py`, `storage_key.py`)**: Zero-dependency HKDF-SHA256 + SHAKE256 + HMAC-SHA256 (`enc:v1:`), currently per-column rather than per-subject.

## Target Architecture & Components

### 1. Event-Log Schema (`app/models/database/memory_event.py`)
Portable across SQLite and PostgreSQL, with no `ON DELETE CASCADE` from `geist_user`, `chat_session`, or `memory_folder`:
- **`memory_event`**: Strictly append-only envelope (`seq`, 26-char ULID `event_id`, `user_id`, gapless `user_seq`, `event_type`, `schema_version`, `occurred_at`, `recorded_at`, `occurred_at_precision`, `scope`, unlinked `chat_session_id`/`folder_id`, `turn_index`, `run_id`, `actor_type`, `actor_id`, `source`, `trust`, `privacy_class`, `correlation_id`, `causation_id`, `idempotency_key`, `payload_hash`, `hash_alg`, `prev_hash`, `event_hash`).
- **`memory_event_payload`**: Separated payload store (`seq` PK/FK, optional `dek_id` FK, `content_type`, nullable `payload`, `payload_size`, `purged_at`) so content erasure never mutates envelopes or breaks hash verification.
- **`memory_event_key`**: Per-subject DEKs (`dek_id`, `user_id`, `subject`, nullable `wrapped_dek`, `created_at`, `destroyed_at`) with a partial unique index enforcing one active DEK per `(user_id, subject)` for crypto-shredding.
- **`memory_event_head`**: Single mutable serialization row per user (`user_id`, `last_user_seq`, `last_event_hash`, `updated_at`).
- **`memory_projection_checkpoint`**: Projector progress cursor (`(projector, user_id)` PK, `projector_version`, `last_user_seq`, `updated_at`, `status`).

### 2. Append-Only Enforcement & Forgetting
- **DB triggers (SQLite + PostgreSQL)** and **SQLAlchemy ORM listeners**:
  - `memory_event`: Reject all `UPDATE`, `DELETE` (and PostgreSQL `TRUNCATE`).
  - `memory_event_payload`: Reject `DELETE` (and `TRUNCATE`); allow `UPDATE` only for one-way purge (`OLD.purged_at IS NULL`, `NEW.payload IS NULL`, `NEW.purged_at IS NOT NULL`, all other columns unchanged).
  - `memory_event_key`: Reject `DELETE` (and `TRUNCATE`); allow `UPDATE` only for one-way key shred (`OLD.destroyed_at IS NULL`, `NEW.wrapped_dek IS NULL`, `NEW.destroyed_at IS NOT NULL`, all other columns unchanged).
- **Forgetting (later PR)**: Appends `subject.redaction.requested`, shreds the subject DEK (keyed installs) and/or purges payload rows (single-event/keyless), cascades to derived projections/indexes, and appends `subject.redacted` while keeping the hash chain verifiable.

### 3. Services, Visibility, Retrieval Tools & Rollout (`app/services/memory_events/`)
- **Core services**: Stdlib ULID generator (`ids.py`), canonical JSON (`canonical.py`), versioned Pydantic payload registry + upcasters (`schemas.py`), atomic `append_event` + chain verifier (`log.py`, `keys.py`, `verify.py`), and live-policy visibility predicate (`visibility.py`).
- **Event emission**: Controlled by `GEIST_MEMORY_EVENT_LOG=off|shadow|primary` (default `off`). Emits chat turns, policy changes, tool/approval lifecycle via injected `EventSink`, MCP discovery/calls, routines, and voice (post voice-PR merges), with secret scrubbing before append.
- **L1 search & agentic tools**: `EventSearchIndex` (persistent FTS5 for keyless installs; ephemeral in-memory FTS5 for keyed installs to preserve at-rest encryption) + read-only SQL sandbox + `ToolRegistry` tools (`memory.describe`, `memory.search`, `memory.read`, `memory.query`, `memory.note`, `memory.forget`).
- **Migration & cutover**: Additive Alembic migrations only; resumable backfill job (`backfill.py`), parity validator (`scripts/memory_events_validate.py`), rebuildable projectors (`scripts/memory_events_rebuild.py`), shadow reads, and reversible flag cutover while keeping `/api/v1/memory/*` API contracts unchanged.

## Phased PR Breakdown (All Targeting `main`)

| Phase | Scope | Status |
|---|---|---|
| 0 + 1 | Plan doc (`plans/184-IMMUTABLE-EVENT-LOG-MEMORY.md`), schema models, Alembic migration, SQLite/PostgreSQL append-only triggers, schema & immutability tests | This PR |
| 2a | Stdlib ULID (`ids.py`), canonical JSON (`canonical.py`), versioned payload schemas (`schemas.py`) | Planned |
| 2b | `append_event` (`log.py`), DEK management (`keys.py`), chain verifier (`verify.py`), `visibility.py` | Planned |
| 3 | Shadow emission for chat turns & memory policy (`GEIST_MEMORY_EVENT_LOG`) | Planned |
| 4 | Shadow emission for tool calls, approvals, MCP discovery, routines + secret redaction | Planned |
| 5 | Resumable backfill job (`backfill.py`) + validation script (`scripts/memory_events_validate.py`) | Planned |
| 6 | Nullable provenance columns on existing memory tables, projectors, rebuild script | Planned |
| 7a | `EventSearchIndex` (keyless persistent / keyed ephemeral FTS5) + read-only SQL query sandbox | Planned |
| 7b | `memory.*` retrieval tools in `ToolRegistry` + `GET /api/v1/memory/events` | Planned |
| 8 | Shadow reads & provenance-backed `build_memory_context` | Planned |
| 9 | Crypto-shredding / purge redaction job + `memory.forget` tool | Planned |
| 10 | Voice event emission (after voice stack PRs merge) | Planned |
| 11 | Cutover to `primary` mode (projectors become sole writers of derived tables) | Planned |
| 12 | Optional runtime memory consolidation worker (off by default) | Optional |

## Open Decisions & Risks
- **Incognito semantics (before Phase 3)**: Confirm whether memory-disabled/incognito chats emit metadata-only `audit_only` approval events or zero events.
- **Encrypted search at rest (before Phase 7a)**: Confirm ephemeral RAM-only FTS5 for keyed installs vs. SQLCipher-backed persistence.
- **Cross-thread raw access (before Phase 7b)**: Decide default policy for public chats reading raw events from other public chats.
- **Routine memory default (before Phase 4)**: Confirm defaulting routine runs to `private_thread` rather than `public`.
- **Deviations in Phase 0 + 1**:
  - Combined Phase 0 (plan doc) and Phase 1 (schema + append-only DB) into a single initial draft PR.
  - Added `after_create` DDL hooks on `MemoryEvent`, `MemoryEventPayload`, and `MemoryEventKey` so fresh databases initialized via `Base.metadata.create_all` (`app/database_upgrade.py` / `initdb.py`) receive the same triggers as Alembic-migrated databases.
  - Tightened purge/shred triggers so immutable companion columns (`dek_id`, `content_type`, `created_at`) and already-purged/already-shredded rows (`OLD.purged_at IS NULL` / `OLD.destroyed_at IS NULL`) cannot be mutated, and blocked PostgreSQL `TRUNCATE` via statement triggers.
