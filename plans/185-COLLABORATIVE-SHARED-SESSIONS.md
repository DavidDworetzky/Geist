# Collaborative Shared Sessions and Searchable Local Artifacts

## Objective

Enable multi-party collaborative chat sessions between a Geist workstation owner and one or more invited Pitchblend logins, with:

1. **Any-turn collaborative chat** accessible over the remote/Pitchblend run interface, with live multiplayer presence, typing, and active-turn/steering indicators.
2. **Generable, editable, and searchable local chat artifacts** that all parties in a shared chat can read, search, create, and update by default.

## Core Invariants Preserved

- Geist remains a single-workspace local server (`plans/164-WORKSPACE-PRINCIPAL-MULTI-NODE.md`). It does not create local user/password accounts or map Pitchblend OIDC accounts into workspace ownership.
- The host Geist node is the source of truth for chat sharing: a Pitchblend OIDC login (`pitchblend_sub`) can access a chat only when an active, non-revoked `chat_participant` row exists on the host node.
- Collaborators are strictly chat-scoped and cannot access workspace-wide routes (settings, files, memory, MCP, plugins, other chats, or host tool approvals).
- Shared chats default to **isolation**:
  - `ChatSession.memory_enabled` is forced `False` when a chat is shared so the owner's workspace memory never leaks into or out of the shared session.
  - Shared chats expose only chat-scoped artifact tools (`artifacts.create`, `artifacts.update`, `artifacts.read`, `artifacts.search`). Host filesystem (`workspace.*`), shell (`terminal.run`), workspace document search (`documents.search`), image generation, and MCP/adapter tools are blocked fail-closed.
  - Host tool approvals remain owner-only.

## Architecture Overview

### 1. Data Model (`app/models/database/chat_collaboration.py`)

- `chat_participant`: maps `(chat_session_id, pitchblend_sub)` to `display_name`, `role` (`owner` | `collaborator`), `added_by_sub`, `added_at`, and `revoked_at`.
- `chat_artifact`: chat-scoped local artifacts with `artifact_id`, `chat_session_id`, `title`, `kind`, `mime_type`, at-rest encrypted `content_text` (`EncryptedText`), optimistic-concurrency `version`, author/updater attribution, and soft-delete (`deleted_at`).
- `chat_session.chat_history`: optional `author` metadata (`{"sub", "display_name", "role"}`) on history entries and queued instructions, preserving full backward compatibility with existing entries. Per-chat locking serializes read-modify-write updates.

### 2. Chat-Scoped Auth Ceiling (`app/security/operator.py`, `app/security/middleware.py`)

- `OperatorPrincipal` gains optional fields (`scoped_chat_id`, `actor_sub`, `actor_name`, `chat_role`), defaulting to `None` so existing standalone and Pitchblend-managed principals remain unchanged.
- `CollaboratorShareTokenAuthenticator` validates `Authorization: GeistShare <token>` (or `X-Geist-Share-Token`) using constant-time HMAC-SHA256 verification and confirms an active, non-revoked `chat_participant` record in the host database on every request.
- `OperatorAuthenticationMiddleware` enforces a fail-closed route allowlist whenever `principal.is_chat_scoped` is `True`, returning `403` for any route outside the collaborator's `scoped_chat_id`.

### 3. Event Fan-Out, Any-Turn Routing, and Artifact Tools (PR 2)

- `ChatEventBroker` (`app/services/chat_events.py`): in-memory per-chat bounded ring buffer with monotonic `seq`, SSE fan-out (`GET /api/v1/chats/{chat_id}/events?after_seq=...`), live presence, and TTL-bounded typing state.
- Any-turn entry point (`POST /api/v1/chats/{chat_id}/turns`): starts a detached background turn when idle, or routes into `RunControlRegistry.enqueue()` with actor attribution when a run is already active.
- `ChatArtifactService` (`app/services/chat_artifacts.py`) + 4 `ToolRegistry` tools (`artifacts.create`, `artifacts.update`, `artifacts.read`, `artifacts.search`) + REST CRUD/search endpoints under `/api/v1/chats/{chat_id}/artifacts`.

### 4. Multiplayer & Artifacts UI (PR 3)

- `ChatCollaborationBar`: live participant presence pills, typing and active-turn steering indicators, Pitchblend login share modal, and artifacts drawer toggle.
- `ChatArtifactsDrawer`: searchable local artifacts list, inline editor with optimistic-concurrency (`409`) handling, and author attribution.

## Stacked PR Breakdown

1. **PR 1**: Plan doc, `chat_participant` & `chat_artifact` schema + Alembic migration, `OperatorPrincipal` chat-scoping & middleware ceiling, share/isolation service, and schema/auth tests.
2. **PR 2**: `ChatEventBroker`, detachable any-turn collaborative routing, `ChatArtifactService`, `artifacts.*` tools with shared-chat ceiling, collaborative & artifact REST/SSE routes, and service/API tests.
3. **PR 3**: Frontend collaboration hook, multiplayer presence/share UI, searchable/editable chat artifacts drawer, author attribution in chat, and React component tests.
