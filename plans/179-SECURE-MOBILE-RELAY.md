# Lightweight P2P Mobile Relay for Remote Geist Control

## Objective

Let a lightweight mobile app, signed in with a Pitchblend account, start and
steer Geist agent runs on David's own workstations (approve tool calls, stop
runs, read chats) using a **direct peer-to-peer WebRTC DataChannel transport**
that relies on Pitchblend Cloud (`/api/v1/sync`, `/api/sync`, and `/hubs/sync`)
**only** for initial authentication, signed device mesh verification, presence,
SDP/ICE signaling, and optional short-lived ephemeral TURN fallback, while
preserving every security invariant from PR #390:

- every Geist node's normal control/agent API stays bound to loopback and opens
  **no inbound port** (distinct from `#433`'s explicit opt-in dedicated LAN
  inference-hosting mode, which is **already merged on `main`** and exposes
  only an isolated memoryless LAN HTTPS inference listener with no DB, memory,
  or control routes);
- Pitchblend Cloud signaling and any optional ephemeral TURN relay **cannot
  read, forge, MITM, or inject** commands, results, or rogue peers: every
  `geist-remote/v1` DataChannel runs a zero-trust E2EE session (ephemeral
  X25519 ECDH + HKDF-SHA256 + AES-256-GCM or ChaCha20-Poly1305) whose handshake
  transcripts are signed by each peer's canonical P-256 device key and verified
  strictly against the locally verified signed Pitchblend mesh membership
  snapshot;
- replay and ordering protection is enforced at every layer: per-frame
  directional IVs and strictly monotonic `seq` numbers inside the E2EE session,
  plus ±5 minute timestamp windows and a 24-hour ULID idempotency cache across
  commands;
- a tool call runs only after **an explicit ECDSA P-256 signed user
  confirmation** bound to `(approval_id, call_id, target_node_id,
  approval_nonce, arguments_fingerprint, definition_fingerprint)`, enforcing
  device key tiers (`hardware` vs `software`: `software`-tier devices can
  read/deny only and cannot approve Write/High tool calls), sticky
  `origin="relay"` promotion on `run.instruct`, and desktop-only execution for
  High-tier (`process` / `terminal.run`) tools in the MVP;
- **progressive adaptation and fail-open local Geist**: the relay is disabled
  by default unless configured, keeps local Geist running normally when
  unconfigured, offline, or missing optional `aiortc`, and shuts down and
  restarts cleanly across `#433` `DesktopModes` normal↔hosting `lifespan`
  transitions.

## Evolution from PR #390

PR #390 originally proposed an always-on cloud WebSocket proxy (Cloudflare
Workers + one Durable Object per node) carrying Noise IK frames for every token
and command. Because Pitchblend Cloud (`PhantasmalAI/pitchblendAI`) already
ships an authenticated, signed-membership WebRTC rendezvous plane
(`/api/v1/sync`, `/api/sync`, and WebSocket-only `/hubs/sync`), moving Geist's
mobile relay onto that shared rendezvous plane eliminates an entire always-on
proxy tier:

| Dimension | PR #390 Always-On Cloud Proxy | Lightweight P2P WebRTC DataChannel (Implemented) |
| --- | --- | --- |
| Cloud infrastructure | Dedicated Workers + Durable Object per node proxying 100% of frames | Existing Pitchblend Cloud `/api/v1/sync` + `/hubs/sync` signaling only + optional ephemeral TURN fallback |
| Steady-state traffic path | Phone → Cloud Proxy → Geist Node | Phone ↔ Geist Node directly over WebRTC DataChannel (`geist-remote/v1`) via STUN (`stun:stun.cloudflare.com:3478`), falling back to ephemeral TURN only behind symmetric NATs |
| Device identity & mesh trust | Separate relay device table + QR Noise XXpsk3 pairing | Shared Pitchblend canonical P-256 SPKI keys, proof-of-possession (`pitchblend-sync-device-possession/v1`), RFC 9562 v8 activation UUIDs, and signed membership chain (`pitchblend-sync-membership-update/v1`) |
| E2EE session crypto | Noise IK over cloud WebSocket | Ephemeral X25519 ECDH + HKDF-SHA256 + AES-256-GCM / ChaCha20-Poly1305 with P-256 transcript authentication pinned to the locally verified membership snapshot |
| Dependency footprint | Required adding `cryptography` | Reuses `cryptography==50.0.2` (already pinned on `main` via `#433`), `websockets`, `httpx`, `fastapi`, `pydantic`, plus optional `aiortc` when present |

## Current Architecture & Merged Prerequisites

- **Merged on `main` (`#433` — Dedicated LAN Inference Hosting):**
  - Pins `cryptography==50.0.2` and `zeroconf==0.154.0` in `pyproject.toml` and
    `uv.lock`.
  - Provides `atomic_write` (`0600`) and `ensure_private_dir` (`0700`) in
    `app/inference_pairing.py`, reused by `P256DeviceIdentity.load_or_create`.
  - Provides `DesktopModes.switch()` (`app/inference_desktop.py`), which exits
    Geist's normal FastAPI `lifespan` when entering dedicated LAN inference
    hosting and re-enters `open_normal()` when hosting stops. Because
    `RelayManager` is wired into `create_app()`'s `lifespan` in `app/main.py`,
    entering hosting mode automatically stops signaling and active P2P sessions,
    and exiting hosting mode cleanly restarts the relay.
  - `/api/v1/inference-hosts/*` remains loopback-only and strictly off the
    relay operation allowlist.
- **Merged on `main` (`#316`, `#370`, `#422–#426`, `#381`):**
  - `SecurityAuditLog` hash-only JSONL pattern (`app/services/mcp_security.py`),
    log redaction (`app/logging_redaction.py`), `ToolApprovalRegistry`
    (`app/services/tool_approvals.py`), and `OperatorPrincipal`
    (`app/security/operator.py`).

## Shared Wire Contract with Pitchblend Cloud (`PhantasmalAI/pitchblendAI`)

### 1. Device Identity & Signed Mesh Membership (`/api/v1/sync`)

- **Device key**: canonical DER SubjectPublicKeyInfo (SPKI) P-256 (`SECP256R1`)
  public key encoded as canonical standard base64; thumbprint is unpadded
  base64url SHA-256 of the SPKI DER bytes.
- **Activation UUID**: deterministic RFC 9562 v8 UUID derived from
  `SHA-256(encode_fields("pitchblend-sync-activation-id/v1", license_id, thumbprint))`
  where `encode_fields` prefixes each UTF-8 string with its 4-byte big-endian
  length.
- **Signatures**: ECDSA P-256 SHA-256 in 64-byte IEEE P1363 `(r || s)` unpadded
  base64url format (`ECDSA_P256_SHA256_P1363`).
- **Proof-of-possession**: signed over
  `encode_fields("pitchblend-sync-device-possession/v1", license_id, thumbprint)`.
- **Signed membership chain**: every update on
  `GET /api/v1/sync/licenses/{licenseId}/membership` is signed over
  `encode_fields("pitchblend-sync-membership-update/v1", license_id, revision,
  action, signer_activation_id, subject_activation_id, snapshot_digest)`.
  Geist verifies revision monotonicity, signer membership in the prior verified
  snapshot, key/thumbprint/activationId binding, immutability of device
  identities, and non-reactivation of revoked devices. Cloud device states from
  `/devices` can only make trust *more* restrictive (`revoked > suspended > active`).

### 2. WebSocket-Only SignalR Rendezvous (`/api/sync` + `/hubs/sync`)

- Challenge/ticket flow:
  1. `POST /api/sync/devices/{activationId}/challenges`
  2. Sign `pitchblend-sync-device-proof/v1` (`ticket`) with node P-256 key
  3. `POST /api/sync/tickets` → returns compact JWT `ticket`, same-origin
     `hubUrl` (`/hubs/sync`), `expiresAtUtc`, and `iceServers`.
  4. Sign `X-Pitchblend-Device-Proof` (`hub-connect`, `GET`, `/hubs/sync`) bound
     to ticket `jti` and SHA-256(ticket).
- Transport security:
  - **WebSocket-only** upgrade to `/hubs/sync` with `Authorization: Bearer <ticket>`
    and `X-Pitchblend-Device-Proof: <proof>`.
  - No query-string token (`?access_token=...` rejected), no `Origin` header,
    no long polling or SSE fallback.
- SignalR JSON v1 (`\x1e` record separator):
  - Session purpose: `"geist_remote"`.
  - DataChannel label: `"geist-remote/v1"` (unexpected channel labels are closed
    immediately).
  - ICE servers: `stun:stun.cloudflare.com:3478` by default, plus optional
    short-lived ephemeral `turn:`/`turns:` entries with temporary `username` and
    `credential` when configured on Pitchblend Cloud.
  - All `SendOffer`, `SendAnswer`, `SendIceCandidate`, `ConfirmTranscript`, and
    `LeaveSession` envelopes are signed with `pitchblend-sync-v1` P-256
    signatures and verified against the locally verified membership snapshot.

### 3. Zero-Trust E2EE & Control Protocol over DataChannel (`geist-remote/v1`)

1. **Mutual P-256 + Ephemeral X25519 Handshake (`geist-remote-e2ee/v1`)**:
   - Initiator sends `hs_hello` carrying `session_id`, `license_id`,
     `activation_id`, ephemeral X25519 public key, 32-byte nonce, cipher suite
     (`aes-256-gcm` or `chacha20-poly1305`), timestamp (±5 min window), and a
     P-256 signature over the canonical hello transcript.
   - Responder (Geist node) checks `activation_id` is `active` in its locally
     verified `VerifiedMembershipSnapshot` (and not locally revoked), verifies
     the P-256 signature, generates its own ephemeral X25519 keypair + nonce,
     computes `ECDH`, derives directional send/recv keys and 4-byte IV prefixes
     via `HKDF-SHA256(salt=SHA-256(full_transcript), info="geist-remote-e2ee/v1|keys")`,
     and responds with a P-256-signed `hs_ack` over the full mutual transcript.
   - Initiator verifies `hs_ack` against its locally verified membership
     snapshot and derives identical directional keys.
2. **Sequenced Transport Frames**:
   - 96-bit AEAD nonce = `4-byte directional IV prefix || 8-byte big-endian seq`.
   - AAD binds `("geist-remote-frame/v1", session_id, license_id, sender_id, receiver_id, seq)`.
   - Receiver strictly requires `seq == expected_recv_seq`; any replayed,
     reordered, skipped, or tampered frame fails authentication and drops the
     session.
3. **Application Replay & Idempotency Protection**:
   - Every command carries a 26-char Crockford Base32 ULID `id` and UTC `ts`.
   - `ReplayIdempotencyGuard` rejects timestamps outside ±5 minutes, returns the
     cached response for exact duplicate `(device_id, ulid, payload_sha256)`
     within 24 hours, and rejects reused ULIDs with altered arguments.

### 4. Authorization, Tool Approvals, and Revocation

- **Explicit Operation Allowlist** (`ALLOWED_RELAY_OPS` in
  `app/services/relay/bridge.py`):
  `node.status`, `chats.list`, `chats.history`, `approvals.list`, `chat.send`,
  `run.instruct`, `run.stop` (`run.cancel`), `run.approve`, `run.deny`.
  All settings, MCP CRUD, plugins, model management, and `/api/v1/inference-hosts/*`
  operations remain strictly unreachable over the relay.
- **Principal Binding**:
  `build_relay_operator_principal` (`app/security/operator.py`) creates an
  immutable `OperatorPrincipal` with `authentication_method="relay-device"`,
  `is_loopback=False`, `is_local_operator=False`, `controller_node_id=device_id`,
  `target_node_id=node_id`, `audience="geist-node:<node_id>"`, and never grants
  `TOOLS_MANAGE` or `SETTINGS_WRITE`.
- **Relay-Origin Permission Floor & Sticky Taint**:
  - `ToolContext.origin: Literal["local", "relay", "routine"]` defaults to
    `"local"`.
  - In `tool_requires_approval` (`agents/models/tool_calling.py`),
    `context.origin == "relay" and definition.side_effect != "read"` is
    evaluated **before** `approval_exempt`, `auto_approve`, and `always_allow`.
  - Calling `run.instruct` from a relay principal calls
    `RunControlRegistry.enqueue(..., origin="relay")`, which atomically promotes
    the active run to sticky `origin="relay"` so all subsequent write/process
    tool calls in a locally started `auto_approve` run require explicit approval.
- **Signed Approvals & Device Key Tier**:
  - `run.approve` and `run.deny` require an ECDSA P-256 signature over canonical
    `geist-relay/approval/v1` JSON binding `approval_id`, `call_id`, `run_id`,
    `target_node_id`, `audience`, `device_id`, `approval_nonce`, `tool_name`,
    `arguments_fingerprint`, `definition_fingerprint`, `decision`,
    `pending_expires_at`, and `request_id`.
  - Standing grants (`session`, `always`) are unconditionally rejected for
    remote principals (`allow_standing=False`).
  - `software`-tier devices can read, chat, and `deny`, but are blocked from
    approving any Write or High tool call (`software_tier_approval_denied`),
    leaving the call pending for desktop confirmation.
  - `hardware`-tier devices can approve Write calls (`filesystem_write`,
    `external_write`) with a valid signature, while High-tier (`process` /
    `terminal.run`) remains local-only on the desktop (`high_tier_local_only`).
- **Immediate Revocation & Hash-Chained Audit Log**:
  - `RelayBridge.revoke_device()` marks the device revoked locally and in the
    snapshot, drops active sessions, and re-checks authorization on every
    inbound frame (effective within one message).
  - `RelayAuditLog` (`app/services/relay/audit.py`) writes append-only
    hash-chained JSONL (`default_data_dir()/relay-audit.log`) recording
    `connect`, `auth`, `command`, `approval`, `deny`, `revoke`, `disconnect`,
    `error`, and `rate_limit` with SHA-256 hashes only — never prompt or tool
    argument bodies.

## Implementation Layout

- `app/services/relay/crypto.py`: P-256 identity, Pitchblend proof-of-possession
  and signed membership verification, SignalR envelope signing, ephemeral X25519
  + HKDF-SHA256 + AEAD E2EE sessions, ULID/timestamp/idempotency guard, and
  canonical signed tool-approval verification.
- `app/services/relay/signaling.py`: Pitchblend `/api/v1/sync` mesh client,
  `/api/sync/tickets` challenge/ticket exchange, ICE server validation (STUN +
  optional ephemeral TURN), and WebSocket-only SignalR JSON `/hubs/sync` client.
- `app/services/relay/transport.py`: `PeerTransport` interface,
  `WebRTCDataChannelTransport` (gracefully optional `aiortc` adapter failing
  closed when absent), and `LoopbackPeerTransport` for deterministic E2E tests.
- `app/services/relay/bridge.py`: Authenticated P2P session loop, explicit
  operation allowlist, approval tier/signature enforcement, and orchestrator
  integration.
- `app/services/relay/manager.py`: Outbound-only `RelayManager` wired into
  `app/main.py` lifespan (disabled by default, fail-open local Geist, clean
  `#433` hosting-mode stop/restart).
- `app/services/relay/audit.py`: Hash-chained, body-free JSONL audit log.

## Red-Team Checklist (Verified by `tests/services/test_mobile_relay_*.py`)

- [x] A signaling server or wire attacker that rewrites, replays, drops, or
      reorders frames cannot cause any tool execution or approval.
- [x] An unverified or signaling-injected peer not present in the locally
      verified signed Pitchblend membership snapshot is rejected.
- [x] A `software`-tier device cannot approve any non-read tool call (`deny`
      only; Write and High calls defer to desktop).
- [x] A `hardware`-tier device with a valid P-256 signature cannot approve
      High-tier (`process`) calls, issue standing grants (`session`/`always`),
      or modify settings/MCP/plugins/inference-hosting config.
- [x] A `run.instruct` sent from a relay principal into a local `auto_approve`
      run promotes it to sticky `origin="relay"` so subsequent writes require
      explicit approval.
- [x] Revocation takes effect within one message and tears down active sessions.
- [x] Normal Geist stays loopback-bound with zero inbound ports opened, runs
      unaffected when the relay is unconfigured or offline, and cleanly stops
      and restarts the relay across `#433` dedicated LAN inference hosting
      `lifespan` transitions.
- [x] Audit log records every relay operation with an intact hash chain and
      zero sensitive prompt or tool argument bodies.
