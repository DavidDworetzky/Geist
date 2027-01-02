"""Authenticated E2EE P2P relay bridge into Geist's orchestrator and approval boundaries.

Dispatches an explicit allowlist of operations over an encrypted WebRTC
DataChannel (``geist-remote/v1``) with zero inbound ports and without proxying
arbitrary HTTP routes.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import hashlib
import hmac
import json
import logging
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from agents.models.tool_calling import ModelRequestConfig, ToolOrigin
from app.runtime_config import application_version
from app.security.operator import (
    OperatorCapability,
    OperatorPrincipal,
    build_relay_operator_principal,
)
from app.services.chat_orchestrator import ChatStreamEvent, RunControlRegistry
from app.services.relay.audit import RelayAuditEventType, RelayAuditLog
from app.services.relay.crypto import (
    ApprovalSignaturePayload,
    DeviceKeyTier,
    E2EEHandshakeResponder,
    E2EESession,
    FrameAuthenticationError,
    HandshakeHello,
    P256DeviceIdentity,
    PeerAuthenticationError,
    RelayCryptoError,
    ReplayIdempotencyGuard,
    ReplayOrOrderError,
    VerifiedMembershipSnapshot,
    normalize_uuid,
    verify_tool_approval,
)
from app.services.relay.transport import PeerTransport, TransportClosedError, TransportError
from app.services.tool_approvals import ToolApprovalRegistry


logger = logging.getLogger(__name__)

MAX_PROMPT_BYTES = 32 * 1024
MAX_INSTRUCTION_BYTES = 4 * 1024
DEFAULT_COMMANDS_PER_MINUTE = 60

ALLOWED_RELAY_OPS: frozenset[str] = frozenset(
    {
        "node.status",
        "chats.list",
        "chats.history",
        "approvals.list",
        "chat.send",
        "run.instruct",
        "run.stop",
        "run.cancel",
        "run.approve",
        "run.deny",
    }
)


@dataclass(frozen=True)
class RelayRuntimeHooks:
    """Service-layer callbacks injected into ``RelayBridge`` (defaults wire to Geist)."""

    workspace_id_provider: Callable[[], int]
    run_controls: RunControlRegistry
    approval_registry: ToolApprovalRegistry
    list_chats: Callable[[int, int], Any]
    get_chat_history: Callable[[int, int, int], Any]
    start_chat_stream: Callable[[str, int | None, int, ToolOrigin], Iterator[ChatStreamEvent]]
    chat_belongs_to_workspace: Callable[[int, int], bool] | None = None


def _parse_int_arg(
    args: Mapping[str, Any],
    key: str,
    default: int,
    *,
    minimum: int = 1,
    maximum: int | None = None,
) -> int | None:
    """Parse a strict JSON integer argument, rejecting bools, strings, floats, and nulls."""
    value = args.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        return None
    if maximum is not None and value > maximum:
        return maximum
    return value


def build_default_runtime_hooks() -> RelayRuntimeHooks:
    """Wire ``RelayBridge`` directly to Geist's in-process services."""
    from app.main import (
        chat_orchestrator,
        chat_system_prompt,
        default_agent_type,
        get_active_agent,
        intent_router_enabled,
        run_controls,
    )
    from app.models.database.chat_session import (
        ChatSession,
        get_paginated_chat_history,
        get_paginated_chat_sessions,
    )
    from app.models.database.database import SessionLocal
    from app.models.database.geist_user import get_default_workspace
    from app.services.tool_approvals import approval_registry
    from app.services.user_settings_service import UserSettingsService

    def _chat_belongs_to_workspace(chat_id: int, workspace_id: int) -> bool:
        with SessionLocal() as session:
            row = (
                session.query(ChatSession)
                .filter(ChatSession.chat_session_id == chat_id)
                .first()
            )
            if row is None:
                return False
            return row.user_id is None or int(row.user_id) == workspace_id

    def _start_chat_stream(
        prompt: str,
        chat_id: int | None,
        workspace_id: int,
        origin: ToolOrigin,
    ) -> Iterator[ChatStreamEvent]:
        settings = UserSettingsService.get_or_create_workspace_settings_by_id(workspace_id)
        agent = get_active_agent(default_agent_type)
        config = ModelRequestConfig(
            max_tokens=settings.default_max_tokens,
            temperature=settings.default_temperature,
            top_p=settings.default_top_p,
            frequency_penalty=settings.default_frequency_penalty,
            presence_penalty=settings.default_presence_penalty,
        )
        return chat_orchestrator.stream(
            backend=agent,
            prompt=prompt,
            workspace_id=workspace_id,
            chat_id=chat_id,
            config=config,
            system_prompt=chat_system_prompt(True, ""),
            enable_tools=True,
            agentic_mode=bool(settings.agentic_mode_enabled),
            enable_intent_router=intent_router_enabled(workspace_id),
            local_operator=False,
            origin=origin,
            interactive=True,
        )

    return RelayRuntimeHooks(
        workspace_id_provider=lambda: int(get_default_workspace().workspace_id),
        run_controls=run_controls,
        approval_registry=approval_registry,
        list_chats=lambda page, page_size: get_paginated_chat_sessions(page, page_size),
        get_chat_history=lambda session_id, page, page_size: get_paginated_chat_history(
            session_id, page, page_size
        ),
        start_chat_stream=_start_chat_stream,
        chat_belongs_to_workspace=_chat_belongs_to_workspace,
    )


def _serialize_event_payload(payload: Any) -> Any:
    if dataclasses.is_dataclass(payload) and not isinstance(payload, type):
        return dataclasses.asdict(payload)
    if hasattr(payload, "model_dump"):
        return payload.model_dump(mode="json")
    return payload


def _payload_sha256(op: str, args: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        {"op": op, "args": args},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class _PerDeviceRateLimiter:
    def __init__(
        self,
        *,
        max_per_minute: int = DEFAULT_COMMANDS_PER_MINUTE,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_per_minute = max_per_minute
        self._clock = clock
        self._windows: dict[str, deque[float]] = {}

    def allow(self, device_id: str) -> bool:
        now = self._clock()
        window = self._windows.setdefault(device_id, deque())
        cutoff = now - 60.0
        while window and window[0] <= cutoff:
            window.popleft()
        if len(window) >= self._max_per_minute:
            return False
        window.append(now)
        return True


class _ActivePeerSession:
    def __init__(
        self,
        *,
        device_id: str,
        device_tier: DeviceKeyTier,
        session_id: str,
        transport: PeerTransport,
        e2ee: E2EESession,
    ) -> None:
        self.device_id = device_id
        self.device_tier = device_tier
        self.session_id = session_id
        self.transport = transport
        self.e2ee = e2ee
        self.send_lock = asyncio.Lock()
        self.event_seq = 0
        self.background_tasks: set[asyncio.Task[None]] = set()

    async def send_json(self, message: Mapping[str, Any]) -> None:
        raw = json.dumps(message, ensure_ascii=False, separators=(",", ":"), default=str).encode(
            "utf-8"
        )
        async with self.send_lock:
            encrypted = self.e2ee.encrypt_frame(raw)
            await self.transport.send(encrypted)

    async def close(self) -> None:
        self.e2ee.close()
        for task in list(self.background_tasks):
            if not task.done():
                task.cancel()
        await self.transport.close()


class RelayBridge:
    """Zero-trust P2P relay session server and allowlisted command dispatcher."""

    def __init__(
        self,
        *,
        node_identity: P256DeviceIdentity,
        membership: VerifiedMembershipSnapshot,
        hooks: RelayRuntimeHooks,
        audit_log: RelayAuditLog | None = None,
        node_id: str | None = None,
        clock: Callable[[], float] = time.time,
        commands_per_minute: int = DEFAULT_COMMANDS_PER_MINUTE,
    ) -> None:
        self.node_identity = node_identity
        self.membership = membership
        self.hooks = hooks
        self.audit = audit_log or RelayAuditLog()
        self.node_id = node_id or node_identity.activation_id(membership.license_id)
        self._clock = clock
        self._idempotency = ReplayIdempotencyGuard(clock=clock)
        self._rate_limiter = _PerDeviceRateLimiter(max_per_minute=commands_per_minute)
        self._revoked_devices: set[str] = set()
        self._device_tiers: dict[str, DeviceKeyTier] = {}
        self._active_sessions: dict[str, list[_ActivePeerSession]] = {}

    def set_device_tier(self, device_id: str, tier: DeviceKeyTier) -> None:
        """Record hardware vs software key tier for an enrolled peer device."""
        normalized = normalize_uuid(device_id)
        self._device_tiers[normalized] = tier
        if self.membership.get_member(normalized) is not None:
            self.membership.set_device_tier(normalized, tier)

    def update_membership(self, snapshot: VerifiedMembershipSnapshot) -> None:
        """Replace verified mesh membership and drop sessions for revoked/suspended devices."""
        self.membership = snapshot
        for device_id in list(self._active_sessions):
            if not self._is_device_authorized(device_id):
                member = snapshot.get_member(device_id)
                if member is not None and member.state == "revoked":
                    self._revoked_devices.add(normalize_uuid(device_id))
                sessions = self._active_sessions.pop(device_id, [])
                for peer_session in sessions:
                    peer_session.e2ee.close()
                    with contextlib.suppress(RuntimeError):
                        asyncio.get_running_loop().create_task(peer_session.close())

    def _device_tier(self, device_id: str) -> DeviceKeyTier:
        """Return locally attested device tier, failing closed to ``software``."""
        normalized = normalize_uuid(device_id)
        return self._device_tiers.get(normalized, "software")

    def _is_device_authorized(self, device_id: str) -> bool:
        try:
            normalized = normalize_uuid(device_id)
        except RelayCryptoError:
            return False
        if normalized in self._revoked_devices:
            return False
        return self.membership.is_active(normalized)

    async def revoke_device(self, device_id: str, *, reason: str = "revoked") -> None:
        """Immediately revoke a device and invalidate every active session for it."""
        normalized = normalize_uuid(device_id)
        self._revoked_devices.add(normalized)
        self.membership.apply_revocation(normalized)
        self.audit.record("revoke", outcome="ok", device_id=normalized, reason=reason)
        sessions = self._active_sessions.pop(normalized, [])
        for peer_session in sessions:
            await peer_session.close()

    async def close_all_sessions(self) -> None:
        """Gracefully close all active P2P peer sessions."""
        all_sessions: list[_ActivePeerSession] = []
        for sessions in self._active_sessions.values():
            all_sessions.extend(sessions)
        self._active_sessions.clear()
        for peer_session in all_sessions:
            await peer_session.close()

    async def serve_transport(
        self,
        transport: PeerTransport,
        *,
        session_id: str,
        expected_peer_activation_id: str | None = None,
    ) -> None:
        """Authenticate a P2P DataChannel peer and serve encrypted commands until close."""
        peer_session: _ActivePeerSession | None = None
        peer_device_id: str | None = expected_peer_activation_id
        self.audit.record(
            "connect",
            outcome="started",
            device_id=peer_device_id,
            session_id=session_id,
        )
        try:
            await transport.wait_open(timeout=15.0)
            raw_hello = await transport.recv(timeout=15.0)
            try:
                hello_dict = json.loads(raw_hello.decode("utf-8"))
                if not isinstance(hello_dict, Mapping):
                    raise PeerAuthenticationError("Handshake payload must be a JSON object")
                hello = HandshakeHello.from_dict(hello_dict)
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise PeerAuthenticationError("Malformed handshake JSON") from error

            peer_device_id = hello.activation_id
            if not self._is_device_authorized(peer_device_id):
                raise PeerAuthenticationError("Peer device is not active or has been revoked")

            responder = E2EEHandshakeResponder(
                identity=self.node_identity,
                membership=self.membership,
                session_id=session_id,
                clock=self._clock,
            )
            ack, e2ee_session = responder.accept_hello(
                hello,
                expected_peer_activation_id=expected_peer_activation_id,
            )
            await transport.send(
                json.dumps(ack.to_dict(), separators=(",", ":"), sort_keys=True).encode("utf-8")
            )
            tier = self._device_tier(peer_device_id)
            peer_session = _ActivePeerSession(
                device_id=peer_device_id,
                device_tier=tier,
                session_id=session_id,
                transport=transport,
                e2ee=e2ee_session,
            )
            self._active_sessions.setdefault(peer_device_id, []).append(peer_session)
            self.audit.record(
                "auth",
                outcome="ok",
                device_id=peer_device_id,
                session_id=session_id,
                device_tier=tier,
            )

            while not peer_session.e2ee.is_closed:
                raw_frame = await transport.recv()
                if not self._is_device_authorized(peer_device_id):
                    self.audit.record(
                        "revoke",
                        outcome="rejected",
                        device_id=peer_device_id,
                        session_id=session_id,
                        reason="device_revoked",
                    )
                    break
                try:
                    plaintext = peer_session.e2ee.decrypt_frame(raw_frame)
                except (FrameAuthenticationError, ReplayOrOrderError) as error:
                    self.audit.record(
                        "error",
                        outcome="rejected",
                        device_id=peer_device_id,
                        session_id=session_id,
                        reason=type(error).__name__,
                    )
                    break
                await self._handle_plaintext(peer_session, plaintext)
        except (PeerAuthenticationError, ReplayOrOrderError) as error:
            self.audit.record(
                "auth",
                outcome="rejected",
                device_id=peer_device_id,
                session_id=session_id,
                reason=str(error),
            )
        except (TransportClosedError, asyncio.CancelledError):
            pass
        except TransportError as error:
            self.audit.record(
                "error",
                outcome="transport_error",
                device_id=peer_device_id,
                session_id=session_id,
                reason=str(error),
            )
        finally:
            if peer_session is not None:
                sessions = self._active_sessions.get(peer_session.device_id, [])
                if peer_session in sessions:
                    sessions.remove(peer_session)
                if not sessions and peer_session.device_id in self._active_sessions:
                    self._active_sessions.pop(peer_session.device_id, None)
                await peer_session.close()
            else:
                await transport.close()
            self.audit.record(
                "disconnect",
                outcome="closed",
                device_id=peer_device_id,
                session_id=session_id,
            )

    async def _handle_plaintext(self, session: _ActivePeerSession, plaintext: bytes) -> None:
        try:
            message = json.loads(plaintext.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self.audit.record(
                "error",
                outcome="rejected",
                device_id=session.device_id,
                session_id=session.session_id,
                reason="invalid_json",
            )
            return
        if not isinstance(message, Mapping) or message.get("t") != "req":
            return

        request_id = str(message.get("id", ""))
        op = str(message.get("op", ""))
        raw_args = message.get("args")
        args: Mapping[str, Any] = raw_args if isinstance(raw_args, Mapping) else {}
        timestamp = message.get("ts")
        signature = message.get("sig")
        digest = _payload_sha256(op, args)

        if not self._is_device_authorized(session.device_id):
            self.audit.record(
                "revoke",
                outcome="rejected",
                device_id=session.device_id,
                session_id=session.session_id,
                request_id=request_id or None,
                op=op or None,
                reason="device_revoked",
            )
            await session.close()
            return

        if not self._rate_limiter.allow(session.device_id):
            self.audit.record(
                "rate_limit",
                outcome="rejected",
                device_id=session.device_id,
                session_id=session.session_id,
                request_id=request_id or None,
                op=op or None,
                reason="rate_limit_exceeded",
            )
            await session.send_json(
                {
                    "t": "res",
                    "re": request_id,
                    "ok": False,
                    "error": {"code": "rate_limited", "message": "Command rate limit exceeded"},
                }
            )
            return

        if not isinstance(timestamp, int | float) or isinstance(timestamp, bool):
            await self._reject_request(
                session,
                request_id=request_id,
                op=op,
                payload_sha256=digest,
                code="invalid_timestamp",
                message="Request timestamp is required",
            )
            return

        try:
            cached = self._idempotency.check_request(
                device_id=session.device_id,
                request_id=request_id,
                timestamp=timestamp,
                payload_sha256=digest,
            )
        except ReplayOrOrderError as error:
            await self._reject_request(
                session,
                request_id=request_id,
                op=op,
                payload_sha256=digest,
                code="replay_or_window_rejected",
                message=str(error),
            )
            return

        if cached is not None:
            await session.send_json(cached)
            return

        if op not in ALLOWED_RELAY_OPS:
            await self._reject_request(
                session,
                request_id=request_id,
                op=op,
                payload_sha256=digest,
                code="operation_not_allowed",
                message=f"Operation {op!r} is not permitted over mobile relay",
            )
            return

        workspace_id = self.hooks.workspace_id_provider()
        principal = build_relay_operator_principal(
            device_id=session.device_id,
            target_node_id=self.node_id,
            workspace_id=workspace_id,
            expires_at=datetime.fromtimestamp(session.e2ee.created_at + 3600.0, tz=UTC),
        )

        try:
            response = await self._dispatch_op(
                session=session,
                principal=principal,
                request_id=request_id,
                op=op,
                args=args,
                signature=signature if isinstance(signature, str) else None,
                payload_sha256=digest,
            )
        except Exception as error:
            logger.exception("Relay request dispatch failed for op=%s", op)
            self.audit.record(
                "error",
                outcome="internal_error",
                device_id=session.device_id,
                session_id=session.session_id,
                request_id=request_id,
                op=op,
                payload_sha256=digest,
                device_tier=session.device_tier,
                reason=type(error).__name__,
            )
            response = self._error_response(
                request_id, "internal_error", "Relay request failed unexpectedly"
            )
        self._idempotency.record_response(
            device_id=session.device_id,
            request_id=request_id,
            payload_sha256=digest,
            response=response,
        )
        await session.send_json(response)

    async def _reject_request(
        self,
        session: _ActivePeerSession,
        *,
        request_id: str,
        op: str,
        payload_sha256: str,
        code: str,
        message: str,
    ) -> None:
        self.audit.record(
            "command",
            outcome="rejected",
            device_id=session.device_id,
            session_id=session.session_id,
            request_id=request_id or None,
            op=op or None,
            payload_sha256=payload_sha256,
            device_tier=session.device_tier,
            reason=code,
        )
        await session.send_json(
            {
                "t": "res",
                "re": request_id,
                "ok": False,
                "error": {"code": code, "message": message},
            }
        )

    async def _dispatch_op(
        self,
        *,
        session: _ActivePeerSession,
        principal: OperatorPrincipal,
        request_id: str,
        op: str,
        args: Mapping[str, Any],
        signature: str | None,
        payload_sha256: str,
    ) -> dict[str, Any]:
        if op == "node.status":
            if not principal.has_capability(OperatorCapability.WORKSPACE_READ):
                return self._error_response(request_id, "forbidden", "Capability required")
            result = {
                "node_id": self.node_id,
                "version": application_version(),
                "active_runs": self.hooks.run_controls.active(),
                "server_time": int(self._clock()),
            }
            self.audit.record(
                "command",
                outcome="ok",
                device_id=session.device_id,
                session_id=session.session_id,
                request_id=request_id,
                op=op,
                payload_sha256=payload_sha256,
                device_tier=session.device_tier,
            )
            return {"t": "res", "re": request_id, "ok": True, "result": result}

        if op == "chats.list":
            if not principal.has_capability(OperatorCapability.WORKSPACE_READ):
                return self._error_response(request_id, "forbidden", "Capability required")
            page = _parse_int_arg(args, "page", 1, minimum=1)
            page_size = _parse_int_arg(args, "page_size", 20, minimum=1, maximum=100)
            if page is None or page_size is None:
                return self._error_response(
                    request_id, "invalid_args", "page and page_size must be positive integers"
                )
            chats = await asyncio.to_thread(self.hooks.list_chats, page, page_size)
            self.audit.record(
                "command",
                outcome="ok",
                device_id=session.device_id,
                session_id=session.session_id,
                request_id=request_id,
                op=op,
                payload_sha256=payload_sha256,
                device_tier=session.device_tier,
            )
            return {"t": "res", "re": request_id, "ok": True, "result": {"chats": chats}}

        if op == "chats.history":
            if not principal.has_capability(OperatorCapability.WORKSPACE_READ):
                return self._error_response(request_id, "forbidden", "Capability required")
            chat_id = args.get("chat_id")
            if not isinstance(chat_id, int) or isinstance(chat_id, bool) or chat_id < 1:
                return self._error_response(request_id, "invalid_args", "Valid chat_id is required")
            page = _parse_int_arg(args, "page", 1, minimum=1)
            page_size = _parse_int_arg(args, "page_size", 20, minimum=1, maximum=100)
            if page is None or page_size is None:
                return self._error_response(
                    request_id, "invalid_args", "page and page_size must be positive integers"
                )
            if self.hooks.chat_belongs_to_workspace is not None:
                owned = await asyncio.to_thread(
                    self.hooks.chat_belongs_to_workspace, chat_id, principal.workspace_id
                )
                if not owned:
                    self.audit.record(
                        "command",
                        outcome="rejected",
                        device_id=session.device_id,
                        session_id=session.session_id,
                        request_id=request_id,
                        op=op,
                        payload_sha256=payload_sha256,
                        device_tier=session.device_tier,
                        reason="workspace_mismatch",
                    )
                    return self._error_response(
                        request_id, "forbidden", "Chat does not belong to this workspace"
                    )
            history = await asyncio.to_thread(
                self.hooks.get_chat_history, chat_id, page, page_size
            )
            self.audit.record(
                "command",
                outcome="ok",
                device_id=session.device_id,
                session_id=session.session_id,
                request_id=request_id,
                op=op,
                payload_sha256=payload_sha256,
                device_tier=session.device_tier,
            )
            return {"t": "res", "re": request_id, "ok": True, "result": {"history": history}}

        if op == "approvals.list":
            if not principal.has_capability(OperatorCapability.WORKSPACE_READ):
                return self._error_response(request_id, "forbidden", "Capability required")
            pending_items = self.hooks.approval_registry.pending_for_workspace(
                principal.workspace_id
            )
            serialized = [
                {
                    "approval_id": item.approval_id,
                    "run_id": item.run_id,
                    "call_id": item.call_id,
                    "tool_name": item.tool_name,
                    "side_effect": item.side_effect,
                    "arguments_fingerprint": item.arguments_fingerprint,
                    "definition_fingerprint": item.definition_fingerprint,
                    "approval_nonce": item.approval_nonce,
                    "pending_expires_at": int(item.expires_at_epoch),
                    "target_node_id": self.node_id,
                }
                for item in pending_items
            ]
            self.audit.record(
                "command",
                outcome="ok",
                device_id=session.device_id,
                session_id=session.session_id,
                request_id=request_id,
                op=op,
                payload_sha256=payload_sha256,
                device_tier=session.device_tier,
            )
            return {"t": "res", "re": request_id, "ok": True, "result": {"approvals": serialized}}

        if op == "chat.send":
            return await self._handle_chat_send(
                session=session,
                principal=principal,
                request_id=request_id,
                args=args,
                payload_sha256=payload_sha256,
            )

        if op == "run.instruct":
            return await self._handle_run_instruct(
                session=session,
                principal=principal,
                request_id=request_id,
                args=args,
                payload_sha256=payload_sha256,
            )

        if op in {"run.stop", "run.cancel"}:
            return await self._handle_run_stop(
                session=session,
                principal=principal,
                request_id=request_id,
                op=op,
                args=args,
                payload_sha256=payload_sha256,
            )

        if op in {"run.approve", "run.deny"}:
            return self._handle_tool_approval(
                session=session,
                principal=principal,
                request_id=request_id,
                op=op,
                args=args,
                signature=signature,
                payload_sha256=payload_sha256,
            )

        return self._error_response(request_id, "operation_not_allowed", "Unsupported operation")

    async def _handle_chat_send(
        self,
        *,
        session: _ActivePeerSession,
        principal: OperatorPrincipal,
        request_id: str,
        args: Mapping[str, Any],
        payload_sha256: str,
    ) -> dict[str, Any]:
        if not principal.has_capability(OperatorCapability.TOOLS_EXECUTE):
            return self._error_response(request_id, "forbidden", "Capability required")
        prompt = args.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return self._error_response(request_id, "invalid_args", "Prompt must be non-empty")
        if len(prompt.encode("utf-8")) > MAX_PROMPT_BYTES:
            return self._error_response(request_id, "payload_too_large", "Prompt exceeds 32 KiB")
        raw_chat_id = args.get("chat_id")
        chat_id: int | None = None
        if raw_chat_id is not None:
            if not isinstance(raw_chat_id, int) or isinstance(raw_chat_id, bool) or raw_chat_id < 1:
                return self._error_response(request_id, "invalid_args", "Invalid chat_id")
            chat_id = raw_chat_id
            if self.hooks.chat_belongs_to_workspace is not None:
                owned = await asyncio.to_thread(
                    self.hooks.chat_belongs_to_workspace, chat_id, principal.workspace_id
                )
                if not owned:
                    self.audit.record(
                        "command",
                        outcome="rejected",
                        device_id=session.device_id,
                        session_id=session.session_id,
                        request_id=request_id,
                        op="chat.send",
                        payload_sha256=payload_sha256,
                        device_tier=session.device_tier,
                        reason="workspace_mismatch",
                    )
                    return self._error_response(
                        request_id, "forbidden", "Chat does not belong to this workspace"
                    )

        events_iter = self.hooks.start_chat_stream(
            prompt.strip(),
            chat_id,
            principal.workspace_id,
            "relay",
        )
        run_started_future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )

        async def _pump_stream() -> None:
            loop = asyncio.get_running_loop()
            sentinel = object()
            try:
                while True:
                    event = await loop.run_in_executor(None, next, events_iter, sentinel)
                    if event is sentinel or not isinstance(event, ChatStreamEvent):
                        break
                    payload = _serialize_event_payload(event.payload)
                    if event.event == "run_started" and not run_started_future.done():
                        run_started_future.set_result(
                            dict(payload) if isinstance(payload, Mapping) else {}
                        )
                    if (
                        event.event == "tool_call"
                        and isinstance(payload, dict)
                        and payload.get("status") == "awaiting_approval"
                    ):
                        call_id = str(payload.get("id", ""))
                        run_id = (
                            str(run_started_future.result().get("run_id", ""))
                            if run_started_future.done() and not run_started_future.cancelled()
                            else ""
                        )
                        pending = (
                            self.hooks.approval_registry.get(
                                run_id, call_id, workspace_id=principal.workspace_id
                            )
                            if run_id and call_id
                            else None
                        )
                        if pending is not None:
                            payload["approval"] = {
                                "approval_id": pending.approval_id,
                                "approval_nonce": pending.approval_nonce,
                                "arguments_fingerprint": pending.arguments_fingerprint,
                                "definition_fingerprint": pending.definition_fingerprint,
                                "side_effect": pending.side_effect,
                                "pending_expires_at": int(pending.expires_at_epoch),
                                "target_node_id": self.node_id,
                            }
                    if not session.e2ee.is_closed and self._is_device_authorized(session.device_id):
                        session.event_seq += 1
                        with contextlib.suppress(TransportError, FrameAuthenticationError):
                            # Detach policy: relay-origin runs keep running if transport drops.
                            await session.send_json(
                                {
                                    "t": "evt",
                                    "seq": session.event_seq,
                                    "event": event.event,
                                    "payload": payload,
                                }
                            )
            except Exception as error:
                if not run_started_future.done():
                    run_started_future.set_exception(error)
                logger.warning("Relay chat stream ended with error: %s", type(error).__name__)
            finally:
                if not run_started_future.done():
                    run_started_future.set_result({"run_id": None, "chat_id": chat_id})
                close = getattr(events_iter, "close", None)
                if callable(close):
                    await loop.run_in_executor(None, close)

        task = asyncio.create_task(_pump_stream())
        session.background_tasks.add(task)
        task.add_done_callback(session.background_tasks.discard)

        try:
            started = await asyncio.wait_for(run_started_future, timeout=10.0)
        except (TimeoutError, Exception) as error:
            self.audit.record(
                "error",
                outcome="chat_start_failed",
                device_id=session.device_id,
                session_id=session.session_id,
                request_id=request_id,
                op="chat.send",
                payload_sha256=payload_sha256,
                device_tier=session.device_tier,
                reason=type(error).__name__,
            )
            return self._error_response(
                request_id, "chat_start_failed", "Failed to start chat run"
            )
        run_id = started.get("run_id")
        self.audit.record(
            "command",
            outcome="ok",
            device_id=session.device_id,
            session_id=session.session_id,
            request_id=request_id,
            op="chat.send",
            run_id=str(run_id) if run_id else None,
            payload_sha256=payload_sha256,
            device_tier=session.device_tier,
        )
        return {
            "t": "res",
            "re": request_id,
            "ok": True,
            "result": {"run_id": run_id, "chat_id": started.get("chat_id", chat_id)},
        }

    async def _handle_run_instruct(
        self,
        *,
        session: _ActivePeerSession,
        principal: OperatorPrincipal,
        request_id: str,
        args: Mapping[str, Any],
        payload_sha256: str,
    ) -> dict[str, Any]:
        if not principal.has_capability(OperatorCapability.TOOLS_EXECUTE):
            return self._error_response(request_id, "forbidden", "Capability required")
        run_id = args.get("run_id")
        text = args.get("text")
        if not isinstance(run_id, str) or not run_id:
            return self._error_response(request_id, "invalid_args", "run_id is required")
        if not isinstance(text, str) or not text.strip():
            return self._error_response(request_id, "invalid_args", "Instruction text is required")
        if len(text.encode("utf-8")) > MAX_INSTRUCTION_BYTES:
            return self._error_response(
                request_id, "payload_too_large", "Instruction exceeds 4 KiB"
            )
        try:
            instruction = await asyncio.to_thread(
                self.hooks.run_controls.enqueue,
                run_id,
                principal.workspace_id,
                request_id,
                text.strip(),
                origin="relay",
            )
        except ValueError as error:
            self.audit.record(
                "command",
                outcome="rejected",
                device_id=session.device_id,
                session_id=session.session_id,
                request_id=request_id,
                op="run.instruct",
                run_id=run_id,
                payload_sha256=payload_sha256,
                device_tier=session.device_tier,
                reason=str(error),
            )
            return self._error_response(request_id, "invalid_instruction", str(error))

        if instruction is None:
            return self._error_response(
                request_id,
                "run_not_accepting_input",
                "Run is not active or no longer accepting instructions",
            )
        self.audit.record(
            "command",
            outcome="ok",
            device_id=session.device_id,
            session_id=session.session_id,
            request_id=request_id,
            op="run.instruct",
            run_id=run_id,
            payload_sha256=payload_sha256,
            device_tier=session.device_tier,
        )
        return {
            "t": "res",
            "re": request_id,
            "ok": True,
            "result": {
                "run_id": run_id,
                "instruction_id": instruction["id"],
                "origin": self.hooks.run_controls.origin(run_id),
            },
        }

    async def _handle_run_stop(
        self,
        *,
        session: _ActivePeerSession,
        principal: OperatorPrincipal,
        request_id: str,
        op: str,
        args: Mapping[str, Any],
        payload_sha256: str,
    ) -> dict[str, Any]:
        if not principal.has_capability(OperatorCapability.TOOLS_EXECUTE):
            return self._error_response(request_id, "forbidden", "Capability required")
        run_id = args.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            return self._error_response(request_id, "invalid_args", "run_id is required")
        cancelled = await asyncio.to_thread(
            self.hooks.run_controls.cancel,
            run_id,
            workspace_id=principal.workspace_id,
        )
        self.audit.record(
            "command",
            outcome="ok",
            device_id=session.device_id,
            session_id=session.session_id,
            request_id=request_id,
            op=op,
            run_id=run_id,
            payload_sha256=payload_sha256,
            device_tier=session.device_tier,
        )
        return {
            "t": "res",
            "re": request_id,
            "ok": True,
            "result": {"run_id": run_id, "cancelled": cancelled},
        }

    def _handle_tool_approval(
        self,
        *,
        session: _ActivePeerSession,
        principal: OperatorPrincipal,
        request_id: str,
        op: str,
        args: Mapping[str, Any],
        signature: str | None,
        payload_sha256: str,
    ) -> dict[str, Any]:
        if not principal.has_capability(OperatorCapability.TOOLS_EXECUTE):
            return self._error_response(request_id, "forbidden", "Capability required")

        run_id = args.get("run_id")
        call_id = args.get("call_id")
        approval_id = args.get("approval_id")
        approval_nonce = args.get("approval_nonce")
        target_node_id = args.get("target_node_id", self.node_id)
        requested_decision = args.get(
            "decision", "deny" if op == "run.deny" else "approve"
        )
        requested_scope = args.get("scope")

        if requested_decision in {"session", "always"} or requested_scope in {"session", "always"}:
            self.audit.record(
                "approval",
                outcome="rejected",
                device_id=session.device_id,
                session_id=session.session_id,
                request_id=request_id,
                op=op,
                run_id=str(run_id) if isinstance(run_id, str) else None,
                call_id=str(call_id) if isinstance(call_id, str) else None,
                payload_sha256=payload_sha256,
                device_tier=session.device_tier,
                reason="standing_grants_forbidden",
            )
            return self._error_response(
                request_id,
                "standing_grants_forbidden",
                "Standing grants ('session'/'always') cannot be issued from mobile relay",
            )

        if op == "run.deny":
            decision = "deny"
        elif requested_decision in {"approve", "deny"}:
            decision = str(requested_decision)
        else:
            return self._error_response(
                request_id, "invalid_decision", "Approval decision must be 'approve' or 'deny'"
            )

        if (
            not isinstance(run_id, str)
            or not run_id
            or not isinstance(call_id, str)
            or not call_id
            or not isinstance(approval_id, str)
            or not approval_id
            or not isinstance(approval_nonce, str)
            or not approval_nonce
            or not isinstance(target_node_id, str)
            or not target_node_id
        ):
            return self._error_response(
                request_id,
                "invalid_args",
                "run_id, call_id, approval_id, approval_nonce, and target_node_id are required",
            )

        if not hmac.compare_digest(target_node_id, self.node_id):
            self.audit.record(
                "approval" if decision == "approve" else "deny",
                outcome="rejected",
                device_id=session.device_id,
                session_id=session.session_id,
                request_id=request_id,
                op=op,
                run_id=run_id,
                call_id=call_id,
                approval_id=approval_id,
                payload_sha256=payload_sha256,
                device_tier=session.device_tier,
                reason="target_node_mismatch",
            )
            return self._error_response(
                request_id, "target_node_mismatch", "Approval target_node_id does not match node"
            )

        if not signature:
            self.audit.record(
                "approval" if decision == "approve" else "deny",
                outcome="rejected",
                device_id=session.device_id,
                session_id=session.session_id,
                request_id=request_id,
                op=op,
                run_id=run_id,
                call_id=call_id,
                approval_id=approval_id,
                payload_sha256=payload_sha256,
                device_tier=session.device_tier,
                reason="missing_signature",
            )
            return self._error_response(
                request_id,
                "missing_signature",
                "Tool approval requires an explicit P-256 signature",
            )

        pending = self.hooks.approval_registry.get(
            run_id, call_id, workspace_id=principal.workspace_id
        )
        if pending is None:
            return self._error_response(
                request_id, "approval_not_found", "No pending approval for this run and call"
            )

        # Enforce hardware vs software device key tier before settling.
        if decision == "approve":
            if session.device_tier != "hardware" and pending.side_effect != "read":
                self.audit.record(
                    "approval",
                    outcome="rejected",
                    device_id=session.device_id,
                    session_id=session.session_id,
                    request_id=request_id,
                    op=op,
                    run_id=run_id,
                    call_id=call_id,
                    approval_id=pending.approval_id,
                    tool_name=pending.tool_name,
                    arguments_fingerprint=pending.arguments_fingerprint,
                    device_tier=session.device_tier,
                    reason="software_tier_approval_denied",
                )
                return self._error_response(
                    request_id,
                    "software_tier_approval_denied",
                    "Software-tier devices may read or deny only; approve writes on desktop",
                )
            if pending.side_effect == "process":
                self.audit.record(
                    "approval",
                    outcome="rejected",
                    device_id=session.device_id,
                    session_id=session.session_id,
                    request_id=request_id,
                    op=op,
                    run_id=run_id,
                    call_id=call_id,
                    approval_id=pending.approval_id,
                    tool_name=pending.tool_name,
                    arguments_fingerprint=pending.arguments_fingerprint,
                    device_tier=session.device_tier,
                    reason="high_tier_local_only",
                )
                return self._error_response(
                    request_id,
                    "high_tier_local_only",
                    "Process-class tool calls must be approved locally on the desktop",
                )

        peer_member = self.membership.get_active_member(session.device_id)
        if peer_member is None:
            return self._error_response(request_id, "device_revoked", "Device is not active")

        pending_expires = _parse_int_arg(
            args, "pending_expires_at", int(pending.expires_at_epoch), minimum=0
        )
        if pending_expires is None:
            return self._error_response(
                request_id, "invalid_args", "pending_expires_at must be a non-negative integer"
            )
        if pending_expires != int(pending.expires_at_epoch):
            self.audit.record(
                "approval" if decision == "approve" else "deny",
                outcome="rejected",
                device_id=session.device_id,
                session_id=session.session_id,
                request_id=request_id,
                op=op,
                run_id=run_id,
                call_id=call_id,
                approval_id=approval_id,
                tool_name=pending.tool_name,
                arguments_fingerprint=pending.arguments_fingerprint,
                device_tier=session.device_tier,
                reason="approval_expiry_mismatch",
            )
            return self._error_response(
                request_id, "approval_binding_mismatch", "Approval expiry does not match live call"
            )

        sig_payload = ApprovalSignaturePayload(
            approval_id=pending.approval_id,
            call_id=pending.call_id,
            run_id=pending.run_id,
            target_node_id=self.node_id,
            device_id=session.device_id,
            approval_nonce=pending.approval_nonce,
            tool_name=pending.tool_name,
            arguments_fingerprint=pending.arguments_fingerprint,
            definition_fingerprint=pending.definition_fingerprint,
            decision="approve" if decision == "approve" else "deny",
            pending_expires_at=int(pending.expires_at_epoch),
            request_id=request_id,
        )
        if not verify_tool_approval(peer_member.public_key, sig_payload, signature):
            self.audit.record(
                "approval" if decision == "approve" else "deny",
                outcome="rejected",
                device_id=session.device_id,
                session_id=session.session_id,
                request_id=request_id,
                op=op,
                run_id=run_id,
                call_id=call_id,
                approval_id=approval_id,
                tool_name=pending.tool_name,
                arguments_fingerprint=pending.arguments_fingerprint,
                device_tier=session.device_tier,
                reason="invalid_approval_signature",
            )
            return self._error_response(
                request_id,
                "invalid_approval_signature",
                "Tool approval P-256 signature verification failed",
            )

        expected_arg_fp = args.get("arguments_fingerprint", pending.arguments_fingerprint)
        expected_def_fp = args.get("definition_fingerprint", pending.definition_fingerprint)
        try:
            resolved = self.hooks.approval_registry.resolve(
                run_id,
                call_id,
                "approve" if decision == "approve" else "deny",
                workspace_id=principal.workspace_id,
                expected_approval_id=approval_id,
                expected_approval_nonce=approval_nonce,
                expected_arguments_fingerprint=str(expected_arg_fp),
                expected_definition_fingerprint=str(expected_def_fp),
                allow_standing=False,
            )
        except ValueError as error:
            self.audit.record(
                "approval" if decision == "approve" else "deny",
                outcome="rejected",
                device_id=session.device_id,
                session_id=session.session_id,
                request_id=request_id,
                op=op,
                run_id=run_id,
                call_id=call_id,
                approval_id=approval_id,
                tool_name=pending.tool_name,
                arguments_fingerprint=pending.arguments_fingerprint,
                device_tier=session.device_tier,
                reason=str(error),
            )
            return self._error_response(request_id, "approval_binding_mismatch", str(error))

        if not resolved:
            return self._error_response(
                request_id, "approval_not_found", "Pending approval already settled or expired"
            )

        audit_event: RelayAuditEventType = "approval" if decision == "approve" else "deny"
        self.audit.record(
            audit_event,
            outcome="ok",
            device_id=session.device_id,
            session_id=session.session_id,
            request_id=request_id,
            op=op,
            run_id=run_id,
            call_id=call_id,
            approval_id=pending.approval_id,
            tool_name=pending.tool_name,
            arguments_fingerprint=pending.arguments_fingerprint,
            device_tier=session.device_tier,
        )
        return {
            "t": "res",
            "re": request_id,
            "ok": True,
            "result": {
                "run_id": run_id,
                "call_id": call_id,
                "approval_id": pending.approval_id,
                "decision": decision,
            },
        }

    @staticmethod
    def _error_response(request_id: str, code: str, message: str) -> dict[str, Any]:
        return {
            "t": "res",
            "re": request_id,
            "ok": False,
            "error": {"code": code, "message": message},
        }
