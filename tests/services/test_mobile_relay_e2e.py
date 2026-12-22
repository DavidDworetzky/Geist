"""End-to-end and Red-Team Checklist tests for Geist's lightweight P2P mobile relay."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest

from agents.models.tool_calling import (
    PERMISSION_MODE_AUTO_APPROVE,
    ToolContext,
    ToolDefinition,
    ToolExecutionOutput,
    tool_requires_approval,
)
from app.security.operator import OperatorCapability, build_relay_operator_principal
from app.services.chat_orchestrator import ChatStreamEvent, RunControlRegistry
from app.services.relay.audit import RelayAuditLog
from app.services.relay.bridge import RelayBridge, RelayRuntimeHooks
from app.services.relay.crypto import (
    ApprovalSignaturePayload,
    E2EEHandshakeInitiator,
    E2EESession,
    HandshakeAck,
    MembershipMember,
    P256DeviceIdentity,
    PeerAuthenticationError,
    VerifiedMembershipSnapshot,
    generate_ulid,
    hash_session_description,
    sign_membership_update,
    sign_signaling_envelope,
    sign_tool_approval,
    verify_membership_chain,
)
from app.services.relay.manager import RelayConfig, RelayManager
from app.services.relay.signaling import (
    DATA_CHANNEL_LABEL,
    DEFAULT_STUN_URL,
    SESSION_PURPOSE,
    HubAuthorization,
    IceServerConfig,
    PitchblendSignalingClient,
    SignalRJsonCodec,
)
from app.services.relay.transport import (
    LoopbackPeerTransport,
    LoopbackTransportHub,
    PeerTransport,
    TransportClosedError,
)
from app.services.tool_approvals import ToolApprovalRegistry


LICENSE_ID = "11111111-2222-4333-8444-555555555555"


def _member(identity: P256DeviceIdentity, *, state: str = "active") -> MembershipMember:
    return MembershipMember(
        activation_id=identity.activation_id(LICENSE_ID),
        public_key_thumbprint=identity.public_key_thumbprint(),
        public_key=identity.public_key_spki_b64(),
        state=state,  # type: ignore[arg-type]
        device_tier=identity.device_tier,
    )


async def _client_handshake(
    *,
    transport: PeerTransport,
    identity: P256DeviceIdentity,
    membership: VerifiedMembershipSnapshot,
    session_id: str,
) -> E2EESession:
    initiator = E2EEHandshakeInitiator(
        identity=identity,
        membership=membership,
        session_id=session_id,
    )
    hello = initiator.create_hello()
    await transport.send(
        json.dumps(hello.to_dict(), separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    raw_ack = await asyncio.wait_for(transport.recv(), timeout=5.0)
    ack = HandshakeAck.from_dict(json.loads(raw_ack.decode("utf-8")))
    return initiator.process_ack(ack)


class _InMemorySignalRHub:
    """In-memory Pitchblend /hubs/sync SignalR JSON router for deterministic E2E tests."""

    def __init__(self) -> None:
        self._sockets: dict[str, _HubSocket] = {}
        self.sessions: dict[str, dict[str, str]] = {}
        self._counter = 0

    def create_ws_factory(self, activation_id: str):
        async def _factory(url: str, headers: dict[str, str]) -> _HubSocket:
            assert url.endswith("/hubs/sync")
            assert headers["Authorization"].startswith("Bearer ")
            assert headers["X-Pitchblend-Device-Proof"]
            assert "Origin" not in headers
            sock = _HubSocket(hub=self, activation_id=activation_id)
            self._sockets[activation_id] = sock
            return sock

        return _factory

    async def handle_client_frame(self, sender_id: str, raw: str) -> None:
        for msg in SignalRJsonCodec.decode_frames(raw):
            if msg.get("protocol") == "json":
                await self._sockets[sender_id].push("{}\x1e")
                continue
            if msg.get("type") == 6:
                continue
            target = msg.get("target")
            args = msg.get("arguments") or []
            inv_id = str(msg.get("invocationId", ""))
            if target == "RequestPeerSession":
                req = args[0]
                peer_id = req["targetActivationId"]
                purpose = req["purpose"]
                self._counter += 1
                session_id = f"p2p-sess-{self._counter}"
                session_info = {
                    "sessionId": session_id,
                    "offererActivationId": sender_id,
                    "answererActivationId": peer_id,
                    "purpose": purpose,
                }
                self.sessions[session_id] = session_info
                if inv_id:
                    await self._sockets[sender_id].push(
                        SignalRJsonCodec.encode_completion(
                            invocation_id=inv_id, result=session_info
                        )
                    )
                if peer_id in self._sockets:
                    await self._sockets[peer_id].push(
                        SignalRJsonCodec.encode_invocation(
                            invocation_id=f"srv-{self._counter}",
                            target="PeerSessionMatched",
                            arguments=[session_info],
                        )
                    )
            elif target in {"SendOffer", "SendAnswer", "SendIceCandidate"}:
                payload = args[0]
                sess = self.sessions[payload["sessionId"]]
                recipient = (
                    sess["answererActivationId"]
                    if sender_id == sess["offererActivationId"]
                    else sess["offererActivationId"]
                )
                event_map = {
                    "SendOffer": "OfferReceived",
                    "SendAnswer": "AnswerReceived",
                    "SendIceCandidate": "IceCandidateReceived",
                }
                if recipient in self._sockets:
                    await self._sockets[recipient].push(
                        SignalRJsonCodec.encode_invocation(
                            invocation_id=f"fwd-{inv_id}",
                            target=event_map[target],
                            arguments=[payload],
                        )
                    )
                if inv_id:
                    await self._sockets[sender_id].push(
                        SignalRJsonCodec.encode_completion(invocation_id=inv_id, result=None)
                    )
            elif inv_id:
                await self._sockets[sender_id].push(
                    SignalRJsonCodec.encode_completion(invocation_id=inv_id, result=None)
                )


class _HubSocket:
    def __init__(self, *, hub: _InMemorySignalRHub, activation_id: str) -> None:
        self._hub = hub
        self._activation_id = activation_id
        self._inbound: asyncio.Queue[str | None] = asyncio.Queue()

    async def push(self, frame: str) -> None:
        await self._inbound.put(frame)

    async def send(self, data: str) -> None:
        await self._hub.handle_client_frame(self._activation_id, data)

    async def recv(self) -> str:
        item = await self._inbound.get()
        if item is None:
            raise ConnectionError("socket closed")
        return item

    async def close(self, code: int = 1000, reason: str = "") -> None:
        await self._inbound.put(None)


async def _send_rpc(
    transport: PeerTransport,
    session: E2EESession,
    op: str,
    args: dict[str, Any] | None = None,
    *,
    request_id: str | None = None,
    ts: float | None = None,
    sig: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    req_id = request_id or generate_ulid()
    body: dict[str, Any] = {
        "t": "req",
        "id": req_id,
        "op": op,
        "ts": time.time() if ts is None else ts,
        "args": args or {},
    }
    if sig is not None:
        body["sig"] = sig
    await transport.send(session.encrypt_frame(json.dumps(body).encode("utf-8")))
    events: list[dict[str, Any]] = []
    while True:
        raw = await asyncio.wait_for(transport.recv(), timeout=5.0)
        msg = json.loads(session.decrypt_frame(raw).decode("utf-8"))
        if msg.get("t") == "evt":
            events.append(msg)
            continue
        return msg, events


def _make_runtime_fixture() -> tuple[RelayRuntimeHooks, ToolApprovalRegistry, RunControlRegistry]:
    approvals = ToolApprovalRegistry()
    runs = RunControlRegistry()
    chats = [{"chat_id": 1, "title": "Build Geist Relay"}]
    history = {1: [{"role": "user", "content": "status?"}]}

    def start_chat_stream(
        message: str,
        chat_id: int | None,
        workspace_id: int,
        origin: str,
    ):
        assert origin == "relay"
        rid = "run-chat-1"
        runs.start(rid, workspace_id=workspace_id, origin="relay")
        yield ChatStreamEvent(
            event="run_started",
            payload={"run_id": rid, "chat_id": chat_id or 1, "workspace_id": workspace_id},
        )
        yield ChatStreamEvent(
            event="text_delta",
            payload={"run_id": rid, "delta": f"ack:{len(message)}"},
        )
        yield ChatStreamEvent(event="run_completed", payload={"run_id": rid})
        runs.finish(rid)

    hooks = RelayRuntimeHooks(
        workspace_id_provider=lambda: 1,
        run_controls=runs,
        approval_registry=approvals,
        list_chats=lambda ws_id, limit: chats[:limit],
        get_chat_history=lambda cid, ws_id, limit: history.get(cid, [])[:limit],
        start_chat_stream=start_chat_stream,
    )
    return hooks, approvals, runs


def test_relay_origin_permission_floor_and_sticky_taint_promotion():
    def _noop_handler(_ctx: ToolContext, _args: Any) -> ToolExecutionOutput:
        return ToolExecutionOutput(content="ok")

    read_tool = ToolDefinition(
        name="workspace.read_file",
        description="read",
        arguments_schema={"type": "object", "properties": {}},
        handler=_noop_handler,
        side_effect="read",
        approval_exempt=True,
    )
    write_tool = ToolDefinition(
        name="workspace.write_file",
        description="write",
        arguments_schema={"type": "object", "properties": {}},
        handler=_noop_handler,
        side_effect="filesystem_write",
        approval_exempt=True,
    )
    process_tool = ToolDefinition(
        name="terminal.run",
        description="shell",
        arguments_schema={"type": "object", "properties": {}},
        handler=_noop_handler,
        side_effect="process",
        approval_exempt=True,
    )

    always_allow = frozenset({"workspace.read_file", "workspace.write_file", "terminal.run"})
    local_ctx = ToolContext(
        workspace_id=1,
        chat_id=1,
        run_id="run-local",
        permission_mode=PERMISSION_MODE_AUTO_APPROVE,
        always_allow_tools=always_allow,
        origin="local",
    )
    relay_ctx = ToolContext(
        workspace_id=1,
        chat_id=1,
        run_id="run-relay",
        permission_mode=PERMISSION_MODE_AUTO_APPROVE,
        always_allow_tools=always_allow,
        origin="relay",
    )

    # Locally started auto_approve run skips approval; relay-origin NEVER skips non-read.
    assert not tool_requires_approval(write_tool, local_ctx)
    assert not tool_requires_approval(read_tool, relay_ctx)
    assert tool_requires_approval(write_tool, relay_ctx)
    assert tool_requires_approval(process_tool, relay_ctx)

    # Relay principal never receives settings or MCP management capabilities.
    principal = build_relay_operator_principal(
        device_id="phone-1",
        target_node_id="node-1",
        workspace_id=1,
    )
    assert not principal.is_loopback
    assert not principal.is_local_operator
    assert OperatorCapability.TOOLS_MANAGE not in principal.capabilities
    assert OperatorCapability.SETTINGS_WRITE not in principal.capabilities

    # Sticky promotion: local run receives relay run.instruct -> permanently relay-tainted.
    runs = RunControlRegistry()
    runs.start("run-local-1", workspace_id=1, origin="local")
    assert runs.origin("run-local-1") == "local"
    assert runs.enqueue("run-local-1", 1, "inst-1", "steered from phone", origin="relay")
    assert runs.origin("run-local-1") == "relay"
    # Even a subsequent local instruction cannot un-taint the run.
    assert runs.enqueue("run-local-1", 1, "inst-2", "follow-up from desktop", origin="local")
    assert runs.origin("run-local-1") == "relay"


def test_e2e_p2p_session_over_mock_signalr_and_red_team_checklist(tmp_path: Path):
    async def _run() -> None:
        node = P256DeviceIdentity.generate(device_tier="hardware")
        hw_phone = P256DeviceIdentity.generate(device_tier="hardware")
        sw_phone = P256DeviceIdentity.generate(device_tier="software")

        m_node = _member(node)
        m_hw = _member(hw_phone)
        m_sw = _member(sw_phone)

        u1 = sign_membership_update(
            identity=node,
            license_id=LICENSE_ID,
            revision=1,
            action="bootstrap",
            subject_activation_id=m_node.activation_id,
            members=(m_node,),
        )
        u2 = sign_membership_update(
            identity=node,
            license_id=LICENSE_ID,
            revision=2,
            action="device_added",
            subject_activation_id=m_hw.activation_id,
            members=(m_node, m_hw),
        )
        u3 = sign_membership_update(
            identity=node,
            license_id=LICENSE_ID,
            revision=3,
            action="device_added",
            subject_activation_id=m_sw.activation_id,
            members=(m_node, m_hw, m_sw),
        )
        membership = verify_membership_chain(LICENSE_ID, (u1, u2, u3))

        audit_path = tmp_path / "relay-audit.log"
        audit = RelayAuditLog(audit_path)
        hooks, approvals, runs = _make_runtime_fixture()
        bridge = RelayBridge(
            node_identity=node,
            membership=membership,
            hooks=hooks,
            audit_log=audit,
        )
        bridge.set_device_tier(m_hw.activation_id, "hardware")
        bridge.set_device_tier(m_sw.activation_id, "software")

        # 1. Mock SignalR /hubs/sync negotiation + Loopback DataChannel (geist-remote/v1).
        signalr_hub = _InMemorySignalRHub()
        transport_hub = LoopbackTransportHub()

        node_events: list[tuple[str, list[Any]]] = []
        phone_events: list[tuple[str, list[Any]]] = []

        async def _node_on_event(target: str, arguments: list[Any]) -> None:
            node_events.append((target, arguments))

        async def _phone_on_event(target: str, arguments: list[Any]) -> None:
            phone_events.append((target, arguments))

        node_sig = PitchblendSignalingClient(
            identity=node,
            license_id=LICENSE_ID,
            membership=membership,
            websocket_factory=signalr_hub.create_ws_factory(m_node.activation_id),
        )
        hw_sig = PitchblendSignalingClient(
            identity=hw_phone,
            license_id=LICENSE_ID,
            membership=membership,
            websocket_factory=signalr_hub.create_ws_factory(m_hw.activation_id),
        )
        node_sig.register_event_handler(_node_on_event)
        hw_sig.register_event_handler(_phone_on_event)

        auth = HubAuthorization(
            hub_url="wss://pitchblend.example.com/hubs/sync",
            bearer_token="hdr.eyJqdGkiOiJqdGktMSJ9.sig",
            device_proof="proof-1",
            expires_at_utc="2026-12-22T18:00:00Z",
            ice_servers=(IceServerConfig(urls=(DEFAULT_STUN_URL,)),),
        )
        await node_sig.connect(auth)
        await hw_sig.connect(auth)

        matched = await hw_sig.request_peer_session(
            m_node.activation_id, purpose=SESSION_PURPOSE
        )
        session_id = str(matched["sessionId"])
        node_sig.bind_session_peer(
            session_id, peer_activation_id=m_hw.activation_id, peer_role="offerer"
        )
        hw_sig.bind_session_peer(
            session_id, peer_activation_id=m_node.activation_id, peer_role="answerer"
        )

        offer_transport = transport_hub.create_transport(label=DATA_CHANNEL_LABEL)
        offer_sdp = await offer_transport.create_offer()
        await hw_sig.send_offer(session_id=session_id, sequence=1, sdp=offer_sdp)
        await asyncio.sleep(0.05)

        received_offer = next(args[0] for tgt, args in node_events if tgt == "OfferReceived")
        answer_transport = transport_hub.create_transport(label=DATA_CHANNEL_LABEL)
        answer_sdp = await answer_transport.accept_offer_and_create_answer(received_offer["sdp"])
        await node_sig.send_answer(session_id=session_id, sequence=1, sdp=answer_sdp)
        await asyncio.sleep(0.05)

        received_answer = next(args[0] for tgt, args in phone_events if tgt == "AnswerReceived")
        await offer_transport.accept_answer(received_answer["sdp"])
        await offer_transport.wait_open()
        await answer_transport.wait_open()

        # Start node bridge session & perform mutual E2EE handshake over geist-remote/v1.
        node_task = asyncio.create_task(
            bridge.serve_transport(answer_transport, session_id=session_id)
        )
        hw_session = await _client_handshake(
            transport=offer_transport,
            identity=hw_phone,
            membership=membership,
            session_id=session_id,
        )

        # 2. Normal commands + chat streaming + secret prompt redaction check.
        secret_prompt = "TOP_SECRET_PROMPT_BODY_9911"
        status_resp, _ = await _send_rpc(offer_transport, hw_session, "node.status")
        assert status_resp["ok"] is True
        assert status_resp["result"]["node_id"] == m_node.activation_id

        chats_resp, _ = await _send_rpc(offer_transport, hw_session, "chats.list", {"limit": 10})
        assert chats_resp["ok"] is True
        assert chats_resp["result"]["chats"][0]["chat_id"] == 1

        chat_resp, chat_events = await _send_rpc(
            offer_transport,
            hw_session,
            "chat.send",
            {"chat_id": 1, "prompt": secret_prompt},
        )
        assert chat_resp["ok"] is True
        # Wait briefly for background stream events to flush over DataChannel.
        deadline = time.monotonic() + 2.0
        while not any(e.get("event") == "run_completed" for e in chat_events):
            if time.monotonic() > deadline:
                break
            raw_evt = await asyncio.wait_for(offer_transport.recv(), timeout=1.0)
            evt_msg = json.loads(hw_session.decrypt_frame(raw_evt).decode("utf-8"))
            if evt_msg.get("t") == "evt":
                chat_events.append(evt_msg)
        assert any(e.get("event") == "text_delta" for e in chat_events)

        # Disallowed ops (settings/MCP/inference-hosts) are rejected.
        bad_op, _ = await _send_rpc(offer_transport, hw_session, "settings.write", {"foo": "bar"})
        assert bad_op["ok"] is False
        assert bad_op["error"]["code"] == "operation_not_allowed"

        # 3. Sticky origin="relay" promotion via run.instruct on a local run.
        runs.start("run-local-auto", workspace_id=1, origin="local")
        instruct_resp, _ = await _send_rpc(
            offer_transport,
            hw_session,
            "run.instruct",
            {"run_id": "run-local-auto", "text": "SECRET_TOOL_ARG_BODY_7744"},
        )
        assert instruct_resp["ok"] is True
        assert runs.origin("run-local-auto") == "relay"

        # 4. Signed tool approvals: hardware approves Write, cannot approve High or standing grant.
        write_pending = approvals.request(
            run_id="run-local-auto",
            call_id="call-write-1",
            tool_name="workspace.write_file",
            arguments_fingerprint="arg-fp-write-1",
            workspace_id=1,
            definition_fingerprint="def-fp-write",
            side_effect="filesystem_write",
        )
        high_pending = approvals.request(
            run_id="run-local-auto",
            call_id="call-proc-1",
            tool_name="terminal.run",
            arguments_fingerprint="arg-fp-proc-1",
            workspace_id=1,
            definition_fingerprint="def-fp-proc",
            side_effect="process",
        )

        # Standing grant rejected even with valid hardware signature.
        req_id_standing = generate_ulid()
        standing_payload = ApprovalSignaturePayload(
            approval_id=write_pending.approval_id,
            call_id=write_pending.call_id,
            run_id=write_pending.run_id,
            target_node_id=m_node.activation_id,
            device_id=m_hw.activation_id,
            approval_nonce=write_pending.approval_nonce,
            tool_name=write_pending.tool_name,
            arguments_fingerprint=write_pending.arguments_fingerprint,
            definition_fingerprint=write_pending.definition_fingerprint,
            decision="approve",
            pending_expires_at=int(write_pending.expires_at_epoch),
            request_id=req_id_standing,
        )
        standing_resp, _ = await _send_rpc(
            offer_transport,
            hw_session,
            "run.approve",
            {
                "run_id": write_pending.run_id,
                "approval_id": write_pending.approval_id,
                "call_id": write_pending.call_id,
                "approval_nonce": write_pending.approval_nonce,
                "target_node_id": m_node.activation_id,
                "scope": "session",
            },
            request_id=req_id_standing,
            sig=sign_tool_approval(hw_phone, standing_payload),
        )
        assert standing_resp["ok"] is False
        assert standing_resp["error"]["code"] == "standing_grants_forbidden"
        assert not write_pending.event.is_set()

        # High-tier (process) tool call cannot be approved remotely even by hardware tier.
        req_id_high = generate_ulid()
        high_sig_payload = ApprovalSignaturePayload(
            approval_id=high_pending.approval_id,
            call_id=high_pending.call_id,
            run_id=high_pending.run_id,
            target_node_id=m_node.activation_id,
            device_id=m_hw.activation_id,
            approval_nonce=high_pending.approval_nonce,
            tool_name=high_pending.tool_name,
            arguments_fingerprint=high_pending.arguments_fingerprint,
            definition_fingerprint=high_pending.definition_fingerprint,
            decision="approve",
            pending_expires_at=int(high_pending.expires_at_epoch),
            request_id=req_id_high,
        )
        high_resp, _ = await _send_rpc(
            offer_transport,
            hw_session,
            "run.approve",
            {
                "run_id": high_pending.run_id,
                "approval_id": high_pending.approval_id,
                "call_id": high_pending.call_id,
                "approval_nonce": high_pending.approval_nonce,
                "target_node_id": m_node.activation_id,
            },
            request_id=req_id_high,
            sig=sign_tool_approval(hw_phone, high_sig_payload),
        )
        assert high_resp["ok"] is False
        assert high_resp["error"]["code"] == "high_tier_local_only"
        assert not high_pending.event.is_set()

        # Valid hardware signature approves Write tool call once.
        req_id_write = generate_ulid()
        write_sig_payload = ApprovalSignaturePayload(
            approval_id=write_pending.approval_id,
            call_id=write_pending.call_id,
            run_id=write_pending.run_id,
            target_node_id=m_node.activation_id,
            device_id=m_hw.activation_id,
            approval_nonce=write_pending.approval_nonce,
            tool_name=write_pending.tool_name,
            arguments_fingerprint=write_pending.arguments_fingerprint,
            definition_fingerprint=write_pending.definition_fingerprint,
            decision="approve",
            pending_expires_at=int(write_pending.expires_at_epoch),
            request_id=req_id_write,
        )
        write_resp, _ = await _send_rpc(
            offer_transport,
            hw_session,
            "run.approve",
            {
                "run_id": write_pending.run_id,
                "approval_id": write_pending.approval_id,
                "call_id": write_pending.call_id,
                "approval_nonce": write_pending.approval_nonce,
                "target_node_id": m_node.activation_id,
            },
            request_id=req_id_write,
            sig=sign_tool_approval(hw_phone, write_sig_payload),
        )
        assert write_resp["ok"] is True
        assert write_pending.event.is_set()
        assert write_pending.decision == "approve"

        # 5. Software-tier device: blocked from approving Write, allowed to deny.
        tamper_enabled = [False]

        def tamper_when_armed(frame: bytes) -> list[bytes]:
            if tamper_enabled[0]:
                tamper_enabled[0] = False
                obj = json.loads(frame.decode("utf-8"))
                obj["ct"] = ("X" if obj["ct"][0] != "X" else "Y") + obj["ct"][1:]
                return [json.dumps(obj).encode("utf-8")]
            return [frame]

        sw_offer, sw_answer = LoopbackPeerTransport.create_pair(
            initiator_interceptor=tamper_when_armed
        )
        sw_task = asyncio.create_task(bridge.serve_transport(sw_answer, session_id="sess-sw"))
        sw_session = await _client_handshake(
            transport=sw_offer,
            identity=sw_phone,
            membership=membership,
            session_id="sess-sw",
        )
        write_pending_2 = approvals.request(
            run_id="run-local-auto",
            call_id="call-write-2",
            tool_name="workspace.write_file",
            arguments_fingerprint="arg-fp-write-2",
            workspace_id=1,
            definition_fingerprint="def-fp-write",
            side_effect="filesystem_write",
        )
        req_id_sw_approve = generate_ulid()
        sw_approve_payload = ApprovalSignaturePayload(
            approval_id=write_pending_2.approval_id,
            call_id=write_pending_2.call_id,
            run_id=write_pending_2.run_id,
            target_node_id=m_node.activation_id,
            device_id=m_sw.activation_id,
            approval_nonce=write_pending_2.approval_nonce,
            tool_name=write_pending_2.tool_name,
            arguments_fingerprint=write_pending_2.arguments_fingerprint,
            definition_fingerprint=write_pending_2.definition_fingerprint,
            decision="approve",
            pending_expires_at=int(write_pending_2.expires_at_epoch),
            request_id=req_id_sw_approve,
        )
        sw_approve_resp, _ = await _send_rpc(
            sw_offer,
            sw_session,
            "run.approve",
            {
                "run_id": write_pending_2.run_id,
                "approval_id": write_pending_2.approval_id,
                "call_id": write_pending_2.call_id,
                "approval_nonce": write_pending_2.approval_nonce,
                "target_node_id": m_node.activation_id,
            },
            request_id=req_id_sw_approve,
            sig=sign_tool_approval(sw_phone, sw_approve_payload),
        )
        assert sw_approve_resp["ok"] is False
        assert sw_approve_resp["error"]["code"] == "software_tier_approval_denied"
        assert not write_pending_2.event.is_set()

        # Software-tier device CAN deny.
        req_id_sw_deny = generate_ulid()
        sw_deny_payload = ApprovalSignaturePayload(
            approval_id=write_pending_2.approval_id,
            call_id=write_pending_2.call_id,
            run_id=write_pending_2.run_id,
            target_node_id=m_node.activation_id,
            device_id=m_sw.activation_id,
            approval_nonce=write_pending_2.approval_nonce,
            tool_name=write_pending_2.tool_name,
            arguments_fingerprint=write_pending_2.arguments_fingerprint,
            definition_fingerprint=write_pending_2.definition_fingerprint,
            decision="deny",
            pending_expires_at=int(write_pending_2.expires_at_epoch),
            request_id=req_id_sw_deny,
        )
        sw_deny_resp, _ = await _send_rpc(
            sw_offer,
            sw_session,
            "run.deny",
            {
                "run_id": write_pending_2.run_id,
                "approval_id": write_pending_2.approval_id,
                "call_id": write_pending_2.call_id,
                "approval_nonce": write_pending_2.approval_nonce,
                "target_node_id": m_node.activation_id,
            },
            request_id=req_id_sw_deny,
            sig=sign_tool_approval(sw_phone, sw_deny_payload),
        )
        assert sw_deny_resp["ok"] is True
        assert write_pending_2.event.is_set()
        assert write_pending_2.decision == "deny"

        # 6. Immediate revocation takes effect within one message.
        await bridge.revoke_device(m_hw.activation_id, reason="stolen_phone")
        await asyncio.wait_for(node_task, timeout=2.0)
        assert not offer_transport.is_open

        # Reconnecting with the revoked device fails immediately at handshake.
        rev_offer, rev_answer = LoopbackPeerTransport.create_pair()
        rev_node_task = asyncio.create_task(
            bridge.serve_transport(rev_answer, session_id="sess-revoked")
        )
        with pytest.raises((TransportClosedError, PeerAuthenticationError, TimeoutError)):
            await _client_handshake(
                transport=rev_offer,
                identity=hw_phone,
                membership=membership,
                session_id="sess-revoked",
            )
        await asyncio.wait_for(rev_node_task, timeout=2.0)

        # 7. Active wire attacker tampering with an encrypted DataChannel frame drops session.
        tamper_enabled[0] = True
        await sw_offer.send(
            sw_session.encrypt_frame(
                json.dumps(
                    {
                        "t": "req",
                        "id": generate_ulid(),
                        "op": "node.status",
                        "ts": time.time(),
                        "args": {},
                    }
                ).encode("utf-8")
            )
        )
        await asyncio.wait_for(sw_task, timeout=2.0)
        assert not sw_answer.is_open

        # 8. Audit log hash chain intact AND zero sensitive bodies leaked.
        raw_audit = audit_path.read_text(encoding="utf-8")
        assert secret_prompt not in raw_audit
        assert "SECRET_TOOL_ARG_BODY_7744" not in raw_audit
        assert audit.verify_chain() is True
        assert len([line for line in raw_audit.splitlines() if line.strip()]) >= 10

        await node_sig.close()
        await hw_sig.close()

    asyncio.run(_run())


def test_relay_manager_disabled_by_default_and_fail_open_lifecycle(tmp_path: Path, monkeypatch):
    async def _run() -> None:
        monkeypatch.delenv("GEIST_RELAY_ENABLED", raising=False)
        monkeypatch.delenv("GEIST_RELAY_CLOUD_URL", raising=False)
        monkeypatch.delenv("GEIST_RELAY_LICENSE_ID", raising=False)

        disabled_mgr = RelayManager.from_env()
        await disabled_mgr.start()
        assert disabled_mgr.state == "disabled"
        await disabled_mgr.stop()

        # Enabled but pointing at an unreachable Pitchblend server: fails open, never blocks.
        async def broken_http(method: str, url: str, headers: dict[str, str], body: Any):
            raise OSError("pitchblend cloud offline")

        cfg = RelayConfig(
            enabled=True,
            cloud_base_url="https://pitchblend.invalid",
            license_id=LICENSE_ID,
            data_dir=tmp_path / "relay-state",
            initial_backoff_seconds=0.05,
            max_backoff_seconds=0.1,
        )
        hooks, _, _ = _make_runtime_fixture()
        mgr = RelayManager(cfg, hooks=hooks, http_requester=broken_http)
        await mgr.start()
        await asyncio.sleep(0.12)
        assert mgr.state == "degraded"
        assert mgr.last_error is not None

        # Cleanly stops (matching #433 DesktopModes.switch() into dedicated LAN hosting)
        # and restarts cleanly when returning to normal mode.
        await mgr.stop()
        assert mgr.state == "stopped"
        await mgr.start()
        await asyncio.sleep(0.12)
        assert mgr.state == "degraded"
        await mgr.stop()
        assert mgr.state == "stopped"

    asyncio.run(_run())


def test_unverified_rogue_signaling_offer_rejected_by_signaling():
    node = P256DeviceIdentity.generate(device_tier="hardware")
    rogue = P256DeviceIdentity.generate(device_tier="hardware")
    m_node = _member(node)
    u1 = sign_membership_update(
        identity=node,
        license_id=LICENSE_ID,
        revision=1,
        action="bootstrap",
        subject_activation_id=m_node.activation_id,
        members=(m_node,),
    )
    membership = verify_membership_chain(LICENSE_ID, (u1,))

    sig = PitchblendSignalingClient(
        identity=node,
        license_id=LICENSE_ID,
        membership=membership,
    )
    sdp = "v=0\r\n"
    rogue_signature = sign_signaling_envelope(
        rogue,
        session_id="sess-evil",
        role="offerer",
        sequence=1,
        message_type="offer",
        payload_hash=hash_session_description(sdp),
    )
    with pytest.raises(PeerAuthenticationError, match="Unbound signaling session"):
        sig.verify_inbound_signal(
            "OfferReceived",
            {
                "sessionId": "sess-evil",
                "sequence": 1,
                "sdp": sdp,
                "signature": rogue_signature,
            },
        )


def test_review_hardening_regression_guards(tmp_path: Path):
    async def _run() -> None:
        node = P256DeviceIdentity.generate(device_tier="hardware")
        phone = P256DeviceIdentity.generate(device_tier="hardware")
        m_node = _member(node)
        m_phone = _member(phone)
        u1 = sign_membership_update(
            identity=node,
            license_id=LICENSE_ID,
            revision=1,
            action="bootstrap",
            subject_activation_id=m_node.activation_id,
            members=(m_node,),
        )
        u2 = sign_membership_update(
            identity=node,
            license_id=LICENSE_ID,
            revision=2,
            action="device_added",
            subject_activation_id=m_phone.activation_id,
            members=(m_node, m_phone),
        )
        membership = verify_membership_chain(LICENSE_ID, (u1, u2))

        audit_path = tmp_path / "audit.log"
        audit = RelayAuditLog(audit_path)
        hooks_base, approvals, _ = _make_runtime_fixture()
        hooks = RelayRuntimeHooks(
            workspace_id_provider=hooks_base.workspace_id_provider,
            run_controls=hooks_base.run_controls,
            approval_registry=hooks_base.approval_registry,
            list_chats=hooks_base.list_chats,
            get_chat_history=hooks_base.get_chat_history,
            start_chat_stream=hooks_base.start_chat_stream,
            chat_belongs_to_workspace=lambda cid, ws_id: cid == 1 and ws_id == 1,
        )
        # Deliberately do NOT call bridge.set_device_tier(phone, "hardware"):
        # unattested devices must fail closed to "software".
        bridge = RelayBridge(
            node_identity=node,
            membership=membership,
            hooks=hooks,
            audit_log=audit,
        )

        offer, answer = LoopbackPeerTransport.create_pair()
        server_task = asyncio.create_task(bridge.serve_transport(answer, session_id="sess-guard"))
        session = await _client_handshake(
            transport=offer,
            identity=phone,
            membership=membership,
            session_id="sess-guard",
        )

        # 1. Invalid page argument returns invalid_args without killing the session.
        bad_page, _ = await _send_rpc(offer, session, "chats.list", {"page": "nope"})
        assert bad_page["ok"] is False
        assert bad_page["error"]["code"] == "invalid_args"

        # 2. Cross-workspace chat_id is rejected on both chats.history and chat.send.
        forbidden_hist, _ = await _send_rpc(offer, session, "chats.history", {"chat_id": 999})
        assert forbidden_hist["ok"] is False
        assert forbidden_hist["error"]["code"] == "forbidden"

        forbidden_send, _ = await _send_rpc(
            offer, session, "chat.send", {"chat_id": 999, "prompt": "hi"}
        )
        assert forbidden_send["ok"] is False
        assert forbidden_send["error"]["code"] == "forbidden"

        # 3. Unattested device defaults to software tier and cannot approve Write calls.
        pending = approvals.request(
            run_id="run-guard",
            call_id="call-guard",
            tool_name="workspace.write_file",
            arguments_fingerprint="arg-fp",
            workspace_id=1,
            definition_fingerprint="def-fp",
            side_effect="filesystem_write",
        )
        req_id = generate_ulid()
        sig_payload = ApprovalSignaturePayload(
            approval_id=pending.approval_id,
            call_id=pending.call_id,
            run_id=pending.run_id,
            target_node_id=m_node.activation_id,
            device_id=m_phone.activation_id,
            approval_nonce=pending.approval_nonce,
            tool_name=pending.tool_name,
            arguments_fingerprint=pending.arguments_fingerprint,
            definition_fingerprint=pending.definition_fingerprint,
            decision="approve",
            pending_expires_at=int(pending.expires_at_epoch),
            request_id=req_id,
        )
        approve_resp, _ = await _send_rpc(
            offer,
            session,
            "run.approve",
            {
                "run_id": pending.run_id,
                "approval_id": pending.approval_id,
                "call_id": pending.call_id,
                "approval_nonce": pending.approval_nonce,
                "target_node_id": m_node.activation_id,
            },
            request_id=req_id,
            sig=sign_tool_approval(phone, sig_payload),
        )
        assert approve_resp["ok"] is False
        assert approve_resp["error"]["code"] == "software_tier_approval_denied"

        # 4. Suspending a device drops its active session without permanently blacklisting it.
        u3_suspend = sign_membership_update(
            identity=node,
            license_id=LICENSE_ID,
            revision=3,
            action="snapshot",
            subject_activation_id=None,
            members=(m_node, _member(phone, state="suspended")),
        )
        suspended_snap = verify_membership_chain(
            LICENSE_ID, (u3_suspend,), trusted_anchor=membership
        )
        bridge.update_membership(suspended_snap)
        await asyncio.wait_for(server_task, timeout=2.0)

        u4_restore = sign_membership_update(
            identity=node,
            license_id=LICENSE_ID,
            revision=4,
            action="snapshot",
            subject_activation_id=None,
            members=(m_node, m_phone),
        )
        restored_snap = verify_membership_chain(
            LICENSE_ID, (u4_restore,), trusted_anchor=suspended_snap
        )
        bridge.update_membership(restored_snap)

        offer2, answer2 = LoopbackPeerTransport.create_pair()
        server_task_2 = asyncio.create_task(
            bridge.serve_transport(answer2, session_id="sess-restored")
        )
        session2 = await _client_handshake(
            transport=offer2,
            identity=phone,
            membership=restored_snap,
            session_id="sess-restored",
        )
        ok_resp, _ = await _send_rpc(offer2, session2, "node.status")
        assert ok_resp["ok"] is True
        await offer2.close()
        await asyncio.wait_for(server_task_2, timeout=2.0)

        # 5. Corrupted audit log tail causes verify_chain() -> False and flags is_corrupted.
        assert audit.verify_chain() is True
        with audit_path.open("a", encoding="utf-8") as handle:
            handle.write("{corrupt-tail\n")
        assert audit.verify_chain() is False
        reloaded_audit = RelayAuditLog(audit_path)
        assert reloaded_audit.is_corrupted is True

    asyncio.run(_run())
