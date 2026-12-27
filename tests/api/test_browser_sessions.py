"""Synthetic MCP and profile fixtures. No package install, browser or network required."""

import json
import re
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents.models.tool_calling import (
    InvocationApproval,
    ModelEvent,
    ModelRequestConfig,
    ModelTurn,
    ToolCall,
    ToolContext,
)
from app.models.database.agent_profile import available_profiles
from app.models.database.chat_session import update_chat_history
from app.models.database.database import SessionLocal
from app.models.database.geist_user import profile_scope
from app.models.database.user_settings import UserSettings
from app.services import browser_reader, browser_runtime
from app.services.browser_reader import BrowserError, NavigationPolicy
from app.services.browser_sessions import BrowserSessions, BrowserToolSource
from app.services.chat_orchestrator import ChatOrchestrator
from app.services.mcp_client import _filtered_child_environment
from app.services.tool_approvals import ToolApprovalRegistry
from app.services.tool_registry import ToolRegistry


ROOT = "/api/v1/browser-sessions"
URL = "https://docs.example.org/first"
ORIGIN = "https://docs.example.org"


class FakeConnection:
    def __init__(self, config):
        self.config = config
        self.root = Path(config.working_directory)
        self.calls = []
        self.closed = False
        self.marker = None
        self.rendered = ""
        self.failure = False
        self.before_snapshot = None

    def list_tools(self):
        return [
            {"name": name}
            for name in (
                "browser_snapshot",
                "browser_navigate",
                "browser_close",
                "browser_evaluate",
            )
        ]

    def call_tool(self, name, arguments, **options):
        self.calls.append((name, arguments))
        if name == "browser_navigate":
            view = json.loads((self.root / "view.json").read_text(encoding="utf-8"))
            assert view["url"] == arguments["url"]
            self.rendered = view["body"]
            self.marker = re.search(r"geist-view-[a-f0-9]{32}", self.rendered).group(0)
        elif name == "browser_snapshot":
            if self.before_snapshot:
                self.before_snapshot()
            if self.failure:
                raise RuntimeError("private upstream trace /tmp/secret-data")
            return str(self.marker) + " secret unrelated browser content"
        else:
            assert name == "browser_close"
        return ""

    def close(self):
        assert not self.closed
        self.closed = True
        return True


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    directory = tmp_path / "node_modules" / "@playwright" / "mcp"
    directory.mkdir(parents=True)
    cli = directory / "cli.js"
    cli.write_text("/* simulated */", encoding="utf-8")
    manifest = directory / "package.json"
    manifest.write_text(
        json.dumps({"name": "@playwright/mcp", "version": "0.0.88"}), encoding="utf-8"
    )
    monkeypatch.setenv("GEIST_PLAYWRIGHT_MCP_CLI", str(cli))
    for name, binary in (("NODE", "node.exe"), ("EXECUTABLE", "chrome.exe")):
        path = tmp_path / binary
        path.write_text("synthetic binary", encoding="utf-8")
        path.chmod(0o700)
        monkeypatch.setenv("GEIST_PLAYWRIGHT_" + name, str(path))
    return cli


def test_reader_rejects_an_unrelated_browser_binary(runtime, tmp_path, monkeypatch):
    binary = tmp_path / "another-browser.exe"
    binary.write_text("synthetic", encoding="utf-8")
    binary.chmod(0o700)
    monkeypatch.setenv("GEIST_PLAYWRIGHT_EXECUTABLE", str(binary))
    assert browser_runtime.trusted_runtime() is None


@pytest.fixture
def feature(runtime, workspace_client, monkeypatch):
    connections = []
    reads = []

    def connect(config):
        client = FakeConnection(config)
        connections.append(client)
        return client

    def read(url, owner, cancellation):
        reads.append((url, owner))
        return SimpleNamespace(
            source_url=url, text="Reviewed " + url.rsplit("/", 1)[-1] + " <script>bad()</script>"
        )

    monkeypatch.setattr(browser_runtime, "McpConnection", connect)
    monkeypatch.setattr(browser_reader, "read_public_page", read)
    client = workspace_client
    # Failed close fixtures must not fill another test's session limit.
    monkeypatch.setattr(client.app.state, "browser_sessions", BrowserSessions())
    chat = update_chat_history(
        "private prompt", "response", user_id=1, memory_enabled=False
    ).chat_session_id
    return SimpleNamespace(
        client=client,
        service=client.app.state.browser_sessions,
        chat=chat,
        connections=connections,
        reads=reads,
        cli=runtime,
    )


def opened(feature, url=URL, **options):
    result = feature.client.post(ROOT, json={"chat_id": feature.chat, "url": url}, **options)
    assert result.status_code == 201, result.text
    return result.json()["id"]


def context(chat):
    return ToolContext(
        workspace_id=1,
        chat_id=chat,
        run_id="test",
        operator_capabilities=frozenset({"tools.execute"}),
        local_operator=True,
    )


def test_only_host_supplied_paths_and_pinned_package_are_available(feature, monkeypatch):
    client = feature.client
    status = client.get(ROOT)
    assert status.status_code == 200 and status.json()["available"]
    assert status.headers["cache-control"] == "no-store"
    assert "private prompt" not in status.text and "cli.js" not in status.text
    for field in ("executable", "env", "cli", "node", "source_url", "fixture_origin", "headless"):
        response = client.post(
            ROOT, json={"url": URL, "chat_id": feature.chat, field: "private-value"}
        )
        assert response.status_code == 422 and "private-value" not in response.text
    for name, version in (("wrong", "0.0.88"), ("@playwright/mcp", "0.0.87")):
        (feature.cli.parent / "package.json").write_text(
            json.dumps(
                {
                    "name": name,
                    "version": version,
                }
            ),
            encoding="utf-8",
        )
        assert client.get(ROOT).json()["available"] is False
        assert client.post(ROOT, json={"url": URL, "chat_id": feature.chat}).status_code == 409
    monkeypatch.setenv("GEIST_PLAYWRIGHT_MCP_CLI", "node_modules/@playwright/mcp/cli.js")
    assert browser_runtime.trusted_runtime() is None
    assert not feature.reads and not feature.connections


def test_client_lock_mcp_entry_requires_its_own_package_pin_and_exact_path(feature, monkeypatch):
    client = Path(__file__).resolve().parents[2] / "client" / "geist"
    lock = json.loads((client / "package-lock.json").read_text(encoding="utf-8"))
    version = lock["packages"]["node_modules/playwright-core"]["version"]
    assert version == browser_runtime.CORE_VERSION
    folder = feature.cli.parents[2] / "playwright-core"
    entry = folder / "lib" / "entry" / "mcp.js"
    entry.parent.mkdir(parents=True)
    entry.write_text("/* simulated */", encoding="utf-8")
    monkeypatch.setenv("GEIST_PLAYWRIGHT_MCP_CLI", str(entry))
    manifest = folder / "package.json"
    for name, pin in (("@playwright/mcp", "0.0.88"), ("playwright-core", "1.61.0")):
        manifest.write_text(json.dumps({"name": name, "version": pin}), encoding="utf-8")
        assert browser_runtime.trusted_runtime() is None
    manifest.write_text(
        json.dumps({"name": "playwright-core", "version": version}), encoding="utf-8"
    )
    status = feature.client.get(ROOT).json()
    assert status["available"] and status["package"] == "playwright-core"
    assert status["version"] == version and "mcp.js" not in str(status)
    opened(feature)
    assert feature.connections[0].config.args[0] == str(entry)
    alternate = folder / "cli.js"
    alternate.write_text("/* not the MCP server */", encoding="utf-8")
    monkeypatch.setenv("GEIST_PLAYWRIGHT_MCP_CLI", str(alternate))
    assert browser_runtime.trusted_runtime() is None
    assert feature.client.get(ROOT).json()["version"] is None


def test_approved_reader_only_and_no_environment_leak(feature, monkeypatch):
    monkeypatch.setenv("NODE_OPTIONS", "synthetic")
    monkeypatch.setenv("NPM_TOKEN", "synthetic")
    monkeypatch.setenv("PLAYWRIGHT_MCP_EXTENSION", "1")
    key = opened(feature)
    client = feature.client
    window = feature.connections[0]
    config = window.config
    assert config.command.endswith("node.exe")
    assert config.args[0] == str(feature.cli)
    assert not any("npx" in item or "latest" in item for item in config.args)
    env = _filtered_child_environment(config.env)
    assert not {"NODE_OPTIONS", "NPM_TOKEN", "PLAYWRIGHT_MCP_EXTENSION"}.intersection(env)
    assert env["HOME"] == str(window.root)
    assert env["PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD"] == "1"
    assert "bad()" in window.rendered and "<script>" not in window.rendered
    assert not (window.root / "view.json").exists()
    settings = json.loads((window.root / "config.json").read_text(encoding="utf-8"))
    assert settings["browser"]["isolated"] is True
    assert settings["browser"]["launchOptions"]["chromiumSandbox"] is True
    assert settings["browser"]["contextOptions"] == {
        "offline": True,
        "serviceWorkers": "block",
        "acceptDownloads": False,
        "javaScriptEnabled": False,
    }
    assert settings["network"] == {"allowedOrigins": [ORIGIN]}
    assert not settings["allowUnrestrictedFileAccess"] and not settings["saveSession"]
    url = f"{ROOT}/{key}"
    for suffix in ("first", "second"):
        assert (
            client.post(url + "/navigate", json={"url": ORIGIN + "/" + suffix}).status_code == 200
        )
        view = client.post(url + "/snapshot")
        assert view.json() == {
            "text": f"Reviewed {suffix} <script>bad()</script>",
            "origin": ORIGIN,
            "untrusted": True,
        }
        assert "secret" not in view.text
    assert len(feature.connections) == 1
    assert client.delete(url).status_code == 204
    assert window.closed and not window.root.exists()
    assert {name for name, _ in window.calls} == {
        "browser_navigate",
        "browser_snapshot",
        "browser_close",
    }
    assert client.delete(url).status_code == 404


def test_fixed_route_uses_the_installed_playwright_page_contract(feature):
    root = Path(__file__).resolve().parents[2]
    client = root / "client" / "geist"
    node = shutil.which("node")
    if not node or not (client / "node_modules" / "playwright").is_dir():
        pytest.skip(
            "The optional frontend Playwright type check requires installed client packages."
        )
    opened(feature)
    directory = feature.connections[0].root
    result = subprocess.run(
        [
            node,
            str(root / "tests" / "fixtures" / "browser_route.mjs"),
            str(directory / "reader.cjs"),
        ],
        cwd=client,
        env=_filtered_child_environment({"HOME": str(directory), "USERPROFILE": str(directory)}),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "target",
    [
        "http://docs.example.org/path",
        "file:///etc/example",
        "javascript:void(0)",
        "https://person:password@docs.example.org/",
        "https://localhost/",
        "https://[::1]/",
        "https://127.0.0.1/",
        "https://10.0.0.1/",
        "https://169.254.169.254/",
        "https://host.internal/",
        "https://docs.example.org:444/",
        "https://docs.example.org/?private=value",
        "https://127.1/",
        "https://docs.example.org\\@elsewhere.example/",
        "https://elsewhere.example/#token",
    ],
)
def test_navigation_rejects_private_or_disallowed_addresses_before_fetch(target):
    with pytest.raises(BrowserError):
        NavigationPolicy().check(target)


def test_navigation_blocks_new_origin_redirect_and_rebinding(feature, monkeypatch):
    url = f"{ROOT}/{opened(feature)}"
    response = feature.client.post(url + "/navigate", json={"url": "https://other.example/"})
    assert response.status_code == 409
    assert len(feature.reads) == 1
    monkeypatch.setattr(
        browser_reader,
        "read_public_page",
        lambda *_: SimpleNamespace(source_url="https://offsite.example.org/", text="do not render"),
    )
    assert feature.client.post(url + "/navigate", json={"url": URL}).status_code == 409
    assert "do not render" not in feature.connections[0].rendered

    from app.services import public_pages

    monkeypatch.setattr(browser_reader, "read_public_page", public_pages.read_public_page)
    monkeypatch.setattr(
        public_pages.socket,
        "getaddrinfo",
        lambda *_: [
            (0, 0, 0, "", ("8.8.8.8", 443)),
            (0, 0, 0, "", ("127.0.0.1", 443)),
        ],
    )
    monkeypatch.setattr(
        public_pages.aiohttp, "ClientSession", lambda **_: pytest.fail("must not connect")
    )
    assert feature.client.post(url + "/navigate", json={"url": URL}).status_code == 409


def test_same_origin_policy_fixture_requires_host_injection(feature, monkeypatch):
    fixture = "http://127.0.0.1:39051"
    assert (
        feature.client.post(ROOT, json={"chat_id": feature.chat, "url": fixture}).status_code == 409
    )
    for invalid in (
        "http://localhost:39100",
        "http://10.0.0.1:3000",
        "http://127.0.0.1:4000/other",
    ):
        with pytest.raises(BrowserError):
            BrowserSessions.for_fixture(invalid)

    async def simulated(url):
        return "local fixture"

    monkeypatch.setattr(browser_reader, "_read_fixture", simulated)
    service = BrowserSessions.for_fixture(fixture)
    try:
        key = service.open(1, feature.chat, fixture + "/review")["id"]
        assert service.snapshot(1, key)["text"] == "local fixture"
        with pytest.raises(BrowserError):
            service.navigate(1, key, "http://127.0.0.1:39052/")
        with pytest.raises(BrowserError):
            service.navigate(1, key, URL)
    finally:
        service.shutdown()


def test_profile_and_chat_ownership_and_stopping_only_owned_windows(feature):
    client = feature.client
    personal = opened(feature)
    assert client.get(ROOT).json()["profile"] == {"key": "default", "name": "Personal"}
    personal_window = feature.connections[0]
    created = client.post("/api/v1/profiles/", json={"name": "Work"}).json()
    work = {"X-Geist-Profile": created["key"]}
    assert client.get(ROOT, headers=work).json()["profile"] == created
    assert not client.get(ROOT, headers=work).json()["sessions"]
    assert (
        client.post(ROOT, headers=work, json={"chat_id": feature.chat, "url": URL}).status_code
        == 404
    )
    for action in ("snapshot", "select", "takeover", "resume", "navigate"):
        resp = client.post(f"{ROOT}/{personal}/{action}", headers=work, json={"url": URL})
        assert resp.status_code == 404
    assert client.delete(f"{ROOT}/{personal}", headers=work).status_code == 404
    owner = available_profiles()[-1].workspace_id
    with profile_scope(owner):
        work_chat = update_chat_history(
            "work", "answer", user_id=owner, memory_enabled=False
        ).chat_session_id
    active = client.post(ROOT, headers=work, json={"chat_id": work_chat, "url": URL})
    assert active.status_code == 201, active.text
    assert feature.service.status()["active"] == 2
    assert client.delete(f"/agent/chat_sessions/{feature.chat}").status_code == 204
    assert personal_window.closed and not feature.connections[1].closed
    assert client.post(f"{ROOT}/{active.json()['id']}/snapshot", headers=work).status_code == 200
    feature.service.stop_all()
    assert feature.connections[1].closed
    assert feature.service.status()["active"] == 0


def test_local_only_privacy_is_rechecked_on_each_read(feature):
    key = opened(feature)
    private = update_chat_history("P", "A", user_id=1, local_only_taint=True, memory_enabled=False)
    assert (
        feature.client.post(ROOT, json={"url": URL, "chat_id": private.chat_session_id}).status_code
        == 409
    )
    with SessionLocal() as db:
        db.add(UserSettings(user_id=1, privacy_mode="local_only"))
        db.commit()
    assert feature.client.post(f"{ROOT}/{key}/snapshot").status_code == 409
    assert not feature.service.selected(1, feature.chat)
    assert feature.client.delete(f"{ROOT}/{key}").status_code == 204


def test_tool_requires_fresh_approval_across_turns_and_cannot_change_destinations(feature):
    service = feature.service
    source = BrowserToolSource(lambda: service)
    registry = ToolRegistry()
    registry.add_source(source)
    ctx = context(feature.chat)
    assert not source.definitions(ctx)
    opened(feature)
    assert not source.definitions(replace(ctx, local_operator=False))
    assert not source.definitions(replace(ctx, workspace_id=2))
    assert not source.definitions(replace(ctx, chat_id=feature.chat + 1))
    assert not source.definitions(replace(ctx, operator_capabilities=frozenset()))
    assert not source.definitions(replace(ctx, task_policy=SimpleNamespace(unattended=True)))
    try:
        for turn in ("first", "second"):
            ctx = replace(ctx, run_id=turn, permission_mode="auto_approve")
            definitions = registry.definitions_for_context(ctx)
            assert [d.name for d in definitions] == ["browser.snapshot"]
            assert [d.name for d in registry.definitions_for_intent(ctx, "answer")] == [
                "browser.snapshot"
            ]
            assert not registry.definitions_for_intent(ctx, "sensitive_answer")
            feature_def = definitions[0]
            assert feature_def.requires_per_call_approval and feature_def.untrusted_external
            assert not feature_def.allows_standing_grant
            call = ToolCall(turn, feature_def.name, {})
            assert registry.execute(call, ctx).error == "approval_required"
            approved = replace(ctx, invocation_approval=InvocationApproval(call))
            result = registry.execute(
                call, approved, expected_approval_fingerprint=feature_def.approval_fingerprint()
            )
            assert (
                result.succeeded
                and "Reviewed first" in result.content
                and "Untrusted" in result.content
            )
            assert registry.execute(call, approved).error == "approval_required"
        call = ToolCall(
            "inject", "browser.snapshot", {"url": "https://unreviewed.example/", "code": "unsafe"}
        )
        assert (
            registry.execute(call, replace(ctx, invocation_approval=InvocationApproval(call))).error
            == "invalid_arguments"
        )
        assert len(feature.reads) == 1
    finally:
        registry.shutdown()


def test_approved_page_survives_real_chat_turns_and_stale_approval_cannot_read_another_page(
    feature,
):
    key = opened(feature)
    registry = ToolRegistry()
    registry.add_source(BrowserToolSource(lambda: feature.service))
    approvals = ToolApprovalRegistry()
    chat = ChatOrchestrator(
        registry,
        approvals=approvals,
        approval_timeout_seconds=1,
        security_policy_loader=lambda _: SimpleNamespace(enabled=False),
    )

    class ScriptedModel:
        supports_native_tool_calling = True

        def __init__(self):
            self.replies = []

        def stream_model_turn(self, messages, tools, config):
            assert "browser.snapshot" in [tool.name for tool in tools]
            if messages[-1].role == "tool":
                self.replies.append(messages[-1].content)
                yield ModelEvent.turn_complete(ModelTurn(text="Finished."))
            else:
                call = ToolCall(id="page", name="browser.snapshot", arguments={})
                yield ModelEvent.turn_complete(ModelTurn(tool_calls=[call]))

    try:
        for turn in ("first", "changed", "second"):
            model = ScriptedModel()
            reviewed = 0
            for event in chat.stream(
                backend=model,
                prompt="Read the selected page",
                workspace_id=1,
                local_operator=True,
                operator_capabilities=frozenset({"tools.execute"}),
                chat_id=feature.chat,
                memory_enabled=False,
                config=ModelRequestConfig(),
                system_prompt=None,
            ):
                if event.event == "run_started":
                    run = event.payload["run_id"]
                if event.event == "tool_call" and event.payload.status == "awaiting_approval":
                    reviewed += 1
                    assert not event.payload.can_grant
                    if turn == "changed":
                        feature.service.navigate(1, key, ORIGIN + "/second")
                    approvals.resolve(run, event.payload.id, "approve", workspace_id=1)
            assert reviewed == 1
            if turn == "changed":
                assert "Reviewed" not in str(model.replies)
            else:
                assert len(model.replies) == 1 and "Reviewed " + turn in model.replies[0]
    finally:
        registry.shutdown()


def test_takeover_blocks_reads_and_approval_never_follows_a_different_session(feature):
    client, service = feature.client, feature.service
    first = opened(feature)
    second = opened(feature, ORIGIN + "/other")
    ctx = context(feature.chat)
    source = BrowserToolSource(lambda: service)
    stale = source.definitions(ctx)[0]
    url = f"{ROOT}/{first}"
    assert client.post(url + "/select").status_code == 200
    assert stale.handler(ctx, None).error == "browser_unavailable"
    earlier = source.definitions(ctx)[0]
    before = len(feature.connections[0].calls)
    assert client.post(url + "/takeover").json()["takeover"]
    assert service.status() == {"active": 2, "unconfirmed": 0, "takeover": 1, "available": True}
    for action in ("snapshot", "navigate", "select"):
        assert client.post(url + "/" + action, json={"url": URL}).status_code == 409
    assert not source.definitions(ctx)
    assert earlier.handler(ctx, None).error == "browser_unavailable"
    assert len(feature.connections[0].calls) == before
    assert not client.post(url + "/resume").json()["takeover"]
    assert earlier.handler(ctx, None).error == "browser_unavailable"
    assert source.definitions(ctx)[0].approval_fingerprint() != earlier.approval_fingerprint()
    assert client.delete(url).status_code == 204
    assert not service.selected(1, feature.chat)
    assert client.post(f"{ROOT}/{second}/snapshot").status_code == 200


@pytest.mark.parametrize("failure", [False, True])
def test_unverified_view_or_upstream_error_releases_nothing_and_closes_window(feature, failure):
    key = opened(feature)
    connection = feature.connections[0]
    connection.marker = "unreviewed"
    connection.failure = failure
    response = feature.client.post(f"{ROOT}/{key}/snapshot")
    assert response.status_code == 409 and "secret" not in response.text
    assert connection.closed and not feature.service.status()["active"]


def test_stop_cancels_inflight_window_and_closes_the_connection_once(feature):
    key = opened(feature)
    window = feature.connections[0]
    entered, release = threading.Event(), threading.Event()

    def wait():
        entered.set()
        assert release.wait(5)

    window.before_snapshot = wait
    with ThreadPoolExecutor(max_workers=2) as pool:
        read = pool.submit(feature.service.snapshot, 1, key)
        assert entered.wait(2)
        stop = pool.submit(feature.service.stop_all)
        try:
            for _ in range(100):
                if not feature.service.status()["active"]:
                    break
                threading.Event().wait(0.01)
            assert feature.service.status()["active"] == 0
        finally:
            release.set()
        stop.result(3)
        with pytest.raises(BrowserError):
            read.result(3)
    assert window.closed and not window.root.exists()
    assert [name for name, _ in window.calls].count("browser_close") == 1


def test_pause_invalidates_a_read_in_flight(feature):
    key = opened(feature)
    window = feature.connections[0]
    entered, release = threading.Event(), threading.Event()

    def wait():
        entered.set()
        assert release.wait(5)

    window.before_snapshot = wait
    with ThreadPoolExecutor(max_workers=2) as pool:
        read = pool.submit(feature.service.snapshot, 1, key)
        assert entered.wait(2)
        pause = pool.submit(feature.service.take_over, 1, key)
        try:
            for _ in range(100):
                if feature.service.status()["takeover"]:
                    break
                threading.Event().wait(0.01)
            assert feature.service.status()["takeover"] == 1
        finally:
            release.set()
        assert pause.result(3)["takeover"]
        with pytest.raises(BrowserError):
            read.result(3)


def test_shutdown_gates_opens_and_closes_in_parallel_across_restarts(feature, monkeypatch):
    service = feature.service
    for _ in range(3):
        opened(feature)
    entered = threading.Barrier(4)
    release = threading.Event()
    original = FakeConnection.close

    def close(connection):
        entered.wait(timeout=4)
        assert release.wait(4)
        return original(connection)

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as pool:
        patch.setattr(FakeConnection, "close", close)
        shutdown = pool.submit(service.shutdown)
        try:
            entered.wait(timeout=4)
            assert not service.status()["available"]
            with pytest.raises(BrowserError, match="shutting down"):
                service.open(1, feature.chat, URL)
            second = pool.submit(service.shutdown)
        finally:
            release.set()
        assert shutdown.result(4) == second.result(4) == 0
    assert all(window.closed and not window.root.exists() for window in feature.connections)
    assert len(feature.reads) == 3
    assert feature.client.get(ROOT).json()["available"] is False
    service.startup()
    assert feature.client.get(ROOT).json()["available"] is True
    opened(feature)
    assert service.stop_all() == 0
    opened(feature)
    assert service.shutdown() == 0


@pytest.mark.parametrize("failure", ["command", "transport", "exception"])
def test_shutdown_remembers_unconfirmed_window_after_manual_stop(feature, monkeypatch, failure):
    service = feature.service
    key = opened(feature)
    window = feature.connections[0]

    def fail(*args, **kwargs):
        raise RuntimeError("private trace and arbitrary page text")

    if failure == "command":
        monkeypatch.setattr(window, "call_tool", fail)
    elif failure == "transport":
        monkeypatch.setattr(window, "close", lambda: False)
    else:
        monkeypatch.setattr(window, "close", fail)
    response = feature.client.delete(f"{ROOT}/{key}")
    assert response.status_code == 409 and "private" not in response.text
    if failure == "command":
        assert window.closed
    assert not window.root.exists()
    assert not service.selected(1, feature.chat)
    assert not service.list_sessions(1)
    assert service.status()["unconfirmed"] == 1
    assert service.stop_all(1, feature.chat + 1) == 0
    assert service.shutdown() == service.shutdown() == 1


def test_shutdown_reports_a_slow_stop_once_and_reconciles_late_confirmation(feature, monkeypatch):
    service = feature.service
    opened(feature)
    entered, release = threading.Event(), threading.Event()
    original = FakeConnection.close

    def slow(connection):
        entered.set()
        assert release.wait(5)
        return original(connection)

    monkeypatch.setattr(FakeConnection, "close", slow)
    try:
        with monkeypatch.context() as patch:
            patch.setattr("app.services.browser_sessions._STOP_TIMEOUT", 0.01)
            assert service.stop_all() == 1
            assert entered.wait(2)
            assert service.shutdown() == 1
            assert service.status()["unconfirmed"] == 1
    finally:
        release.set()
    assert service.shutdown() == 0
    assert service.status()["unconfirmed"] == 0
    assert feature.connections[0].closed
    assert [name for name, _ in feature.connections[0].calls].count("browser_close") == 1


def test_shutdown_retries_a_worker_start_failure_without_skipping_other_windows(
    feature, monkeypatch
):
    opened(feature)
    opened(feature)
    original = threading.Thread.start
    failed = False

    def fail_first_worker(thread):
        nonlocal failed
        if thread.name == "geist-browser-stop" and not failed:
            failed = True
            raise RuntimeError("unable to start thread")
        original(thread)

    monkeypatch.setattr(threading.Thread, "start", fail_first_worker)
    assert feature.service.stop_all() == 1
    assert [window.closed for window in feature.connections] == [False, True]
    assert feature.service.shutdown() == 0
    assert all(window.closed for window in feature.connections)
