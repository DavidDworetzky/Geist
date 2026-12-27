"""Operator opt-in. Run only with a trusted, preinstalled MCP server and Chromium."""

import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.models.database.chat_session import update_chat_history
from app.services.browser_runtime import trusted_runtime
from app.services.browser_sessions import BrowserSessions


@pytest.mark.skipif(
    os.getenv("GEIST_TEST_PLAYWRIGHT_MCP") != "1",
    reason="Real, isolated Chromium requires explicit local opt-in",
)
def test_reader_with_installed_playwright(workspace_client, monkeypatch):
    client = workspace_client
    paths = []

    class Website(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler entry point
            paths.append(self.path)
            label = "Cobalt orchard" if self.path == "/one" else "Amber grove"
            page = (
                f"<main>{label}</main><img src='/beacon'>" "<script>fetch('/unapproved')</script>"
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

        def log_message(self, *args):
            pass

    assert trusted_runtime() is not None
    root = "/api/v1/browser-sessions"
    chat_id = update_chat_history(
        "Synthetic", "Synthetic", user_id=1, memory_enabled=False
    ).chat_session_id
    key = client.post("/api/v1/profiles/", json={"name": "Second"}).json()["key"]
    other = {"X-Geist-Profile": key}
    with ThreadingHTTPServer(("127.0.0.1", 0), Website) as site:
        origin = f"http://127.0.0.1:{site.server_port}"
        thread = threading.Thread(target=site.serve_forever, daemon=True)
        thread.start()
        service = BrowserSessions.for_fixture(origin, headless=True)
        independent = BrowserSessions.for_fixture(origin, headless=True)
        desktop = "/api/v1/activity/notifications/device"
        monkeypatch.setattr(client.app.state, "browser_sessions", service)
        try:
            assert client.get(root).json()["available"]
            response = client.post(root, json={"url": origin + "/one", "chat_id": chat_id})
            assert response.status_code == 201, response.text
            reader = root + "/" + response.json()["id"]
            assert service.status()["active"] == 1
            for _ in range(2):
                view = client.post(reader + "/snapshot").json()
                assert view["untrusted"] and "Cobalt orchard" in view["text"]
            assert not client.get(root, headers=other).json()["sessions"]
            assert client.post(reader + "/snapshot", headers=other).status_code == 404
            assert client.delete(reader, headers=other).status_code == 404
            assert client.post(reader + "/takeover").json()["takeover"]
            tray = client.get(desktop + "/scheduler/health").json()["work"]
            assert tray["browsers"] == {
                "available": True,
                "active": 1,
                "unconfirmed": 0,
                "takeover": 1,
            }
            assert client.post(reader + "/snapshot").status_code == 409
            assert not client.post(reader + "/resume").json()["takeover"]
            assert client.post(reader + "/navigate", json={"url": origin + "/two"}).is_success
            assert "Amber grove" in client.post(reader + "/snapshot").json()["text"]
            other_window = independent.open(1, chat_id, origin + "/separate")
            stopped = client.post(desktop + "/control", json={"action": "stop_browsers"})
            assert stopped.json()["work"]["browsers"]["active"] == 0
            assert service.status()["active"] == 0
            assert client.post(reader + "/snapshot").status_code == 404
            assert "Amber grove" in independent.snapshot(1, other_window["id"])["text"]
            assert paths == ["/one", "/two", "/separate"]
        finally:
            service.shutdown()
            independent.shutdown()
            site.shutdown()
            thread.join(timeout=5)
