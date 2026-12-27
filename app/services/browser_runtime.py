"""One isolated, offline Playwright MCP process for a managed reader window."""

from __future__ import annotations

import html
import json
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from app.services.browser_reader import BrowserError, Document
from app.services.mcp_client import McpConnection, McpServerConfig


MCP_VERSION = "0.0.88"
CORE_VERSION = "1.61.1"
_REQUIRED_TOOLS = {"browser_navigate", "browser_snapshot", "browser_close"}


@dataclass(frozen=True)
class BrowserRuntime:
    node: Path
    cli: Path
    executable: Path
    package: str
    version: str


def _binary(name: str) -> Path:
    raw = Path(os.environ[name])
    if not raw.is_absolute() or raw.drive.startswith("\\"):
        raise ValueError
    path = raw.resolve(strict=True)
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError
    if os.name == "nt" and path.suffix.lower() != ".exe":
        raise ValueError
    return path


def trusted_runtime() -> BrowserRuntime | None:
    try:
        node = _binary("GEIST_PLAYWRIGHT_NODE")
        if node.name.lower() not in {"node", "node.exe", "nodejs"}:
            return None
        executable = _binary("GEIST_PLAYWRIGHT_EXECUTABLE")
        if executable.name.lower() not in {
            "chromium",
            "chromium.exe",
            "chromium-browser",
            "chrome",
            "chrome.exe",
            "google chrome for testing",
            "chrome-headless-shell",
            "chrome-headless-shell.exe",
        }:
            return None
        raw = Path(os.environ["GEIST_PLAYWRIGHT_MCP_CLI"])
        if not raw.is_absolute() or raw.drive.startswith("\\"):
            return None
        cli = raw.resolve(strict=True)
        if not cli.is_file():
            return None
        standalone = ("node_modules", "@playwright", "mcp", "cli.js")
        core = ("node_modules", "playwright-core", "lib", "entry", "mcp.js")
        if raw.parts[-4:] == cli.parts[-4:] == standalone:
            name, version, root = "@playwright/mcp", MCP_VERSION, cli.parent
        elif raw.parts[-5:] == cli.parts[-5:] == core:
            name, version, root = "playwright-core", CORE_VERSION, cli.parents[2]
        else:
            return None
        manifest = root / "package.json"
        if manifest.is_symlink() or manifest.stat().st_size > 65536:
            return None
        package = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(package, dict) or package.get("name") != name:
            return None
        if package.get("version") != version:
            return None
        return BrowserRuntime(node, cli, executable, name, version)
    except (KeyError, OSError, RuntimeError, ValueError):
        return None


# The MCP host loads the default export. Plain CommonJS works on Node 20
# and newer without a TypeScript loader or module flags.
# Executed in the trusted MCP host, never sourced from page text or the guest.
# The browser is offline even if route registration or a later check fails.
_INIT_PAGE = r"""
const { readFileSync } = require('node:fs');

module.exports = async ({ page }) => {
  const context = page.context();
  await context.setOffline(true);
  await context.route('**/*', route => route.abort('blockedbyclient'));
  await page.route('**/*', async route => {
    const request = route.request();
    let view;
    try {
      view = JSON.parse(readFileSync(__DOCUMENT_PATH__, 'utf8'));
      if (request.method() !== 'GET' || !request.isNavigationRequest() ||
          request.resourceType() !== 'document' || request.frame() !== page.mainFrame() ||
          request.redirectedFrom() || new URL(request.url()).href !== new URL(view.url).href)
        return route.abort('blockedbyclient');
    } catch {
      return route.abort('blockedbyclient');
    }
    return route.fulfill({
      status: 200,
      contentType: 'text/html; charset=utf-8',
      body: view.body,
      headers: {
        'Cache-Control': 'no-store',
        'Referrer-Policy': 'no-referrer',
        'X-Content-Type-Options': 'nosniff',
        'Content-Security-Policy': "sandbox; default-src 'none'; style-src 'unsafe-inline'; form-action 'none'; base-uri 'none'"
      }
    });
  });
  page.on('popup', popup => popup.close());
  page.on('download', download => download.cancel());
};
module.exports.default = module.exports;
"""


def _configuration(
    runtime: BrowserRuntime, root: Path, origin: str, headless: bool
) -> McpServerConfig:
    init = root / "reader.cjs"
    init.write_text(
        _INIT_PAGE.replace("__DOCUMENT_PATH__", json.dumps(str(root / "view.json"))),
        encoding="utf-8",
    )
    config = {
        "browser": {
            "browserName": "chromium",
            "isolated": True,
            "launchOptions": {
                "executablePath": str(runtime.executable),
                "headless": headless,
                "chromiumSandbox": True,
                "args": [
                    "--disable-background-networking",
                    "--disable-quic",
                    "--disable-extensions",
                    "--host-resolver-rules=MAP * ~NOTFOUND",
                ],
            },
            "contextOptions": {
                "acceptDownloads": False,
                "javaScriptEnabled": False,
                "serviceWorkers": "block",
                "offline": True,
            },
            "initPage": [str(init)],
        },
        "network": {"allowedOrigins": [origin]},
        "saveSession": False,
        "allowUnrestrictedFileAccess": False,
        "outputDir": str(root),
    }
    filename = root / "config.json"
    filename.write_text(json.dumps(config), encoding="utf-8")
    # McpConnection already limits inherited variables. Also isolate profile,
    # package and temporary storage and keep host search paths out of Node.
    environment = dict.fromkeys(
        (
            "HOME",
            "USERPROFILE",
            "LOCALAPPDATA",
            "APPDATA",
            "TMPDIR",
            "TEMP",
            "TMP",
            "XDG_CACHE_HOME",
            "XDG_CONFIG_HOME",
        ),
        str(root),
    )
    environment["PATH"] = os.pathsep.join(
        (str(runtime.node.parent), str(runtime.executable.parent), os.defpath)
    )
    environment["PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD"] = "1"
    if os.name == "posix" and not headless:
        display = os.environ.get("DISPLAY", "")
        if re.fullmatch(r":\d+(?:\.\d+)?", display):
            environment["DISPLAY"] = display
        for key in ("XDG_RUNTIME_DIR", "WAYLAND_DISPLAY", "XAUTHORITY"):
            if os.environ.get(key):
                environment[key] = os.environ[key]
    return McpServerConfig(
        server_id=-1,
        name="managed-playwright",
        transport="stdio",
        command=str(runtime.node),
        args=(
            str(runtime.cli),
            "--config",
            str(filename),
            "--isolated",
            "--sandbox",
            "--block-service-workers",
            "--image-responses",
            "omit",
        ),
        working_directory=str(root),
        env=environment,
        timeout_seconds=20,
    )


def _reader_html(document: Document, marker: str) -> str:
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Geist reader</title><style>"
        "body{font:18px/1.65 system-ui;max-width:70ch;margin:auto;padding:2rem;overflow-wrap:anywhere}"
        "h1{font-size:1.2rem}small{opacity:.75}p{white-space:pre-wrap}"
        "@media(prefers-color-scheme:dark){body{color:#eee;background:#16171a}}"
        "</style><body>"
        f'<main aria-label="{marker}"><h1>{html.escape(document.origin)}</h1>'
        "<small>Geist reader · Isolated snapshot · Return to Geist to change pages</small>"
        f"<p>{html.escape(document.text)}</p></main></body></html>"
    )


class ManagedWindow:
    def __init__(self, runtime: BrowserRuntime, origin: str, *, headless: bool = False):
        self._directory = tempfile.TemporaryDirectory(
            prefix="geist-reader-", ignore_cleanup_errors=True
        )
        self._root = Path(self._directory.name)
        self._connection: McpConnection | None = None
        self._marker: str | None = None
        try:
            config = _configuration(runtime, self._root, origin, headless)
            self._connection = McpConnection(config)
            tools = self._connection.list_tools()
            if not _REQUIRED_TOOLS.issubset({tool.get("name") for tool in tools}):
                raise BrowserError("The installed browser server lacks required controls.")
        except Exception:
            self.close()
            raise BrowserError("The managed Playwright server could not start.") from None

    def navigate(self, document: Document, cancellation: threading.Event) -> None:
        if not self._connection or cancellation.is_set():
            raise BrowserError("The browser session is closed.")
        marker = f"geist-view-{uuid4().hex}"
        view = self._root / "view.json"
        try:
            view.write_text(
                json.dumps(
                    {
                        "url": document.url,
                        "body": _reader_html(document, marker),
                    }
                ),
                encoding="utf-8",
            )
            self._connection.call_tool(
                "browser_navigate", {"url": document.url}, cancellation=cancellation
            )
        except Exception:
            raise BrowserError("Could not display this page in the isolated browser.") from None
        finally:
            view.unlink(missing_ok=True)
        self._marker = marker
        self.verify(cancellation)

    def verify(self, cancellation: threading.Event) -> None:
        if not self._connection or not self._marker or cancellation.is_set():
            raise BrowserError("The browser session is closed.")
        try:
            snapshot = self._connection.call_tool("browser_snapshot", {}, cancellation=cancellation)
        except Exception:
            raise BrowserError("The isolated browser could not confirm the current page.") from None
        # Never relay arbitrary browser output. Only a live accessibility view
        # of this one reviewed, script-free document can release its text.
        if self._marker not in snapshot or cancellation.is_set():
            raise BrowserError("The page changed outside Geist. Open a new session.")

    def close(self) -> bool:
        client, self._connection = self._connection, None
        confirmed = True
        try:
            if client is not None:
                try:
                    client.call_tool("browser_close", {}, deadline=time.monotonic() + 2)
                except Exception:
                    confirmed = False
                finally:
                    transport_closed = client.close()
                confirmed = confirmed and transport_closed
            return confirmed
        finally:
            self._directory.cleanup()
