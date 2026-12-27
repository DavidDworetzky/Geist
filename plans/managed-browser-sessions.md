# Managed browser sessions

Use a dedicated Chromium or Chrome for Testing executable. The desktop host and Geist check the resolved binary name before starting a reader. A system Edge installation could not start in the isolated test environment and is excluded. To qualify a trusted installation, point the three host paths below at local binaries and set `GEIST_TEST_PLAYWRIGHT_MCP=1` for `python -m pytest -q tests/api/test_browser_live.py`. The test serves synthetic HTML on a temporary loopback port and verifies that stopping managed windows leaves an independent reader open.

## Boundary

Expose a local reader from the existing Playwright catalogue entry. Bind every session to the authenticated profile and an explicitly selected saved chat. Keep a separate ephemeral Playwright MCP connection and Chromium window for each session. The desktop host supplies the three absolute runtime paths. Never install packages, attach to a user browser, accept launch options from a client, or persist a session into a chat.

## Navigation and control

1. Validate the locally installed Microsoft Playwright CLI. Accept only the client lock’s `playwright-core` 1.61.1 at `node_modules/playwright-core/lib/entry/mcp.js` or standalone `@playwright/mcp` 0.0.88 at `node_modules/@playwright/mcp/cli.js`. Verify package identity and exact version at the package root. The host supplies `GEIST_PLAYWRIGHT_MCP_CLI`, `GEIST_PLAYWRIGHT_NODE` and `GEIST_PLAYWRIGHT_EXECUTABLE`. Launch over stdio with an isolated profile, a private temporary directory and a narrow environment. Only the managed process receives close commands.
2. The local operator enters a public HTTPS URL. Use the existing public-page reader for pinned DNS, TLS, bounded responses and redirect validation. Keep every subsequent URL on that origin. Deny local-only chats, local-only profiles, URL credentials and private networks. A programmatically injected test policy accepts one literal loopback origin.
3. Render escaped visible text at the approved URL in an offline reader context. Block scripts, subresources, popups, downloads and direct network requests. Verify the current view through a Playwright accessibility snapshot before releasing any text. Never return raw MCP output, filesystem paths or server errors.
4. The operator can select a session, open another page on that site, inspect the snapshot, take control, explicitly resume or stop. Invalidate existing approvals on every selection, navigation and takeover change. While paused, allow only resume or stop. A failed identity check closes the affected session.
5. Offer only browser.snapshot in the selected chat. Require a fresh single-call approval for every read. Treat page text as untrusted and keep browser commands, scripts and navigation out of tool arguments. Close owned resources on stop, chat deletion and shutdown.

## Shutdown

Stopping a session revokes access before waiting for any page operation. Stop all leaves the service open for new sessions. Shutdown blocks new sessions until the next application startup. Owned windows close concurrently with one seven-second wait limit. A stop requires both a successful browser close request and confirmed MCP process exit. The registry keeps failed or still-pending stops within its eight-window capacity and reports their count to the desktop on shutdown, including earlier manual stops. Late confirmations remove the corresponding pending entries. Completed stop records retain no page or browser data.

## Verification

Use synthetic MCP connections and isolated profiles to test same-origin navigation, visibility across turns, changed or stale approvals, privacy, blocked redirects, takeover, interruptions and resource cleanup. Exercise the fixed page route with a simulated Playwright page and the controls with mocked client responses. The host integration test can inject a loopback fixture and the pinned runtime before app creation.
