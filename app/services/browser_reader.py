"""Fetch an approved document separately from the offline Playwright process."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass
from urllib.parse import urlsplit

import aiohttp

from app.services.privacy_policy import PrivacyPolicyError
from app.services.public_pages import (
    MAX_URL_CHARS,
    PageReadError,
    _read_body,
    read_public_page,
    validate_page_url,
)


class BrowserError(ValueError):
    """Operator-safe message without an upstream URL, response body or file path."""


@dataclass(frozen=True)
class Document:
    url: str
    text: str

    @property
    def origin(self) -> str:
        parts = urlsplit(self.url)
        return f"{parts.scheme}://{parts.netloc}"


def _fixture_url(value: str, origin: str) -> str:
    parts = urlsplit(value)
    if (
        not 0 < len(value) <= MAX_URL_CHARS
        or any(not char.isprintable() or char.isspace() for char in value)
        or "\\" in value
        or parts.scheme != "http"
        or parts.hostname not in {"127.0.0.1", "::1"}
        or parts.port is None
        or parts.port == 0
        or parts.username is not None
        or parts.password is not None
        or f"http://{parts.netloc}" != origin
    ):
        raise BrowserError("The fixture accepts only its configured loopback origin.")
    return parts._replace(path=parts.path or "/").geturl()


async def _read_fixture(url: str) -> str:
    # Fixture mode is injected by the host test harness. No redirects, DNS,
    # credentials, proxy environment or arbitrary network access.
    async with (
        aiohttp.ClientSession(
            cookie_jar=aiohttp.DummyCookieJar(),
            trust_env=False,
            auto_decompress=False,
            timeout=aiohttp.ClientTimeout(total=5),
        ) as client,
        client.get(url, allow_redirects=False, headers={"Accept-Encoding": "identity"}) as response,
    ):
        text, _ = await _read_body(response)
        return text


class NavigationPolicy:
    def __init__(self, fixture_origin: str | None = None):
        if fixture_origin is not None:
            _fixture_url(fixture_origin, fixture_origin)
        self._fixture = fixture_origin

    def check(self, url: str, origin: str | None = None) -> str:
        if "?" in url or "#" in url:
            raise BrowserError("Use a public page address without a query or fragment.")
        try:
            if self._fixture is not None:
                checked = _fixture_url(url, self._fixture)
            else:
                checked = validate_page_url(url)
                if not checked.startswith("https://"):
                    raise BrowserError("Use a public HTTPS address.")
        except BrowserError:
            raise
        except ValueError:
            raise BrowserError("Use a public HTTPS address without sign-in details.") from None
        if origin and Document(checked, "").origin != origin:
            raise BrowserError("Open a separate browser session for a different origin.")
        return checked

    def read(
        self, url: str, owner: int, cancellation: threading.Event, origin: str | None = None
    ) -> Document:
        approved = self.check(url, origin)
        if cancellation.is_set():
            raise BrowserError("The session was stopped.")
        try:
            if self._fixture is not None:
                document = Document(approved, asyncio.run(_read_fixture(approved)))
            else:
                page = read_public_page(approved, owner, cancellation)
                # The public reader revalidates every redirect and pins each
                # connection. Require an exact final origin as a second check.
                final = self.check(page.source_url, Document(approved, "").origin)
                document = Document(final, page.text)
        except (PageReadError, PrivacyPolicyError, aiohttp.ClientError, TimeoutError, OSError):
            raise BrowserError(
                "This page could not be read under the current network policy."
            ) from None
        if cancellation.is_set() or not document.text.strip():
            raise BrowserError("The page has no accessible text or the session stopped.")
        return document
