"""Bounded, operator-approved page reads. No browser, cookies or subresource loads."""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import re
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

import aiohttp

from app.models.database.database import SessionLocal
from app.models.database.user_settings import UserSettings
from app.services.page_text import page_text
from app.services.privacy_policy import PrivacyPolicyError, normalize_privacy_mode


MAX_URL_CHARS = 2_048
MAX_BYTES = 256 * 1_024
MAX_REDIRECTS = 3
TOTAL_SECONDS = 12
_REDIRECTS = {301, 302, 303, 307, 308}
_DNS = ThreadPoolExecutor(max_workers=4, thread_name_prefix="page-dns")
_READ_SLOTS = threading.BoundedSemaphore(4)
_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_INTERNAL_SUFFIXES = (".localhost", ".local", ".internal", ".lan", ".home", ".arpa", ".onion")
_PROTOCOL_PORTS = {"http": 80, "https": 443}
Address = ipaddress.IPv4Address | ipaddress.IPv6Address


class PageReadError(ValueError):
    """A safe message with no URL, response content or internal network details."""


@dataclass(frozen=True)
class PublicPage:
    source_url: str
    retrieved_at: datetime
    byte_count: int
    text: str
    digest: str


def _checked_address(ip: Address) -> Address:
    # Some nonpublic special-purpose ranges still report is_global on Python 3.11.
    if (
        not ip.is_global
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_unspecified
        or ip == ipaddress.ip_address("168.63.129.16")
        or ip in ipaddress.ip_network("192.0.0.0/24")
        or ip in ipaddress.ip_network("192.88.99.0/24")
    ):
        raise PageReadError("Only public internet addresses can be read.")
    if isinstance(ip, ipaddress.IPv6Address) and (
        ip.scope_id is not None
        or ip not in ipaddress.ip_network("2000::/3")
        or ip in ipaddress.ip_network("2001::/23")
        or ip in ipaddress.ip_network("2002::/16")
        or ip in ipaddress.ip_network("3fff::/20")
    ):
        raise PageReadError("Only public internet addresses can be read.")
    return ip


def _valid_url_characters(value: str) -> bool:
    return (
        0 < len(value) <= MAX_URL_CHARS
        and "\\" not in value
        and all(char.isprintable() and not char.isspace() for char in value)
    )


def validate_page_url(value: str) -> str:
    """Validate syntax and public literals without resolving any host on save."""
    if not _valid_url_characters(value):
        raise PageReadError("Enter a public page URL without spaces or control characters.")
    try:
        parts = urlsplit(value)
        host, port = parts.hostname, parts.port
    except ValueError:
        raise PageReadError("The page URL is invalid.") from None
    if (
        parts.scheme not in _PROTOCOL_PORTS
        or not host
        or not parts.netloc.isascii()
        or "%" in parts.netloc
        or "@" in parts.netloc
        or parts.netloc.endswith(":")
        or port not in (None, _PROTOCOL_PORTS[parts.scheme])
    ):
        raise PageReadError("Use HTTP or HTTPS on its standard port, without sign-in details.")
    authority = f"[{host}]" if ":" in host else host
    if parts.netloc.lower() != (f"{authority}:{port}" if port else authority):
        raise PageReadError("The page host is invalid.")
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        labels = host.split(".")
        if (
            len(host) > 253
            or len(labels) < 2
            or host.endswith(_INTERNAL_SUFFIXES)
            or not all(_LABEL.fullmatch(label) for label in labels)
            or not labels[-1][0].isalpha()
            or re.fullmatch(r"0x[0-9a-f]+", labels[-1])
        ):
            raise PageReadError("Enter a fully qualified public hostname.") from None
    else:
        _checked_address(literal)
        host = f"[{literal}]" if literal.version == 6 else str(literal)
    path = quote(parts.path or "/", safe="/:@!$&'()*+,;=-._~%")
    query = quote(parts.query, safe="/?:@!$&'()*+,;=-._~%")
    result = urlunsplit((parts.scheme, host, path, query, ""))
    if len(result) > MAX_URL_CHARS:
        raise PageReadError("The page URL is too long.")
    return result


def workspace_privacy(workspace_id: int) -> str:
    # An unavailable settings store must not silently enable network access.
    try:
        with SessionLocal() as session:
            mode = session.query(UserSettings.privacy_mode).filter_by(user_id=workspace_id).scalar()
        return normalize_privacy_mode(mode)
    except Exception:
        raise PageReadError("Cannot verify workspace privacy settings.") from None


def _check_access(workspace_id: int, cancellation: threading.Event | None) -> None:
    if cancellation is not None and cancellation.is_set():
        raise PageReadError("Page read cancelled.")
    if workspace_privacy(workspace_id) == "local_only":
        raise PrivacyPolicyError(
            "Local-Only privacy mode blocks public page reads.",
            code="local_only_blocks_cloud_tool",
        )


async def _resolve(host: str, port: int) -> Address:
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        # Resolve the absolute name once. A dedicated bounded executor keeps a
        # slow OS resolver from holding up asyncio.run's executor shutdown.
        loop = asyncio.get_running_loop()
        answers = await loop.run_in_executor(
            _DNS, socket.getaddrinfo, host + ".", port, socket.AF_UNSPEC, socket.SOCK_STREAM
        )
        if not answers:
            raise PageReadError("The page host could not be resolved.") from None
        addresses = [_checked_address(ipaddress.ip_address(row[4][0])) for row in answers]
        return min(addresses, key=lambda address: address.version)
    return _checked_address(literal)


def _redirect(url: str, location: str) -> str:
    if not _valid_url_characters(location):
        raise PageReadError("The page returned an invalid redirect.")
    target = validate_page_url(urljoin(url, location))
    old, new = urlsplit(url), urlsplit(target)
    if old.hostname != new.hostname:
        raise PageReadError("This redirect needs separate approval. Enter the destination URL.")
    if old.scheme == "https" and new.scheme != "https":
        raise PageReadError("An HTTPS page cannot redirect to HTTP.")
    return target


async def _read_body(response: aiohttp.ClientResponse) -> tuple[str, int]:
    if response.status != 200:
        raise PageReadError(f"The page returned HTTP {response.status}.")
    if len(response.headers.getall("Content-Type", [])) != 1 or response.content_type not in {
        "text/plain",
        "text/html",
        "application/xhtml+xml",
    }:
        raise PageReadError("Only HTML and plain text pages can be read.")
    if any(
        value.strip().lower() != "identity"
        for value in response.headers.getall("Content-Encoding", [])
    ):
        raise PageReadError("Compressed pages are not supported.")
    if (response.content_length or 0) > MAX_BYTES:
        raise PageReadError("Page exceeds the 256 KiB size limit.")
    data = bytearray()
    async for chunk in response.content.iter_chunked(16_384):
        if len(data) + len(chunk) > MAX_BYTES:
            raise PageReadError("Page exceeds the 256 KiB size limit.")
        data.extend(chunk)
    if response.content_length is not None and len(data) != response.content_length:
        raise PageReadError("The page download was incomplete.")
    try:
        return page_text(bytes(data), response.content_type, response.charset), len(data)
    except ValueError as error:
        raise PageReadError(str(error)) from None


async def _read(url: str, workspace_id: int, cancellation: threading.Event | None) -> PublicPage:
    async with asyncio.timeout(TOTAL_SECONDS):
        for hop in range(MAX_REDIRECTS + 1):
            _check_access(workspace_id, cancellation)
            parts = urlsplit(url)
            host = parts.hostname
            if not host:
                raise PageReadError("The page URL is invalid.")
            ip = await _resolve(host, _PROTOCOL_PORTS[parts.scheme])
            _check_access(workspace_id, cancellation)
            # Keep the approved authority for Host and certificate validation.
            # The transport gets only the checked address, never a DNS name.
            address = f"[{ip}]" if ip.version == 6 else str(ip)
            pinned = parts._replace(netloc=address).geturl()
            async with (
                aiohttp.ClientSession(
                    cookie_jar=aiohttp.DummyCookieJar(),
                    trust_env=False,
                    auto_decompress=False,
                    max_headers=64,
                    max_field_size=4_096,
                    max_line_size=4_096,
                    timeout=aiohttp.ClientTimeout(total=8, sock_connect=3, sock_read=4),
                ) as client,
                client.get(
                    pinned,
                    headers={
                        "Host": parts.netloc,
                        "Accept": "text/html, text/plain, application/xhtml+xml",
                        "Accept-Encoding": "identity",
                    },
                    server_hostname=host if parts.scheme == "https" else None,
                    ssl=True,
                    allow_redirects=False,
                ) as response,
            ):
                if response.status in _REDIRECTS:
                    if hop == MAX_REDIRECTS:
                        raise PageReadError("The page redirected too many times.")
                    url = _redirect(url, response.headers.get("Location", ""))
                    continue
                text, size = await _read_body(response)
                _check_access(workspace_id, cancellation)
                return PublicPage(
                    source_url=url,
                    retrieved_at=datetime.now(UTC),
                    byte_count=size,
                    text=text,
                    digest=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                )
    raise PageReadError("The page redirected too many times.")


def read_public_page(
    url: str, workspace_id: int, cancellation: threading.Event | None = None
) -> PublicPage:
    url = validate_page_url(url)
    if not _READ_SLOTS.acquire(blocking=False):
        raise PageReadError("Too many page requests. Try again shortly.")
    try:
        return asyncio.run(_read(url, workspace_id, cancellation))
    except (PageReadError, PrivacyPolicyError):
        raise
    except TimeoutError:
        raise PageReadError("The page did not respond in time.") from None
    except (aiohttp.ClientError, OSError, ValueError):
        raise PageReadError("The public page could not be read securely.") from None
    finally:
        _READ_SLOTS.release()
