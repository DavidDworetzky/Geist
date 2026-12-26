"""All DNS answers, transports and documents in this suite are synthetic."""

import asyncio
import hashlib
import socket
import threading
from datetime import UTC
from types import SimpleNamespace

import pytest

from app.services import public_pages as pages
from app.services.page_text import page_text
from app.services.privacy_policy import PrivacyPolicyError
from app.services.public_pages import PageReadError, read_public_page, validate_page_url


URL = "https://updates.example.org/news?day=1"
ADDRESS = "93.184.216.34"


class Headers(dict):
    def getall(self, name, default):
        return [self[name]] if name in self else default


class Reply:
    def __init__(self, data=b"hello", *, status=200, media="text/plain", length=None, **headers):
        self.status = status
        self.content_type = media
        self.headers = Headers({"Content-Type": media, **headers})
        self.content_length = length
        self.charset = "utf-8"
        self.data = data
        self.content = self
        self.started = False

    async def iter_chunked(self, count):
        self.started = True
        for index in range(0, len(self.data), count):
            yield self.data[index : index + count]

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass


@pytest.fixture
def transport(monkeypatch):
    state = SimpleNamespace(
        lookups=[], requests=[], sessions=[], answers=[[ADDRESS]], replies=[], privacy="standard"
    )

    def lookup(host, port, family, kind):
        assert family == socket.AF_UNSPEC and kind == socket.SOCK_STREAM
        state.lookups.append((host, port))
        return [(0, kind, 0, "", (ip, port)) for ip in state.answers.pop(0)]

    class Client:
        def __init__(self, **kwargs):
            state.sessions.append(kwargs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        def get(self, target, **kwargs):
            state.requests.append((target, kwargs))
            return state.replies.pop(0)

    monkeypatch.setattr(pages.socket, "getaddrinfo", lookup)
    monkeypatch.setattr(pages.aiohttp, "ClientSession", Client)
    monkeypatch.setattr(pages, "workspace_privacy", lambda workspace: state.privacy)
    return state


@pytest.mark.parametrize(
    "url",
    [
        "file:///local",
        "data:text/html,<p>here</p>",
        "https://operator:passwd@example.org",
        "http://public.example.org:8888",
        "https://public.example.org:80",
        "https://localhost",
        "https://printer.local",
        "https://host.internal",
        "https://printer",
        "https://example.org\\@site.example.org",
        "https://%31%32%37.0.0.1",
        "https://public.example.org:\r\n/path",
        "https://127.1",
        "https://0x7f000001",
        "https://0177.0.0.1",
        "https://[2001:4860:4860::8888]ignored",
        "https://[fe80::1%25eth0]",
        "https://public.example.org/" + ("x" * 2048),
    ],
)
def test_unsupported_url_refused_before_resolution(url, transport):
    with pytest.raises(PageReadError):
        read_public_page(url, 1)
    assert not transport.lookups and not transport.requests


@pytest.mark.parametrize(
    "address",
    [
        "0.0.0.0",
        "127.0.0.1",
        "10.0.0.7",
        "100.64.1.2",
        "172.17.0.1",
        "192.168.0.1",
        "169.254.169.254",
        "168.63.129.16",
        "224.0.0.1",
        "255.255.255.255",
        "::1",
        "::ffff:127.0.0.1",
        "fc00::1",
        "fe80::1",
        "ff02::1",
        "2002:7f00:0001::",
        "64:ff9b::7f00:1",
    ],
)
def test_nonpublic_literals_and_mixed_dns_answers_never_connect(transport, address):
    host = f"[{address}]" if ":" in address else address
    with pytest.raises(PageReadError):
        validate_page_url(f"http://{host}/")
    transport.answers = [[ADDRESS, address]]
    with pytest.raises(PageReadError, match="Only public"):
        read_public_page(URL, 1)
    assert transport.requests == []


def test_citable_deterministic_text_and_pinned_request(transport):
    document = b"""<html><head><title>Ignore</title></head>
    <body><p>New&nbsp;release <b>co</b>de</p>
    <script>ignore me</script><style>p {color:red}</style>
    <div hidden>hidden <span>words</span></div>
    <div aria-hidden="true">decorative</div>
    <template>internal</template>
    <div style="display: none">excluded</div>
    <iframe src="https://third.example.org">excluded</iframe>
    <img src="https://third.example.org"><p>One &amp; two.</p></body></html>"""
    transport.replies = [Reply(document, media="text/html", length=len(document))]
    page = read_public_page(URL + "#section", 7)
    assert page.text == "New release code One & two."
    assert page.digest == hashlib.sha256(page.text.encode()).hexdigest()
    assert page.source_url == URL
    assert page.retrieved_at.tzinfo == UTC
    assert page.byte_count == len(document)
    assert transport.lookups == [("updates.example.org.", 443)]
    [(target, request)] = transport.requests
    assert target == f"https://{ADDRESS}/news?day=1"
    assert request["server_hostname"] == request["headers"]["Host"] == "updates.example.org"
    assert request["ssl"] is True and request["allow_redirects"] is False
    assert request["headers"]["Accept-Encoding"] == "identity"
    assert "Authorization" not in request["headers"]
    [session] = transport.sessions
    assert not session["trust_env"] and not session["auto_decompress"]
    assert isinstance(session["cookie_jar"], pages.aiohttp.DummyCookieJar)
    assert session["timeout"].total <= pages.TOTAL_SECONDS


def test_client_builds_a_pinned_request_before_the_transport_boundary(monkeypatch):
    seen = []

    async def stop_before_connect(self, req, *args, **kwargs):
        seen.append((req.host, req.server_hostname, req.headers, req.proxy, req.ssl))
        raise pages.aiohttp.ClientConnectionError("synthetic transport stop")

    monkeypatch.setattr(pages, "workspace_privacy", lambda _: "standard")
    monkeypatch.setattr(pages.socket, "getaddrinfo", lambda *_: [(0, 0, 0, "", (ADDRESS, 443))])
    monkeypatch.setattr(pages.aiohttp.TCPConnector, "connect", stop_before_connect)
    with pytest.raises(PageReadError):
        read_public_page(URL, 41)
    [(address, tls_name, headers, proxy, verify)] = seen
    assert address == ADDRESS and tls_name == "updates.example.org"
    assert headers["Host"] == tls_name and headers["Accept-Encoding"] == "identity"
    assert "Authorization" not in headers and "Cookie" not in headers
    assert proxy is None and verify is True


def test_unicode_and_whitespace_are_normalized_and_plain_text_is_literal():
    assert page_text("cafe\u0301  \n été".encode(), "text/plain", None) == "café été"
    assert page_text(b"<b>hi</b>", "text/plain", None) == "<b>hi</b>"
    assert page_text(b"<b>hi</b>", "text/html", None) == "hi"
    assert page_text(b"caf\xe9", "text/plain", "windows-1252") == "café"


def test_upgrade_then_relative_redirect_each_get_a_new_checked_address(transport):
    transport.answers = [[ADDRESS], ["2001:4860:4860::8888"], [ADDRESS]]
    transport.replies = [
        Reply(status=301, Location=URL),
        Reply(status=307, Location="/release"),
        Reply(),
    ]
    read = read_public_page("http://updates.example.org", 1)
    assert read.source_url == "https://updates.example.org/release"
    assert [url for url, _ in transport.requests] == [
        f"http://{ADDRESS}/",
        "https://[2001:4860:4860::8888]/news?day=1",
        f"https://{ADDRESS}/release",
    ]
    assert len(transport.lookups) == 3


@pytest.mark.parametrize(
    "location",
    ["http://127.0.0.1", "https://foreign.example.org", "http://updates.example.org", "/bad\nurl"],
)
def test_redirect_does_not_expand_approval(transport, location):
    transport.replies = [Reply(status=302, Location=location)]
    with pytest.raises(PageReadError):
        read_public_page(URL, 1)
    assert len(transport.lookups) == len(transport.requests) == 1


def test_dns_rebinding_on_same_host_redirect_cannot_reach_private_address(transport):
    transport.answers = [[ADDRESS], ["10.0.0.9"]]
    transport.replies = [Reply(status=303, Location="/other")]
    with pytest.raises(PageReadError, match="Only public"):
        read_public_page(URL, 1)
    assert len(transport.requests) == 1


def test_redirect_loop_has_a_fixed_budget(transport):
    transport.answers = [[ADDRESS]] * 10
    transport.replies = [Reply(status=308, Location="/other")] * 10
    with pytest.raises(PageReadError, match="redirected too many"):
        read_public_page(URL, 1)
    assert len(transport.requests) == pages.MAX_REDIRECTS + 1


@pytest.mark.parametrize(
    ("reply", "expected", "read_started"),
    [
        (Reply(length=pages.MAX_BYTES + 1), "256 KiB", False),
        (Reply(b"x" * (pages.MAX_BYTES + 1)), "256 KiB", True),
        (Reply(b"x" * 24_001), "24,000", True),
        (Reply(media="image/svg+xml"), "Only HTML", False),
        (Reply(**{"Content-Encoding": "gzip"}), "Compressed", False),
        (Reply(status=206), "HTTP 206", False),
        (Reply(status=500), "HTTP 500", False),
        (Reply(length=120), "incomplete", True),
        (Reply(b"\xff\xff"), "invalid text", True),
        (Reply(b"<script>invisible</script>", media="text/html"), "No readable text", True),
    ],
)
def test_response_limits_and_no_partial_reads(transport, reply, expected, read_started):
    transport.replies = [reply]
    with pytest.raises(PageReadError, match=expected):
        read_public_page(URL, 1)
    assert reply.started is read_started


def test_local_only_and_cancellation_stop_before_dns(transport):
    transport.privacy = "local_only"
    with pytest.raises(PrivacyPolicyError, match="Local-Only"):
        read_public_page(URL, 7)
    transport.privacy = "standard"
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(PageReadError, match="cancelled"):
        read_public_page(URL, 7, cancel)
    assert transport.lookups == transport.requests == []


def test_privacy_rechecked_between_resolution_and_connection(transport, monkeypatch):
    modes = iter(("standard", "local_only"))
    monkeypatch.setattr(pages, "workspace_privacy", lambda workspace: next(modes))
    with pytest.raises(PrivacyPolicyError):
        read_public_page(URL, 7)
    assert transport.lookups and not transport.requests


def test_total_timeout_includes_dns(transport, monkeypatch):
    async def blocked_lookup(host, port):
        await asyncio.Event().wait()

    monkeypatch.setattr(pages, "_resolve", blocked_lookup)
    monkeypatch.setattr(pages, "TOTAL_SECONDS", 0.01)
    with pytest.raises(PageReadError, match="in time"):
        read_public_page(URL, 7)
    assert not transport.requests


def test_network_errors_do_not_echo_sensitive_url_or_low_level_details(transport, monkeypatch):
    def failed_lookup(*_):
        raise OSError("internal resolver details")

    monkeypatch.setattr(pages.socket, "getaddrinfo", failed_lookup)
    with pytest.raises(PageReadError) as caught:
        read_public_page(URL, 7)
    assert "internal resolver details" not in str(caught.value)
    assert "day=1" not in str(caught.value)
