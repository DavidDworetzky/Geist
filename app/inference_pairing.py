"""Local approval and durable, individually revocable inference credentials."""

import hashlib
import ipaddress
import json
import logging
import os
import re
import socket
import tempfile
import threading
import time
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi import HTTPException, Request


logger = logging.getLogger(__name__)


def ensure_private_dir(directory: Path) -> None:
    """Create a directory and enforce owner-only permissions where supported."""
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with suppress(OSError):
        os.chmod(directory, 0o700)


def atomic_write(path: Path, data: bytes, *, mode: int = 0o600) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        except BaseException:
            output.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        with suppress(OSError):
            os.chmod(temporary, mode)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def ensure_identity(directory: Path):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    ensure_private_dir(directory)
    bundle = directory / "identity.pem"
    if not bundle.exists():
        key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "Geist inference")])
        now = datetime.now(UTC)
        cert = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .not_valid_before(now - timedelta(minutes=5))
            .not_valid_after(now + timedelta(days=1825))
            .add_extension(
                x509.SubjectAlternativeName([x509.DNSName("geist-inference.local")]), critical=False
            )
            .sign(key, hashes.SHA256())
        )
        atomic_write(
            bundle,
            cert.public_bytes(serialization.Encoding.PEM)
            + key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            ),
        )
    cert = x509.load_pem_x509_certificate(bundle.read_bytes())
    return bundle, cert.fingerprint(hashes.SHA256()).hex()


class Pairings:
    def __init__(self, directory: Path):
        self.path = directory / "clients.json"
        self.clients: dict[str, str] = {}
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text())
                if not isinstance(loaded, dict) or not all(
                    isinstance(k, str) and isinstance(v, str) for k, v in loaded.items()
                ):
                    raise ValueError("Invalid pairing client store format")
                self.clients = loaded
            except (OSError, ValueError, TypeError):
                logger.warning("Quarantining unreadable pairing store %s", self.path.name)
                with suppress(OSError):
                    self.path.replace(self.path.with_suffix(".json.corrupt"))
                self.clients = {}
        self.pending: dict[str, tuple[str, float, str]] = {}
        self.lock = threading.RLock()

    def authorized(self, token: str) -> bool:
        digest = hashlib.sha256(token.encode()).hexdigest()
        with self.lock:
            return digest in self.clients

    def request(self, name: str, token: str, source: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]{43,128}", token) or not re.fullmatch(
            r"[\w .-]{1,64}", name
        ):
            raise HTTPException(400, "Invalid pairing request")
        digest = hashlib.sha256(token.encode()).hexdigest()
        with self.lock:
            if digest in self.clients:
                return "paired"
            self.pending = {d: p for d, p in self.pending.items() if p[1] > time.monotonic()}
            if digest not in self.pending:
                if sum(entry[2] == source for entry in self.pending.values()) >= 4:
                    raise HTTPException(429, "Too many pairing requests from this address")
                if len(self.pending) >= 16:
                    raise HTTPException(429, "Pairing requests full")
                self.pending[digest] = (name, time.monotonic() + 120, source)
            return "pending"

    def decide(self, command: str, code: str) -> bool:
        with self.lock:
            records = self.clients if command == "revoke" else self.pending
            matches = [d for d in records if d[:12] == code]
            if len(matches) != 1:
                return False
            digest = matches[0]
            clients = self.clients.copy()
            if command == "revoke":
                del clients[digest]
            else:
                name, expires, _ = self.pending.pop(digest)
                if expires <= time.monotonic() or command != "approve":
                    return False
                clients[digest] = name
            atomic_write(self.path, json.dumps(clients).encode())
            self.clients = clients
            return True

    def inventory(self):
        with self.lock:
            return {
                "paired": {d[:12]: name for d, name in self.clients.items()},
                "pending": {
                    d[:12]: name
                    for d, (name, end, _) in self.pending.items()
                    if end > time.monotonic()
                },
            }


def add_pairing(app, pairings):
    @app.post("/pair")
    async def pair(request: Request):
        name = request.headers.get("x-geist-client", "")
        token = request.headers.get("x-geist-pairing", "")
        return {
            "status": pairings.request(name, token, request.client.host if request.client else "")
        }


def advertise(address: str, port: int, identity: str):
    from zeroconf import ServiceInfo, Zeroconf

    ip = ipaddress.ip_address(address)
    service = "_geist-infer._tcp.local."
    info = ServiceInfo(
        service,
        f"Geist-{identity[:12]}.{service}",
        addresses=[ip.packed],
        port=port,
        properties={"version": "1", "name": socket.gethostname()},
        server=f"geist-{identity[:12]}.local.",
    )
    discovery = Zeroconf(interfaces=[address], use_asyncio=False)
    try:
        discovery.register_service(info)
    except BaseException:
        discovery.close()
        raise
    return discovery
