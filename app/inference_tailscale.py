"""Read-only Tailscale discovery for the existing paired inference transport."""

from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import psutil


class TailnetError(ValueError):
    pass


class TailnetLookupError(TailnetError):
    """The status lookup failed before we could determine connectivity."""


def _status() -> bytes:
    if sys.platform == "win32":
        paths = [
            Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Tailscale/tailscale.exe"
        ]
    elif sys.platform == "darwin":
        paths = [
            Path("/Applications/Tailscale.app/Contents/MacOS/Tailscale"),
            Path("/opt/homebrew/bin/tailscale"),
            Path("/usr/local/bin/tailscale"),
        ]
    else:
        paths = [Path("/usr/bin/tailscale"), Path("/usr/local/bin/tailscale")]
    binary = next((path for path in paths if path.is_file()), None)
    if not binary:
        raise TailnetError("Install Tailscale and its CLI, then refresh devices.")
    env = {
        key: os.environ[key]
        for key in ("SystemRoot", "HOME", "USERPROFILE", "LOCALAPPDATA")
        if key in os.environ
    }
    env["TAILSCALE_BE_CLI"] = "1"
    limit = 4 * 1024 * 1024
    with subprocess.Popen(
        [str(binary), "status", "--json"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as process:
        timer = threading.Timer(5, process.kill)
        timer.start()
        try:
            assert process.stdout
            output = process.stdout.read(limit + 1)
            if len(output) > limit:
                process.kill()
                raise TailnetError("Tailscale device list is too large.")
            if process.wait() != 0:
                raise TailnetLookupError(
                    "Unable to read Tailscale status. Check the connection and retry."
                )
            return output
        finally:
            timer.cancel()


@dataclass(frozen=True)
class Device:
    id: str
    host: str
    name: str

    def public(self) -> dict[str, str]:
        return {"name": self.name, "host": self.host}


@dataclass(frozen=True)
class Tailnet:
    local: Device
    peers: tuple[Device, ...]

    def resolve(self, address: str) -> Device:
        name = address.strip().lower().removesuffix(".")
        if re.fullmatch(r"[0-9.]+", name):
            matches = [peer for peer in self.peers if peer.host == name]
        else:
            matches = [peer for peer in self.peers if name in (peer.name, peer.name.split(".")[0])]
        if len(matches) != 1:
            raise TailnetError("Select a unique Tailscale peer by name or IPv4 address.")
        return matches[0]


def _device(item: dict) -> Device | None:
    node_id = item.get("ID")
    if not isinstance(node_id, str) or not node_id:
        return None
    ips = item.get("TailscaleIPs")
    if not isinstance(ips, list):
        return None
    for raw in ips:
        if not isinstance(raw, str):
            continue
        ip = ipaddress.ip_address(raw)
        if ip not in ipaddress.ip_network("100.64.0.0/10") or str(ip).startswith(
            ("100.100.0.", "100.100.100.")
        ):
            continue
        dns = str(item.get("DNSName") or "").lower().removesuffix(".")
        name = dns if re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+)*", dns) else str(ip)
        return Device(node_id, str(ip), name)
    return None


def network() -> Tailnet:
    try:
        status = json.loads(_status())
        if status.get("BackendState") != "Running":
            raise TailnetError("Connect to Tailscale and refresh devices.")
        local = _device(status["Self"])
        if not local or not any(
            addr.family == socket.AF_INET and addr.address == local.host
            for group in psutil.net_if_addrs().values()
            for addr in group
        ):
            raise TailnetError(
                "Tailscale needs an active local IPv4 interface. Reconnect and refresh."
            )
        peers = tuple(
            peer
            for entry in (status.get("Peer") or {}).values()
            if (peer := _device(entry)) and peer.id != local.id and peer.host != local.host
        )
        if len({p.host for p in peers}) != len(peers) or len({p.id for p in peers}) != len(peers):
            raise TailnetError("Ambiguous Tailscale devices. Reconnect and refresh.")
        return Tailnet(local, peers)
    except TailnetError:
        raise
    except (OSError, TypeError, ValueError, AttributeError, KeyError, psutil.Error):
        raise TailnetLookupError(
            "Unable to verify Tailscale status. Reconnect and refresh."
        ) from None
