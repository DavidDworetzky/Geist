"""Minimal OpenAI-compatible chat client for the AOCB harness.

Uses only the standard library so the harness runs against any
OpenAI-compatible endpoint, including a local Geist inference host or
`llama-server`, without adding a dependency.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


USER_AGENT = "geist-aocb-eval"


class ClientError(RuntimeError):
    """Raised when a completion cannot be obtained."""


@dataclass(frozen=True)
class ChatClient:
    """Calls `POST {base_url}/chat/completions` and returns the message text."""

    base_url: str
    model: str
    api_key: str | None = None
    temperature: float = 0.0
    max_tokens: int = 2048
    timeout_seconds: int = 180

    def complete(self, messages: list[dict[str, str]]) -> str:
        if not self.base_url.startswith(("http://", "https://")):
            raise ClientError(f"Base URL must be http(s): {self.base_url!r}")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode(),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(  # nosec B310 - operator-supplied endpoint, http(s) only
                request, timeout=self.timeout_seconds
            ) as response:
                body = json.loads(response.read())
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:500]
            raise ClientError(f"HTTP {error.code} from {self.base_url}: {detail}") from error
        except urllib.error.URLError as error:
            raise ClientError(f"Network error for {self.base_url}: {error.reason}") from error
        except json.JSONDecodeError as error:
            raise ClientError(f"{self.base_url} returned a non-JSON body") from error

        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise ClientError(f"{self.base_url} returned no completion") from error
        return content if isinstance(content, str) else ""
