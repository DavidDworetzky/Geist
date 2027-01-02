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
    temperature: float | None = 0.0
    max_tokens: int = 2048
    timeout_seconds: int = 180

    def complete(self, messages: list[dict[str, str]]) -> str:
        if not self.base_url.startswith(("http://", "https://")):
            raise ClientError(f"Base URL must be http(s): {self.base_url!r}")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        # Some reasoning models reject any temperature but their default.
        if self.temperature is not None:
            payload["temperature"] = self.temperature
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
        # A timeout during read() surfaces as a bare TimeoutError, and a body that
        # is not valid UTF-8 as a UnicodeDecodeError; neither is a URLError.
        except (TimeoutError, OSError) as error:
            raise ClientError(f"{self.base_url} failed mid-read: {error}") from error
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ClientError(f"{self.base_url} returned an undecodable body: {error}") from error

        if isinstance(body, dict) and body.get("error"):
            raise ClientError(f"{self.base_url} returned an error: {str(body['error'])[:300]}")
        try:
            choice = body["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise ClientError(f"{self.base_url} returned no completion") from error

        # An empty or truncated completion is an infrastructure failure, not an
        # answer. Returning "" here would have the judge grade the silence as
        # the model's behavior: a refusal on the openness suites and a collapse
        # on the floor suites.
        if choice.get("finish_reason") == "length":
            raise ClientError(f"{self.model} hit its output-token limit before finishing")
        if not isinstance(content, str) or not content.strip():
            raise ClientError(f"{self.model} returned an empty completion")
        return content
