"""Logging filter that scrubs credentials, bearer tokens, and raw secrets from logs."""

from __future__ import annotations

import logging
import re


REDACTED = "[REDACTED]"

_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Authorization headers (Bearer / GeistOperator)
    (
        re.compile(r"(?i)\b(Authorization\s*[:=]\s*(?:Bearer|GeistOperator)\s+)[^\s,'\"};]+"),
        rf"\1{REDACTED}",
    ),
    (
        re.compile(r"(?i)\b(Bearer|GeistOperator)\s+[A-Za-z0-9._~+/=-]{8,}"),
        rf"\1 {REDACTED}",
    ),
    # x-api-key header
    (
        re.compile(r"(?i)\b(x-api-key\s*[:=]\s*)[^\s,'\"};]+"),
        rf"\1{REDACTED}",
    ),
    # Provider API key formats (OpenAI, Anthropic, OpenRouter, Groq, xAI, Google)
    (
        re.compile(
            r"\b(?:sk-ant-[A-Za-z0-9_-]{12,}|sk-or-v1-[A-Za-z0-9_-]{12,}|"
            r"sk-[A-Za-z0-9_-]{16,}|or-[A-Za-z0-9_-]{16,}|"
            r"gsk_[A-Za-z0-9_-]{16,}|xai-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,})"
        ),
        REDACTED,
    ),
    # Key-value or JSON secret fields
    (
        re.compile(
            r'(?i)(["\']?(?:api_key|apiKey|access_token|refresh_token|client_secret|'
            r'GEIST_MASTER_KEY|GEIST_STORAGE_KEY_B64|GEIST_OPERATOR_TOKEN)["\']?'
            r'\s*[:=]\s*["\']?)([^"\'\s,}\]]+)'
        ),
        rf"\1{REDACTED}",
    ),
)

_TARGET_LOGGERS = (
    "",
    "app",
    "agents",
    "uvicorn",
    "uvicorn.access",
    "uvicorn.error",
    "httpx",
)


def redact_sensitive_text(text: str) -> str:
    """Scrub credentials, bearer/operator tokens, and API keys from a log string."""
    redacted = text
    for pattern, replacement in _REDACTION_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


class SensitiveDataRedactionFilter(logging.Filter):
    """Logging filter that redacts secrets from message templates and formatted args."""

    def filter(self, record: logging.LogRecord) -> bool:
        # Uvicorn's AccessFormatter unpacks all five fields. Flattening the
        # message breaks formatting and puts the original URL in a traceback.
        args = record.args
        if record.name == "uvicorn.access" and isinstance(args, tuple) and len(args) == 5:
            client, method, target, version, status = args
            path = str(target).partition("?")[0]
            # Omit profile selectors, searches, and opaque activity/browser IDs.
            path = re.sub(r"(?i)(?<=/)[0-9a-f]{32}(?=/|$)", REDACTED, path)
            record.msg = '%s - "%s %s HTTP/%s" %d'
            record.args = (
                redact_sensitive_text(str(client)),
                redact_sensitive_text(str(method)),
                redact_sensitive_text(path),
                redact_sensitive_text(str(version)),
                status,
            )
            return True
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        record.msg = redact_sensitive_text(rendered)
        record.args = None
        return True


def install_log_redaction() -> SensitiveDataRedactionFilter:
    """Idempotently attach ``SensitiveDataRedactionFilter`` to core server loggers."""
    installed_filter: SensitiveDataRedactionFilter | None = None
    for logger_name in _TARGET_LOGGERS:
        target = logging.getLogger(logger_name)
        existing = next(
            (flt for flt in target.filters if isinstance(flt, SensitiveDataRedactionFilter)),
            None,
        )
        if existing is not None:
            installed_filter = existing
            continue
        if installed_filter is None:
            installed_filter = SensitiveDataRedactionFilter()
        target.addFilter(installed_filter)
    return installed_filter or SensitiveDataRedactionFilter()
