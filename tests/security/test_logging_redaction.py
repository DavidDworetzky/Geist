"""Tests for server log redaction filter."""

from __future__ import annotations

import logging

from uvicorn.logging import AccessFormatter

from app.logging_redaction import (
    REDACTED,
    SensitiveDataRedactionFilter,
    install_log_redaction,
    redact_sensitive_text,
)


def test_redact_sensitive_text_scrubs_tokens_and_provider_keys() -> None:
    fake_openai = "sk-" + "abcdefghijklmnopqrstuvwxyz123456"
    fake_anthropic = "sk-ant-" + "api03-abcdefghijklmnop"
    fake_openrouter = "sk-or-v1-" + "1234567890abcdef1234"
    fake_operator = "op_token_" + "0123456789abcdef0123456789abcdef"

    sample = (
        f"Authorization: Bearer {fake_openai} "
        f"Authorization: GeistOperator {fake_operator} "
        f"x-api-key: {fake_anthropic} "
        f'payload={{"api_key": "{fake_openrouter}"}}'
    )
    redacted = redact_sensitive_text(sample)

    for secret in (fake_openai, fake_anthropic, fake_openrouter, fake_operator):
        assert secret not in redacted
    assert REDACTED in redacted


def test_logging_filter_scrubs_message_and_args() -> None:
    logger = logging.getLogger("app.test.redaction")
    logger.handlers.clear()
    logger.filters.clear()
    logger.propagate = False
    logger.setLevel(logging.INFO)
    logger.addFilter(SensitiveDataRedactionFilter())

    captured: list[str] = []

    class ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured.append(self.format(record))

    logger.addHandler(ListHandler())
    fake_key = "sk-" + "1234567890abcdefghijklmnop"
    logger.info("Outbound header Authorization: Bearer %s with api_key=%s", fake_key, fake_key)

    assert len(captured) == 1
    assert fake_key not in captured[0]
    assert REDACTED in captured[0]


def test_install_log_redaction_is_idempotent() -> None:
    install_log_redaction()
    install_log_redaction()
    app_logger = logging.getLogger("app")
    matching = [f for f in app_logger.filters if isinstance(f, SensitiveDataRedactionFilter)]
    assert len(matching) == 1


def test_access_log_keeps_uvicorn_fields_without_profile_or_receipt() -> None:
    receipt = "ac" * 16
    profile = "fe" * 16
    path = f"/api/v1/activity/inbox/{receipt}?__geist_profile={profile}&query=private"
    record = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        1,
        '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:1000", "GET", path, "1.1", 200),
        None,
    )
    assert SensitiveDataRedactionFilter().filter(record)
    formatter = AccessFormatter(
        '%(client_addr)s "%(request_line)s" %(status_code)s', use_colors=False
    )
    for rendered in [formatter.format(record), record.getMessage()]:
        assert "GET /api/v1/activity/inbox/" in rendered
        assert "200" in rendered
        assert profile not in rendered and receipt not in rendered
        assert "private" not in rendered and "?" not in rendered
