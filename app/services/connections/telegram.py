"""Dedicated Telegram bot adapter. No redirects, webhooks, retries or token-bearing logs."""

import http.client
import json
import re
import secrets
from typing import Any

from app.services.connections.base import ConnectionRequestError
from app.services.connections.channel import Batch, Bot, Destination, Message


_MAX_REPLY = 2 * 1024 * 1024
_BOT = re.compile(r"[1-9]\d{4,15}:[A-Za-z0-9_-]{20,128}", re.ASCII)


def _positive(value: Any) -> bool:
    return type(value) is int and 0 < value < 2**53


def _username(value: Any) -> str | None:
    if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_]{1,64}", value):
        return value
    return None


def _private(update: dict) -> Message | None:
    data = update.get("message")
    if not isinstance(data, dict):
        return None
    chat = data.get("chat")
    sender = data.get("from")
    thread = data.get("message_thread_id")
    if (
        not isinstance(chat, dict)
        or chat.get("type") != "private"
        or not isinstance(sender, dict)
        or sender.get("is_bot") is not False
        or not _positive(sender.get("id"))
        or not _positive(chat.get("id"))
        or sender["id"] != chat["id"]
        or (thread is not None and not _positive(thread))
        or not _positive(data.get("date"))
        or not _positive(data.get("message_id"))
        or not isinstance(data.get("text"), str)
        or not 0 < len(data["text"]) <= 4096
        or any(
            k in data
            for k in ("via_bot", "forward_origin", "sender_chat", "business_connection_id")
        )
    ):
        return None
    return Message(
        event_id=str(update["update_id"]),
        destination=Destination(str(sender["id"]), thread, _username(sender.get("username"))),
        sent_at=data["date"],
        text=data["text"],
    )


def _document(fields: dict, text: str) -> tuple[bytes, str]:
    # Upload the exact reviewed UTF-8 digest. Never resolve user paths or remote URLs.
    boundary = secrets.token_hex(24)
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'
        for key, value in fields.items()
    ]
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="document"; '
        'filename="digest.txt"\r\nContent-Type: text/plain; charset=utf-8\r\n\r\n'
        f"{text}\r\n--{boundary}--\r\n"
    )
    return "".join(parts).encode(), f"multipart/form-data; boundary={boundary}"


class Telegram:
    provider = "telegram"

    def _request(self, token: str, method: str, fields: dict, *, document: str | None = None):
        if not _BOT.fullmatch(token):
            raise ConnectionRequestError("Enter a Telegram bot token.", 422)
        body, content_type = (
            _document(fields, document)
            if document is not None
            else (json.dumps(fields).encode(), "application/json")
        )
        # http.client neither retries an ambiguous POST nor follows a redirect.
        connection = http.client.HTTPSConnection("api.telegram.org", timeout=10)
        try:
            connection.request(
                "POST", f"/bot{token}/{method}", body, {"Content-Type": content_type}
            )
            response = connection.getresponse()
            if method == "getUpdates" and response.status == 429:
                raise ConnectionRequestError("Telegram limited update checks.", 429)
            if method == "getUpdates" and 500 <= response.status < 600:
                raise ConnectionRequestError("Telegram updates are temporarily unavailable.", 503)
            if response.status != 200:
                raise ValueError
            raw = response.read(_MAX_REPLY + 1)
            if len(raw) > _MAX_REPLY:
                raise ValueError
            payload = json.loads(raw)
            if payload["ok"] is not True:
                raise ValueError
            return payload["result"]
        except (
            OSError,
            http.client.HTTPException,
            TypeError,
            KeyError,
            ValueError,
            RecursionError,
        ) as exc:
            if method == "getUpdates" and isinstance(exc, OSError | http.client.HTTPException):
                raise ConnectionRequestError(
                    "Could not reach Telegram to check updates.", 503
                ) from None
            raise ConnectionRequestError(
                "Telegram did not confirm the request. Check the dedicated bot and connection.", 502
            ) from None
        finally:
            connection.close()

    def identify(self, token: str) -> Bot:
        result = self._request(token, "getMe", {})
        if (
            not isinstance(result, dict)
            or result.get("is_bot") is not True
            or not _positive(result.get("id"))
            or str(result["id"]) != token.split(":")[0]
            or not (name := _username(result.get("username")))
        ):
            raise ConnectionRequestError("Telegram could not confirm the bot identity.", 502)
        return Bot(str(result["id"]), name)

    def poll(self, token: str, cursor: int | None, *, wait: int) -> Batch:
        values = {"timeout": wait, "limit": 20, "allowed_updates": ["message"]}
        if cursor is not None:
            values["offset"] = cursor
        result = self._request(token, "getUpdates", values)
        if not isinstance(result, list) or len(result) > 20:
            raise ConnectionRequestError("Telegram returned invalid updates.", 502)
        messages = []
        for update in result:
            if not isinstance(update, dict) or not _positive(update.get("update_id")):
                raise ConnectionRequestError("Telegram returned an invalid update.", 502)
            if cursor is not None and update["update_id"] < cursor:
                continue
            cursor = update["update_id"] + 1
            if message := _private(update):
                messages.append(message)
        return Batch(cursor, tuple(messages))

    def send(self, token: str, destination: Destination, text: str, *, attachment: bool) -> None:
        fields: dict[str, str | int] = {"chat_id": destination.recipient}
        if destination.thread is not None:
            fields["message_thread_id"] = destination.thread
        if attachment:
            result = self._request(token, "sendDocument", fields, document=text)
        else:
            result = self._request(token, "sendMessage", {**fields, "text": text})
        if (
            not isinstance(result, dict)
            or not isinstance(result.get("chat"), dict)
            or result["chat"].get("type") != "private"
            or str(result["chat"].get("id")) != destination.recipient
            or (
                destination.thread is not None
                and result.get("message_thread_id") != destination.thread
            )
            or not _positive(result.get("message_id"))
        ):
            raise ConnectionRequestError(
                "Telegram did not confirm delivery to this private chat.", 502
            )
