"""The channel boundary. Adapters admit only direct messages from the chat owner."""

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class Bot:
    account: str
    name: str


@dataclass(frozen=True)
class Destination:
    recipient: str
    thread: int | None = None
    username: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class Message:
    event_id: str
    destination: Destination
    sent_at: int
    text: str = field(repr=False)


@dataclass(frozen=True)
class Batch:
    cursor: int | None
    messages: tuple[Message, ...]


class Channel(Protocol):
    provider: str

    def identify(self, token: str) -> Bot: ...

    def poll(self, token: str, cursor: int | None, *, wait: int) -> Batch: ...

    def send(
        self, token: str, destination: Destination, text: str, *, attachment: bool
    ) -> None: ...
