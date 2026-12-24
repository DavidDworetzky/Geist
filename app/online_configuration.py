"""Process-local cache revision for persisted online inference configuration."""

from uuid import uuid4


revision = uuid4().hex


def invalidate_online_agent() -> None:
    global revision
    revision = uuid4().hex
