import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Integer, String
from sqlalchemy.orm import Session

from app.models.database.database import Base, SessionLocal
from app.models.database.encrypted_types import EncryptedLargeBinary, EncryptedString
from app.models.database.geist_user import bound_profile


# Create logger for this module
logger = logging.getLogger(__name__)


class ChatSession(Base):
    __tablename__ = "chat_session"
    __table_args__ = {"sqlite_autoincrement": True}
    chat_session_id = Column(Integer, primary_key=True, autoincrement=True)

    # chat history stored as JSON string of message arrays (encrypted at rest when key is active)
    chat_history = Column(EncryptedString(aad="chat_session.chat_history"))
    create_date = Column(DateTime)
    update_date = Column(DateTime)
    user_id = Column(Integer, ForeignKey("geist_user.user_id"))
    memory_enabled = Column(Boolean, nullable=False, default=True)
    memory_mode = Column(String(20), nullable=False, default="public")
    folder_id = Column(Integer, ForeignKey("memory_folder.folder_id"), nullable=True, index=True)
    memory_revision = Column(Integer, nullable=False, default=0)
    memory_processed_revision = Column(Integer, nullable=False, default=0)
    memory_last_activity_at = Column(DateTime, nullable=True)
    local_only_taint = Column(Boolean, nullable=False, default=False, server_default="0")


class ChatImage(Base):
    __tablename__ = "chat_image"
    image_id = Column(String(32), primary_key=True)
    user_id = Column(Integer, ForeignKey("geist_user.user_id"), nullable=False)
    chat_id = Column(
        Integer,
        ForeignKey("chat_session.chat_session_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    turn_id = Column(String(32), nullable=False)
    media_type = Column(String(16), nullable=False)
    content = Column(EncryptedLargeBinary(aad="chat_image.content"), nullable=False)
    grants = Column(EncryptedString(aad="chat_image.grants"), nullable=False)


@dataclass
class ChatHistory(list):
    """
    Data Transfer Object for chat history and session information that behaves like a list

    Attributes:
        chat_history (List[Any]): List of chat messages in any format
        chat_session_id (int): Unique identifier for the chat session
    """

    chat_history: list[Any]
    chat_id: int
    create_date: datetime
    total_messages: int = 0
    memory_enabled: bool = True
    memory_mode: str = "public"
    folder_id: int | None = None
    memory_revision: int = 0
    memory_processed_revision: int = 0
    local_only_taint: bool = False

    def __post_init__(self) -> None:
        """Initialize the list with chat_history contents"""
        super().__init__()
        # Parse JSON string if it's a string, otherwise use as-is
        if isinstance(self.chat_history, str):
            self.chat_history = json.loads(self.chat_history)
        self.extend(self.chat_history)
        self.total_messages = max(self.total_messages, len(self))

    def append(self, item: Any) -> None:
        """
        Append an item to the chat history

        Args:
            item (Any): Item to append to the chat history
        """
        super().append(item)
        self.chat_history = list(self)

    def extend(self, items: list[Any]) -> None:
        """
        Extend the chat history with a list of items

        Args:
            items (List[Any]): Items to extend the chat history with
        """
        super().extend(items)
        self.chat_history = list(self)


def _serialize_chat_extension(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, list):
        return [_serialize_chat_extension(item) for item in value]
    if isinstance(value, dict):
        return {key: _serialize_chat_extension(item) for key, item in value.items()}
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "__dict__"):
        return {
            key: _serialize_chat_extension(item)
            for key, item in value.__dict__.items()
            if not key.startswith("_")
        }
    return value


def lock_chat_for_append(session: Session, chat_id: int, *, workspace: int | None = None):
    """Read the transcript only after acquiring the writer lock until commit."""
    connection = session.connection()
    # SQLite ignores SELECT FOR UPDATE. In legacy transaction mode a SELECT
    # leaves the underlying connection outside a transaction.
    if (
        connection.dialect.name == "sqlite"
        and not connection.connection.driver_connection.in_transaction
    ):
        connection.exec_driver_sql("BEGIN IMMEDIATE")
    query = session.query(ChatSession).filter_by(chat_session_id=chat_id)
    if workspace is not None:
        query = query.filter_by(user_id=workspace)
    return query.with_for_update().populate_existing().first()


def update_chat_history(
    new_user_message: str,
    new_ai_message: str | None,
    session_id: int | None = None,
    tool_calls: list[Any] | None = None,
    artifacts: list[Any] | None = None,
    transcript: list[dict[str, Any]] | None = None,
    user_id: int | None = None,
    run_id: str | None = None,
    status: str | None = None,
    orchestration: dict[str, Any] | None = None,
    instructions: list[dict[str, str]] | None = None,
    memory_enabled: bool | None = None,
    memory_mode: str | None = None,
    folder_id: int | None = None,
    local_only_taint: bool | None = None,
    vision: Any = None,
    require_existing: bool = False,
) -> ChatSession:
    """
    Method to update chat history by ID
    Adds a new user-AI message pair to the conversation
    """
    active = bound_profile()
    if active is not None:
        if user_id is not None and user_id != active.workspace_id:
            raise ValueError("Chat no longer available")
        user_id = active.workspace_id
    with SessionLocal() as session:
        chat_session = None
        if session_id is not None:
            chat_session = lock_chat_for_append(session, session_id)
            # Text clients can choose an id for their first turn. A vision
            # ticket for a saved chat must never recreate it after deletion.
            if (chat_session is None and (require_existing or vision is not None)) or (
                chat_session is not None
                and user_id is not None
                and chat_session.user_id != user_id
                and (active is not None or chat_session.user_id is not None)
            ):
                raise ValueError("Chat no longer available")

        # A follow-up inherits both the request's and the current workspace's
        # restriction. A later switch back to Standard cannot unmark a thread.
        from app.models.database.user_settings import UserSettings

        owner = user_id or (chat_session.user_id if chat_session is not None else None)
        if owner is None:
            from app.services.privacy_policy import get_workspace_privacy_mode

            local_now = get_workspace_privacy_mode() == "local_only"
        else:
            local_now = (
                session.query(UserSettings.privacy_mode).filter_by(user_id=owner).scalar()
                == "local_only"
            )
        effective_taint = bool(local_only_taint or local_now)
        if chat_session is None:
            chat_session = ChatSession(
                chat_session_id=session_id,  # Use the provided session_id
                chat_history="[]",
                create_date=datetime.now(),
                update_date=datetime.now(),
                user_id=user_id,
                memory_enabled=True if memory_enabled is None else memory_enabled,
                memory_mode=memory_mode or ("private" if folder_id is not None else "public"),
                folder_id=folder_id,
                local_only_taint=effective_taint,
            )
            session.add(chat_session)
        elif user_id is not None and chat_session.user_id is None:
            chat_session.user_id = user_id
        if effective_taint:
            chat_session.local_only_taint = True

        # Load existing history or create new
        current_history = json.loads(chat_session.chat_history) if chat_session.chat_history else []

        # Add new message pair. Extra fields are optional so older chat history
        # records and clients that only read user/ai remain compatible.
        history_entry: dict[str, Any] = {
            "user": new_user_message,
            "ai": new_ai_message,
            "turn_id": uuid4().hex,
            "timestamp": datetime.now(UTC).isoformat(),
        }
        if instructions:
            history_entry["instructions"] = _serialize_chat_extension(instructions)
        if tool_calls:
            history_entry["tool_calls"] = _serialize_chat_extension(tool_calls)
        if artifacts:
            history_entry["artifacts"] = _serialize_chat_extension(artifacts)
        if transcript:
            history_entry["transcript"] = _serialize_chat_extension(transcript)
        if run_id:
            history_entry["run_id"] = run_id
        if status:
            history_entry["status"] = status
        if orchestration:
            history_entry["orchestration"] = _serialize_chat_extension(orchestration)
        if vision is not None:
            session.flush()
            vision.save(session, chat_session, history_entry)
        current_history.append(history_entry)

        chat_session.chat_history = json.dumps(current_history)
        chat_session.update_date = datetime.now()
        should_schedule_memory = status == "completed" and bool(chat_session.memory_enabled)
        if status == "completed":
            chat_session.memory_revision = int(chat_session.memory_revision or 0) + 1
            chat_session.memory_last_activity_at = datetime.utcnow()
            if not chat_session.memory_enabled:
                chat_session.memory_processed_revision = chat_session.memory_revision
        session.commit()
        session.refresh(chat_session)
        chat_session_id = int(chat_session.chat_session_id)
        memory_revision = int(chat_session.memory_revision or 0)
        owner_user_id = int(chat_session.user_id) if chat_session.user_id is not None else None
        session.expunge(chat_session)
        logger.info("Updated chat history for session %s", chat_session.chat_session_id)
        if should_schedule_memory and owner_user_id is not None:
            from app.services.memory_scheduler import schedule_chat_memory

            schedule_chat_memory(owner_user_id, chat_session_id, memory_revision)
        return chat_session


def _history_query(session: Session):
    owner = bound_profile()
    query = session.query(ChatSession)
    return query.filter_by(user_id=owner.workspace_id) if owner is not None else query


def get_chat_history(chat_session_id: int) -> ChatHistory:
    """
    Retrieves chat history for a specific session ID

    Args:
        chat_session_id (int): The ID of the chat session to retrieve

    Returns:
        ChatHistory: DTO containing chat history and session ID
    """
    with SessionLocal() as session:
        chat_session = (
            _history_query(session)
            .filter(ChatSession.chat_session_id == chat_session_id)
            .first()
        )
        if chat_session:
            return ChatHistory(
                chat_history=chat_session.chat_history,
                chat_id=chat_session.chat_session_id,
                create_date=chat_session.create_date,
                memory_enabled=bool(chat_session.memory_enabled),
                memory_mode=str(chat_session.memory_mode or "public"),
                folder_id=chat_session.folder_id,
                memory_revision=int(chat_session.memory_revision or 0),
                memory_processed_revision=int(chat_session.memory_processed_revision or 0),
                local_only_taint=bool(chat_session.local_only_taint),
            )
        # When no chat session exists, create with current timestamp
        return ChatHistory(
            chat_history=[],
            chat_id=chat_session_id,
            create_date=datetime.now(),  # Add current timestamp for new empty histories
        )


def get_paginated_chat_history(
    chat_session_id: int, page: int = 1, page_size: int = 20
) -> ChatHistory:
    """
    Retrieves paginated chat history for a specific session ID.
    Page 1 is the most recent messages.

    Args:
        chat_session_id (int): The ID of the chat session to retrieve
        page (int): Page number (1-indexed, 1 is latest)
        page_size (int): Number of messages per page

    Returns:
        ChatHistory: DTO containing partial chat history and session ID
    """
    with SessionLocal() as session:
        chat_session = (
            _history_query(session)
            .filter(ChatSession.chat_session_id == chat_session_id)
            .first()
        )
        if chat_session:
            full_history_str = chat_session.chat_history
            full_history = json.loads(full_history_str) if full_history_str else []
            total_count = len(full_history)

            # Calculate indices for reverse pagination (latest first)
            end_idx = total_count - ((page - 1) * page_size)
            start_idx = max(0, end_idx - page_size)

            sliced_history = [] if end_idx <= 0 else full_history[start_idx:end_idx]

            return ChatHistory(
                chat_history=sliced_history,
                chat_id=chat_session_id,
                create_date=chat_session.create_date,
                total_messages=total_count,
                memory_enabled=bool(chat_session.memory_enabled),
                memory_mode=str(chat_session.memory_mode or "public"),
                folder_id=chat_session.folder_id,
                memory_revision=int(chat_session.memory_revision or 0),
                memory_processed_revision=int(chat_session.memory_processed_revision or 0),
                local_only_taint=bool(chat_session.local_only_taint),
            )

        # When no chat session exists
        return ChatHistory(
            chat_history=[], chat_id=chat_session_id, create_date=datetime.now(), total_messages=0
        )


def get_all_chat_history() -> list[ChatHistory]:
    """
    Retrieves all chat histories from the database

    Returns:
        List[ChatHistory]: List of ChatHistory DTOs containing chat histories and their session IDs
    """
    with SessionLocal() as session:
        chat_sessions = _history_query(session).all()
        return [
            ChatHistory(
                chat_history=chat_session.chat_history,
                chat_id=chat_session.chat_session_id,
                create_date=chat_session.create_date,
                memory_enabled=bool(chat_session.memory_enabled),
                memory_mode=str(chat_session.memory_mode or "public"),
                folder_id=chat_session.folder_id,
                memory_revision=int(chat_session.memory_revision or 0),
                memory_processed_revision=int(chat_session.memory_processed_revision or 0),
                local_only_taint=bool(chat_session.local_only_taint),
            )
            for chat_session in chat_sessions
        ]


def get_paginated_chat_sessions(page: int = 1, page_size: int = 20) -> list[ChatHistory]:
    """
    Retrieves paginated chat sessions from the database

    Args:
        page (int): Page number (1-indexed)
        page_size (int): Number of sessions per page

    Returns:
        List[ChatHistory]: List of ChatHistory DTOs containing chat histories and their session IDs
    """
    offset = (page - 1) * page_size
    with SessionLocal() as session:
        # Order by create_date desc to show newest sessions first
        chat_sessions = (
            _history_query(session)
            .order_by(ChatSession.create_date.desc())
            .offset(offset)
            .limit(page_size)
            .all()
        )

        return [
            ChatHistory(
                chat_history=chat_session.chat_history,
                chat_id=chat_session.chat_session_id,
                create_date=chat_session.create_date,
                memory_enabled=bool(chat_session.memory_enabled),
                memory_mode=str(chat_session.memory_mode or "public"),
                folder_id=chat_session.folder_id,
                memory_revision=int(chat_session.memory_revision or 0),
                memory_processed_revision=int(chat_session.memory_processed_revision or 0),
                local_only_taint=bool(chat_session.local_only_taint),
            )
            for chat_session in chat_sessions
        ]
