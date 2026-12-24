"""
UserSettings database model for storing user preferences and default agent configurations.
"""

import datetime
from dataclasses import dataclass
from typing import Any, Literal

from sqlalchemy import JSON, Boolean, Column, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import relationship

from agents.model_catalog import default_local_model_id
from app.models.database.database import Base, SessionLocal


class UserSettings(Base):
    """
    Database model for user settings and agent preferences.
    """

    __tablename__ = "user_settings"

    user_settings_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("geist_user.user_id"), nullable=False)

    # Default agent preferences
    default_agent_type = Column(String, default="local")  # 'local' or 'online'
    default_local_model = Column(String, default=default_local_model_id)
    image_model = Column(String, nullable=True)
    video_model = Column(String, nullable=True)
    default_local_artifact_id = Column(String, nullable=True)
    llama_backend = Column(String, nullable=True)
    llama_gpu_device_ids = Column(JSON, default=list)
    llama_allow_system_ram = Column(Boolean, nullable=False, default=False, server_default="0")
    default_online_model = Column(String, default="gpt-4")
    default_online_provider = Column(
        String, default="openai"
    )  # 'openai', 'anthropic', 'groq', 'grok'

    # RAG and file settings
    default_file_archives = Column(JSON, default=list)  # List of file IDs to search by default
    enable_rag_by_default = Column(Boolean, default=True)

    # Agentic mode always decomposes, then continues until explicit completion.
    agentic_mode_enabled = Column(Boolean, nullable=False, default=True)

    # Model generation settings
    default_max_tokens = Column(Integer, default=4096)
    default_temperature = Column(Float, default=1.0)
    default_top_p = Column(Float, default=1.0)
    default_frequency_penalty = Column(Float, default=0.0)
    default_presence_penalty = Column(Float, default=0.0)

    # Backup provider settings (JSON field)
    backup_providers = Column(JSON, default=list)  # List of backup provider configurations

    # UI preferences
    ui_preferences = Column(JSON, default=dict)  # General UI preferences

    # Agent permission settings: {"mode": "default"|"auto_approve"|"require_approval",
    # "always_allow": [tool names]}
    agent_permissions = Column(JSON, default=dict)

    # Workspace privacy posture: 'standard' | 'strict_zdr' | 'local_only'
    privacy_mode = Column(String(20), nullable=False, default="standard", server_default="standard")

    # Timestamps
    create_date = Column(DateTime, default=datetime.datetime.utcnow)
    update_date = Column(
        DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow
    )

    # Relationships
    user = relationship("GeistUser", backref="settings")


@dataclass
class UserSettingsModel:
    """
    Data model for user settings.
    """

    user_settings_id: int
    user_id: int
    default_agent_type: str
    default_local_model: str
    default_local_artifact_id: str | None
    llama_backend: Literal["cpu", "gpu"] | None
    llama_gpu_device_ids: list[str]
    default_online_model: str
    default_online_provider: str
    default_file_archives: list[int]
    enable_rag_by_default: bool
    agentic_mode_enabled: bool
    default_max_tokens: int
    default_temperature: float
    default_top_p: float
    default_frequency_penalty: float
    default_presence_penalty: float
    backup_providers: list[dict[str, Any]]
    ui_preferences: dict[str, Any]
    agent_permissions: dict[str, Any]
    create_date: datetime.datetime
    update_date: datetime.datetime
    image_model: str | None = None
    video_model: str | None = None
    llama_allow_system_ram: bool = False
    privacy_mode: Literal["standard", "strict_zdr", "local_only"] = "standard"


def get_user_settings(user_id: int) -> UserSettingsModel | None:
    """
    Get user settings by user ID.

    Args:
        user_id: User ID to get settings for

    Returns:
        UserSettingsModel if found, None otherwise
    """
    with SessionLocal() as session:
        settings = session.query(UserSettings).filter_by(user_id=user_id).first()
        if settings:
            return UserSettingsModel(
                user_settings_id=settings.user_settings_id,
                user_id=settings.user_id,
                default_agent_type=settings.default_agent_type,
                default_local_model=settings.default_local_model,
                default_local_artifact_id=settings.default_local_artifact_id,
                llama_backend=settings.llama_backend,
                llama_gpu_device_ids=settings.llama_gpu_device_ids or [],
                llama_allow_system_ram=bool(settings.llama_allow_system_ram),
                default_online_model=settings.default_online_model,
                default_online_provider=settings.default_online_provider,
                default_file_archives=settings.default_file_archives or [],
                enable_rag_by_default=settings.enable_rag_by_default,
                agentic_mode_enabled=settings.agentic_mode_enabled is not False,
                default_max_tokens=settings.default_max_tokens,
                default_temperature=settings.default_temperature,
                default_top_p=settings.default_top_p,
                default_frequency_penalty=settings.default_frequency_penalty,
                default_presence_penalty=settings.default_presence_penalty,
                backup_providers=settings.backup_providers or [],
                ui_preferences=settings.ui_preferences or {},
                agent_permissions=settings.agent_permissions or {},
                image_model=settings.image_model,
                video_model=settings.video_model,
                privacy_mode=settings.privacy_mode or "standard",
                create_date=settings.create_date,
                update_date=settings.update_date,
            )
        return None


def create_default_user_settings(user_id: int) -> UserSettingsModel:
    """
    Create default user settings for a user.

    Args:
        user_id: User ID to create settings for

    Returns:
        Created UserSettingsModel
    """
    with SessionLocal() as session:
        settings = UserSettings(
            user_id=user_id,
            default_agent_type="local",
            default_local_model=default_local_model_id(),
            default_local_artifact_id=None,
            llama_backend=None,
            llama_gpu_device_ids=[],
            llama_allow_system_ram=False,
            default_online_model="gpt-4",
            default_online_provider="openai",
            default_file_archives=[],
            enable_rag_by_default=True,
            agentic_mode_enabled=True,
            default_max_tokens=4096,
            default_temperature=1.0,
            default_top_p=1.0,
            default_frequency_penalty=0.0,
            default_presence_penalty=0.0,
            backup_providers=[],
            ui_preferences={},
            agent_permissions={},
            privacy_mode="standard",
        )
        session.add(settings)
        session.commit()
        session.refresh(settings)

        return UserSettingsModel(
            user_settings_id=settings.user_settings_id,
            user_id=settings.user_id,
            default_agent_type=settings.default_agent_type,
            default_local_model=settings.default_local_model,
            default_local_artifact_id=settings.default_local_artifact_id,
            llama_backend=settings.llama_backend,
            llama_gpu_device_ids=settings.llama_gpu_device_ids or [],
            llama_allow_system_ram=bool(settings.llama_allow_system_ram),
            default_online_model=settings.default_online_model,
            default_online_provider=settings.default_online_provider,
            default_file_archives=settings.default_file_archives or [],
            enable_rag_by_default=settings.enable_rag_by_default,
            agentic_mode_enabled=settings.agentic_mode_enabled is not False,
            default_max_tokens=settings.default_max_tokens,
            default_temperature=settings.default_temperature,
            default_top_p=settings.default_top_p,
            default_frequency_penalty=settings.default_frequency_penalty,
            default_presence_penalty=settings.default_presence_penalty,
            backup_providers=settings.backup_providers or [],
            ui_preferences=settings.ui_preferences or {},
            agent_permissions=settings.agent_permissions or {},
            image_model=settings.image_model,
            video_model=settings.video_model,
            privacy_mode=settings.privacy_mode or "standard",
            create_date=settings.create_date,
            update_date=settings.update_date,
        )


def update_user_settings(user_id: int, updates: dict[str, Any]) -> UserSettingsModel | None:
    """
    Update user settings.

    Args:
        user_id: User ID to update settings for
        updates: Dictionary of field updates

    Returns:
        Updated UserSettingsModel if successful, None if user not found
    """
    with SessionLocal() as session:
        settings = session.query(UserSettings).filter_by(user_id=user_id).first()
        if not settings:
            return None

        # Update fields that are provided
        for field, value in updates.items():
            if hasattr(settings, field):
                setattr(settings, field, value)

        settings.update_date = datetime.datetime.utcnow()
        session.commit()
        session.refresh(settings)

        return UserSettingsModel(
            user_settings_id=settings.user_settings_id,
            user_id=settings.user_id,
            default_agent_type=settings.default_agent_type,
            default_local_model=settings.default_local_model,
            default_local_artifact_id=settings.default_local_artifact_id,
            llama_backend=settings.llama_backend,
            llama_gpu_device_ids=settings.llama_gpu_device_ids or [],
            llama_allow_system_ram=bool(settings.llama_allow_system_ram),
            default_online_model=settings.default_online_model,
            default_online_provider=settings.default_online_provider,
            default_file_archives=settings.default_file_archives or [],
            enable_rag_by_default=settings.enable_rag_by_default,
            agentic_mode_enabled=settings.agentic_mode_enabled is not False,
            default_max_tokens=settings.default_max_tokens,
            default_temperature=settings.default_temperature,
            default_top_p=settings.default_top_p,
            default_frequency_penalty=settings.default_frequency_penalty,
            default_presence_penalty=settings.default_presence_penalty,
            backup_providers=settings.backup_providers or [],
            ui_preferences=settings.ui_preferences or {},
            agent_permissions=settings.agent_permissions or {},
            image_model=settings.image_model,
            video_model=settings.video_model,
            privacy_mode=settings.privacy_mode or "standard",
            create_date=settings.create_date,
            update_date=settings.update_date,
        )


def update_detected_llama_backend_if_unset(
    user_id: int,
    backend: Literal["cpu", "gpu"],
    device_ids: list[str],
) -> bool:
    """Atomically persist first-use detection without replacing a user choice."""

    with SessionLocal() as session:
        updated = (
            session.query(UserSettings)
            .filter(
                UserSettings.user_id == user_id,
                UserSettings.llama_backend.is_(None),
            )
            .update(
                {
                    UserSettings.llama_backend: backend,
                    UserSettings.llama_gpu_device_ids: device_ids,
                    UserSettings.update_date: datetime.datetime.utcnow(),
                },
                synchronize_session=False,
            )
        )
        session.commit()
        return updated == 1


def get_or_create_user_settings(user_id: int) -> UserSettingsModel:
    """
    Get user settings, creating default ones if they don't exist.

    Args:
        user_id: User ID to get or create settings for

    Returns:
        UserSettingsModel
    """
    settings = get_user_settings(user_id)
    if not settings:
        settings = create_default_user_settings(user_id)
    return settings
