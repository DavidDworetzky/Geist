"""
API endpoints for user settings management.
"""

import logging

from fastapi import APIRouter, Depends, HTTPException

from agents.model_catalog import default_local_model_id
from app.api.utils import get_current_workspace
from app.models.database.geist_user import WorkspaceModel
from app.models.user_settings import (
    AgentConfigRequest,
    AgentPermissionsSettings,
    UserSettingsResponse,
    UserSettingsUpdate,
)
from app.services.privacy_policy import PrivacyPolicyError, get_privacy_status
from app.services.user_settings_service import UserSettingsService


logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/", response_model=UserSettingsResponse)
async def get_workspace_settings(
    current_workspace: WorkspaceModel = Depends(get_current_workspace),
):
    """Get settings for the local workspace.

    Returns:
        UserSettingsResponse: User settings
    """
    try:
        settings = UserSettingsService.get_or_create_workspace_settings_by_id(
            current_workspace.workspace_id
        )
        return settings
    except Exception as e:
        logger.error(f"Error getting user settings: {e}")
        raise HTTPException(status_code=500, detail="Internal server error") from e


@router.put("/", response_model=UserSettingsResponse)
def update_workspace_settings(
    updates: UserSettingsUpdate,
    current_workspace: WorkspaceModel = Depends(get_current_workspace),
):
    """Update settings for the local workspace.

    Args:
        updates: Settings updates

    Returns:
        UserSettingsResponse: Updated user settings
    """
    try:
        settings = UserSettingsService.update_workspace_settings_by_id(
            current_workspace.workspace_id, updates
        )
        if not settings:
            UserSettingsService.get_or_create_workspace_settings_by_id(
                current_workspace.workspace_id
            )
            settings = UserSettingsService.update_workspace_settings_by_id(
                current_workspace.workspace_id, updates
            )

        if not settings:
            raise HTTPException(status_code=500, detail="Failed to update user settings")

        return settings
    except HTTPException:
        raise
    except PrivacyPolicyError as e:
        raise HTTPException(status_code=403, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        logger.error(f"Error updating user settings: {e}")
        raise HTTPException(status_code=500, detail="Internal server error") from e


@router.post("/reset", response_model=UserSettingsResponse)
async def reset_workspace_settings(
    current_workspace: WorkspaceModel = Depends(get_current_workspace),
):
    """Reset workspace settings to defaults.

    Returns:
        UserSettingsResponse: Reset user settings
    """
    try:
        # Reset by updating with all default values
        default_updates = UserSettingsUpdate(
            default_agent_type="local",
            default_local_model=default_local_model_id(),
            default_local_artifact_id=None,
            image_model=None,
            video_model=None,
            llama_backend=None,
            llama_gpu_device_ids=[],
            llama_allow_system_ram=False,
            default_online_model="gpt-4",
            default_online_provider="openai",
            default_file_archives=[],
            enable_rag_by_default=True,
            agentic_mode_enabled=True,
            default_max_tokens=16,
            default_temperature=1.0,
            default_top_p=1.0,
            default_frequency_penalty=0.0,
            default_presence_penalty=0.0,
            backup_providers=[],
            ui_preferences={},
            agent_permissions=AgentPermissionsSettings(),
            privacy_mode="standard",
        )

        settings = UserSettingsService.update_workspace_settings_by_id(
            current_workspace.workspace_id,
            default_updates,
            allow_llama_redetection=True,
        )
        if not settings:
            settings = UserSettingsService.get_or_create_workspace_settings_by_id(
                current_workspace.workspace_id
            )

        return settings
    except Exception as e:
        logger.error(f"Error resetting user settings: {e}")
        raise HTTPException(status_code=500, detail="Internal server error") from e


@router.get("/privacy-status")
def get_workspace_privacy_status(
    current_workspace: WorkspaceModel = Depends(get_current_workspace),
):
    """Return workspace privacy posture, at-rest encryption, and credential store status."""
    return get_privacy_status(workspace_id=current_workspace.workspace_id)


@router.get("/agent-config/preview")
async def preview_agent_config(
    agent_type: str | None = None,
    model: str | None = None,
    endpoint: str | None = None,
    runner_type: str | None = None,
    current_workspace: WorkspaceModel = Depends(get_current_workspace),
):
    """
    Preview agent configuration with optional overrides.

    Args:
        agent_type: Agent type override
        model: Model override
        endpoint: Endpoint override
        runner_type: Runner type override

    Returns:
        Dict: Preview of agent configuration that would be used
    """
    try:
        settings = UserSettingsService.get_or_create_workspace_settings_by_id(
            current_workspace.workspace_id
        )

        # Create overrides
        overrides = AgentConfigRequest(
            agent_type=agent_type, model=model, endpoint=endpoint, runner_type=runner_type
        )

        # Generate config preview
        from app.models.user_settings import AgentFactoryConfig

        factory_config = AgentFactoryConfig.from_user_settings(settings, overrides)

        return {
            "agent_type": factory_config.agent_type,
            "model": factory_config.model,
            "endpoint": factory_config.endpoint,
            "runner_type": factory_config.runner_type,
            "backup_providers": [provider.dict() for provider in factory_config.backup_providers],
            "generation_config": factory_config.generation_config,
        }
    except Exception as e:
        logger.error(f"Error previewing agent config: {e}")
        raise HTTPException(status_code=500, detail="Internal server error") from e
