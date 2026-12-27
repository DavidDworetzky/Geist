import os
from dataclasses import dataclass


@dataclass
class EnvironmentConfig:
    openai_key: str | None
    twilio_key: str | None
    twilio_sid: str | None
    twilio_source: str | None
    voice_stt_provider: str
    voice_tts_provider: str
    gemini_api_key: str | None


def operator_credentials_available(workspace_id: int | None = None) -> bool:
    """Only Personal may inherit process-wide provider credentials."""
    from app.models.database.geist_user import (
        DEFAULT_WORKSPACE_KEY,
        bound_profile,
        get_root_workspace,
    )

    owner = bound_profile()
    if owner is not None:
        return owner.workspace_key == DEFAULT_WORKSPACE_KEY and workspace_id in (None, owner.workspace_id)
    return workspace_id is None or workspace_id == get_root_workspace().workspace_id


def provider_setting(name: str) -> str | None:
    if operator_credentials_available():
        return os.getenv(name)
    if name in ("OPENAI_API_KEY", "GEMINI_API_KEY"):
        from app.services.provider_credentials import ProviderCredentialService

        provider = "openai" if name == "OPENAI_API_KEY" else "gemini"
        return ProviderCredentialService.resolve_provider_api_key(provider)
    return None


def load_environment() -> EnvironmentConfig:
    openai_key = provider_setting("OPENAI_API_KEY")
    twilio_key = provider_setting("TWILIO_TOKEN")
    twilio_sid = provider_setting("TWILIO_SID")
    twilio_source = provider_setting("TWILIO_SOURCE")
    gemini_api_key = provider_setting("GEMINI_API_KEY")

    # Voice configuration
    voice_stt_provider = os.getenv("VOICE_STT_PROVIDER", "mms")  # Default to local MMS
    voice_tts_provider = os.getenv("VOICE_TTS_PROVIDER", "sesame")  # Default to local Sesame

    return EnvironmentConfig(
        openai_key=openai_key,
        twilio_key=twilio_key,
        twilio_sid=twilio_sid,
        twilio_source=twilio_source,
        voice_stt_provider=voice_stt_provider,
        voice_tts_provider=voice_tts_provider,
        gemini_api_key=gemini_api_key,
    )


def load_environment_dictionary() -> dict[str, str]:
    env_config = load_environment()
    entries = {
        "openai_key": env_config.openai_key,
        "twilio_key": env_config.twilio_key,
        "twilio_sid": env_config.twilio_sid,
        "twilio_source": env_config.twilio_source,
        "voice_stt_provider": env_config.voice_stt_provider,
        "voice_tts_provider": env_config.voice_tts_provider,
        "gemini_api_key": env_config.gemini_api_key,
    }
    return {key: value for key, value in entries.items() if value is not None}
