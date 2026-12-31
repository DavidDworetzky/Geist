"""
Speech-to-Text (STT) provider catalog and factory.

Mirrors the TTS provider pattern in app/services/voice_catalog.py: published
metadata for the frontend (including managed artifact install and runtime
readiness), a model-id allowlist, and a string-keyed factory.
"""

from __future__ import annotations

import copy
import importlib.util
import logging
from typing import Any, Protocol

from adapters.local_whisper_adapter import (
    DEFAULT_LOCAL_WHISPER_MODEL,
    LOCAL_WHISPER_ARTIFACT_ID,
)


logger = logging.getLogger(__name__)

DEFAULT_FASTER_WHISPER_MODEL = "large-v3-turbo"
DEFAULT_PARAKEET_MODEL = "nvidia/parakeet-tdt-0.6b-v3"

STT_LANGUAGE_OPTIONS: list[dict[str, str]] = [
    {"code": "auto", "display_name": "Auto-detect"},
    {"code": "en", "display_name": "English"},
    {"code": "es", "display_name": "Spanish"},
    {"code": "fr", "display_name": "French"},
    {"code": "de", "display_name": "German"},
    {"code": "it", "display_name": "Italian"},
    {"code": "pt", "display_name": "Portuguese"},
    {"code": "ja", "display_name": "Japanese"},
    {"code": "zh", "display_name": "Chinese"},
    {"code": "ko", "display_name": "Korean"},
    {"code": "ru", "display_name": "Russian"},
    {"code": "ar", "display_name": "Arabic"},
    {"code": "hi", "display_name": "Hindi"},
    {"code": "nl", "display_name": "Dutch"},
]


class STTAdapter(Protocol):
    """Structural type for STT adapters: anything with a transcribe method."""

    def transcribe(self, audio_data: Any, language: str | None = "auto") -> str: ...


SUPPORTED_STT_PROVIDERS: list[dict[str, Any]] = [
    {
        "provider": "local_whisper",
        "display_name": "Whisper Large v3 Turbo (local)",
        "type": "local",
        "default_model": DEFAULT_LOCAL_WHISPER_MODEL,
        "models": [
            {
                "id": DEFAULT_LOCAL_WHISPER_MODEL,
                "display_name": "Whisper Large v3 Turbo",
                "artifact_id": LOCAL_WHISPER_ARTIFACT_ID,
                "sample_rate": 16000,
                "supports_auto_language": True,
                "languages": STT_LANGUAGE_OPTIONS,
            }
        ],
    },
    {
        "provider": "mms",
        "display_name": "Meta MMS (local)",
        "type": "local",
        "default_model": "facebook/mms-1b-all",
        "models": [
            {
                "id": "facebook/mms-1b-all",
                "display_name": "MMS 1B (multilingual)",
                "sample_rate": 16000,
                "supports_auto_language": False,
                "languages": STT_LANGUAGE_OPTIONS,
            }
        ],
    },
    {
        "provider": "whisper",
        "display_name": "OpenAI Whisper API",
        "type": "api",
        "default_model": "whisper-1",
        "models": [
            {
                "id": "whisper-1",
                "display_name": "Whisper (OpenAI API)",
                "sample_rate": 16000,
                "supports_auto_language": True,
                "languages": STT_LANGUAGE_OPTIONS,
            }
        ],
    },
    {
        "provider": "faster_whisper",
        "display_name": "Whisper (local, faster-whisper)",
        "type": "local",
        "default_model": DEFAULT_FASTER_WHISPER_MODEL,
        "optional_module": "faster_whisper",
        "models": [
            {
                "id": "large-v3-turbo",
                "display_name": "Whisper large-v3-turbo",
                "sample_rate": 16000,
                "supports_auto_language": True,
                "languages": STT_LANGUAGE_OPTIONS,
            },
            {
                "id": "large-v3",
                "display_name": "Whisper large-v3",
                "sample_rate": 16000,
                "supports_auto_language": True,
                "languages": STT_LANGUAGE_OPTIONS,
            },
            {
                "id": "distil-large-v3",
                "display_name": "Distil-Whisper large-v3",
                "sample_rate": 16000,
                "supports_auto_language": True,
                "languages": STT_LANGUAGE_OPTIONS,
            },
            {
                "id": "medium",
                "display_name": "Whisper medium",
                "sample_rate": 16000,
                "supports_auto_language": True,
                "languages": STT_LANGUAGE_OPTIONS,
            },
            {
                "id": "small",
                "display_name": "Whisper small",
                "sample_rate": 16000,
                "supports_auto_language": True,
                "languages": STT_LANGUAGE_OPTIONS,
            },
            {
                "id": "base",
                "display_name": "Whisper base",
                "sample_rate": 16000,
                "supports_auto_language": True,
                "languages": STT_LANGUAGE_OPTIONS,
            },
            {
                "id": "tiny",
                "display_name": "Whisper tiny",
                "sample_rate": 16000,
                "supports_auto_language": True,
                "languages": STT_LANGUAGE_OPTIONS,
            },
        ],
    },
    {
        "provider": "parakeet",
        "display_name": "NVIDIA Parakeet (local)",
        "type": "local",
        "default_model": DEFAULT_PARAKEET_MODEL,
        "optional_module": "nemo",
        "models": [
            {
                "id": DEFAULT_PARAKEET_MODEL,
                "display_name": "Parakeet TDT 0.6B v3",
                "sample_rate": 16000,
                "supports_auto_language": True,
                "languages": STT_LANGUAGE_OPTIONS,
            },
            {
                "id": "nvidia/parakeet-tdt-0.6b-v2",
                "display_name": "Parakeet TDT 0.6B v2",
                "sample_rate": 16000,
                "supports_auto_language": True,
                "languages": STT_LANGUAGE_OPTIONS,
            },
        ],
    },
]


# Optional runtime each local provider needs, with the install hint shown
# when it is missing.
STT_PROVIDER_PACKAGES: dict[str, tuple[str, str]] = {
    "faster_whisper": ("faster_whisper", "faster-whisper"),
    "parakeet": ("nemo", "nemo-toolkit[asr]"),
}


def get_supported_stt_providers() -> list[dict[str, Any]]:
    """Return frontend-consumable metadata for supported STT providers with readiness state.

    Returns:
        List of STT provider descriptors enriched with ``runtime_ready``,
        ``runtime_detail``, and managed ``artifact`` metadata where applicable.
    """
    from app.services.local_models import get_local_model_manager

    manager = get_local_model_manager()
    providers = copy.deepcopy(SUPPORTED_STT_PROVIDERS)
    available: list[dict[str, Any]] = []

    for provider in providers:
        optional_module = provider.pop("optional_module", None)
        provider_ready = True
        provider_detail: str | None = None
        if optional_module:
            provider_ready = importlib.util.find_spec(optional_module) is not None
            if not provider_ready:
                provider_detail = (
                    f"Optional runtime '{optional_module}' is not installed in this environment."
                )

        models: list[dict[str, Any]] = []
        for model in provider.get("models", []):
            artifact_id = model.get("artifact_id")
            if artifact_id:
                status = manager.status(artifact_id)
                if status.get("supported") is False:
                    continue
                model["artifact"] = {
                    key: status.get(key)
                    for key in (
                        "id",
                        "status",
                        "supported",
                        "runtime_ready",
                        "runtime_detail",
                        "license",
                        "license_url",
                    )
                }
                model["runtime_ready"] = bool(
                    status.get("status") == "installed" and status.get("runtime_ready") is True
                )
                model["runtime_detail"] = (
                    status.get("runtime_detail")
                    if status.get("status") == "installed"
                    else "Download this speech model from the Models tab first."
                )
            else:
                model["runtime_ready"] = provider_ready
                model["runtime_detail"] = provider_detail
            models.append(model)

        provider["models"] = models
        if models:
            provider["runtime_ready"] = any(m.get("runtime_ready") is True for m in models)
            provider["runtime_detail"] = (
                None
                if provider["runtime_ready"]
                else (provider_detail or models[0].get("runtime_detail"))
            )
            available.append(provider)

    return available


def default_stt_provider(providers: list[dict[str, Any]] | None = None) -> str:
    """Choose the preferred default STT provider.

    Prefers an installed and runtime-ready managed local Whisper model over MMS.

    Args:
        providers: Optional pre-fetched STT provider list.

    Returns:
        Provider identifier string.
    """
    catalog = providers if providers is not None else get_supported_stt_providers()
    for provider in catalog:
        if provider.get("provider") == "local_whisper" and provider.get("runtime_ready") is True:
            return "local_whisper"
    return "mms"


def allowed_models_for_stt_provider(provider_type: str) -> list[str]:
    """Return the allowlisted model IDs for a given STT provider.

    Args:
        provider_type: STT provider key.

    Returns:
        List of allowed model ID strings.
    """
    for entry in SUPPORTED_STT_PROVIDERS:
        if entry["provider"] == provider_type:
            return [model["id"] for model in entry.get("models", [])]
    return []


def _validate_stt_model(provider_type: str, model: str) -> str:
    """Reject model IDs that are not in the provider's published allowlist.

    Args:
        provider_type: STT provider key.
        model: Client-provided model identifier.

    Returns:
        The validated model identifier.
    """
    allowed = allowed_models_for_stt_provider(provider_type)
    if allowed and model not in allowed:
        raise ValueError(
            f"Model '{model}' is not a supported {provider_type} STT model. "
            f"Supported models: {allowed}"
        )
    return model


def _require_stt_package(provider: str) -> None:
    """Fail at session setup when an optional STT runtime package is missing.

    Args:
        provider: STT provider key.
    """
    package = STT_PROVIDER_PACKAGES.get(provider)
    if package is None:
        return
    module, package_name = package
    if importlib.util.find_spec(module) is None:
        raise RuntimeError(
            f"The {provider} STT provider requires the optional '{module}' package "
            f"({package_name}). Install it or select another stt_provider."
        )


def create_stt_adapter(provider_type: str = "mms", **kwargs: Any) -> STTAdapter:
    """Create an STT adapter for the requested provider.

    Args:
        provider_type: ``"local_whisper"``, ``"mms"``, ``"whisper"``,
            ``"faster_whisper"``, or ``"parakeet"``.
        **kwargs: Provider-specific arguments (``whisper_api_key``, ``stt_model``,
            ``stt_device``, ``default_language``).

    Returns:
        Configured ``STTAdapter`` instance.
    """
    provider = provider_type.lower().replace("-", "_")

    if provider == "local_whisper":
        model = _validate_stt_model(
            "local_whisper", kwargs.get("stt_model") or DEFAULT_LOCAL_WHISPER_MODEL
        )
        from adapters.local_whisper_adapter import TransformersWhisperAdapter

        adapter = TransformersWhisperAdapter(
            model=model,
            artifact_id=LOCAL_WHISPER_ARTIFACT_ID,
            device=kwargs.get("stt_device"),
        )
        adapter.load()
        return adapter
    if provider == "mms":
        from adapters.mms_adapter import MMSAdapter

        return MMSAdapter(default_language=kwargs.get("default_language", "en"))
    if provider == "whisper":
        from adapters.whisper_adapter import WhisperAdapter

        return WhisperAdapter(api_key=kwargs.get("whisper_api_key"))
    if provider == "faster_whisper":
        model = _validate_stt_model(
            "faster_whisper", kwargs.get("stt_model") or DEFAULT_FASTER_WHISPER_MODEL
        )
        _require_stt_package(provider)
        from adapters.faster_whisper_adapter import FasterWhisperAdapter

        faster_whisper = FasterWhisperAdapter(model=model, device=kwargs.get("stt_device"))
        faster_whisper.load()
        return faster_whisper
    if provider == "parakeet":
        model = _validate_stt_model("parakeet", kwargs.get("stt_model") or DEFAULT_PARAKEET_MODEL)
        _require_stt_package(provider)
        from adapters.parakeet_adapter import ParakeetAdapter

        parakeet = ParakeetAdapter(model=model)
        parakeet.load()
        return parakeet

    raise ValueError(f"Unknown STT provider: {provider_type}")
