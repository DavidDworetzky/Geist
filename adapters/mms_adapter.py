"""Meta MMS speech-to-text adapter with ISO-639-1 to ISO-639-3 language routing."""

from __future__ import annotations

import logging
import threading
from typing import Any

from adapters.inert_adapter import InertAdapter


logger = logging.getLogger(__name__)

_MODEL_LOCK = threading.Lock()
_MODEL: Any = None
_PROCESSOR: Any = None
_ACTIVE_LANGUAGE: str | None = None

# ISO-639-1 (two-letter) -> ISO-639-3 (three-letter) codes used by Meta MMS.
ISO639_1_TO_3: dict[str, str] = {
    "ar": "ara",
    "cs": "ces",
    "da": "dan",
    "de": "deu",
    "el": "ell",
    "en": "eng",
    "es": "spa",
    "fi": "fin",
    "fr": "fra",
    "he": "heb",
    "hi": "hin",
    "id": "ind",
    "it": "ita",
    "ja": "jpn",
    "ko": "kor",
    "nl": "nld",
    "no": "nob",
    "pl": "pol",
    "pt": "por",
    "ru": "rus",
    "sv": "swe",
    "th": "tha",
    "tr": "tur",
    "uk": "ukr",
    "vi": "vie",
    "zh": "cmn",
}

ISO639_3_TO_1: dict[str, str] = {iso3: iso1 for iso1, iso3 in ISO639_1_TO_3.items()}


def resolve_mms_language(language: str | None, *, fallback: str = "eng") -> str:
    """Resolve an STT language code to a three-letter ISO-639-3 code for MMS.

    Args:
        language: Requested language (e.g. ``"auto"``, ``"en"``, ``"es-ES"``, ``"spa"``).
        fallback: Fallback language used when ``language`` is ``"auto"`` or empty.

    Returns:
        Three-letter ISO-639-3 language code suitable for Meta MMS.
    """
    raw = (language or "").strip().lower()
    if not raw or raw == "auto":
        raw = (fallback or "eng").strip().lower()
    primary = raw.replace("_", "-").split("-", 1)[0]
    if primary in ISO639_1_TO_3:
        return ISO639_1_TO_3[primary]
    if len(primary) == 3 and primary.isalpha():
        return primary
    raise ValueError(f"Unsupported MMS language code: {language}")


class MMSAdapter(InertAdapter):
    """Adapter for Meta's MMS multilingual Speech-to-Text model."""

    def __init__(self, default_language: str = "en", **kwargs: Any) -> None:
        """Initialize the MMS adapter.

        Args:
            default_language: Default language used when ``language="auto"`` is requested.
            **kwargs: Unused extra adapter keyword arguments.
        """
        self.model_id = "facebook/mms-1b-all"
        self.default_language = default_language

    def enumerate_actions(self) -> list[str]:
        """Return supported adapter actions."""
        return ["transcribe"]

    def transcribe(self, audio_data: Any, language: str | None = "auto") -> str:
        """Transcribe mono 16 kHz float32 audio samples using Meta MMS.

        Args:
            audio_data: Mono float32 audio array at 16 kHz.
            language: Language code (ISO-639-1, ISO-639-3, or ``"auto"``).

        Returns:
            Transcribed text string.
        """
        import torch
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        global _MODEL, _PROCESSOR, _ACTIVE_LANGUAGE
        target_lang = resolve_mms_language(language, fallback=self.default_language)
        # MMS is expensive and mutable (language adapters). Share one
        # instance, serialize inference, and never download on a recording path.
        with _MODEL_LOCK:
            if _MODEL is None:
                try:
                    processor = AutoProcessor.from_pretrained(self.model_id, local_files_only=True)
                    # The base checkpoint already contains English weights.
                    # Passing target_lang invokes an additional adapter loader
                    # that does not inherit from_pretrained's offline flag.
                    model = Wav2Vec2ForCTC.from_pretrained(self.model_id, local_files_only=True)
                except OSError as error:
                    raise RuntimeError(
                        "MMS speech recognition is not cached. Download it first with "
                        "uv run python scripts/download_models.py --voice_model mms-1b-all"
                    ) from error
                processor.tokenizer.set_target_lang("eng")
                model.eval()
                _PROCESSOR, _MODEL = processor, model
                _ACTIVE_LANGUAGE = "eng"

            if target_lang != _ACTIVE_LANGUAGE:
                _PROCESSOR.tokenizer.set_target_lang(target_lang)
                if target_lang != "eng" and hasattr(_MODEL, "load_adapter"):
                    try:
                        _MODEL.load_adapter(target_lang, local_files_only=True)
                    except TypeError:
                        _MODEL.load_adapter(target_lang)
                    except OSError as error:
                        raise RuntimeError(
                            f"MMS language adapter '{target_lang}' is not cached locally."
                        ) from error
                _ACTIVE_LANGUAGE = target_lang

            inputs = _PROCESSOR(audio_data, sampling_rate=16_000, return_tensors="pt")
            with torch.inference_mode():
                outputs = _MODEL(**inputs).logits
            ids = torch.argmax(outputs, dim=-1)[0]
            return str(_PROCESSOR.decode(ids))
