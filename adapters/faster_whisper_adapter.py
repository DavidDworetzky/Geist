"""Optional local Whisper STT adapter powered by faster-whisper (CTranslate2)."""

from typing import Any

import numpy as np

from adapters.inert_adapter import InertAdapter
from adapters.local_whisper_adapter import normalize_whisper_language
from adapters.shared_model_cache import SharedModel, get_shared_model


DEFAULT_FASTER_WHISPER_MODEL = "large-v3-turbo"


class FasterWhisperAdapter(InertAdapter):
    """Run OpenAI Whisper models locally via the optional ``faster-whisper`` runtime."""

    def __init__(
        self,
        model: str = DEFAULT_FASTER_WHISPER_MODEL,
        device: str | None = None,
        compute_type: str = "auto",
        **kwargs: Any,
    ) -> None:
        """Initialize the faster-whisper adapter.

        Args:
            model: Allowlisted faster-whisper model identifier.
            device: Optional compute device override (``cuda`` or ``cpu``).
            compute_type: CTranslate2 compute type (default ``"auto"``).
            **kwargs: Unused extra adapter keyword arguments.
        """
        self.model_id = model
        self.device = device
        self.compute_type = compute_type
        self._shared: SharedModel | None = None

    def enumerate_actions(self) -> list[str]:
        """Return supported adapter actions."""
        return ["transcribe"]

    def _load_model(self) -> Any:
        try:
            from faster_whisper import WhisperModel
        except ImportError as error:
            raise RuntimeError(
                "The faster_whisper STT provider requires the optional "
                "'faster-whisper' package. Install it or select another stt_provider. "
                f"Import failed with: {error}"
            ) from error

        return WhisperModel(self.model_id, device=self.device, compute_type=self.compute_type)

    def load(self) -> None:
        """Load (or reuse) the shared model so failures surface at session setup."""
        if self._shared is not None:
            return

        if self.device is None:
            import torch

            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self._shared = get_shared_model(
            ("faster_whisper", self.model_id, self.device, self.compute_type),
            self._load_model,
        )

    def transcribe(self, audio_data: Any, language: str | None = "auto") -> str:
        """Transcribe mono 16 kHz audio samples.

        Args:
            audio_data: Mono float32 audio array at 16 kHz.
            language: Language code (``"auto"`` or ``None`` for auto-detection).

        Returns:
            Transcribed text string.
        """
        self.load()
        assert self._shared is not None

        audio = np.asarray(audio_data, dtype=np.float32)
        normalized_language = normalize_whisper_language(language)
        with self._shared.lock:
            segments, _info = self._shared.model.transcribe(
                audio, language=normalized_language, beam_size=5
            )
            return " ".join(segment.text.strip() for segment in segments).strip()
