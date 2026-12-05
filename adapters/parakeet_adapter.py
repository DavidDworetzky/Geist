"""Optional local NVIDIA Parakeet ASR adapter powered by NeMo."""

from typing import Any

import numpy as np

from adapters.inert_adapter import InertAdapter
from adapters.shared_model_cache import SharedModel, get_shared_model


DEFAULT_PARAKEET_MODEL = "nvidia/parakeet-tdt-0.6b-v3"


class ParakeetAdapter(InertAdapter):
    """Run NVIDIA Parakeet ASR models locally via the optional NeMo toolkit."""

    def __init__(self, model: str = DEFAULT_PARAKEET_MODEL, **kwargs: Any) -> None:
        """Initialize the Parakeet adapter.

        Args:
            model: Allowlisted Parakeet model identifier.
            **kwargs: Unused extra adapter keyword arguments.
        """
        self.model_id = model
        self._shared: SharedModel | None = None

    def enumerate_actions(self) -> list[str]:
        """Return supported adapter actions."""
        return ["transcribe"]

    def _load_model(self) -> Any:
        try:
            import nemo.collections.asr as nemo_asr
        except ImportError as error:
            raise RuntimeError(
                "The parakeet STT provider requires the optional "
                "'nemo-toolkit[asr]' package. Install it or select another stt_provider. "
                f"Import failed with: {error}"
            ) from error

        model = nemo_asr.models.ASRModel.from_pretrained(model_name=self.model_id)
        model.eval()
        return model

    def load(self) -> None:
        """Load (or reuse) the shared model so failures surface at session setup."""
        if self._shared is None:
            self._shared = get_shared_model(("parakeet", self.model_id), self._load_model)

    @staticmethod
    def _extract_text(result: Any) -> str:
        """Extract plain transcript text from NeMo's version-dependent return shape."""
        if isinstance(result, tuple):
            result = result[0]
        if isinstance(result, list):
            if not result:
                return ""
            result = result[0]
        text = getattr(result, "text", result)
        return str(text).strip()

    def transcribe(self, audio_data: Any, language: str | None = "auto") -> str:
        """Transcribe mono 16 kHz audio samples.

        Args:
            audio_data: Mono float32 audio array at 16 kHz.
            language: Optional language hint (Parakeet auto-detects supported languages).

        Returns:
            Transcribed text string.
        """
        del language
        self.load()
        assert self._shared is not None

        audio = np.asarray(audio_data, dtype=np.float32)
        with self._shared.lock:
            outputs = self._shared.model.transcribe([audio])
        return self._extract_text(outputs)
