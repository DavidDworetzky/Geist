"""Local Hugging Face Transformers Whisper STT adapter backed by managed artifacts."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from adapters.inert_adapter import InertAdapter
from adapters.shared_model_cache import SharedModel, get_shared_model
from app.services.local_models import LocalModelManager, get_local_model_manager


logger = logging.getLogger(__name__)

DEFAULT_LOCAL_WHISPER_MODEL = "openai/whisper-large-v3-turbo"
LOCAL_WHISPER_ARTIFACT_ID = "whisper-large-v3-turbo-transformers"
WHISPER_WINDOW_SAMPLES = 30 * 16_000


def normalize_whisper_language(language: str | None) -> str | None:
    """Normalize an STT language parameter for Whisper models.

    Args:
        language: Language code (e.g. "auto", "en", "es-MX", "en_US") or None.

    Returns:
        Normalized ISO-639-1 language code, or None for automatic detection.
    """
    if language is None:
        return None
    cleaned = language.strip().lower()
    if not cleaned or cleaned == "auto":
        return None
    primary = cleaned.replace("_", "-").split("-", 1)[0]
    return primary or None


class TransformersWhisperAdapter(InertAdapter):
    """Run managed local Whisper checkpoints via Hugging Face `transformers`.

    Loads strictly from the managed local artifact directory (`local_files_only=True`)
    so inference never triggers surprise runtime downloads.
    """

    def __init__(
        self,
        model: str = DEFAULT_LOCAL_WHISPER_MODEL,
        *,
        artifact_id: str | None = LOCAL_WHISPER_ARTIFACT_ID,
        device: str | None = None,
        model_manager: LocalModelManager | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the local Transformers Whisper adapter.

        Args:
            model: Model identifier (e.g. ``openai/whisper-large-v3-turbo``).
            artifact_id: Managed artifact identifier in ``LocalModelManager``.
            device: Optional torch device override (``cuda``, ``mps``, ``cpu``).
            model_manager: Optional ``LocalModelManager`` override for testing.
            **kwargs: Unused extra adapter keyword arguments.
        """
        self.model_id = model
        self.artifact_id = artifact_id
        self.device = device
        self._model_manager = model_manager
        self._shared: SharedModel | None = None

    def enumerate_actions(self) -> list[str]:
        """Return supported adapter actions."""
        return ["transcribe"]

    def _resolve_device(self) -> str:
        """Choose the best available torch device when none is explicitly configured."""
        if self.device:
            return self.device
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _resolve_model_path(self) -> Path:
        """Verify and return the installed local snapshot path without downloading."""
        manager = self._model_manager or get_local_model_manager()
        lookup = self.artifact_id or self.model_id
        _, path = manager.require_installed(lookup)
        return path

    def _load_bundle(self, model_path: Path, device: str) -> tuple[Any, Any, Any]:
        """Load the Whisper processor and seq2seq model strictly from local disk."""
        try:
            import torch
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        except ImportError as error:
            raise RuntimeError(
                "Local Whisper STT requires 'transformers' and 'torch' in this Geist environment."
            ) from error

        dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32
        processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            str(model_path),
            local_files_only=True,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        model.to(device)
        model.eval()
        return processor, model, dtype

    def load(self) -> None:
        """Load or reuse the shared local Whisper model so setup errors surface early."""
        if self._shared is not None:
            return
        model_path = self._resolve_model_path()
        device = self._resolve_device()
        self.device = device
        self._shared = get_shared_model(
            ("transformers_whisper", str(model_path), device),
            lambda: self._load_bundle(model_path, device),
        )

    def transcribe(self, audio_data: Any, language: str | None = "auto") -> str:
        """Transcribe mono 16 kHz float32 audio samples using local Whisper.

        Args:
            audio_data: 1D float32 numpy array (or array-like) at 16 kHz.
            language: Language code (``"auto"`` or ``None`` for auto-detection,
                or an ISO-639-1 code like ``"en"`` / ``"es"``).

        Returns:
            Transcribed text string.
        """
        import numpy as np
        import torch

        self.load()
        assert self._shared is not None

        audio = np.asarray(audio_data, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError("Local Whisper input must be mono audio")
        if audio.size == 0:
            return ""

        normalized_language = normalize_whisper_language(language)
        long_form = audio.size > WHISPER_WINDOW_SAMPLES
        with self._shared.lock:
            processor, model, dtype = self._shared.model
            generate_kwargs: dict[str, Any] = {"task": "transcribe"}
            if long_form:
                # The feature extractor truncates to one 30 s window by default;
                # keep every frame and let generate() decode window by window.
                inputs = processor(
                    audio,
                    sampling_rate=16_000,
                    return_tensors="pt",
                    truncation=False,
                    padding="longest",
                    return_attention_mask=True,
                )
                generate_kwargs["attention_mask"] = inputs.attention_mask.to(device=self.device)
                generate_kwargs["return_timestamps"] = True
            else:
                inputs = processor(audio, sampling_rate=16_000, return_tensors="pt")
            input_features = inputs.input_features.to(device=self.device, dtype=dtype)
            if normalized_language is not None:
                generate_kwargs["language"] = normalized_language
            with torch.inference_mode():
                predicted_ids = model.generate(input_features, **generate_kwargs)
            decoded = processor.batch_decode(predicted_ids, skip_special_tokens=True)
            return str(decoded[0]).strip() if decoded else ""
