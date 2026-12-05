"""
Voice activity detection (VAD) providers for the voice pipeline.

Two implementations: a Silero VAD neural model (optional 'silero-vad'
package) and the original RMS energy threshold. The "auto" factory mode
prefers Silero and falls back to RMS when the package is not installed.
"""

from __future__ import annotations

import importlib.util
import logging
from abc import ABC, abstractmethod
from typing import Any

import numpy as np


logger = logging.getLogger(__name__)

# Silero VAD consumes fixed-size windows: 512 samples at 16kHz, 256 at 8kHz.
SILERO_WINDOW_SIZES = {16000: 512, 8000: 256}


class VADProvider(ABC):
    """Abstract base class for voice activity detectors."""

    @abstractmethod
    def is_speech(self, audio_chunk: np.ndarray) -> bool:
        """Return True if the chunk (float32 mono, [-1, 1]) contains speech."""

    def reset(self) -> None:
        """Reset any streaming state between utterances/sessions."""
        return


class RMSVAD(VADProvider):
    """Energy-threshold VAD (the original behavior)."""

    def __init__(self, threshold: float = 0.01) -> None:
        """Initialize the RMS energy detector.

        Args:
            threshold: Minimum RMS amplitude considered speech.
        """
        self.threshold = threshold

    def is_speech(self, audio_chunk: np.ndarray) -> bool:
        """Return True when the chunk's RMS energy exceeds ``self.threshold``."""
        audio = np.asarray(audio_chunk, dtype=np.float32)
        if audio.size == 0:
            return False
        rms = float(np.sqrt(np.mean(audio**2)))
        return rms > self.threshold


class SileroVAD(VADProvider):
    """Neural VAD using the Silero VAD model (optional 'silero-vad' package).

    Buffers leftover samples across ``is_speech()`` calls so non-multiples of
    512 samples (such as 1600-sample / 100ms chunks at 16kHz) never drop
    samples or break window alignment.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        sample_rate: int = 16000,
        rms_fallback_threshold: float = 0.01,
    ) -> None:
        """Initialize the Silero VAD detector.

        Args:
            threshold: Speech probability threshold in [0, 1].
            sample_rate: Audio sample rate (16000 or 8000 Hz).
            rms_fallback_threshold: RMS threshold used if Silero fails at runtime.
        """
        if sample_rate not in SILERO_WINDOW_SIZES:
            raise ValueError(
                f"Silero VAD supports sample rates {sorted(SILERO_WINDOW_SIZES)}, got {sample_rate}"
            )
        self.threshold = threshold
        self.sample_rate = sample_rate
        self.window_size = SILERO_WINDOW_SIZES[sample_rate]
        self._model: Any = None
        self._fallback = RMSVAD(threshold=rms_fallback_threshold)
        self._failed = False
        self._remainder = np.array([], dtype=np.float32)

    def load(self) -> None:
        """Load the model; raises RuntimeError if 'silero-vad' is not installed."""
        if self._model is not None:
            return

        try:
            from silero_vad import load_silero_vad
        except ImportError as error:
            raise RuntimeError(
                "The silero VAD provider requires the optional 'silero-vad' "
                "package. Install it or select vad_provider=rms. "
                f"Import failed with: {error}"
            ) from error

        self._model = load_silero_vad()

    def is_speech(self, audio_chunk: np.ndarray) -> bool:
        """Evaluate complete fixed-size Silero windows, carrying any remainder forward.

        Args:
            audio_chunk: Mono float32 samples in [-1, 1].

        Returns:
            True if any evaluated window meets or exceeds ``self.threshold``.
        """
        if self._failed:
            return self._fallback.is_speech(audio_chunk)

        try:
            import torch

            self.load()

            audio = np.asarray(audio_chunk, dtype=np.float32).reshape(-1)
            combined = np.concatenate((self._remainder, audio)) if self._remainder.size else audio
            if len(combined) < self.window_size:
                self._remainder = combined.copy()
                return False

            num_windows = len(combined) // self.window_size
            consumed = num_windows * self.window_size
            self._remainder = combined[consumed:].copy()

            max_prob = 0.0
            for index in range(num_windows):
                start = index * self.window_size
                window = torch.from_numpy(combined[start : start + self.window_size])
                prob = float(self._model(window, self.sample_rate).item())
                max_prob = max(max_prob, prob)

            return max_prob >= self.threshold
        except Exception as error:
            # Includes torch RuntimeErrors (shape/dtype/device): a broken VAD
            # must degrade, not end the live voice session.
            logger.error("Silero VAD inference failed, falling back to RMS: %s", error)
            self._failed = True
            self._remainder = np.array([], dtype=np.float32)
            return self._fallback.is_speech(audio_chunk)

    def reset(self) -> None:
        """Clear carried remainder samples and reset Silero's recurrent state."""
        self._remainder = np.array([], dtype=np.float32)
        if self._model is not None:
            try:
                self._model.reset_states()
            except Exception as error:
                logger.debug("Silero VAD reset failed: %s", error)


def create_vad(
    provider: str = "auto",
    rms_threshold: float = 0.01,
    silero_threshold: float = 0.5,
    sample_rate: int = 16000,
) -> VADProvider:
    """Create a VAD provider instance.

    Args:
        provider: ``"silero"``, ``"rms"``, or ``"auto"`` (prefers Silero when
            the package is installed, otherwise falls back to RMS).
        rms_threshold: RMS energy threshold for RMSVAD or Silero fallback.
        silero_threshold: Probability threshold for SileroVAD.
        sample_rate: Audio sample rate in Hz.

    Returns:
        Configured ``VADProvider`` instance.
    """
    normalized = provider.lower()

    if normalized == "rms":
        return RMSVAD(threshold=rms_threshold)

    if normalized == "silero":
        silero = SileroVAD(
            threshold=silero_threshold,
            sample_rate=sample_rate,
            rms_fallback_threshold=rms_threshold,
        )
        silero.load()
        return silero

    if normalized == "auto":
        if importlib.util.find_spec("silero_vad") is not None:
            silero = SileroVAD(
                threshold=silero_threshold,
                sample_rate=sample_rate,
                rms_fallback_threshold=rms_threshold,
            )
            try:
                silero.load()
                return silero
            except Exception as error:
                logger.warning("Silero VAD failed to load; using RMS energy VAD: %s", error)
        else:
            logger.info("silero-vad not installed; using RMS energy VAD")
        return RMSVAD(threshold=rms_threshold)

    raise ValueError(f"Unknown VAD provider: {provider}")
