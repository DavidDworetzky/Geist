"""Tests for RMSVAD, SileroVAD 512-sample remainder buffering, and create_vad."""

from __future__ import annotations

import numpy as np
import pytest

from app.services.vad import RMSVAD, SileroVAD, create_vad


def test_rms_vad_detects_speech_above_threshold() -> None:
    """RMSVAD distinguishes silent and active audio chunks."""
    vad = RMSVAD(threshold=0.05)
    assert vad.is_speech(np.zeros(1600, dtype=np.float32)) is False
    assert vad.is_speech(np.full(1600, 0.2, dtype=np.float32)) is True
    assert vad.is_speech(np.array([], dtype=np.float32)) is False


def test_silero_vad_carries_64_sample_remainder_across_1600_sample_chunks() -> None:
    """1600-sample (100ms @ 16kHz) chunks carry 64-sample remainders without dropping samples."""
    seen_windows: list[np.ndarray] = []

    class FakeSileroModel:
        def __init__(self) -> None:
            self.reset_calls = 0

        def __call__(self, window, sample_rate: int):
            assert sample_rate == 16000
            arr = window.numpy().copy()
            assert len(arr) == 512
            seen_windows.append(arr)

            class _Prob:
                def item(self) -> float:
                    return 0.9 if float(np.mean(arr)) > 5000.0 else 0.1

            return _Prob()

        def reset_states(self) -> None:
            self.reset_calls += 1

    fake_model = FakeSileroModel()
    vad = SileroVAD(threshold=0.5, sample_rate=16000)
    vad._model = fake_model

    # Feed 8 chunks of 1600 samples = 12800 samples total = exactly 25 x 512 windows.
    # Each sample has its unique global index so we can assert zero samples dropped.
    total_samples = 8 * 1600
    full_signal = np.arange(total_samples, dtype=np.float32)

    window_counts_per_chunk: list[int] = []
    for chunk_idx in range(8):
        before = len(seen_windows)
        chunk = full_signal[chunk_idx * 1600 : (chunk_idx + 1) * 1600]
        vad.is_speech(chunk)
        window_counts_per_chunk.append(len(seen_windows) - before)

    # First 7 chunks yield 3 windows each (remainder grows by 64 up to 448);
    # 8th chunk yields 4 windows (448 + 1600 = 2048 = 4 * 512, remainder = 0).
    assert window_counts_per_chunk == [3, 3, 3, 3, 3, 3, 3, 4]
    assert len(seen_windows) == 25
    assert len(vad._remainder) == 0

    reconstructed = np.concatenate(seen_windows)
    assert np.array_equal(reconstructed, full_signal)

    # Partial chunk smaller than 512 is buffered and cleared by reset().
    assert vad.is_speech(np.ones(200, dtype=np.float32)) is False
    assert len(vad._remainder) == 200
    vad.reset()
    assert len(vad._remainder) == 0
    assert fake_model.reset_calls == 1


def test_silero_vad_degrades_to_rms_on_runtime_error() -> None:
    """A runtime error inside Silero permanently falls back to RMS instead of crashing."""

    class BrokenModel:
        def __call__(self, window, sample_rate: int):
            raise RuntimeError("broken tensor op")

    vad = SileroVAD(threshold=0.5, sample_rate=16000, rms_fallback_threshold=0.05)
    vad._model = BrokenModel()

    loud = np.full(1600, 0.25, dtype=np.float32)
    quiet = np.zeros(1600, dtype=np.float32)

    assert vad.is_speech(loud) is True
    assert vad._failed is True
    assert vad.is_speech(quiet) is False


def test_create_vad_auto_falls_back_when_silero_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """create_vad('auto') returns RMSVAD when silero_vad is not installed."""
    monkeypatch.setattr("app.services.vad.importlib.util.find_spec", lambda _name: None)
    vad = create_vad("auto", rms_threshold=0.02)
    assert isinstance(vad, RMSVAD)
    assert vad.threshold == 0.02
