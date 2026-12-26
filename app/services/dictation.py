"""Dictation transcription helper supporting local and API STT providers."""

import io
import wave

from fastapi import HTTPException

from app.environment import provider_setting
from app.services.stt import create_stt_adapter


MAX_DICTATION_BYTES = 16000 * 2 * 120 + 44


def transcribe_dictation(
    audio: bytes,
    provider: str,
    *,
    stt_model: str | None = None,
    stt_language: str = "auto",
) -> str:
    """Validate and transcribe a mono 16 kHz WAV dictation recording.

    Args:
        audio: Raw WAV file bytes.
        provider: STT provider identifier (e.g. ``"mms"``, ``"local_whisper"``, ``"whisper"``).
        stt_model: Optional allowlisted model identifier for the chosen STT provider.
        stt_language: Language code or ``"auto"`` for automatic detection.

    Returns:
        Transcribed text string.
    """
    try:
        with wave.open(io.BytesIO(audio), "rb") as recording:
            if (
                recording.getnchannels() != 1
                or recording.getsampwidth() != 2
                or recording.getframerate() != 16000
                or recording.getnframes() > 16000 * 120
            ):
                raise ValueError("Unsupported recording format")
            frames = recording.readframes(recording.getnframes())
            if not frames or len(frames) != recording.getnframes() * 2:
                raise ValueError("Empty recording")
    except (wave.Error, EOFError, ValueError) as error:
        raise HTTPException(
            400, "Dictation requires a mono 16 kHz WAV recording up to two minutes."
        ) from error

    if provider == "whisper":
        from adapters.whisper_adapter import WhisperAdapter

        api_key = provider_setting("OPENAI_API_KEY")
        if not api_key:
            raise HTTPException(503, "Set OPENAI_API_KEY on the server to use Whisper dictation.")
        if stt_language and stt_language != "auto":
            return WhisperAdapter(api_key=api_key).transcribe(audio, language=stt_language)
        return WhisperAdapter(api_key=api_key).transcribe(audio)

    import numpy as np

    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    adapter = create_stt_adapter(provider_type=provider, stt_model=stt_model)
    return adapter.transcribe(samples, language=stt_language)
