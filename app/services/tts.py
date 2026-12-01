"""
Text-to-Speech (TTS) service abstraction and implementations.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import threading
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, cast

from adapters.shared_model_cache import SharedModel, get_shared_model
from app.services.voice_catalog import (
    DEFAULT_COSYVOICE2_MODEL,
    DEFAULT_KOKORO_TTS_MODEL,
    DEFAULT_QWEN3_TTS_MODEL,
    KOKORO_DEFAULT_VOICE,
    KOKORO_LANG_CODES,
    KOKORO_MLX_ARTIFACT_ID,
    KOKORO_PYTORCH_PROVIDER,
    MAGPIE_ARTIFACT_ID,
    MAGPIE_TTS_MODEL,
    QWEN3_MLX_ARTIFACT_ID,
    SUPPORTED_TTS_PROVIDERS,
    allowed_voices_for_tts_model,
)
from app.services.voice_catalog import (
    get_supported_tts_providers as get_supported_tts_providers,
)


if TYPE_CHECKING:
    import torch

    from agents.architectures.sesame.generator import Generator


logger = logging.getLogger(__name__)


def allowed_models_for_provider(provider_type: str) -> list[str]:
    """Published model ids for a provider, from SUPPORTED_TTS_PROVIDERS."""
    for entry in SUPPORTED_TTS_PROVIDERS:
        if entry["provider"] == provider_type:
            return [model["id"] for model in entry.get("models", [])]
    return []


def _validate_tts_model(provider_type: str, model: str) -> str:
    """
    Reject model ids that are not in the provider's published list.

    The model string is client-controlled and reaches model loaders
    (e.g. from_pretrained), so it must never be an arbitrary repo id or
    filesystem path.
    """
    allowed = allowed_models_for_provider(provider_type)
    if allowed and model not in allowed:
        raise ValueError(
            f"Model '{model}' is not a supported {provider_type} TTS model. "
            f"Supported models: {allowed}"
        )
    return model


class TTSProvider(ABC):
    """Abstract base class for TTS providers."""

    @abstractmethod
    def synthesize(self, text: str, speaker: int = 0) -> torch.Tensor:
        """
        Synthesize speech from text.

        Args:
            text: Text to synthesize
            speaker: Speaker ID (if multi-speaker model)

        Returns:
            torch.Tensor: Audio tensor (1D, mono)
        """
        pass

    @abstractmethod
    def synthesize_streaming(
        self, text: str, speaker: int = 0, chunk_size_ms: int = 100
    ) -> Iterator[bytes]:
        """
        Synthesize speech from text in streaming fashion.

        Args:
            text: Text to synthesize
            speaker: Speaker ID
            chunk_size_ms: Size of audio chunks in milliseconds

        Yields:
            bytes: Audio chunks as PCM bytes
        """
        pass

    @property
    @abstractmethod
    def sample_rate(self) -> int:
        """Get the sample rate of the TTS model."""
        pass


class SesameTTSProvider(TTSProvider):
    """TTS provider using Sesame CSM model."""

    def __init__(self, device: str = "cuda"):
        """
        Initialize Sesame TTS provider.

        Args:
            device: Device to run model on ("cuda" or "cpu")
        """
        self.device = device
        self._generator: Generator | None = None
        self._sample_rate = 24000  # Sesame default
        self.logger = logging.getLogger(__name__)

    def _ensure_initialized(self):
        """Lazy initialization of the generator."""
        if self._generator is None:
            from agents.architectures.sesame.generator import load_csm_1b

            self.logger.info(f"Initializing Sesame CSM TTS on {self.device}")
            self._generator = load_csm_1b(device=self.device)
            self._sample_rate = self._generator.sample_rate

    def synthesize(self, text: str, speaker: int = 0) -> torch.Tensor:
        """
        Synthesize speech from text using Sesame CSM.

        Args:
            text: Text to synthesize
            speaker: Speaker ID (0 for default)

        Returns:
            torch.Tensor: Audio tensor (1D, mono, 24kHz)
        """
        self._ensure_initialized()
        generator = self._generator
        if generator is None:
            raise RuntimeError("Sesame TTS generator failed to initialize")

        try:
            audio = generator.generate(
                text=text,
                speaker=speaker,
                context=[],
                max_audio_length_ms=10000,
                temperature=0.9,
                topk=50,
            )
            return audio
        except Exception as e:
            self.logger.error(f"Sesame TTS synthesis failed: {e}")
            raise

    def synthesize_streaming(
        self, text: str, speaker: int = 0, chunk_size_ms: int = 100
    ) -> Iterator[bytes]:
        """
        Synthesize speech and yield as audio chunks.

        Note: Sesame doesn't support true streaming generation, so we generate the full
        audio and chunk it for streaming playback.

        Args:
            text: Text to synthesize
            speaker: Speaker ID
            chunk_size_ms: Size of audio chunks in milliseconds

        Yields:
            bytes: PCM audio chunks (16-bit signed integers, mono)
        """
        import numpy as np

        # Generate full audio
        audio_tensor = self.synthesize(text, speaker)

        # Convert to numpy and then bytes
        audio_np = audio_tensor.cpu().numpy()

        # Convert float32 to int16 PCM
        audio_int16 = (audio_np * 32767).astype(np.int16)

        # Calculate chunk size in samples
        chunk_samples = int(self._sample_rate * chunk_size_ms / 1000)

        # Yield chunks
        for i in range(0, len(audio_int16), chunk_samples):
            chunk = audio_int16[i : i + chunk_samples]
            yield chunk.tobytes()

    @property
    def sample_rate(self) -> int:
        """Get the sample rate (24kHz for Sesame)."""
        return self._sample_rate


class OpenAITTSProvider(TTSProvider):
    """TTS provider using OpenAI's TTS API."""

    def __init__(self, api_key: str, model: str = "gpt-4o-mini-tts", voice: str = "alloy"):
        """
        Initialize OpenAI TTS provider.

        Args:
            api_key: OpenAI API key
            model: TTS model to use
            voice: Voice to use (alloy, echo, fable, onyx, nova, shimmer)
        """
        self.api_key = api_key
        self.model = model
        self.voice = voice
        self._sample_rate = 24000  # OpenAI TTS default
        self.logger = logging.getLogger(__name__)

        import httpx

        self.client = httpx.Client(timeout=30.0)

    def synthesize(self, text: str, speaker: int = 0) -> torch.Tensor:
        """
        Synthesize speech using OpenAI TTS API.

        Args:
            text: Text to synthesize
            speaker: Ignored for OpenAI (use voice parameter instead)

        Returns:
            torch.Tensor: Audio tensor
        """
        import io

        import torch
        import torchaudio

        url = "https://api.openai.com/v1/audio/speech"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "input": text,
            "voice": self.voice,
            "response_format": "wav",
        }

        response = self.client.post(url, json=payload, headers=headers)

        if response.status_code != 200:
            raise Exception(f"OpenAI TTS failed: {response.status_code} - {response.text}")

        # Load audio from response bytes
        audio_bytes = io.BytesIO(response.content)
        waveform, sample_rate = torchaudio.load(audio_bytes)

        # Convert to mono if stereo
        waveform = torch.mean(waveform, dim=0) if waveform.shape[0] > 1 else waveform.squeeze(0)

        return cast(torch.Tensor, waveform)

    def synthesize_streaming(
        self, text: str, speaker: int = 0, chunk_size_ms: int = 100
    ) -> Iterator[bytes]:
        """
        Synthesize and stream audio chunks.

        Note: OpenAI TTS doesn't support streaming, so we generate and chunk.
        """
        import numpy as np

        audio_tensor = self.synthesize(text, speaker)
        audio_np = audio_tensor.cpu().numpy()
        audio_int16 = (audio_np * 32767).astype(np.int16)

        chunk_samples = int(self._sample_rate * chunk_size_ms / 1000)

        for i in range(0, len(audio_int16), chunk_samples):
            chunk = audio_int16[i : i + chunk_samples]
            yield chunk.tobytes()

    @property
    def sample_rate(self) -> int:
        """Get sample rate."""
        return self._sample_rate


class KokoroMLXTTSProvider(TTSProvider):
    """Pinned Kokoro provider with no synthesis-time downloads."""

    def __init__(
        self,
        model: str = DEFAULT_KOKORO_TTS_MODEL,
        voice: str = KOKORO_DEFAULT_VOICE,
        language: str = "a",
        speed: float = 1.0,
    ) -> None:
        if voice != KOKORO_DEFAULT_VOICE:
            raise ValueError(f"Kokoro only supports the curated {KOKORO_DEFAULT_VOICE} voice")
        if language != "a":
            raise ValueError("Kokoro only supports US English in the initial voice slice")
        if not 0.5 <= speed <= 2.0:
            raise ValueError("Kokoro speed must be between 0.5 and 2.0")
        self.model = model
        self.voice = voice
        self.language = language
        self.speed = speed
        self._sample_rate = 24_000
        self._engine: Any | None = None
        self._voice_path: str | None = None
        self._lock = threading.Lock()

    def _ensure_initialized(self) -> None:
        if self._engine is not None:
            return
        from app.services.local_models import get_local_model_manager

        artifact, path = get_local_model_manager().require_installed(KOKORO_MLX_ARTIFACT_ID)
        if artifact.model_id != self.model:
            raise RuntimeError("Installed Kokoro voice artifact does not match the selected model")
        if importlib.util.find_spec("en_core_web_sm") is None:
            raise RuntimeError(
                "Kokoro's locked English speech assets are missing. Reinstall Geist's voice "
                "extra; runtime downloads are disabled."
            )
        voice_path = path / "voices" / f"{KOKORO_DEFAULT_VOICE}.safetensors"
        if not voice_path.is_file():
            raise RuntimeError("The managed Kokoro artifact is missing the Vera voice weights")
        try:
            from mlx_audio.tts.utils import load_model
        except ImportError as error:
            raise RuntimeError(
                "Kokoro on Apple Silicon requires the optional MLX Audio runtime."
            ) from error
        # Kokoro's upstream config predates MLX Audio's `model_type` field.
        # Supply the architecture explicitly because Geist stores every model
        # under a generic `snapshot` directory.
        self._engine = load_model(path, model_type="kokoro")
        self._voice_path = str(voice_path)

    @staticmethod
    def _result_to_pcm(result: Any) -> tuple[bytes, int]:
        import numpy as np

        audio = getattr(result, "audio", None)
        if audio is None:
            raise RuntimeError("MLX Audio returned a result without audio")
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
        return pcm, int(getattr(result, "sample_rate", 24_000))

    def synthesize_streaming(
        self,
        text: str,
        speaker: int = 0,
        chunk_size_ms: int = 100,
    ) -> Iterator[bytes]:
        del speaker, chunk_size_ms
        with self._lock:
            self._ensure_initialized()
            if self._engine is None or self._voice_path is None:
                raise RuntimeError("Kokoro MLX TTS failed to initialize")
            for result in self._engine.generate(
                text=text,
                voice=self._voice_path,
                speed=self.speed,
                lang_code=self.language,
            ):
                pcm, sample_rate = self._result_to_pcm(result)
                self._sample_rate = sample_rate
                if pcm:
                    yield pcm

    def synthesize(self, text: str, speaker: int = 0) -> torch.Tensor:
        import numpy as np
        import torch

        pcm = b"".join(self.synthesize_streaming(text, speaker))
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        return torch.from_numpy(samples)

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def close(self) -> None:
        with self._lock:
            self._engine = None
            self._voice_path = None


class Qwen3MLXTTSProvider(TTSProvider):
    """Pinned Qwen3 TTS provider using an explicitly installed MLX snapshot."""

    def __init__(
        self,
        model: str = DEFAULT_QWEN3_TTS_MODEL,
        voice: str = "Aiden",
        language: str = "English",
        streaming_interval: float = 0.32,
    ) -> None:
        self.model = model
        self.voice = voice
        self.language = language
        self.streaming_interval = streaming_interval
        self._sample_rate = 24_000
        self._engine: Any | None = None
        self._lock = threading.Lock()

    def _ensure_initialized(self) -> None:
        if self._engine is not None:
            return
        from app.services.local_models import get_local_model_manager

        artifact, path = get_local_model_manager().require_installed(QWEN3_MLX_ARTIFACT_ID)
        if artifact.model_id != self.model:
            raise RuntimeError("Installed Qwen voice artifact does not match the selected model")
        try:
            from mlx_audio.tts.utils import load_model
        except ImportError as error:
            raise RuntimeError(
                "Qwen3 TTS on Apple Silicon requires the optional MLX Audio runtime."
            ) from error
        self._engine = load_model(str(path))

    @staticmethod
    def _result_to_pcm(result: Any) -> tuple[bytes, int]:
        import numpy as np

        audio = getattr(result, "audio", None)
        if audio is None:
            raise RuntimeError("MLX Audio returned a result without audio")
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
        return pcm, int(getattr(result, "sample_rate", 24_000))

    def synthesize_streaming(
        self,
        text: str,
        speaker: int = 0,
        chunk_size_ms: int = 100,
    ) -> Iterator[bytes]:
        del speaker, chunk_size_ms
        with self._lock:
            self._ensure_initialized()
            if self._engine is None:
                raise RuntimeError("Qwen MLX TTS failed to initialize")
            results = self._engine.generate_custom_voice(
                text=text,
                speaker=self.voice,
                language=self.language,
                stream=True,
                streaming_interval=self.streaming_interval,
            )
            for result in results:
                pcm, sample_rate = self._result_to_pcm(result)
                self._sample_rate = sample_rate
                if pcm:
                    yield pcm

    def synthesize(self, text: str, speaker: int = 0) -> torch.Tensor:
        import numpy as np
        import torch

        pcm = b"".join(self.synthesize_streaming(text, speaker))
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        return torch.from_numpy(samples)

    @property
    def sample_rate(self) -> int:
        return self._sample_rate


class MagpieTTSProvider(TTSProvider):
    """Pinned Magpie provider backed by an isolated NeMo-Speech.cpp worker."""

    def __init__(
        self,
        model: str = MAGPIE_TTS_MODEL,
        voice: str = "John",
        language: str = "en-US",
    ) -> None:
        self.model = model
        self.voice = voice
        self.language = language
        self._sample_rate = 22_050
        self._process: Any | None = None

    def _ensure_initialized(self) -> None:
        if self._process is not None:
            return
        from app.services.local_models import (
            get_local_model_manager,
            resolve_nemo_speech_library,
        )
        from app.services.local_tts_process import LocalTTSProcess

        artifact, path = get_local_model_manager().require_installed(MAGPIE_ARTIFACT_ID)
        if artifact.model_id != self.model:
            raise RuntimeError("Installed Magpie artifact does not match the selected model")
        library = resolve_nemo_speech_library()
        if not library:
            raise RuntimeError(
                "NeMo-Speech.cpp's TTS shared library is required for NVIDIA Magpie."
            )
        if getattr(sys, "frozen", False):
            raise RuntimeError(
                "The initial Magpie runtime is supported from the native Geist source "
                "distribution; packaged sidecar wiring is not available yet."
            )

        command = (
            sys.executable,
            "-m",
            "app.services.magpie_tts_worker",
            "--library",
            library,
            "--magpie-model",
            str(path / "magpie" / "magpie_tts_multilingual_357m.v2602.f16.gguf"),
            "--codec-model",
            str(path / "codec" / "nemo_nano_codec_22khz_1.89kbps_21.5fps.decoder.f16.gguf"),
            "--tokenizer-dir",
            str(path / "magpie" / "tokenizer"),
            "--language",
            self.language,
            "--voice",
            self.voice,
        )
        self._process = LocalTTSProcess(command)

    def synthesize_streaming(
        self,
        text: str,
        speaker: int = 0,
        chunk_size_ms: int = 100,
    ) -> Iterator[bytes]:
        del speaker, chunk_size_ms
        self._ensure_initialized()
        if self._process is None:
            raise RuntimeError("Magpie TTS failed to initialize")
        stream = self._process.synthesize(
            {"text": text, "voice": self.voice, "language": self.language}
        )
        try:
            for chunk in stream:
                if self._process.sample_rate:
                    self._sample_rate = int(self._process.sample_rate)
                yield chunk
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()

    def synthesize(self, text: str, speaker: int = 0) -> torch.Tensor:
        import numpy as np
        import torch

        pcm = b"".join(self.synthesize_streaming(text, speaker))
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        return torch.from_numpy(samples)

    def close(self) -> None:
        if self._process is not None:
            self._process.close()
            self._process = None

    @property
    def sample_rate(self) -> int:
        return self._sample_rate


class KokoroPyTorchTTSProvider(TTSProvider):
    """Cross-platform Kokoro-82M provider through the pip ``kokoro`` runtime (CPU/CUDA).

    Lightweight enough for CPU; streams audio per text segment as the
    pipeline produces it. The pipeline is shared across sessions via
    ``adapters.shared_model_cache``.
    """

    def __init__(
        self,
        voice: str = KOKORO_DEFAULT_VOICE,
        language: str = "en",
        speed: float = 1.0,
        device: str | None = None,
    ) -> None:
        """Initialize the PyTorch Kokoro provider with allowlist validation.

        Args:
            voice: Allowlisted Kokoro voice identifier (never a filesystem path or blend).
            language: Supported language code from ``KOKORO_LANG_CODES``.
            speed: Speech speed multiplier in ``[0.5, 2.0]``.
            device: Optional PyTorch device override (e.g. ``"cpu"`` or ``"cuda"``).
        """
        # KPipeline treats voice strings ending in ".pt" as local paths it
        # torch.loads, and comma-separated strings as blends, so only the
        # published voice ids may reach it.
        allowed_voices = allowed_voices_for_tts_model(
            KOKORO_PYTORCH_PROVIDER, DEFAULT_KOKORO_TTS_MODEL
        )
        if voice not in allowed_voices:
            raise ValueError(
                f"Voice '{voice}' is not a supported Kokoro voice. "
                f"Supported voices: {allowed_voices}"
            )
        if language.lower() not in KOKORO_LANG_CODES:
            raise ValueError(
                f"Language '{language}' is not supported by Kokoro. "
                f"Supported languages: {sorted(KOKORO_LANG_CODES)}"
            )
        if not 0.5 <= speed <= 2.0:
            raise ValueError("Kokoro speed must be between 0.5 and 2.0")
        self.voice = voice
        self.language = language.lower()
        self.speed = speed
        self.device = device
        self._shared: SharedModel | None = None
        self._sample_rate = 24000
        self.logger = logging.getLogger(__name__)

    def _load_pipeline(self, lang_code: str) -> Any:
        try:
            from kokoro import KPipeline
        except ImportError as error:
            raise RuntimeError(
                f"The {KOKORO_PYTORCH_PROVIDER} TTS provider requires the optional "
                "'kokoro' package (pip install kokoro==0.9.4). Install it or "
                "select another tts_provider. "
                f"Import failed with: {error}"
            ) from error

        self.logger.info("Initializing Kokoro PyTorch TTS (lang_code=%s)", lang_code)
        return KPipeline(
            lang_code=lang_code, repo_id=DEFAULT_KOKORO_TTS_MODEL, device=self.device
        )

    def _ensure_initialized(self) -> None:
        if self._shared is not None:
            return

        lang_code = KOKORO_LANG_CODES[self.language]
        self._shared = get_shared_model(
            (KOKORO_PYTORCH_PROVIDER, lang_code, self.device),
            lambda: self._load_pipeline(lang_code),
        )

    @staticmethod
    def _segment_audio(item: Any) -> torch.Tensor:
        import numpy as np
        import torch

        audio = getattr(item, "audio", None)
        if audio is None and isinstance(item, tuple | list) and len(item) >= 3:
            audio = item[2]
        if audio is None:
            raise RuntimeError("Kokoro pipeline returned a segment with no audio")
        if isinstance(audio, np.ndarray):
            audio = torch.from_numpy(audio)
        return cast(torch.Tensor, audio.detach().cpu().float().squeeze())

    def _segments(self, text: str) -> Iterator[torch.Tensor]:
        self._ensure_initialized()
        shared = self._shared
        if shared is None:
            raise RuntimeError("Kokoro TTS pipeline failed to initialize")

        # Lock per segment so a slow consumer never stalls other sessions.
        with shared.lock:
            results = iter(shared.model(text, voice=self.voice, speed=self.speed))
        try:
            while True:
                with shared.lock:
                    item = next(results, None)
                if item is None:
                    return
                yield self._segment_audio(item)
        finally:
            close = getattr(results, "close", None)
            if callable(close):
                with shared.lock:
                    close()

    def synthesize(self, text: str, speaker: int = 0) -> torch.Tensor:
        """Synthesize speech from text by concatenating Kokoro segments."""
        del speaker
        import torch

        segments = list(self._segments(text))
        if not segments:
            return torch.zeros(0)
        return torch.cat(segments)

    def synthesize_streaming(
        self, text: str, speaker: int = 0, chunk_size_ms: int = 100
    ) -> Iterator[bytes]:
        """Stream 16-bit mono PCM chunks per Kokoro text segment."""
        del speaker
        import numpy as np

        chunk_samples = int(self._sample_rate * chunk_size_ms / 1000)

        for segment in self._segments(text):
            audio_np = np.clip(segment.numpy(), -1.0, 1.0)
            audio_int16 = (audio_np * 32767).astype(np.int16)
            for i in range(0, len(audio_int16), chunk_samples):
                yield audio_int16[i : i + chunk_samples].tobytes()

    @property
    def sample_rate(self) -> int:
        return self._sample_rate


class CosyVoice2TTSProvider(TTSProvider):
    """Experimental TTS provider using CosyVoice2 with native low-latency streaming.

    Requires the optional ``cosyvoice`` package from the FunAudioLLM/CosyVoice
    repository (intentionally undeclared in ``pyproject.toml``). Because
    CosyVoice2-0.5B is zero-shot, the reference voice comes exclusively from
    server environment variables (``COSYVOICE2_PROMPT_AUDIO`` and
    ``COSYVOICE2_PROMPT_TEXT``), never from client input. Falls back to
    pretrained speaker ids when the loaded model ships any.
    """

    def __init__(
        self,
        model: str = DEFAULT_COSYVOICE2_MODEL,
        voice: str = "default",
        speed: float = 1.0,
        sample_rate: int = 24000,
    ) -> None:
        """Initialize the CosyVoice2 TTS provider.

        Args:
            model: Allowlisted CosyVoice2 model identifier.
            voice: Optional pretrained speaker id when the model ships SFT speakers.
            speed: Speech speed multiplier.
            sample_rate: Fallback output sample rate before engine initialization.
        """
        self.model = model
        self.voice = voice
        self.speed = speed
        self._sample_rate = sample_rate
        self._shared: SharedModel | None = None
        self._prompt_speech: torch.Tensor | None = None
        self._prompt_text: str | None = None
        self.logger = logging.getLogger(__name__)

    def _ensure_initialized(self) -> None:
        if self._shared is not None:
            return

        try:
            from cosyvoice.cli.cosyvoice import CosyVoice2
        except ImportError as error:
            raise RuntimeError(
                "The cosyvoice2 TTS provider requires the optional 'cosyvoice' "
                "package from the FunAudioLLM/CosyVoice repository and is "
                "experimental. Install it or select another tts_provider. "
                f"Import failed with: {error}"
            ) from error

        from huggingface_hub import snapshot_download

        def load_engine() -> Any:
            self.logger.info("Initializing CosyVoice2 TTS: %s", self.model)
            return CosyVoice2(snapshot_download(self.model))

        self._shared = get_shared_model(("cosyvoice2", self.model), load_engine)
        self._sample_rate = int(getattr(self._shared.model, "sample_rate", self._sample_rate))
        self._load_prompt_voice()

    def _load_prompt_voice(self) -> None:
        """Load the server-configured reference voice for zero-shot synthesis."""
        prompt_audio = os.getenv("COSYVOICE2_PROMPT_AUDIO")
        prompt_text = os.getenv("COSYVOICE2_PROMPT_TEXT")
        if not prompt_audio or not prompt_text:
            return

        import torch
        import torchaudio

        waveform, source_rate = torchaudio.load(prompt_audio)
        waveform = torch.mean(waveform, dim=0, keepdim=True)
        if source_rate != 16000:
            waveform = torchaudio.functional.resample(waveform, source_rate, 16000)
        self._prompt_speech = waveform
        self._prompt_text = prompt_text

    def _stream_outputs(self, text: str, stream: bool) -> Iterator[torch.Tensor]:
        self._ensure_initialized()
        shared = self._shared
        if shared is None:
            raise RuntimeError("CosyVoice2 engine failed to initialize")
        engine = shared.model

        with shared.lock:
            if self._prompt_speech is not None and self._prompt_text is not None:
                outputs = iter(
                    engine.inference_zero_shot(
                        text,
                        self._prompt_text,
                        self._prompt_speech,
                        stream=stream,
                        speed=self.speed,
                    )
                )
            else:
                available = []
                if hasattr(engine, "list_available_spks"):
                    available = list(engine.list_available_spks() or [])
                if not available:
                    raise RuntimeError(
                        "CosyVoice2-0.5B has no pretrained speakers; configure "
                        "COSYVOICE2_PROMPT_AUDIO and COSYVOICE2_PROMPT_TEXT with a "
                        "reference voice sample for zero-shot synthesis."
                    )
                spk_id = self.voice if self.voice in available else available[0]
                outputs = iter(engine.inference_sft(text, spk_id, stream=stream, speed=self.speed))

        try:
            while True:
                with shared.lock:
                    output = next(outputs, None)
                if output is None:
                    return
                speech = output["tts_speech"] if isinstance(output, dict) else output
                yield cast("torch.Tensor", speech.detach().cpu().float().squeeze())
        finally:
            close = getattr(outputs, "close", None)
            if callable(close):
                with shared.lock:
                    close()

    def synthesize(self, text: str, speaker: int = 0) -> torch.Tensor:
        """Synthesize speech from text using CosyVoice2."""
        del speaker
        import torch

        segments = list(self._stream_outputs(text, stream=False))
        if not segments:
            return torch.zeros(0)
        return torch.cat(segments)

    def synthesize_streaming(
        self, text: str, speaker: int = 0, chunk_size_ms: int = 100
    ) -> Iterator[bytes]:
        """Stream native incremental PCM chunks from CosyVoice2."""
        del speaker, chunk_size_ms
        import numpy as np

        for segment in self._stream_outputs(text, stream=True):
            audio_np = np.clip(segment.numpy(), -1.0, 1.0)
            audio_int16 = (audio_np * 32767).astype(np.int16)
            yield audio_int16.tobytes()

    @property
    def sample_rate(self) -> int:
        return self._sample_rate


def create_tts_provider(provider_type: str = "sesame", **kwargs) -> TTSProvider:
    """
    Factory function to create TTS provider.

    Args:
        provider_type: Type of provider ("sesame", "openai", "kokoro",
            "kokoro_pytorch", "qwen3", "magpie", or "cosyvoice2")
        **kwargs: Provider-specific arguments

    Returns:
        TTSProvider: Initialized TTS provider
    """
    normalized = provider_type.lower()
    if normalized == "sesame":
        import torch

        device = kwargs.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        return SesameTTSProvider(device=device)
    elif normalized == "openai":
        api_key = kwargs.get("api_key")
        if not api_key:
            raise ValueError("api_key required for OpenAI TTS provider")
        model = _validate_tts_model("openai", kwargs.get("model", "gpt-4o-mini-tts"))
        voice = kwargs.get("voice", "alloy")
        return OpenAITTSProvider(api_key=api_key, model=model, voice=voice)
    elif normalized == "kokoro":
        return KokoroMLXTTSProvider(
            model=_validate_tts_model("kokoro", kwargs.get("model", DEFAULT_KOKORO_TTS_MODEL)),
            voice=kwargs.get("voice", KOKORO_DEFAULT_VOICE),
            language=kwargs.get("language", "a"),
            speed=float(kwargs.get("speed", 1.0)),
        )
    elif normalized == KOKORO_PYTORCH_PROVIDER:
        _validate_tts_model(KOKORO_PYTORCH_PROVIDER, kwargs.get("model", DEFAULT_KOKORO_TTS_MODEL))
        return KokoroPyTorchTTSProvider(
            voice=kwargs.get("voice", KOKORO_DEFAULT_VOICE),
            language=kwargs.get("language", "en"),
            speed=float(kwargs.get("speed", 1.0)),
            device=kwargs.get("device"),
        )
    elif normalized in {"qwen", "qwen3"}:
        return Qwen3MLXTTSProvider(
            model=_validate_tts_model("qwen3", kwargs.get("model", DEFAULT_QWEN3_TTS_MODEL)),
            voice=kwargs.get("voice", "Aiden"),
            language=kwargs.get("language", "English"),
        )
    elif normalized == "magpie":
        return MagpieTTSProvider(
            model=_validate_tts_model("magpie", kwargs.get("model", MAGPIE_TTS_MODEL)),
            voice=kwargs.get("voice", "John"),
            language=kwargs.get("language", "en-US"),
        )
    elif normalized == "cosyvoice2":
        return CosyVoice2TTSProvider(
            model=_validate_tts_model("cosyvoice2", kwargs.get("model", DEFAULT_COSYVOICE2_MODEL)),
            voice=kwargs.get("voice", "default"),
            speed=float(kwargs.get("speed", 1.0)),
            sample_rate=int(kwargs.get("sample_rate", 24000)),
        )
    else:
        raise ValueError(f"Unknown TTS provider: {provider_type}")
