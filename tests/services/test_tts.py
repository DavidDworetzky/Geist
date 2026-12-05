"""Unit tests for text-to-speech provider wiring."""

from pathlib import Path
from types import SimpleNamespace

import pytest


np = pytest.importorskip("numpy")

from adapters.shared_model_cache import SharedModel, clear_shared_models
from app.services.tts import (
    DEFAULT_COSYVOICE2_MODEL,
    DEFAULT_KOKORO_TTS_MODEL,
    DEFAULT_QWEN3_TTS_MODEL,
    KOKORO_DEFAULT_VOICE,
    KOKORO_PYTORCH_PROVIDER,
    MAGPIE_TTS_MODEL,
    CosyVoice2TTSProvider,
    KokoroMLXTTSProvider,
    KokoroPyTorchTTSProvider,
    MagpieTTSProvider,
    Qwen3MLXTTSProvider,
    create_tts_provider,
    get_supported_tts_providers,
)


@pytest.fixture(autouse=True)
def _isolated_model_cache():
    clear_shared_models()
    yield
    clear_shared_models()


class FakeModelManager:
    def status(self, artifact_id):
        return {
            "id": artifact_id,
            "status": "not_installed",
            "supported": True,
            "runtime_ready": False,
            "runtime_detail": "Runtime missing",
            "license": "test",
            "license_url": "https://example.com/license",
        }


def test_supported_tts_providers_include_curated_local_voice_models(monkeypatch):
    monkeypatch.setattr(
        "app.services.local_models.get_local_model_manager",
        lambda: FakeModelManager(),
    )

    providers = get_supported_tts_providers()
    kokoro = next(provider for provider in providers if provider["provider"] == "kokoro")
    qwen3 = next(provider for provider in providers if provider["provider"] == "qwen3")
    magpie = next(provider for provider in providers if provider["provider"] == "magpie")

    assert kokoro["default_model"] == DEFAULT_KOKORO_TTS_MODEL
    assert kokoro["models"][0]["voices"] == [{"id": KOKORO_DEFAULT_VOICE, "display_name": "Vera"}]
    assert kokoro["models"][0]["languages"] == [{"code": "a", "display_name": "English (US)"}]
    assert kokoro["models"][0]["streaming_mode"] == "sentence_buffered_pcm"

    assert qwen3["default_model"] == DEFAULT_QWEN3_TTS_MODEL
    assert qwen3["type"] == "local"
    assert len(qwen3["models"]) == 1
    assert qwen3["models"][0]["voices"] == [{"id": "Aiden", "display_name": "Aiden"}]
    assert qwen3["models"][0]["languages"] == [{"code": "English", "display_name": "English"}]
    assert qwen3["models"][0]["artifact"]["runtime_ready"] is False

    assert magpie["default_model"] == MAGPIE_TTS_MODEL
    assert len(magpie["models"]) == 1
    assert magpie["models"][0]["voices"] == [{"id": "John", "display_name": "John"}]


def test_create_tts_provider_builds_qwen_mlx_without_loading_model():
    provider = create_tts_provider("qwen3", voice="Aiden", language="English")

    assert isinstance(provider, Qwen3MLXTTSProvider)
    assert provider.model == DEFAULT_QWEN3_TTS_MODEL
    assert provider.voice == "Aiden"
    assert provider.language == "English"
    assert provider._engine is None


def test_create_tts_provider_builds_vera_kokoro_without_loading_model():
    provider = create_tts_provider("kokoro")

    assert isinstance(provider, KokoroMLXTTSProvider)
    assert provider.model == DEFAULT_KOKORO_TTS_MODEL
    assert provider.voice == KOKORO_DEFAULT_VOICE
    assert provider.language == "a"
    assert provider._engine is None


def test_kokoro_provider_streams_pcm_using_only_managed_voice_path():
    calls = []

    class FakeEngine:
        def generate(self, **kwargs):
            calls.append(kwargs)
            return iter(
                [
                    SimpleNamespace(
                        audio=np.array([-1.0, 0.0, 1.0], dtype=np.float32),
                        sample_rate=24_000,
                    )
                ]
            )

    provider = KokoroMLXTTSProvider(speed=1.1)
    provider._engine = FakeEngine()
    provider._voice_path = "/managed/voices/af_heart.safetensors"

    chunks = list(provider.synthesize_streaming("Hello David, this is Vera."))

    assert np.frombuffer(chunks[0], dtype=np.int16).tolist() == [-32767, 0, 32767]
    assert calls == [
        {
            "text": "Hello David, this is Vera.",
            "voice": "/managed/voices/af_heart.safetensors",
            "speed": 1.1,
            "lang_code": "a",
        }
    ]


def test_kokoro_provider_rejects_unmanaged_voice():
    with pytest.raises(ValueError, match="only supports the curated af_heart"):
        create_tts_provider("kokoro", voice="../other-voice")


def test_kokoro_provider_fails_before_misaki_can_download_missing_assets(monkeypatch):
    class FakeModelManager:
        def require_installed(self, artifact_id):
            assert artifact_id == "kokoro-82m-bf16-mlx"
            return SimpleNamespace(model_id=DEFAULT_KOKORO_TTS_MODEL), Path("/managed/kokoro")

    monkeypatch.setattr(
        "app.services.local_models.get_local_model_manager",
        lambda: FakeModelManager(),
    )
    monkeypatch.setattr(
        "app.services.tts.importlib.util.find_spec",
        lambda module: None if module == "en_core_web_sm" else object(),
    )
    provider = KokoroMLXTTSProvider()

    with pytest.raises(RuntimeError, match="runtime downloads are disabled"):
        provider._ensure_initialized()


def test_qwen_mlx_provider_streams_pcm_from_custom_voice_api():
    calls = []

    class FakeEngine:
        def generate_custom_voice(self, **kwargs):
            calls.append(kwargs)
            return iter(
                [
                    SimpleNamespace(
                        audio=np.array([-1.0, 0.0, 1.0], dtype=np.float32),
                        sample_rate=24_000,
                    )
                ]
            )

    provider = Qwen3MLXTTSProvider(streaming_interval=0.32)
    provider._engine = FakeEngine()

    chunks = list(provider.synthesize_streaming("hello"))

    assert len(chunks) == 1
    assert np.frombuffer(chunks[0], dtype=np.int16).tolist() == [-32767, 0, 32767]
    assert calls == [
        {
            "text": "hello",
            "speaker": "Aiden",
            "language": "English",
            "stream": True,
            "streaming_interval": 0.32,
        }
    ]


def test_create_tts_provider_builds_magpie_without_starting_worker():
    provider = create_tts_provider("magpie")

    assert isinstance(provider, MagpieTTSProvider)
    assert provider.model == MAGPIE_TTS_MODEL
    assert provider.voice == "John"
    assert provider.language == "en-US"
    assert provider._process is None


def test_create_tts_provider_rejects_unlisted_local_model():
    with pytest.raises(ValueError, match="not a supported qwen3 TTS model"):
        create_tts_provider("qwen3", model="attacker/arbitrary-hf-repo")


def test_create_tts_provider_rejects_unlisted_openai_model():
    with pytest.raises(ValueError, match="not a supported openai TTS model"):
        create_tts_provider("openai", api_key="k", model="../local/path")


def test_magpie_updates_rate_before_first_pcm_and_closes_abandoned_stream():
    closed = []

    def synthesize(request):
        try:
            yield b"pcm"
        finally:
            closed.append(True)

    provider = MagpieTTSProvider()
    provider._process = SimpleNamespace(sample_rate=48000, synthesize=synthesize)
    stream = provider.synthesize_streaming("hello")
    assert next(stream) == b"pcm"
    assert provider.sample_rate == 48000
    stream.close()
    assert closed == [True]


def test_supported_tts_providers_include_kokoro_pytorch_and_cosyvoice2_metadata(monkeypatch):
    monkeypatch.setattr(
        "app.services.local_models.get_local_model_manager",
        lambda: FakeModelManager(),
    )

    providers = get_supported_tts_providers()
    names = {provider["provider"] for provider in providers}

    # Bare "kokoro" stays reserved for the managed MLX artifact alongside "kokoro_pytorch".
    assert "kokoro" in names
    assert KOKORO_PYTORCH_PROVIDER in names
    kokoro_pytorch = next(p for p in providers if p["provider"] == KOKORO_PYTORCH_PROVIDER)
    assert kokoro_pytorch["type"] == "local"
    assert kokoro_pytorch["default_model"] == DEFAULT_KOKORO_TTS_MODEL
    kokoro_model = kokoro_pytorch["models"][0]
    assert kokoro_model["supports_streaming"] is True
    assert kokoro_model["streaming_mode"] == "segment_streaming"
    assert any(voice["id"] == KOKORO_DEFAULT_VOICE for voice in kokoro_model["voices"])
    assert not any(lang["code"] in {"ja", "zh"} for lang in kokoro_model["languages"])

    cosyvoice2 = next(p for p in providers if p["provider"] == "cosyvoice2")
    assert cosyvoice2["type"] == "local"
    assert cosyvoice2["default_model"] == DEFAULT_COSYVOICE2_MODEL
    assert cosyvoice2["models"][0]["streaming_mode"] == "native"


def test_create_tts_provider_builds_kokoro_pytorch_without_loading_model():
    provider = create_tts_provider(
        KOKORO_PYTORCH_PROVIDER, voice="am_adam", language="en-gb", speed=1.2, device="cpu"
    )

    assert isinstance(provider, KokoroPyTorchTTSProvider)
    assert provider.voice == "am_adam"
    assert provider.language == "en-gb"
    assert provider.speed == 1.2
    assert provider._shared is None
    assert provider.sample_rate == 24000


def test_bare_kokoro_id_stays_reserved_for_mlx_provider():
    assert isinstance(create_tts_provider("kokoro"), KokoroMLXTTSProvider)
    assert isinstance(create_tts_provider(KOKORO_PYTORCH_PROVIDER), KokoroPyTorchTTSProvider)


@pytest.mark.parametrize(
    "voice",
    [
        "/etc/x.pt",
        "../voices/af_heart.pt",
        "af_heart.pt",
        "af_heart,af_bella",
        "hexgrad/Kokoro-82M/voices/af_heart",
        "unknown_voice",
    ],
)
def test_kokoro_pytorch_rejects_voices_outside_allowlist(voice):
    with pytest.raises(ValueError, match="not a supported Kokoro voice"):
        create_tts_provider(KOKORO_PYTORCH_PROVIDER, voice=voice)


def test_kokoro_pytorch_rejects_unsupported_language_and_speed():
    with pytest.raises(ValueError, match="not supported by Kokoro"):
        create_tts_provider(KOKORO_PYTORCH_PROVIDER, language="xx")
    with pytest.raises(ValueError, match="speed"):
        create_tts_provider(KOKORO_PYTORCH_PROVIDER, speed=10.0)
    with pytest.raises(ValueError, match="speed"):
        create_tts_provider(KOKORO_PYTORCH_PROVIDER, speed=0.1)


def test_create_tts_provider_rejects_unlisted_kokoro_pytorch_model():
    with pytest.raises(ValueError, match="not a supported kokoro_pytorch TTS model"):
        create_tts_provider(KOKORO_PYTORCH_PROVIDER, model="attacker/arbitrary-hf-repo")


def test_kokoro_pytorch_missing_package_raises_friendly_error(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def failing_import(name, *args, **kwargs):
        if name == "kokoro":
            raise ImportError("No module named 'kokoro'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", failing_import)
    provider = KokoroPyTorchTTSProvider()
    with pytest.raises(RuntimeError, match="kokoro"):
        provider._ensure_initialized()


class _FakeKokoroResult:
    def __init__(self, audio):
        self.audio = audio


class _FakeKokoroPipeline:
    def __init__(self):
        self.voices = []
        self.closed = False

    def __call__(self, text, voice, speed):
        torch = pytest.importorskip("torch")
        self.voices.append(voice)
        try:
            yield _FakeKokoroResult(torch.ones(250) * 0.5)
            yield (None, None, torch.ones(100) * 0.25)
        finally:
            self.closed = True


def test_kokoro_pytorch_streams_pcm_per_segment():
    pytest.importorskip("torch")
    provider = KokoroPyTorchTTSProvider()
    provider._shared = SharedModel(model=_FakeKokoroPipeline())
    provider._sample_rate = 1000

    chunks = list(provider.synthesize_streaming("hello", chunk_size_ms=100))

    # First segment (250 samples) -> 100+100+50; second (100) -> one chunk
    assert [len(chunk) for chunk in chunks] == [200, 200, 100, 200]
    assert provider._shared.model.voices == ["af_heart"]


def test_kokoro_pytorch_synthesize_concatenates_segments():
    pytest.importorskip("torch")
    provider = KokoroPyTorchTTSProvider()
    provider._shared = SharedModel(model=_FakeKokoroPipeline())

    audio = provider.synthesize("hello")
    assert audio.shape[0] == 350


def test_kokoro_pytorch_pipeline_is_shared_across_sessions(monkeypatch):
    pytest.importorskip("torch")
    loads = []

    def fake_load(self, lang_code):
        loads.append(lang_code)
        return _FakeKokoroPipeline()

    monkeypatch.setattr(KokoroPyTorchTTSProvider, "_load_pipeline", fake_load)
    first = KokoroPyTorchTTSProvider(voice="af_heart")
    second = KokoroPyTorchTTSProvider(voice="am_adam")
    british = KokoroPyTorchTTSProvider(voice="bf_emma", language="en-gb")
    for provider in (first, second, british):
        provider.synthesize("hello")

    assert first._shared is second._shared
    assert loads == ["a", "b"]


def test_kokoro_pytorch_closes_underlying_generator_on_early_stop():
    pytest.importorskip("torch")
    pipeline = _FakeKokoroPipeline()
    provider = KokoroPyTorchTTSProvider()
    provider._shared = SharedModel(model=pipeline)
    provider._sample_rate = 1000

    stream = provider.synthesize_streaming("hello", chunk_size_ms=100)
    assert len(next(stream)) == 200
    stream.close()
    assert pipeline.closed is True


def test_create_tts_provider_rejects_unlisted_cosyvoice2_model():
    with pytest.raises(ValueError, match="not a supported cosyvoice2 TTS model"):
        create_tts_provider("cosyvoice2", model="attacker/arbitrary-hf-repo")


def test_cosyvoice2_missing_package_raises_friendly_error(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def failing_import(name, *args, **kwargs):
        if name == "cosyvoice" or name.startswith("cosyvoice."):
            raise ImportError("No module named 'cosyvoice'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", failing_import)
    provider = CosyVoice2TTSProvider()
    with pytest.raises(RuntimeError, match="cosyvoice2"):
        provider._ensure_initialized()


def test_cosyvoice2_streams_native_chunks_with_sft_speaker():
    torch = pytest.importorskip("torch")

    class FakeCosyVoiceEngine:
        sample_rate = 24000

        def list_available_spks(self):
            return ["default"]

        def inference_sft(self, text, spk_id, stream, speed):
            assert stream is True
            yield {"tts_speech": torch.ones(1, 240) * 0.5}
            yield {"tts_speech": torch.ones(1, 120) * 0.25}

    provider = CosyVoice2TTSProvider()
    provider._shared = SharedModel(model=FakeCosyVoiceEngine())

    chunks = list(provider.synthesize_streaming("hello"))

    assert [len(chunk) for chunk in chunks] == [480, 240]


def test_cosyvoice2_uses_zero_shot_when_prompt_voice_configured():
    torch = pytest.importorskip("torch")

    class FakeCosyVoiceEngine:
        sample_rate = 24000

        def inference_zero_shot(self, text, prompt_text, prompt_speech, stream, speed):
            assert prompt_text == "reference transcript"
            yield {"tts_speech": torch.ones(1, 100) * 0.5}

    provider = CosyVoice2TTSProvider()
    provider._shared = SharedModel(model=FakeCosyVoiceEngine())
    provider._prompt_speech = torch.zeros(1, 16000)
    provider._prompt_text = "reference transcript"

    audio = provider.synthesize("hello")
    assert audio.shape[0] == 100


def test_cosyvoice2_ignores_client_prompt_kwargs_and_uses_server_env_only(monkeypatch):
    monkeypatch.delenv("COSYVOICE2_PROMPT_AUDIO", raising=False)
    monkeypatch.delenv("COSYVOICE2_PROMPT_TEXT", raising=False)

    provider = create_tts_provider(
        "cosyvoice2",
        prompt_audio="/etc/passwd",
        prompt_text="client injected",
    )

    assert isinstance(provider, CosyVoice2TTSProvider)
    assert provider._prompt_speech is None
    assert provider._prompt_text is None


def test_cosyvoice2_without_speakers_or_prompt_raises_actionable_error():
    pytest.importorskip("torch")

    class FakeCosyVoiceEngine:
        def list_available_spks(self):
            return []

    provider = CosyVoice2TTSProvider()
    provider._shared = SharedModel(model=FakeCosyVoiceEngine())

    with pytest.raises(RuntimeError, match="COSYVOICE2_PROMPT_AUDIO"):
        provider.synthesize("hello")
