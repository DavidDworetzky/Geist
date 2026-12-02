import io
import wave
from unittest.mock import Mock, patch

import numpy as np
import pytest

from adapters.whisper_adapter import WhisperAdapter


def test_whisper_encodes_float_samples_as_pcm_wav():
    captured = {}

    def post(url, **kwargs):
        captured["wav"] = kwargs["files"]["file"][1].read()
        return Mock(status_code=200, text="hello")

    with patch("adapters.whisper_adapter.httpx.post", side_effect=post):
        assert WhisperAdapter("test-key").transcribe(np.zeros(1600, dtype=np.float32)) == "hello"
    with wave.open(io.BytesIO(captured["wav"]), "rb") as wav:
        assert (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) == (1, 16000, 2)
        assert wav.getnframes() == 1600


def test_mms_is_lazy_shared_and_offline(monkeypatch):
    from adapters import mms_adapter

    transformers = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(mms_adapter, "_MODEL", None)
    monkeypatch.setattr(mms_adapter, "_PROCESSOR", None)
    processor, model = Mock(), Mock()
    processor.return_value = {}
    processor.decode.return_value = "hello"
    model.return_value.logits = torch.zeros((1, 2, 3))
    with (
        patch.object(
            transformers.AutoProcessor, "from_pretrained", return_value=processor
        ) as load_processor,
        patch.object(
            transformers.Wav2Vec2ForCTC, "from_pretrained", return_value=model
        ) as load_model,
    ):
        first, second = mms_adapter.MMSAdapter(), mms_adapter.MMSAdapter()
        load_model.assert_not_called()
        assert first.transcribe(np.zeros(1600)) == "hello"
        assert second.transcribe(np.zeros(1600)) == "hello"
        load_model.assert_called_once_with("facebook/mms-1b-all", local_files_only=True)
        load_processor.assert_called_once_with("facebook/mms-1b-all", local_files_only=True)
        model.load_adapter.assert_not_called()


def _mms_mocks(torch):
    calls = Mock()
    processor = Mock()
    processor.return_value = {}
    processor.decode.return_value = "hola"
    processor.tokenizer = calls.tokenizer
    model = calls.model
    model.return_value.logits = torch.zeros((1, 2, 3))
    return calls, processor, model


@pytest.fixture
def mms_env(monkeypatch):
    from adapters import mms_adapter

    transformers = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(mms_adapter, "_MODEL", None)
    monkeypatch.setattr(mms_adapter, "_PROCESSOR", None)
    monkeypatch.setattr(mms_adapter, "_ACTIVE_LANGUAGE", None)
    calls, processor, model = _mms_mocks(torch)
    with (
        patch.object(transformers.AutoProcessor, "from_pretrained", return_value=processor),
        patch.object(
            transformers.Wav2Vec2ForCTC, "from_pretrained", return_value=model
        ) as load_model,
    ):
        yield mms_adapter, calls, model, load_model


def test_mms_switch_back_to_english_reloads_english_adapter(mms_env):
    mms_adapter, calls, model, _ = mms_env
    adapter = mms_adapter.MMSAdapter()

    adapter.transcribe(np.zeros(1600), language="es")
    adapter.transcribe(np.zeros(1600), language="en")

    switch_calls = [
        call
        for call in calls.mock_calls
        if call[0] in {"model.load_adapter", "tokenizer.set_target_lang"}
    ]
    assert [(name, args, kwargs) for name, args, kwargs in switch_calls] == [
        ("tokenizer.set_target_lang", ("eng",), {}),
        ("model.load_adapter", ("spa",), {"local_files_only": True}),
        ("tokenizer.set_target_lang", ("spa",), {}),
        ("model.load_adapter", ("eng",), {"local_files_only": True}),
        ("tokenizer.set_target_lang", ("eng",), {}),
    ]
    assert mms_adapter._ACTIVE_LANGUAGE == "eng"


def test_mms_english_without_cached_adapter_reloads_base_checkpoint(mms_env):
    mms_adapter, calls, model, load_model = mms_env
    adapter = mms_adapter.MMSAdapter()
    adapter.transcribe(np.zeros(1600), language="es")

    model.load_adapter.side_effect = OSError("adapter.eng.safetensors not cached")
    adapter.transcribe(np.zeros(1600), language="en")

    assert load_model.call_count == 2
    assert all(call.kwargs == {"local_files_only": True} for call in load_model.call_args_list)
    calls.tokenizer.set_target_lang.assert_called_with("eng")
    assert mms_adapter._ACTIVE_LANGUAGE == "eng"


def test_mms_failed_adapter_load_keeps_tokenizer_on_previous_language(mms_env):
    mms_adapter, calls, model, _ = mms_env
    adapter = mms_adapter.MMSAdapter()
    adapter.transcribe(np.zeros(1600), language="es")

    model.load_adapter.side_effect = OSError("adapter.fra.safetensors not cached")
    with pytest.raises(RuntimeError, match="'fra' is not cached"):
        adapter.transcribe(np.zeros(1600), language="fr")

    assert mms_adapter._ACTIVE_LANGUAGE == "spa"
    calls.tokenizer.set_target_lang.assert_called_with("spa")
    model.load_adapter.side_effect = None
    model.load_adapter.reset_mock()
    adapter.transcribe(np.zeros(1600), language="es")
    model.load_adapter.assert_not_called()


def test_mms_adapter_load_never_retries_without_offline_flag(mms_env):
    mms_adapter, calls, model, _ = mms_env
    adapter = mms_adapter.MMSAdapter()
    model.load_adapter.side_effect = TypeError("unexpected keyword")

    with pytest.raises(TypeError):
        adapter.transcribe(np.zeros(1600), language="es")

    assert all(
        call.kwargs == {"local_files_only": True} for call in model.load_adapter.call_args_list
    )
    assert mms_adapter._MODEL is None
    assert mms_adapter._ACTIVE_LANGUAGE is None
