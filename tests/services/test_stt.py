"""Tests for managed local STT artifacts, STT adapters, catalog readiness, and i18n routing."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from adapters.local_whisper_adapter import (
    DEFAULT_LOCAL_WHISPER_MODEL,
    LOCAL_WHISPER_ARTIFACT_ID,
    TransformersWhisperAdapter,
    normalize_whisper_language,
)
from adapters.mms_adapter import resolve_mms_language
from adapters.shared_model_cache import clear_shared_models
from app.services.local_models import CURATED_LOCAL_ARTIFACTS, LocalModelManager
from app.services.stt import (
    create_stt_adapter,
    default_stt_provider,
    get_supported_stt_providers,
)


FAKE_WEIGHT = b"{}"
CURATED_WHISPER = next(a for a in CURATED_LOCAL_ARTIFACTS if a.id == LOCAL_WHISPER_ARTIFACT_ID)


def _manager_with_fake_whisper_pins(model_home: Path) -> LocalModelManager:
    """Manager whose Whisper artifact pins the fake snapshot's tiny primary weight."""
    fake_whisper = dataclasses.replace(
        CURATED_WHISPER,
        primary_weight_size_bytes=len(FAKE_WEIGHT),
        primary_weight_sha256=hashlib.sha256(FAKE_WEIGHT).hexdigest(),
    )
    artifacts = tuple(
        fake_whisper if artifact.id == LOCAL_WHISPER_ARTIFACT_ID else artifact
        for artifact in CURATED_LOCAL_ARTIFACTS
    )
    return LocalModelManager(model_home=model_home, artifacts=artifacts)


def _install_fake_whisper_snapshot(manager: LocalModelManager) -> Path:
    """Create a valid local Whisper snapshot directory inside ``manager``."""
    artifact = manager.get_artifact(LOCAL_WHISPER_ARTIFACT_ID)
    target = manager._artifact_path(artifact)
    target.mkdir(parents=True, exist_ok=True)
    for filename in (
        "config.json",
        "preprocessor_config.json",
        "tokenizer.json",
        "model.safetensors",
    ):
        (target / filename).write_bytes(b"{}")
    (target / ".geist-artifact.json").write_text(
        json.dumps(
            {
                "version": 1,
                "artifact_id": artifact.id,
                "repo_id": artifact.repo_id,
                "revision": artifact.revision,
                "components": [],
            }
        ),
        encoding="utf-8",
    )
    return target


def test_curated_local_stt_artifact_excluded_from_llm_catalog(tmp_path: Path) -> None:
    """Curated local Whisper STT artifact appears under modality='stt' and never 'llm'."""
    manager = LocalModelManager(model_home=tmp_path)
    llm_ids = {item["id"] for item in manager.list_artifacts(modality="llm")}
    stt_items = manager.list_artifacts(modality="stt")
    stt_ids = {item["id"] for item in stt_items}

    assert LOCAL_WHISPER_ARTIFACT_ID not in llm_ids
    assert LOCAL_WHISPER_ARTIFACT_ID in stt_ids
    whisper = next(item for item in stt_items if item["id"] == LOCAL_WHISPER_ARTIFACT_ID)
    assert whisper["model_id"] == DEFAULT_LOCAL_WHISPER_MODEL
    assert whisper["runtime"] == "transformers_whisper"
    assert any(a.id == LOCAL_WHISPER_ARTIFACT_ID for a in CURATED_LOCAL_ARTIFACTS)


def test_local_whisper_snapshot_verification_detects_missing_files(tmp_path: Path) -> None:
    """Incomplete local Whisper snapshots fail verification and stay not_installed."""
    manager = _manager_with_fake_whisper_pins(tmp_path)
    target = _install_fake_whisper_snapshot(manager)
    assert manager.status(LOCAL_WHISPER_ARTIFACT_ID)["status"] == "installed"

    (target / "model.safetensors").unlink()
    assert manager.status(LOCAL_WHISPER_ARTIFACT_ID)["status"] == "not_installed"


def test_transformers_whisper_adapter_requires_installed_artifact(tmp_path: Path) -> None:
    """Local Whisper refuses to download on demand when artifact is not installed."""
    manager = LocalModelManager(model_home=tmp_path)
    adapter = TransformersWhisperAdapter(model_manager=manager)
    with pytest.raises(RuntimeError, match="not installed"):
        adapter.load()


def test_transformers_whisper_adapter_local_files_only_and_language_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Local Whisper loads strictly with local_files_only=True and routes auto vs explicit language."""
    clear_shared_models()
    manager = _manager_with_fake_whisper_pins(tmp_path)
    model_path = _install_fake_whisper_snapshot(manager)

    fake_features = MagicMock()
    fake_features.to.return_value = fake_features
    fake_processor = MagicMock()
    fake_processor.return_value = MagicMock(input_features=fake_features)
    fake_processor.batch_decode.return_value = ["hola mundo"]

    fake_model = MagicMock()
    fake_model.generate.return_value = [[1, 2, 3]]

    from_pretrained_processor = MagicMock(return_value=fake_processor)
    from_pretrained_model = MagicMock(return_value=fake_model)

    import transformers

    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", from_pretrained_processor)
    monkeypatch.setattr(
        transformers.AutoModelForSpeechSeq2Seq, "from_pretrained", from_pretrained_model
    )

    adapter = TransformersWhisperAdapter(device="cpu", model_manager=manager)
    audio = np.zeros(1600, dtype=np.float32)

    assert adapter.transcribe(audio, language="auto") == "hola mundo"
    from_pretrained_processor.assert_called_once_with(str(model_path), local_files_only=True)
    assert from_pretrained_model.call_args.kwargs["local_files_only"] is True
    assert "language" not in fake_model.generate.call_args.kwargs

    assert adapter.transcribe(audio, language="es-MX") == "hola mundo"
    assert fake_model.generate.call_args.kwargs["language"] == "es"
    # Cached via shared_model_cache: second transcribe does not reload weights.
    assert from_pretrained_model.call_count == 1
    clear_shared_models()


def test_curated_whisper_primary_weight_is_pinned_to_revision() -> None:
    """Values match the Hugging Face LFS metadata for model.safetensors at the pinned revision."""
    assert CURATED_WHISPER.revision == "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
    assert CURATED_WHISPER.primary_weight == "model.safetensors"
    assert CURATED_WHISPER.primary_weight_size_bytes == 1_617_824_864
    assert (
        CURATED_WHISPER.primary_weight_sha256
        == "542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1"
    )


def test_local_whisper_snapshot_rejects_tampered_primary_weight(tmp_path: Path) -> None:
    manager = _manager_with_fake_whisper_pins(tmp_path)
    target = _install_fake_whisper_snapshot(manager)
    artifact = manager.get_artifact(LOCAL_WHISPER_ARTIFACT_ID)
    assert LocalModelManager._verify_snapshot(artifact, target) == artifact.revision

    (target / "model.safetensors").write_bytes(b"[]")
    with pytest.raises(ValueError, match="SHA-256"):
        LocalModelManager._verify_snapshot(artifact, target)
    (target / "model.safetensors").write_bytes(b"{}{}")
    with pytest.raises(ValueError, match="unexpected size"):
        LocalModelManager._verify_snapshot(artifact, target, verify_weights=False)


@pytest.mark.parametrize(
    "seconds,expected_frames,long_form",
    [(10, 3000, False), (45, 4500, True), (120, 12000, True)],
)
def test_local_whisper_transcribes_audio_past_thirty_seconds(
    seconds: int, expected_frames: int, long_form: bool
) -> None:
    """Clips over 30 s reach generate() untruncated and use long-form decoding."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from adapters.shared_model_cache import SharedModel

    feature_extractor = transformers.WhisperFeatureExtractor()
    processor = MagicMock(side_effect=feature_extractor)
    processor.batch_decode.return_value = [" full transcript "]
    model = MagicMock()
    model.generate.return_value = [[1, 2, 3]]

    adapter = TransformersWhisperAdapter(device="cpu")
    adapter._shared = SharedModel(model=(processor, model, torch.float32))
    audio = np.zeros(seconds * 16_000, dtype=np.float32)

    assert adapter.transcribe(audio, language="en") == "full transcript"
    features = model.generate.call_args.args[0]
    kwargs = model.generate.call_args.kwargs
    assert features.shape[-1] == expected_frames
    assert kwargs["language"] == "en"
    if long_form:
        assert kwargs["return_timestamps"] is True
        assert kwargs["attention_mask"].shape[-1] == expected_frames
        assert processor.call_args.kwargs["truncation"] is False
    else:
        assert "attention_mask" not in kwargs


def test_default_stt_provider_prefers_installed_local_whisper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catalog defaults to mms until local_whisper is installed and runtime_ready."""
    manager = _manager_with_fake_whisper_pins(tmp_path)
    monkeypatch.setattr("app.services.local_models.get_local_model_manager", lambda: manager)

    before = get_supported_stt_providers()
    assert default_stt_provider(before) == "mms"
    local_before = next(p for p in before if p["provider"] == "local_whisper")
    assert local_before["runtime_ready"] is False

    _install_fake_whisper_snapshot(manager)
    monkeypatch.setattr(
        "app.services.local_models.local_artifact_runtime_status",
        lambda _artifact: (True, None),
    )

    after = get_supported_stt_providers()
    assert default_stt_provider(after) == "local_whisper"
    local_after = next(p for p in after if p["provider"] == "local_whisper")
    assert local_after["runtime_ready"] is True


def test_stt_model_allowlist_and_optional_runtime_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rejects non-allowlisted model IDs and missing optional packages cleanly."""
    with pytest.raises(ValueError, match="not a supported faster_whisper STT model"):
        create_stt_adapter("faster_whisper", stt_model="evil/custom-repo")

    monkeypatch.setattr("app.services.stt.importlib.util.find_spec", lambda _name: None)
    with pytest.raises(RuntimeError, match="optional 'faster_whisper' package"):
        create_stt_adapter("faster_whisper", stt_model="large-v3-turbo")

    with pytest.raises(RuntimeError, match="optional 'nemo' package"):
        create_stt_adapter("parakeet")


def test_language_normalization_and_mms_iso_mapping() -> None:
    """ISO-639-1 and ISO-639-3 codes normalize accurately for Whisper and MMS."""
    assert normalize_whisper_language("auto") is None
    assert normalize_whisper_language(None) is None
    assert normalize_whisper_language("en-US") == "en"
    assert normalize_whisper_language("es_MX") == "es"

    assert resolve_mms_language("en") == "eng"
    assert resolve_mms_language("es-ES") == "spa"
    assert resolve_mms_language("fr") == "fra"
    assert resolve_mms_language("deu") == "deu"
    assert resolve_mms_language("auto") == "eng"
    assert resolve_mms_language("auto", fallback="es") == "spa"
    with pytest.raises(ValueError, match="Unsupported MMS language"):
        resolve_mms_language("invalid123")
