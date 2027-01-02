"""Focused tests for Geist's managed local-model store."""

from __future__ import annotations

import errno
import hashlib
import io
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.services import local_models
from app.services.local_models import (
    CURATED_LOCAL_ARTIFACTS,
    DOWNLOAD_DISK_RESERVE_BYTES,
    InsufficientStorageError,
    LocalModelArtifact,
    LocalModelComponent,
    LocalModelManager,
    LocalModelShard,
    default_model_home,
    local_artifact_supported,
)


MODEL_BYTES = b"GGUF" + b"test-model"


def _artifact(**overrides) -> LocalModelArtifact:
    values = {
        "id": "test-q4",
        "model_id": "test/model",
        "display_name": "Test Q4",
        "format": "gguf",
        "backend": "llama_server",
        "filename": "test-q4.gguf",
        "repo_id": "test/model-gguf",
        "revision": "immutable-revision",
        "sha256": hashlib.sha256(MODEL_BYTES).hexdigest(),
        "size_bytes": len(MODEL_BYTES),
        "quantization": "Q4_K_M",
    }
    values.update(overrides)
    return LocalModelArtifact(**values)


def _mlx_artifact(**overrides) -> LocalModelArtifact:
    values = {
        "id": "test-mlx",
        "model_id": "meta-llama/Test-MLX",
        "display_name": "Test MLX",
        "format": "snapshot",
        "backend": "mlx_llama",
        "filename": "snapshot",
        "repo_id": "meta-llama/Test-MLX",
        "revision": "a" * 40,
        "allow_patterns": ("*.json", "*.safetensors"),
        "requires_auth": True,
    }
    values.update(overrides)
    return LocalModelArtifact(**values)


def test_qwen3_8_uses_pinned_platform_artifacts(tmp_path: Path):
    artifacts = {
        item.backend: item
        for item in CURATED_LOCAL_ARTIFACTS
        if item.model_id == "Qwen/Qwen3.8-27B"
    }

    mlx = artifacts["mlx_llama"]
    assert mlx.id == "qwen3.8-27b-4bit-mlx"
    assert mlx.repo_id == "mlx-community/Qwen3.8-27B-4bit"
    assert mlx.revision == "3e6447f082e89cc7f0bc6e5441afd38dfce760ff"
    assert mlx.quantization == "4-bit"
    assert local_artifact_supported(mlx, system="Darwin", machine="arm64") is True
    assert local_artifact_supported(mlx, system="Linux", machine="x86_64") is False

    gguf = artifacts["llama_server"]
    assert gguf.id == "qwen3.8-27b-q4-k-m-gguf"
    assert gguf.repo_id == "ggml-org/Qwen3.8-27B-GGUF"
    assert gguf.revision == "0669b98607d47046c7c2b3f801011d54a08cfccf"
    assert gguf.filename == "Qwen3.8-27B-Q4_K_M.gguf"
    assert gguf.size_bytes == 18_973_870_432
    assert gguf.sha256 == "31629f53165ab6a7dad8c9847dcfd1fdf55829dac1e6e748f4a68581b0033d34"
    assert gguf.quantization == "Q4_K_M"
    runtime = tmp_path / "runtime"
    server = runtime / "cpu" / "llama-server"
    server.parent.mkdir(parents=True)
    server.write_bytes(b"binary")
    server.chmod(0o755)
    assert (
        local_artifact_supported(
            gguf,
            system="Linux",
            machine="x86_64",
            environment={
                "GEIST_LLAMA_RUNTIME_ROOT": str(runtime),
                "GEIST_LLAMA_ACCELERATION": "cpu",
            },
        )
        is True
    )
    assert local_artifact_supported(gguf, system="Darwin", machine="arm64") is False


def test_muse_glimmer_uses_pinned_platform_artifacts(tmp_path: Path):
    expected_specs = (
        (
            "meta-models/Muse-Glimmer-1.5-30B",
            {
                "id": "muse-glimmer-1.5-30b-4bit-mlx",
                "repo_id": "mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit",
                "revision": "1ede117ae1ba2dc0b9fa8bc840bf5bd809d6b607",
                "size_bytes": 19_542_740_241,
                "quantization": "4-bit",
            },
            {
                "id": "muse-glimmer-1.5-30b-int4-q4-k-gguf",
                "repo_id": "meta-models/Muse-Glimmer-1.5-30B-GGUF",
                "revision": "916bf4e6737f6e99751310a7d4c569f21da516aa",
                "filename": "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                "size_bytes": 15_686_273_440,
                "sha256": "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91",
                "quantization": "Q4_K",
            },
        ),
        (
            "meta-models/Muse-Glimmer-30B",
            {
                "id": "muse-glimmer-30b-4bit-mlx",
                "repo_id": "mlx-community/Muse-Glimmer-30B-4bit",
                "revision": "3e7677d7a40d348a3daba263a2b1c0aa41910710",
                "size_bytes": 19_443_246_692,
                "quantization": "4-bit",
            },
            {
                "id": "muse-glimmer-30b-q4-k-m-gguf",
                "repo_id": "meta-models/Muse-Glimmer-30B-GGUF",
                "revision": "b44f1072cf75e918a1b82a3a17b45c4389b076e7",
                "filename": "Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf",
                "size_bytes": 16_756_683_904,
                "sha256": "4cc57c0f51040a226e5a72cc47b7613f7772950e460a665f7083de89f183f60e",
                "quantization": "Q4_K_M",
            },
        ),
    )

    runtime = tmp_path / "runtime"
    server = runtime / "cpu" / "llama-server"
    server.parent.mkdir(parents=True, exist_ok=True)
    server.write_bytes(b"binary")
    server.chmod(0o755)

    for model_id, expected_mlx, expected_gguf in expected_specs:
        by_backend: dict[str, list[LocalModelArtifact]] = {}
        for item in CURATED_LOCAL_ARTIFACTS:
            if item.model_id == model_id:
                by_backend.setdefault(item.backend, []).append(item)
        assert {backend: len(items) for backend, items in by_backend.items()} == {
            "mlx_llama": 1,
            "llama_server": 1,
        }

        mlx = by_backend["mlx_llama"][0]
        assert mlx.id == expected_mlx["id"]
        assert mlx.repo_id == expected_mlx["repo_id"]
        assert mlx.revision == expected_mlx["revision"]
        assert mlx.size_bytes == expected_mlx["size_bytes"]
        assert mlx.quantization == expected_mlx["quantization"]
        assert mlx.license == "Apache-2.0"
        assert mlx.supports_tool_calling is True
        assert mlx.allow_patterns == ("*.json", "*.jinja", "*.safetensors")
        assert local_artifact_supported(mlx, system="Darwin", machine="arm64") is True
        assert local_artifact_supported(mlx, system="Linux", machine="x86_64") is False

        gguf = by_backend["llama_server"][0]
        assert gguf.id == expected_gguf["id"]
        assert gguf.repo_id == expected_gguf["repo_id"]
        assert gguf.revision == expected_gguf["revision"]
        assert gguf.filename == expected_gguf["filename"]
        assert gguf.size_bytes == expected_gguf["size_bytes"]
        assert gguf.sha256 == expected_gguf["sha256"]
        assert gguf.quantization == expected_gguf["quantization"]
        assert gguf.license == "Apache-2.0"
        assert gguf.supports_tool_calling is True
        assert (
            local_artifact_supported(
                gguf,
                system="Linux",
                machine="x86_64",
                environment={
                    "GEIST_LLAMA_RUNTIME_ROOT": str(runtime),
                    "GEIST_LLAMA_ACCELERATION": "cpu",
                },
            )
            is True
        )
        assert local_artifact_supported(gguf, system="Darwin", machine="arm64") is False


def test_linux_gguf_is_unsupported_without_a_llama_runtime(tmp_path: Path):
    gguf = next(
        artifact for artifact in CURATED_LOCAL_ARTIFACTS if artifact.backend == "llama_server"
    )

    assert (
        local_artifact_supported(
            gguf,
            system="Linux",
            machine="x86_64",
            environment={"GEIST_LLAMA_RUNTIME_ROOT": str(tmp_path / "missing")},
        )
        is False
    )


def test_model_lookup_prefers_the_platform_supported_artifact(tmp_path, managers):
    mlx = _mlx_artifact(model_id="Qwen/Qwen3.8-27B")
    gguf = _artifact(
        id="test-qwen-gguf",
        model_id="Qwen/Qwen3.8-27B",
        repo_id="test/qwen-gguf",
    )
    manager = LocalModelManager(
        tmp_path,
        artifacts=(mlx, gguf),
        artifact_support=lambda artifact: artifact.backend == "llama_server",
    )
    managers.append(manager)

    assert manager.find_artifact("Qwen/Qwen3.8-27B") == gguf


def test_voice_catalog_exposes_one_platform_specific_artifact_per_runtime():
    kokoro = next(item for item in CURATED_LOCAL_ARTIFACTS if item.id == "kokoro-82m-bf16-mlx")
    qwen = next(
        item for item in CURATED_LOCAL_ARTIFACTS if item.id == "qwen3-tts-0.6b-customvoice-mlx-6bit"
    )
    magpie = next(item for item in CURATED_LOCAL_ARTIFACTS if item.runtime == "nemo_speech")

    assert kokoro.revision == "a71e4d38b236d968966a2002c4c895dbd12b1c3c"
    assert kokoro.modality == "tts"
    assert kokoro.default_voice == "af_heart"
    assert kokoro.allow_patterns == (
        "config.json",
        "kokoro-v1_0.safetensors",
        "voices/af_heart.safetensors",
    )
    assert kokoro.sha256 is None
    assert (
        kokoro.primary_weight_sha256
        == "4e9ecdf03b8b6cf906070390237feda473dc13327cb8d56a43deaa374c02acd8"
    )
    assert local_artifact_supported(kokoro, system="Darwin", machine="arm64") is True
    assert local_artifact_supported(kokoro, system="Linux", machine="x86_64") is False

    assert qwen.revision == "7dc92af14613355896fcab13b268c19ede233139"
    assert qwen.modality == "tts"
    assert qwen.default_voice == "Aiden"
    assert qwen.primary_weight == "model.safetensors"
    assert qwen.primary_weight_size_bytes == 1_146_758_090
    assert qwen.sha256 is None
    assert (
        qwen.primary_weight_sha256
        == "77f20155cf00cc7cbafeb6f51863e27bda9051603557d815f0f24e95a5a79513"
    )
    assert local_artifact_supported(qwen, system="Darwin", machine="arm64") is True
    assert local_artifact_supported(qwen, system="Linux", machine="x86_64") is False

    assert magpie.modality == "tts"
    assert magpie.default_voice == "John"
    assert len(magpie.components) == 3
    assert local_artifact_supported(magpie, system="Linux", machine="x86_64") is True
    assert local_artifact_supported(magpie, system="Darwin", machine="arm64") is False


def test_qwen_tts_snapshot_requires_nested_audio_tokenizer(tmp_path):
    artifact = _mlx_artifact(
        id="test-qwen-tts",
        validation_profile="qwen_tts_mlx",
        primary_weight="model.safetensors",
        primary_weight_size_bytes=4,
        primary_weight_sha256=hashlib.sha256(b"test").hexdigest(),
    )
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    for relative in (
        "config.json",
        "model.safetensors",
        "vocab.json",
        "merges.txt",
        "speech_tokenizer/config.json",
    ):
        path = snapshot / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test")
    LocalModelManager._write_directory_manifest(artifact, snapshot)

    with pytest.raises(ValueError, match="speech_tokenizer/model.safetensors"):
        LocalModelManager._verify_snapshot(artifact, snapshot)

    (snapshot / "speech_tokenizer" / "model.safetensors").write_bytes(b"test")
    assert LocalModelManager._verify_snapshot(artifact, snapshot) == artifact.revision


def test_kokoro_snapshot_requires_only_curated_vera_voice(tmp_path):
    artifact = _mlx_artifact(
        id="test-kokoro-tts",
        validation_profile="kokoro_tts_mlx",
        primary_weight="kokoro-v1_0.safetensors",
        primary_weight_size_bytes=4,
        primary_weight_sha256=hashlib.sha256(b"test").hexdigest(),
    )
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    for relative in ("config.json", "kokoro-v1_0.safetensors"):
        (snapshot / relative).write_bytes(b"test")
    LocalModelManager._write_directory_manifest(artifact, snapshot)

    with pytest.raises(ValueError, match="voices/af_heart.safetensors"):
        LocalModelManager._verify_snapshot(artifact, snapshot)

    voice = snapshot / "voices" / "af_heart.safetensors"
    voice.parent.mkdir()
    voice.write_bytes(b"test")
    assert LocalModelManager._verify_snapshot(artifact, snapshot) == artifact.revision
    (snapshot / "kokoro-v1_0.safetensors").write_bytes(b"oops")
    with pytest.raises(ValueError, match="SHA-256"):
        LocalModelManager._verify_snapshot(artifact, snapshot)


def test_bundle_download_is_atomically_installed_and_verified(tmp_path, managers):
    model_bytes = b"GGUFmagpie"
    codec_bytes = b"GGUFcodec"
    artifact = LocalModelArtifact(
        id="test-voice-bundle",
        model_id="test/voice",
        display_name="Test voice bundle",
        format="bundle",
        backend="nemo_speech",
        runtime="nemo_speech",
        modality="tts",
        filename="bundle",
        components=(
            LocalModelComponent(
                id="model",
                repo_id="test/model",
                revision="model-revision",
                destination="model",
                filename="model.gguf",
                size_bytes=len(model_bytes),
                sha256=hashlib.sha256(model_bytes).hexdigest(),
            ),
            LocalModelComponent(
                id="tokenizer",
                repo_id="test/model",
                revision="tokenizer-revision",
                destination="model",
                required_files=("tokenizer/vocab.txt",),
            ),
            LocalModelComponent(
                id="codec",
                repo_id="test/codec",
                revision="codec-revision",
                destination="codec",
                filename="codec.gguf",
                size_bytes=len(codec_bytes),
                sha256=hashlib.sha256(codec_bytes).hexdigest(),
            ),
        ),
    )

    def downloader(_artifact, destination, progress):
        (destination / "model" / "tokenizer").mkdir(parents=True)
        (destination / "codec").mkdir(parents=True)
        (destination / "model" / "model.gguf").write_bytes(model_bytes)
        (destination / "model" / "tokenizer" / "vocab.txt").write_text("test")
        (destination / "codec" / "codec.gguf").write_bytes(codec_bytes)
        progress(3, 3)

    manager = LocalModelManager(
        tmp_path,
        artifacts=(artifact,),
        downloader=downloader,
    )
    managers.append(manager)

    installed = manager.download_artifact(artifact.id)

    assert installed.name == "bundle"
    assert not (tmp_path / ".downloads" / "test-voice-bundle.partial.bundle").exists()
    assert manager.status(artifact.id)["status"] == "installed"
    assert manager.require_installed(artifact.id)[1] == installed


def test_bundle_retry_skips_verified_completed_component(tmp_path, managers, monkeypatch):
    component = LocalModelComponent(
        id="model",
        repo_id="test/model",
        revision="a" * 40,
        destination="model",
        filename="model.gguf",
        size_bytes=len(MODEL_BYTES),
        sha256=hashlib.sha256(MODEL_BYTES).hexdigest().upper(),
    )
    tokenizer = LocalModelComponent(
        id="tokenizer",
        repo_id="test/model",
        revision="a" * 40,
        destination="tokenizer",
        required_files=("vocab.txt",),
    )
    artifact = _artifact(format="bundle", filename="bundle", components=(component, tokenizer))
    manager = LocalModelManager(tmp_path, artifacts=(artifact,), artifact_support=lambda _: True)
    managers.append(manager)
    downloads = []

    def download(_artifact, destination, progress):
        downloads.append(destination)
        destination.write_bytes(MODEL_BYTES)

    attempts = 0

    def snapshot_download(**kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("network interruption")
        (Path(kwargs["local_dir"]) / "vocab.txt").write_text("test")

    monkeypatch.setattr(manager, "_download_hugging_face_artifact", download)
    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    with pytest.raises(OSError, match="network interruption"):
        manager.download_artifact(artifact.id)
    path = manager.download_artifact(artifact.id)
    assert len(downloads) == 1
    assert manager.require_installed(artifact.id)[1] == path


def test_bundle_retry_hashes_completed_component_once(tmp_path, managers, monkeypatch):
    from app.services import local_models

    component = LocalModelComponent(
        id="model",
        repo_id="test/model",
        revision="a" * 40,
        destination="model",
        filename="model.gguf",
        size_bytes=len(MODEL_BYTES),
        sha256=hashlib.sha256(MODEL_BYTES).hexdigest(),
    )
    tokenizer = LocalModelComponent(
        id="tokenizer",
        repo_id="test/model",
        revision="a" * 40,
        destination="tokenizer",
        required_files=("vocab.txt",),
    )
    artifact = _artifact(format="bundle", filename="bundle", components=(component, tokenizer))
    manager = LocalModelManager(tmp_path, artifacts=(artifact,), artifact_support=lambda _: True)
    managers.append(manager)
    hashed: list[Path] = []
    real_sha256 = local_models._sha256_file

    def counting_sha256(path: Path) -> str:
        hashed.append(path)
        return real_sha256(path)

    attempts = 0

    def snapshot_download(**kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("network interruption")
        (Path(kwargs["local_dir"]) / "vocab.txt").write_text("test")

    monkeypatch.setattr(
        manager,
        "_download_hugging_face_artifact",
        lambda _artifact, destination, _progress: destination.write_bytes(MODEL_BYTES),
    )
    monkeypatch.setattr(local_models, "_sha256_file", counting_sha256)
    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    with pytest.raises(OSError, match="network interruption"):
        manager.download_artifact(artifact.id)
    manager.download_artifact(artifact.id)
    manager.require_installed(artifact.id)
    assert len(hashed) == 1


def test_nemo_runtime_caches_misses_and_refreshes(monkeypatch):
    from app.services import local_models

    local_models._resolve_nemo_speech_library.cache_clear()
    now = [300.0]
    monkeypatch.setattr(local_models.time, "monotonic", lambda: now[0])
    with patch("ctypes.util.find_library", return_value=None) as lookup:
        assert local_models.resolve_nemo_speech_library({}) is None
        assert local_models.resolve_nemo_speech_library({}) is None
        assert lookup.call_count == 1
        local_models.resolve_nemo_speech_library({"GEIST_NEMO_SPEECH_HOME": "/not-installed"})
        assert lookup.call_count == 2
        now[0] += 30
        local_models.resolve_nemo_speech_library({})
        assert lookup.call_count == 3
    local_models._resolve_nemo_speech_library.cache_clear()


def test_runtime_lookup_does_not_hold_manager_lock(tmp_path, managers, monkeypatch):
    manager = LocalModelManager(tmp_path, artifacts=(_artifact(),))
    managers.append(manager)

    def runtime_status(artifact):
        acquired = []

        def check_lock():
            if manager._lock.acquire(timeout=0.2):
                acquired.append(True)
                manager._lock.release()

        worker = threading.Thread(target=check_lock)
        worker.start()
        worker.join()
        assert acquired == [True]
        return True, None

    monkeypatch.setattr("app.services.local_models.local_artifact_runtime_status", runtime_status)
    manager.list_artifacts()
    manager.status("test-q4")


@pytest.fixture
def managers():
    active = []
    yield active
    for manager in active:
        manager.shutdown()


@pytest.fixture(autouse=True)
def make_artifact_manager_tests_platform_independent(monkeypatch):
    """Exercise manager behavior without inheriting the current host policy."""

    monkeypatch.setattr(
        "app.services.local_models.local_artifact_supported",
        lambda _artifact: True,
    )


def test_default_model_home_uses_geist_data_directory(tmp_path):
    data_directory = tmp_path / "Geist"

    with patch(
        "app.services.local_models.default_data_dir",
        return_value=data_directory,
    ) as resolve_data_directory:
        assert default_model_home({}) == data_directory / "models"

    resolve_data_directory.assert_called_once_with(environ={})


def test_download_is_verified_and_atomically_installed(tmp_path, managers):
    progress = []

    def downloader(_artifact, destination, callback):
        destination.write_bytes(MODEL_BYTES)
        callback(len(MODEL_BYTES), len(MODEL_BYTES))
        progress.append(destination)

    manager = LocalModelManager(
        tmp_path,
        artifacts=(_artifact(),),
        downloader=downloader,
    )
    managers.append(manager)

    artifact, installed = manager.ensure_artifact("test/model")

    assert artifact.id == "test-q4"
    assert installed.read_bytes() == MODEL_BYTES
    assert progress[0].name.endswith(".partial.gguf")
    assert manager.status("test-q4")["status"] == "installed"
    assert manager.status("test-q4")["sha256"] == hashlib.sha256(MODEL_BYTES).hexdigest()


def test_download_hashes_gguf_once_and_caches_verified_target(tmp_path, managers):
    def downloader(_artifact, destination, callback):
        destination.write_bytes(MODEL_BYTES)
        callback(len(MODEL_BYTES), len(MODEL_BYTES))

    manager = LocalModelManager(
        tmp_path,
        artifacts=(_artifact(),),
        downloader=downloader,
    )
    managers.append(manager)

    with patch(
        "app.services.local_models._sha256_file",
        wraps=lambda path: hashlib.sha256(path.read_bytes()).hexdigest(),
    ) as hash_file:
        installed = manager.download_artifact("test-q4")
        assert manager.status("test-q4")["status"] == "installed"

    assert hash_file.call_count == 1
    stats = installed.stat()
    assert manager._verified_files["test-q4"] == (
        stats.st_mtime_ns,
        stats.st_size,
        hashlib.sha256(MODEL_BYTES).hexdigest(),
    )


def test_download_rename_and_installed_state_are_atomic(tmp_path, managers):
    def downloader(_artifact, destination, callback):
        destination.write_bytes(MODEL_BYTES)
        callback(len(MODEL_BYTES), len(MODEL_BYTES))

    manager = LocalModelManager(
        tmp_path,
        artifacts=(_artifact(),),
        downloader=downloader,
    )
    managers.append(manager)
    target = manager._artifact_path(manager.get_artifact("test-q4"))
    target_renamed = threading.Event()
    finish_rename = threading.Event()
    second_request_started = threading.Event()
    second_request_result = []
    real_replace = os.replace

    def controlled_replace(source, destination):
        real_replace(source, destination)
        if Path(destination) == target:
            target_renamed.set()
            finish_rename.wait(timeout=2)

    def request_again():
        second_request_started.set()
        second_request_result.append(manager.request_download("test-q4"))

    with patch("app.services.local_models.os.replace", side_effect=controlled_replace):
        manager.request_download("test-q4")
        assert target_renamed.wait(timeout=2)
        requester = threading.Thread(target=request_again)
        requester.start()
        assert second_request_started.wait(timeout=2)
        requester.join(timeout=0.05)
        assert requester.is_alive()
        finish_rename.set()
        manager._futures["test-q4"].result(timeout=2)
        requester.join(timeout=2)

    assert second_request_result[0]["status"] == "installed"
    assert target.read_bytes() == MODEL_BYTES


def test_download_fails_before_queueing_when_model_store_is_too_small(tmp_path, managers):
    artifact = _artifact(size_bytes=16 * 1024**3)
    manager = LocalModelManager(tmp_path, artifacts=(artifact,))
    managers.append(manager)

    with (
        patch(
            "app.services.local_models.shutil.disk_usage",
            return_value=SimpleNamespace(free=512 * 1024**2),
        ),
        pytest.raises(InsufficientStorageError, match="needed; 512.0 MB available"),
    ):
        manager.request_download(artifact.id)

    status = manager.status(artifact.id)
    assert status["status"] == "not_installed"
    assert status["progress_unit"] == "bytes"
    assert status["progress_total"] == artifact.size_bytes
    assert artifact.id not in manager._futures


def test_capacity_check_accounts_for_resumable_partial_download(tmp_path, managers):
    artifact = _artifact(size_bytes=1024)
    manager = LocalModelManager(tmp_path, artifacts=(artifact,))
    managers.append(manager)
    partial = manager._partial_path(artifact)
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"x" * 768)

    with patch(
        "app.services.local_models.shutil.disk_usage",
        return_value=SimpleNamespace(free=DOWNLOAD_DISK_RESERVE_BYTES + 256),
    ):
        manager._require_download_capacity(artifact)


def test_stream_capacity_recheck_uses_model_store_filesystem(tmp_path, managers):
    artifact = _artifact(size_bytes=len(MODEL_BYTES))
    manager = LocalModelManager(tmp_path, artifacts=(artifact,))
    managers.append(manager)
    destination = manager._partial_path(artifact)
    destination.parent.mkdir(parents=True)
    response = MagicMock()
    response.status_code = 200
    response.headers = {"content-length": str(len(MODEL_BYTES))}
    response.iter_bytes.return_value = [MODEL_BYTES]
    stream = MagicMock()
    stream.__enter__.return_value = response
    client = MagicMock()
    client.__enter__.return_value = client
    client.stream.return_value = stream
    checked_paths = []

    def disk_usage(path):
        checked_paths.append(Path(path))
        return SimpleNamespace(free=1024**3)

    with (
        patch("app.services.local_models.httpx.Client", return_value=client),
        patch("app.services.local_models.shutil.disk_usage", side_effect=disk_usage),
    ):
        manager._download_hugging_face_artifact(
            artifact,
            destination,
            lambda _downloaded, _total: None,
        )

    assert checked_paths == [tmp_path]


def test_only_one_model_download_can_be_active(tmp_path, managers):
    started = threading.Event()
    release = threading.Event()

    def downloader(_artifact, destination, callback):
        started.set()
        release.wait(timeout=2)
        destination.write_bytes(MODEL_BYTES)
        callback(len(MODEL_BYTES), len(MODEL_BYTES))

    first = _artifact(id="first", model_id="test/first", filename="first.gguf")
    second = _artifact(id="second", model_id="test/second", filename="second.gguf")
    manager = LocalModelManager(
        tmp_path,
        artifacts=(first, second),
        downloader=downloader,
    )
    managers.append(manager)

    manager.request_download(first.id)
    assert started.wait(timeout=2)
    try:
        with pytest.raises(RuntimeError, match="Another model is already installing"):
            manager.request_download(second.id)
    finally:
        release.set()

    manager._futures[first.id].result(timeout=2)
    assert manager.status(second.id)["status"] == "not_installed"
    assert second.id not in manager._futures


def test_bad_checksum_is_rejected_without_installing(tmp_path, managers):
    def downloader(_artifact, destination, callback):
        destination.write_bytes(MODEL_BYTES)
        callback(len(MODEL_BYTES), len(MODEL_BYTES))

    manager = LocalModelManager(
        tmp_path,
        artifacts=(_artifact(sha256="0" * 64),),
        downloader=downloader,
    )
    managers.append(manager)

    with pytest.raises(ValueError, match="SHA-256"):
        manager.download_artifact("test-q4")

    status = manager.status("test-q4")
    assert status["status"] == "failed"
    assert status["path"] is None
    assert not list((tmp_path / ".downloads").glob("*.partial.gguf"))


def test_invalid_managed_artifact_is_not_installed_and_can_be_repaired(tmp_path, managers):
    invalid_target_seen = []

    def downloader(_artifact, destination, callback):
        invalid_target_seen.append(target.exists())
        destination.write_bytes(MODEL_BYTES)
        callback(len(MODEL_BYTES), len(MODEL_BYTES))

    manager = LocalModelManager(
        tmp_path,
        artifacts=(_artifact(),),
        downloader=downloader,
    )
    managers.append(manager)
    target = tmp_path / "artifacts" / "test-q4" / "test-q4.gguf"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"GGUF" + b"tampered!!")

    with pytest.raises(RuntimeError, match="not installed"):
        manager.require_installed("test-q4")

    status = manager.status("test-q4")
    assert status["status"] == "not_installed"
    assert status["path"] is None
    assert status["error"] is None

    manager.request_download("test-q4")
    manager._futures["test-q4"].result(timeout=5)

    assert invalid_target_seen == [False]
    assert manager.status("test-q4")["status"] == "installed"
    assert target.read_bytes() == MODEL_BYTES


def test_status_reconciles_installed_state_when_files_are_missing(tmp_path, managers):
    artifact = _artifact()
    manager = LocalModelManager(tmp_path, artifacts=(artifact,))
    managers.append(manager)
    manager._states[artifact.id] = {
        "status": "installed",
        "bytes_downloaded": len(MODEL_BYTES),
        "total_bytes": len(MODEL_BYTES),
        "path": str(tmp_path / "artifacts" / artifact.id / artifact.filename),
        "error": None,
    }
    manager._save_index_locked()

    status = manager.status(artifact.id)

    assert status["status"] == "not_installed"
    assert status["bytes_downloaded"] == 0
    assert status["progress_completed"] == 0
    assert status["path"] is None
    assert status["error"] is None
    assert manager.status(artifact.id) == status

    reloaded = LocalModelManager(tmp_path, artifacts=(artifact,))
    managers.append(reloaded)
    assert reloaded.status(artifact.id)["status"] == "not_installed"


@pytest.mark.parametrize(
    ("persisted_status", "expected_status", "expected_error"),
    [
        ("queued", "failed", "Install was interrupted."),
        ("downloading", "failed", "Install was interrupted."),
        ("cancelling", "cancelled", None),
    ],
)
def test_restart_reconciles_incomplete_operations(
    tmp_path,
    managers,
    persisted_status,
    expected_status,
    expected_error,
):
    artifact = _artifact()
    manager = LocalModelManager(tmp_path, artifacts=(artifact,))
    managers.append(manager)
    manager._states[artifact.id] = {
        "status": persisted_status,
        "bytes_downloaded": 4,
        "total_bytes": len(MODEL_BYTES),
        "path": None,
        "error": None,
    }
    manager._save_index_locked()

    reloaded = LocalModelManager(tmp_path, artifacts=(artifact,))
    managers.append(reloaded)
    status = reloaded.status(artifact.id)

    assert status["status"] == expected_status
    assert status["error"] == expected_error


def test_require_installed_does_not_queue_or_start_download(tmp_path, managers):
    download_attempts = []

    def downloader(_artifact, _destination, _callback):
        download_attempts.append(True)

    artifact = _artifact()
    manager = LocalModelManager(
        tmp_path,
        artifacts=(artifact,),
        downloader=downloader,
    )
    managers.append(manager)

    with pytest.raises(RuntimeError, match="explicitly from the Models page"):
        manager.require_installed(artifact.id)

    assert download_attempts == []
    assert artifact.id not in manager._futures
    assert manager.status(artifact.id)["status"] == "not_installed"
    assert not manager.downloads_dir.exists()


def test_transient_failure_keeps_partial_for_resume(tmp_path, managers):
    def downloader(_artifact, destination, _callback):
        destination.write_bytes(b"GGUFpartial")
        raise OSError("connection reset")

    manager = LocalModelManager(
        tmp_path,
        artifacts=(_artifact(),),
        downloader=downloader,
    )
    managers.append(manager)

    with pytest.raises(OSError, match="connection reset"):
        manager.download_artifact("test-q4")

    assert list((tmp_path / ".downloads").glob("*.partial.gguf"))


def test_out_of_space_download_failure_has_a_clear_message(tmp_path, managers):
    def downloader(_artifact, _destination, _callback):
        raise OSError(errno.ENOSPC, "No space left on device")

    manager = LocalModelManager(
        tmp_path,
        artifacts=(_artifact(),),
        downloader=downloader,
    )
    managers.append(manager)

    with pytest.raises(OSError):
        manager.download_artifact("test-q4")

    status = manager.status("test-q4")
    assert status["status"] == "failed"
    assert status["error"] == "Not enough space to finish installing this model."


def test_retry_reports_and_reuses_existing_partial(tmp_path, managers):
    observed = []

    def downloader(_artifact, destination, callback):
        observed.append(destination.read_bytes())
        with destination.open("ab") as target:
            target.write(MODEL_BYTES[4:])
        callback(len(MODEL_BYTES), len(MODEL_BYTES))

    manager = LocalModelManager(
        tmp_path,
        artifacts=(_artifact(),),
        downloader=downloader,
    )
    managers.append(manager)
    partial = tmp_path / ".downloads" / "test-q4.partial.gguf"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(MODEL_BYTES[:4])

    installed = manager.download_artifact("test-q4")

    assert observed == [MODEL_BYTES[:4]]
    assert installed.read_bytes() == MODEL_BYTES


def test_remove_rejects_while_cancelled_worker_is_still_running(tmp_path, managers):
    started = threading.Event()
    release = threading.Event()

    def downloader(_artifact, destination, _callback):
        destination.write_bytes(b"GGUF")
        started.set()
        release.wait(timeout=2)

    manager = LocalModelManager(tmp_path, artifacts=(_artifact(),), downloader=downloader)
    managers.append(manager)
    manager.request_download("test-q4")
    assert started.wait(timeout=2)

    status = manager.cancel_download("test-q4")
    assert status["status"] == "cancelling"
    with pytest.raises(RuntimeError, match="finish cancelling"):
        manager.remove_artifact("test-q4")

    release.set()


def test_import_copies_gguf_into_managed_store_and_persists(tmp_path, managers):
    manager = LocalModelManager(tmp_path, artifacts=())
    managers.append(manager)

    imported = manager.import_stream(
        io.BytesIO(MODEL_BYTES),
        "my-model.gguf",
        model_id="custom/model",
    )

    assert imported["status"] == "installed"
    assert imported["model_id"] == "custom/model"
    assert Path(imported["path"]).read_bytes() == MODEL_BYTES

    reloaded = LocalModelManager(tmp_path, artifacts=())
    managers.append(reloaded)
    assert reloaded.find_artifact("custom/model").id == imported["id"]

    removed = reloaded.remove_artifact(imported["id"])
    assert removed["status"] == "removed"
    assert not Path(imported["path"]).exists()
    with pytest.raises(KeyError, match="Unknown local model artifact"):
        reloaded.status(imported["id"])


def test_import_reports_out_of_space_clearly(tmp_path, managers):
    manager = LocalModelManager(tmp_path, artifacts=())
    managers.append(manager)

    with (
        patch("pathlib.Path.open", side_effect=OSError(errno.ENOSPC, "No space left")),
        pytest.raises(InsufficientStorageError, match="Not enough space to import"),
    ):
        manager.import_stream(io.BytesIO(MODEL_BYTES), "model.gguf")


@pytest.mark.parametrize("filename", ["../escape.gguf", r"..\escape.gguf", "model.bin"])
def test_import_rejects_unsafe_or_non_gguf_names(tmp_path, managers, filename):
    manager = LocalModelManager(tmp_path, artifacts=())
    managers.append(manager)

    with pytest.raises(ValueError, match="single .gguf"):
        manager.import_stream(io.BytesIO(MODEL_BYTES), filename)


def test_legacy_mlx_snapshot_uses_shared_manager_hook(tmp_path, managers):
    manager = LocalModelManager(tmp_path, artifacts=())
    managers.append(manager)
    destination = tmp_path / "mlx"

    with patch("huggingface_hub.snapshot_download") as download:
        manager.ensure_hugging_face_snapshot(
            "meta-llama/model",
            destination,
            token="secret",
            allow_patterns=["*.json", "*.safetensors"],
        )

    download.assert_called_once_with(
        repo_id="meta-llama/model",
        token="secret",
        local_dir=str(destination),
        allow_patterns=["*.json", "*.safetensors"],
    )


def test_llama_artifacts_are_not_offered_as_runnable_on_macos_arm64(tmp_path, managers):
    artifact = _artifact()
    assert local_artifact_supported(artifact, system="Darwin", machine="arm64") is False

    manager = LocalModelManager(
        tmp_path,
        artifacts=(artifact,),
        artifact_support=lambda _artifact: False,
    )
    managers.append(manager)

    assert manager.status(artifact.id)["supported"] is False
    with pytest.raises(ValueError, match="not supported by an available local runtime"):
        manager.request_download(artifact.id)
    with pytest.raises(ValueError, match="not supported by an available local runtime"):
        manager.import_stream(io.BytesIO(MODEL_BYTES), "model.gguf")


def test_curated_mlx_snapshot_is_pinned_and_gated():
    artifact = next(item for item in CURATED_LOCAL_ARTIFACTS if item.backend == "mlx_llama")

    assert artifact.model_id == "meta-llama/Meta-Llama-3.1-8B-Instruct"
    assert artifact.revision and len(artifact.revision) == 40
    assert artifact.revision != "main"
    assert artifact.requires_auth is True
    assert "*.safetensors" in (artifact.allow_patterns or ())


def test_mlx_snapshot_is_managed_selected_and_removed(tmp_path, managers):
    progress = []

    def downloader(_artifact, destination, callback):
        (destination / "config.json").write_text("{}", encoding="utf-8")
        callback(1, 3)
        (destination / "tokenizer.json").write_text("{}", encoding="utf-8")
        callback(2, 3)
        (destination / "model-00001-of-00001.safetensors").write_bytes(b"weights")
        callback(3, 3)
        progress.append(destination)

    artifact = _mlx_artifact()
    manager = LocalModelManager(
        tmp_path,
        artifacts=(artifact,),
        downloader=downloader,
        artifact_support=lambda _artifact: True,
    )
    managers.append(manager)

    installed = manager.download_artifact(artifact.id)

    assert progress[0].name.endswith(".partial.snapshot")
    assert (installed / ".geist-artifact.json").is_file()
    assert manager.status(artifact.id)["progress_unit"] == "files"
    assert manager.status(artifact.id)["progress_completed"] == 3
    selected, selected_path = manager.require_installed("Test-MLX")
    assert selected == artifact
    assert selected_path == installed

    removed = manager.remove_artifact(artifact.id)
    assert removed["status"] == "not_installed"
    assert not installed.exists()


def test_mlx_snapshot_requires_completion_manifest(tmp_path, managers):
    artifact = _mlx_artifact()
    manager = LocalModelManager(
        tmp_path,
        artifacts=(artifact,),
        artifact_support=lambda _artifact: True,
    )
    managers.append(manager)
    target = tmp_path / "artifacts" / artifact.id / "snapshot"
    target.mkdir(parents=True)
    (target / "config.json").write_text("{}", encoding="utf-8")
    (target / "tokenizer.json").write_text("{}", encoding="utf-8")
    (target / "model.safetensors").write_bytes(b"weights")

    with pytest.raises(RuntimeError, match="not installed"):
        manager.require_installed(artifact.id)

    status = manager.status(artifact.id)
    assert status["status"] == "not_installed"
    assert status["error"] is None


def test_mlx_snapshot_background_download_can_be_cancelled(tmp_path, managers):
    started = threading.Event()
    release = threading.Event()

    def downloader(_artifact, destination, callback):
        (destination / "config.json").write_text("{}", encoding="utf-8")
        callback(1, 3)
        started.set()
        release.wait(timeout=2)
        (destination / "tokenizer.json").write_text("{}", encoding="utf-8")
        callback(2, 3)

    artifact = _mlx_artifact()
    manager = LocalModelManager(
        tmp_path,
        artifacts=(artifact,),
        downloader=downloader,
        artifact_support=lambda _artifact: True,
    )
    managers.append(manager)

    manager.request_download(artifact.id)
    assert started.wait(timeout=2)
    assert manager.cancel_download(artifact.id)["status"] == "cancelling"
    release.set()

    with pytest.raises(RuntimeError, match="cancelled"):
        manager._futures[artifact.id].result(timeout=2)

    assert manager.status(artifact.id)["status"] == "cancelled"
    assert manager._partial_path(artifact).is_dir()


def test_mlx_snapshot_support_is_apple_silicon_only():
    artifact = _mlx_artifact()

    assert local_artifact_supported(artifact, system="Darwin", machine="arm64") is True
    assert local_artifact_supported(artifact, system="Windows", machine="AMD64") is False
    assert local_artifact_supported(artifact, system="Linux", machine="x86_64") is False


def test_snapshot_downloader_pins_revision_and_reports_file_progress(
    tmp_path, managers, monkeypatch
):
    artifact = _mlx_artifact()
    manager = LocalModelManager(
        tmp_path,
        artifacts=(artifact,),
        artifact_support=lambda _artifact: True,
    )
    managers.append(manager)
    observed = []
    captured = {}

    def snapshot_download(**kwargs):
        captured.update(kwargs)
        progress_type = kwargs["tqdm_class"]
        progress = progress_type(total=2, name="huggingface_hub.snapshot_download")
        progress.update()
        progress.update()

    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setenv("HF_TOKEN", "secret")
    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)

    manager._download_hugging_face_snapshot(
        artifact, tmp_path / "snapshot", lambda n, total: observed.append((n, total))
    )

    assert observed[-1] == (2, 2)
    assert captured["revision"] == artifact.revision
    assert captured["token"] == "secret"
    assert captured["allow_patterns"] == list(artifact.allow_patterns or ())
    assert captured["max_workers"] == 1


def test_snapshot_downloader_prefers_credential_store_token_over_env(
    tmp_path, managers, monkeypatch
):
    from app.services.provider_credentials import ProviderCredentialService

    artifact = _mlx_artifact()
    manager = LocalModelManager(
        tmp_path,
        artifacts=(artifact,),
        artifact_support=lambda _artifact: True,
    )
    managers.append(manager)
    captured = {}

    def snapshot_download(**kwargs):
        captured.update(kwargs)

    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "env-token")
    monkeypatch.setenv("HF_TOKEN", "env-fallback")
    monkeypatch.setattr(
        ProviderCredentialService,
        "resolve_hugging_face_token",
        staticmethod(lambda **_kwargs: "vault-token"),
    )
    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)

    manager._download_hugging_face_snapshot(
        artifact, tmp_path / "snapshot", lambda _n, _total: None
    )

    assert captured["token"] == "vault-token"


def _sharded_artifact(shard1: bytes, shard2: bytes, **overrides) -> LocalModelArtifact:
    shards = (
        LocalModelShard(
            filename="test-model-00001-of-00002.gguf",
            size_bytes=len(shard1),
            sha256=hashlib.sha256(shard1).hexdigest(),
        ),
        LocalModelShard(
            filename="test-model-00002-of-00002.gguf",
            size_bytes=len(shard2),
            sha256=hashlib.sha256(shard2).hexdigest(),
        ),
    )
    values = {
        "id": "test-sharded-gguf",
        "model_id": "test/sharded-model",
        "display_name": "Test Sharded GGUF",
        "format": "gguf",
        "backend": "llama_server",
        "filename": shards[0].filename,
        "repo_id": "test/sharded-model-gguf",
        "revision": "b" * 40,
        "sha256": shards[0].sha256,
        "size_bytes": len(shard1) + len(shard2),
        "quantization": "Q2_K",
        "shards": shards,
    }
    values.update(overrides)
    return LocalModelArtifact(**values)


def test_deepseek_v41_flash_1214_uses_pinned_sharded_gguf_artifact(tmp_path: Path):
    artifacts = [
        item
        for item in CURATED_LOCAL_ARTIFACTS
        if item.model_id == "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    ]

    assert [item.backend for item in artifacts] == ["llama_server"]
    gguf = artifacts[0]
    assert gguf.id == "deepseek-v4.1-flash-1214-q2-k-gguf"
    assert gguf.format == "gguf"
    assert gguf.repo_id == "ggml-org/DeepSeek-V4.1-Flash-1214-GGUF"
    assert gguf.revision == "82dd7161eb985b16fb3035f434a359398c3888fa"
    assert gguf.filename == "DeepSeek-V4.1-Flash-1214-Q2_K-00001-of-00006.gguf"
    assert gguf.quantization == "Q2_K"
    assert gguf.license == "MIT"
    assert gguf.supports_tool_calling is True
    assert len(gguf.shards) == 6
    assert gguf.shards[0].filename == gguf.filename
    assert gguf.shards[0].sha256 == gguf.sha256
    assert sum(shard.size_bytes for shard in gguf.shards) == gguf.size_bytes == 334_819_290_272

    runtime = tmp_path / "runtime"
    server = runtime / "cpu" / "llama-server"
    server.parent.mkdir(parents=True)
    server.write_bytes(b"binary")
    server.chmod(0o755)
    assert (
        local_artifact_supported(
            gguf,
            system="Linux",
            machine="x86_64",
            environment={
                "GEIST_LLAMA_RUNTIME_ROOT": str(runtime),
                "GEIST_LLAMA_ACCELERATION": "cpu",
            },
        )
        is True
    )
    assert local_artifact_supported(gguf, system="Darwin", machine="arm64") is False


def test_sharded_gguf_download_verify_and_remove(tmp_path: Path, managers):
    shard1 = b"GGUF" + b"shard-one-payload"
    shard2 = b"GGUF" + b"shard-two-payload-extended"
    artifact = _sharded_artifact(shard1, shard2)

    def downloader(_artifact: LocalModelArtifact, dest: Path, progress) -> None:
        (dest / artifact.shards[0].filename).write_bytes(shard1)
        progress(len(shard1), artifact.size_bytes)
        (dest / artifact.shards[1].filename).write_bytes(shard2)
        progress(len(shard1) + len(shard2), artifact.size_bytes)

    manager = LocalModelManager(
        tmp_path,
        artifacts=(artifact,),
        downloader=downloader,
        artifact_support=lambda _artifact: True,
    )
    managers.append(manager)

    installed_path = manager.download_artifact(artifact.id)
    assert installed_path.name == artifact.shards[0].filename
    assert installed_path.is_file()
    assert (installed_path.parent / artifact.shards[1].filename).is_file()

    status = manager.status(artifact.id)
    assert status["status"] == "installed"
    assert status["bytes_downloaded"] == len(shard1) + len(shard2)
    assert status["total_bytes"] == len(shard1) + len(shard2)
    assert status["path"] == str(installed_path)

    resolved_artifact, resolved_path = manager.require_installed(artifact.model_id)
    assert resolved_artifact.id == artifact.id
    assert resolved_path == installed_path

    # Reopening a fresh manager discovers all shards and reports combined size.
    reloaded = LocalModelManager(
        tmp_path,
        artifacts=(artifact,),
        artifact_support=lambda _artifact: True,
    )
    managers.append(reloaded)
    reloaded_status = reloaded.status(artifact.id)
    assert reloaded_status["status"] == "installed"
    assert reloaded_status["bytes_downloaded"] == len(shard1) + len(shard2)

    removed = reloaded.remove_artifact(artifact.id)
    assert removed["status"] == "not_installed"
    assert not installed_path.exists()
    assert not (installed_path.parent / artifact.shards[1].filename).exists()


def test_sharded_gguf_rejects_corrupt_or_missing_sibling_shard(tmp_path: Path, managers):
    shard1 = b"GGUF" + b"shard-one"
    shard2 = b"GGUF" + b"shard-two"
    artifact = _sharded_artifact(shard1, shard2)

    def bad_downloader(_artifact: LocalModelArtifact, dest: Path, _progress) -> None:
        (dest / artifact.shards[0].filename).write_bytes(shard1)
        (dest / artifact.shards[1].filename).write_bytes(b"GGUF" + b"corrupted")

    bad_manager = LocalModelManager(
        tmp_path / "bad",
        artifacts=(artifact,),
        downloader=bad_downloader,
        artifact_support=lambda _artifact: True,
    )
    managers.append(bad_manager)
    with pytest.raises(ValueError, match="SHA-256"):
        bad_manager.download_artifact(artifact.id)
    assert bad_manager.status(artifact.id)["status"] == "failed"

    def good_downloader(_artifact: LocalModelArtifact, dest: Path, _progress) -> None:
        (dest / artifact.shards[0].filename).write_bytes(shard1)
        (dest / artifact.shards[1].filename).write_bytes(shard2)

    good_manager = LocalModelManager(
        tmp_path / "good",
        artifacts=(artifact,),
        downloader=good_downloader,
        artifact_support=lambda _artifact: True,
    )
    managers.append(good_manager)
    installed_path = good_manager.download_artifact(artifact.id)
    sibling = installed_path.parent / artifact.shards[1].filename
    sibling.unlink()

    assert good_manager.status(artifact.id)["status"] == "not_installed"
    with pytest.raises(RuntimeError, match="not installed"):
        good_manager.require_installed(artifact.id)


def test_sharded_gguf_resumes_skipping_verified_shards(tmp_path: Path, managers, monkeypatch):
    shard1 = b"GGUF" + b"already-present-shard-1"
    shard2 = b"GGUF" + b"remaining-shard-2"
    artifact = _sharded_artifact(shard1, shard2)

    manager = LocalModelManager(
        tmp_path,
        artifacts=(artifact,),
        artifact_support=lambda _artifact: True,
    )
    managers.append(manager)

    staging = manager._partial_path(artifact)
    staging.mkdir(parents=True, exist_ok=True)
    (staging / artifact.shards[0].filename).write_bytes(shard1)

    fetched: list[str] = []

    def fake_hf_download(
        shard_artifact: LocalModelArtifact,
        destination: Path,
        progress,
    ) -> None:
        fetched.append(shard_artifact.filename)
        assert shard_artifact.filename == artifact.shards[1].filename
        destination.write_bytes(shard2)
        progress(len(shard2), len(shard2))

    monkeypatch.setattr(manager, "_download_hugging_face_artifact", fake_hf_download)

    installed_path = manager.download_artifact(artifact.id)
    assert fetched == [artifact.shards[1].filename]
    assert installed_path.read_bytes() == shard1
    assert (installed_path.parent / artifact.shards[1].filename).read_bytes() == shard2
    assert manager.status(artifact.id)["status"] == "installed"


def test_sharded_gguf_partial_install_does_not_hash_on_status(
    tmp_path: Path, managers, monkeypatch
):
    shard1 = b"GGUF" + b"partial-shard-one"
    shard2 = b"GGUF" + b"missing-shard-two"
    artifact = _sharded_artifact(shard1, shard2)

    manager = LocalModelManager(
        tmp_path,
        artifacts=(artifact,),
        artifact_support=lambda _artifact: True,
    )
    managers.append(manager)

    target = manager._artifact_path(artifact)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(shard1)

    def fail_if_hashed(_path: Path) -> str:
        raise AssertionError("SHA-256 should not run when a sibling shard is missing")

    monkeypatch.setattr("app.services.local_models._sha256_file", fail_if_hashed)

    assert manager.status(artifact.id)["status"] == "not_installed"
    assert manager.list_artifacts()[0]["status"] == "not_installed"


def test_sharded_gguf_failed_promotion_preserves_verified_shards_for_retry(
    tmp_path: Path, managers, monkeypatch
):
    shard1 = b"GGUF" + b"verified-shard-one"
    shard2 = b"GGUF" + b"verified-shard-two"
    artifact = _sharded_artifact(shard1, shard2)

    manager = LocalModelManager(
        tmp_path,
        artifacts=(artifact,),
        artifact_support=lambda _artifact: True,
    )
    managers.append(manager)

    fetched: list[str] = []

    def fake_hf_download(
        shard_artifact: LocalModelArtifact,
        destination: Path,
        progress,
    ) -> None:
        fetched.append(shard_artifact.filename)
        payload = shard1 if shard_artifact.filename == artifact.shards[0].filename else shard2
        destination.write_bytes(payload)
        progress(len(payload), len(payload))

    monkeypatch.setattr(manager, "_download_hugging_face_artifact", fake_hf_download)

    real_replace = os.replace
    fail_once = {"remaining": True}

    def flaky_replace(src, dst):
        if fail_once["remaining"] and Path(dst) == manager._artifact_path(artifact).parent:
            fail_once["remaining"] = False
            raise OSError("Simulated transient promotion failure")
        return real_replace(src, dst)

    monkeypatch.setattr("app.services.local_models.os.replace", flaky_replace)

    with pytest.raises(OSError, match="Simulated transient promotion failure"):
        manager.download_artifact(artifact.id)
    assert manager.status(artifact.id)["status"] == "failed"
    assert not manager._artifact_path(artifact).exists()

    installed_path = manager.download_artifact(artifact.id)
    assert fetched == [artifact.shards[0].filename, artifact.shards[1].filename]
    assert installed_path.read_bytes() == shard1
    assert (installed_path.parent / artifact.shards[1].filename).read_bytes() == shard2
    assert manager.status(artifact.id)["status"] == "installed"


def test_sharded_gguf_reconciliation_avoids_hashing_under_lock_while_require_verifies(
    tmp_path: Path, managers, monkeypatch
):
    shard1 = b"GGUF" + b"good-shard-one!!"
    shard2 = b"GGUF" + b"good-shard-two!!"
    artifact = _sharded_artifact(shard1, shard2)

    manager = LocalModelManager(
        tmp_path,
        artifacts=(artifact,),
        artifact_support=lambda _artifact: True,
    )
    managers.append(manager)

    target = manager._artifact_path(artifact)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(shard1)
    # Same length and valid GGUF header, but corrupted payload bytes.
    (target.parent / artifact.shards[1].filename).write_bytes(b"GGUF" + b"bad!-shard-two!!")

    hash_calls: list[Path] = []
    real_sha256 = local_models._sha256_file

    def counting_sha256(path: Path) -> str:
        hash_calls.append(path)
        return real_sha256(path)

    monkeypatch.setattr("app.services.local_models._sha256_file", counting_sha256)

    assert manager.status(artifact.id)["status"] == "installed"
    assert hash_calls == []

    with pytest.raises(RuntimeError, match="SHA-256"):
        manager.require_installed(artifact.id)
    assert len(hash_calls) == 2


def test_sharded_gguf_resume_caches_shard_hashes_and_keeps_progress_monotonic(
    tmp_path: Path, managers, monkeypatch
):
    shard1 = b"GGUF" + b"cached-shard-one"
    shard2 = b"GGUF" + b"partial-shard-two"
    artifact = _sharded_artifact(shard1, shard2)

    manager = LocalModelManager(
        tmp_path,
        artifacts=(artifact,),
        artifact_support=lambda _artifact: True,
    )
    managers.append(manager)

    staging = manager._partial_path(artifact)
    staging.mkdir(parents=True, exist_ok=True)
    shard1_partial = staging / artifact.shards[0].filename
    shard2_partial = staging / artifact.shards[1].filename
    shard1_partial.write_bytes(shard1)
    shard2_partial.write_bytes(shard2[:8])

    hash_counts: dict[str, int] = {}
    real_sha256 = local_models._sha256_file

    def counting_sha256(path: Path) -> str:
        hash_counts[path.name] = hash_counts.get(path.name, 0) + 1
        return real_sha256(path)

    monkeypatch.setattr("app.services.local_models._sha256_file", counting_sha256)

    progress_history: list[int] = []
    orig_save = manager._save_index_locked

    def capture_save() -> None:
        state = manager._states.get(artifact.id)
        if state and state.get("status") == "downloading":
            progress_history.append(int(state["bytes_downloaded"]))
        orig_save()

    monkeypatch.setattr(manager, "_save_index_locked", capture_save)

    attempts = {"count": 0}

    def fake_hf_download(
        shard_artifact: LocalModelArtifact,
        destination: Path,
        progress,
    ) -> None:
        assert shard_artifact.filename == artifact.shards[1].filename
        attempts["count"] += 1
        if attempts["count"] == 1:
            progress(8, len(shard2))
            raise RuntimeError("transient network drop")
        destination.write_bytes(shard2)
        progress(len(shard2), len(shard2))

    monkeypatch.setattr(manager, "_download_hugging_face_artifact", fake_hf_download)

    with pytest.raises(RuntimeError, match="transient network drop"):
        manager.download_artifact(artifact.id)
    assert hash_counts == {artifact.shards[0].filename: 1}
    assert progress_history == sorted(progress_history)
    assert min(progress_history) >= len(shard1) + 8

    progress_history.clear()
    installed_path = manager.download_artifact(artifact.id)
    assert installed_path.read_bytes() == shard1
    assert hash_counts[artifact.shards[0].filename] == 1
    assert hash_counts[artifact.shards[1].filename] == 1
    assert progress_history == sorted(progress_history)


def test_sharded_gguf_custom_downloader_retains_verified_shards_on_corrupt_sibling(
    tmp_path: Path, managers
):
    shard1 = b"GGUF" + b"good-custom-shard1"
    shard2 = b"GGUF" + b"good-custom-shard2"
    artifact = _sharded_artifact(shard1, shard2)

    def bad_second_shard(_artifact: LocalModelArtifact, dest: Path, _progress) -> None:
        (dest / artifact.shards[0].filename).write_bytes(shard1)
        (dest / artifact.shards[1].filename).write_bytes(b"GGUF" + b"bad!-custom-shard2")

    manager = LocalModelManager(
        tmp_path,
        artifacts=(artifact,),
        downloader=bad_second_shard,
        artifact_support=lambda _artifact: True,
    )
    managers.append(manager)

    with pytest.raises(ValueError, match="SHA-256"):
        manager.download_artifact(artifact.id)

    staging = manager._partial_path(artifact)
    assert (staging / artifact.shards[0].filename).read_bytes() == shard1
    assert not (staging / artifact.shards[1].filename).exists()


@pytest.mark.parametrize(
    "version, supported",
    [
        (b"version: 1.2.0-dev (build 13368, commit abc)", True),
        (b"version: 1.2.0-dev (build 13368)", True),
        (b"version: 1.2.0-dev (build 13368 abc)", True),
        (b"version: 1.2.0-dev (build 10068, commit def)", False),
        (b"unknown", False),
    ],
)
def test_qwen4_requires_compatible_server(tmp_path, version, supported):
    artifact = next(
        a for a in CURATED_LOCAL_ARTIFACTS if a.model_id == "ggml-org/Qwen4-35B-A3B-GGUF"
    )
    assert artifact.revision == "3491e7cd686ae33d406931faf76db98fc6cb9c06"
    assert len(artifact.shards) == 3
    assert artifact.filename == artifact.shards[0].filename
    assert artifact.sha256 == artifact.shards[0].sha256
    assert sum(s.size_bytes for s in artifact.shards) == artifact.size_bytes == 32_897_838_496
    server = tmp_path / "llama-server"
    server.touch(mode=0o755)
    env = {"GEIST_LLAMA_SERVER_PATH": str(server)}
    with patch("agents.architectures.llama_server_process.subprocess.run") as run:
        run.return_value.stdout = version
        for system in ("Linux", "Windows"):
            assert (
                local_artifact_supported(artifact, system=system, machine="x86_64", environment=env)
                is supported
            )
        assert not local_artifact_supported(
            artifact, system="Darwin", machine="arm64", environment=env
        )
        assert run.call_count == (2 if version == b"unknown" else 1)


def test_qwen4_copy_uses_managed_shard_verification(tmp_path, monkeypatch):
    from scripts.copy_weights import copy_qwen4_shards

    contents = (b"GGUFone", b"GGUFtwo")
    artifact = _sharded_artifact(*contents, id="qwen4-35b-a3b-q4-k-m-gguf")
    for shard, data in zip(artifact.shards, contents, strict=True):
        (tmp_path / shard.filename).write_bytes(data)
    monkeypatch.setattr(
        local_models,
        "LocalModelManager",
        lambda **kwargs: LocalModelManager(tmp_path / "store", artifacts=(artifact,), **kwargs),
    )
    monkeypatch.setattr(local_models, "local_artifact_supported", lambda _: False)
    target = copy_qwen4_shards(tmp_path)
    assert target.read_bytes() == contents[0]
    assert (target.parent / artifact.shards[1].filename).read_bytes() == contents[1]
