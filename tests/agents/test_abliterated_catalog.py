"""Tests for curated abliterated Inkling 2 Mini and Qwen 3 / 3.8 catalog entries and artifacts."""

from __future__ import annotations

import asyncio
import datetime
import re
from pathlib import Path
from unittest.mock import patch

import pytest

from agents.architectures.llama.mlx_lm_backend import _is_inkling2_model, _is_qwen3_model
from agents.architectures.registry import OnlineModelProviders, get_models_for_provider
from agents.factory import AgentFactory
from agents.model_catalog import MODEL_SPECS, get_model_spec, infer_model_spec
from app.api.v1.endpoints.models import get_available_models
from app.models.user_settings import (
    AgentConfigRequest,
    AgentFactoryConfig,
    UserSettingsResponse,
)
from app.services.local_models import (
    CURATED_LOCAL_ARTIFACTS,
    LocalModelManager,
    local_artifact_supported,
)


HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

ABLITERATED_MODEL_IDS = (
    "OpenUncensored/Inkling-2-Mini-Uncensored",
    "mlabonne/Qwen3-4B-abliterated",
    "huihui-ai/Huihui-Qwen3-8B-abliterated-v2",
    "huihui-ai/Huihui-Qwen3.8-27B-abliterated",
)

ABLITERATED_ARTIFACT_IDS = (
    "inkling-2-mini-uncensored-mlx",
    "qwen3-4b-abliterated-q4-k-m-gguf",
    "qwen3-8b-abliterated-mxfp4-mlx",
    "qwen3-8b-abliterated-q4-k-m-gguf",
    "qwen3.8-27b-abliterated-4bit-mlx",
    "qwen3.8-27b-abliterated-q4-k-m-gguf",
)

EXPECTED_BACKENDS_BY_MODEL = {
    "OpenUncensored/Inkling-2-Mini-Uncensored": {"mlx_llama"},
    "mlabonne/Qwen3-4B-abliterated": {"llama_server"},
    "huihui-ai/Huihui-Qwen3-8B-abliterated-v2": {"mlx_llama", "llama_server"},
    "huihui-ai/Huihui-Qwen3.8-27B-abliterated": {"mlx_llama", "llama_server"},
}


def test_abliterated_model_specs_metadata() -> None:
    """Verify exact catalog metadata and disclosure notes for abliterated models."""
    inkling = get_model_spec("OpenUncensored/Inkling-2-Mini-Uncensored")
    assert inkling is not None
    assert inkling.family == "inkling"
    assert inkling.provider == "offline"
    assert inkling.local is True
    assert inkling.backend == "mlx_llama"
    assert inkling.context_window == 1_048_576
    assert inkling.max_output_tokens == 16_384
    assert inkling.supports_function_calling is True
    assert inkling.supports_reasoning is True
    assert inkling.parameter_count == "26.4B"
    assert inkling.activated_parameters == "3.4B"
    assert inkling.performance_note is not None
    assert "refusal directions" in inkling.performance_note.lower()
    assert "apache-2.0" in inkling.performance_note.lower()

    qwen3_4b = get_model_spec("mlabonne/Qwen3-4B-abliterated")
    assert qwen3_4b is not None
    assert qwen3_4b.family == "qwen"
    assert qwen3_4b.local is True
    assert qwen3_4b.context_window == 40_960
    assert qwen3_4b.supports_function_calling is True
    assert qwen3_4b.supports_reasoning is True
    assert qwen3_4b.parameter_count == "4B"
    assert qwen3_4b.min_transformers_version == "4.51.0"
    assert qwen3_4b.performance_note is not None
    assert "refusal directions" in qwen3_4b.performance_note.lower()

    qwen3_8b = get_model_spec("huihui-ai/Huihui-Qwen3-8B-abliterated-v2")
    assert qwen3_8b is not None
    assert qwen3_8b.family == "qwen"
    assert qwen3_8b.local is True
    assert qwen3_8b.context_window == 40_960
    assert qwen3_8b.supports_function_calling is True
    assert qwen3_8b.supports_reasoning is True
    assert qwen3_8b.parameter_count == "8B"
    assert qwen3_8b.min_transformers_version == "4.51.0"
    assert qwen3_8b.performance_note is not None
    assert "refusal directions" in qwen3_8b.performance_note.lower()

    qwen38_27b = get_model_spec("huihui-ai/Huihui-Qwen3.8-27B-abliterated")
    assert qwen38_27b is not None
    assert qwen38_27b.family == "qwen"
    assert qwen38_27b.local is True
    assert qwen38_27b.backend == "mlx_llama"
    assert qwen38_27b.context_window == 262_144
    assert qwen38_27b.max_output_tokens == 131_072
    assert qwen38_27b.supports_function_calling is True
    assert qwen38_27b.supports_reasoning is True
    assert qwen38_27b.parameter_count == "27B"
    assert qwen38_27b.min_transformers_version == "5.8.0"
    assert qwen38_27b.performance_note is not None
    assert "refusal directions" in qwen38_27b.performance_note.lower()


@pytest.mark.parametrize(
    ("query", "expected_id"),
    [
        (
            "openuncensored/inkling-2-mini-uncensored",
            "OpenUncensored/Inkling-2-Mini-Uncensored",
        ),
        (
            "bartowski/mlabonne_Qwen3-4B-abliterated-GGUF",
            "mlabonne/Qwen3-4B-abliterated",
        ),
        (
            "mlx-community/Qwen3-8B-abliterated-v2-mxfp4",
            "huihui-ai/Huihui-Qwen3-8B-abliterated-v2",
        ),
        (
            "mradermacher/Huihui-Qwen3-8B-abliterated-v2-GGUF",
            "huihui-ai/Huihui-Qwen3-8B-abliterated-v2",
        ),
        (
            "daguoagi/Huihui-Qwen3.8-27B-abliterated-MLX-4bit",
            "huihui-ai/Huihui-Qwen3.8-27B-abliterated",
        ),
        (
            "mradermacher/Huihui-Qwen3.8-27B-abliterated-GGUF",
            "huihui-ai/Huihui-Qwen3.8-27B-abliterated",
        ),
        # Third-party abliterated checkpoints fall back to family specs rather
        # than being misattributed to an unrelated curated publisher.
        (
            "mlabonne/Qwen3-8B-abliterated",
            "Qwen/Qwen3-4B",
        ),
        (
            "mlx-community/Josiefied-Qwen3-4B-abliterated-v1-4bit",
            "Qwen/Qwen3-4B",
        ),
        (
            "notfakerv/Inkling-2-Mini-Abliterated-WSP-GGUF",
            "thinkingmachines/Inkling-2-Mini",
        ),
        # Non-abliterated siblings remain routed to their base specs.
        (
            "mlx-community/Inkling-2-Mini-4bit",
            "thinkingmachines/Inkling-2-Mini",
        ),
    ],
)
def test_infer_model_spec_routes_abliterated_variants(query: str, expected_id: str) -> None:
    """Verify curated abliterated repo IDs resolve accurately without relabeling third-party IDs."""
    spec = infer_model_spec(query)
    assert spec is not None
    assert spec.id == expected_id


def test_offline_provider_and_models_api_expose_abliterated_models() -> None:
    """Verify abliterated models appear in the offline registry and /api/v1/models response."""
    offline_models = {
        model.id: model for model in get_models_for_provider(OnlineModelProviders.OFFLINE)
    }
    for model_id in ABLITERATED_MODEL_IDS:
        assert model_id in offline_models
        assert offline_models[model_id].local is True

    response = asyncio.run(get_available_models())
    api_offline = {model.id: model for model in response.providers["offline"]}
    for model_id in ABLITERATED_MODEL_IDS:
        assert model_id in api_offline
        artifact_backends = {
            artifact["backend"] for artifact in api_offline[model_id].local_artifacts
        }
        assert artifact_backends == EXPECTED_BACKENDS_BY_MODEL[model_id]


def test_curated_local_artifacts_integrity() -> None:
    """Verify uniqueness, valid model references, pinned hashes, and sizes."""
    artifact_ids = [artifact.id for artifact in CURATED_LOCAL_ARTIFACTS]
    assert len(artifact_ids) == len(set(artifact_ids))

    catalog_ids = {spec.id for spec in MODEL_SPECS}
    by_id = {artifact.id: artifact for artifact in CURATED_LOCAL_ARTIFACTS}

    for artifact in CURATED_LOCAL_ARTIFACTS:
        if artifact.modality == "llm":
            assert artifact.model_id in catalog_ids
        if artifact.format == "bundle":
            assert artifact.components
            for component in artifact.components:
                assert HEX40_RE.match(component.revision)
        else:
            assert artifact.revision is not None and HEX40_RE.match(artifact.revision)
        if artifact.format == "gguf":
            assert artifact.sha256 is not None and HEX64_RE.match(artifact.sha256)
            assert artifact.size_bytes is not None and artifact.size_bytes > 0
            if artifact.shards:
                assert artifact.shards[0].filename == artifact.filename
                assert artifact.shards[0].sha256 == artifact.sha256
                assert sum(shard.size_bytes for shard in artifact.shards) == artifact.size_bytes
                for shard in artifact.shards:
                    assert HEX64_RE.match(shard.sha256)
                    assert shard.size_bytes > 0

    for artifact_id in ABLITERATED_ARTIFACT_IDS:
        artifact = by_id[artifact_id]
        assert artifact.size_bytes is not None and artifact.size_bytes > 0
        assert artifact.supports_tool_calling is True
        assert artifact.license == "Apache-2.0"
        assert artifact.requires_auth is False
        if artifact.format == "snapshot":
            assert artifact.allow_patterns is not None
            assert "*.json" in artifact.allow_patterns

    inkling_mlx = by_id["inkling-2-mini-uncensored-mlx"]
    assert "model*.safetensors" in (inkling_mlx.allow_patterns or ())
    assert "tiktoken/*" in (inkling_mlx.allow_patterns or ())


@pytest.mark.parametrize("model_id", ABLITERATED_MODEL_IDS)
def test_runner_routing_and_platform_artifact_support(model_id: str, tmp_path: Path) -> None:
    """Verify mlx_llama on Apple Silicon and llama_server on Linux x86_64."""
    with (
        patch("agents.factory.sys.platform", "darwin"),
        patch("agents.factory.platform.machine", return_value="arm64"),
    ):
        assert AgentFactory._infer_runner_type(model_id) == "mlx_llama"

    with patch("agents.factory.sys.platform", "linux"):
        assert AgentFactory._infer_runner_type(model_id) == "llama_server"

    artifacts = {
        artifact.backend: artifact
        for artifact in CURATED_LOCAL_ARTIFACTS
        if artifact.model_id == model_id
    }
    assert set(artifacts) == EXPECTED_BACKENDS_BY_MODEL[model_id]

    if "mlx_llama" in artifacts:
        mlx_artifact = artifacts["mlx_llama"]
        assert local_artifact_supported(mlx_artifact, system="Darwin", machine="arm64") is True
        assert local_artifact_supported(mlx_artifact, system="Linux", machine="x86_64") is False
        assert AgentFactory._resolve_local_runner_type(
            model_id,
            None,
            {"artifact_id": mlx_artifact.id},
        ) == ("mlx_llama", False)

    if "llama_server" in artifacts:
        gguf_artifact = artifacts["llama_server"]
        runtime_dir = tmp_path / "runtime"
        server = runtime_dir / "cpu" / "llama-server"
        server.parent.mkdir(parents=True, exist_ok=True)
        server.write_bytes(b"binary")
        server.chmod(0o755)
        assert (
            local_artifact_supported(
                gguf_artifact,
                system="Linux",
                machine="x86_64",
                environment={
                    "GEIST_LLAMA_RUNTIME_ROOT": str(runtime_dir),
                    "GEIST_LLAMA_ACCELERATION": "cpu",
                },
            )
            is True
        )
        assert local_artifact_supported(gguf_artifact, system="Darwin", machine="arm64") is False
        assert AgentFactory._resolve_local_runner_type(
            model_id,
            None,
            {"artifact_id": gguf_artifact.id},
        ) == ("llama_server", False)


def test_settings_config_and_backend_detection(tmp_path: Path) -> None:
    """Verify UserSettings integration, Inkling 2 loop detection, and Qwen 3 detection."""
    assert _is_inkling2_model("OpenUncensored/Inkling-2-Mini-Uncensored") is True
    assert _is_qwen3_model("mlabonne/Qwen3-4B-abliterated") is True
    assert _is_qwen3_model("huihui-ai/Huihui-Qwen3-8B-abliterated-v2") is True
    assert _is_qwen3_model("huihui-ai/Huihui-Qwen3.8-27B-abliterated") is True

    now = datetime.datetime.now(datetime.UTC)
    settings = UserSettingsResponse(
        user_settings_id=1,
        user_id=1,
        default_agent_type="local",
        default_local_model="OpenUncensored/Inkling-2-Mini-Uncensored",
        default_local_artifact_id="inkling-2-mini-uncensored-mlx",
        create_date=now,
        update_date=now,
    )
    factory_config = AgentFactoryConfig.from_user_settings(settings)
    assert factory_config.model == "OpenUncensored/Inkling-2-Mini-Uncensored"
    assert factory_config.device_config["artifact_id"] == "inkling-2-mini-uncensored-mlx"

    overridden = AgentFactoryConfig.from_user_settings(
        settings,
        AgentConfigRequest(
            model="huihui-ai/Huihui-Qwen3.8-27B-abliterated",
            artifact_id="qwen3.8-27b-abliterated-q4-k-m-gguf",
        ),
    )
    assert overridden.model == "huihui-ai/Huihui-Qwen3.8-27B-abliterated"
    assert overridden.device_config["artifact_id"] == "qwen3.8-27b-abliterated-q4-k-m-gguf"

    # Platform-filtered lookup selects the supported artifact per host.
    mlx_manager = LocalModelManager(
        tmp_path / "mlx",
        artifact_support=lambda artifact: artifact.backend == "mlx_llama",
    )
    gguf_manager = LocalModelManager(
        tmp_path / "gguf",
        artifact_support=lambda artifact: artifact.backend == "llama_server",
    )
    try:
        assert (
            mlx_manager.find_artifact("OpenUncensored/Inkling-2-Mini-Uncensored").id
            == "inkling-2-mini-uncensored-mlx"
        )
        assert (
            gguf_manager.find_artifact("huihui-ai/Huihui-Qwen3-8B-abliterated-v2").id
            == "qwen3-8b-abliterated-q4-k-m-gguf"
        )
        mlx_support = {item["id"]: item["supported"] for item in mlx_manager.list_artifacts()}
        gguf_support = {item["id"]: item["supported"] for item in gguf_manager.list_artifacts()}
        assert mlx_support["inkling-2-mini-uncensored-mlx"] is True
        assert gguf_support["inkling-2-mini-uncensored-mlx"] is False
        assert gguf_support["qwen3-4b-abliterated-q4-k-m-gguf"] is True
        assert mlx_support["qwen3-4b-abliterated-q4-k-m-gguf"] is False
    finally:
        mlx_manager.shutdown()
        gguf_manager.shutdown()
