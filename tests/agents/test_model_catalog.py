"""Tests for generic model/provider catalog and runner routing."""

import asyncio
import os
import platform
import sys
from unittest.mock import MagicMock, patch

import pytest

from agents.factory import AgentFactory
from agents.model_catalog import (
    MODEL_SPECS,
    PROVIDERS,
    ProviderSpec,
    default_local_model_id,
    get_model_spec,
    get_provider_endpoint,
    infer_model_spec,
    resolve_request_spec,
)


def test_platform_default_uses_qwen38_mlx_and_uses_gguf_on_windows():
    with (
        patch("agents.model_catalog.platform.system", return_value="Darwin"),
        patch("agents.model_catalog.platform.machine", return_value="arm64"),
    ):
        assert default_local_model_id() == "Qwen/Qwen3.8-27B"

    with patch("agents.model_catalog.platform.system", return_value="Windows"):
        assert default_local_model_id() == "Qwen/Qwen3-4B"


def test_union_alpha_is_an_openrouter_preview_with_verified_capabilities():
    spec = get_model_spec("stealth/union-alpha")

    assert spec.provider == "openrouter"
    assert spec.family == "stealth"
    assert spec.backend == "openai_compatible"
    assert spec.local is False
    assert spec.context_window == 262144
    assert spec.max_output_tokens == 131072
    assert spec.supports_vision is True
    assert spec.supports_function_calling is True
    assert spec.supports_streaming is True
    assert spec.supports_reasoning is False
    assert spec.mandatory_reasoning_effort is None
    assert spec.unsupported_parameters == ("n", "frequency_penalty", "presence_penalty", "stop")
    assert "may be retained" in spec.performance_note
    assert "not used for training" in spec.performance_note
    assert PROVIDERS[spec.provider].api_key_env == "OPENROUTER_API_KEY"


def test_catalog_covers_requested_families():
    families = {spec.family for spec in MODEL_SPECS}
    assert {
        "llama",
        "qwen",
        "mistral",
        "phi",
        "smollm",
        "gemma",
        "granite",
        "olmo",
        "glm",
        "gpt-oss",
        "kimi",
        "deepseek",
        "gemini",
    }.issubset(families)


def test_qwen3_8_27b_declares_runtime_compatibility():
    spec = get_model_spec("Qwen/Qwen3.8-27B")

    assert spec.local is True
    assert spec.backend == "mlx_llama"
    assert spec.context_window == 262144
    assert spec.max_output_tokens == 131072
    assert spec.parameter_count == "27B"
    assert spec.min_transformers_version == "5.8.0"
    assert spec.supports_vision is False


@pytest.mark.parametrize(
    "model_id",
    ["Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "Qwen/Qwen3-1.7B"],
)
def test_qwen3_models_declare_architecture_runtime_compatibility(model_id):
    assert get_model_spec(model_id).min_transformers_version == "4.51.0"


def test_registry_only_qwen3_model_declares_runtime_compatibility():
    from agents.architectures.registry import OnlineModelProviders, get_models_for_provider

    offline_models = get_models_for_provider(OnlineModelProviders.OFFLINE)
    qwen3_06b = next(model for model in offline_models if model.id == "Qwen/Qwen3-0.6B")

    assert qwen3_06b.min_transformers_version == "4.51.0"


def test_family_inference_supports_future_finetunes():
    assert infer_model_spec("Qwen/custom-Qwen3-finetune").family == "qwen"
    assert infer_model_spec("mlx-community/Mistral-7B-Instruct-v0.3").family == "mistral"
    assert infer_model_spec("my-org/gemma-3-quantized").family == "gemma"


def test_heavyweight_models_are_server_backed():
    kimi = get_model_spec("kimi-k2.5")
    assert kimi.backend == "openai_compatible"
    assert kimi.local is False
    assert get_provider_endpoint(kimi.provider) == "https://api.moonshot.ai/v1"

    from agents.architectures.registry import get_all_models, provider_from_string

    assert provider_from_string("moonshot") == "moonshot"
    assert "moonshot" in get_all_models()

    hosted_glm = get_model_spec("glm-4.7-flash")
    assert hosted_glm.local is False
    assert get_provider_endpoint(hosted_glm.provider) == "https://api.z.ai/api/paas/v4"

    qwen_max = get_model_spec("qwen/qwen3.8-max")
    assert qwen_max.backend == "openai_compatible"
    assert qwen_max.local is False
    assert get_provider_endpoint(qwen_max.provider) == "https://openrouter.ai/api/v1"

    glm_flash = get_model_spec("z-ai/glm-5.3-flash")
    assert glm_flash.backend == "openai_compatible"
    assert glm_flash.provider == "openrouter"
    assert glm_flash.local is False
    assert glm_flash.context_window == 1048576
    assert glm_flash.max_output_tokens == 131072
    assert glm_flash.parameter_count == "320B"
    assert glm_flash.activated_parameters == "18B"
    assert glm_flash.supports_vision is True
    assert glm_flash.supports_function_calling is True
    assert glm_flash.supports_reasoning is True
    assert glm_flash.supports_streaming is True
    assert glm_flash.recommended is True
    assert glm_flash.mandatory_reasoning_effort == "max"
    assert glm_flash.unsupported_parameters == ()
    assert get_provider_endpoint(glm_flash.provider) == "https://openrouter.ai/api/v1"
    assert get_model_spec("stealth/ox-alpha") is None

    muse = get_model_spec("meta/muse-spark-1.2-contributor")
    assert muse.backend == "openai_compatible"
    assert muse.provider == "openrouter"
    assert muse.local is False
    assert muse.context_window == 1048576
    assert muse.max_output_tokens is None
    assert muse.parameter_count is None
    assert muse.supports_vision is True
    assert muse.supports_function_calling is True
    assert muse.supports_reasoning is True
    assert muse.supports_streaming is True
    assert muse.mandatory_reasoning_effort == "medium"
    assert muse.unsupported_parameters == (
        "frequency_penalty",
        "presence_penalty",
        "stop",
    )

    muse_wonder = get_model_spec("meta/muse-wonder")
    assert muse_wonder.backend == "openai_compatible"
    assert muse_wonder.provider == "openrouter"
    assert muse_wonder.local is False
    assert muse_wonder.family == "muse"
    assert muse_wonder.context_window == 1048576
    assert muse_wonder.max_output_tokens == 943718
    assert muse_wonder.parameter_count is None
    assert muse_wonder.activated_parameters is None
    assert muse_wonder.supports_vision is True
    assert muse_wonder.supports_function_calling is True
    assert muse_wonder.supports_reasoning is True
    assert muse_wonder.supports_streaming is True
    assert muse_wonder.recommended is False
    assert muse_wonder.mandatory_reasoning_effort == "medium"
    assert muse_wonder.unsupported_parameters == (
        "n",
        "frequency_penalty",
        "presence_penalty",
        "stop",
    )
    assert muse_wonder.performance_note is not None
    assert "not ZDR-eligible" in muse_wonder.performance_note
    assert "do not use for confidential workloads" in muse_wonder.performance_note
    assert get_provider_endpoint(muse_wonder.provider) == "https://openrouter.ai/api/v1"

    muse_open = get_model_spec("meta/muse-spark-open")
    assert muse_open.backend == "openai_compatible"
    assert muse_open.provider == "openrouter"
    assert muse_open.local is False
    assert muse_open.family == "muse"
    assert muse_open.context_window == 1048576
    assert muse_open.max_output_tokens == 943718
    assert muse_open.parameter_count == "816B"
    assert muse_open.activated_parameters == "42B"
    assert muse_open.supports_vision is True
    assert muse_open.supports_function_calling is True
    assert muse_open.supports_reasoning is True
    assert muse_open.supports_streaming is True
    assert muse_open.recommended is True
    assert muse_open.mandatory_reasoning_effort == "medium"
    assert muse_open.unsupported_parameters == ("n",)
    assert muse_open.performance_note is not None
    assert "zero-retention routes" in muse_open.performance_note
    assert "Enforce OpenRouter ZDR" in muse_open.performance_note
    assert get_provider_endpoint(muse_open.provider) == "https://openrouter.ai/api/v1"

    muse_13 = get_model_spec("meta/muse-spark-1.3-contributor")
    assert muse_13.backend == "openai_compatible"
    assert muse_13.provider == "openrouter"
    assert muse_13.local is False
    assert muse_13.context_window == 1048576
    assert muse_13.max_output_tokens == 943718
    assert muse_13.parameter_count is None
    assert muse_13.activated_parameters is None
    assert muse_13.supports_vision is True
    assert muse_13.supports_function_calling is True
    assert muse_13.supports_reasoning is True
    assert muse_13.supports_streaming is True
    assert muse_13.recommended is False
    assert muse_13.mandatory_reasoning_effort == "medium"
    assert muse_13.unsupported_parameters == (
        "n",
        "frequency_penalty",
        "presence_penalty",
        "stop",
    )
    assert get_provider_endpoint(muse_13.provider) == "https://openrouter.ai/api/v1"


def test_qwen_max_id_variants_route_to_openrouter_not_local_qwen():
    from agents.architectures.registry import get_all_models, provider_from_string

    assert provider_from_string("openrouter") == "openrouter"
    assert "openrouter" in get_all_models()

    for model_id in ("qwen3.8-max", "alibaba/qwen3.8-max", "Qwen/Qwen3.8-Max"):
        spec = infer_model_spec(model_id)
        assert spec.provider == "openrouter"
        assert spec.local is False


def test_google_gemini38_flash_metadata_is_explicit_and_server_backed():
    flash = get_model_spec("gemini-3.8-flash")

    assert flash.provider == "google"
    assert flash.backend == "openai_compatible"
    assert flash.local is False
    assert flash.context_window == 1048576
    assert flash.max_output_tokens == 65536
    assert flash.supports_vision is True
    assert flash.supports_function_calling is True
    assert flash.supports_reasoning is True
    assert flash.supports_streaming is True
    assert flash.recommended is True
    assert flash.mandatory_reasoning_effort is None
    assert flash.unsupported_parameters == ("n", "temperature", "top_p")
    assert flash.performance_note is not None
    assert "migration checklist by omitting n, temperature, and top_p" in (flash.performance_note)
    assert get_provider_endpoint(flash.provider) == (
        "https://generativelanguage.googleapis.com/v1beta/openai"
    )


@pytest.mark.parametrize(
    "model_id",
    [
        "models/gemini-3.8-flash",
        "google/gemini-3.8-flash",
        "models/gemini-3.8-flash-latest",
        "google/gemini-3.8-flash-preview",
        "gemini-3.8-flash-lite",
    ],
)
def test_gemini38_id_variants_route_to_google(model_id):
    spec = infer_model_spec(model_id)

    assert spec.id == "gemini-3.8-flash"
    assert spec.provider == "google"
    assert spec.local is False


def test_gemini_request_aliases_share_the_canonical_request_contract():
    flash = get_model_spec("gemini-3.8-flash")

    assert flash.aliases
    assert all(resolve_request_spec(alias) is flash for alias in flash.aliases)


def test_catalog_aliases_are_unique_and_do_not_shadow_canonical_ids():
    canonical_ids = {spec.id.lower() for spec in MODEL_SPECS}
    aliases = [alias.lower() for spec in MODEL_SPECS for alias in spec.aliases]

    assert len(aliases) == len(set(aliases))
    assert canonical_ids.isdisjoint(aliases)


def test_openrouter_qwen38_flash_metadata_is_explicit_and_server_backed():
    flash = get_model_spec("qwen/qwen3.8-flash")

    assert flash.provider == "openrouter"
    assert flash.backend == "openai_compatible"
    assert flash.local is False
    assert flash.context_window == 1000000
    assert flash.max_output_tokens == 131072
    assert flash.parameter_count is None
    assert flash.activated_parameters is None
    assert flash.supports_vision is True
    assert flash.supports_function_calling is True
    assert flash.supports_reasoning is True
    assert flash.supports_streaming is True
    assert flash.mandatory_reasoning_effort is None
    assert flash.unsupported_parameters == ("n",)
    assert get_provider_endpoint(flash.provider) == "https://openrouter.ai/api/v1"


def test_openrouter_ember1_metadata_is_explicit_and_server_backed():
    ember = get_model_spec("fireworks/ember-1")

    assert ember.provider == "openrouter"
    assert ember.backend == "openai_compatible"
    assert ember.local is False
    assert ember.family == "ember"
    assert ember.context_window == 1048576
    assert ember.max_output_tokens == 943718
    assert ember.parameter_count is None
    assert ember.activated_parameters is None
    assert ember.supports_vision is True
    assert ember.supports_function_calling is True
    assert ember.supports_reasoning is True
    assert ember.supports_streaming is True
    assert ember.recommended is True
    assert ember.mandatory_reasoning_effort is None
    assert ember.unsupported_parameters == ("n",)
    assert ember.performance_note is not None
    assert "zero retention" in ember.performance_note
    assert get_provider_endpoint(ember.provider) == "https://openrouter.ai/api/v1"


def test_openrouter_gpt61_terra_metadata_is_explicit_and_server_backed():
    terra = get_model_spec("openai/gpt-6.1-terra")

    assert terra.provider == "openrouter"
    assert terra.backend == "openai_compatible"
    assert terra.local is False
    assert terra.family == "gpt"
    assert terra.context_window == 1050000
    assert terra.max_output_tokens == 128000
    assert terra.parameter_count is None
    assert terra.activated_parameters is None
    assert terra.supports_vision is True
    assert terra.supports_function_calling is True
    assert terra.supports_reasoning is True
    assert terra.supports_streaming is True
    assert terra.recommended is False
    assert terra.mandatory_reasoning_effort is None
    assert terra.unsupported_parameters == (
        "n",
        "temperature",
        "top_p",
        "frequency_penalty",
        "presence_penalty",
        "stop",
    )
    assert terra.aliases == ("openai/gpt-6.1-terra-20261026",)
    assert resolve_request_spec(terra.aliases[0]) is terra
    assert terra.performance_note is not None
    assert "Azure provides a zero-retention route" in terra.performance_note
    assert "enforce OpenRouter ZDR" in terra.performance_note
    assert get_provider_endpoint(terra.provider) == "https://openrouter.ai/api/v1"


def test_openrouter_gpt63_astra_metadata_is_explicit_and_server_backed():
    from agents.architectures.registry import get_models_for_provider

    astra = get_model_spec("openai/gpt-6.3-astra")

    assert astra.provider == "openrouter"
    assert astra.backend == "openai_compatible"
    assert astra.local is False
    assert astra.family == "gpt"
    assert astra.context_window == 1050000
    assert astra.max_output_tokens == 128000
    assert astra.parameter_count is None
    assert astra.activated_parameters is None
    assert astra.supports_vision is True
    assert astra.supports_function_calling is True
    assert astra.supports_reasoning is True
    assert astra.supports_streaming is True
    assert astra.recommended is True
    assert astra.mandatory_reasoning_effort == "medium"
    assert astra.unsupported_parameters == (
        "n",
        "temperature",
        "top_p",
        "frequency_penalty",
        "presence_penalty",
        "stop",
    )
    assert astra.aliases == ("openai/gpt-6.3-astra-20261211",)
    assert resolve_request_spec(astra.aliases[0]) is astra
    assert astra.performance_note is not None
    assert "Amazon Bedrock" in astra.performance_note
    assert "enforce OpenRouter ZDR" in astra.performance_note
    assert get_provider_endpoint(astra.provider) == "https://openrouter.ai/api/v1"

    api_model = next(
        model
        for model in get_models_for_provider("openrouter")
        if model.id == "openai/gpt-6.3-astra"
    )
    assert api_model.to_dict()["backend"] == "openai_compatible"
    assert api_model.to_dict()["supports_function_calling"] is True


def test_openrouter_glm54_metadata_is_explicit_and_server_backed():
    glm = get_model_spec("z-ai/glm-5.4")

    assert glm is not None
    assert glm.provider == "openrouter"
    assert glm.backend == "openai_compatible"
    assert glm.local is False
    assert glm.family == "glm"
    assert glm.context_window == 1048576
    assert glm.max_output_tokens == 943718
    assert glm.supports_vision is True
    assert glm.supports_function_calling is True
    assert glm.supports_reasoning is True
    assert glm.supports_streaming is True
    assert glm.recommended is True
    assert glm.mandatory_reasoning_effort is None
    assert glm.unsupported_parameters == ("n",)
    assert glm.aliases == ("z-ai/glm-5.4-20261202",)
    assert resolve_request_spec(glm.aliases[0]) is glm
    assert glm.performance_note is not None
    assert "OpenRouter ZDR" in glm.performance_note
    assert get_provider_endpoint(glm.provider) == "https://openrouter.ai/api/v1"


def test_openrouter_minimax_m4_metadata_is_explicit_and_server_backed():
    minimax = get_model_spec("minimax/minimax-m4")

    assert minimax is not None
    assert minimax.provider == "openrouter"
    assert minimax.backend == "openai_compatible"
    assert minimax.local is False
    assert minimax.family == "minimax"
    assert minimax.context_window == 1000000
    assert minimax.max_output_tokens == 524288
    assert minimax.parameter_count == "2.74T"
    assert minimax.activated_parameters == "66B"
    assert minimax.supports_vision is True
    assert minimax.supports_function_calling is True
    assert minimax.supports_reasoning is True
    assert minimax.supports_streaming is True
    assert minimax.recommended is True
    assert minimax.mandatory_reasoning_effort is None
    assert minimax.unsupported_parameters == (
        "n",
        "frequency_penalty",
        "presence_penalty",
        "stop",
    )
    assert minimax.aliases == ("minimax/minimax-m4-20261203",)
    assert resolve_request_spec(minimax.aliases[0]) is minimax
    assert minimax.performance_note is not None
    assert "non-ZDR" in minimax.performance_note
    assert get_provider_endpoint(minimax.provider) == "https://openrouter.ai/api/v1"


def test_openrouter_deepseek_v4_pro_0813_metadata_is_explicit_and_server_backed():
    pro = get_model_spec("deepseek/deepseek-v4-pro-0813")

    assert pro is not None
    assert pro.provider == "openrouter"
    assert pro.backend == "openai_compatible"
    assert pro.local is False
    assert pro.family == "deepseek"
    assert pro.context_window == 1048576
    assert pro.max_output_tokens == 393216
    assert pro.supports_vision is False
    assert pro.supports_function_calling is True
    assert pro.supports_reasoning is True
    assert pro.supports_streaming is True
    assert pro.recommended is True
    assert pro.mandatory_reasoning_effort is None
    assert pro.unsupported_parameters == ("n",)
    assert pro.aliases == ("deepseek/deepseek-v4-pro-20260813",)
    assert resolve_request_spec(pro.aliases[0]) is pro
    assert pro.performance_note is not None
    assert "OpenRouter ZDR" in pro.performance_note
    assert get_provider_endpoint(pro.provider) == "https://openrouter.ai/api/v1"


def test_openrouter_particle1_metadata_is_explicit_and_server_backed():
    particle = get_model_spec("particle-ai/particle-1")

    assert particle.provider == "openrouter"
    assert particle.backend == "openai_compatible"
    assert particle.local is False
    assert particle.family == "particle"
    assert particle.context_window == 1048576
    assert particle.max_output_tokens == 131072
    assert particle.parameter_count is None
    assert particle.activated_parameters is None
    assert particle.supports_vision is True
    assert particle.supports_function_calling is True
    assert particle.supports_reasoning is True
    assert particle.supports_streaming is True
    assert particle.recommended is False
    assert particle.mandatory_reasoning_effort is None
    assert particle.unsupported_parameters == ("n",)
    assert particle.aliases == ("particle-ai/particle-1-20261027",)
    assert resolve_request_spec(particle.aliases[0]) is particle
    assert particle.performance_note is not None
    assert "single Particle route is ZDR-listed" in particle.performance_note
    assert "enforce OpenRouter ZDR" in particle.performance_note
    assert get_provider_endpoint(particle.provider) == "https://openrouter.ai/api/v1"


def test_openrouter_mercury3_metadata_is_explicit_and_server_backed():
    mercury = get_model_spec("inception/mercury-3")

    assert mercury.provider == "openrouter"
    assert mercury.backend == "openai_compatible"
    assert mercury.local is False
    assert mercury.family == "mercury"
    assert mercury.context_window == 1000000
    assert mercury.max_output_tokens == 131072
    assert mercury.parameter_count is None
    assert mercury.activated_parameters is None
    assert mercury.supports_vision is False
    assert mercury.supports_function_calling is True
    assert mercury.supports_reasoning is True
    assert mercury.supports_streaming is True
    assert mercury.recommended is False
    assert mercury.mandatory_reasoning_effort is None
    assert mercury.unsupported_parameters == (
        "n",
        "top_p",
        "frequency_penalty",
        "presence_penalty",
    )
    assert mercury.performance_note is not None
    assert "enforce OpenRouter ZDR" in mercury.performance_note
    assert get_provider_endpoint(mercury.provider) == "https://openrouter.ai/api/v1"


def test_openrouter_ling31_flash_metadata_is_explicit_and_server_backed():
    ling = get_model_spec("inclusionai/ling-3.1-flash")

    assert ling.provider == "openrouter"
    assert ling.backend == "openai_compatible"
    assert ling.local is False
    assert ling.family == "ling"
    assert ling.context_window == 262144
    assert ling.max_output_tokens == 32768
    assert ling.parameter_count == "560B"
    assert ling.activated_parameters == "25B"
    assert ling.supports_vision is False
    assert ling.supports_function_calling is True
    assert ling.supports_reasoning is True
    assert ling.supports_streaming is True
    assert ling.recommended is False
    assert ling.mandatory_reasoning_effort is None
    assert ling.unsupported_parameters == ("n",)
    assert ling.performance_note is not None
    assert "Novita" in ling.performance_note
    assert "zero retention" in ling.performance_note
    assert get_provider_endpoint(ling.provider) == "https://openrouter.ai/api/v1"


def test_openrouter_deepseek_v41_flash_1017_metadata_is_explicit_and_server_backed():
    flash = get_model_spec("deepseek/deepseek-v4.1-flash-1017")

    assert flash.provider == "openrouter"
    assert flash.backend == "openai_compatible"
    assert flash.local is False
    assert flash.family == "deepseek"
    assert flash.context_window == 1048576
    assert flash.max_output_tokens == 393216
    assert flash.parameter_count is None
    assert flash.activated_parameters is None
    assert flash.supports_vision is True
    assert flash.supports_function_calling is True
    assert flash.supports_reasoning is True
    assert flash.supports_streaming is True
    assert flash.recommended is True
    assert flash.mandatory_reasoning_effort is None
    assert flash.unsupported_parameters == ("n",)
    assert flash.performance_note is not None
    assert "enforce OpenRouter ZDR" in flash.performance_note
    assert get_provider_endpoint(flash.provider) == "https://openrouter.ai/api/v1"
    assert resolve_request_spec("deepseek/deepseek-v4.1-flash") is flash


def test_local_deepseek_v41_flash_1214_metadata_and_curated_repo_routing(monkeypatch):
    local_ds = get_model_spec("deepseek-ai/DeepSeek-V4.1-Flash-1214")
    hosted_ds = get_model_spec("deepseek/deepseek-v4.1-flash-1017")

    assert local_ds is not None
    assert hosted_ds is not None
    assert local_ds is not hosted_ds
    assert local_ds.provider == "offline"
    assert local_ds.backend == "llama_server"
    assert local_ds.local is True
    assert local_ds.family == "deepseek"
    assert local_ds.gated is False
    assert local_ds.context_window == 1048576
    assert local_ds.max_output_tokens == 393216
    assert local_ds.parameter_count == "748B"
    assert local_ds.activated_parameters == "16B"
    assert local_ds.supports_function_calling is True
    assert local_ds.supports_reasoning is True
    assert local_ds.min_transformers_version is None
    assert infer_model_spec("ggml-org/DeepSeek-V4.1-Flash-1214-GGUF") is local_ds

    monkeypatch.setattr("agents.factory.sys.platform", "linux")
    assert AgentFactory._infer_runner_type("deepseek-ai/DeepSeek-V4.1-Flash-1214") == "llama_server"

    monkeypatch.setattr("agents.factory.sys.platform", "darwin")
    monkeypatch.setattr("agents.factory.platform.machine", lambda: "arm64")
    assert AgentFactory._infer_runner_type("deepseek-ai/DeepSeek-V4.1-Flash-1214") == "llama_server"


def test_openrouter_hy4_metadata_is_explicit_and_server_backed():
    hy4 = get_model_spec("tencent/hy4")

    assert hy4.provider == "openrouter"
    assert hy4.backend == "openai_compatible"
    assert hy4.local is False
    assert hy4.family == "hy"
    assert hy4.context_window == 1048576
    assert hy4.max_output_tokens == 65536
    assert hy4.parameter_count is None
    assert hy4.activated_parameters is None
    assert hy4.supports_vision is True
    assert hy4.supports_function_calling is True
    assert hy4.supports_reasoning is True
    assert hy4.supports_streaming is True
    assert hy4.mandatory_reasoning_effort is None
    assert hy4.unsupported_parameters == (
        "n",
        "top_p",
        "frequency_penalty",
        "presence_penalty",
    )
    assert hy4.performance_note is not None
    assert "Stable single-provider Tencent route" in hy4.performance_note
    assert "Enforce OpenRouter ZDR" in hy4.performance_note
    assert "EU in-region routing is unavailable" in hy4.performance_note
    assert get_provider_endpoint(hy4.provider) == "https://openrouter.ai/api/v1"
    assert resolve_request_spec("tencent/hy4-20261104") is hy4


def test_openrouter_hy4_preview_remains_available_for_existing_settings():
    preview = get_model_spec("tencent/hy4-preview")

    assert preview.provider == "openrouter"
    assert preview.local is False
    assert preview.context_window == 1048576
    assert preview.max_output_tokens == 64000
    assert preview.parameter_count == "770B"
    assert preview.activated_parameters == "49B"
    assert preview.supports_vision is False
    assert preview.supports_function_calling is True
    assert preview.unsupported_parameters == (
        "n",
        "top_p",
        "frequency_penalty",
        "presence_penalty",
    )


def test_openrouter_granite42_8b_metadata_is_explicit_and_server_backed():
    granite = get_model_spec("ibm-granite/granite-4.2-8b")

    assert granite.provider == "openrouter"
    assert granite.backend == "openai_compatible"
    assert granite.local is False
    assert granite.family == "granite"
    assert granite.context_window == 131072
    assert granite.max_output_tokens == 117964
    assert granite.parameter_count == "8B"
    assert granite.activated_parameters is None
    assert granite.supports_vision is False
    assert granite.supports_function_calling is True
    assert granite.supports_reasoning is True
    assert granite.supports_streaming is True
    assert granite.recommended is True
    assert granite.mandatory_reasoning_effort is None
    assert granite.unsupported_parameters == ("n",)
    assert get_provider_endpoint(granite.provider) == "https://openrouter.ai/api/v1"


def test_openrouter_grok_46_metadata_is_explicit_and_server_backed():
    grok = get_model_spec("x-ai/grok-4.6")

    assert grok.provider == "openrouter"
    assert grok.backend == "openai_compatible"
    assert grok.local is False
    assert grok.context_window == 500000
    assert grok.max_output_tokens is None
    assert grok.parameter_count is None
    assert grok.supports_vision is True
    assert grok.supports_function_calling is True
    assert grok.supports_reasoning is True
    assert grok.supports_streaming is True
    assert grok.mandatory_reasoning_effort == "high"
    assert grok.unsupported_parameters == (
        "frequency_penalty",
        "presence_penalty",
        "stop",
    )
    assert get_provider_endpoint(grok.provider) == "https://openrouter.ai/api/v1"


def test_openrouter_grok_47_metadata_is_explicit_and_server_backed():
    grok = get_model_spec("x-ai/grok-4.7")

    assert grok.provider == "openrouter"
    assert grok.backend == "openai_compatible"
    assert grok.local is False
    assert grok.family == "grok"
    assert grok.context_window == 500000
    assert grok.max_output_tokens == 450000
    assert grok.parameter_count is None
    assert grok.activated_parameters is None
    assert grok.supports_vision is True
    assert grok.supports_function_calling is True
    assert grok.supports_reasoning is True
    assert grok.supports_streaming is True
    assert grok.recommended is True
    assert grok.mandatory_reasoning_effort == "high"
    assert grok.unsupported_parameters == (
        "n",
        "frequency_penalty",
        "presence_penalty",
        "stop",
    )
    assert grok.performance_note is not None
    assert "Enforce OpenRouter ZDR" in grok.performance_note
    assert get_provider_endpoint(grok.provider) == "https://openrouter.ai/api/v1"


def test_openrouter_claude_opus_55_metadata_is_explicit_and_server_backed():
    opus = get_model_spec("anthropic/claude-opus-5.5")

    assert opus.provider == "openrouter"
    assert opus.backend == "openai_compatible"
    assert opus.local is False
    assert opus.family == "claude"
    assert opus.context_window == 1000000
    assert opus.max_output_tokens == 128000
    assert opus.parameter_count is None
    assert opus.activated_parameters is None
    assert opus.supports_vision is True
    assert opus.supports_function_calling is True
    assert opus.supports_reasoning is True
    assert opus.supports_streaming is True
    assert opus.recommended is True
    assert opus.mandatory_reasoning_effort == "high"
    assert opus.unsupported_parameters == (
        "n",
        "temperature",
        "top_p",
        "frequency_penalty",
        "presence_penalty",
    )
    assert opus.performance_note is not None
    assert "Enforce OpenRouter ZDR" in opus.performance_note
    assert get_provider_endpoint(opus.provider) == "https://openrouter.ai/api/v1"


def test_openrouter_claude_sonnet_55_metadata_is_explicit_and_server_backed():
    sonnet = get_model_spec("anthropic/claude-sonnet-5.5")

    assert sonnet.provider == "openrouter"
    assert sonnet.backend == "openai_compatible"
    assert sonnet.local is False
    assert sonnet.family == "claude"
    assert sonnet.context_window == 1000000
    assert sonnet.max_output_tokens == 128000
    assert sonnet.parameter_count is None
    assert sonnet.activated_parameters is None
    assert sonnet.supports_vision is True
    assert sonnet.supports_function_calling is True
    assert sonnet.supports_reasoning is True
    assert sonnet.supports_streaming is True
    assert sonnet.recommended is True
    assert sonnet.mandatory_reasoning_effort == "high"
    assert sonnet.unsupported_parameters == (
        "n",
        "temperature",
        "top_p",
        "frequency_penalty",
        "presence_penalty",
    )
    assert sonnet.performance_note is not None
    assert "Enforce OpenRouter ZDR routing" in sonnet.performance_note
    assert get_provider_endpoint(sonnet.provider) == "https://openrouter.ai/api/v1"


def test_openrouter_claude_haiku_55_metadata_is_explicit_and_server_backed():
    haiku = get_model_spec("anthropic/claude-haiku-5.5")

    assert haiku.provider == "openrouter"
    assert haiku.backend == "openai_compatible"
    assert haiku.local is False
    assert haiku.family == "claude"
    assert haiku.context_window == 1000000
    assert haiku.max_output_tokens == 128000
    assert haiku.parameter_count is None
    assert haiku.activated_parameters is None
    assert haiku.supports_vision is True
    assert haiku.supports_function_calling is True
    assert haiku.supports_reasoning is True
    assert haiku.supports_streaming is True
    assert haiku.recommended is True
    assert haiku.mandatory_reasoning_effort is None
    assert haiku.unsupported_parameters == (
        "n",
        "temperature",
        "top_p",
        "frequency_penalty",
        "presence_penalty",
    )
    assert haiku.performance_note is not None
    assert "Enforce OpenRouter ZDR routing" in haiku.performance_note
    assert get_provider_endpoint(haiku.provider) == "https://openrouter.ai/api/v1"


@pytest.mark.parametrize(
    "model_id",
    [
        "Qwen/Qwen2.5-3B-Instruct",
        "Qwen/Qwen3-4B",
        "mistralai/Mistral-7B-Instruct-v0.3",
        "microsoft/Phi-4-mini-instruct",
        "HuggingFaceTB/SmolLM3-3B",
        "google/gemma-3-1b-it",
        "ibm-granite/granite-3.3-8b-instruct",
        "allenai/Olmo-3-7B-Instruct",
        "zai-org/glm-4-9b-chat-hf",
        "openai/gpt-oss-20b",
    ],
)
def test_standard_local_models_use_generic_runner(model_id):
    if sys.platform in {"win32", "linux"}:
        expected = "llama_server"
    elif sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
        expected = "mlx_llama"
    else:
        expected = "transformers"
    assert AgentFactory._infer_runner_type(model_id) == expected


@pytest.mark.parametrize(
    ("model_id", "recommended"),
    [
        ("muse-spark-1.1", False),
        ("muse-spark-1.2", False),
        ("muse-spark-1.3", True),
    ],
)
def test_meta_model_api_catalog_options(model_id, recommended):
    model = get_model_spec(model_id)

    assert model.provider == "meta"
    assert model.backend == "openai_compatible"
    assert model.local is False
    assert model.context_window == 1048576
    assert model.max_output_tokens is None
    assert model.parameter_count is None
    assert model.supports_vision is True
    assert model.supports_function_calling is True
    assert model.supports_reasoning is True
    assert model.supports_streaming is True
    assert model.unsupported_parameters == (
        "frequency_penalty",
        "presence_penalty",
        "stop",
        "n",
    )
    assert model.recommended is recommended
    assert get_provider_endpoint(model.provider) == "https://api.meta.ai/v1"


@pytest.mark.parametrize(
    "model_id",
    [
        "Qwen/Qwen2.5-3B-Instruct",
        "Qwen/Qwen3-4B",
        "Qwen/Qwen3.8-27B",
        "mistralai/Mistral-7B-Instruct-v0.3",
        "microsoft/Phi-4-mini-instruct",
        "HuggingFaceTB/SmolLM3-3B",
        "google/gemma-3-1b-it",
        "ibm-granite/granite-3.3-8b-instruct",
        "allenai/Olmo-3-7B-Instruct",
        "zai-org/glm-4-9b-chat-hf",
        "openai/gpt-oss-20b",
    ],
)
def test_local_catalog_models_use_managed_runner_on_linux(model_id):
    with patch("agents.factory.sys.platform", "linux"):
        assert AgentFactory._infer_runner_type(model_id) == "llama_server"


@pytest.mark.parametrize(
    "host_platform, machine, model_id, expected_runner",
    [
        ("linux", "x86_64", "Qwen/Qwen3-4B", "llama_server"),
        ("win32", "AMD64", "Qwen/Qwen3-4B", "llama_server"),
        ("darwin", "arm64", "Qwen/Qwen3-4B", "mlx_llama"),
        ("darwin", "x86_64", "Qwen/Qwen3-4B", "transformers"),
        ("darwin", "x86_64", "Qwen/Qwen3.8-27B", "mlx_llama"),
    ],
)
def test_platform_runner_selection(host_platform, machine, model_id, expected_runner):
    with (
        patch("agents.factory.sys.platform", host_platform),
        patch("agents.factory.platform.machine", return_value=machine),
    ):
        assert AgentFactory._infer_runner_type(model_id) == expected_runner


def test_unknown_huggingface_model_uses_generic_runner():
    expected = "llama_server" if sys.platform in {"win32", "linux"} else "transformers"
    assert AgentFactory._infer_runner_type("new-org/future-causal-lm") == expected
    assert AgentFactory._infer_runner_type("new-org/future-8B-instruct") == expected


@pytest.mark.parametrize(
    "model_id, expected_parameters",
    [
        ("meta-llama/Meta-Llama-3.1-70B-Instruct", "70B"),
        ("Qwen/Qwen3-32B", "32B"),
        ("future-org/Future-8x22B-Instruct", "176B"),
        ("future-org/Future-1T-Instruct", "1000B"),
    ],
)
def test_future_heavyweight_ids_default_to_server(model_id, expected_parameters):
    spec = infer_model_spec(model_id)
    assert spec.local is False
    assert spec.provider == "self-hosted"
    assert spec.parameter_count == expected_parameters
    with pytest.raises(ValueError, match="server-backed"):
        AgentFactory._infer_runner_type(model_id)


def test_explicit_runner_override_allows_large_local_model():
    context = MagicMock()
    with patch("agents.local_agent.LocalAgent") as local_agent:
        AgentFactory.create_agent(
            "local",
            context,
            model="future-org/Future-70B-Instruct",
            runner_type="transformers",
        )
    assert local_agent.call_args.kwargs["runner_type"] == "transformers"
    assert local_agent.call_args.kwargs["device_config"]["allow_server_backed"] is True


def test_environment_runner_override_precedes_catalog_inference():
    context = MagicMock()
    with (
        patch.dict(os.environ, {"GEIST_LOCAL_RUNNER": "transformers"}),
        patch("agents.local_agent.LocalAgent") as local_agent,
    ):
        AgentFactory.create_agent(
            "local",
            context,
            model="meta-llama/Meta-Llama-3.1-8B-Instruct",
            device_config={
                "device": "cpu",
                "llama_backend": "gpu",
                "llama_gpu_device_ids": ["gpu-inert"],
            },
        )

    assert local_agent.call_args.kwargs["runner_type"] == "transformers"
    assert local_agent.call_args.kwargs["device_config"] == {"device": "cpu"}


def test_explicit_runner_argument_precedes_environment_override():
    context = MagicMock()
    with (
        patch.dict(os.environ, {"GEIST_LOCAL_RUNNER": "transformers"}),
        patch("agents.local_agent.LocalAgent") as local_agent,
    ):
        AgentFactory.create_agent(
            "local",
            context,
            model="meta-llama/Meta-Llama-3.1-8B-Instruct",
            runner_type="mlx_llama",
        )

    assert local_agent.call_args.kwargs["runner_type"] == "mlx_llama"


def test_existing_llama_id_preserves_optimized_runner():
    expected = "llama_server" if sys.platform in {"win32", "linux"} else "mlx_llama"
    assert AgentFactory._infer_runner_type("meta-llama/Meta-Llama-3.1-8B-Instruct") == expected


@pytest.mark.parametrize(
    "model_id",
    [
        "kimi-k2.5",
        "moonshotai/Kimi-K2.5",
        "glm-4.7-flash",
        "zai-org/GLM-4.7-Flash",
        "meta-llama/Llama-3.3-70B-Instruct",
        "Qwen/Qwen2.5-72B-Instruct",
        "mistralai/Mixtral-8x7B-Instruct-v0.1",
        "openai/gpt-oss-120b",
        "zai-org/GLM-5.2",
        "deepseek-ai/DeepSeek-R1",
        "x-ai/grok-4.6",
        "x-ai/grok-4.7",
        "anthropic/claude-opus-5.5",
        "anthropic/claude-sonnet-5.5",
        "anthropic/claude-haiku-5.5",
        "openai/gpt-6.1-terra",
        "openai/gpt-6.1-terra-20261026",
        "openai/gpt-6.3-astra",
        "openai/gpt-6.3-astra-20261211",
        "particle-ai/particle-1",
        "particle-ai/particle-1-20261027",
        "z-ai/glm-5.4",
        "z-ai/glm-5.4-20261202",
        "minimax/minimax-m4",
        "minimax/minimax-m4-20261203",
        "deepseek/deepseek-v4-pro-0813",
        "deepseek/deepseek-v4-pro-20260813",
        "fireworks/ember-1",
        "inception/mercury-3",
        "inclusionai/ling-3.1-flash",
        "qwen/qwen3.8-max",
        "qwen3.8-max",
        "qwen/qwen3.8-flash",
        "deepseek/deepseek-v4.1-flash-1017",
        "deepseek/deepseek-v4.1-flash",
        "ibm-granite/granite-4.2-8b",
        "tencent/hy4",
        "tencent/hy4-preview",
        "z-ai/glm-5.3-flash",
        "meta/muse-spark-1.2-contributor",
        "meta/muse-wonder",
        "meta/muse-spark-open",
        "meta/muse-spark-1.3-contributor",
        "stealth/union-alpha",
        "muse-spark-1.1",
        "muse-spark-1.2",
        "muse-spark-1.3",
        "gemini-3.8-flash",
    ],
)
def test_server_model_cannot_be_accidentally_loaded_locally(model_id):
    with pytest.raises(ValueError, match="server-backed"):
        AgentFactory._infer_runner_type(model_id)


@pytest.mark.parametrize("model_id", ["kimi-k2.5", "moonshotai/Kimi-K2.5"])
def test_server_model_infers_openai_compatible_provider_endpoint(model_id):
    context = MagicMock()
    with patch("agents.online_agent.OnlineAgent") as online_agent:
        AgentFactory.create_agent("online", context, model=model_id)
    assert online_agent.call_args.kwargs["base_url"] == "https://api.moonshot.ai/v1"


def test_hosted_glm_infers_zai_endpoint():
    context = MagicMock()
    with patch("agents.online_agent.OnlineAgent") as online_agent:
        AgentFactory.create_agent("online", context, model="glm-4.7-flash")
    assert online_agent.call_args.kwargs["base_url"] == "https://api.z.ai/api/paas/v4"


@pytest.mark.parametrize(
    "model_id",
    ["openai/gpt-6.1-terra", "openai/gpt-6.1-terra-20261026"],
)
def test_gpt61_terra_infers_openrouter_endpoint(model_id):
    context = MagicMock()
    with patch("agents.online_agent.OnlineAgent") as online_agent:
        AgentFactory.create_agent("online", context, model=model_id)

    assert online_agent.call_args.kwargs["base_url"] == "https://openrouter.ai/api/v1"


@pytest.mark.parametrize(
    "model_id",
    ["openai/gpt-6.3-astra", "openai/gpt-6.3-astra-20261211"],
)
def test_gpt63_astra_infers_openrouter_endpoint(model_id):
    context = MagicMock()
    with patch("agents.online_agent.OnlineAgent") as online_agent:
        AgentFactory.create_agent("online", context, model=model_id)

    assert online_agent.call_args.kwargs["base_url"] == "https://openrouter.ai/api/v1"


@pytest.mark.parametrize(
    "model_id",
    [
        "gemini-3.8-flash",
        "models/gemini-3.8-flash",
        "google/gemini-3.8-flash",
        "models/gemini-3.8-flash-latest",
        "google/gemini-3.8-flash-preview",
    ],
)
def test_google_gemini_model_infers_compatible_endpoint(model_id):
    context = MagicMock()
    with patch("agents.online_agent.OnlineAgent") as online_agent:
        AgentFactory.create_agent("online", context, model=model_id)
    assert online_agent.call_args.kwargs["base_url"] == (
        "https://generativelanguage.googleapis.com/v1beta/openai"
    )


@pytest.mark.parametrize(
    "model_id",
    [
        "x-ai/grok-4.6",
        "x-ai/grok-4.7",
        "anthropic/claude-opus-5.5",
        "anthropic/claude-sonnet-5.5",
        "anthropic/claude-haiku-5.5",
        "particle-ai/particle-1",
        "particle-ai/particle-1-20261027",
        "z-ai/glm-5.4",
        "z-ai/glm-5.4-20261202",
        "minimax/minimax-m4",
        "minimax/minimax-m4-20261203",
        "deepseek/deepseek-v4-pro-0813",
        "deepseek/deepseek-v4-pro-20260813",
        "fireworks/ember-1",
        "inception/mercury-3",
        "inclusionai/ling-3.1-flash",
        "qwen/qwen3.8-max",
        "qwen3.8-max",
        "qwen/qwen3.8-flash",
        "ibm-granite/granite-4.2-8b",
        "deepseek/deepseek-v4.1-flash-1017",
        "deepseek/deepseek-v4.1-flash",
        "tencent/hy4",
        "tencent/hy4-preview",
        "z-ai/glm-5.3-flash",
        "meta/muse-spark-1.2-contributor",
        "meta/muse-wonder",
        "meta/muse-spark-open",
        "meta/muse-spark-1.3-contributor",
        "stealth/union-alpha",
    ],
)
def test_openrouter_model_infers_openrouter_endpoint(model_id):
    context = MagicMock()
    with patch("agents.online_agent.OnlineAgent") as online_agent:
        AgentFactory.create_agent("online", context, model=model_id)
    assert online_agent.call_args.kwargs["base_url"] == "https://openrouter.ai/api/v1"


@pytest.mark.parametrize(
    "model_id",
    ["muse-spark-1.1", "muse-spark-1.2", "muse-spark-1.3"],
)
def test_meta_model_infers_first_party_endpoint(model_id):
    context = MagicMock()
    with patch("agents.online_agent.OnlineAgent") as online_agent:
        AgentFactory.create_agent("online", context, model=model_id)
    assert online_agent.call_args.kwargs["base_url"] == "https://api.meta.ai/v1"


def test_self_hosted_model_requires_endpoint_or_environment():
    context = MagicMock()
    with (
        patch.dict(os.environ, {}, clear=True),
        pytest.raises(ValueError, match="OPENAI_COMPATIBLE_BASE_URL"),
    ):
        AgentFactory.create_agent("online", context, model="openai/gpt-oss-120b")


def test_self_hosted_model_uses_environment_endpoint():
    context = MagicMock()
    with (
        patch.dict(
            os.environ,
            {"OPENAI_COMPATIBLE_BASE_URL": "http://inference:8000/v1/"},
            clear=True,
        ),
        patch("agents.online_agent.OnlineAgent") as online_agent,
    ):
        AgentFactory.create_agent("online", context, model="openai/gpt-oss-120b")
    assert online_agent.call_args.kwargs["base_url"] == "http://inference:8000/v1"


def test_lazy_registry_does_not_import_every_backend():
    from agents.architectures.registry import clear_registry, get_registry, register_all_runners

    clear_registry()
    register_all_runners()
    raw_values = get_registry().list()
    assert isinstance(raw_values["mlx_llama"], tuple)
    assert isinstance(raw_values["transformers"], tuple)
    assert isinstance(raw_values["llama_server"], tuple)


def test_model_api_metadata_contains_performance_fields():
    from agents.architectures.registry import (
        OnlineModelProviders,
        get_model_by_id,
        get_models_for_provider,
    )

    local_models = get_models_for_provider(OnlineModelProviders.OFFLINE)
    local_glm = next(model for model in local_models if model.id == "zai-org/glm-4-9b-chat-hf")
    assert local_glm.backend == "transformers"
    assert local_glm.local is True

    hosted_models = get_models_for_provider("self-hosted")
    glm = next(model for model in hosted_models if model.id == "zai-org/GLM-4.7-Flash")
    payload = glm.to_dict()
    assert payload["backend"] == "openai_compatible"
    assert payload["supports_reasoning"] is True
    assert payload["activated_parameters"] == "3B"
    assert "vLLM/SGLang" in payload["performance_note"]

    gpt_oss = get_model_by_id("openai/gpt-oss-20b")
    assert gpt_oss.optional_dependencies == ("kernels",)

    # Mistral also exists in the legacy Hugging Face provider list. Direct
    # lookup should return the catalog-enriched local record.
    mistral = get_model_by_id("mistralai/Mistral-7B-Instruct-v0.3")
    assert mistral.backend == "transformers"
    assert mistral.local is True
    assert mistral.provider == OnlineModelProviders.OFFLINE


def test_future_provider_does_not_require_enum_change(monkeypatch):
    from agents.architectures.registry import (
        STATIC_MODELS,
        ModelInfo,
        get_all_models,
        get_provider_ids,
        provider_from_string,
    )

    monkeypatch.setitem(
        PROVIDERS,
        "future-provider",
        ProviderSpec(
            "future-provider",
            "Future Provider",
            "https://future.example/v1",
            "FUTURE_API_KEY",
        ),
    )
    model = ModelInfo(
        id="future-model",
        name="Future Model",
        provider="future-provider",
    )
    monkeypatch.setitem(STATIC_MODELS, "future-provider", [model])

    assert provider_from_string("future-provider") == "future-provider"
    assert "future-provider" in get_provider_ids()
    assert get_all_models()["future-provider"] == [model]
    assert model.to_dict()["provider"] == "future-provider"


def test_model_routes_serialize_string_backed_providers():
    from fastapi import HTTPException

    from agents.architectures.registry import get_all_models, provider_to_string
    from app.api.v1.endpoints.models import (
        get_available_models,
        get_models_by_provider,
        get_providers,
    )

    provider_ids = asyncio.run(get_providers())
    assert "offline" in provider_ids
    assert "anthropic" in provider_ids
    assert "moonshot" in provider_ids
    assert "openrouter" in provider_ids
    assert "meta" in provider_ids
    assert "google" in provider_ids
    assert "huggingface" not in provider_ids
    assert "self-hosted" not in provider_ids

    response = asyncio.run(get_available_models())
    assert "offline" in response.providers
    assert "anthropic" in response.providers
    assert "openrouter" in response.providers
    assert "meta" in response.providers
    assert "google" in response.providers
    assert "huggingface" not in response.providers
    assert "self-hosted" not in response.providers
    assert any(model.id == "gemini-3.8-flash" for model in response.providers["google"])
    assert any(model.id == "x-ai/grok-4.6" for model in response.providers["openrouter"])
    assert any(model.id == "x-ai/grok-4.7" for model in response.providers["openrouter"])
    assert any(
        model.id == "anthropic/claude-opus-5.5" for model in response.providers["openrouter"]
    )
    assert any(
        model.id == "anthropic/claude-sonnet-5.5" for model in response.providers["openrouter"]
    )
    assert any(
        model.id == "ibm-granite/granite-4.2-8b"
        for model in response.providers["openrouter"]
    )
    assert any(
        model.id == "anthropic/claude-haiku-5.5" for model in response.providers["openrouter"]
    )
    assert any(model.id == "particle-ai/particle-1" for model in response.providers["openrouter"])
    assert any(
        model.id == "z-ai/glm-5.4"
        for model in response.providers["openrouter"]
    )
    assert any(
        model.id == "minimax/minimax-m4"
        for model in response.providers["openrouter"]
    )
    assert any(
        model.id == "deepseek/deepseek-v4-pro-0813"
        for model in response.providers["openrouter"]
    )
    assert any(model.id == "fireworks/ember-1" for model in response.providers["openrouter"])
    assert any(model.id == "inception/mercury-3" for model in response.providers["openrouter"])
    assert any(
        model.id == "inclusionai/ling-3.1-flash" for model in response.providers["openrouter"]
    )
    assert any(model.id == "qwen/qwen3.8-flash" for model in response.providers["openrouter"])
    assert any(
        model.id == "deepseek/deepseek-v4.1-flash-1017"
        for model in response.providers["openrouter"]
    )
    assert any(model.id == "stealth/union-alpha" for model in response.providers["openrouter"])
    assert any(model.id == "tencent/hy4" for model in response.providers["openrouter"])
    assert any(model.id == "tencent/hy4-preview" for model in response.providers["openrouter"])
    assert any(model.id == "z-ai/glm-5.3-flash" for model in response.providers["openrouter"])
    assert any(
        model.id == "meta/muse-spark-1.2-contributor" for model in response.providers["openrouter"]
    )
    assert any(model.id == "meta/muse-wonder" for model in response.providers["openrouter"])

    assert any(model.id == "meta/muse-spark-open" for model in response.providers["openrouter"])
    assert any(
        model.id == "meta/muse-spark-1.3-contributor" for model in response.providers["openrouter"]
    )
    assert {
        "muse-spark-1.1",
        "muse-spark-1.2",
        "muse-spark-1.3",
    } <= {model.id for model in response.providers["meta"]}
    assert {
        "meta-models/Muse-Glimmer-1.5-30B",
        "meta-models/Muse-Glimmer-30B",
    } <= {model.id for model in response.providers["offline"]}

    internal_models = get_all_models()
    internal_provider_ids = {provider_to_string(provider) for provider in internal_models}
    assert "huggingface" in internal_provider_ids
    assert "self-hosted" in internal_provider_ids
    self_hosted_models = next(
        models
        for provider, models in internal_models.items()
        if provider_to_string(provider) == "self-hosted"
    )
    assert any(model.id == "openai/gpt-oss-120b" for model in self_hosted_models)

    for hidden_provider in ("huggingface", "self-hosted"):
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(get_models_by_provider(hidden_provider))
        assert exc_info.value.status_code == 400
