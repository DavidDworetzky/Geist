"""Focused tests for local Muse Glimmer catalog, ATEM tools, and MLX support."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import BaseModel

from agents.architectures.chat_template_tools import (
    build_tool_payload,
    parse_tool_response,
    strip_muse_glimmer_response_markup,
)
from agents.architectures.llama.mlx_lm_backend import (
    MLXLMBackend,
    _is_muse_glimmer_model,
    _load_model_and_tokenizer,
    _MuseGlimmerStreamFilter,
    _read_local_model_type,
    _resolve_eos_token_ids,
)
from agents.architectures.mlx_llama_runner import MLXLlamaRunner
from agents.architectures.muse_glimmer import ModelArgs, sanitize_muse_glimmer_weights
from agents.factory import AgentFactory
from agents.model_catalog import get_model_spec, infer_model_spec
from agents.models.tool_calling import (
    ChatMessage,
    MalformedToolCallError,
    ModelRequestConfig,
    ToolDefinition,
    ToolExecutionOutput,
)
from app.services.local_models import CURATED_LOCAL_ARTIFACTS, local_artifact_supported


def _tiny_muse_glimmer_config() -> dict:
    """Build a minimal 4-layer Muse Glimmer config (3 sliding + 1 full)."""
    return {
        "model_type": "muse_glimmer",
        "eos_token_id": [200001, 200008],
        "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 128,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
            "sliding_window": 8,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0],
            "tie_word_embeddings": False,
        },
        "vision_config": {
            "hidden_size": 32,
            "num_hidden_layers": 2,
        },
    }


class WeatherArguments(BaseModel):
    city: str
    days: int = 1
    include_hourly: bool = False
    units: str | None = None
    tags: list[str] = []


def _weather_tool() -> ToolDefinition:
    return ToolDefinition(
        name="weather.get",
        description="Get weather forecast",
        arguments_model=WeatherArguments,
        handler=lambda _context, _arguments: ToolExecutionOutput(content="unused"),
    )


def test_muse_glimmer_catalog_and_artifact_inference() -> None:
    spec_15 = get_model_spec("meta-models/Muse-Glimmer-1.5-30B")
    assert spec_15 is not None
    assert spec_15.provider == "offline"
    assert spec_15.family == "muse"
    assert spec_15.backend == "mlx_llama"
    assert spec_15.context_window == 1048576
    assert spec_15.max_output_tokens is None
    assert spec_15.supports_vision is False
    assert spec_15.supports_function_calling is True
    assert spec_15.supports_reasoning is True
    assert spec_15.gated is False
    assert spec_15.recommended is False
    assert spec_15.parameter_count == "30B"
    assert spec_15.min_transformers_version == "5.15.0"

    spec_10 = get_model_spec("meta-models/Muse-Glimmer-30B")
    assert spec_10 is not None
    assert spec_10.provider == "offline"
    assert spec_10.family == "muse"
    assert spec_10.backend == "mlx_llama"
    assert spec_10.context_window == 131072
    assert spec_10.max_output_tokens is None
    assert spec_10.supports_vision is False
    assert spec_10.supports_function_calling is True
    assert spec_10.supports_reasoning is True
    assert spec_10.gated is False
    assert spec_10.recommended is False
    assert spec_10.parameter_count == "30B"
    assert spec_10.min_transformers_version == "5.15.0"

    for repo_id, expected_id in [
        ("mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit", "meta-models/Muse-Glimmer-1.5-30B"),
        ("meta-models/Muse-Glimmer-1.5-30B-GGUF", "meta-models/Muse-Glimmer-1.5-30B"),
        ("ggml-org/Muse-Glimmer-1.5-30B-GGUF", "meta-models/Muse-Glimmer-1.5-30B"),
        ("unsloth/Muse-Glimmer-1.5-30B-GGUF", "meta-models/Muse-Glimmer-1.5-30B"),
        ("mlx-community/Muse-Glimmer-30B-4bit", "meta-models/Muse-Glimmer-30B"),
        ("meta-models/Muse-Glimmer-30B-GGUF", "meta-models/Muse-Glimmer-30B"),
        ("ggml-org/Muse-Glimmer-30B-GGUF", "meta-models/Muse-Glimmer-30B"),
        ("unsloth/Muse-Glimmer-30B-GGUF", "meta-models/Muse-Glimmer-30B"),
    ]:
        inferred = infer_model_spec(repo_id)
        assert inferred is not None
        assert inferred.id == expected_id


@pytest.mark.parametrize(
    "model_id",
    [
        "meta-models/Muse-Glimmer-1.5-30B",
        "meta-models/Muse-Glimmer-30B",
    ],
)
def test_muse_glimmer_runner_routing(model_id: str, tmp_path: Path) -> None:
    with (
        patch("agents.factory.sys.platform", "darwin"),
        patch("agents.factory.platform.machine", return_value="arm64"),
    ):
        assert AgentFactory._infer_runner_type(model_id) == "mlx_llama"

    with patch("agents.factory.sys.platform", "linux"):
        assert AgentFactory._infer_runner_type(model_id) == "llama_server"

    snapshot_dir = tmp_path / "snapshot"
    snapshot_dir.mkdir()
    (snapshot_dir / "config.json").write_text(
        json.dumps({"model_type": "muse_glimmer"}),
        encoding="utf-8",
    )
    assert MLXLlamaRunner._manual_implementation_supports(model_id, str(snapshot_dir)) is False


def test_muse_glimmer_curated_artifacts(tmp_path: Path) -> None:
    by_id = {item.id: item for item in CURATED_LOCAL_ARTIFACTS}

    mlx_15 = by_id["muse-glimmer-1.5-30b-4bit-mlx"]
    assert mlx_15.model_id == "meta-models/Muse-Glimmer-1.5-30B"
    assert mlx_15.repo_id == "mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit"
    assert mlx_15.revision == "1ede117ae1ba2dc0b9fa8bc840bf5bd809d6b607"
    assert mlx_15.size_bytes == 19_542_740_241
    assert mlx_15.backend == "mlx_llama"
    assert mlx_15.license == "Apache-2.0"
    assert mlx_15.allow_patterns == ("*.json", "*.jinja", "*.safetensors")
    assert local_artifact_supported(mlx_15, system="Darwin", machine="arm64") is True
    assert local_artifact_supported(mlx_15, system="Linux", machine="x86_64") is False

    gguf_15 = by_id["muse-glimmer-1.5-30b-int4-q4-k-gguf"]
    assert gguf_15.model_id == "meta-models/Muse-Glimmer-1.5-30B"
    assert gguf_15.repo_id == "meta-models/Muse-Glimmer-1.5-30B-GGUF"
    assert gguf_15.revision == "916bf4e6737f6e99751310a7d4c569f21da516aa"
    assert gguf_15.filename == "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    assert gguf_15.size_bytes == 15_686_273_440
    assert gguf_15.sha256 == "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91"
    assert gguf_15.quantization == "Q4_K"
    assert gguf_15.backend == "llama_server"

    mlx_10 = by_id["muse-glimmer-30b-4bit-mlx"]
    assert mlx_10.model_id == "meta-models/Muse-Glimmer-30B"
    assert mlx_10.repo_id == "mlx-community/Muse-Glimmer-30B-4bit"
    assert mlx_10.revision == "3e7677d7a40d348a3daba263a2b1c0aa41910710"
    assert mlx_10.size_bytes == 19_443_246_692
    assert mlx_10.backend == "mlx_llama"

    gguf_10 = by_id["muse-glimmer-30b-q4-k-m-gguf"]
    assert gguf_10.model_id == "meta-models/Muse-Glimmer-30B"
    assert gguf_10.repo_id == "meta-models/Muse-Glimmer-30B-GGUF"
    assert gguf_10.revision == "b44f1072cf75e918a1b82a3a17b45c4389b076e7"
    assert gguf_10.filename == "Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf"
    assert gguf_10.size_bytes == 16_756_683_904
    assert gguf_10.sha256 == "4cc57c0f51040a226e5a72cc47b7613f7772950e460a665f7083de89f183f60e"
    assert gguf_10.quantization == "Q4_K_M"

    runtime = tmp_path / "runtime"
    server = runtime / "cpu" / "llama-server"
    server.parent.mkdir(parents=True)
    server.write_bytes(b"binary")
    server.chmod(0o755)
    for gguf in (gguf_15, gguf_10):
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


def test_model_args_parses_nested_and_flat_configs() -> None:
    nested = ModelArgs.from_dict(_tiny_muse_glimmer_config())
    assert nested.model_type == "muse_glimmer"
    assert nested.hidden_size == 64
    assert nested.num_hidden_layers == 4
    assert nested.output_multiplier == pytest.approx(0.19611613513818404)
    assert nested.final_logit_softcapping == 20.0
    assert nested.layer_types == [
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ]
    assert nested.layer_rope_theta == [500000.0, 500000.0, 500000.0, 0.0]

    flat = ModelArgs.from_dict(
        {
            "model_type": "muse_glimmer_text",
            "hidden_size": 32,
            "num_hidden_layers": 4,
            "unknown_field": "ignored",
        }
    )
    assert flat.model_type == "muse_glimmer_text"
    assert flat.layer_types == [
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ]
    assert flat.layer_rope_theta == [500000.0, 500000.0, 500000.0, 0.0]


def test_sanitize_muse_glimmer_weights_strips_vision_and_normalizes_prefixes() -> None:
    raw = {
        "vision_tower.encoder.layers.0.weight": "v1",
        "vision_adapter.proj.weight": "v2",
        "vision_projection.weight": "v3",
        "model.vision_tower.weight": "v4",
        "language_model.model.embed_tokens.weight": "emb_w",
        "language_model.model.embed_tokens.scales": "emb_s",
        "language_model.model.layers.0.self_attn.q_proj.weight": "q_w",
        "language_model.model.layers.0.self_attn.gate_proj.scales": "g_s",
        "language_model.model.norm.weight": "norm_w",
        "language_model.lm_head.weight": "head_w",
        "language_model.lm_head.scales": "head_s",
    }
    sanitized = sanitize_muse_glimmer_weights(raw)
    assert sanitized == {
        "model.embed_tokens.weight": "emb_w",
        "model.embed_tokens.scales": "emb_s",
        "model.layers.0.self_attn.q_proj.weight": "q_w",
        "model.layers.0.self_attn.gate_proj.scales": "g_s",
        "model.norm.weight": "norm_w",
        "lm_head.weight": "head_w",
        "lm_head.scales": "head_s",
    }

    tied = sanitize_muse_glimmer_weights(raw, tie_word_embeddings=True)
    assert "lm_head.weight" not in tied


def test_is_muse_glimmer_model_detection() -> None:
    assert _is_muse_glimmer_model("meta-models/Muse-Glimmer-1.5-30B") is True
    assert _is_muse_glimmer_model("meta-models/Muse-Glimmer-30B") is True
    assert _is_muse_glimmer_model("mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit") is True
    assert _is_muse_glimmer_model("unsloth/muse_glimmer_30b") is True
    assert _is_muse_glimmer_model("muse-spark-1.3") is False
    assert _is_muse_glimmer_model("meta/muse-wonder") is False
    assert _is_muse_glimmer_model("Qwen/Qwen3.8-27B") is False


def test_resolve_eos_token_ids_falls_back_to_generation_config(tmp_path: Path) -> None:
    assert _resolve_eos_token_ids(tmp_path, {"eos_token_id": [200001, 200008]}) == [200001, 200008]

    (tmp_path / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [200001, 200008]}),
        encoding="utf-8",
    )
    assert _resolve_eos_token_ids(tmp_path, {"model_type": "muse_glimmer"}) == [200001, 200008]


def test_load_model_and_tokenizer_routes_muse_glimmer_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "muse_glimmer"}),
        encoding="utf-8",
    )
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [200001, 200008]}),
        encoding="utf-8",
    )
    assert _read_local_model_type(str(tmp_path)) == "muse_glimmer"

    sentinel_model = object()
    sentinel_tokenizer = object()
    captured: dict[str, object] = {}

    fake_mlx_lm = ModuleType("mlx_lm")
    fake_utils = ModuleType("mlx_lm.utils")
    fake_model_module = ModuleType("agents.architectures.muse_glimmer.model")

    class FakeModel:
        pass

    fake_model_module.Model = FakeModel  # type: ignore[attr-defined]

    def fake_load_model(path, lazy=False, get_model_classes=None):
        captured["path"] = path
        captured["lazy"] = lazy
        captured["classes"] = get_model_classes({"model_type": "muse_glimmer"})
        return sentinel_model, {"model_type": "muse_glimmer"}

    def fake_load_tokenizer(path, eos_token_ids=None):
        captured["tokenizer_path"] = path
        captured["eos_token_ids"] = eos_token_ids
        return sentinel_tokenizer

    fake_utils.load_model = fake_load_model  # type: ignore[attr-defined]
    fake_utils.load_tokenizer = fake_load_tokenizer  # type: ignore[attr-defined]
    fake_mlx_lm.utils = fake_utils  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "agents.architectures.muse_glimmer.model", fake_model_module)

    model, tokenizer = _load_model_and_tokenizer(str(tmp_path))
    assert model is sentinel_model
    assert tokenizer is sentinel_tokenizer
    assert captured["path"] == tmp_path
    assert captured["lazy"] is False
    assert captured["classes"] == (FakeModel, ModelArgs)
    assert captured["eos_token_ids"] == [200001, 200008]


def test_strip_muse_glimmer_response_markup() -> None:
    raw = (
        " to=self<|message|>Let me verify 2+2.<|eom|>"
        "<|start|>assistant to=user<|message|>The answer is 4.<|eot|>"
    )
    assert strip_muse_glimmer_response_markup(raw) == "The answer is 4."

    with_commentary = (
        " to=self<|message|>Thinking.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Checking Austin.<|eom|>"
        "<|start|>assistant to=weather_get<|message|>"
        '<atem:function_calls>\n<atem:invoke name="weather_get">\n'
        '<atem:parameter name="city">Austin</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls><|eot|>"
    )
    assert strip_muse_glimmer_response_markup(with_commentary) == "Checking Austin."

    reasoning_only = " to=self<|message|>Still thinking...<|eom|>"
    assert strip_muse_glimmer_response_markup(reasoning_only) == ""

    assert strip_muse_glimmer_response_markup("Plain answer") == "Plain answer"


def test_muse_glimmer_stream_filter_character_by_character() -> None:
    raw = (
        " to=self<|message|>Internal plan with to=not_a_header text.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Checking now.<|eom|>"
        "<|start|>assistant to=weather_get<|message|>"
        '<atem:function_calls><atem:invoke name="weather_get">'
        '<atem:parameter name="city">Austin</atem:parameter>'
        "</atem:invoke></atem:function_calls><|eom|>"
        "<|start|>assistant to=user<|message|>Sunny in Austin.<|eot|>"
    )
    stream_filter = _MuseGlimmerStreamFilter()
    emitted = "".join(stream_filter.feed(ch) for ch in raw) + stream_filter.flush()
    assert emitted == "Checking now.\n\nSunny in Austin."

    plain = "today looks sunny."
    plain_filter = _MuseGlimmerStreamFilter()
    plain_emitted = "".join(plain_filter.feed(ch) for ch in plain) + plain_filter.flush()
    assert plain_emitted == plain


def test_parse_muse_glimmer_atem_tool_calls_typed_and_parallel() -> None:
    payload = build_tool_payload([], [_weather_tool()])
    provider_name = next(iter(payload.provider_to_internal))

    raw = (
        " to=self<|message|>Need weather for two cities.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Looking up forecasts.<|eom|>"
        f"<|start|>assistant to={provider_name}<|message|>"
        "<atem:function_calls>\n"
        f'<atem:invoke name="{provider_name}">\n'
        '<atem:parameter name="city">  Austin\nTX  </atem:parameter>\n'
        '<atem:parameter name="days">3</atem:parameter>\n'
        '<atem:parameter name="include_hourly">true</atem:parameter>\n'
        '<atem:parameter name="units">null</atem:parameter>\n'
        '<atem:parameter name="tags">["uv", "wind"]</atem:parameter>\n'
        "</atem:invoke>\n"
        "</atem:function_calls><|eom|>"
        f"<|start|>assistant to={provider_name}<|message|>"
        "<atem:function_calls>\n"
        f'<atem:invoke name="{provider_name}">\n'
        '<atem:parameter name="city">Boston</atem:parameter>\n'
        "</atem:invoke>\n"
        "</atem:function_calls><|eot|>"
    )
    turn = parse_tool_response(
        raw,
        provider_to_internal=payload.provider_to_internal,
        tools=payload.tools,
    )
    assert turn.finish_reason == "tool_calls"
    assert turn.text == "Looking up forecasts."
    assert len(turn.tool_calls) == 2
    assert turn.tool_calls[0].name == "weather.get"
    assert turn.tool_calls[0].arguments == {
        "city": "  Austin\nTX  ",
        "days": 3,
        "include_hourly": True,
        "units": None,
        "tags": ["uv", "wind"],
    }
    assert turn.tool_calls[1].name == "weather.get"
    assert turn.tool_calls[1].arguments == {"city": "Boston"}


def test_parse_muse_glimmer_atem_fail_closed() -> None:
    payload = build_tool_payload([], [_weather_tool()])
    provider_name = next(iter(payload.provider_to_internal))

    with pytest.raises(MalformedToolCallError, match="incomplete ATEM"):
        parse_tool_response(
            f" to={provider_name}<|message|><atem:function_calls><atem:invoke name=\"{provider_name}\">",
            provider_to_internal=payload.provider_to_internal,
            tools=payload.tools,
        )

    with pytest.raises(MalformedToolCallError, match="unknown tool"):
        parse_tool_response(
            '<atem:function_calls><atem:invoke name="unknown_tool"></atem:invoke></atem:function_calls>',
            provider_to_internal=payload.provider_to_internal,
            tools=payload.tools,
        )

    with pytest.raises(MalformedToolCallError, match="duplicate function parameter"):
        parse_tool_response(
            "<atem:function_calls>"
            f'<atem:invoke name="{provider_name}">'
            '<atem:parameter name="city">Austin</atem:parameter>'
            '<atem:parameter name="city">Boston</atem:parameter>'
            "</atem:invoke></atem:function_calls>",
            provider_to_internal=payload.provider_to_internal,
            tools=payload.tools,
        )

    with pytest.raises(MalformedToolCallError) as typed_error:
        parse_tool_response(
            "<atem:function_calls>"
            f'<atem:invoke name="{provider_name}">'
            '<atem:parameter name="days">3 secret-trailing-data</atem:parameter>'
            "</atem:invoke></atem:function_calls>",
            provider_to_internal=payload.provider_to_internal,
            tools=payload.tools,
        )
    assert "secret-trailing-data" not in str(typed_error.value)


def test_mlx_backend_muse_glimmer_template_options_and_stream_model_turn() -> None:
    backend = object.__new__(MLXLMBackend)
    backend.model_id = "meta-models/Muse-Glimmer-1.5-30B"
    backend.model = SimpleNamespace(model_type="muse_glimmer")
    backend.chat_template_kwargs = {}
    backend.supports_native_tool_calling = True

    assert backend._template_options() == {
        "reasoning_effort": "low",
        "reasoning_strength": "low",
    }

    backend.chat_template_kwargs = {"reasoning_effort": "high"}
    assert backend._template_options()["reasoning_effort"] == "high"

    tool = _weather_tool()
    payload = build_tool_payload([], [tool])
    provider_name = next(iter(payload.provider_to_internal))
    chunks = [
        " to=self<|message|>Check weather.<|eom|>",
        "<|start|>assistant to=commentary<|message|>Checking Austin.<|eom|>",
        f"<|start|>assistant to={provider_name}<|message|>",
        f'<atem:function_calls><atem:invoke name="{provider_name}">',
        '<atem:parameter name="city">Austin</atem:parameter>',
        "</atem:invoke></atem:function_calls><|eot|>",
    ]
    backend.stream_messages = lambda messages, tools=None: iter(chunks)  # type: ignore[method-assign]

    events = list(
        backend.stream_model_turn(
            [ChatMessage(role="user", content="Weather in Austin?")],
            [tool],
            ModelRequestConfig(),
        )
    )
    deltas = [event.text for event in events if event.type == "text_delta"]
    assert "".join(deltas) == "Checking Austin."
    complete = next(event for event in events if event.type == "turn_complete")
    assert complete.turn is not None
    assert complete.turn.finish_reason == "tool_calls"
    assert len(complete.turn.tool_calls) == 1
    assert complete.turn.tool_calls[0].name == "weather.get"
    assert complete.turn.tool_calls[0].arguments == {"city": "Austin"}


def test_muse_glimmer_mlx_forward_and_kv_cache_parity() -> None:
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    from agents.architectures.muse_glimmer.model import Model

    args = ModelArgs.from_dict(_tiny_muse_glimmer_config())
    model = Model(args)

    tokens = mx.array([[1, 5, 12, 3, 9, 4]])
    full_logits = model(tokens)
    mx.eval(full_logits)
    assert full_logits.shape == (1, 6, args.vocab_size)
    assert float(mx.max(mx.abs(full_logits)).item()) <= args.final_logit_softcapping + 1e-4

    cache = model.make_cache()
    assert len(cache) == args.num_hidden_layers
    prefill = model(tokens[:, :4], cache=cache)
    step1 = model(tokens[:, 4:5], cache=cache)
    step2 = model(tokens[:, 5:6], cache=cache)
    cached_logits = mx.concatenate([prefill, step1, step2], axis=1)
    mx.eval(cached_logits)

    max_diff = float(mx.max(mx.abs(full_logits - cached_logits)).item())
    assert max_diff < 1e-3
