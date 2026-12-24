"""Unit tests for the generic Transformers causal-LM runner."""

import os
from collections import UserDict
from unittest.mock import MagicMock, patch

import pytest


torch = pytest.importorskip("torch")

from agents.architectures.base_runner import GenerationConfig
from agents.architectures.chat_template_tools import provider_tool_name
from agents.architectures.transformers_runner import TransformersRunner
from agents.model_load_status import model_load_status_registry
from agents.models.tool_calling import (
    ChatMessage,
    ModelRequestConfig,
    ToolDefinition,
    ToolExecutionOutput,
)


def _search_tool():
    return ToolDefinition(
        name="web.search",
        description="Search the web",
        arguments_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        handler=lambda _context, _arguments: ToolExecutionOutput(content="unused"),
    )


def _tokenizer():
    tokenizer = MagicMock()
    tokenizer.chat_template = "{{ messages }}"
    tokenizer.pad_token_id = 0
    tokenizer.eos_token_id = 0
    tokenizer.apply_chat_template.return_value = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.tensor([[1, 1, 1]]),
    }
    tokenizer.decode.return_value = "fast response"
    return tokenizer


def _model():
    model = MagicMock()
    model.to.return_value = model
    model.device = torch.device("cpu")
    model.hf_device_map = None
    model.generate.return_value = torch.tensor([[1, 2, 3, 8, 9]])
    return model


@patch("agents.architectures.transformers_runner.importlib.util.find_spec", return_value=None)
@patch("agents.architectures.transformers_runner.AutoModelForCausalLM")
@patch("agents.architectures.transformers_runner.AutoTokenizer")
@patch("agents.architectures.transformers_runner.AutoConfig")
def test_load_and_generate_uses_direct_suffix_decode(
    config_cls, tokenizer_cls, model_cls, _find_spec
):
    config_cls.from_pretrained.return_value = MagicMock(
        architectures=["Qwen2ForCausalLM"], max_position_embeddings=64
    )
    tokenizer = _tokenizer()
    model = _model()
    tokenizer_cls.from_pretrained.return_value = tokenizer
    model_cls.from_pretrained.return_value = model

    runner = TransformersRunner()
    runner.load("Qwen/Qwen2.5-3B-Instruct", {"device": "cpu"})
    assert model_load_status_registry.get("Qwen/Qwen2.5-3B-Instruct").state == "ready"
    result = runner.complete(
        "Be helpful", "hello", GenerationConfig(max_tokens=100, temperature=0.0)
    )

    model.to.assert_called_once_with(torch.device("cpu"))
    model.eval.assert_called_once()
    model.generate.assert_called_once()
    assert model.generate.call_args.kwargs["do_sample"] is False
    assert model.generate.call_args.kwargs["use_cache"] is True
    assert model.generate.call_args.kwargs["max_new_tokens"] == 61
    tokenizer.decode.assert_called_once()
    decoded_ids = tokenizer.decode.call_args.args[0]
    assert decoded_ids.tolist() == [8, 9]
    assert result[1]["content"] == "fast response"


@patch("agents.architectures.transformers_runner.importlib.util.find_spec", return_value=None)
@patch("agents.architectures.transformers_runner.AutoModelForCausalLM")
@patch("agents.architectures.transformers_runner.AutoTokenizer")
@patch("agents.architectures.transformers_runner.AutoConfig")
def test_load_enables_tools_only_when_qwen_template_renders_catalog(
    config_cls, tokenizer_cls, model_cls, _find_spec
):
    config_cls.from_pretrained.return_value = MagicMock(
        architectures=["Qwen3ForCausalLM"], max_position_embeddings=64
    )
    tokenizer = _tokenizer()

    def apply_template(_messages, **kwargs):
        if kwargs.get("tokenize") is False:
            return str(kwargs.get("tools") or [])
        return {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }

    tokenizer.apply_chat_template.side_effect = apply_template
    tokenizer_cls.from_pretrained.return_value = tokenizer
    model_cls.from_pretrained.return_value = _model()

    runner = TransformersRunner()
    runner.load("Qwen/Qwen3-4B", {"device": "cpu"})

    assert runner.supports_native_tool_calling is True


def test_complete_messages_preserves_structured_conversation_roles():
    runner = TransformersRunner()
    runner.model_id = "test/model"
    runner.model = _model()
    runner.tokenizer = _tokenizer()
    runner.config = MagicMock(max_position_embeddings=64)
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Remember cobalt."},
        {"role": "assistant", "content": "I will remember cobalt."},
        {"role": "user", "content": "What should you remember?"},
    ]

    runner.complete_messages(
        messages,
        GenerationConfig(max_tokens=8, temperature=0.0),
    )

    applied_messages = runner.tokenizer.apply_chat_template.call_args.args[0]
    assert applied_messages == messages


def test_complete_messages_reports_end_to_end_token_throughput():
    runner = TransformersRunner()
    runner.model_id = "test/model"
    runner.model = _model()
    runner.tokenizer = _tokenizer()
    runner.config = MagicMock(max_position_embeddings=64)
    runner.device = torch.device("cpu")

    with patch(
        "agents.architectures.transformers_runner.time.perf_counter",
        side_effect=[10.0, 10.5],
    ):
        result = runner.complete_messages_with_stats(
            [{"role": "user", "content": "hello"}],
            GenerationConfig(max_tokens=8, temperature=0.0),
        )

    assert result.generation_stats is not None
    assert result.generation_stats.backend == "transformers"
    assert result.generation_stats.prompt_tokens == 3
    assert result.generation_stats.completion_tokens == 2
    assert result.generation_stats.total_seconds == pytest.approx(0.5)
    assert result.generation_stats.completion_tps == pytest.approx(4.0)
    assert result.generation_stats.generation_tps is None


def test_stream_model_turn_attaches_generation_stats():
    runner = TransformersRunner()
    runner.model_id = "test/model"
    runner.model = _model()
    runner.tokenizer = _tokenizer()
    runner.config = MagicMock(max_position_embeddings=64)
    runner.device = torch.device("cpu")

    with patch(
        "agents.architectures.transformers_runner.time.perf_counter",
        side_effect=[10.0, 10.5],
    ):
        events = list(
            runner.stream_model_turn(
                [ChatMessage(role="user", content="hello")],
                [],
                ModelRequestConfig(max_tokens=8, temperature=0.0),
            )
        )

    assert events[-1].turn is not None
    stats = events[-1].turn.generation_stats
    assert stats is not None
    assert stats.backend == "transformers"
    assert stats.prompt_tokens == 3
    assert stats.completion_tokens == 2
    assert stats.completion_tps == pytest.approx(4.0)


def test_cuda_generation_timing_synchronizes_accelerator():
    runner = TransformersRunner()
    runner.device = torch.device("cuda")

    with patch("agents.architectures.transformers_runner.torch.cuda.synchronize") as sync:
        runner._synchronize_device()

    sync.assert_called_once_with(torch.device("cuda"))


def test_cuda_generation_timing_synchronizes_model_device_and_sharded_device_map():
    runner = TransformersRunner()
    runner.device = torch.device("cuda", 0)
    runner.model = MagicMock(device=torch.device("cuda", 1), hf_device_map=None)

    with patch("agents.architectures.transformers_runner.torch.cuda.synchronize") as sync:
        runner._synchronize_device()

    sync.assert_called_once_with(torch.device("cuda", 1))

    runner.model = MagicMock(
        device=torch.device("cpu"),
        hf_device_map={"embed": 0, "layers.0": "cuda:1", "lm_head": "cpu"},
    )
    with patch("agents.architectures.transformers_runner.torch.cuda.synchronize") as sync:
        runner._synchronize_device()

    assert [call.args[0] for call in sync.call_args_list] == [
        torch.device("cuda", 0),
        torch.device("cuda", 1),
    ]


@pytest.mark.parametrize("tool_format", ["json", "xml"])
def test_native_tool_turn_injects_catalog_and_returns_structured_call(tool_format):
    runner = TransformersRunner()
    runner.model_id = "Qwen/Qwen3.8-27B" if tool_format == "xml" else "Qwen/Qwen3-4B"
    runner.model = _model()
    runner.tokenizer = _tokenizer()
    runner.config = MagicMock(max_position_embeddings=64)
    runner.model_spec = MagicMock(family="qwen", supports_function_calling=True)
    runner.supports_native_tool_calling = True
    safe_name = provider_tool_name("web.search")
    runner.tokenizer.decode.return_value = (
        f'<tool_call>{{"name":"{safe_name}","arguments":{{"query":"123"}}}}</tool_call>'
        if tool_format == "json"
        else f"<tool_call><function={safe_name}><parameter=query>123</parameter></function></tool_call>"
    )

    events = list(
        runner.stream_model_turn(
            [ChatMessage(role="user", content="Find celebrity news")],
            [_search_tool()],
            ModelRequestConfig(max_tokens=40, temperature=0.0),
        )
    )

    template_call = runner.tokenizer.apply_chat_template.call_args
    assert template_call.kwargs["tools"][0]["function"]["name"] == safe_name
    assert template_call.kwargs["enable_thinking"] is False
    turn = events[-1].turn
    assert turn is not None
    assert turn.tool_calls[0].name == "web.search"
    assert turn.tool_calls[0].arguments == {"query": "123"}


def test_stream_without_tools_preserves_existing_text_completion_path():
    runner = TransformersRunner()
    runner.model_id = "test/model"
    runner.model = _model()
    runner.tokenizer = _tokenizer()
    runner.config = MagicMock(max_position_embeddings=64)

    events = list(
        runner.stream_model_turn(
            [ChatMessage(role="user", content="hello")],
            [],
            ModelRequestConfig(max_tokens=8, temperature=0.0),
        )
    )

    assert "tools" not in runner.tokenizer.apply_chat_template.call_args.kwargs
    assert events[-1].turn is not None
    assert events[-1].turn.text == "fast response"


@patch("agents.architectures.transformers_runner.importlib.util.find_spec", return_value=None)
@patch("agents.architectures.transformers_runner.AutoModelForCausalLM")
@patch("agents.architectures.transformers_runner.AutoTokenizer")
@patch("agents.architectures.transformers_runner.AutoConfig")
def test_default_llama_uses_existing_legacy_weights_directory(
    config_cls, tokenizer_cls, model_cls, _find_spec, tmp_path, monkeypatch
):
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    weights_dir = tmp_path / "app" / "model_weights" / "llama_3_1"
    weights_dir.mkdir(parents=True)
    (weights_dir / "config.json").write_text("{}")
    monkeypatch.chdir(tmp_path)
    config_cls.from_pretrained.return_value = MagicMock(architectures=["LlamaForCausalLM"])
    tokenizer_cls.from_pretrained.return_value = _tokenizer()
    model_cls.from_pretrained.return_value = _model()

    TransformersRunner().load(
        "meta-llama/Meta-Llama-3.1-8B-Instruct",
        {"device": "cpu"},
    )

    expected_source = os.path.join("app", "model_weights", "llama_3_1")
    config_cls.from_pretrained.assert_called_once_with(
        expected_source,
        trust_remote_code=False,
    )


@patch("agents.architectures.transformers_runner.importlib.util.find_spec", return_value=None)
@patch("agents.architectures.transformers_runner.AutoModelForCausalLM")
@patch("agents.architectures.transformers_runner.AutoTokenizer")
@patch("agents.architectures.transformers_runner.AutoConfig")
def test_revision_is_shared_by_config_tokenizer_and_model(
    config_cls, tokenizer_cls, model_cls, _find_spec
):
    config_cls.from_pretrained.return_value = MagicMock(architectures=["Phi3ForCausalLM"])
    tokenizer_cls.from_pretrained.return_value = _tokenizer()
    model_cls.from_pretrained.return_value = _model()

    TransformersRunner().load(
        "microsoft/Phi-4-mini-instruct",
        {"device": "cpu", "revision": "immutable-sha"},
    )

    for loader in (config_cls, tokenizer_cls, model_cls):
        assert loader.from_pretrained.call_args.kwargs["revision"] == "immutable-sha"


def test_mapping_like_batch_encoding_and_system_role_fallback():
    runner = TransformersRunner()
    runner.model_id = "google/gemma-example"
    runner.model = _model()
    runner.tokenizer = _tokenizer()
    runner.config = MagicMock(max_position_embeddings=64)
    encoded = UserDict(
        {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }
    )
    runner.tokenizer.apply_chat_template.side_effect = [
        ValueError("system role unsupported"),
        encoded,
    ]

    runner.complete("Be concise", "hello", GenerationConfig(max_tokens=4, temperature=0.0))

    fallback_messages = runner.tokenizer.apply_chat_template.call_args.args[0]
    assert fallback_messages == [{"role": "user", "content": "Be concise\n\nhello"}]
    kwargs = runner.model.generate.call_args.kwargs
    assert {"input_ids", "attention_mask"}.issubset(kwargs)


def test_multiple_stop_sequences_use_the_earliest_match():
    runner = TransformersRunner()
    runner.model_id = "test/model"
    runner.model = _model()
    runner.tokenizer = _tokenizer()
    runner.tokenizer.decode.return_value = "first END trailing STOP ignored"
    runner.config = MagicMock(max_position_embeddings=64)

    result = runner.complete(
        "", "hello", GenerationConfig(max_tokens=8, temperature=0.0, stop=["STOP", "END"])
    )

    assert result[1]["content"] == "first"


@patch("agents.architectures.transformers_runner.importlib.util.find_spec")
@patch("agents.architectures.transformers_runner.AutoModelForCausalLM")
@patch("agents.architectures.transformers_runner.AutoTokenizer")
@patch("agents.architectures.transformers_runner.AutoConfig")
def test_cuda_uses_accelerate_without_duplicate_device_copy(
    config_cls, tokenizer_cls, model_cls, find_spec
):
    find_spec.return_value = MagicMock()
    config_cls.from_pretrained.return_value = MagicMock(architectures=["Qwen2ForCausalLM"])
    tokenizer_cls.from_pretrained.return_value = _tokenizer()
    model = _model()
    model.hf_device_map = {"": 0}
    model_cls.from_pretrained.return_value = model

    with patch.object(TransformersRunner, "_select_device", return_value=torch.device("cuda")):
        TransformersRunner().load("Qwen/Qwen2.5-3B-Instruct")

    kwargs = model_cls.from_pretrained.call_args.kwargs
    assert kwargs["low_cpu_mem_usage"] is True
    assert kwargs["device_map"] == "auto"
    model.to.assert_not_called()


@patch("agents.architectures.transformers_runner.importlib.util.find_spec", return_value=None)
@patch("agents.architectures.transformers_runner.AutoModelForCausalLM")
@patch("agents.architectures.transformers_runner.AutoTokenizer")
@patch("agents.architectures.transformers_runner.AutoConfig")
def test_mps_defaults_to_stable_eager_attention(config_cls, tokenizer_cls, model_cls, _find_spec):
    config_cls.from_pretrained.return_value = MagicMock(architectures=["SmolLMForCausalLM"])
    tokenizer_cls.from_pretrained.return_value = _tokenizer()
    model_cls.from_pretrained.return_value = _model()

    TransformersRunner().load(
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        {"device": "mps"},
    )

    assert model_cls.from_pretrained.call_args.kwargs["attn_implementation"] == "eager"


def test_cpu_preserves_checkpoint_dtype_to_avoid_expanding_model_memory():
    runner = TransformersRunner()
    runner.device = torch.device("cpu")

    assert runner._select_dtype(None) == "auto"


def test_cpu_promotes_float16_checkpoint_to_bfloat16():
    runner = TransformersRunner()
    runner.device = torch.device("cpu")
    runner.config = MagicMock(torch_dtype=torch.float16)

    assert runner._select_dtype(None) == torch.bfloat16


@patch("agents.architectures.transformers_runner.metadata.version", return_value="4.48.0")
def test_minimum_transformers_version_fails_early(_version):
    runner = TransformersRunner()
    with pytest.raises(RuntimeError, match="transformers>=4.57.0"):
        runner.load("allenai/Olmo-3-7B-Instruct", {"device": "cpu"})


@pytest.mark.parametrize(
    "model_id",
    ["Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "Qwen/Qwen3-1.7B"],
)
def test_installed_transformers_satisfies_qwen3_minimum(model_id):
    from importlib import metadata

    from agents.architectures.transformers_runner import _version_tuple
    from agents.model_catalog import get_model_spec

    required = get_model_spec(model_id).min_transformers_version

    assert required is not None
    assert _version_tuple(metadata.version("transformers")) >= _version_tuple(required)


def test_server_backed_model_fails_before_loading():
    runner = TransformersRunner()
    with pytest.raises(ValueError, match="server-backed"):
        runner.load("kimi-k2.5")
    assert model_load_status_registry.get("kimi-k2.5").state == "failed"


@patch("agents.architectures.transformers_runner.importlib.util.find_spec", return_value=None)
@patch("agents.architectures.transformers_runner.AutoModelForCausalLM")
@patch("agents.architectures.transformers_runner.AutoTokenizer")
@patch("agents.architectures.transformers_runner.AutoConfig")
def test_explicit_override_can_load_server_backed_text_model(
    config_cls, tokenizer_cls, model_cls, _find_spec
):
    config_cls.from_pretrained.return_value = MagicMock(architectures=["Glm4MoeLiteForCausalLM"])
    tokenizer_cls.from_pretrained.return_value = _tokenizer()
    model_cls.from_pretrained.return_value = _model()

    TransformersRunner().load(
        "zai-org/GLM-4.7-Flash",
        {"device": "cpu", "allow_server_backed": True},
    )

    model_cls.from_pretrained.assert_called_once()


@patch("agents.architectures.transformers_runner.importlib.util.find_spec", return_value=None)
@patch("agents.architectures.transformers_runner.AutoTokenizer")
@patch("agents.architectures.transformers_runner.AutoConfig")
def test_multimodal_architecture_is_not_misrouted(config_cls, _tokenizer, _find_spec):
    config_cls.from_pretrained.return_value = MagicMock(
        architectures=["Mistral3ForConditionalGeneration"]
    )
    runner = TransformersRunner()
    with pytest.raises(ValueError, match="multimodal"):
        runner.load("some-org/multimodal-model", {"device": "cpu"})


def test_torch_cpu_compiler_works_with_installed_setuptools():
    """Verify Torch's runtime CPU compiler and local-transformers stack work with setuptools>=84."""
    import importlib
    from importlib import metadata

    setuptools_version = metadata.version("setuptools")
    assert int(setuptools_version.split(".", 1)[0]) >= 84

    for module_name in (
        "setuptools",
        "torch.utils.cpp_extension",
        "torch._dynamo",
        "torch._inductor",
        "transformers",
        "accelerate",
        "sentencepiece",
    ):
        importlib.import_module(module_name)

    module = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU()).eval()
    sample = torch.ones(2, 4)
    with torch.no_grad():
        expected = module(sample)

    torch._dynamo.reset()
    try:
        compiled = torch.compile(module, backend="inductor")
        with torch.no_grad():
            actual = compiled(sample)
    finally:
        torch._dynamo.reset()

    assert torch.allclose(actual, expected, atol=1e-5)


@patch("agents.architectures.transformers_runner.importlib.util.find_spec", return_value=None)
@patch("agents.architectures.transformers_runner.AutoModelForCausalLM")
@patch("agents.architectures.transformers_runner.AutoTokenizer")
@patch("agents.architectures.transformers_runner.AutoConfig")
def test_load_uses_hugging_face_token_from_credential_store(
    config_cls, tokenizer_cls, model_cls, _find_spec, monkeypatch
):
    from app.services.provider_credentials import ProviderCredentialService

    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(
        ProviderCredentialService,
        "resolve_hugging_face_token",
        staticmethod(lambda **_kwargs: "hf_stored_token"),
    )
    config_cls.from_pretrained.return_value = MagicMock(architectures=["Phi3ForCausalLM"])
    tokenizer_cls.from_pretrained.return_value = _tokenizer()
    model_cls.from_pretrained.return_value = _model()

    TransformersRunner().load("microsoft/Phi-4-mini-instruct", {"device": "cpu"})

    for loader in (config_cls, tokenizer_cls, model_cls):
        assert loader.from_pretrained.call_args.kwargs["token"] == "hf_stored_token"
