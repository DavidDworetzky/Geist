"""Generation metrics for the backward-compatible Transformers pipeline shim."""

from unittest.mock import MagicMock, patch

import pytest

from agents.architectures.base_runner import GenerationConfig
from agents.architectures.qwen3_runner import Qwen3Runner
from agents.models.tool_calling import ChatMessage, ModelRequestConfig


def test_structured_completion_reports_pipeline_throughput():
    runner = Qwen3Runner()
    runner.model_id = "Qwen/Qwen3-8B"
    runner.model = MagicMock()
    runner.device = "cpu"
    runner.tokenizer = MagicMock()
    runner.tokenizer.apply_chat_template.return_value = "rendered prompt"
    runner.tokenizer.encode.side_effect = [list(range(8)), list(range(4))]
    runner._pipeline = MagicMock(
        return_value=[{"generated_text": "rendered promptmeasured response"}]
    )

    with patch(
        "agents.architectures.vllm_runner.time.perf_counter",
        side_effect=[10.0, 10.5],
    ):
        result = runner.complete_messages_with_stats(
            [{"role": "user", "content": "hello"}],
            GenerationConfig(max_tokens=4, temperature=0.0),
        )

    assert result.generation_stats is not None
    assert result.generation_stats.backend == "transformers-pipeline"
    assert result.generation_stats.prompt_tokens == 8
    assert result.generation_stats.completion_tokens == 4
    assert result.generation_stats.total_seconds == pytest.approx(0.5)
    assert result.generation_stats.completion_tps == pytest.approx(8.0)
    assert result.generation_stats.generation_tps is None


def test_stream_model_turn_reports_pipeline_throughput():
    runner = Qwen3Runner()
    runner.model_id = "Qwen/Qwen3-8B"
    runner.model = MagicMock()
    runner.device = "cpu"
    runner.tokenizer = MagicMock()
    runner.tokenizer.apply_chat_template.return_value = "rendered prompt"
    runner.tokenizer.encode.side_effect = [list(range(8)), list(range(4))]
    runner._pipeline = MagicMock(
        return_value=[{"generated_text": "rendered promptmeasured response"}]
    )

    with patch(
        "agents.architectures.vllm_runner.time.perf_counter",
        side_effect=[10.0, 10.5],
    ):
        events = list(
            runner.stream_model_turn(
                [ChatMessage(role="user", content="hello")],
                [],
                ModelRequestConfig(max_tokens=4, temperature=0.0),
            )
        )

    assert events[-1].turn is not None
    stats = events[-1].turn.generation_stats
    assert stats is not None
    assert stats.backend == "transformers-pipeline"
    assert stats.prompt_tokens == 8
    assert stats.completion_tokens == 4
    assert stats.completion_tps == pytest.approx(8.0)


def test_completion_counts_tokens_before_stripping_whitespace_and_uses_shared_flattening():
    runner = Qwen3Runner()
    runner.model_id = "Qwen/Qwen3-8B"
    runner.model = MagicMock(device="cpu")
    runner.device = "cpu"
    runner.tokenizer = MagicMock()
    runner.tokenizer.apply_chat_template.return_value = "rendered prompt"
    encoded_inputs: list[str] = []

    def fake_encode(text: str, add_special_tokens: bool = True) -> list[int]:
        del add_special_tokens
        encoded_inputs.append(text)
        return list(range(len(text)))

    runner.tokenizer.encode.side_effect = fake_encode
    runner._pipeline = MagicMock(
        return_value=[{"generated_text": "rendered prompt  padded reply  <|im_end|>"}]
    )

    with patch(
        "agents.architectures.vllm_runner.time.perf_counter",
        side_effect=[10.0, 10.5],
    ):
        result = runner.complete_messages_with_stats(
            [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "tool", "content": "result"},
            ],
            GenerationConfig(max_tokens=16, temperature=0.0),
        )

    applied = runner.tokenizer.apply_chat_template.call_args.args[0]
    assert applied == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "User: hi\nAssistant: hello\nTool: result"},
    ]
    assert encoded_inputs == ["rendered prompt", "  padded reply  "]
    assert result.messages[-1]["content"] == "padded reply"
    assert result.generation_stats is not None
    assert result.generation_stats.completion_tokens == len("  padded reply  ")
