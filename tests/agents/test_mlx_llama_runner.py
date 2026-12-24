"""Selection tests for the switchable MLX runner."""

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agents.architectures.base_runner import GenerationConfig
from agents.architectures.chat_template_tools import provider_tool_name
from agents.architectures.llama.mlx_lm_backend import (
    MLXLMBackend,
    _first_stop_index,
    _is_qwen3_model,
    _normalize_stops,
    _prefill_step_size,
    _stop_prefix_length,
)
from agents.architectures.mlx_llama_runner import MLXLlamaRunner
from agents.model_load_errors import ModelMemoryError
from agents.models.tool_calling import (
    ChatMessage,
    ModelEvent,
    ModelRequestConfig,
    ModelTurn,
    ToolCall,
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
        },
        handler=lambda _context, _arguments: ToolExecutionOutput(content="unused"),
    )


def _backend_module(name, class_name, backend_class):
    module = ModuleType(name)
    setattr(module, class_name, backend_class)
    return module


def test_manual_is_default_and_receives_requested_path(monkeypatch):
    monkeypatch.delenv("GEIST_MLX_IMPLEMENTATION", raising=False)
    backend = MagicMock()
    backend_class = MagicMock(return_value=backend)
    module_name = "agents.architectures.llama.llama_mlx"
    fake_module = _backend_module(module_name, "LlamaMLX", backend_class)
    with patch.dict(sys.modules, {module_name: fake_module}):
        runner = MLXLlamaRunner()
        runner.load(
            "meta-llama/Meta-Llama-3.1-8B-Instruct",
            {"weights_dir": "/models/llama"},
        )

    assert runner.implementation == "manual"
    backend_class.assert_called_once_with(
        max_new_tokens=16,
        model_id="meta-llama/Meta-Llama-3.1-8B-Instruct",
        weights_dir="/models/llama",
    )


def test_large_llama_defaults_to_manual_implementation(monkeypatch):
    monkeypatch.delenv("GEIST_MLX_IMPLEMENTATION", raising=False)
    backend = MagicMock()
    backend_class = MagicMock(return_value=backend)
    module_name = "agents.architectures.llama.llama_mlx"
    fake_module = _backend_module(module_name, "LlamaMLX", backend_class)

    with patch.dict(sys.modules, {module_name: fake_module}):
        runner = MLXLlamaRunner()
        runner.load(
            "mlx-community/Llama-3.1-70B-Instruct-4bit",
            {"weights_dir": "/models/llama-70b"},
        )

    assert runner.implementation == "manual"
    backend_class.assert_called_once_with(
        max_new_tokens=16,
        model_id="mlx-community/Llama-3.1-70B-Instruct-4bit",
        weights_dir="/models/llama-70b",
    )


@pytest.mark.parametrize(
    ("model_type", "expected"),
    [
        ("llama", True),
        ("qwen3_5", False),
        ("mllama", False),
    ],
)
def test_manual_support_uses_installed_model_architecture(tmp_path, model_type, expected):
    (tmp_path / "config.json").write_text(
        f'{{"model_type": "{model_type}"}}',
        encoding="utf-8",
    )

    assert (
        MLXLlamaRunner._manual_implementation_supports(
            "custom/Llama-named-checkpoint",
            str(tmp_path),
        )
        is expected
    )


def test_mlx_lm_can_be_selected_by_environment(monkeypatch):
    monkeypatch.setenv("GEIST_MLX_IMPLEMENTATION", "mlx-lm")
    backend = MagicMock()
    backend_class = MagicMock(return_value=backend)
    module_name = "agents.architectures.llama.mlx_lm_backend"
    fake_module = _backend_module(module_name, "MLXLMBackend", backend_class)
    with patch.dict(sys.modules, {module_name: fake_module}):
        runner = MLXLlamaRunner()
        runner.load("model-id", {"weights_dir": "/models/llama"})

    assert runner.implementation == "mlx_lm"
    backend_class.assert_called_once_with(
        max_new_tokens=16,
        model_id="model-id",
        weights_dir="/models/llama",
    )


def test_qwen3_8_defaults_to_mlx_lm_with_managed_weights(monkeypatch):
    monkeypatch.delenv("GEIST_MLX_IMPLEMENTATION", raising=False)
    monkeypatch.delenv("LOCAL_WEIGHTS_DIR", raising=False)
    backend_class = MagicMock(return_value=MagicMock())
    module_name = "agents.architectures.llama.mlx_lm_backend"
    fake_module = _backend_module(module_name, "MLXLMBackend", backend_class)

    with (
        patch.dict(sys.modules, {module_name: fake_module}),
        patch.object(
            MLXLlamaRunner,
            "_resolve_weights_dir",
            return_value="/models/qwen3.8",
        ),
    ):
        runner = MLXLlamaRunner()
        runner.load("Qwen/Qwen3.8-27B")

    assert runner.implementation == "mlx_lm"
    backend_class.assert_called_once_with(
        max_new_tokens=16,
        model_id="Qwen/Qwen3.8-27B",
        weights_dir="/models/qwen3.8",
    )


def test_qwen_rejects_explicit_manual_implementation():
    runner = MLXLlamaRunner()

    with pytest.raises(ValueError, match="manual MLX implementation only supports Llama"):
        runner.load(
            "Qwen/Qwen3.8-27B",
            {"implementation": "manual", "weights_dir": "/models/qwen3.8"},
        )

    assert runner.model_id is None
    assert runner.implementation is None
    assert runner.weights_dir is None


def test_mlx_lm_forwards_qwen_chat_template_controls(monkeypatch):
    monkeypatch.delenv("GEIST_MLX_IMPLEMENTATION", raising=False)
    backend_class = MagicMock(return_value=MagicMock())
    module_name = "agents.architectures.llama.mlx_lm_backend"
    fake_module = _backend_module(module_name, "MLXLMBackend", backend_class)

    with patch.dict(sys.modules, {module_name: fake_module}):
        runner = MLXLlamaRunner()
        runner.load(
            "mlx-community/Qwen3.8-27B-4bit",
            {
                "weights_dir": "/models/qwen3.8",
                "chat_template_kwargs": {
                    "enable_thinking": True,
                    "preserve_thinking": False,
                },
            },
        )

    backend_class.assert_called_once_with(
        max_new_tokens=16,
        model_id="mlx-community/Qwen3.8-27B-4bit",
        weights_dir="/models/qwen3.8",
        chat_template_kwargs={
            "enable_thinking": True,
            "preserve_thinking": False,
        },
    )


def test_device_config_overrides_environment(monkeypatch):
    monkeypatch.setenv("GEIST_MLX_IMPLEMENTATION", "mlx_lm")
    backend_class = MagicMock(return_value=MagicMock())
    module_name = "agents.architectures.llama.llama_mlx"
    fake_module = _backend_module(module_name, "LlamaMLX", backend_class)
    with patch.dict(sys.modules, {module_name: fake_module}):
        runner = MLXLlamaRunner()
        runner.load(
            "mlx-community/Llama-3.1-8B-Instruct-4bit",
            {"implementation": "manual", "weights_dir": "/models/llama"},
        )
    assert runner.implementation == "manual"


def test_unknown_implementation_is_rejected():
    runner = MLXLlamaRunner()
    with pytest.raises(ValueError, match="Unknown MLX implementation"):
        runner.load("model-id", {"implementation": "other"})


def test_managed_snapshot_is_required_when_no_explicit_weights_path():
    manager = MagicMock()
    artifact = MagicMock(id="managed-mlx", backend="mlx_llama")
    manager.require_installed.return_value = (artifact, "/models/managed/snapshot")
    module_name = "app.services.local_models"
    fake_module = ModuleType(module_name)
    fake_module.get_local_model_manager = MagicMock(return_value=manager)

    with patch.dict(sys.modules, {module_name: fake_module}):
        resolved = MLXLlamaRunner._resolve_weights_dir(
            "meta-llama/Meta-Llama-3.1-8B-Instruct",
            {"artifact_id": "managed-mlx"},
        )

    assert resolved == "/models/managed/snapshot"
    manager.require_installed.assert_called_once_with("managed-mlx")


def test_mlx_runner_rejects_managed_gguf_artifact():
    manager = MagicMock()
    artifact = MagicMock(id="managed-gguf", backend="llama_server")
    manager.require_installed.return_value = (artifact, "/models/model.gguf")
    module_name = "app.services.local_models"
    fake_module = ModuleType(module_name)
    fake_module.get_local_model_manager = MagicMock(return_value=manager)

    with (
        patch.dict(sys.modules, {module_name: fake_module}),
        pytest.raises(ValueError, match="not compatible with the MLX runner"),
    ):
        MLXLlamaRunner._resolve_weights_dir("model-id", {"artifact_id": "managed-gguf"})


def test_generation_config_and_response_contract():
    runner = MLXLlamaRunner()
    runner.llama = MagicMock()
    runner.implementation = "mlx_lm"
    runner.llama.complete.return_value = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    config = GenerationConfig(
        max_tokens=8,
        temperature=0.2,
        top_p=0.9,
        frequency_penalty=0.3,
        presence_penalty=0.5,
        stop=["STOP", "END"],
    )

    result = runner.complete("system", "hello", config)

    assert result[-1]["content"] == "hi"
    assert runner.llama.max_new_tokens == 8
    assert runner.llama.temperature == 0.2
    assert runner.llama.top_p == 0.9
    assert runner.llama.frequency_penalty == 0.3
    assert runner.llama.presence_penalty == 0.5
    assert runner.llama.stop == ["STOP", "END"]
    runner.llama.complete.assert_called_once_with(
        system_prompt="system",
        user_prompt="hello",
    )


def test_manual_backend_warns_once_for_unsupported_generation_controls(caplog):
    runner = MLXLlamaRunner()
    runner.llama = MagicMock()
    runner.implementation = "manual"
    config = GenerationConfig(
        frequency_penalty=0.3,
        presence_penalty=0.5,
        stop=["STOP", "END"],
    )

    runner._apply_generation_config(config)
    runner._apply_generation_config(config)

    warnings = [
        record for record in caplog.records if "manual MLX implementation ignores" in record.message
    ]
    assert len(warnings) == 1


def test_structured_messages_reach_mlx_backend_unchanged():
    runner = MLXLlamaRunner()
    runner.llama = MagicMock()
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Remember cobalt."},
        {"role": "assistant", "content": "I will remember cobalt."},
        {"role": "user", "content": "What should you remember?"},
    ]
    runner.llama.complete_messages.return_value = [
        {"role": "user", "content": messages[-1]["content"]},
        {"role": "assistant", "content": "cobalt"},
    ]

    result = runner.complete_messages(messages, GenerationConfig(max_tokens=12))

    assert result[-1]["content"] == "cobalt"
    runner.llama.complete_messages.assert_called_once_with(messages)


def test_structured_completion_exposes_existing_mlx_metrics():
    runner = MLXLlamaRunner()
    runner.model_id = "test/model"
    runner.implementation = "mlx_lm"
    runner.llama = MagicMock()
    runner.llama.complete_messages.return_value = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    runner.llama.last_stats = {
        "prompt_tokens": 40,
        "prompt_tps": 200.0,
        "generation_tokens": 10,
        "generation_tps": 20.0,
        "peak_memory_gb": 4.5,
    }

    with patch(
        "agents.architectures.mlx_llama_runner.time.perf_counter",
        side_effect=[10.0, 11.0],
    ):
        result = runner.complete_messages_with_stats(
            [{"role": "user", "content": "hello"}],
            GenerationConfig(max_tokens=10),
        )

    assert result.generation_stats is not None
    assert result.generation_stats.backend == "mlx-lm"
    assert result.generation_stats.prompt_tokens == 40
    assert result.generation_stats.completion_tokens == 10
    assert result.generation_stats.prompt_seconds == pytest.approx(0.2)
    assert result.generation_stats.generation_seconds == pytest.approx(0.5)
    assert result.generation_stats.completion_tps == pytest.approx(10.0)
    assert result.generation_stats.peak_memory_gb == pytest.approx(4.5)


def test_stream_model_turn_exposes_mlx_metrics_and_ttft():
    runner = MLXLlamaRunner()
    runner.model_id = "test/model"
    runner.implementation = "mlx_lm"
    runner.llama = MagicMock()
    runner.llama.last_stats = {
        "prompt_tokens": 40,
        "cached_prompt_tokens": 20,
        "prompt_tps": 200.0,
        "generation_tokens": 10,
        "generation_tps": 20.0,
        "peak_memory_gb": 4.5,
    }

    def responses(*_args):
        yield ModelEvent.text_delta("hi")
        yield ModelEvent.turn_complete(ModelTurn(text="hi", finish_reason="stop"))

    runner.llama.stream_model_turn = responses

    with patch(
        "agents.architectures.mlx_llama_runner.time.perf_counter",
        side_effect=[10.0, 10.2, 11.0],
    ):
        events = list(
            runner.stream_model_turn(
                [ChatMessage(role="user", content="hello")],
                [],
                ModelRequestConfig(max_tokens=10),
            )
        )

    assert events[-1].turn is not None
    stats = events[-1].turn.generation_stats
    assert stats is not None
    assert stats.backend == "mlx-lm"
    assert stats.prompt_tokens == 40
    assert stats.cached_prompt_tokens == 20
    assert stats.completion_tokens == 10
    assert stats.prompt_seconds == pytest.approx(0.1)
    assert stats.generation_seconds == pytest.approx(0.5)
    assert stats.time_to_first_token == pytest.approx(0.2)
    assert stats.total_seconds == pytest.approx(1.0)
    assert stats.completion_tps == pytest.approx(10.0)
    assert stats.peak_memory_gb == pytest.approx(4.5)


def test_mlx_runner_returns_none_when_backend_reports_no_stats():
    runner = MLXLlamaRunner()
    runner.model_id = "test/model"
    runner.implementation = "mlx_lm"
    runner.llama = MagicMock()
    runner.llama.last_stats = {}
    runner.llama.complete_messages.return_value = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]

    result = runner.complete_messages_with_stats(
        [{"role": "user", "content": "hello"}],
        GenerationConfig(max_tokens=10),
    )
    assert result.generation_stats is None

    def responses(*_args):
        yield ModelEvent.text_delta("hi")
        yield ModelEvent.turn_complete(ModelTurn(text="hi", finish_reason="stop"))

    runner.llama.stream_model_turn = responses
    events = list(
        runner.stream_model_turn(
            [ChatMessage(role="user", content="hello")],
            [],
            ModelRequestConfig(max_tokens=10),
        )
    )
    assert events[-1].turn is not None
    assert events[-1].turn.generation_stats is None


def test_mlx_lm_backend_emits_request_local_stats_and_clears_stale_state(monkeypatch):
    monkeypatch.setenv("GEIST_MLX_DFLASH", "off")
    backend = MLXLMBackend.__new__(MLXLMBackend)
    backend.model = MagicMock()
    backend.model_id = "test/model"
    backend.tokenizer = MagicMock()
    backend.tokenizer.bos_token = None
    backend.tokenizer.apply_chat_template.return_value = "prompt"
    backend.tokenizer.encode.return_value = [1, 2, 3, 4]
    backend.max_new_tokens = 8
    backend.temperature = 0.0
    backend.top_p = 1.0
    backend.chat_template_kwargs = {}
    backend.frequency_penalty = 0.0
    backend.presence_penalty = 0.0
    backend.stop = None
    backend.prefill_step_size = 2048
    backend._generation_lock = threading.Lock()
    backend._prompt_cache = None
    backend._cached_tokens = ()
    backend.supports_native_tool_calling = False
    backend.last_stats = {"prompt_tokens": 999, "generation_tokens": 999}

    streams = iter(
        [
            [
                SimpleNamespace(
                    text="hello STOP ignored",
                    token=5,
                    prompt_tps=100.0,
                    generation_tokens=3,
                    generation_tps=30.0,
                    peak_memory=2.5,
                )
            ],
            [],
        ]
    )

    mlx_core = ModuleType("mlx.core")
    mlx_core.array = MagicMock(side_effect=lambda tokens: tuple(tokens))
    mlx_module = ModuleType("mlx")
    mlx_module.core = mlx_core
    mlx_lm_module = ModuleType("mlx_lm")
    mlx_lm_module.stream_generate = MagicMock(side_effect=lambda *_a, **_kw: iter(next(streams)))
    cache_module = ModuleType("mlx_lm.models.cache")
    cache_module.make_prompt_cache = MagicMock(return_value=[SimpleNamespace(offset=0)])
    sampler_module = ModuleType("mlx_lm.sample_utils")
    sampler_module.make_sampler = MagicMock(return_value="sampler")
    sampler_module.make_logits_processors = MagicMock(return_value=[])

    modules = {
        "mlx": mlx_module,
        "mlx.core": mlx_core,
        "mlx_lm": mlx_lm_module,
        "mlx_lm.models.cache": cache_module,
        "mlx_lm.sample_utils": sampler_module,
    }

    with patch.dict(sys.modules, modules):
        backend.stop = "STOP"
        first_events = list(
            backend.stream_model_turn(
                [ChatMessage(role="user", content="hi")],
                [],
                ModelRequestConfig(max_tokens=8),
            )
        )
        assert first_events[-1].turn is not None
        first_stats = first_events[-1].turn.generation_stats
        assert first_stats is not None
        assert first_stats.backend == "mlx-lm"
        assert first_stats.prompt_tokens == 4
        assert first_stats.completion_tokens == 3
        assert first_stats.generation_tps == pytest.approx(30.0)

        # An empty subsequent stream must clear last_stats and emit None rather than stale metrics.
        backend.stop = None
        second_events = list(
            backend.stream_model_turn(
                [ChatMessage(role="user", content="hi again")],
                [],
                ModelRequestConfig(max_tokens=8),
            )
        )
        assert second_events[-1].turn is not None
        assert second_events[-1].turn.generation_stats is None
        assert backend.last_stats == {}


def test_mlx_runner_streams_backend_segments_without_buffering():
    runner = MLXLlamaRunner()
    runner.llama = MagicMock()
    produced = []

    def responses(*args):
        for text in ("co", "balt"):
            produced.append(text)
            yield ModelEvent.text_delta(text)
        yield ModelEvent.turn_complete(ModelTurn(text="cobalt"))

    runner.llama.stream_model_turn = responses

    events = list(
        runner.stream_model_turn(
            [ChatMessage(role="user", content="Name the code word.")],
            [],
            ModelRequestConfig(max_tokens=8, temperature=0.0),
        )
    )

    assert [event.kind for event in events] == [
        "text_delta",
        "text_delta",
        "turn_complete",
    ]
    assert [event.text for event in events[:2]] == ["co", "balt"]
    assert events[-1].turn.text == "cobalt"
    assert produced == ["co", "balt"]


def test_mlx_runner_stream_can_resume_and_close_on_different_workers():
    runner = MLXLlamaRunner()
    runner.llama = MagicMock()
    closed = []
    model_threads = []

    def responses(*args):
        try:
            model_threads.append(threading.get_ident())
            yield ModelEvent.text_delta("first")
            model_threads.append(threading.get_ident())
            yield ModelEvent.text_delta("second")
        finally:
            model_threads.append(threading.get_ident())
            closed.append(True)

    runner.llama.stream_model_turn = responses
    stream = runner.stream_model_turn([], [], ModelRequestConfig())
    with ThreadPoolExecutor(max_workers=1) as first, ThreadPoolExecutor(max_workers=1) as second:
        assert first.submit(next, stream).result(timeout=2).text == "first"
        competing = runner.stream_model_turn([], [], ModelRequestConfig())
        with pytest.raises(RuntimeError, match="busy"):
            first.submit(next, competing).result(timeout=2)
        assert second.submit(next, stream).result(timeout=2).text == "second"
        second.submit(stream.close).result(timeout=2)
    assert closed == [True]
    assert len(set(model_threads)) == 1
    assert runner._request_lock.acquire(blocking=False)
    runner._request_lock.release()
    runner.cleanup()
    assert runner._worker is None


def test_public_load_stream_and_worker_side_close_share_one_thread(monkeypatch):
    threads = []

    class Backend:
        def __init__(self, **kwargs):
            threads.append(threading.current_thread())

        def stream_model_turn(self, *args):
            try:
                threads.append(threading.current_thread())
                yield ModelEvent.text_delta("first")
            finally:
                threads.append(threading.current_thread())

        def cleanup(self):
            threads.append(threading.current_thread())

    module = _backend_module("mlx_lm_backend", "MLXLMBackend", Backend)
    monkeypatch.setitem(sys.modules, "agents.architectures.llama.mlx_lm_backend", module)
    runner = MLXLlamaRunner()
    runner.load("tiny", {"implementation": "mlx_lm", "weights_dir": "/models/tiny"})
    stream = runner.stream_model_turn([], [], ModelRequestConfig())
    try:
        assert next(stream).text == "first"
        submit = runner._worker.submit

        def guarded_submit(*args, **kwargs):
            # A broken reentrancy guard fails instead of hanging the test process.
            assert threading.current_thread() is not runner._worker_thread
            return submit(*args, **kwargs)

        monkeypatch.setattr(runner._worker, "submit", guarded_submit)
        runner._on_worker(stream.close)
        assert not runner._request_lock.locked()
        runner.cleanup()
        assert len(set(threads)) == 1
        assert threads[0] is not threading.current_thread()
    finally:
        stream.close()
        runner.cleanup()


def test_failed_initial_load_releases_worker():
    runner = MLXLlamaRunner()
    with pytest.raises(ValueError, match="Unknown MLX implementation"):
        runner.load("tiny", {"implementation": "invalid"})
    assert runner._worker is runner._worker_thread is None
    assert not runner._request_lock.locked()


def test_memory_failure_during_load_is_classified_and_retry_releases_worker():
    runner = MLXLlamaRunner()
    original = RuntimeError("[malloc] Unable to allocate 123456 bytes.")
    with (
        patch.object(runner, "_load", side_effect=original),
        pytest.raises(ModelMemoryError) as caught,
    ):
        runner.load("test/model")
    assert caught.value.code == "unified_memory"
    assert not caught.value.can_offload_to_system_ram
    assert "load this model" in str(caught.value)
    assert caught.value.__cause__ is original
    assert runner._worker is runner._worker_thread is None
    assert not runner._request_lock.locked()
    with patch.object(runner, "_load") as retry:
        runner.load("test/model")
        retry.assert_called_once()
    runner.cleanup()


@pytest.mark.parametrize("operation", ["complete", "complete_messages", "stream_model_turn"])
def test_memory_failure_during_generation_preserves_stream_cleanup(operation):
    runner = MLXLlamaRunner()
    backend = MagicMock()
    runner.llama = backend
    runner.implementation = "mlx_lm"
    original = RuntimeError("[METAL] Command buffer execution failed: Insufficient Memory")
    backend.complete.side_effect = original
    backend.complete_messages.side_effect = original
    closed = []

    def failing_stream(*_args):
        try:
            yield ModelEvent.text_delta("partial reply")
            raise original
        finally:
            closed.append(True)

    backend.stream_model_turn = failing_stream
    try:
        with pytest.raises(ModelMemoryError) as caught:
            if operation == "complete":
                runner.complete("", "Hello", GenerationConfig())
            elif operation == "complete_messages":
                runner.complete_messages([], GenerationConfig())
            else:
                stream = runner.stream_model_turn([], [], ModelRequestConfig())
                assert next(stream).text == "partial reply"
                list(stream)
        assert caught.value.code == "unified_memory"
        assert "continue this response" in str(caught.value)
        assert not caught.value.can_offload_to_system_ram
        assert caught.value.__cause__ is original
        assert not runner._request_lock.locked()
        if operation == "stream_model_turn":
            assert closed == [True]
    finally:
        runner.cleanup()


@pytest.mark.parametrize("operation", ["load", "complete", "complete_messages"])
def test_nonstreaming_requests_fail_busy_during_active_stream(operation):
    runner = MLXLlamaRunner()
    runner._request_lock.acquire()
    try:
        with pytest.raises(RuntimeError, match="busy"):
            if operation == "load":
                runner.load("tiny")
            elif operation == "complete":
                runner.complete("", "hello", GenerationConfig())
            else:
                runner.complete_messages([], GenerationConfig())
        assert runner._worker is None
    finally:
        runner._request_lock.release()


@pytest.mark.parametrize("markup", ["<tool_call>", "</tool_call>"])
def test_mlx_lm_rejects_tool_markup_without_tools_before_exposing_it(markup):
    backend = MLXLMBackend.__new__(MLXLMBackend)
    backend.stream_messages = lambda *args: iter("Hello. " + markup + "secret arguments")
    stream = backend.stream_model_turn([], [], ModelRequestConfig())
    visible = []
    with pytest.raises(ValueError, match="tool"):
        for event in stream:
            visible.append(event.text)
    assert "".join(visible) == "Hello."


@pytest.mark.parametrize("offer_other_tool", [False, True])
def test_mlx_lm_rejects_historical_unoffered_tool_without_exposing_it(offer_other_tool):
    backend = MLXLMBackend.__new__(MLXLMBackend)
    backend.supports_native_tool_calling = True
    name = provider_tool_name("past.lookup")
    response = f'<tool_call>{{"name":"{name}","arguments":{{}}}}</tool_call>'
    backend.stream_messages = lambda *args: iter(response)
    history = [
        ChatMessage(
            role="assistant", tool_calls=[ToolCall(id="old", name="past.lookup", arguments={})]
        )
    ]
    stream = backend.stream_model_turn(
        history, [_search_tool()] if offer_other_tool else [], ModelRequestConfig()
    )
    with pytest.raises(ValueError, match="unknown tool"):
        for event in stream:
            pytest.fail(f"Unavailable tool exposed an event: {event.kind}")


def test_mlx_lm_prompt_uses_native_roles_for_conversation_history():
    backend = MLXLMBackend.__new__(MLXLMBackend)
    backend.tokenizer = MagicMock()
    backend.model_id = "Qwen/Qwen3.8-27B"
    backend.chat_template_kwargs = {}
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Remember cobalt."},
        {"role": "assistant", "content": "I will remember cobalt."},
        {"role": "user", "content": "What should you remember?"},
    ]
    backend.tokenizer.apply_chat_template.return_value = "rendered prompt"

    prompt = backend._build_messages_prompt(messages)

    assert prompt == "rendered prompt"
    backend.tokenizer.apply_chat_template.assert_called_once_with(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def test_mlx_lm_prompt_allows_qwen_thinking_override():
    backend = MLXLMBackend.__new__(MLXLMBackend)
    backend.tokenizer = MagicMock()
    backend.model_id = "Qwen/Qwen3.8-27B"
    backend.chat_template_kwargs = {
        "enable_thinking": True,
        "preserve_thinking": False,
    }
    backend.tokenizer.apply_chat_template.return_value = "rendered prompt"
    messages = [{"role": "user", "content": "hello"}]

    backend._build_messages_prompt(messages)

    backend.tokenizer.apply_chat_template.assert_called_once_with(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
        preserve_thinking=False,
    )


def test_mlx_lm_prompt_keeps_structural_template_options():
    backend = MLXLMBackend.__new__(MLXLMBackend)
    backend.tokenizer = MagicMock()
    backend.model_id = "Qwen/Qwen3.8-27B"
    backend.chat_template_kwargs = {
        "tokenize": True,
        "add_generation_prompt": False,
    }
    backend.tokenizer.apply_chat_template.return_value = "rendered prompt"
    messages = [{"role": "user", "content": "hello"}]

    backend._build_messages_prompt(messages)

    backend.tokenizer.apply_chat_template.assert_called_once_with(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


@pytest.mark.parametrize("tool_format", ["json", "xml"])
def test_mlx_lm_native_turn_preserves_tool_history_and_parses_call(tool_format):
    backend = MLXLMBackend.__new__(MLXLMBackend)
    backend.model_id = "Qwen/Qwen3.8-27B"
    backend.supports_native_tool_calling = True
    safe_name = provider_tool_name("web.search")
    response = (
        f'<tool_call>{{"name":"{safe_name}","arguments":{{"query":"123"}}}}</tool_call>'
        if tool_format == "json"
        else f"<tool_call>\n<function={safe_name}>\n<parameter=query>\n123\n</parameter>\n</function>\n</tool_call>"
    )
    backend.stream_messages = MagicMock(
        return_value=iter(response[index : index + 7] for index in range(0, len(response), 7))
    )
    messages = [
        ChatMessage(role="user", content="Find news"),
        ChatMessage(
            role="assistant",
            content="Earlier answer",
        ),
        ChatMessage(role="user", content="Search now"),
    ]

    events = list(
        backend.stream_model_turn(
            messages,
            [_search_tool()],
            ModelRequestConfig(),
        )
    )

    rendered_messages, rendered_tools = backend.stream_messages.call_args.args
    assert rendered_messages[1] == {"role": "assistant", "content": "Earlier answer"}
    assert rendered_tools[0]["function"]["name"] == safe_name
    turn = events[-1].turn
    assert turn is not None
    assert turn.tool_calls[0].name == "web.search"
    assert turn.tool_calls[0].arguments == {"query": "123"}


@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize("with_tools", [False, True])
def test_mlx_lm_turn_streams_lazily_and_closes(cancel, with_tools):
    backend = MLXLMBackend.__new__(MLXLMBackend)
    backend.model_id = "Qwen/Qwen3.8-27B"
    backend.supports_native_tool_calling = True
    produced = []
    closed = []

    def responses(*args):
        try:
            for segment in ("co", "balt"):
                produced.append(segment)
                yield segment
        finally:
            closed.append(True)

    backend.stream_messages = responses
    events = backend.stream_model_turn(
        [ChatMessage(role="user", content="Name the code word.")],
        [_search_tool()] if with_tools else [],
        ModelRequestConfig(),
    )
    first = next(events)
    assert first.kind == "text_delta"
    assert produced == ["co"]
    if cancel:
        events.close()
        assert produced == ["co"]
    else:
        remaining = list(events)
        assert [event.kind for event in remaining] == ["text_delta", "turn_complete"]
        assert remaining[-1].turn.text == "cobalt"
    assert closed == [True]


@pytest.mark.parametrize(
    "markup, error",
    [
        ("<tool_call>{bad}</tool_call>", "invalid tool-call JSON"),
        (
            "<tool_call><function=safe><parameter=query>x</function></tool_call>",
            "malformed function parameter markup",
        ),
    ],
)
def test_mlx_tool_stream_closes_on_malformed_call_without_completing_turn(markup, error):
    backend = MLXLMBackend.__new__(MLXLMBackend)
    backend.model_id = "Qwen/Qwen3.8-27B"
    backend.supports_native_tool_calling = True
    closed = []
    produced = []
    markup = markup.replace("<function=safe>", f"<function={provider_tool_name('web.search')}>")

    def responses(*args):
        try:
            for part in ("Working.", markup, "Must not be consumed"):
                produced.append(part)
                yield part
        finally:
            closed.append(True)

    backend.stream_messages = responses
    events = backend.stream_model_turn(
        [ChatMessage(role="user", content="Look this up")], [_search_tool()], ModelRequestConfig()
    )
    assert next(events).text == "Working."
    with pytest.raises(ValueError, match=error):
        next(events)
    assert closed == [True]
    assert len(produced) == 2


def test_manual_mlx_stays_tool_disabled():
    runner = MLXLlamaRunner()
    runner.llama = MagicMock()
    runner.model_id = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    runner.implementation = "manual"
    runner.supports_native_tool_calling = False

    with pytest.raises(ValueError, match="does not support native tool calling"):
        list(
            runner.stream_model_turn(
                [ChatMessage(role="user", content="search")],
                [_search_tool()],
                ModelRequestConfig(),
            )
        )


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        ("Qwen/Qwen3-8B", True),
        ("Qwen/Qwen3.8-27B", True),
        ("mlx-community/Qwen3.8-27B-4bit", True),
        ("Qwen/Qwen3-32B", True),
        ("Qwen/Qwen2.5-7B-Instruct", False),
        ("deepseek-ai/DeepSeek-R1-Distill-Qwen-32B", False),
        ("meta-llama/Llama-3.1-8B-Instruct", False),
    ],
)
def test_qwen3_model_detection(model_id, expected):
    assert _is_qwen3_model(model_id) is expected


def test_stop_sequence_helpers_handle_chunk_boundaries_and_duplicates():
    stops = _normalize_stops(["<END>", "<END>", "STOP", ""])

    assert stops == ("<END>", "STOP")
    assert _first_stop_index("answer<END>ignored", stops) == 6
    assert _first_stop_index("answer", stops) is None
    assert _stop_prefix_length("answer<EN", stops) == 3
    assert _stop_prefix_length("answer", stops) == 0


def test_qwen3_stream_warns_for_unsupported_penalties_and_cross_chunk_stop(caplog):
    backend = MLXLMBackend.__new__(MLXLMBackend)
    backend.model = object()
    backend.tokenizer = MagicMock()
    backend.tokenizer.apply_chat_template.return_value = "rendered prompt"
    backend.chat_template_kwargs = {}
    backend.model_id = "Qwen/Qwen3.8-27B"
    backend.max_new_tokens = 100
    backend.temperature = 1.0
    backend.top_p = 0.95
    backend.frequency_penalty = 0.2
    backend.presence_penalty = 0.5
    backend.stop = "<END>"

    responses = [
        SimpleNamespace(
            text="answer<EN",
            prompt_tokens=10,
            prompt_tps=20.0,
            generation_tokens=2,
            generation_tps=5.0,
            peak_memory=1.0,
        ),
        SimpleNamespace(
            text="D>ignored",
            prompt_tokens=10,
            prompt_tps=20.0,
            generation_tokens=3,
            generation_tps=5.0,
            peak_memory=1.0,
        ),
    ]

    def response_stream():
        for response in responses:
            yield response.text

    stream = response_stream()
    backend._stream_prompt = MagicMock(return_value=stream)
    make_sampler = MagicMock(return_value="sampler")
    logits_processors = [object(), object()]
    make_logits_processors = MagicMock(return_value=logits_processors)
    mlx_lm_module = ModuleType("mlx_lm")
    sample_utils_module = _backend_module(
        "mlx_lm.sample_utils",
        "make_sampler",
        make_sampler,
    )
    sample_utils_module.make_logits_processors = make_logits_processors

    with (
        patch.dict(
            sys.modules,
            {
                "mlx_lm": mlx_lm_module,
                "mlx_lm.sample_utils": sample_utils_module,
            },
        ),
    ):
        chunks = list(backend.stream_messages([{"role": "user", "content": "hello"}]))

    assert chunks == ["answer"]
    make_sampler.assert_called_once_with(temp=1.0, top_p=0.95, top_k=20)
    make_logits_processors.assert_called_once_with()
    assert "presence/frequency penalties" in caplog.text
    backend._stream_prompt.assert_called_once_with("rendered prompt", "sampler", logits_processors)
    assert stream.gi_frame is None


def test_non_qwen_stream_omits_top_k_and_empty_logits_processors():
    backend = MLXLMBackend.__new__(MLXLMBackend)
    backend.model = object()
    backend.tokenizer = MagicMock()
    backend.tokenizer.apply_chat_template.return_value = "rendered prompt"
    backend.chat_template_kwargs = {}
    backend.model_id = "meta-llama/Llama-3.1-8B-Instruct"
    backend.max_new_tokens = 8
    backend.temperature = 0.7
    backend.top_p = 0.9
    backend.frequency_penalty = 0.0
    backend.presence_penalty = 0.0
    backend.stop = None

    backend._stream_prompt = MagicMock(return_value=iter(()))
    make_sampler = MagicMock(return_value="sampler")
    make_logits_processors = MagicMock(return_value=[])
    mlx_lm_module = ModuleType("mlx_lm")
    sample_utils_module = _backend_module(
        "mlx_lm.sample_utils",
        "make_sampler",
        make_sampler,
    )
    sample_utils_module.make_logits_processors = make_logits_processors

    with patch.dict(
        sys.modules,
        {
            "mlx_lm": mlx_lm_module,
            "mlx_lm.sample_utils": sample_utils_module,
        },
    ):
        assert list(backend.stream_messages([{"role": "user", "content": "hello"}])) == []

    make_sampler.assert_called_once_with(temp=0.7, top_p=0.9)
    make_logits_processors.assert_called_once_with()
    backend._stream_prompt.assert_called_once_with("rendered prompt", "sampler", None)


def test_mlx_lm_uses_a_thread_local_generation_stream():
    mlx_core = MagicMock()
    generation_module = MagicMock()
    thread_local_stream = MagicMock()
    mlx_lm_module = ModuleType("mlx_lm")
    tokenizer = MagicMock()
    tokenizer.chat_template = "{{ tools }}"
    tokenizer.apply_chat_template.side_effect = lambda _messages, **kwargs: str(
        kwargs.get("tools") or []
    )
    mlx_lm_module.load = MagicMock(return_value=(MagicMock(), tokenizer))
    mlx_core.new_thread_local_stream.return_value = thread_local_stream

    with (
        patch.dict(sys.modules, {"mlx_lm": mlx_lm_module}),
        patch(
            "agents.architectures.llama.mlx_lm_backend.importlib.import_module",
            side_effect=lambda name: (mlx_core if name == "mlx.core" else generation_module),
        ),
    ):
        backend = MLXLMBackend(max_new_tokens=8, model_id="Qwen/Qwen3.8-27B")

    assert generation_module.generation_stream is thread_local_stream
    assert backend.supports_native_tool_calling is True
    with ThreadPoolExecutor(max_workers=1) as first, ThreadPoolExecutor(max_workers=1) as second:
        first.submit(backend._generation_lock.acquire).result(timeout=2)
        second.submit(backend._generation_lock.release).result(timeout=2)
    backend._prompt_cache = object()
    backend._dflash = object()
    backend.cleanup()
    assert backend.model is backend.tokenizer is backend._prompt_cache is backend._dflash is None


def test_mlx_prefill_step_size_rejects_invalid_values(monkeypatch):
    monkeypatch.setenv("GEIST_MLX_PREFILL_STEP_SIZE", "0")

    with pytest.raises(ValueError, match="greater than zero"):
        _prefill_step_size()


def test_mlx_lm_reuses_an_exact_conversation_prefix(monkeypatch):
    monkeypatch.setenv("GEIST_MLX_DFLASH", "off")
    backend = MLXLMBackend.__new__(MLXLMBackend)
    backend.model = MagicMock()
    backend.model_id = "Qwen/Qwen3.8-27B"
    backend.tokenizer = MagicMock()
    backend.tokenizer.bos_token = None
    backend.tokenizer.apply_chat_template.side_effect = ("first", "second")
    backend.tokenizer.encode.side_effect = ([1, 2], [1, 2, 3, 4])
    backend.max_new_tokens = 2
    backend.temperature = 0.0
    backend.top_p = 1.0
    backend.chat_template_kwargs = {}
    backend.frequency_penalty = 0.0
    backend.presence_penalty = 0.0
    backend.stop = None
    backend.prefill_step_size = 2048
    backend._generation_lock = threading.Lock()
    backend._prompt_cache = None
    backend._cached_tokens = ()
    prompt_cache = [SimpleNamespace(offset=0)]

    mlx_core = ModuleType("mlx.core")
    mlx_core.array = MagicMock(side_effect=lambda tokens: tuple(tokens))
    mlx_module = ModuleType("mlx")
    mlx_module.core = mlx_core
    mlx_lm_module = ModuleType("mlx_lm")
    cache_module = ModuleType("mlx_lm.models.cache")
    cache_module.make_prompt_cache = MagicMock(return_value=prompt_cache)
    sampler_module = ModuleType("mlx_lm.sample_utils")
    sampler_module.make_sampler = MagicMock(return_value="sampler")
    sampler_module.make_logits_processors = MagicMock(return_value=[])
    calls = []

    def stream_generate(*args, **kwargs):
        calls.append((args, kwargs))
        prompt_cache[0].offset += len(args[2]) + 1
        token = 9 if len(calls) == 1 else 10
        yield SimpleNamespace(
            text="A" if len(calls) == 1 else "B",
            token=token,
            prompt_tps=100.0,
            generation_tokens=1,
            generation_tps=20.0,
            peak_memory=1.0,
        )

    mlx_lm_module.stream_generate = stream_generate
    modules = {
        "mlx": mlx_module,
        "mlx.core": mlx_core,
        "mlx_lm": mlx_lm_module,
        "mlx_lm.models.cache": cache_module,
        "mlx_lm.sample_utils": sampler_module,
    }

    with patch.dict(sys.modules, modules):
        assert "".join(backend.stream_messages([{"role": "user", "content": "x"}])) == "A"
        backend.tokenizer.encode.side_effect = ([1, 2, 9, 3, 4],)
        assert "".join(backend.stream_messages([{"role": "user", "content": "y"}])) == "B"

    assert calls[0][0][2] == (1, 2)
    assert calls[1][0][2] == (3, 4)
    assert calls[1][1]["prompt_cache"] is prompt_cache
    assert backend.last_stats["cached_prompt_tokens"] == 3
    cache_module.make_prompt_cache.assert_called_once_with(backend.model)


@pytest.mark.parametrize(
    "cache_offset,limit,retained", [(3, 32768, True), (2, 32768, False), (3, 2, False)]
)
def test_mlx_lm_discards_cache_when_the_prefix_changes(monkeypatch, cache_offset, limit, retained):
    monkeypatch.setenv("GEIST_MLX_DFLASH", "off")
    monkeypatch.setattr(
        "agents.architectures.llama.mlx_lm_backend.MAX_RETAINED_PREFIX_TOKENS", limit
    )
    backend = MLXLMBackend.__new__(MLXLMBackend)
    backend.model = MagicMock()
    backend.model_id = "Qwen/Qwen3.8-27B"
    backend.tokenizer = MagicMock()
    backend.tokenizer.bos_token = None
    backend.tokenizer.apply_chat_template.return_value = "changed"
    backend.tokenizer.encode.return_value = [7, 8]
    backend.max_new_tokens = 1
    backend.temperature = 0.0
    backend.top_p = 1.0
    backend.chat_template_kwargs = {}
    backend.frequency_penalty = 0.0
    backend.presence_penalty = 0.0
    backend.stop = None
    backend.prefill_step_size = 2048
    backend._generation_lock = threading.Lock()
    backend._prompt_cache = MagicMock(name="old_cache")
    backend._cached_tokens = (1, 2, 3)
    fresh_cache = [SimpleNamespace(offset=cache_offset)]

    mlx_core = ModuleType("mlx.core")
    mlx_core.array = MagicMock(side_effect=lambda tokens: tuple(tokens))
    mlx_module = ModuleType("mlx")
    mlx_module.core = mlx_core
    mlx_lm_module = ModuleType("mlx_lm")
    mlx_lm_module.stream_generate = MagicMock(
        return_value=iter(
            [
                SimpleNamespace(
                    text="C",
                    token=11,
                    prompt_tps=50.0,
                    generation_tokens=1,
                    generation_tps=10.0,
                    peak_memory=1.0,
                )
            ]
        )
    )
    cache_module = ModuleType("mlx_lm.models.cache")
    cache_module.make_prompt_cache = MagicMock(return_value=fresh_cache)
    sampler_module = ModuleType("mlx_lm.sample_utils")
    sampler_module.make_sampler = MagicMock(return_value="sampler")
    sampler_module.make_logits_processors = MagicMock(return_value=[])

    with patch.dict(
        sys.modules,
        {
            "mlx": mlx_module,
            "mlx.core": mlx_core,
            "mlx_lm": mlx_lm_module,
            "mlx_lm.models.cache": cache_module,
            "mlx_lm.sample_utils": sampler_module,
        },
    ):
        assert "".join(backend.stream_messages([{"role": "user", "content": "z"}])) == "C"

    assert backend.last_stats["cached_prompt_tokens"] == 0
    assert backend._prompt_cache is (fresh_cache if retained else None)
    cache_module.make_prompt_cache.assert_called_once_with(backend.model)


def test_mlx_runtime_imports_with_installed_setuptools():
    """Verify native MLX stack and setuptools>=84 install and import cleanly on Apple silicon."""
    import importlib
    import importlib.util
    from importlib import metadata

    mx = pytest.importorskip("mlx.core")
    if getattr(mx, "__file__", None) is None:
        pytest.skip("mlx.core is mocked in this test session")
    pytest.importorskip("mlx_lm")

    if (
        importlib.util.find_spec("PyInstaller") is not None
        or importlib.util.find_spec("setuptools") is not None
    ):
        setuptools_version = metadata.version("setuptools")
        assert int(setuptools_version.split(".", 1)[0]) >= 84
        importlib.import_module("setuptools")

    for module_name in (
        "mlx_lm",
        "transformers",
        "sentencepiece",
        "safetensors",
        "agents.architectures.mlx_llama_runner",
        "agents.architectures.llama.mlx_lm_backend",
    ):
        importlib.import_module(module_name)

    result = mx.add(mx.array([1.0, 2.0]), mx.array([3.0, 4.0]))
    assert result.tolist() == [4.0, 6.0]

