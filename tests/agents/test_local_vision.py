"""Local vision integration with tiny artifacts and synthetic model runtimes."""

import base64
import hashlib
import sys
import threading
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from agents.architectures.llama.mlx_vlm_backend import MLXVLMBackend
from agents.architectures.llama_server_process import LlamaServerConnection
from agents.architectures.llama_server_runner import LlamaServerRunner
from agents.architectures.mlx_llama_runner import MLXLlamaRunner
from agents.architectures.registry import get_model_by_id
from agents.factory import AgentFactory
from agents.local_agent import LocalAgent
from agents.model_catalog import QWEN3_VL_MODEL
from agents.models.tool_calling import ChatMessage, ModelRequestConfig, ModelUsage
from app.api.v1.endpoints import models
from app.services import local_models


GGUF, MLX = [
    asset for asset in local_models.CURATED_LOCAL_ARTIFACTS if asset.model_id == QWEN3_VL_MODEL
]


def _image(color, fmt="PNG"):
    buffer = BytesIO()
    Image.new("RGB", (8, 6), color).save(buffer, format=fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buffer.getvalue()).decode()


def _agent(runner):
    agent = LocalAgent.__new__(LocalAgent)
    agent.runner = runner
    return agent


@pytest.mark.parametrize(
    ("system", "cpu", "backend"),
    [
        ("win32", "AMD64", "llama_server"),
        ("linux", "x86_64", "llama_server"),
        ("darwin", "arm64", "mlx_llama"),
    ],
)
def test_local_vision_routes_and_opt_in_assets(monkeypatch, system, cpu, backend):
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr("platform.machine", lambda: cpu)
    assert AgentFactory._infer_runner_type(QWEN3_VL_MODEL) == backend
    for artifact in (GGUF, MLX):
        assert artifact.supports_vision and len(artifact.revision) == 40
    assert GGUF.projector_filename == GGUF.shards[1].filename
    assert all(len(s.sha256) == 64 for s in GGUF.shards)
    assert GGUF.size_bytes == sum(s.size_bytes for s in GGUF.shards)
    assert {"model.safetensors", "preprocessor_config.json", "chat_template.jinja"} <= set(
        MLX.allow_patterns
    )
    assert all(len(sha) == 64 for _, sha in local_models._QWEN3_VL_MLX_FILES.values())


def test_projector_verified_before_vision_dispatch(tmp_path, monkeypatch):
    blobs = (b"GGUFmodel", b"GGUFprojector")
    artifact = replace(
        GGUF,
        size_bytes=sum(map(len, blobs)),
        shards=tuple(
            replace(s, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            for s, data in zip(GGUF.shards, blobs, strict=True)
        ),
    )
    downloads = []

    def download(item, directory, _progress):
        downloads.append(item.id)
        for shard, data in zip(item.shards, blobs, strict=True):
            (directory / shard.filename).write_bytes(data)

    manager = local_models.LocalModelManager(
        tmp_path, artifacts=(artifact,), downloader=download, artifact_support=lambda _: True
    )
    monkeypatch.setattr(models, "get_local_model_manager", lambda: manager)
    monkeypatch.setattr(local_models, "get_local_model_manager", lambda: manager)
    info = get_model_by_id(QWEN3_VL_MODEL)
    try:
        assert not local_models.local_vision_ready(QWEN3_VL_MODEL)
        assert not models._model_response(info).supports_vision
        with pytest.raises(RuntimeError, match="explicitly"):
            manager.require_installed(QWEN3_VL_MODEL)
        assert not downloads
        model = manager.download_artifact(artifact.id)
        assert downloads == [artifact.id]
        assert models._model_response(info).supports_vision
        assert local_models.local_vision_ready(QWEN3_VL_MODEL, artifact.id)
        assert not local_models.local_vision_ready("other-model", artifact.id)
        projector = model.with_name(artifact.projector_filename)
        projector.write_bytes(b"GGUFcorrupted")
        with pytest.raises(RuntimeError, match="verification"):
            manager.require_installed(QWEN3_VL_MODEL)
        projector.unlink()
        assert not local_models.local_vision_ready(QWEN3_VL_MODEL)
        assert not models._model_response(info).supports_vision
    finally:
        manager.shutdown()


def test_mlx_processor_and_weights_verified(tmp_path, monkeypatch):
    files = {name: (1, hashlib.sha256(b"a").hexdigest()) for name in MLX.allow_patterns}
    monkeypatch.setattr(local_models, "_QWEN3_VL_MLX_FILES", files)
    for name in files:
        (tmp_path / name).write_bytes(b"a")
    local_models.LocalModelManager._write_directory_manifest(MLX, tmp_path)
    verify = local_models.LocalModelManager._verify_snapshot
    assert verify(MLX, tmp_path) == MLX.revision
    processor = tmp_path / "preprocessor_config.json"
    processor.write_bytes(b"b")
    with pytest.raises(ValueError, match="SHA-256"):
        verify(MLX, tmp_path)
    processor.unlink()
    with pytest.raises(ValueError, match="incomplete"):
        verify(MLX, tmp_path, verify_weights=False)


def test_text_only_llama_runner_observes_cancellation_before_client_access():
    agent = _agent(LlamaServerRunner(model_manager=MagicMock(), server_manager=MagicMock()))
    cancel = threading.Event()
    cancel.set()
    assert not agent.vision_ready()
    assert not list(
        agent.stream_model_turn(
            [ChatMessage("user", "hello")], [], ModelRequestConfig(), cancellation=cancel
        )
    )


def test_llama_vision_sends_inline_images_to_private_server_only(tmp_path):
    model = tmp_path / GGUF.filename
    manager = MagicMock()
    manager.require_installed.return_value = (GGUF, model)
    private = MagicMock()
    private.start.return_value = LlamaServerConnection(
        "http://127.0.0.1:43941", "private", "cpu", QWEN3_VL_MODEL, str(model)
    )
    runner = LlamaServerRunner(model_manager=manager, server_manager=private)
    agent = _agent(runner)
    screenshot = _image("red")
    turn = [ChatMessage("user", "Which color?", images=(screenshot,))]
    with pytest.raises(ValueError, match="vision-capable"):
        list(agent.stream_model_turn(turn, [], ModelRequestConfig()))
    with patch("agents.architectures.llama_server_runner.httpx.Client") as client:
        runner.load(QWEN3_VL_MODEL)
        assert client.call_args.kwargs["trust_env"] is False
        assert agent.vision_ready()
        assert private.start.call_args.kwargs["projector_path"] == model.with_name(
            GGUF.projector_filename
        )
        stream = client.return_value.stream
        cancel = threading.Event()
        cancel.set()
        assert not list(
            agent.stream_model_turn(turn, [], ModelRequestConfig(), cancellation=cancel)
        )
        for bad in (
            ChatMessage("user", images=("https://example.com/image",)),
            ChatMessage("system", images=(screenshot,)),
        ):
            with pytest.raises(ValueError, match="inline"):
                list(agent.stream_model_turn([bad], [], ModelRequestConfig()))
        stream.assert_not_called()
        cancel.clear()
        response = stream.return_value.__enter__.return_value
        response.iter_lines.return_value = [
            'data: {"choices":[{"delta":{"content":"red"}}]}',
            "data: [DONE]",
        ]
        events = list(agent.stream_model_turn(turn, [], ModelRequestConfig(), cancellation=cancel))
        assert events[-1].turn.text == "red"
        assert stream.call_args.args[1] == "http://127.0.0.1:43941/v1/chat/completions"
        assert stream.call_args.kwargs["json"]["messages"][0]["content"] == [
            {"type": "text", "text": "Which color?"},
            {"type": "image_url", "image_url": {"url": screenshot}},
        ]
        runner.cleanup()
        assert not agent.vision_ready()


def test_mlx_vlm_accounts_for_each_turn_once_even_with_interleaved_streams(monkeypatch):
    backend = MLXVLMBackend.__new__(MLXVLMBackend)
    backend.model = object()
    backend.processor = MagicMock()
    backend.processor.tokenizer.apply_chat_template.return_value = "prompt"
    backend.stop = "<stop>"
    chunks = iter(
        [
            [("one", 7, 1), (" two", 7, 2)],
            [("early<stop>ignored", 11, 1)],
            [],
        ]
    )

    def generate(*args, **kwargs):
        for text, prompt, count in next(chunks):
            yield SimpleNamespace(text=text, prompt_tokens=prompt, generation_tokens=count)

    monkeypatch.setitem(sys.modules, "mlx_vlm", SimpleNamespace(stream_generate=generate))
    with patch.object(ModelUsage, "from_provider", wraps=ModelUsage.from_provider) as usage:
        first = backend.stream_model_turn([], [], ModelRequestConfig())
        assert [next(first).text, next(first).text] == ["one", " two"]
        second = list(backend.stream_model_turn([], [], ModelRequestConfig()))[-1].turn
        assert second.text == "early" and second.usage == ModelUsage(11, 1)
        assert next(first).turn.usage == ModelUsage(7, 2)
        empty = list(backend.stream_model_turn([], [], ModelRequestConfig()))[-1].turn
        assert empty.usage == ModelUsage()
        assert usage.call_count == 2


def test_mlx_vlm_preserves_image_order_and_releases_stream_on_cancel(tmp_path, monkeypatch):
    manager = MagicMock()
    manager.require_installed.return_value = (MLX, tmp_path)
    monkeypatch.setattr(local_models, "get_local_model_manager", lambda: manager)
    mx = MagicMock()
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setitem(sys.modules, "mlx_vlm.generate", SimpleNamespace())
    processor = MagicMock()
    template = processor.tokenizer.apply_chat_template
    template.return_value = "one <|image_pad|> two <|image_pad|>"
    runtime = MagicMock()
    runtime.load.return_value = (object(), processor)
    closed = []

    def generate(_model, _processor, **kwargs):
        assert [img.size for img in kwargs["image"]] == [(8, 6), (8, 6)]
        assert kwargs["image"][0].getpixel((0, 0)) == (255, 0, 0)
        assert kwargs["image"][1].getpixel((0, 0))[2] > 250
        assert kwargs["max_tokens"] == 42
        try:
            yield SimpleNamespace(text="red")
            yield SimpleNamespace(text=" and blue")
        finally:
            closed.append(True)

    runtime.stream_generate.side_effect = generate
    monkeypatch.setitem(sys.modules, "mlx_vlm", runtime)
    runner = MLXLlamaRunner()
    agent = _agent(runner)
    try:
        runner.load(QWEN3_VL_MODEL, {"implementation": "mlx_lm", "artifact_id": MLX.id})
        manager.require_installed.assert_called_once_with(MLX.id)
        runtime.load.assert_called_once_with(
            str(tmp_path.resolve()), local_files_only=True, trust_remote_code=False
        )
        assert agent.vision_ready()
        messages = [
            ChatMessage("user", "first", images=(_image("red"),)),
            ChatMessage("assistant", "red"),
            ChatMessage("user", "second", images=(_image("blue", "JPEG"),)),
        ]
        config = ModelRequestConfig(max_tokens=42)
        cancel = threading.Event()
        events = agent.stream_model_turn(messages, [], config, cancellation=cancel)
        assert next(events).text == "red"
        cancel.set()
        assert not list(events) and closed == [True]
        assert list(agent.stream_model_turn(messages, [], config))[-1].turn.text == "red and blue"
        assert closed == [True, True]
        dialogue = template.call_args.args[0]
        assert dialogue[0]["content"] == [{"type": "image"}, {"type": "text", "text": "first"}]
        assert dialogue[1]["content"] == "red"
        assert "base64" not in str(dialogue)
    finally:
        runner.cleanup()
    assert not agent.vision_ready()
