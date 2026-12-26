"""Offline Qwen3-VL inference, called only on MLXLlamaRunner's serial worker."""

from __future__ import annotations

import base64
import importlib
from collections.abc import Iterator
from contextlib import ExitStack, closing
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from agents.architectures.llama.mlx_lm_backend import (
    _first_stop_index,
    _normalize_stops,
    _stop_prefix_length,
)
from agents.models.llama_completion import strings_to_message_dict
from agents.models.tool_calling import (
    ChatMessage,
    ModelEvent,
    ModelRequestConfig,
    ModelTurn,
    ModelUsage,
    ToolDefinition,
)


class MLXVLMBackend:
    max_new_tokens = 1024
    temperature = 1.0
    top_p = 1.0
    frequency_penalty = 0.0
    presence_penalty = 0.0
    stop: str | list[str] | None = None

    def __init__(self, snapshot: Path) -> None:
        if not snapshot.is_dir():
            raise ValueError("An installed MLX vision snapshot is required")
        import mlx.core as mx
        import mlx_vlm

        # A module-global stream created on an earlier worker cannot be reused
        # after the user unloads the model and later switches back.
        generation = importlib.import_module("mlx_vlm.generate")
        generation.generation_stream = mx.new_thread_local_stream(mx.default_device())
        self.model, self.processor = mlx_vlm.load(
            str(snapshot.resolve(strict=True)), local_files_only=True, trust_remote_code=False
        )

    def _stream(self, messages: list[ChatMessage], turn: ModelTurn | None = None) -> Iterator[str]:
        from mlx_vlm import stream_generate

        with ExitStack() as resources:
            dialogue: list[dict[str, Any]] = []
            images = []
            for message in messages:
                content: str | list[dict[str, str]] = message.content or ""
                data_urls = message.images
                if data_urls:
                    parts = []
                    for url in data_urls:
                        header, _, payload = url.partition(",")
                        if message.role != "user" or header not in (
                            "data:image/png;base64",
                            "data:image/jpeg;base64",
                        ):
                            raise ValueError("Expected an inline screenshot from the user")
                        data = BytesIO(base64.b64decode(payload, validate=True))
                        with Image.open(data, formats=("PNG", "JPEG")) as image:
                            rgb = image.convert("RGB")
                            resources.callback(rgb.close)
                            images.append(rgb)
                        parts.append({"type": "image"})
                    parts.append({"type": "text", "text": message.content or ""})
                    content = parts
                dialogue.append({"role": message.role, "content": content})
            prompt = self.processor.tokenizer.apply_chat_template(
                dialogue, tokenize=False, add_generation_prompt=True
            )
            if prompt.count("<|image_pad|>") != len(images):
                raise ValueError("The vision prompt does not match the attached screenshots")
            stream = stream_generate(
                self.model,
                self.processor,
                prompt=prompt,
                image=images or None,
                max_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                skip_special_tokens=True,
            )
            resources.callback(stream.close)
            stops = _normalize_stops(self.stop)
            pending = ""
            last = None
            for chunk in stream:
                last = chunk
                pending += chunk.text
                stop = _first_stop_index(pending, stops)
                if stop is not None:
                    if stop:
                        yield pending[:stop]
                    break
                count = len(pending) - _stop_prefix_length(pending, stops)
                if count:
                    yield pending[:count]
                    pending = pending[count:]
            else:
                if pending:
                    yield pending
            if turn is not None and last is not None:
                turn.usage = ModelUsage.from_provider(
                    {
                        "prompt_tokens": getattr(last, "prompt_tokens", None),
                        "generation_tokens": getattr(last, "generation_tokens", None),
                    }
                )

    def stream_model_turn(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition],
        config: ModelRequestConfig,
    ) -> Iterator[ModelEvent]:
        if tools:
            raise ValueError("This vision runtime does not support tool calls")
        turn = ModelTurn(finish_reason="stop")
        text = []
        with closing(self._stream(messages, turn)) as stream:
            for delta in stream:
                text.append(delta)
                yield ModelEvent.text_delta(delta)
        turn.text = "".join(text)
        yield ModelEvent.turn_complete(turn)

    def complete_messages(
        self,
        messages: list[dict[str, str | None]],
    ) -> list[dict[str, str]]:
        turns = [ChatMessage.from_dict(message) for message in messages]
        user = next((t.content or "" for t in reversed(turns) if t.role == "user"), "")
        return strings_to_message_dict(user, "".join(self._stream(turns)))

    def complete(self, system_prompt: str, user_prompt: str) -> list[dict[str, str]]:
        return self.complete_messages(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )
