"""
Unified runner implementation used by vLLM and Qwen3 runner entry points.

This implementation currently uses HuggingFace Transformers for inference while
keeping the vLLM runner interface stable.
"""

import glob
import json
import logging
import os
import time
from collections.abc import Iterator
from typing import Any

import safetensors.torch
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from agents.architectures.chat_template_tools import (
    build_tool_payload,
    parse_tool_response,
    tokenizer_supports_tools,
)
from agents.model_catalog import infer_model_spec
from agents.models.llama_completion import strings_to_message_dict
from agents.models.tool_calling import (
    ChatMessage,
    GenerationStats,
    ModelEvent,
    ModelRequestConfig,
    ModelTurn,
    ToolDefinition,
)

from .base_runner import BaseRunner, GenerationConfig, RunnerCompletion


logger = logging.getLogger(__name__)

DEFAULT_QWEN3_MODEL_ID = "Qwen/Qwen3-8B"


class VLLMRunner(BaseRunner):
    """Runner for vLLM/Qwen3-style model inference via Transformers."""

    def __init__(self):
        self.model: Any = None
        self.tokenizer: Any = None
        self._pipeline: Any = None
        self.model_id: str | None = None
        self.weights_dir: str | None = None
        self.device: Any = None
        self.supports_native_tool_calling = False

    def load(self, model_id: str, device_config: dict[str, Any] | None = None) -> None:
        """Load a model for inference from local files or HuggingFace Hub."""
        logger.warning(
            "The 'vllm' runner is a Transformers-based shim, not a real vLLM engine "
            "(no paged attention or continuous batching); loading %s via Transformers",
            model_id,
        )
        device_config = device_config or {}
        self.model_id = model_id

        weights_dir = device_config.get(
            "weights_dir", os.path.join("app/model_weights", model_id.replace("/", "_"))
        )
        if not isinstance(weights_dir, str):
            raise TypeError("weights_dir must be a string path")
        self.weights_dir = weights_dir

        if "device" in device_config:
            self.device = torch.device(device_config["device"])
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            logger.info("Using CUDA device")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
            logger.info("Using MPS (Apple Silicon) device")
        else:
            self.device = torch.device("cpu")
            logger.info("Using CPU device")

        config_path = os.path.join(self.weights_dir, "config.json")
        has_config = os.path.exists(config_path)
        safetensors_files = self._find_safetensors_files(self.weights_dir) if has_config else []
        has_hf_index = os.path.exists(
            os.path.join(self.weights_dir, "model.safetensors.index.json")
        ) or os.path.exists(os.path.join(self.weights_dir, "model.safetensors"))
        has_bin = os.path.exists(
            os.path.join(self.weights_dir, "pytorch_model.bin")
        ) or os.path.exists(os.path.join(self.weights_dir, "pytorch_model.bin.index.json"))

        if has_config and (has_hf_index or has_bin):
            logger.info(f"Loading model from HF pretrained directory: {self.weights_dir}")
            self._load_from_local()
        elif has_config and safetensors_files:
            logger.info(
                f"Loading model from safetensors files: {self.weights_dir} "
                f"({len(safetensors_files)} files)"
            )
            self._load_from_safetensors(safetensors_files)
        elif has_config:
            logger.info(f"Loading model from local directory: {self.weights_dir}")
            self._load_from_local()
        else:
            logger.info(f"Loading model from HuggingFace Hub: {self.model_id}")
            self._load_from_hub()

        model_spec = infer_model_spec(model_id)
        self.supports_native_tool_calling = bool(
            model_spec
            and model_spec.supports_function_calling
            and tokenizer_supports_tools(
                self.tokenizer,
                template_options=self._native_template_options(),
            )
        )
        logger.info(f"Runner loaded for model: {model_id}")

    def _native_template_options(self) -> dict[str, Any]:
        model_spec = infer_model_spec(self.model_id or "")
        if model_spec is not None and model_spec.family == "qwen":
            return {"enable_thinking": False}
        return {}

    @staticmethod
    def _find_safetensors_files(directory: str) -> list[str]:
        return sorted(glob.glob(os.path.join(directory, "*.safetensors")))

    def _load_from_local(self) -> None:
        weights_dir = self.weights_dir
        if weights_dir is None:
            raise RuntimeError("Runner weights directory is not configured")
        self.tokenizer = AutoTokenizer.from_pretrained(weights_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            weights_dir,
            torch_dtype=torch.float16,
        )
        self.model = self.model.to(self.device)
        logger.info(f"Model loaded from local weights. Parameters: {self.model.num_parameters()}")

    def _load_from_safetensors(self, safetensors_files: list[str]) -> None:
        weights_dir = self.weights_dir
        if weights_dir is None:
            raise RuntimeError("Runner weights directory is not configured")
        tokenizer_files = [
            os.path.join(weights_dir, f)
            for f in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model")
        ]
        if any(os.path.exists(f) for f in tokenizer_files):
            self.tokenizer = AutoTokenizer.from_pretrained(weights_dir)
        else:
            logger.info("Tokenizer not found locally, loading from hub")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)

        config_path = os.path.join(weights_dir, "config.json")
        with open(config_path) as f:
            config_json = json.load(f)

        torch_dtype_str = str(config_json.get("torch_dtype", "")).lower()
        load_dtype = torch.bfloat16 if "bfloat16" in torch_dtype_str else torch.float16

        config = AutoConfig.from_pretrained(weights_dir)
        self.model = AutoModelForCausalLM.from_config(config)
        self.model = self.model.to(load_dtype)

        state_dict = {}
        for file_path in safetensors_files:
            logger.info(f"Loading safetensors file: {file_path}")
            tensors = safetensors.torch.load_file(file_path, device="cpu")
            state_dict.update(tensors)

        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if missing:
            logger.warning(f"Missing keys when loading safetensors: {len(missing)} keys")
        if unexpected:
            logger.warning(f"Unexpected keys when loading safetensors: {len(unexpected)} keys")

        self.model = self.model.to(self.device)
        logger.info(f"Model loaded from safetensors. Parameters: {self.model.num_parameters()}")

    def _load_from_hub(self) -> None:
        model_id = self.model_id
        if model_id is None:
            raise RuntimeError("Runner model ID is not configured")
        from app.services.provider_credentials import ProviderCredentialService

        token = ProviderCredentialService.resolve_hugging_face_token()
        auth_kwargs: dict[str, Any] = {"token": token} if token else {}

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, **auth_kwargs)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            **auth_kwargs,
        )
        self.model = self.model.to(self.device)
        logger.info(f"Model loaded from HuggingFace hub. Parameters: {self.model.num_parameters()}")

    def generate(self, prompt: str, generation_config: GenerationConfig) -> list[dict[str, str]]:
        if not self.model or not self.tokenizer:
            raise RuntimeError("Model not loaded. Call load() first.")

        return self.complete("", prompt, generation_config)

    def complete(
        self, system_prompt: str, user_prompt: str, generation_config: GenerationConfig
    ) -> list[dict[str, str]]:
        return self._complete_with_stats(
            system_prompt,
            user_prompt,
            generation_config,
        ).messages

    def complete_messages_with_stats(
        self,
        messages: list[dict[str, str | None]],
        generation_config: GenerationConfig,
    ) -> RunnerCompletion:
        system_prompt = "\n\n".join(
            message.get("content") or "" for message in messages if message.get("role") == "system"
        )
        conversation = []
        for message in messages:
            role = message.get("role")
            if role == "system":
                continue
            label = "Assistant" if role == "assistant" else "User"
            if role == "tool":
                label = "Tool"
            conversation.append(f"{label}: {message.get('content') or ''}")
        return self._complete_with_stats(
            system_prompt,
            "\n".join(conversation),
            generation_config,
        )

    def _complete_with_stats(
        self,
        system_prompt: str,
        user_prompt: str,
        generation_config: GenerationConfig,
    ) -> RunnerCompletion:
        if not self.model or not self.tokenizer:
            raise RuntimeError("Model not loaded. Call load() first.")

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        if hasattr(self.tokenizer, "apply_chat_template"):
            prompt_text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt_text = ""
            if system_prompt:
                prompt_text += f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            prompt_text += f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            prompt_text += "<|im_start|>assistant\n"

        logger.info(
            f"Generating with temperature={generation_config.temperature}, "
            f"top_p={generation_config.top_p}, max_tokens={generation_config.max_tokens}"
        )

        if self._pipeline is None:
            self._pipeline = transformers.pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device=self.device,
            )

        prompt_tokens = self._count_tokens(prompt_text)
        self._synchronize_device()
        generation_started = time.perf_counter()
        outputs = self._pipeline(
            prompt_text,
            max_new_tokens=generation_config.max_tokens,
            do_sample=generation_config.temperature > 0,
            temperature=generation_config.temperature
            if generation_config.temperature > 0
            else None,
            top_p=generation_config.top_p,
        )
        self._synchronize_device()
        total_seconds = time.perf_counter() - generation_started

        output_text = outputs[0]["generated_text"]
        response_text = (
            output_text[len(prompt_text) :] if output_text.startswith(prompt_text) else output_text
        )

        for marker in ["<|im_end|>", "<|im_start|>", "<|endoftext|>"]:
            idx = response_text.find(marker)
            if idx != -1:
                response_text = response_text[:idx]

        response_text = response_text.strip()
        completion_tokens = self._count_tokens(response_text)

        logger.info("Completion successful")
        logger.info(f"Output: {response_text}")

        return RunnerCompletion(
            strings_to_message_dict(user_prompt, response_text),
            GenerationStats(
                backend="transformers-pipeline",
                model_id=self.model_id,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_seconds=total_seconds,
                completion_tps=(
                    completion_tokens / total_seconds
                    if completion_tokens > 0 and total_seconds > 0
                    else None
                ),
            ),
        )

    def _count_tokens(self, text: str) -> int:
        encode = getattr(self.tokenizer, "encode", None)
        if not callable(encode):
            return 0
        try:
            return len(encode(text, add_special_tokens=False))
        except TypeError:
            return len(encode(text))

    def _synchronize_device(self) -> None:
        device_type = getattr(self.device, "type", str(self.device))
        if device_type == "cuda":
            torch.cuda.synchronize(self.device)
        elif device_type == "mps" and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()

    def stream_model_turn(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition],
        config: ModelRequestConfig,
    ) -> Iterator[ModelEvent]:
        """Run a native tool turn through the legacy Transformers shim."""

        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        if not tools:
            result = self.complete_messages_with_stats(
                [{"role": message.role, "content": message.content} for message in messages],
                GenerationConfig(
                    max_tokens=config.max_tokens,
                    temperature=config.temperature,
                    top_p=config.top_p,
                    frequency_penalty=config.frequency_penalty,
                    presence_penalty=config.presence_penalty,
                    stop=config.stop,
                ),
            )
            text = next(
                (
                    str(message.get("content") or "")
                    for message in reversed(result.messages)
                    if message.get("role") == "assistant"
                ),
                "",
            )
            if text:
                yield ModelEvent.text_delta(text)
            yield ModelEvent.turn_complete(
                ModelTurn(
                    text=text,
                    finish_reason="stop",
                    generation_stats=result.generation_stats,
                )
            )
            return
        if tools and not self.supports_native_tool_calling:
            raise ValueError(f"Model {self.model_id} does not support native tool calling")
        payload = build_tool_payload(messages, tools)
        template_options = self._native_template_options()
        template_options.update(
            {
                "tokenize": False,
                "add_generation_prompt": True,
            }
        )
        if payload.tools:
            template_options["tools"] = payload.tools
        prompt_text = self.tokenizer.apply_chat_template(
            payload.messages,
            **template_options,
        )
        if self._pipeline is None:
            self._pipeline = transformers.pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device=self.device,
            )
        prompt_tokens = self._count_tokens(prompt_text)
        self._synchronize_device()
        generation_started = time.perf_counter()
        outputs = self._pipeline(
            prompt_text,
            max_new_tokens=config.max_tokens,
            do_sample=config.temperature > 0,
            temperature=config.temperature if config.temperature > 0 else None,
            top_p=config.top_p,
        )
        self._synchronize_device()
        total_seconds = time.perf_counter() - generation_started
        output_text = outputs[0]["generated_text"]
        response = (
            output_text[len(prompt_text) :] if output_text.startswith(prompt_text) else output_text
        )
        for marker in ["<|im_end|>", "<|im_start|>", "<|endoftext|>"]:
            marker_index = response.find(marker)
            if marker_index >= 0:
                response = response[:marker_index]
        stop_positions = [
            position
            for stop_sequence in config.stop or []
            if stop_sequence
            if (position := response.find(stop_sequence)) >= 0
        ]
        if stop_positions:
            response = response[: min(stop_positions)]
        completion_tokens = self._count_tokens(response)
        turn = parse_tool_response(
            response,
            provider_to_internal=payload.provider_to_internal,
            tools=payload.tools,
        )
        turn.generation_stats = GenerationStats(
            backend="transformers-pipeline",
            model_id=self.model_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_seconds=total_seconds,
            completion_tps=(
                completion_tokens / total_seconds
                if completion_tokens > 0 and total_seconds > 0
                else None
            ),
        )
        if turn.text:
            yield ModelEvent.text_delta(turn.text)
        yield ModelEvent.turn_complete(turn)

    def cleanup(self) -> None:
        if self._pipeline:
            del self._pipeline
            self._pipeline = None
        if self.model:
            del self.model
            self.model = None
        if self.tokenizer:
            del self.tokenizer
            self.tokenizer = None
        self.supports_native_tool_calling = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Runner cleaned up")
