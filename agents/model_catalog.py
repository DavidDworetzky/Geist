"""Capability and provider metadata for supported model families.

Adding a standard causal language model should normally require only a
``ModelSpec`` entry here.  Runner selection consumes backend metadata instead
of growing model-name conditionals throughout the application.
"""

from __future__ import annotations

import os
import platform
import re
from dataclasses import dataclass


MLX_DEFAULT_LOCAL_MODEL = "Qwen/Qwen3.8-27B"
GGUF_DEFAULT_LOCAL_MODEL = "Qwen/Qwen3-4B"


def default_local_model_id() -> str:
    """Keep the existing MLX default on Apple silicon; use curated GGUF elsewhere."""

    if platform.system().lower() == "darwin" and platform.machine().lower() in {
        "arm64",
        "aarch64",
    }:
        return MLX_DEFAULT_LOCAL_MODEL
    return GGUF_DEFAULT_LOCAL_MODEL


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    name: str
    base_url: str
    api_key_env: str
    openai_compatible: bool = True
    base_url_env: str | None = None


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    family: str
    provider: str = "offline"
    backend: str = "transformers"
    context_window: int | None = None
    max_output_tokens: int | None = None
    supports_vision: bool = False
    supports_function_calling: bool = False
    supports_reasoning: bool = False
    supports_streaming: bool = False
    recommended: bool = False
    gated: bool = False
    requires_remote_code: bool = False
    min_transformers_version: str | None = None
    parameter_count: str | None = None
    activated_parameters: str | None = None
    optional_dependencies: tuple[str, ...] = ()
    unsupported_parameters: tuple[str, ...] = ()
    mandatory_reasoning_effort: str | None = None
    local: bool = True
    performance_note: str | None = None
    aliases: tuple[str, ...] = ()


PROVIDERS: dict[str, ProviderSpec] = {
    "openai": ProviderSpec("openai", "OpenAI", "https://api.openai.com/v1", "OPENAI_API_KEY"),
    "anthropic": ProviderSpec(
        "anthropic",
        "Anthropic",
        "https://api.anthropic.com/v1/messages",
        "ANTHROPIC_API_KEY",
        openai_compatible=False,
    ),
    "google": ProviderSpec(
        "google",
        "Google Gemini",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "GEMINI_API_KEY",
    ),
    "groq": ProviderSpec("groq", "Groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "xai": ProviderSpec("xai", "xAI", "https://api.x.ai/v1", "GROK_API_KEY"),
    "moonshot": ProviderSpec(
        "moonshot", "Moonshot AI", "https://api.moonshot.ai/v1", "MOONSHOT_API_KEY"
    ),
    "zai": ProviderSpec("zai", "Z.AI", "https://api.z.ai/api/paas/v4", "ZAI_API_KEY"),
    "deepseek": ProviderSpec(
        "deepseek", "DeepSeek", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"
    ),
    "openrouter": ProviderSpec(
        "openrouter", "OpenRouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"
    ),
    "meta": ProviderSpec("meta", "Meta Model API", "https://api.meta.ai/v1", "MODEL_API_KEY"),
    "self-hosted": ProviderSpec(
        "self-hosted",
        "Self-hosted OpenAI-compatible",
        "",
        "API_KEY",
        base_url_env="OPENAI_COMPATIBLE_BASE_URL",
    ),
}


MODEL_SPECS: tuple[ModelSpec, ...] = (
    # Existing families and practical local reference checkpoints.
    ModelSpec(
        "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "Meta Llama 3.1 8B Instruct (Local)",
        "llama",
        backend="mlx_llama",
        context_window=131072,
        max_output_tokens=8192,
        recommended=True,
        gated=True,
        parameter_count="8B",
        performance_note="Optimized MLX path on Apple Silicon; use an explicit transformers override for HF-native loading.",
    ),
    ModelSpec(
        "Qwen/Qwen2.5-3B-Instruct",
        "Qwen 2.5 3B Instruct (Local)",
        "qwen",
        context_window=32768,
        max_output_tokens=8192,
        supports_function_calling=True,
        recommended=True,
        parameter_count="3B",
        performance_note="Good laptop baseline; use 4-bit weights when available.",
    ),
    ModelSpec(
        "Qwen/Qwen3-4B",
        "Qwen 3 4B (Local)",
        "qwen",
        context_window=32768,
        max_output_tokens=8192,
        supports_function_calling=True,
        supports_reasoning=True,
        recommended=True,
        min_transformers_version="4.51.0",
        parameter_count="4B",
        performance_note="Use non-thinking mode for lower latency when reasoning is unnecessary.",
    ),
    ModelSpec(
        "mlabonne/Qwen3-4B-abliterated",
        "Qwen 3 4B Abliterated (Local)",
        "qwen",
        context_window=40960,
        max_output_tokens=8192,
        supports_function_calling=True,
        supports_reasoning=True,
        min_transformers_version="4.51.0",
        parameter_count="4B",
        performance_note=(
            "Abliterated Qwen 3 4B with refusal directions removed (Apache-2.0). "
            "Curated Q4_K_M GGUF via llama.cpp; use non-thinking mode for lower "
            "latency when reasoning is unnecessary."
        ),
    ),
    ModelSpec(
        "Qwen/Qwen3-8B",
        "Qwen 3 8B (Local)",
        "qwen",
        context_window=32768,
        max_output_tokens=8192,
        supports_function_calling=True,
        supports_reasoning=True,
        min_transformers_version="4.51.0",
        parameter_count="8B",
        performance_note="Use 4-bit weights and non-thinking mode for lower local latency.",
    ),
    ModelSpec(
        "huihui-ai/Huihui-Qwen3-8B-abliterated-v2",
        "Qwen 3 8B Abliterated v2 (Local)",
        "qwen",
        context_window=40960,
        max_output_tokens=8192,
        supports_function_calling=True,
        supports_reasoning=True,
        min_transformers_version="4.51.0",
        parameter_count="8B",
        performance_note=(
            "Abliterated Qwen 3 8B with refusal directions removed (Apache-2.0). "
            "Use 4-bit MLX MXFP4 or Q4_K_M GGUF weights and non-thinking mode for lower local latency."
        ),
    ),
    ModelSpec(
        "Qwen/Qwen3.8-27B",
        "Qwen 3.8 27B (Local, MLX 4-bit)",
        "qwen",
        backend="mlx_llama",
        context_window=262144,
        max_output_tokens=131072,
        supports_function_calling=True,
        supports_reasoning=True,
        min_transformers_version="5.8.0",
        parameter_count="27B",
        performance_note=(
            "Text-only local inference on Apple Silicon using the curated "
            "mlx-community/Qwen3.8-27B-4bit snapshot; configured output "
            "ceiling of 131,072 tokens (full-length runs not yet qualified)."
        ),
    ),
    ModelSpec(
        "huihui-ai/Huihui-Qwen3.8-27B-abliterated",
        "Qwen 3.8 27B Abliterated (Local, MLX 4-bit)",
        "qwen",
        backend="mlx_llama",
        context_window=262144,
        max_output_tokens=131072,
        supports_function_calling=True,
        supports_reasoning=True,
        min_transformers_version="5.8.0",
        parameter_count="27B",
        performance_note=(
            "Abliterated Qwen 3.8 27B with refusal directions removed (Apache-2.0). "
            "Text-only local inference on Apple Silicon using the curated 4-bit MLX "
            "snapshot, or Q4_K_M GGUF via llama.cpp."
        ),
    ),
    ModelSpec(
        "thinkingmachines/Inkling-2-Mini",
        "Inkling 2 Mini (Local, MLX)",
        "inkling",
        backend="mlx_llama",
        context_window=1048576,
        max_output_tokens=16384,
        supports_function_calling=True,
        supports_reasoning=True,
        recommended=True,
        parameter_count="26.4B",
        activated_parameters="3.4B",
        performance_note=(
            "Looped 24-layer (48-visit) MoE for Apple Silicon (32 GB+ unified memory). "
            "Runs the official NVFP4/MXFP8 checkpoint or mlx-community/Inkling-2-Mini-4bit "
            "through Geist's in-repo MLX implementation."
        ),
    ),
    ModelSpec(
        "OpenUncensored/Inkling-2-Mini-Uncensored",
        "Inkling 2 Mini Uncensored (Local, MLX)",
        "inkling",
        backend="mlx_llama",
        context_window=1048576,
        max_output_tokens=16384,
        supports_function_calling=True,
        supports_reasoning=True,
        parameter_count="26.4B",
        activated_parameters="3.4B",
        performance_note=(
            "Abliterated Inkling 2 Mini with refusal directions removed (Apache-2.0). "
            "Looped 24-layer (48-visit) MoE for Apple Silicon (32 GB+ unified memory) "
            "through Geist's in-repo MLX implementation."
        ),
    ),
    ModelSpec(
        "meta-models/Muse-Glimmer-1.5-30B",
        "Muse Glimmer 1.5 30B (Local, MLX/GGUF)",
        "muse",
        backend="mlx_llama",
        context_window=1048576,
        supports_function_calling=True,
        supports_reasoning=True,
        min_transformers_version="5.15.0",
        parameter_count="30B",
        performance_note=(
            "Apache-2.0 ungated Meta dense 30B agentic model (~29.6B total, 1M context). "
            "Text-only local inference on Apple Silicon (32 GB+ unified memory) via Geist's "
            "in-repo MLX muse_glimmer architecture (4-bit MLX, ~19.5 GB) or on Linux/Windows "
            "via llama.cpp using Meta's QAD INT4 Q4_K GGUF (~15.7 GB)."
        ),
    ),
    ModelSpec(
        "meta-models/Muse-Glimmer-30B",
        "Muse Glimmer 30B (Local, MLX/GGUF)",
        "muse",
        backend="mlx_llama",
        context_window=131072,
        supports_function_calling=True,
        supports_reasoning=True,
        min_transformers_version="5.15.0",
        parameter_count="30B",
        performance_note=(
            "Apache-2.0 ungated Meta dense 30B agentic model (1.0 release, 131K context). "
            "Text-only local inference on Apple Silicon (32 GB+ unified memory) via Geist's "
            "in-repo MLX muse_glimmer architecture (4-bit MLX, ~19.4 GB) or on Linux/Windows "
            "via llama.cpp using Meta's KQuant-17GB Q4_K_M GGUF (~16.8 GB)."
        ),
    ),
    ModelSpec(
        "Qwen/Qwen3-1.7B",
        "Qwen 3 1.7B (Local)",
        "qwen",
        context_window=32768,
        max_output_tokens=8192,
        supports_reasoning=True,
        min_transformers_version="4.51.0",
        parameter_count="1.7B",
        performance_note="Small laptop-friendly reference model.",
    ),
    ModelSpec(
        "mistralai/Mistral-7B-Instruct-v0.3",
        "Mistral 7B Instruct v0.3 (Local)",
        "mistral",
        context_window=32768,
        max_output_tokens=8192,
        supports_function_calling=True,
        recommended=True,
        parameter_count="7B",
        performance_note="Quantized MLX/GGUF weights are recommended on laptops.",
    ),
    ModelSpec(
        "microsoft/Phi-4-mini-instruct",
        "Phi 4 Mini Instruct (Local)",
        "phi",
        context_window=131072,
        max_output_tokens=8192,
        supports_function_calling=True,
        recommended=True,
        min_transformers_version="4.49.0",
        parameter_count="3.8B",
        performance_note="Strong small-model option; ONNX/INT4 variants improve CPU latency.",
    ),
    ModelSpec(
        "HuggingFaceTB/SmolLM3-3B",
        "SmolLM3 3B (Local)",
        "smollm",
        context_window=131072,
        max_output_tokens=8192,
        supports_function_calling=True,
        supports_reasoning=True,
        recommended=True,
        min_transformers_version="4.53.0",
        parameter_count="3B",
        performance_note="Lightweight reference model suitable for local smoke tests.",
    ),
    ModelSpec(
        "google/gemma-3-1b-it",
        "Gemma 3 1B IT (Local)",
        "gemma",
        context_window=32768,
        max_output_tokens=8192,
        recommended=True,
        gated=True,
        min_transformers_version="4.50.0",
        parameter_count="1B",
        performance_note="Very small footprint; Hugging Face license acceptance is required.",
    ),
    ModelSpec(
        "ibm-granite/granite-3.3-8b-instruct",
        "Granite 3.3 8B Instruct (Local)",
        "granite",
        context_window=131072,
        max_output_tokens=8192,
        supports_function_calling=True,
        supports_reasoning=True,
        parameter_count="8B",
        performance_note="Prefer quantized weights or a local OpenAI-compatible server.",
    ),
    ModelSpec(
        "allenai/Olmo-3-7B-Instruct",
        "OLMo 3 7B Instruct (Local)",
        "olmo",
        context_window=65536,
        max_output_tokens=32768,
        supports_function_calling=True,
        supports_reasoning=True,
        min_transformers_version="4.57.0",
        parameter_count="7B",
        performance_note="Prefer quantized weights for laptop deployment.",
    ),
    ModelSpec(
        "zai-org/glm-4-9b-chat-hf",
        "GLM 4 9B Chat HF (Local)",
        "glm",
        context_window=131072,
        max_output_tokens=8192,
        supports_function_calling=True,
        min_transformers_version="4.46.0",
        parameter_count="9B",
        performance_note="Transformers-native GLM baseline; prefer 4-bit weights on laptops.",
    ),
    ModelSpec(
        "openai/gpt-oss-20b",
        "gpt-oss 20B (Local/Server)",
        "gpt-oss",
        context_window=131072,
        max_output_tokens=32768,
        supports_function_calling=True,
        supports_reasoning=True,
        min_transformers_version="4.55.0",
        parameter_count="21B",
        activated_parameters="3.6B",
        optional_dependencies=("kernels",),
        performance_note="Native MXFP4 fits near 16 GB; preserve the tokenizer Harmony template.",
    ),
    ModelSpec(
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "DeepSeek R1 Distill Qwen 7B (Local)",
        "deepseek-distill",
        context_window=131072,
        max_output_tokens=32768,
        supports_reasoning=True,
        parameter_count="7B",
        performance_note="Uses the underlying Qwen architecture and generic runner.",
    ),
    ModelSpec(
        "ggml-org/Qwen4-35B-A3B-GGUF",
        "Qwen4 35B A3B (Local, GGUF)",
        "qwen",
        backend="llama_server",
        context_window=1_048_576,
        supports_reasoning=True,
        supports_streaming=True,
        parameter_count="35B",
        activated_parameters="3B",
        performance_note=(
            "Text-only Q4_K_M download (~32.9 GB). Requires llama.cpp b13368 or newer "
            "on Windows or Linux x64. Context capacity depends on available memory."
        ),
    ),
    ModelSpec(
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "DeepSeek V4.1 Flash 1214 (Local, GGUF)",
        "deepseek",
        backend="llama_server",
        context_window=1048576,
        max_output_tokens=393216,
        supports_function_calling=True,
        supports_reasoning=True,
        parameter_count="748B",
        activated_parameters="16B",
        performance_note=(
            "MIT-licensed DeepSeek V4.1 Flash 1214 MoE + Engram checkpoint "
            "(~748B total, 8B prefill / 16B decode active). Runs text-only locally "
            "on Linux/Windows x64 via llama.cpp (b11870+, bundled b13368) using "
            "the curated 6-shard ggml-org Q2_K GGUF (~334.8 GB; workstation-class "
            "RAM/NVMe required). Published 1214 MLX quantizations use the oMLX "
            "layout with Engram offload and are not supported by stock mlx-lm 0.32.2."
        ),
    ),
    ModelSpec(
        "x-ai/grok-4.6",
        "Grok 4.6",
        "grok",
        provider="openrouter",
        backend="openai_compatible",
        context_window=500000,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=True,
        unsupported_parameters=("frequency_penalty", "presence_penalty", "stop"),
        mandatory_reasoning_effort="high",
        local=False,
        performance_note=(
            "Hosted through OpenRouter; mandatory reasoning defaults to high. "
            "Enable OpenRouter ZDR routing before sending confidential workloads."
        ),
    ),
    ModelSpec(
        "x-ai/grok-4.7",
        "Grok 4.7",
        "grok",
        provider="openrouter",
        backend="openai_compatible",
        context_window=500000,
        max_output_tokens=450000,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=True,
        unsupported_parameters=("n", "frequency_penalty", "presence_penalty", "stop"),
        mandatory_reasoning_effort="high",
        local=False,
        performance_note=(
            "Hosted through OpenRouter with mandatory reasoning and native tools. "
            "Enforce OpenRouter ZDR routing before sending confidential workloads."
        ),
    ),
    ModelSpec(
        "anthropic/claude-opus-5.5",
        "Claude Opus 5.5",
        "claude",
        provider="openrouter",
        backend="openai_compatible",
        context_window=1000000,
        max_output_tokens=128000,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=True,
        unsupported_parameters=(
            "n",
            "temperature",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
        ),
        mandatory_reasoning_effort="high",
        local=False,
        performance_note=(
            "Hosted through OpenRouter with mandatory reasoning and native tools. "
            "Enforce OpenRouter ZDR routing before sending confidential workloads."
        ),
    ),
    ModelSpec(
        "anthropic/claude-sonnet-5.5",
        "Claude Sonnet 5.5",
        "claude",
        provider="openrouter",
        backend="openai_compatible",
        context_window=1000000,
        max_output_tokens=128000,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=True,
        unsupported_parameters=(
            "n",
            "temperature",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
        ),
        mandatory_reasoning_effort="high",
        local=False,
        performance_note=(
            "Hosted through OpenRouter with mandatory reasoning and native tools. "
            "Enforce OpenRouter ZDR routing before sending confidential workloads."
        ),
    ),
    ModelSpec(
        "anthropic/claude-haiku-5.5",
        "Claude Haiku 5.5",
        "claude",
        provider="openrouter",
        backend="openai_compatible",
        context_window=1000000,
        max_output_tokens=128000,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=True,
        unsupported_parameters=(
            "n",
            "temperature",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
        ),
        local=False,
        performance_note=(
            "Low-cost, high-throughput Claude route with optional adaptive reasoning "
            "and native tools. Enforce OpenRouter ZDR routing before sending "
            "confidential workloads."
        ),
    ),
    ModelSpec(
        "openai/gpt-6.3-astra",
        "GPT-6.3 Astra",
        "gpt",
        provider="openrouter",
        backend="openai_compatible",
        context_window=1050000,
        max_output_tokens=128000,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=True,
        unsupported_parameters=(
            "n",
            "temperature",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "stop",
        ),
        mandatory_reasoning_effort="medium",
        aliases=("openai/gpt-6.3-astra-20261211",),
        local=False,
        performance_note=(
            "Frontier OpenRouter route with mandatory reasoning, native tools, and "
            "structured output. OpenAI routes retain prompts; enforce OpenRouter ZDR "
            "to select the Amazon Bedrock route before sending confidential workloads."
        ),
    ),
    ModelSpec(
        "openai/gpt-6.1-terra",
        "GPT-6.1 Terra",
        "gpt",
        provider="openrouter",
        backend="openai_compatible",
        context_window=1050000,
        max_output_tokens=128000,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        unsupported_parameters=(
            "n",
            "temperature",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "stop",
        ),
        aliases=("openai/gpt-6.1-terra-20261026",),
        local=False,
        performance_note=(
            "Fast million-token OpenRouter route with optional reasoning, native tools, "
            "and structured output. OpenAI retains prompts, while Azure provides a "
            "zero-retention route; enforce OpenRouter ZDR before confidential workloads."
        ),
    ),
    ModelSpec(
        "particle-ai/particle-1",
        "Particle-1",
        "particle",
        provider="openrouter",
        backend="openai_compatible",
        context_window=1048576,
        max_output_tokens=131072,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        unsupported_parameters=("n",),
        aliases=("particle-ai/particle-1-20261027",),
        local=False,
        performance_note=(
            "Low-cost coding and data-analysis specialization with optional reasoning, "
            "native tools, and best-effort schema-guided output. The current single "
            "Particle route is ZDR-listed; enforce OpenRouter ZDR and re-check endpoint "
            "policy before confidential workloads."
        ),
    ),
    ModelSpec(
        "minimax/minimax-m4",
        "MiniMax M4",
        "minimax",
        provider="openrouter",
        backend="openai_compatible",
        context_window=1000000,
        max_output_tokens=524288,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=True,
        parameter_count="2.74T",
        activated_parameters="66B",
        unsupported_parameters=("n", "frequency_penalty", "presence_penalty", "stop"),
        aliases=("minimax/minimax-m4-20261203",),
        local=False,
        performance_note=(
            "Open-weight MiniMax flagship MoE (2.74T total, 66B active) on OpenRouter "
            "with optional reasoning and native tools. Currently served by a single "
            "non-ZDR MiniMax endpoint; do not use for confidential workloads."
        ),
    ),
    # Heavyweight models are deliberately server-backed.
    ModelSpec(
        "zai-org/GLM-4.7-Flash",
        "GLM 4.7 Flash (Self-hosted)",
        "glm",
        provider="self-hosted",
        backend="openai_compatible",
        context_window=131072,
        max_output_tokens=131072,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        parameter_count="31B",
        activated_parameters="3B",
        local=False,
        performance_note="Serve with vLLM/SGLang; sparse compute does not remove the 31B weight-residency cost.",
    ),
    ModelSpec(
        "meta-llama/Llama-3.3-70B-Instruct",
        "Llama 3.3 70B (Self-hosted)",
        "llama",
        provider="self-hosted",
        backend="openai_compatible",
        context_window=131072,
        max_output_tokens=32768,
        supports_function_calling=True,
        supports_streaming=True,
        parameter_count="70B",
        local=False,
        performance_note="Use a quantized runtime or a multi-GPU OpenAI-compatible server.",
    ),
    ModelSpec(
        "Qwen/Qwen2.5-72B-Instruct",
        "Qwen 2.5 72B (Self-hosted)",
        "qwen",
        provider="self-hosted",
        backend="openai_compatible",
        context_window=131072,
        max_output_tokens=32768,
        supports_function_calling=True,
        supports_streaming=True,
        parameter_count="72B",
        local=False,
        performance_note="Use a quantized runtime or a multi-GPU OpenAI-compatible server.",
    ),
    ModelSpec(
        "mistralai/Mixtral-8x7B-Instruct-v0.1",
        "Mixtral 8x7B (Self-hosted)",
        "mistral",
        provider="self-hosted",
        backend="openai_compatible",
        context_window=32768,
        max_output_tokens=8192,
        supports_function_calling=True,
        supports_streaming=True,
        parameter_count="46.7B",
        activated_parameters="12.9B",
        local=False,
        performance_note="MoE compute is sparse, but all expert weights still require residency.",
    ),
    ModelSpec(
        "openai/gpt-oss-120b",
        "gpt-oss 120B (Self-hosted)",
        "gpt-oss",
        provider="self-hosted",
        backend="openai_compatible",
        context_window=131072,
        max_output_tokens=32768,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        min_transformers_version="4.55.0",
        parameter_count="117B",
        activated_parameters="5.1B",
        local=False,
        performance_note="MXFP4 still targets roughly 80 GB of accelerator memory.",
    ),
    ModelSpec(
        "gemini-3.8-flash",
        "Gemini 3.8 Flash",
        "gemini",
        provider="google",
        backend="openai_compatible",
        context_window=1048576,
        max_output_tokens=65536,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=True,
        local=False,
        unsupported_parameters=("n", "temperature", "top_p"),
        performance_note=(
            "Google's stable Gemini 3.8 Flash model via the beta OpenAI-compatible "
            "endpoint. Unpaid-tier data may be used for product improvement and human "
            "review; use paid services for confidential workloads. Geist follows "
            "Google's migration checklist by omitting n, temperature, and top_p."
        ),
        aliases=(
            "models/gemini-3.8-flash",
            "google/gemini-3.8-flash",
            "gemini-3.8-flash-latest",
            "models/gemini-3.8-flash-latest",
            "google/gemini-3.8-flash-latest",
            "gemini-3.8-flash-preview",
            "models/gemini-3.8-flash-preview",
            "google/gemini-3.8-flash-preview",
        ),
    ),
    ModelSpec(
        "kimi-k2.5",
        "Kimi K2.5",
        "kimi",
        provider="moonshot",
        backend="openai_compatible",
        context_window=262144,
        max_output_tokens=65536,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=True,
        requires_remote_code=True,
        min_transformers_version="4.57.1",
        parameter_count="1T",
        activated_parameters="32B",
        local=False,
        performance_note="Server-only baseline; the official repository is hundreds of GB.",
    ),
    ModelSpec(
        "glm-5.2",
        "GLM 5.2",
        "glm",
        provider="zai",
        backend="openai_compatible",
        context_window=1000000,
        max_output_tokens=131072,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=True,
        parameter_count="753B",
        local=False,
        performance_note="Use Z.AI or a multi-GPU OpenAI-compatible deployment.",
    ),
    ModelSpec(
        "glm-4.7-flash",
        "GLM 4.7 Flash (Hosted)",
        "glm",
        provider="zai",
        backend="openai_compatible",
        context_window=131072,
        max_output_tokens=131072,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        local=False,
        parameter_count="31B",
        activated_parameters="3B",
        performance_note="Hosted alternative to running the 31B Flash checkpoint on your own server.",
    ),
    ModelSpec(
        "fireworks/ember-1",
        "Fireworks Ember-1",
        "ember",
        provider="openrouter",
        backend="openai_compatible",
        context_window=1048576,
        max_output_tokens=943718,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=True,
        unsupported_parameters=("n",),
        local=False,
        performance_note=(
            "Fireworks-hosted Kimi K3 specialization with optional reasoning, native "
            "tools, and shorter reasoning traces. The current Fireworks route is zero "
            "retention; re-check endpoint policy before confidential workloads."
        ),
    ),
    ModelSpec(
        "inception/mercury-3",
        "Inception Mercury 3",
        "mercury",
        provider="openrouter",
        backend="openai_compatible",
        context_window=1000000,
        max_output_tokens=131072,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=False,
        unsupported_parameters=("n", "top_p", "frequency_penalty", "presence_penalty"),
        local=False,
        performance_note=(
            "Low-latency diffusion model for short, tool-using agent steps with optional "
            "reasoning and structured output. The current Inception route is zero "
            "retention; enforce OpenRouter ZDR and retain retry/fallback handling."
        ),
    ),
    ModelSpec(
        "inclusionai/ling-3.1-flash",
        "Ling 3.1 Flash",
        "ling",
        provider="openrouter",
        backend="openai_compatible",
        context_window=262144,
        max_output_tokens=32768,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=False,
        parameter_count="560B",
        activated_parameters="25B",
        unsupported_parameters=("n",),
        local=False,
        performance_note=(
            "Stable text-only OpenRouter route with optional reasoning and native tools. "
            "The current single-provider Novita route is free and zero retention; "
            "re-check pricing, availability, and endpoint policy before production use."
        ),
    ),
    ModelSpec(
        "qwen/qwen3.8-max",
        "Qwen 3.8 Max",
        "qwen",
        provider="openrouter",
        backend="openai_compatible",
        context_window=1000000,
        max_output_tokens=131072,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=True,
        parameter_count="2.4T",
        activated_parameters="95B",
        local=False,
        performance_note="Hosted-only flagship MoE; OpenRouter proxies Alibaba's endpoint until open weights ship.",
    ),
    ModelSpec(
        "qwen/qwen3.8-flash",
        "Qwen 3.8 Flash",
        "qwen",
        provider="openrouter",
        backend="openai_compatible",
        context_window=1000000,
        max_output_tokens=131072,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=True,
        unsupported_parameters=("n",),
        local=False,
        performance_note=(
            "Low-cost Alibaba route with optional reasoning and structured outputs. "
            "The current endpoint is not OpenRouter ZDR; do not use it for "
            "confidential workloads."
        ),
    ),
    ModelSpec(
        "ibm-granite/granite-4.2-8b",
        "IBM Granite 4.2 8B",
        "granite",
        provider="openrouter",
        backend="openai_compatible",
        context_window=131072,
        max_output_tokens=117964,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=True,
        parameter_count="8B",
        unsupported_parameters=("n",),
        local=False,
        performance_note=(
            "Low-cost IBM reasoning model with native tools and structured outputs. "
            "The current OpenRouter service has one CoreWeave BF16 endpoint; enforce "
            "ZDR routing and monitor route availability."
        ),
    ),
    ModelSpec(
        "deepseek/deepseek-v4.1-flash-1017",
        "DeepSeek V4.1 Flash 1017",
        "deepseek",
        provider="openrouter",
        backend="openai_compatible",
        context_window=1048576,
        max_output_tokens=393216,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=True,
        unsupported_parameters=("n",),
        local=False,
        performance_note=(
            "October 2026 stable snapshot with optional reasoning, native tools, "
            "and stronger coding/agent results. Default routing can use DeepSeek's "
            "retaining/training endpoint; enforce OpenRouter ZDR for confidential "
            "workloads."
        ),
        aliases=("deepseek/deepseek-v4.1-flash",),
    ),
    ModelSpec(
        "deepseek/deepseek-v4-pro-0813",
        "DeepSeek V4 Pro 0813",
        "deepseek",
        provider="openrouter",
        backend="openai_compatible",
        context_window=1048576,
        max_output_tokens=393216,
        supports_vision=False,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=True,
        unsupported_parameters=("n",),
        aliases=("deepseek/deepseek-v4-pro-20260813",),
        local=False,
        performance_note=(
            "GA DeepSeek V4 Pro MoE route on OpenRouter with optional reasoning, "
            "native tools, and structured outputs. Default routing can hit "
            "DeepSeek's retaining endpoint; enforce OpenRouter ZDR before "
            "confidential workloads."
        ),
    ),
    ModelSpec(
        "tencent/hy4",
        "Tencent Hy4",
        "hy",
        provider="openrouter",
        backend="openai_compatible",
        context_window=1048576,
        max_output_tokens=65536,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=True,
        unsupported_parameters=("n", "top_p", "frequency_penalty", "presence_penalty"),
        aliases=("tencent/hy4-20261104",),
        local=False,
        performance_note=(
            "Stable single-provider Tencent route on OpenRouter with vision, optional "
            "reasoning, native tools, and structured outputs. Enforce OpenRouter ZDR "
            "routing before confidential workloads; EU in-region routing is unavailable."
        ),
    ),
    ModelSpec(
        "tencent/hy4-preview",
        "Tencent Hy4 Preview",
        "hy",
        provider="openrouter",
        backend="openai_compatible",
        context_window=1048576,
        max_output_tokens=64000,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=True,
        parameter_count="770B",
        activated_parameters="49B",
        unsupported_parameters=("n", "top_p", "frequency_penalty", "presence_penalty"),
        local=False,
        performance_note=(
            "Single Tencent FP8 preview route on OpenRouter with optional reasoning, "
            "native tools, and structured outputs. Enforce OpenRouter ZDR routing "
            "and review preview status before confidential workloads."
        ),
    ),
    ModelSpec(
        "z-ai/glm-5.3-flash",
        "GLM 5.3 Flash",
        "glm",
        provider="openrouter",
        backend="openai_compatible",
        context_window=1048576,
        max_output_tokens=131072,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=True,
        parameter_count="320B",
        activated_parameters="18B",
        mandatory_reasoning_effort="max",
        local=False,
        performance_note=(
            "Hosted through OpenRouter; Geist applies Z.AI's recommended max reasoning "
            "effort. Enable OpenRouter ZDR routing for confidential workloads."
        ),
    ),
    ModelSpec(
        "z-ai/glm-5.4",
        "GLM 5.4",
        "glm",
        provider="openrouter",
        backend="openai_compatible",
        context_window=1048576,
        max_output_tokens=943718,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=True,
        unsupported_parameters=("n",),
        aliases=("z-ai/glm-5.4-20261202",),
        local=False,
        performance_note=(
            "Z.ai flagship Loop Transformer model with native vision, optional "
            "reasoning, native tools, and structured outputs on OpenRouter. "
            "Multiple ZDR routes exist alongside non-ZDR routes; enforce "
            "OpenRouter ZDR before confidential workloads."
        ),
    ),
    ModelSpec(
        "stealth/union-alpha",
        "Union Alpha (Preview)",
        "stealth",
        provider="openrouter",
        backend="openai_compatible",
        context_window=262144,
        max_output_tokens=131072,
        supports_vision=True,
        supports_function_calling=True,
        supports_streaming=True,
        unsupported_parameters=("n", "frequency_penalty", "presence_penalty", "stop"),
        local=False,
        performance_note=(
            "Anonymous third-party preview on OpenRouter for research, coding, and "
            "agentic workflows. Prompts and completions may be retained by the "
            "provider but are not used for training."
        ),
    ),
    ModelSpec(
        "meta/muse-spark-1.2-contributor",
        "Muse Spark 1.2 Contributor",
        "muse",
        provider="openrouter",
        backend="openai_compatible",
        context_window=1048576,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        unsupported_parameters=("frequency_penalty", "presence_penalty", "stop"),
        mandatory_reasoning_effort="medium",
        local=False,
        performance_note=(
            "Low-cost Meta contributor tier with mandatory reasoning. Meta retains "
            "requests for 30 days; do not use for confidential workloads."
        ),
    ),
    ModelSpec(
        "meta/muse-wonder",
        "Muse Wonder",
        "muse",
        provider="openrouter",
        backend="openai_compatible",
        context_window=1048576,
        max_output_tokens=943718,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        unsupported_parameters=("n", "frequency_penalty", "presence_penalty", "stop"),
        mandatory_reasoning_effort="medium",
        local=False,
        performance_note=(
            "Stable Meta frontier model hosted through OpenRouter with mandatory "
            "reasoning and native tools. Meta retains requests for 30 days and the "
            "route is not ZDR-eligible; do not use for confidential workloads."
        ),
    ),
    ModelSpec(
        "meta/muse-spark-open",
        "Muse Spark Open",
        "muse",
        provider="openrouter",
        backend="openai_compatible",
        context_window=1048576,
        max_output_tokens=943718,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=True,
        parameter_count="816B",
        activated_parameters="42B",
        unsupported_parameters=("n",),
        mandatory_reasoning_effort="medium",
        local=False,
        performance_note=(
            "Stable open-weight coding and agent model hosted through OpenRouter with "
            "mandatory reasoning, native tools, and multiple zero-retention routes. "
            "Enforce OpenRouter ZDR routing before confidential workloads."
        ),
    ),
    ModelSpec(
        "meta/muse-spark-1.3-contributor",
        "Muse Spark 1.3 Contributor",
        "muse",
        provider="openrouter",
        backend="openai_compatible",
        context_window=1048576,
        max_output_tokens=943718,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        unsupported_parameters=("n", "frequency_penalty", "presence_penalty", "stop"),
        mandatory_reasoning_effort="medium",
        local=False,
        performance_note=(
            "Low-cost Meta contributor tier with mandatory reasoning. Prompts and "
            "outputs may be used to improve Meta products, and Meta retains requests "
            "for 30 days; do not use for confidential workloads."
        ),
    ),
    ModelSpec(
        "muse-spark-1.1",
        "Muse Spark 1.1",
        "muse",
        provider="meta",
        backend="openai_compatible",
        context_window=1048576,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        unsupported_parameters=("frequency_penalty", "presence_penalty", "stop", "n"),
        local=False,
        performance_note="Earlier Meta Model API release for agentic multimodal work.",
    ),
    ModelSpec(
        "muse-spark-1.2",
        "Muse Spark 1.2",
        "muse",
        provider="meta",
        backend="openai_compatible",
        context_window=1048576,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        unsupported_parameters=("frequency_penalty", "presence_penalty", "stop", "n"),
        local=False,
        performance_note="Meta-hosted coding-focused Muse Spark release.",
    ),
    ModelSpec(
        "muse-spark-1.3",
        "Muse Spark 1.3",
        "muse",
        provider="meta",
        backend="openai_compatible",
        context_window=1048576,
        supports_vision=True,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        recommended=True,
        unsupported_parameters=("frequency_penalty", "presence_penalty", "stop", "n"),
        local=False,
        performance_note=(
            "Hosted by Meta Model API for long-horizon agentic and coding work; "
            "open weights have not been released."
        ),
    ),
    ModelSpec(
        "deepseek-reasoner",
        "DeepSeek R1",
        "deepseek",
        provider="deepseek",
        backend="openai_compatible",
        context_window=131072,
        max_output_tokens=32768,
        supports_function_calling=True,
        supports_reasoning=True,
        supports_streaming=True,
        parameter_count="671B",
        activated_parameters="37B",
        local=False,
        performance_note="Use the hosted API or a specialized multi-GPU deployment.",
    ),
)


_MODEL_INDEX = {spec.id.lower(): spec for spec in MODEL_SPECS}
_MODEL_ALIAS_INDEX = {alias.lower(): spec for spec in MODEL_SPECS for alias in spec.aliases}


def get_model_spec(model_id: str) -> ModelSpec | None:
    """Return exact catalog metadata using case-insensitive model IDs."""
    return _MODEL_INDEX.get(model_id.lower())


def resolve_request_spec(model_id: str) -> ModelSpec | None:
    """Resolve exact IDs and aliases that share the same request contract."""
    return get_model_spec(model_id) or _MODEL_ALIAS_INDEX.get(model_id.lower())


def infer_model_spec(model_id: str) -> ModelSpec | None:
    """Resolve known fine-tunes/quantizations to a family-level catalog entry."""
    request_spec = resolve_request_spec(model_id)
    if request_spec:
        return request_spec

    value = model_id.lower()
    gemini_ids = (
        "gemini-3.8-flash",
        "models/gemini-3.8-flash",
        "google/gemini-3.8-flash",
    )
    # Broadly match suffixed siblings for routing only so they reach Google
    # instead of silently falling back to OpenAI.
    if any(value.startswith(f"{candidate}-") for candidate in gemini_ids):
        return get_model_spec("gemini-3.8-flash")
    # Map heavyweight Hugging Face repository IDs to their server-backed
    # catalog entries so they can never fall through to an accidental local
    # trillion-parameter load.
    if "qwen3.8-max" in value:
        return get_model_spec("qwen/qwen3.8-max")
    if "moonshotai/kimi-k2" in value:
        return get_model_spec("kimi-k2.5")
    if "zai-org/glm-5" in value:
        return get_model_spec("glm-5.2")
    if "deepseek-ai/deepseek-r1" in value and "distill" not in value:
        return get_model_spec("deepseek-reasoner")
    if "gpt-oss-120b" in value:
        return get_model_spec("openai/gpt-oss-120b")
    heavyweight_parameters = _heavyweight_parameter_count(value)
    if heavyweight_parameters is not None:
        return ModelSpec(
            id=model_id,
            name=f"{model_id} (Self-hosted)",
            family="large-model",
            provider="self-hosted",
            backend="openai_compatible",
            parameter_count=f"{heavyweight_parameters:g}B",
            local=False,
            performance_note=(
                "Automatically routed to a server because the model ID indicates "
                "at least 32B total parameters."
            ),
        )
    curated_artifact_repos = {
        "bartowski/mlabonne_qwen3-4b-abliterated-gguf": "mlabonne/Qwen3-4B-abliterated",
        "mlx-community/qwen3-8b-abliterated-v2-mxfp4": "huihui-ai/Huihui-Qwen3-8B-abliterated-v2",
        "mradermacher/huihui-qwen3-8b-abliterated-v2-gguf": (
            "huihui-ai/Huihui-Qwen3-8B-abliterated-v2"
        ),
        "daguoagi/huihui-qwen3.8-27b-abliterated-mlx-4bit": (
            "huihui-ai/Huihui-Qwen3.8-27B-abliterated"
        ),
        "mradermacher/huihui-qwen3.8-27b-abliterated-gguf": (
            "huihui-ai/Huihui-Qwen3.8-27B-abliterated"
        ),
        "mlx-community/muse-glimmer-1.5-30b-mlx-4bit": "meta-models/Muse-Glimmer-1.5-30B",
        "meta-models/muse-glimmer-1.5-30b-gguf": "meta-models/Muse-Glimmer-1.5-30B",
        "ggml-org/muse-glimmer-1.5-30b-gguf": "meta-models/Muse-Glimmer-1.5-30B",
        "mlx-community/muse-glimmer-30b-4bit": "meta-models/Muse-Glimmer-30B",
        "meta-models/muse-glimmer-30b-gguf": "meta-models/Muse-Glimmer-30B",
        "ggml-org/muse-glimmer-30b-gguf": "meta-models/Muse-Glimmer-30B",
        "ggml-org/deepseek-v4.1-flash-1214-gguf": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    }
    if value in curated_artifact_repos:
        return get_model_spec(curated_artifact_repos[value])
    prefix_map = (
        (("qwen/", "qwen", "deepseek-r1-distill-qwen"), "Qwen/Qwen3-4B"),
        (("thinkingmachines/inkling", "inkling-2", "inkling2"), "thinkingmachines/Inkling-2-Mini"),
        (("muse-glimmer-1.5", "muse_glimmer_1.5"), "meta-models/Muse-Glimmer-1.5-30B"),
        (("meta-models/muse-glimmer", "muse-glimmer", "muse_glimmer"), "meta-models/Muse-Glimmer-30B"),
        (("mistralai/", "mistral", "mixtral"), "mistralai/Mistral-7B-Instruct-v0.3"),
        (("microsoft/phi", "phi-"), "microsoft/Phi-4-mini-instruct"),
        (("huggingfacetb/smollm", "smollm"), "HuggingFaceTB/SmolLM3-3B"),
        (("google/gemma", "gemma"), "google/gemma-3-1b-it"),
        (("ibm-granite/", "granite"), "ibm-granite/granite-3.3-8b-instruct"),
        (("allenai/olmo", "olmo"), "allenai/Olmo-3-7B-Instruct"),
        (("zai-org/glm-4", "thudm/glm-4", "glm-4"), "zai-org/glm-4-9b-chat-hf"),
        (("openai/gpt-oss", "gpt-oss"), "openai/gpt-oss-20b"),
    )
    for prefixes, reference_id in prefix_map:
        if any(prefix in value for prefix in prefixes):
            return get_model_spec(reference_id)
    return None


def _heavyweight_parameter_count(model_id: str) -> float | None:
    """Infer clearly large total parameter counts from conventional model IDs."""
    moe_match = re.search(r"(?:^|[-_/])(\d+)x(\d+(?:\.\d+)?)b(?:[-_/]|$)", model_id)
    if moe_match:
        total = int(moe_match.group(1)) * float(moe_match.group(2))
        return total if total >= 32 else None

    trillion_matches = [
        float(value) * 1000
        for value in re.findall(r"(?:^|[-_/])(\d+(?:\.\d+)?)t(?:[-_/]|$)", model_id)
    ]
    billion_matches = [
        float(value) for value in re.findall(r"(?:^|[-_/])(\d+(?:\.\d+)?)b(?:[-_/]|$)", model_id)
    ]
    candidates = trillion_matches + billion_matches
    if not candidates:
        return None
    total = max(candidates)
    return total if total >= 32 else None


def get_provider_spec(provider_id: str) -> ProviderSpec | None:
    return PROVIDERS.get(provider_id.lower())


def get_provider_endpoint(provider_id: str) -> str | None:
    provider = get_provider_spec(provider_id)
    if not provider:
        return None
    if provider.base_url_env:
        configured = os.getenv(provider.base_url_env)
        if configured:
            return configured.rstrip("/")
    return provider.base_url or None
