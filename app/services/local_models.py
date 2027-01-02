"""Managed local-model artifacts shared by MLX and llama.cpp runners.

The model store deliberately owns downloads and imports instead of allowing an
inference runtime to fetch arbitrary content.  Curated artifacts are pinned to
an immutable upstream revision and, when available, an expected SHA-256.
"""

from __future__ import annotations

import atexit
import errno
import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import platform
import re
import shutil
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO

import httpx
from huggingface_hub import hf_hub_url

from agents import model_ids
from agents.architectures.llama_server_process import llama_server_runtime_available
from agents.model_catalog import QWEN3_VL_MODEL
from app.runtime_config import default_data_dir
from app.services import history_encoder


logger = logging.getLogger(__name__)


def _resolve_hugging_face_token() -> str | None:
    """Resolve a Hugging Face token from the credential store, falling back to env vars."""
    from app.services.provider_credentials import ProviderCredentialService

    return ProviderCredentialService.resolve_hugging_face_token()


GGUF_MAGIC = b"GGUF"
COPY_CHUNK_SIZE = 4 * 1024 * 1024
DOWNLOAD_DISK_RESERVE_BYTES = 256 * 1024 * 1024
DIRECTORY_FORMATS = {"snapshot", "bundle"}


@dataclass(frozen=True)
class LocalModelShard:
    """One pinned GGUF file in a split model or model/projector pair."""

    filename: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class LocalModelComponent:
    """One pinned Hugging Face source inside a composite artifact."""

    id: str
    repo_id: str
    revision: str
    destination: str
    filename: str | None = None
    allow_patterns: tuple[str, ...] | None = None
    required_files: tuple[str, ...] = ()
    sha256: str | None = None
    size_bytes: int | None = None


@dataclass(frozen=True)
class LocalModelArtifact:
    """One concrete, runnable model artifact."""

    id: str
    model_id: str
    display_name: str
    format: str
    backend: str
    filename: str
    repo_id: str | None = None
    revision: str | None = None
    sha256: str | None = None
    size_bytes: int | None = None
    quantization: str | None = None
    license: str | None = None
    source: str = "curated"
    supports_tool_calling: bool = False
    allow_patterns: tuple[str, ...] | None = None
    requires_auth: bool = False
    modality: str = "llm"
    runtime: str | None = None
    validation_profile: str = "causal_lm"
    components: tuple[LocalModelComponent, ...] = ()
    shards: tuple[LocalModelShard, ...] = ()
    sample_rate: int | None = None
    default_voice: str | None = None
    license_url: str | None = None
    primary_weight: str | None = None
    primary_weight_size_bytes: int | None = None
    primary_weight_sha256: str | None = None
    supports_vision: bool = False
    projector_filename: str | None = None


# Explicit allowlist for the complete offline processor, template and weights.
_QWEN3_VL_MLX_FILES = {
    "added_tokens.json": (707, "c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680"),
    "chat_template.jinja": (
        5292,
        "3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4",
    ),
    "chat_template.json": (
        5502,
        "6f8a6a55027e3da5160105556cda5dd69f6423f1c32645f6730d32de7773d0c4",
    ),
    "config.json": (7137, "6e992843f82cbaf02e8eae2f1c803f8a56f70951fa8a1f30fc1bf8d9ec2d7ec3"),
    "generation_config.json": (
        269,
        "1e241830b48b397cb0900101421df5450baddc7adf01e5fc86b5615865f3bae4",
    ),
    "merges.txt": (1_671_853, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
    "model.safetensors": (
        1_782_040_921,
        "4750d95a2162829e127a94e83ac350d498d02070aab216c4687da48804a06ffb",
    ),
    "model.safetensors.index.json": (
        82_780,
        "30ba24b1c93436450f2e202de402058ecea7417cf66785d4c73e52d1575e6d97",
    ),
    "preprocessor_config.json": (
        782,
        "93585062a80db5e8ca038efc7726a3e6411d9db948472d81d63c6303993be8c5",
    ),
    "special_tokens_map.json": (
        613,
        "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd",
    ),
    "tokenizer.json": (
        11_422_654,
        "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    ),
    "tokenizer_config.json": (
        5445,
        "81ec7bb9530159b326c0bef1d0b6c33d392090524014ea3f0123a3c1eb9c2af5",
    ),
    "video_preprocessor_config.json": (
        817,
        "59c5c9eb52182eb14c06ffb10ca9effd29adce5f238a95de23ca14a38dbd2cb1",
    ),
    "vocab.json": (2_776_833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
}


# Official Qwen GGUF metadata verified for the pinned artifact.  Keeping this
# here makes the download visible to both the API and the llama-server runner.
CURATED_LOCAL_ARTIFACTS: tuple[LocalModelArtifact, ...] = (
    LocalModelArtifact(
        id="qwen3-4b-q4-k-m",
        model_id="Qwen/Qwen3-4B",
        display_name="Qwen3 4B Q4_K_M (GGUF)",
        format="gguf",
        backend="llama_server",
        repo_id="Qwen/Qwen3-4B-GGUF",
        revision="a9a60d009fa7ff9606305047c2bf77ac25dbec49",
        filename="Qwen3-4B-Q4_K_M.gguf",
        size_bytes=2_497_280_256,
        sha256="7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
        quantization="Q4_K_M",
        license="Apache-2.0",
        supports_tool_calling=True,
    ),
    LocalModelArtifact(
        id="meta-llama-3.1-8b-instruct-mlx",
        model_id="meta-llama/Meta-Llama-3.1-8B-Instruct",
        display_name="Meta Llama 3.1 8B Instruct (MLX)",
        format="snapshot",
        backend="mlx_llama",
        repo_id="meta-llama/Meta-Llama-3.1-8B-Instruct",
        # Current immutable commit advertised by the official gated repository.
        revision="0e9e39f249a16976918f6564b8830bc894c89659",
        filename="snapshot",
        license="llama3.1",
        requires_auth=True,
        allow_patterns=(
            "*.json",
            "*.model",
            "*.safetensors",
            "*.txt",
            "LICENSE",
            "USE_POLICY.md",
            "README.md",
        ),
    ),
    LocalModelArtifact(
        id="qwen3.8-27b-4bit-mlx",
        model_id="Qwen/Qwen3.8-27B",
        display_name="Qwen 3.8 27B 4-bit (MLX)",
        format="snapshot",
        backend="mlx_llama",
        repo_id="mlx-community/Qwen3.8-27B-4bit",
        revision="3e6447f082e89cc7f0bc6e5441afd38dfce760ff",
        filename="snapshot",
        size_bytes=16_074_530_674,
        quantization="4-bit",
        license="Apache-2.0",
        supports_tool_calling=True,
        allow_patterns=(
            "*.json",
            "*.jinja",
            "*.safetensors",
        ),
    ),
    LocalModelArtifact(
        id="qwen3.8-27b-q4-k-m-gguf",
        model_id="Qwen/Qwen3.8-27B",
        display_name="Qwen 3.8 27B Q4_K_M (GGUF)",
        format="gguf",
        backend="llama_server",
        repo_id="ggml-org/Qwen3.8-27B-GGUF",
        revision="0669b98607d47046c7c2b3f801011d54a08cfccf",
        filename="Qwen3.8-27B-Q4_K_M.gguf",
        size_bytes=18_973_870_432,
        sha256="31629f53165ab6a7dad8c9847dcfd1fdf55829dac1e6e748f4a68581b0033d34",
        quantization="Q4_K_M",
        license="Apache-2.0",
        supports_tool_calling=True,
    ),
    LocalModelArtifact(
        id="qwen4-35b-a3b-q4-k-m-gguf",
        model_id=model_ids.QWEN4_GGUF_ID,
        display_name="Qwen4 35B A3B Q4_K_M (GGUF)",
        format="gguf",
        backend="llama_server",
        repo_id=model_ids.QWEN4_GGUF_ID,
        revision="3491e7cd686ae33d406931faf76db98fc6cb9c06",
        filename="Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
        size_bytes=32_897_838_496,
        sha256="3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c",
        quantization="Q4_K_M",
        license="Apache-2.0",
        license_url="https://huggingface.co/Qwen/Qwen4-35B-A3B",
        shards=(
            LocalModelShard(
                filename="Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
                size_bytes=10_948_032,
                sha256="3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c",
            ),
            LocalModelShard(
                filename="Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
                size_bytes=27_989_660_224,
                sha256="5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634",
            ),
            LocalModelShard(
                filename="Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
                size_bytes=4_897_230_240,
                sha256="70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7",
            ),
        ),
    ),
    LocalModelArtifact(
        id="kokoro-82m-bf16-mlx",
        model_id="hexgrad/Kokoro-82M",
        display_name="Vera · Kokoro 82M (MLX BF16)",
        format="snapshot",
        backend="mlx_audio",
        runtime="mlx_audio",
        modality="tts",
        repo_id="mlx-community/Kokoro-82M-bf16",
        revision="a71e4d38b236d968966a2002c4c895dbd12b1c3c",
        filename="snapshot",
        size_bytes=327_639_823,
        primary_weight_sha256="4e9ecdf03b8b6cf906070390237feda473dc13327cb8d56a43deaa374c02acd8",
        quantization="BF16",
        license="Apache-2.0",
        license_url="https://huggingface.co/hexgrad/Kokoro-82M",
        validation_profile="kokoro_tts_mlx",
        sample_rate=24_000,
        default_voice="af_heart",
        primary_weight="kokoro-v1_0.safetensors",
        primary_weight_size_bytes=327_115_152,
        allow_patterns=(
            "config.json",
            "kokoro-v1_0.safetensors",
            "voices/af_heart.safetensors",
        ),
    ),
    LocalModelArtifact(
        id="qwen3-tts-0.6b-customvoice-mlx-6bit",
        model_id="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        display_name="Qwen3 TTS 0.6B CustomVoice (MLX 6-bit)",
        format="snapshot",
        backend="mlx_audio",
        runtime="mlx_audio",
        modality="tts",
        repo_id="mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-6bit",
        revision="7dc92af14613355896fcab13b268c19ede233139",
        filename="snapshot",
        size_bytes=1_830_000_000,  # Approximate snapshot capacity budget, not a checksum size.
        primary_weight_sha256="77f20155cf00cc7cbafeb6f51863e27bda9051603557d815f0f24e95a5a79513",
        quantization="6-bit",
        license="Apache-2.0",
        license_url="https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        validation_profile="qwen_tts_mlx",
        sample_rate=24_000,
        default_voice="Aiden",
        primary_weight="model.safetensors",
        primary_weight_size_bytes=1_146_758_090,
        allow_patterns=(
            "*.json",
            "*.txt",
            "*.safetensors",
            "speech_tokenizer/*.json",
            "speech_tokenizer/*.safetensors",
        ),
    ),
    LocalModelArtifact(
        id="magpie-tts-multilingual-357m-nemo-speech",
        model_id="nvidia/magpie_tts_multilingual_357m",
        display_name="NVIDIA Magpie TTS Multilingual 357M (F16)",
        format="bundle",
        backend="nemo_speech",
        runtime="nemo_speech",
        modality="tts",
        filename="bundle",
        size_bytes=527_427_936,
        quantization="F16",
        license="NVIDIA Open Model License",
        license_url=(
            "https://www.nvidia.com/en-us/agreements/enterprise-software/"
            "nvidia-open-model-license/"
        ),
        validation_profile="magpie_tts",
        sample_rate=22_050,
        default_voice="John",
        components=(
            LocalModelComponent(
                id="magpie_model",
                repo_id="nvidia/magpie_tts_multilingual_357m",
                revision="61a0a4494a40e85adecebaa02b4aa6c70b5fef0d",
                destination="magpie",
                filename="magpie_tts_multilingual_357m.v2602.f16.gguf",
                size_bytes=448_604_832,
                sha256="901d299a8b1df016cf81cae0089a7a7c15627b9633d033357e15a47d9a219a75",
            ),
            LocalModelComponent(
                id="tokenizer",
                repo_id="nvidia/magpie_tts_multilingual_357m",
                revision="61a0a4494a40e85adecebaa02b4aa6c70b5fef0d",
                destination="magpie",
                allow_patterns=("tokenizer/*",),
                required_files=("tokenizer/ipa_cmudict-0.7b_nv23.01.txt",),
            ),
            LocalModelComponent(
                id="codec",
                repo_id="nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps",
                revision="fc00890b604aa2de298d2641ffc6c5f6caf8c4d7",
                destination="codec",
                filename="nemo_nano_codec_22khz_1.89kbps_21.5fps.decoder.f16.gguf",
                size_bytes=78_823_104,
                sha256="cc86d36d821a27cdc1d4ef600a3e2b0dabe76e88fcc2a8652d9543134c07ef2d",
            ),
        ),
    ),
    LocalModelArtifact(
        id="whisper-large-v3-turbo-transformers",
        model_id="openai/whisper-large-v3-turbo",
        display_name="Whisper Large v3 Turbo (Local STT)",
        format="snapshot",
        backend="transformers_whisper",
        runtime="transformers_whisper",
        modality="stt",
        repo_id="openai/whisper-large-v3-turbo",
        revision="41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
        filename="snapshot",
        size_bytes=1_620_000_000,
        quantization="BF16/FP16",
        license="MIT",
        license_url="https://huggingface.co/openai/whisper-large-v3-turbo",
        validation_profile="whisper_stt_transformers",
        sample_rate=16_000,
        primary_weight="model.safetensors",
        primary_weight_size_bytes=1_617_824_864,
        primary_weight_sha256="542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1",
        allow_patterns=(
            "config.json",
            "generation_config.json",
            "preprocessor_config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "vocab.json",
            "merges.txt",
            "normalizer.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "model.safetensors",
        ),
    ),
    LocalModelArtifact(
        id="inkling-2-mini-mlx",
        model_id="thinkingmachines/Inkling-2-Mini",
        display_name="Inkling 2 Mini NVFP4/MXFP8 (MLX)",
        format="snapshot",
        backend="mlx_llama",
        repo_id="thinkingmachines/Inkling-2-Mini",
        revision="ed40e7da625f594fc9c4990f5f66be24873c22d7",
        filename="snapshot",
        size_bytes=20_191_385_756,
        quantization="NVFP4/MXFP8",
        license="Apache-2.0",
        supports_tool_calling=True,
        allow_patterns=(
            "*.json",
            "*.jinja",
            "model*.safetensors",
            "tiktoken/*",
        ),
    ),
    LocalModelArtifact(
        id="inkling-2-mini-4bit-mlx",
        model_id="thinkingmachines/Inkling-2-Mini",
        display_name="Inkling 2 Mini 4-bit (MLX)",
        format="snapshot",
        backend="mlx_llama",
        repo_id="mlx-community/Inkling-2-Mini-4bit",
        revision="9856dc53edead71405f8348930937c3638ff21a2",
        filename="snapshot",
        size_bytes=17_334_504_961,
        quantization="4-bit",
        license="Apache-2.0",
        supports_tool_calling=True,
        allow_patterns=(
            "*.json",
            "*.jinja",
            "*.safetensors",
        ),
    ),
    LocalModelArtifact(
        id="inkling-2-mini-uncensored-mlx",
        model_id="OpenUncensored/Inkling-2-Mini-Uncensored",
        display_name="Inkling 2 Mini Uncensored NVFP4/MXFP8 (MLX)",
        format="snapshot",
        backend="mlx_llama",
        repo_id="OpenUncensored/Inkling-2-Mini-Uncensored",
        revision="4e5f06d72b5a70c9dcd5e8046aea576eb3ee8487",
        filename="snapshot",
        size_bytes=19_555_785_454,
        quantization="NVFP4/MXFP8",
        license="Apache-2.0",
        supports_tool_calling=True,
        allow_patterns=(
            "*.json",
            "*.jinja",
            "model*.safetensors",
            "tiktoken/*",
        ),
    ),
    LocalModelArtifact(
        id="qwen3-4b-abliterated-q4-k-m-gguf",
        model_id="mlabonne/Qwen3-4B-abliterated",
        display_name="Qwen 3 4B Abliterated Q4_K_M (GGUF)",
        format="gguf",
        backend="llama_server",
        repo_id="bartowski/mlabonne_Qwen3-4B-abliterated-GGUF",
        revision="22253b429533b604f50239136fc6b03300bd9ac6",
        filename="mlabonne_Qwen3-4B-abliterated-Q4_K_M.gguf",
        size_bytes=2_497_280_544,
        sha256="004f7b8f59ccd5fa42258c52aa2087b89524cced84e955b9c8b115035ca073b2",
        quantization="Q4_K_M",
        license="Apache-2.0",
        supports_tool_calling=True,
    ),
    LocalModelArtifact(
        id="qwen3-8b-abliterated-mxfp4-mlx",
        model_id="huihui-ai/Huihui-Qwen3-8B-abliterated-v2",
        display_name="Qwen 3 8B Abliterated v2 MXFP4 (MLX)",
        format="snapshot",
        backend="mlx_llama",
        repo_id="mlx-community/Qwen3-8B-abliterated-v2-mxfp4",
        revision="0310576b3aa0daf9d8ad6ec370ff2c545ef02194",
        filename="snapshot",
        size_bytes=4_363_330_261,
        quantization="MXFP4",
        license="Apache-2.0",
        supports_tool_calling=True,
        allow_patterns=(
            "*.json",
            "*.jinja",
            "*.safetensors",
        ),
    ),
    LocalModelArtifact(
        id="qwen3-8b-abliterated-q4-k-m-gguf",
        model_id="huihui-ai/Huihui-Qwen3-8B-abliterated-v2",
        display_name="Qwen 3 8B Abliterated v2 Q4_K_M (GGUF)",
        format="gguf",
        backend="llama_server",
        repo_id="mradermacher/Huihui-Qwen3-8B-abliterated-v2-GGUF",
        revision="64c8e52a68276ef181b7695813c5883070b783a0",
        filename="Huihui-Qwen3-8B-abliterated-v2.Q4_K_M.gguf",
        size_bytes=5_027_780_352,
        sha256="0bdba3b32d450374b3c404d9ad531703db139b33798149efc84e2bce45eedbb5",
        quantization="Q4_K_M",
        license="Apache-2.0",
        supports_tool_calling=True,
    ),
    LocalModelArtifact(
        id="qwen3.8-27b-abliterated-4bit-mlx",
        model_id="huihui-ai/Huihui-Qwen3.8-27B-abliterated",
        display_name="Qwen 3.8 27B Abliterated 4-bit (MLX)",
        format="snapshot",
        backend="mlx_llama",
        repo_id="daguoagi/Huihui-Qwen3.8-27B-abliterated-MLX-4bit",
        revision="04e51e1be8e1388f38fff8ec567a6e3277769e76",
        filename="snapshot",
        size_bytes=16_081_488_730,
        quantization="4-bit",
        license="Apache-2.0",
        supports_tool_calling=True,
        allow_patterns=(
            "*.json",
            "*.jinja",
            "*.safetensors",
        ),
    ),
    LocalModelArtifact(
        id="qwen3.8-27b-abliterated-q4-k-m-gguf",
        model_id="huihui-ai/Huihui-Qwen3.8-27B-abliterated",
        display_name="Qwen 3.8 27B Abliterated Q4_K_M (GGUF)",
        format="gguf",
        backend="llama_server",
        repo_id="mradermacher/Huihui-Qwen3.8-27B-abliterated-GGUF",
        revision="c5f7e0aadea2b1720b59b8a02e323d2bbc9257d3",
        filename="Huihui-Qwen3.8-27B-abliterated.Q4_K_M.gguf",
        size_bytes=16_810_715_296,
        sha256="4225f7248586317aedf4f1cd3370ec25eca1c1dcd2ddf7c22145a36b4ec40eac",
        quantization="Q4_K_M",
        license="Apache-2.0",
        supports_tool_calling=True,
    ),
    LocalModelArtifact(
        id="muse-glimmer-1.5-30b-4bit-mlx",
        model_id="meta-models/Muse-Glimmer-1.5-30B",
        display_name="Muse Glimmer 1.5 30B 4-bit (MLX)",
        format="snapshot",
        backend="mlx_llama",
        repo_id="mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit",
        revision="1ede117ae1ba2dc0b9fa8bc840bf5bd809d6b607",
        filename="snapshot",
        size_bytes=19_542_740_241,
        quantization="4-bit",
        license="Apache-2.0",
        license_url="https://www.apache.org/licenses/LICENSE-2.0",
        supports_tool_calling=True,
        allow_patterns=(
            "*.json",
            "*.jinja",
            "*.safetensors",
        ),
    ),
    LocalModelArtifact(
        id="muse-glimmer-1.5-30b-int4-q4-k-gguf",
        model_id="meta-models/Muse-Glimmer-1.5-30B",
        display_name="Muse Glimmer 1.5 30B INT4 Q4_K (GGUF)",
        format="gguf",
        backend="llama_server",
        repo_id="meta-models/Muse-Glimmer-1.5-30B-GGUF",
        revision="916bf4e6737f6e99751310a7d4c569f21da516aa",
        filename="Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        size_bytes=15_686_273_440,
        sha256="ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91",
        quantization="Q4_K",
        license="Apache-2.0",
        license_url="https://www.apache.org/licenses/LICENSE-2.0",
        supports_tool_calling=True,
    ),
    LocalModelArtifact(
        id="muse-glimmer-30b-4bit-mlx",
        model_id="meta-models/Muse-Glimmer-30B",
        display_name="Muse Glimmer 30B 4-bit (MLX)",
        format="snapshot",
        backend="mlx_llama",
        repo_id="mlx-community/Muse-Glimmer-30B-4bit",
        revision="3e7677d7a40d348a3daba263a2b1c0aa41910710",
        filename="snapshot",
        size_bytes=19_443_246_692,
        quantization="4-bit",
        license="Apache-2.0",
        license_url="https://www.apache.org/licenses/LICENSE-2.0",
        supports_tool_calling=True,
        allow_patterns=(
            "*.json",
            "*.jinja",
            "*.safetensors",
        ),
    ),
    LocalModelArtifact(
        id="muse-glimmer-30b-q4-k-m-gguf",
        model_id="meta-models/Muse-Glimmer-30B",
        display_name="Muse Glimmer 30B KQuant 17GB Q4_K_M (GGUF)",
        format="gguf",
        backend="llama_server",
        repo_id="meta-models/Muse-Glimmer-30B-GGUF",
        revision="b44f1072cf75e918a1b82a3a17b45c4389b076e7",
        filename="Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf",
        size_bytes=16_756_683_904,
        sha256="4cc57c0f51040a226e5a72cc47b7613f7772950e460a665f7083de89f183f60e",
        quantization="Q4_K_M",
        license="Apache-2.0",
        license_url="https://www.apache.org/licenses/LICENSE-2.0",
        supports_tool_calling=True,
    ),
    LocalModelArtifact(
        id="deepseek-v4.1-flash-1214-q2-k-gguf",
        model_id="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        display_name="DeepSeek V4.1 Flash 1214 Q2_K (GGUF)",
        format="gguf",
        backend="llama_server",
        repo_id="ggml-org/DeepSeek-V4.1-Flash-1214-GGUF",
        revision="82dd7161eb985b16fb3035f434a359398c3888fa",
        filename="DeepSeek-V4.1-Flash-1214-Q2_K-00001-of-00006.gguf",
        size_bytes=334_819_290_272,
        sha256="219a2ffa33dafb68fe1fb4c354e947cba79c08b13d350955b22bfc2074d3a0b0",
        quantization="Q2_K",
        license="MIT",
        license_url="https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214",
        supports_tool_calling=True,
        shards=(
            LocalModelShard(
                filename="DeepSeek-V4.1-Flash-1214-Q2_K-00001-of-00006.gguf",
                size_bytes=5_779_040,
                sha256="219a2ffa33dafb68fe1fb4c354e947cba79c08b13d350955b22bfc2074d3a0b0",
            ),
            LocalModelShard(
                filename="DeepSeek-V4.1-Flash-1214-Q2_K-00002-of-00006.gguf",
                size_bytes=73_822_374_976,
                sha256="a70e2e97824019eed29303c524e797e16a075cd32fdb8b62ccf3182e88b07946",
            ),
            LocalModelShard(
                filename="DeepSeek-V4.1-Flash-1214-Q2_K-00003-of-00006.gguf",
                size_bytes=72_902_249_568,
                sha256="beab81dc695f054e572981d00e70f0e8aab55028ae45fc1afb4fefda0c2253af",
            ),
            LocalModelShard(
                filename="DeepSeek-V4.1-Flash-1214-Q2_K-00004-of-00006.gguf",
                size_bytes=68_443_179_904,
                sha256="490ab4fc405534b103598a9cf3056b686a4e8bf9f4f4d55df5366327abe7bf3e",
            ),
            LocalModelShard(
                filename="DeepSeek-V4.1-Flash-1214-Q2_K-00005-of-00006.gguf",
                size_bytes=110_595_290_592,
                sha256="3cdd2f60798e829eb1c826ed78ce6b93b8406de0c12e3ac6b3649706b673bbe8",
            ),
            LocalModelShard(
                filename="DeepSeek-V4.1-Flash-1214-Q2_K-00006-of-00006.gguf",
                size_bytes=9_050_416_192,
                sha256="6c3ec8d115d69901d59e28e44c455a25ef0bd122d780b8b2dfcc265ad04cd9af",
            ),
        ),
    ),
    LocalModelArtifact(
        id="qwen3-vl-2b-instruct-q4-k-m",
        model_id=QWEN3_VL_MODEL,
        display_name="Qwen3-VL 2B Instruct Q4_K_M + Q8 vision projector (GGUF)",
        format="gguf",
        backend="llama_server",
        repo_id="Qwen/Qwen3-VL-2B-Instruct-GGUF",
        revision="52d6c8ffea26cc873ac5ad116f8631268d7eb503",
        filename="Qwen3VL-2B-Instruct-Q4_K_M.gguf",
        sha256="089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae",
        projector_filename="mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf",
        size_bytes=1_552_463_168,
        quantization="Q4_K_M",
        license="Apache-2.0",
        supports_vision=True,
        shards=(
            LocalModelShard(
                "Qwen3VL-2B-Instruct-Q4_K_M.gguf",
                1_107_409_952,
                "089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae",
            ),
            LocalModelShard(
                "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf",
                445_053_216,
                "f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82",
            ),
        ),
    ),
    LocalModelArtifact(
        id="qwen3-vl-2b-instruct-mlx-4bit",
        model_id=QWEN3_VL_MODEL,
        display_name="Qwen3-VL 2B Instruct 4-bit (MLX Vision)",
        format="snapshot",
        filename="snapshot",
        backend="mlx_llama",
        runtime="mlx_vlm",
        validation_profile="qwen3_vl_mlx",
        repo_id="mlx-community/Qwen3-VL-2B-Instruct-4bit",
        revision="9c4f5209e57b31f4b9dfba735de3fb983739c9cc",
        allow_patterns=tuple(_QWEN3_VL_MLX_FILES),
        size_bytes=sum(size for size, _ in _QWEN3_VL_MLX_FILES.values()),
        quantization="4-bit",
        license="Apache-2.0",
        supports_vision=True,
    ),
)


# Separate from chat and voice inventories. The local recall controls and operator CLI manage this snapshot.
HISTORY_ENCODER = LocalModelArtifact(
    id="multilingual-e5-small",
    model_id=history_encoder.MODEL_ID,
    display_name="Multilingual E5 Small",
    format="snapshot",
    filename="snapshot",
    modality="embedding",
    backend="transformers_cpu",
    runtime="transformers_cpu",
    validation_profile="history_e5",
    repo_id=history_encoder.MODEL_ID,
    revision=history_encoder.REVISION,
    allow_patterns=tuple(history_encoder.FILES),
    size_bytes=sum(size for size, _ in history_encoder.FILES.values()),
    license="MIT",
    license_url=f"https://huggingface.co/{history_encoder.MODEL_ID}/tree/{history_encoder.REVISION}",
)


DownloadFunction = Callable[[LocalModelArtifact, Path, Callable[[int, int | None], None]], None]
ArtifactSupportFunction = Callable[[LocalModelArtifact], bool]


class ModelDownloadCancelledError(RuntimeError):
    """Raised inside a download worker after a user cancellation request."""


class InsufficientStorageError(RuntimeError):
    """Raised before a model download when its storage target is too small."""


def _format_size(size_bytes: int) -> str:
    value = float(size_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            digits = 0 if unit == "B" else 1
            return f"{value:.{digits}f} {unit}"
        value /= 1024
    return f"{size_bytes} B"


def default_model_home(environment: dict[str, str] | None = None) -> Path:
    """Return a user-writable model root with an explicit override for hosts."""

    env = environment if environment is not None else os.environ
    configured = env.get("GEIST_MODEL_HOME")
    if configured:
        return Path(configured).expanduser().resolve()

    data_dir = env.get("GEIST_DATA_DIR")
    if data_dir:
        return (Path(data_dir).expanduser() / "models").resolve()

    return default_data_dir(environ=env) / "models"


def _safe_component(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip(".-")
    if not normalized or normalized in {".", ".."}:
        raise ValueError("Artifact identifier does not contain a safe path component")
    return normalized


def _safe_relative_path(value: str) -> Path:
    if not value or "\\" in value:
        raise ValueError("Artifact path must be a non-empty POSIX relative path")
    relative = Path(value)
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise ValueError("Artifact path escapes its managed directory")
    return relative


def _safe_relative_directory(value: str) -> Path:
    return _safe_relative_path(value)


def _safe_relative_filename(value: str) -> Path:
    relative = _safe_relative_path(value)
    if len(relative.parts) != 1:
        raise ValueError("Artifact filename must not include a directory")
    return relative


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(COPY_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_gguf(path: Path) -> None:
    if path.suffix.lower() != ".gguf":
        raise ValueError("Local model artifact must use the .gguf extension")
    with path.open("rb") as model_file:
        if model_file.read(4) != GGUF_MAGIC:
            raise ValueError("Local model artifact does not contain a GGUF header")


def local_artifact_supported(
    artifact: LocalModelArtifact,
    *,
    system: str | None = None,
    machine: str | None = None,
    environment: Mapping[str, str] | None = None,
) -> bool:
    """Return whether this distribution has a runnable backend for an artifact."""

    platform_name = (system or platform.system()).lower()
    architecture = (machine or platform.machine()).lower()
    if artifact.backend == "llama_server":
        platform_supported = (platform_name, architecture) in {
            ("windows", "amd64"),
            ("windows", "x86_64"),
            ("linux", "amd64"),
            ("linux", "x86_64"),
        }
        if artifact.model_id == model_ids.QWEN4_GGUF_ID:
            return platform_supported and llama_server_runtime_available(
                environment, system=platform_name, minimum_build=model_ids.QWEN4_MINIMUM_BUILD
            )
        return platform_supported and llama_server_runtime_available(
            environment,
            system=platform_name,
        )
    if artifact.backend == "mlx_llama":
        return platform_name == "darwin" and architecture in {"arm64", "aarch64"}
    if artifact.backend == "mlx_audio":
        return platform_name == "darwin" and architecture in {"arm64", "aarch64"}
    if artifact.backend == "nemo_speech":
        return platform_name == "linux" and architecture in {"amd64", "x86_64"}
    return True


def resolve_nemo_speech_library(environment: dict[str, str] | None = None) -> str | None:
    """Find the NeMo-Speech.cpp TTS shared library without mutating the host."""

    env = environment if environment is not None else os.environ
    return _resolve_nemo_speech_library(
        env.get("GEIST_NEMO_SPEECH_LIBRARY"),
        env.get("GEIST_NEMO_SPEECH_HOME"),
        int(time.monotonic() // 30),
    )


@lru_cache(maxsize=16)
def _resolve_nemo_speech_library(
    configured: str | None,
    runtime_home: str | None,
    refresh_window: int,
) -> str | None:
    # Cache misses too, but discover a newly installed runtime within 30 seconds.
    if configured and Path(configured).expanduser().is_file():
        return str(Path(configured).expanduser().resolve())

    if runtime_home:
        root = Path(runtime_home).expanduser()
        for relative in (
            "lib/libnemo_speech_tts.so",
            "bin/libnemo_speech_tts.so",
            "lib/libnemo_speech_tts.dylib",
            "bin/nemo_speech_tts.dll",
        ):
            candidate = root / relative
            if candidate.is_file():
                return str(candidate.resolve())

    import ctypes.util

    return ctypes.util.find_library("nemo_speech_tts")


def local_artifact_runtime_status(artifact: LocalModelArtifact) -> tuple[bool, str | None]:
    """Return runtime availability separately from platform compatibility."""

    if artifact.runtime == "mlx_vlm":
        ready = importlib.util.find_spec("mlx_vlm") is not None
        return ready, None if ready else "Apple Silicon vision requires the local-mlx extra."
    if artifact.runtime == "mlx_audio":
        required_modules = ["mlx_audio"]
        if artifact.validation_profile == "kokoro_tts_mlx":
            required_modules.extend(("misaki", "en_core_web_sm"))
        missing_modules = [
            module for module in required_modules if importlib.util.find_spec(module) is None
        ]
        ready = not missing_modules
        installed_version = None
        if ready:
            try:
                installed_version = importlib.metadata.version("mlx-audio")
            except importlib.metadata.PackageNotFoundError:
                ready = False
            else:
                version_numbers = tuple(
                    int(value) for value in re.findall(r"\d+", installed_version)[:3]
                )
                ready = version_numbers >= (0, 5, 1)
        return (
            ready,
            None
            if ready
            else (
                "The macOS voice extra must include MLX Audio 0.5.1 or newer"
                + (
                    " plus its locked English speech assets"
                    if artifact.validation_profile == "kokoro_tts_mlx"
                    else ""
                )
                + "; "
                + (
                    f"version {installed_version} is installed."
                    if installed_version
                    else (
                        "missing: " + ", ".join(missing_modules)
                        if missing_modules
                        else "the runtime is not installed in this Geist environment."
                    )
                )
            ),
        )
    if artifact.runtime == "nemo_speech":
        ready = resolve_nemo_speech_library() is not None
        return (
            ready,
            None
            if ready
            else (
                "NeMo-Speech.cpp's TTS shared library was not found. Set "
                "GEIST_NEMO_SPEECH_HOME or GEIST_NEMO_SPEECH_LIBRARY."
            ),
        )
    if artifact.runtime == "transformers_cpu":
        ready = history_encoder.runtime_available()
        return ready, None if ready else "History encoding requires local-transformers"
    if artifact.runtime == "transformers_whisper":
        required_modules = ["transformers", "torch"]
        missing_modules = [
            module for module in required_modules if importlib.util.find_spec(module) is None
        ]
        ready = not missing_modules
        return (
            ready,
            None
            if ready
            else (
                "Local Whisper STT requires transformers and torch; missing: "
                + ", ".join(missing_modules)
            ),
        )
    return True, None


class LocalModelManager:
    """Own local artifacts, installation state, downloads, and imports."""

    def __init__(
        self,
        model_home: str | Path | None = None,
        *,
        artifacts: tuple[LocalModelArtifact, ...] = CURATED_LOCAL_ARTIFACTS,
        downloader: DownloadFunction | None = None,
        artifact_support: ArtifactSupportFunction | None = None,
    ) -> None:
        self.model_home = Path(model_home) if model_home is not None else default_model_home()
        self.artifacts_dir = self.model_home / "artifacts"
        self.downloads_dir = self.model_home / ".downloads"
        self.index_path = self.model_home / "index.json"
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="geist-model")
        self._futures: dict[str, Future[Path]] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._verifying: set[str] = set()
        self._verified_files: dict[str, tuple[int, int, str]] = {}
        self._downloader = downloader
        self._artifact_support = artifact_support or local_artifact_supported
        self._artifacts = {artifact.id: artifact for artifact in artifacts}
        self._states: dict[str, dict[str, Any]] = {}
        self._load_index()

    def _load_index(self) -> None:
        try:
            payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError, TypeError):
            logger.warning("Ignoring invalid local-model index at %s", self.index_path)
            return

        for raw in payload.get("custom_artifacts", []):
            try:
                normalized = dict(raw)
                if isinstance(normalized.get("shards"), list):
                    normalized["shards"] = tuple(
                        LocalModelShard(**item) for item in normalized["shards"]
                    )
                if isinstance(normalized.get("components"), list):
                    normalized["components"] = tuple(
                        LocalModelComponent(**item) for item in normalized["components"]
                    )
                artifact = LocalModelArtifact(**normalized)
            except (TypeError, ValueError):
                logger.warning("Ignoring malformed custom local-model artifact")
                continue
            self._artifacts[artifact.id] = artifact
        states = payload.get("states")
        if isinstance(states, dict):
            self._states = {str(key): dict(value) for key, value in states.items()}
            for state in self._states.values():
                if state.get("status") in {"queued", "downloading", "importing"}:
                    state["status"] = "failed"
                    state["error"] = "Install was interrupted."
                elif state.get("status") == "cancelling":
                    state["status"] = "cancelled"
                    state["error"] = None

    def _save_index_locked(self) -> None:
        self.model_home.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "custom_artifacts": [
                asdict(artifact)
                for artifact in self._artifacts.values()
                if artifact.source == "imported"
            ],
            "states": self._states,
        }
        temporary = self.index_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temporary, self.index_path)

    @staticmethod
    def _is_sharded_gguf(artifact: LocalModelArtifact) -> bool:
        return artifact.format == "gguf" and bool(artifact.shards)

    @staticmethod
    def _validate_gguf_shards(artifact: LocalModelArtifact) -> tuple[LocalModelShard, ...]:
        shards = artifact.shards
        seen: set[str] = set()
        total_size = 0
        for shard in shards:
            safe_name = str(_safe_relative_filename(shard.filename))
            if safe_name != shard.filename or not safe_name.lower().endswith(".gguf"):
                raise ValueError(f"Unsafe GGUF shard filename for artifact {artifact.id}")
            if safe_name in seen:
                raise ValueError(f"Duplicate GGUF shard filename {safe_name} for {artifact.id}")
            if shard.size_bytes <= 0:
                raise ValueError(f"Invalid GGUF shard size for {artifact.id}: {safe_name}")
            seen.add(safe_name)
            total_size += shard.size_bytes
        if shards[0].filename != artifact.filename:
            raise ValueError(f"Primary GGUF filename does not match first shard for {artifact.id}")
        if artifact.supports_vision and (
            artifact.projector_filename not in seen
            or artifact.projector_filename == artifact.filename
        ):
            raise ValueError(f"Missing pinned GGUF vision projector for {artifact.id}")
        if artifact.size_bytes is not None and total_size != artifact.size_bytes:
            raise ValueError(
                f"Combined GGUF shard size {total_size} does not match expected "
                f"{artifact.size_bytes} for {artifact.id}"
            )
        return shards

    @classmethod
    def _shard_paths(
        cls,
        artifact: LocalModelArtifact,
        target: Path,
    ) -> list[tuple[LocalModelShard, Path]]:
        shards = cls._validate_gguf_shards(artifact)
        return [(shard, target.parent / shard.filename) for shard in shards]

    @staticmethod
    def _shard_cache_key(artifact: LocalModelArtifact, shard: LocalModelShard) -> str:
        return f"{artifact.id}:{shard.filename}"

    def _artifact_path(self, artifact: LocalModelArtifact) -> Path:
        filename = Path(artifact.filename).name
        if artifact.format in DIRECTORY_FORMATS:
            if filename != artifact.format:
                raise ValueError(f"Unsafe {artifact.format} directory for artifact {artifact.id}")
            target = self.artifacts_dir / _safe_component(artifact.id) / filename
            if artifact.validation_profile == "history_e5":
                self._check_encoder_path(target)
            return target
        if (
            filename != artifact.filename
            or "/" in filename
            or "\\" in filename
            or not filename.lower().endswith(".gguf")
        ):
            raise ValueError(f"Unsafe GGUF filename for artifact {artifact.id}")
        if self._is_sharded_gguf(artifact):
            self._validate_gguf_shards(artifact)
        return self.artifacts_dir / _safe_component(artifact.id) / filename

    def _partial_path(self, artifact: LocalModelArtifact) -> Path:
        if self._is_sharded_gguf(artifact):
            return self.downloads_dir / f"{_safe_component(artifact.id)}.partial.gguf-shards"
        suffix = (
            f"partial.{artifact.format}" if artifact.format in DIRECTORY_FORMATS else "partial.gguf"
        )
        partial = self.downloads_dir / f"{_safe_component(artifact.id)}.{suffix}"
        if artifact.validation_profile == "history_e5":
            self._check_encoder_path(partial)
        return partial

    def _check_encoder_path(self, target: Path) -> None:
        path = self.model_home
        if history_encoder.is_link(path):
            raise ValueError("Linked encoder storage is unavailable")
        for part in target.relative_to(self.model_home).parts:
            path = path / part
            if history_encoder.is_link(path):
                raise ValueError("Linked encoder storage is unavailable")

    @staticmethod
    def _existing_parent(path: Path) -> Path:
        candidate = path
        while not candidate.exists() and candidate != candidate.parent:
            candidate = candidate.parent
        return candidate

    def _require_download_capacity(self, artifact: LocalModelArtifact) -> None:
        if artifact.size_bytes is None:
            return
        partial = self._partial_path(artifact)
        downloaded = self._payload_size(partial) if partial.exists() else 0
        remaining = max(0, artifact.size_bytes - downloaded)
        required = remaining + DOWNLOAD_DISK_RESERVE_BYTES
        storage_root = self._existing_parent(self.model_home)
        available = shutil.disk_usage(storage_root).free
        if available < required:
            raise InsufficientStorageError(
                f"Not enough space to install {artifact.display_name}. "
                f"{_format_size(required)} needed; {_format_size(available)} available."
            )

    @classmethod
    def _artifact_exists(cls, artifact: LocalModelArtifact, path: Path) -> bool:
        if artifact.format in DIRECTORY_FORMATS:
            return path.is_dir()
        if cls._is_sharded_gguf(artifact):
            return all(shard_path.is_file() for _, shard_path in cls._shard_paths(artifact, path))
        return path.is_file()

    @classmethod
    def _has_any_artifact_files(cls, artifact: LocalModelArtifact, path: Path) -> bool:
        if cls._is_sharded_gguf(artifact):
            return any(shard_path.is_file() for _, shard_path in cls._shard_paths(artifact, path))
        return cls._artifact_exists(artifact, path)

    def _remove_artifact_target(self, artifact: LocalModelArtifact) -> None:
        target = self._artifact_path(artifact)
        if target.is_dir():
            shutil.rmtree(target)
        elif self._is_sharded_gguf(artifact):
            for shard, shard_path in self._shard_paths(artifact, target):
                shard_path.unlink(missing_ok=True)
                self._verified_files.pop(self._shard_cache_key(artifact, shard), None)
        else:
            target.unlink(missing_ok=True)
        self._verified_files.pop(artifact.id, None)
        with suppress(OSError):
            target.parent.rmdir()

    def _installed_artifact_error(
        self,
        artifact: LocalModelArtifact,
        target: Path,
    ) -> str | None:
        """Quickly detect persisted installation state that no longer matches disk."""

        if not self._artifact_exists(artifact, target):
            return f"Installed model files are missing from {target}."
        try:
            if artifact.format == "snapshot":
                self._verify_snapshot(artifact, target, verify_weights=False)
            elif artifact.format == "bundle":
                self._verify_bundle(artifact, target, verify_weights=False)
            elif self._is_sharded_gguf(artifact):
                for shard, shard_path in self._shard_paths(artifact, target):
                    if not shard_path.is_file():
                        return f"Missing GGUF shard {shard.filename}"
                    _validate_gguf(shard_path)
                    actual_size = shard_path.stat().st_size
                    if actual_size != shard.size_bytes:
                        return (
                            f"Local GGUF shard {shard.filename} size {actual_size} "
                            f"does not match expected {shard.size_bytes}"
                        )
            else:
                _validate_gguf(target)
                if artifact.size_bytes is not None and target.stat().st_size != artifact.size_bytes:
                    return (
                        f"Local GGUF size {target.stat().st_size} does not match expected "
                        f"{artifact.size_bytes}"
                    )
        except (OSError, ValueError) as error:
            return str(error)
        return None

    @staticmethod
    def _mark_not_installed(
        state: dict[str, Any],
        artifact: LocalModelArtifact,
    ) -> None:
        progress_uses_bytes = artifact.size_bytes is not None
        state.update(
            status="not_installed",
            bytes_downloaded=0,
            total_bytes=artifact.size_bytes,
            progress_unit="bytes" if progress_uses_bytes else "files",
            progress_completed=0,
            progress_total=artifact.size_bytes if progress_uses_bytes else None,
            sha256=None,
            path=None,
            error=None,
        )

    def _state_for_locked(self, artifact: LocalModelArtifact) -> dict[str, Any]:
        state = self._states.setdefault(
            artifact.id,
            {
                "status": "not_installed",
                "bytes_downloaded": 0,
                "total_bytes": artifact.size_bytes,
                "sha256": None,
                "error": None,
                "path": None,
            },
        )
        progress_uses_bytes = artifact.format != "snapshot" or artifact.size_bytes is not None
        state.setdefault("progress_unit", "bytes" if progress_uses_bytes else "files")
        state.setdefault("progress_completed", state.get("bytes_downloaded", 0))
        state.setdefault("progress_total", state.get("total_bytes"))
        target = self._artifact_path(artifact)
        if state.get("status") == "installed":
            mismatch = self._installed_artifact_error(artifact, target)
            if mismatch:
                self._mark_not_installed(state, artifact)
            else:
                state.update(path=str(target), error=None)
            return state
        if artifact.id in self._verifying:
            # An explicit download is already checking this untracked snapshot.
            return state
        if self._artifact_exists(artifact, target) and state.get("status") != "installed":
            if self._is_sharded_gguf(artifact):
                mismatch = self._installed_artifact_error(artifact, target)
                if mismatch:
                    self._mark_not_installed(state, artifact)
                else:
                    installed_size = self._artifact_payload_size(artifact, target)
                    state.update(
                        status="installed",
                        bytes_downloaded=installed_size,
                        total_bytes=installed_size,
                        progress_completed=installed_size,
                        progress_total=installed_size,
                        sha256=None,
                        path=str(target),
                        error=None,
                    )
                return state
            try:
                checksum = self._verify_artifact_file(artifact, target)
            except (OSError, ValueError):
                self._mark_not_installed(state, artifact)
            else:
                installed_size = self._artifact_payload_size(artifact, target)
                state.update(
                    status="installed",
                    bytes_downloaded=installed_size,
                    total_bytes=installed_size,
                    progress_completed=(
                        1 if artifact.format in DIRECTORY_FORMATS else installed_size
                    ),
                    progress_total=(1 if artifact.format in DIRECTORY_FORMATS else installed_size),
                    sha256=(None if artifact.format in DIRECTORY_FORMATS else checksum),
                    path=str(target),
                    error=None,
                )
        return state

    @staticmethod
    def _payload_size(path: Path) -> int:
        if path.is_file():
            return path.stat().st_size
        return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())

    @classmethod
    def _artifact_payload_size(cls, artifact: LocalModelArtifact, target: Path) -> int:
        if cls._is_sharded_gguf(artifact):
            return sum(
                shard_path.stat().st_size
                for _, shard_path in cls._shard_paths(artifact, target)
                if shard_path.is_file()
            )
        return cls._payload_size(target)

    def _verify_artifact_file(self, artifact: LocalModelArtifact, path: Path) -> str:
        """Validate the exact managed bytes before exposing them to inference."""

        if artifact.format == "snapshot":
            return self._verify_snapshot(artifact, path)
        if artifact.format == "bundle":
            return self._verify_bundle(artifact, path)
        if self._is_sharded_gguf(artifact):
            shard_paths = self._shard_paths(artifact, path)
            for shard, shard_path in shard_paths:
                if not shard_path.is_file():
                    raise ValueError(f"Missing GGUF shard {shard.filename}")
                _validate_gguf(shard_path)
                stats = shard_path.stat()
                if stats.st_size != shard.size_bytes:
                    raise ValueError(
                        f"Local GGUF shard {shard.filename} size {stats.st_size} "
                        f"does not match expected {shard.size_bytes}"
                    )
            first_checksum: str | None = None
            for shard, shard_path in shard_paths:
                cache_key = self._shard_cache_key(artifact, shard)
                checksum = self._file_sha256(cache_key, shard_path)
                if checksum.casefold() != shard.sha256.casefold():
                    self._verified_files.pop(cache_key, None)
                    raise ValueError(
                        f"Local GGUF shard {shard.filename} SHA-256 does not match the "
                        "managed artifact"
                    )
                if first_checksum is None:
                    first_checksum = checksum
            assert first_checksum is not None
            return first_checksum

        _validate_gguf(path)
        stats = path.stat()
        if artifact.size_bytes is not None and stats.st_size != artifact.size_bytes:
            raise ValueError(
                f"Local GGUF size {stats.st_size} does not match expected {artifact.size_bytes}"
            )

        checksum = self._file_sha256(artifact.id, path)
        if artifact.sha256 is not None and checksum.casefold() != artifact.sha256.casefold():
            self._verified_files.pop(artifact.id, None)
            raise ValueError("Local GGUF SHA-256 does not match the managed artifact")
        return checksum

    @staticmethod
    def _verify_snapshot(
        artifact: LocalModelArtifact,
        path: Path,
        *,
        verify_weights: bool = True,
        cancel: threading.Event | None = None,
    ) -> str:
        if not path.is_dir():
            raise ValueError("Managed MLX snapshot is not a directory")
        if artifact.validation_profile == "history_e5":
            history_encoder.verify_layout(path)
        manifest_path = path / ".geist-artifact.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError) as error:
            raise ValueError("Managed MLX snapshot is missing its completion manifest") from error
        if not isinstance(manifest, dict) or manifest.get("artifact_id") != artifact.id:
            raise ValueError("Managed MLX snapshot belongs to a different artifact")
        if artifact.revision and manifest.get("revision") != artifact.revision:
            raise ValueError("Managed MLX snapshot revision does not match the curated artifact")
        if artifact.validation_profile == "history_e5":
            try:
                history_encoder.verify_files(path, cancel, digests=verify_weights)
            except CancelledError:
                raise ModelDownloadCancelledError("Model download was cancelled") from None
        elif artifact.validation_profile == "qwen3_vl_mlx":
            # mlx-vlm loads every safetensors file it finds, including stale partials.
            if any(item.name not in _QWEN3_VL_MLX_FILES for item in path.glob("*.safetensors")):
                raise ValueError("Unexpected MLX vision weights")
            for name, (size, digest) in _QWEN3_VL_MLX_FILES.items():
                if cancel and cancel.is_set():
                    raise ModelDownloadCancelledError("Model download was cancelled")
                item = path / name
                if item.is_symlink() or not item.is_file() or item.stat().st_size != size:
                    raise ValueError(f"Missing or incomplete MLX vision file: {name}")
                if verify_weights and _sha256_file(item) != digest:
                    raise ValueError(f"MLX vision SHA-256 mismatch: {name}")
        elif artifact.validation_profile == "kokoro_tts_mlx":
            kokoro_required = (
                "config.json",
                "kokoro-v1_0.safetensors",
                "voices/af_heart.safetensors",
            )
            missing = [relative for relative in kokoro_required if not (path / relative).is_file()]
            if missing:
                raise ValueError("Managed Kokoro TTS snapshot is incomplete: " + ", ".join(missing))
            if artifact.primary_weight:
                primary_weight = path / _safe_relative_path(artifact.primary_weight)
                primary_size = primary_weight.stat().st_size
                if (
                    artifact.primary_weight_size_bytes is not None
                    and primary_size != artifact.primary_weight_size_bytes
                ):
                    raise ValueError("Managed Kokoro TTS primary weight has an unexpected size")
                if (
                    verify_weights
                    and artifact.primary_weight_sha256
                    and (
                        _sha256_file(primary_weight).casefold()
                        != artifact.primary_weight_sha256.casefold()
                    )
                ):
                    raise ValueError(
                        "Managed Kokoro TTS primary weight failed SHA-256 verification"
                    )
        elif artifact.validation_profile == "qwen_tts_mlx":
            qwen_required = (
                "config.json",
                "model.safetensors",
                "vocab.json",
                "merges.txt",
                "speech_tokenizer/config.json",
                "speech_tokenizer/model.safetensors",
            )
            missing = [relative for relative in qwen_required if not (path / relative).is_file()]
            if missing:
                raise ValueError("Managed Qwen TTS snapshot is incomplete: " + ", ".join(missing))
            if artifact.primary_weight:
                primary_weight = path / _safe_relative_path(artifact.primary_weight)
                primary_size = primary_weight.stat().st_size
                if (
                    artifact.primary_weight_size_bytes is not None
                    and primary_size != artifact.primary_weight_size_bytes
                ):
                    raise ValueError("Managed Qwen TTS primary weight has an unexpected size")
                if (
                    verify_weights
                    and artifact.primary_weight_sha256
                    and (
                        _sha256_file(primary_weight).casefold()
                        != artifact.primary_weight_sha256.casefold()
                    )
                ):
                    raise ValueError("Managed Qwen TTS primary weight failed SHA-256 verification")
        elif artifact.validation_profile == "whisper_stt_transformers":
            whisper_required = (
                "config.json",
                "preprocessor_config.json",
                "model.safetensors",
            )
            missing = [relative for relative in whisper_required if not (path / relative).is_file()]
            if missing:
                raise ValueError(
                    "Managed local Whisper STT snapshot is incomplete: " + ", ".join(missing)
                )
            if not ((path / "tokenizer.json").is_file() or (path / "vocab.json").is_file()):
                raise ValueError("Managed local Whisper STT snapshot is missing tokenizer files")
            if artifact.primary_weight:
                primary_weight = path / _safe_relative_path(artifact.primary_weight)
                primary_size = primary_weight.stat().st_size
                if (
                    artifact.primary_weight_size_bytes is not None
                    and primary_size != artifact.primary_weight_size_bytes
                ):
                    raise ValueError(
                        "Managed local Whisper STT primary weight has an unexpected size"
                    )
                if (
                    verify_weights
                    and artifact.primary_weight_sha256
                    and (
                        _sha256_file(primary_weight).casefold()
                        != artifact.primary_weight_sha256.casefold()
                    )
                ):
                    raise ValueError(
                        "Managed local Whisper STT primary weight failed SHA-256 verification"
                    )
        else:
            if not (path / "config.json").is_file():
                raise ValueError("Managed MLX snapshot is missing config.json")
            if not ((path / "tokenizer.json").is_file() or (path / "tokenizer.model").is_file()):
                raise ValueError("Managed MLX snapshot is missing tokenizer files")
            if not any(path.glob("*.safetensors")):
                raise ValueError("Managed MLX snapshot is missing safetensors weights")
        return str(manifest.get("revision") or artifact.revision or "snapshot")

    def _file_sha256(self, cache_key: str, path: Path) -> str:
        """Hash a file once per (mtime, size) fingerprint."""
        stats = path.stat()
        fingerprint = (stats.st_mtime_ns, stats.st_size)
        cached = self._verified_files.get(cache_key)
        if cached is not None and cached[:2] == fingerprint:
            return cached[2]
        checksum = _sha256_file(path)
        self._verified_files[cache_key] = (*fingerprint, checksum)
        return checksum

    @staticmethod
    def _component_cache_key(artifact: LocalModelArtifact, component: LocalModelComponent) -> str:
        return f"{artifact.id}-{component.id}"

    def _verify_bundle(
        self, artifact: LocalModelArtifact, path: Path, *, verify_weights: bool = True
    ) -> str:
        if not path.is_dir():
            raise ValueError("Managed voice bundle is not a directory")
        manifest_path = path / ".geist-artifact.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError) as error:
            raise ValueError("Managed voice bundle is missing its completion manifest") from error
        if manifest.get("artifact_id") != artifact.id:
            raise ValueError("Managed voice bundle belongs to a different artifact")

        recorded_components = manifest.get("components")
        expected_components = [
            {"id": component.id, "revision": component.revision}
            for component in artifact.components
        ]
        if recorded_components != expected_components:
            raise ValueError("Managed voice bundle component revisions do not match")

        for component in artifact.components:
            destination = path / _safe_relative_directory(component.destination)
            if component.filename:
                component_path = destination / _safe_relative_filename(component.filename)
                _validate_gguf(component_path)
                stats = component_path.stat()
                if component.size_bytes is not None and stats.st_size != component.size_bytes:
                    raise ValueError(f"Voice component {component.id} has an unexpected size")
                if (
                    verify_weights
                    and component.sha256
                    and self._file_sha256(
                        self._component_cache_key(artifact, component), component_path
                    ).casefold()
                    != component.sha256.casefold()
                ):
                    raise ValueError(f"Voice component {component.id} failed SHA-256 verification")
            for relative in component.required_files:
                if not (destination / _safe_relative_path(relative)).is_file():
                    raise ValueError(
                        f"Voice component {component.id} is missing required file {relative}"
                    )
        return "bundle"

    def list_artifacts(
        self,
        model_id: str | None = None,
        modality: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            result = []
            selected_artifacts = []
            state_changed = False
            for artifact in self._artifacts.values():
                if model_id is not None and artifact.model_id != model_id:
                    continue
                if modality is not None and artifact.modality != modality:
                    continue
                selected_artifacts.append(artifact)
                previous_state = dict(self._states.get(artifact.id, {}))
                state = self._state_for_locked(artifact)
                state_changed = state_changed or (
                    state != previous_state
                    and (bool(previous_state) or state.get("status") != "not_installed")
                )
                result.append(
                    {
                        **asdict(artifact),
                        **dict(state),
                        "supported": self._artifact_support(artifact),
                    }
                )
            if state_changed:
                try:
                    self._save_index_locked()
                except OSError:
                    logger.warning("Could not persist reconciled local-model state", exc_info=True)
        for artifact, item in zip(selected_artifacts, result, strict=True):
            runtime_ready, runtime_detail = local_artifact_runtime_status(artifact)
            item.update(runtime_ready=runtime_ready, runtime_detail=runtime_detail)
        return result

    def get_artifact(self, artifact_id: str) -> LocalModelArtifact:
        try:
            return self._artifacts[artifact_id]
        except KeyError as error:
            raise KeyError(f"Unknown local model artifact: {artifact_id}") from error

    def status(self, artifact_id: str) -> dict[str, Any]:
        with self._lock:
            artifact = self.get_artifact(artifact_id)
            previous_state = dict(self._states.get(artifact.id, {}))
            state = self._state_for_locked(artifact)
            if state != previous_state and (
                previous_state or state.get("status") != "not_installed"
            ):
                try:
                    self._save_index_locked()
                except OSError:
                    logger.warning("Could not persist reconciled local-model state", exc_info=True)
            result = {
                **asdict(artifact),
                **dict(state),
                "supported": self._artifact_support(artifact),
            }
        runtime_ready, runtime_detail = local_artifact_runtime_status(artifact)
        result.update(runtime_ready=runtime_ready, runtime_detail=runtime_detail)
        return result

    def find_artifact(self, model_or_artifact_id: str) -> LocalModelArtifact:
        with self._lock:
            direct = self._artifacts.get(model_or_artifact_id)
            if direct is not None:
                return direct
            matches = [
                artifact
                for artifact in self._artifacts.values()
                if artifact.model_id.casefold() == model_or_artifact_id.casefold()
                or artifact.model_id.rsplit("/", 1)[-1].casefold()
                == model_or_artifact_id.casefold()
            ]
            if not matches:
                raise KeyError(
                    f"No managed local artifact is available for {model_or_artifact_id}. "
                    "Download a supported curated model first."
                )
            supported = [artifact for artifact in matches if self._artifact_support(artifact)]
            installed = [
                artifact
                for artifact in matches
                if self._state_for_locked(artifact).get("status") == "installed"
            ]
            installed_supported = [artifact for artifact in installed if artifact in supported]
            if installed_supported:
                return installed_supported[0]
            if supported:
                return supported[0]
            return (installed or matches)[0]

    def request_download(self, artifact_id: str) -> dict[str, Any]:
        with self._lock:
            if artifact_id in self._verifying:
                raise RuntimeError("Wait for model verification to finish")
            artifact = self.get_artifact(artifact_id)
            self._require_supported(artifact)
            state = self._state_for_locked(artifact)
            if state.get("status") == "installed":
                return {**asdict(artifact), **dict(state)}
            another_download = next(
                (
                    active_artifact_id
                    for active_artifact_id, future in self._futures.items()
                    if active_artifact_id != artifact_id and not future.done()
                ),
                None,
            )
            if another_download is not None:
                raise RuntimeError("Another model is already installing.")
            target = self._artifact_path(artifact)
            if self._has_any_artifact_files(artifact, target):
                try:
                    self._remove_artifact_target(artifact)
                except OSError as error:
                    raise ValueError(f"Could not clear invalid model files: {error}") from error
            self._require_download_capacity(artifact)
            future = self._futures.get(artifact_id)
            if future is None or future.done():
                self._cancel_events.setdefault(artifact_id, threading.Event()).clear()
                progress_uses_bytes = artifact.size_bytes is not None
                state.update(
                    status="queued",
                    progress_unit="bytes" if progress_uses_bytes else "files",
                    progress_completed=(
                        state.get("bytes_downloaded", 0) if progress_uses_bytes else 0
                    ),
                    progress_total=artifact.size_bytes if progress_uses_bytes else None,
                    error=None,
                )
                self._save_index_locked()
                self._futures[artifact_id] = self._executor.submit(
                    self.download_artifact, artifact_id
                )
            return {**asdict(artifact), **dict(state)}

    def cancel_download(self, artifact_id: str) -> dict[str, Any]:
        with self._lock:
            artifact = self.get_artifact(artifact_id)
            state = self._state_for_locked(artifact)
            if state.get("status") not in {"queued", "downloading"}:
                return {**asdict(artifact), **dict(state)}
            self._cancel_events.setdefault(artifact_id, threading.Event()).set()
            future = self._futures.get(artifact_id)
            if future is not None:
                future.cancel()
            state.update(
                status=("cancelling" if future is not None and not future.done() else "cancelled"),
                error=None,
            )
            self._save_index_locked()
            return {**asdict(artifact), **dict(state)}

    def download_artifact(self, artifact_id: str) -> Path:
        artifact = self.get_artifact(artifact_id)
        self._require_supported(artifact)
        if artifact.format == "snapshot":
            return self._download_snapshot_artifact(artifact)
        if artifact.format == "bundle":
            return self._download_bundle_artifact(artifact)
        if self._is_sharded_gguf(artifact):
            return self._download_sharded_gguf_artifact(artifact)
        target = self._artifact_path(artifact)
        self.downloads_dir.mkdir(parents=True, exist_ok=True)
        temporary = self._partial_path(artifact)
        if (
            temporary.is_file()
            and artifact.size_bytes is not None
            and temporary.stat().st_size > artifact.size_bytes
        ):
            temporary.unlink()
        partial_size = temporary.stat().st_size if temporary.is_file() else 0
        with self._lock:
            state = self._state_for_locked(artifact)
            if state.get("status") == "installed" and target.is_file():
                return target
            state.update(
                status="downloading",
                bytes_downloaded=partial_size,
                total_bytes=artifact.size_bytes,
                progress_unit="bytes",
                progress_completed=partial_size,
                progress_total=artifact.size_bytes,
                error=None,
                path=None,
            )
            self._save_index_locked()

        download_complete = False

        def progress(downloaded: int, total: int | None) -> None:
            with self._lock:
                cancel_event = self._cancel_events.setdefault(artifact.id, threading.Event())
                if cancel_event.is_set():
                    raise ModelDownloadCancelledError("Model download was cancelled")
                state = self._state_for_locked(artifact)
                state["bytes_downloaded"] = downloaded
                state["progress_completed"] = downloaded
                if total is not None:
                    state["total_bytes"] = total
                    state["progress_total"] = total
                # Persist progress at useful checkpoints without rewriting the
                # index for every small network chunk.
                if downloaded == total or downloaded % (16 * 1024 * 1024) < COPY_CHUNK_SIZE:
                    self._save_index_locked()

        try:
            self._require_download_capacity(artifact)
            progress(partial_size, artifact.size_bytes)
            if artifact.size_bytes is None or partial_size != artifact.size_bytes:
                self._run_downloader(artifact, temporary, progress)
            if self._cancel_events.setdefault(artifact.id, threading.Event()).is_set():
                raise ModelDownloadCancelledError("Model download was cancelled")
            download_complete = True
            _validate_gguf(temporary)
            actual_size = temporary.stat().st_size
            if artifact.size_bytes is not None and actual_size != artifact.size_bytes:
                raise ValueError(
                    f"Downloaded size {actual_size} does not match expected {artifact.size_bytes}"
                )
            actual_sha256 = _sha256_file(temporary)
            if (
                artifact.sha256 is not None
                and actual_sha256.casefold() != artifact.sha256.casefold()
            ):
                raise ValueError("Downloaded GGUF SHA-256 does not match the curated artifact")

            with self._lock:
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(temporary, target)
                target_stats = target.stat()
                self._verified_files[artifact.id] = (
                    target_stats.st_mtime_ns,
                    target_stats.st_size,
                    actual_sha256,
                )
                state = self._states[artifact.id]
                state.update(
                    status="installed",
                    bytes_downloaded=actual_size,
                    total_bytes=actual_size,
                    progress_unit="bytes",
                    progress_completed=actual_size,
                    progress_total=actual_size,
                    sha256=actual_sha256,
                    path=str(target),
                    error=None,
                )
                self._save_index_locked()
            return target
        except Exception as error:
            with self._lock:
                state = self._state_for_locked(artifact)
                cancelled = isinstance(error, ModelDownloadCancelledError)
                state.update(
                    status="cancelled" if cancelled else "failed",
                    bytes_downloaded=(temporary.stat().st_size if temporary.is_file() else 0),
                    error=None if cancelled else self._download_error_message(error),
                    path=None,
                )
                self._save_index_locked()
            # Network/interruption failures intentionally retain the partial so
            # the next curated download can resume with an HTTP Range request.
            # Completed-but-invalid artifacts are never retained.
            if download_complete:
                temporary.unlink(missing_ok=True)
            raise

    def _download_sharded_gguf_artifact(self, artifact: LocalModelArtifact) -> Path:
        shards = self._validate_gguf_shards(artifact)
        target = self._artifact_path(artifact)
        self.downloads_dir.mkdir(parents=True, exist_ok=True)
        temporary = self._partial_path(artifact)
        temporary.mkdir(parents=True, exist_ok=True)
        total_bytes = artifact.size_bytes or sum(shard.size_bytes for shard in shards)
        partial_size = self._payload_size(temporary)
        with self._lock:
            state = self._state_for_locked(artifact)
            if (
                state.get("status") == "installed"
                and self._installed_artifact_error(artifact, target) is None
            ):
                return target
            state.update(
                status="downloading",
                bytes_downloaded=partial_size,
                total_bytes=total_bytes,
                progress_unit="bytes",
                progress_completed=partial_size,
                progress_total=total_bytes,
                error=None,
                path=None,
            )
            self._save_index_locked()

        def progress(downloaded: int, total: int | None) -> None:
            with self._lock:
                cancel_event = self._cancel_events.setdefault(artifact.id, threading.Event())
                if cancel_event.is_set():
                    raise ModelDownloadCancelledError("Model download was cancelled")
                state = self._state_for_locked(artifact)
                state["bytes_downloaded"] = downloaded
                state["progress_completed"] = downloaded
                if total is not None:
                    state["total_bytes"] = total
                    state["progress_total"] = total
                if downloaded == total or downloaded % (16 * 1024 * 1024) < COPY_CHUNK_SIZE:
                    self._save_index_locked()

        def verify_shard_file(shard: LocalModelShard, shard_path: Path) -> str:
            if not shard_path.is_file():
                raise ValueError(f"Downloaded GGUF shard is missing: {shard.filename}")
            _validate_gguf(shard_path)
            actual_size = shard_path.stat().st_size
            if actual_size != shard.size_bytes:
                raise ValueError(
                    f"Downloaded GGUF shard {shard.filename} size {actual_size} "
                    f"does not match expected {shard.size_bytes}"
                )
            cache_key = self._shard_cache_key(artifact, shard)
            actual_sha256 = self._file_sha256(cache_key, shard_path)
            if actual_sha256.casefold() != shard.sha256.casefold():
                self._verified_files.pop(cache_key, None)
                raise ValueError(
                    f"Downloaded GGUF shard {shard.filename} SHA-256 does not match "
                    "the curated artifact"
                )
            return actual_sha256

        try:
            self._require_download_capacity(artifact)
            progress(min(partial_size, total_bytes), total_bytes)
            verified_shards: list[tuple[LocalModelShard, Path, str]] = []
            cancel = self._cancel_events.setdefault(artifact.id, threading.Event())
            if self._downloader is not None:
                self._downloader(artifact, temporary, progress)
                if cancel.is_set():
                    raise ModelDownloadCancelledError("Model download was cancelled")
                for shard in shards:
                    shard_partial = temporary / shard.filename
                    try:
                        actual_sha256 = verify_shard_file(shard, shard_partial)
                    except (OSError, ValueError):
                        shard_partial.unlink(missing_ok=True)
                        raise
                    verified_shards.append((shard, shard_partial, actual_sha256))
            else:
                completed_bytes = 0
                for shard in shards:
                    shard_partial = temporary / shard.filename
                    if shard_partial.is_file():
                        existing_size = shard_partial.stat().st_size
                        if existing_size > shard.size_bytes:
                            shard_partial.unlink()
                        elif existing_size == shard.size_bytes:
                            try:
                                existing_sha = verify_shard_file(shard, shard_partial)
                            except (OSError, ValueError):
                                shard_partial.unlink(missing_ok=True)
                            else:
                                verified_shards.append((shard, shard_partial, existing_sha))
                                completed_bytes += shard.size_bytes
                                staged_bytes = min(
                                    max(completed_bytes, self._payload_size(temporary)),
                                    total_bytes,
                                )
                                progress(staged_bytes, total_bytes)
                                continue
                    shard_artifact = LocalModelArtifact(
                        id=self._shard_cache_key(artifact, shard),
                        model_id=artifact.model_id,
                        display_name=f"{artifact.display_name}: {shard.filename}",
                        format="gguf",
                        backend=artifact.backend,
                        filename=shard.filename,
                        repo_id=artifact.repo_id,
                        revision=artifact.revision,
                        sha256=shard.sha256,
                        size_bytes=shard.size_bytes,
                    )

                    def shard_progress(
                        shard_downloaded: int,
                        _shard_total: int | None,
                        offset: int = completed_bytes,
                    ) -> None:
                        progress(min(offset + shard_downloaded, total_bytes), total_bytes)

                    self._download_hugging_face_artifact(
                        shard_artifact,
                        shard_partial,
                        shard_progress,
                    )
                    if cancel.is_set():
                        raise ModelDownloadCancelledError("Model download was cancelled")
                    try:
                        actual_sha256 = verify_shard_file(shard, shard_partial)
                    except (OSError, ValueError):
                        shard_partial.unlink(missing_ok=True)
                        raise
                    verified_shards.append((shard, shard_partial, actual_sha256))
                    completed_bytes += shard.size_bytes
                    staged_bytes = min(
                        max(completed_bytes, self._payload_size(temporary)),
                        total_bytes,
                    )
                    progress(staged_bytes, total_bytes)

            expected_filenames = {shard.filename for shard in shards}
            for entry in list(temporary.iterdir()):
                if entry.name not in expected_filenames:
                    if entry.is_dir():
                        shutil.rmtree(entry)
                    else:
                        entry.unlink(missing_ok=True)

            with self._lock:
                if cancel.is_set():
                    raise ModelDownloadCancelledError("Model download was cancelled")
                target.parent.parent.mkdir(parents=True, exist_ok=True)
                if target.parent.exists():
                    shutil.rmtree(target.parent)
                os.replace(temporary, target.parent)
                for shard, _, actual_sha256 in verified_shards:
                    shard_target = target.parent / shard.filename
                    shard_stats = shard_target.stat()
                    self._verified_files[self._shard_cache_key(artifact, shard)] = (
                        shard_stats.st_mtime_ns,
                        shard_stats.st_size,
                        actual_sha256,
                    )
                actual_total = sum(shard.size_bytes for shard in shards)
                first_sha256 = verified_shards[0][2]
                state = self._states[artifact.id]
                state.update(
                    status="installed",
                    bytes_downloaded=actual_total,
                    total_bytes=actual_total,
                    progress_unit="bytes",
                    progress_completed=actual_total,
                    progress_total=actual_total,
                    sha256=first_sha256,
                    path=str(target),
                    error=None,
                )
                self._save_index_locked()
            return target
        except Exception as error:
            with self._lock:
                state = self._state_for_locked(artifact)
                cancelled = isinstance(error, ModelDownloadCancelledError)
                state.update(
                    status="cancelled" if cancelled else "failed",
                    bytes_downloaded=(self._payload_size(temporary) if temporary.exists() else 0),
                    error=None if cancelled else self._download_error_message(error),
                    path=None,
                )
                self._save_index_locked()
            raise

    def _verify_existing_encoder(self, artifact: LocalModelArtifact, target: Path) -> Path:
        with self._lock:
            if artifact.id in self._verifying:
                raise RuntimeError("Wait for model verification to finish")
            self._verifying.add(artifact.id)
        try:
            self._verify_snapshot(artifact, target)
            size = self._payload_size(target)
            with self._lock:
                state = self._states.setdefault(artifact.id, {})
                state.update(
                    status="installed",
                    path=str(target),
                    error=None,
                    sha256=None,
                    bytes_downloaded=size,
                    total_bytes=size,
                    progress_unit="bytes",
                    progress_completed=size,
                    progress_total=size,
                )
                self._save_index_locked()
            return target
        except (OSError, ValueError):
            with self._lock:
                self._mark_not_installed(self._states.setdefault(artifact.id, {}), artifact)
                self._save_index_locked()
            raise
        finally:
            with self._lock:
                self._verifying.discard(artifact.id)

    def _download_snapshot_artifact(self, artifact: LocalModelArtifact) -> Path:
        target = self._artifact_path(artifact)
        self.downloads_dir.mkdir(parents=True, exist_ok=True)
        temporary = self._partial_path(artifact)
        temporary.mkdir(parents=True, exist_ok=True)
        if artifact.validation_profile == "history_e5":
            if target.is_dir():
                return self._verify_existing_encoder(artifact, target)
            try:
                history_encoder.prepare_download(temporary)
            except history_encoder.EncoderUnavailableError as error:
                with self._lock:
                    state = self._state_for_locked(artifact)
                    state.update(status="failed", error=str(error))
                    self._save_index_locked()
                raise
        partial_size = self._payload_size(temporary)
        with self._lock:
            state = self._state_for_locked(artifact)
            if state.get("status") == "installed" and target.is_dir():
                return target
            state.update(
                status="downloading",
                bytes_downloaded=partial_size,
                total_bytes=artifact.size_bytes,
                progress_unit="bytes" if artifact.size_bytes is not None else "files",
                progress_completed=partial_size if artifact.size_bytes is not None else 0,
                progress_total=artifact.size_bytes,
                error=None,
                path=None,
            )
            self._save_index_locked()

        def progress(completed: int, total: int | None) -> None:
            with self._lock:
                cancel_event = self._cancel_events.setdefault(artifact.id, threading.Event())
                if cancel_event.is_set():
                    raise ModelDownloadCancelledError("Model download was cancelled")
                state = self._state_for_locked(artifact)
                downloaded = self._payload_size(temporary)
                if artifact.size_bytes is not None:
                    state.update(
                        bytes_downloaded=downloaded,
                        total_bytes=artifact.size_bytes,
                        progress_unit="bytes",
                        progress_completed=downloaded,
                        progress_total=artifact.size_bytes,
                    )
                else:
                    state.update(
                        bytes_downloaded=downloaded,
                        progress_unit="files",
                        progress_completed=completed,
                        progress_total=total,
                    )
                self._save_index_locked()

        completed = False
        try:
            self._require_download_capacity(artifact)
            progress(0, None)
            self._run_downloader(artifact, temporary, progress)
            cancel = self._cancel_events.setdefault(artifact.id, threading.Event())
            if cancel.is_set():
                raise ModelDownloadCancelledError("Model download was cancelled")
            completed = True
            if artifact.validation_profile == "history_e5":
                history_encoder.verify_layout(temporary)
            self._write_directory_manifest(artifact, temporary)
            self._verify_snapshot(artifact, temporary, cancel=cancel)
            target.parent.mkdir(parents=True, exist_ok=True)
            installed_size = self._payload_size(temporary)
            with self._lock:
                # Cancellation and publication are mutually exclusive, even after the last digest.
                if cancel.is_set():
                    raise ModelDownloadCancelledError("Model download was cancelled")
                if target.exists():
                    shutil.rmtree(target)
                os.replace(temporary, target)
                state = self._states[artifact.id]
                final_total = state.get("progress_total") or state.get("progress_completed") or 1
                progress_uses_bytes = artifact.size_bytes is not None
                state.update(
                    status="installed",
                    bytes_downloaded=installed_size,
                    total_bytes=installed_size,
                    progress_unit="bytes" if progress_uses_bytes else "files",
                    progress_completed=installed_size if progress_uses_bytes else final_total,
                    progress_total=installed_size if progress_uses_bytes else final_total,
                    sha256=None,
                    path=str(target),
                    error=None,
                )
                self._save_index_locked()
            return target
        except Exception as error:
            with self._lock:
                state = self._state_for_locked(artifact)
                cancelled = isinstance(error, ModelDownloadCancelledError)
                state.update(
                    status="cancelled" if cancelled else "failed",
                    bytes_downloaded=(self._payload_size(temporary) if temporary.exists() else 0),
                    error=None if cancelled else self._snapshot_error_message(artifact, error),
                    path=None,
                )
                self._save_index_locked()
            if completed and not cancelled:
                shutil.rmtree(temporary, ignore_errors=True)
            raise

    def _download_bundle_artifact(self, artifact: LocalModelArtifact) -> Path:
        target = self._artifact_path(artifact)
        self.downloads_dir.mkdir(parents=True, exist_ok=True)
        temporary = self._partial_path(artifact)
        temporary.mkdir(parents=True, exist_ok=True)
        with self._lock:
            state = self._state_for_locked(artifact)
            if state.get("status") == "installed" and target.is_dir():
                return target
            state.update(
                status="downloading",
                bytes_downloaded=self._payload_size(temporary),
                total_bytes=artifact.size_bytes,
                progress_unit="files",
                progress_completed=0,
                progress_total=len(artifact.components),
                error=None,
                path=None,
            )
            self._save_index_locked()

        def progress(completed: int, total: int | None) -> None:
            with self._lock:
                cancel_event = self._cancel_events.setdefault(artifact.id, threading.Event())
                if cancel_event.is_set():
                    raise ModelDownloadCancelledError("Model download was cancelled")
                state = self._state_for_locked(artifact)
                state.update(
                    bytes_downloaded=self._payload_size(temporary),
                    progress_unit="files",
                    progress_completed=completed,
                    progress_total=total,
                )
                self._save_index_locked()

        completed_download = False
        try:
            if self._downloader is not None:
                self._downloader(artifact, temporary, progress)
            else:
                total = len(artifact.components)
                for index, component in enumerate(artifact.components):
                    progress(index, total)
                    self._download_bundle_component(artifact, component, temporary)
                    progress(index + 1, total)
            completed_download = True
            self._write_directory_manifest(artifact, temporary)
            self._verify_bundle(artifact, temporary)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                shutil.rmtree(target)
            os.replace(temporary, target)
            installed_size = self._payload_size(target)
            with self._lock:
                state = self._state_for_locked(artifact)
                state.update(
                    status="installed",
                    bytes_downloaded=installed_size,
                    total_bytes=installed_size,
                    progress_unit="files",
                    progress_completed=len(artifact.components),
                    progress_total=len(artifact.components),
                    sha256=None,
                    path=str(target),
                    error=None,
                )
                self._save_index_locked()
            return target
        except Exception as error:
            with self._lock:
                state = self._state_for_locked(artifact)
                cancelled = isinstance(error, ModelDownloadCancelledError)
                state.update(
                    status="cancelled" if cancelled else "failed",
                    bytes_downloaded=self._payload_size(temporary),
                    error=None if cancelled else str(error),
                    path=None,
                )
                self._save_index_locked()
            if completed_download:
                shutil.rmtree(temporary, ignore_errors=True)
            raise

    def _download_bundle_component(
        self,
        artifact: LocalModelArtifact,
        component: LocalModelComponent,
        bundle_root: Path,
    ) -> None:
        destination = bundle_root / _safe_relative_directory(component.destination)
        destination.mkdir(parents=True, exist_ok=True)
        if component.filename:
            filename = str(_safe_relative_filename(component.filename))
            target = destination / filename
            if target.is_file() and component.size_bytes is not None:
                size = target.stat().st_size
                if size == component.size_bytes and (
                    component.sha256 is None
                    or self._file_sha256(
                        self._component_cache_key(artifact, component), target
                    ).casefold()
                    == component.sha256.casefold()
                ):
                    return
                if size >= component.size_bytes:
                    target.unlink()
            component_artifact = LocalModelArtifact(
                id=self._component_cache_key(artifact, component),
                model_id=artifact.model_id,
                display_name=f"{artifact.display_name}: {component.id}",
                format="gguf",
                backend=artifact.backend,
                filename=filename,
                repo_id=component.repo_id,
                revision=component.revision,
                sha256=component.sha256,
                size_bytes=component.size_bytes,
            )

            def component_progress(_downloaded: int, _total: int | None) -> None:
                if self._cancel_events.setdefault(artifact.id, threading.Event()).is_set():
                    raise ModelDownloadCancelledError("Model download was cancelled")

            self._download_hugging_face_artifact(
                component_artifact,
                destination / filename,
                component_progress,
            )
            return

        from huggingface_hub import snapshot_download
        from tqdm.auto import tqdm

        manager = self

        class ComponentProgress(tqdm):
            def update(self, n=1):
                if manager._cancel_events.setdefault(artifact.id, threading.Event()).is_set():
                    raise ModelDownloadCancelledError("Model download was cancelled")
                if self.disable:
                    self.n += n
                    return None
                return super().update(n)

        token = _resolve_hugging_face_token()
        snapshot_download(
            repo_id=component.repo_id,
            revision=component.revision,
            token=token,
            local_dir=str(destination),
            allow_patterns=list(component.allow_patterns or ()),
            max_workers=1,
            tqdm_class=ComponentProgress,
        )

    @staticmethod
    def _write_directory_manifest(artifact: LocalModelArtifact, target: Path) -> None:
        manifest = {
            "version": 1,
            "artifact_id": artifact.id,
            "repo_id": artifact.repo_id,
            "revision": artifact.revision,
            "components": [
                {"id": component.id, "revision": component.revision}
                for component in artifact.components
            ],
        }
        manifest_path = target / ".geist-artifact.json"
        temporary = manifest_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temporary, manifest_path)

    @staticmethod
    def _snapshot_error_message(artifact: LocalModelArtifact, error: Exception) -> str:
        message = LocalModelManager._download_error_message(error)
        if artifact.requires_auth and any(
            marker in message.casefold()
            for marker in ("401", "403", "gated", "unauthorized", "forbidden")
        ):
            return (
                "This gated model requires accepted Hugging Face access and a configured "
                "Hugging Face token in Settings (or HF_TOKEN / HUGGING_FACE_HUB_TOKEN). " + message
            )
        return message

    @staticmethod
    def _download_error_message(error: Exception) -> str:
        if isinstance(error, OSError) and error.errno == errno.ENOSPC:
            return "Not enough space to finish installing this model."
        return str(error)

    def remove_artifact(self, artifact_id: str) -> dict[str, Any]:
        """Remove managed weights without following paths outside the model store."""

        with self._lock:
            if artifact_id in self._verifying:
                raise RuntimeError("Wait for model verification to finish")
            artifact = self.get_artifact(artifact_id)
            state = self._state_for_locked(artifact)
            if state.get("status") in {"queued", "downloading"}:
                raise RuntimeError("Cancel the model download before removing the artifact")
            future = self._futures.get(artifact_id)
            if future is not None and not future.done():
                raise RuntimeError("Wait for the model download to finish cancelling")

            partial = self._partial_path(artifact)
            self._remove_artifact_target(artifact)

            if partial.is_dir():
                shutil.rmtree(partial)
            else:
                partial.unlink(missing_ok=True)
            self._cancel_events.pop(artifact.id, None)
            self._futures.pop(artifact.id, None)

            if artifact.source == "imported":
                self._artifacts.pop(artifact.id, None)
                self._states.pop(artifact.id, None)
                result = {**asdict(artifact), "status": "removed"}
            else:
                self._mark_not_installed(state, artifact)
                result = {**asdict(artifact), **dict(state)}
            self._save_index_locked()
            return result

    def ensure_artifact(self, model_or_artifact_id: str) -> tuple[LocalModelArtifact, Path]:
        artifact = self.find_artifact(model_or_artifact_id)
        return artifact, self.download_artifact(artifact.id)

    def require_installed(self, model_or_artifact_id: str) -> tuple[LocalModelArtifact, Path]:
        """Resolve an installed artifact without silently starting a large download."""

        artifact = self.find_artifact(model_or_artifact_id)
        self._require_supported(artifact)
        status = self.status(artifact.id)
        path_value = status.get("path")
        if status.get("status") != "installed" or not path_value:
            if status.get("error"):
                raise RuntimeError(
                    f"Installed local model {artifact.display_name} failed verification: "
                    f"{status['error']}"
                )
            raise RuntimeError(
                f"Local model {artifact.display_name} is not installed. "
                f"Download artifact {artifact.id} explicitly from the Models page or "
                "local-model download API before starting inference."
            )
        path = Path(str(path_value))
        try:
            checksum = self._verify_artifact_file(artifact, path)
        except (OSError, ValueError) as error:
            with self._lock:
                state = self._state_for_locked(artifact)
                self._mark_not_installed(state, artifact)
                self._save_index_locked()
            raise RuntimeError(
                f"Installed local model {artifact.display_name} failed verification: {error}"
            ) from error
        with self._lock:
            state = self._state_for_locked(artifact)
            if artifact.format not in DIRECTORY_FORMATS and state.get("sha256") != checksum:
                state["sha256"] = checksum
                self._save_index_locked()
        return artifact, path

    def import_file(
        self,
        source_path: str | Path,
        *,
        model_id: str | None = None,
        display_name: str | None = None,
    ) -> dict[str, Any]:
        source = Path(source_path).expanduser().resolve(strict=True)
        if not source.is_file():
            raise ValueError("Imported GGUF path must be a regular file")
        with source.open("rb") as model_file:
            return self.import_stream(
                model_file,
                source.name,
                model_id=model_id,
                display_name=display_name,
            )

    def import_stream(
        self,
        source: BinaryIO,
        filename: str,
        *,
        model_id: str | None = None,
        display_name: str | None = None,
    ) -> dict[str, Any]:
        safe_filename = Path(filename).name
        if (
            safe_filename != filename
            or "/" in filename
            or "\\" in filename
            or not safe_filename.lower().endswith(".gguf")
        ):
            raise ValueError("Imported model must be a single .gguf file")
        imported_backend = LocalModelArtifact(
            id="import-check",
            model_id=model_id or "imported",
            display_name=display_name or "Imported GGUF",
            format="gguf",
            backend="llama_server",
            filename=safe_filename,
            source="imported",
        )
        self._require_supported(imported_backend)

        self.downloads_dir.mkdir(parents=True, exist_ok=True)
        temporary = self.downloads_dir / f"import-{time.time_ns()}.partial.gguf"
        digest = hashlib.sha256()
        size = 0
        try:
            with temporary.open("wb") as destination:
                while True:
                    chunk = source.read(COPY_CHUNK_SIZE)
                    if not chunk:
                        break
                    destination.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            _validate_gguf(temporary)
            checksum = digest.hexdigest()
            artifact_id = f"imported-{checksum[:16]}"
            normalized_model_id = model_id or artifact_id
            artifact = LocalModelArtifact(
                id=artifact_id,
                model_id=normalized_model_id,
                display_name=display_name or Path(safe_filename).stem,
                format="gguf",
                backend="llama_server",
                filename=safe_filename,
                sha256=checksum,
                size_bytes=size,
                source="imported",
            )
            target = self._artifact_path(artifact)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                temporary.unlink()
            else:
                os.replace(temporary, target)
            target_stats = target.stat()
            self._verified_files[artifact.id] = (
                target_stats.st_mtime_ns,
                target_stats.st_size,
                checksum,
            )
            with self._lock:
                self._artifacts[artifact.id] = artifact
                self._states[artifact.id] = {
                    "status": "installed",
                    "bytes_downloaded": size,
                    "total_bytes": size,
                    "sha256": checksum,
                    "path": str(target),
                    "error": None,
                }
                self._save_index_locked()
            return self.status(artifact.id)
        except Exception as error:
            temporary.unlink(missing_ok=True)
            if isinstance(error, OSError) and error.errno == errno.ENOSPC:
                raise InsufficientStorageError("Not enough space to import this model.") from error
            raise

    def _require_supported(self, artifact: LocalModelArtifact) -> None:
        if not self._artifact_support(artifact):
            raise ValueError(
                f"{artifact.display_name} is not supported by an available local runtime."
            )

    def ensure_hugging_face_snapshot(
        self,
        model_id: str,
        destination: str | Path,
        *,
        allow_patterns: list[str] | None = None,
        token: str | None = None,
    ) -> Path:
        """Shared blocking snapshot path used by the legacy MLX first load."""

        from huggingface_hub import snapshot_download

        target = Path(destination)
        target.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=model_id,
            token=token,
            local_dir=str(target),
            allow_patterns=allow_patterns,
        )
        return target

    def _run_downloader(
        self,
        artifact: LocalModelArtifact,
        destination: Path,
        progress: Callable[[int, int | None], None],
    ) -> None:
        if self._downloader is not None:
            self._downloader(artifact, destination, progress)
        elif artifact.format == "snapshot":
            self._download_hugging_face_snapshot(artifact, destination, progress)
        else:
            self._download_hugging_face_artifact(artifact, destination, progress)

    def _download_hugging_face_snapshot(
        self,
        artifact: LocalModelArtifact,
        destination: Path,
        progress: Callable[[int, int | None], None],
    ) -> None:
        if artifact.validation_profile == "history_e5":
            self._fetch_snapshot(artifact, destination, progress, token=False)
            return

        token = _resolve_hugging_face_token()

        self._fetch_snapshot(artifact, destination, progress, token=token)

    @staticmethod
    def _fetch_snapshot(
        artifact: LocalModelArtifact,
        destination: Path,
        progress: Callable[[int, int | None], None],
        *,
        token: str | bool | None,
    ) -> None:
        repo_id = artifact.repo_id
        if not repo_id:
            raise ValueError(f"Artifact {artifact.id} does not have a snapshot repository")

        import huggingface_hub
        import tqdm.auto

        class SnapshotProgress(tqdm.auto.tqdm):
            def __init__(self, *args, **kwargs):
                kwargs.pop("name", None)
                kwargs.setdefault("disable", True)
                super().__init__(*args, **kwargs)
                progress(int(self.n), int(self.total) if self.total is not None else None)

            def update(self, n=1):
                if self.disable:
                    self.n += n
                    result = None
                else:
                    result = super().update(n)
                progress(int(self.n), int(self.total) if self.total is not None else None)
                return result

        huggingface_hub.snapshot_download(
            repo_id=repo_id,
            revision=artifact.revision or "main",
            token=token,
            local_dir=str(destination),
            allow_patterns=list(artifact.allow_patterns) if artifact.allow_patterns else None,
            max_workers=1,
            tqdm_class=SnapshotProgress,
        )

    def _download_hugging_face_artifact(
        self,
        artifact: LocalModelArtifact,
        destination: Path,
        progress: Callable[[int, int | None], None],
    ) -> None:
        if not artifact.repo_id:
            raise ValueError(f"Artifact {artifact.id} does not have a download repository")
        url = hf_hub_url(
            artifact.repo_id,
            artifact.filename,
            revision=artifact.revision or "main",
        )
        token = _resolve_hugging_face_token()
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        offset = destination.stat().st_size if destination.exists() else 0
        if offset:
            headers["Range"] = f"bytes={offset}-"

        with (
            httpx.Client(follow_redirects=True, timeout=60.0) as client,
            client.stream("GET", url, headers=headers) as response,
        ):
            response.raise_for_status()
            append = offset > 0 and response.status_code == 206
            if not append:
                offset = 0
            content_length = response.headers.get("content-length")
            response_bytes = int(content_length) if content_length else None
            total = offset + response_bytes if response_bytes is not None else artifact.size_bytes
            if total is not None:
                storage_root = self._existing_parent(self.model_home)
                free = shutil.disk_usage(storage_root).free
                remaining = max(0, total - offset)
                if free < remaining + 64 * 1024 * 1024:
                    raise OSError("Not enough free disk space for the selected local model")
            mode = "ab" if append else "wb"
            downloaded = offset
            with destination.open(mode) as target:
                for chunk in response.iter_bytes(COPY_CHUNK_SIZE):
                    target.write(chunk)
                    downloaded += len(chunk)
                    progress(downloaded, total)

    def shutdown(self) -> None:
        with self._lock:
            for cancel_event in self._cancel_events.values():
                cancel_event.set()
        self._executor.shutdown(wait=False, cancel_futures=True)


def history_encoder_store() -> LocalModelManager:
    home = default_model_home() / "history-encoder"
    if history_encoder.is_link(home):
        raise ValueError("Linked encoder storage is unavailable")
    manager = LocalModelManager(home, artifacts=(HISTORY_ENCODER,))
    if manager.get_artifact(HISTORY_ENCODER.id) != HISTORY_ENCODER:
        manager.shutdown()
        raise RuntimeError("Invalid history encoder installation metadata")
    return manager


_default_manager: LocalModelManager | None = None
_default_manager_lock = threading.Lock()


def vision_artifact_ready(status: Mapping[str, Any]) -> bool:
    """A model name alone does not establish an installed vision runtime."""
    return (
        status.get("source") == "curated"
        and status.get("supports_vision") is True
        and status.get("supported") is True
        and status.get("runtime_ready") is True
        and status.get("status") == "installed"
    )


def local_vision_ready(model_id: str, artifact_id: str | None = None) -> bool:
    """Cheap preflight. The runner verifies file digests again before loading."""
    manager = get_local_model_manager()
    try:
        artifact = manager.find_artifact(artifact_id or model_id)
    except KeyError:
        return False
    if artifact.model_id.casefold() != model_id.casefold() or not artifact.supports_vision:
        return False
    return vision_artifact_ready(manager.status(artifact.id))


def get_local_model_manager() -> LocalModelManager:
    global _default_manager
    with _default_manager_lock:
        if _default_manager is None:
            _default_manager = LocalModelManager()
        return _default_manager


def shutdown_local_model_manager() -> None:
    """Shut down the singleton only when it was created during this process."""

    if _default_manager is not None:
        _default_manager.shutdown()


atexit.register(shutdown_local_model_manager)
