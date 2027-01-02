"""Configuration and weight-sanitization helpers for Muse Glimmer MLX snapshots."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any


_VISION_PREFIXES = (
    "vision_tower.",
    "vision_adapter.",
    "vision_projection.",
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
)


def sanitize_muse_glimmer_weights(
    weights: dict[str, Any],
    *,
    tie_word_embeddings: bool = False,
) -> dict[str, Any]:
    """Strip vision weights and normalize language-model key prefixes."""
    sanitized: dict[str, Any] = {}
    for key, value in weights.items():
        if key.startswith(_VISION_PREFIXES):
            continue
        if key.startswith("language_model."):
            mapped_key = key[len("language_model.") :]
        elif key.startswith("model.language_model."):
            mapped_key = "model." + key[len("model.language_model.") :]
        else:
            mapped_key = key
        if tie_word_embeddings and mapped_key.startswith("lm_head."):
            continue
        sanitized[mapped_key] = value
    return sanitized


@dataclass
class ModelArgs:
    """Configuration for Muse Glimmer text decoder layers."""

    model_type: str = "muse_glimmer"
    hidden_size: int = 6656
    num_hidden_layers: int = 52
    intermediate_size: int = 19968
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    vocab_size: int = 202048
    rms_norm_eps: float = 1e-5
    post_norm_eps: float = 1e-8
    embed_norm_eps: float = 1e-8
    qk_scale_factor: float = 3.87
    output_multiplier: float = 1.0
    final_logit_softcapping: float = 20.0
    sliding_window: int = 2048
    layer_types: list[str] | None = None
    layer_rope_theta: list[float] | None = None
    rope_theta: float = 500000.0
    tie_word_embeddings: bool = False
    text_config: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.layer_types is None:
            self.layer_types = [
                "full_attention" if (i + 1) % 4 == 0 else "sliding_attention"
                for i in range(self.num_hidden_layers)
            ]
        if self.layer_rope_theta is None:
            self.layer_rope_theta = [
                self.rope_theta if layer_type == "sliding_attention" else 0.0
                for layer_type in self.layer_types
            ]

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> ModelArgs:
        merged = dict(params)
        text_config = params.get("text_config")
        if isinstance(text_config, dict):
            top_model_type = params.get("model_type")
            merged.update(text_config)
            if isinstance(top_model_type, str):
                merged["model_type"] = top_model_type
        valid_fields = inspect.signature(cls).parameters
        return cls(**{key: value for key, value in merged.items() if key in valid_fields})
