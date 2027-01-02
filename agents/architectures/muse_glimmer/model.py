"""MLX implementation of Meta's Muse Glimmer causal text architecture.

Adapted from ml-explore/mlx-lm (MIT License) so Geist can run local Muse Glimmer
1.0 and 1.5 MLX snapshots on Apple Silicon without upgrading the pinned mlx-lm
dependency. Multimodal vision weights in the checkpoint are stripped during
``Model.sanitize()`` for text-only inference.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import (
    create_attention_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import KVCache, RotatingKVCache

from agents.architectures.muse_glimmer.config import (
    ModelArgs,
    sanitize_muse_glimmer_weights,
)


__all__ = ["Model", "ModelArgs", "MuseGlimmerModel"]


class CenteredRMSNorm(nn.Module):
    """Zero-initialized centered RMSNorm computing ``rms_norm(x, 1 + weight, eps)``."""

    def __init__(self, dims: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = mx.zeros((dims,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, 1.0 + self.weight, self.eps)


class Attention(nn.Module):
    """Muse Glimmer GQA attention with scaleless QK norm, optional RoPE, and output gate."""

    def __init__(self, args: ModelArgs, layer_idx: int) -> None:
        super().__init__()
        dim = args.hidden_size
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        self.qk_scale_factor = args.qk_scale_factor
        self.eps = args.post_norm_eps

        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)
        self.gate_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)

        assert args.layer_rope_theta is not None
        theta = args.layer_rope_theta[layer_idx]
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=theta) if theta else None

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
        cache: Any | None = None,
    ) -> mx.array:
        B, L, _ = x.shape

        queries = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        keys = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        values = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        queries = mx.fast.rms_norm(queries, None, self.eps) * self.qk_scale_factor
        keys = mx.fast.rms_norm(keys, None, self.eps)

        if self.rope is not None:
            offset = cache.offset if cache is not None else 0
            queries = self.rope(queries, offset=offset)
            keys = self.rope(keys, offset=offset)

        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        output = scaled_dot_product_attention(
            queries,
            keys,
            values,
            cache=cache,
            scale=self.scale,
            mask=mask,
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, self.n_heads * self.head_dim)
        output = output * mx.sigmoid(self.gate_proj(x))
        return self.o_proj(output)


class MLP(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.up_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.down_proj = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    """Muse Glimmer transformer block with pre- and post-centered RMSNorms."""

    def __init__(self, args: ModelArgs, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = Attention(args, layer_idx)
        self.mlp = MLP(args)
        self.input_layernorm = CenteredRMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = CenteredRMSNorm(args.hidden_size, eps=args.post_norm_eps)
        self.pre_feedforward_layernorm = CenteredRMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_feedforward_layernorm = CenteredRMSNorm(args.hidden_size, eps=args.post_norm_eps)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
        cache: Any | None = None,
    ) -> mx.array:
        residual = self.self_attn(self.input_layernorm(x), mask, cache)
        hidden = x + self.post_attention_layernorm(residual)
        residual = self.mlp(self.pre_feedforward_layernorm(hidden))
        return hidden + self.post_feedforward_layernorm(residual)


class MuseGlimmerModel(nn.Module):
    """Text decoder backbone for Muse Glimmer."""

    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.embed_eps = args.embed_norm_eps
        self.window = args.sliding_window
        assert args.layer_types is not None
        self.layer_types = list(args.layer_types)
        self._sliding_idx = next(
            (i for i, layer_type in enumerate(self.layer_types) if layer_type == "sliding_attention"),
            None,
        )
        self._full_idx = next(
            (i for i, layer_type in enumerate(self.layer_types) if layer_type == "full_attention"),
            None,
        )

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
    ) -> mx.array:
        hidden = mx.fast.rms_norm(self.embed_tokens(inputs), None, self.embed_eps)

        layer_caches: list[Any] = [None] * len(self.layers) if cache is None else cache

        sliding_mask = (
            create_attention_mask(
                hidden,
                layer_caches[self._sliding_idx],
                window_size=self.window,
            )
            if self._sliding_idx is not None
            else None
        )
        full_mask = (
            create_attention_mask(hidden, layer_caches[self._full_idx])
            if self._full_idx is not None
            else None
        )

        for layer, layer_type, layer_cache in zip(
            self.layers, self.layer_types, layer_caches, strict=False
        ):
            mask = sliding_mask if layer_type == "sliding_attention" else full_mask
            hidden = layer(hidden, mask, layer_cache)

        return self.norm(hidden)


class Model(nn.Module):
    """Top-level Muse Glimmer causal language model for mlx-lm."""

    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = MuseGlimmerModel(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        self.output_multiplier = args.output_multiplier
        self.final_logit_softcapping = args.final_logit_softcapping

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
    ) -> mx.array:
        hidden = self.model(inputs, cache=cache)
        if self.args.tie_word_embeddings:
            logits = self.model.embed_tokens.as_linear(hidden)
        else:
            logits = self.lm_head(hidden)
        if self.output_multiplier != 1.0:
            logits = logits * self.output_multiplier
        if self.final_logit_softcapping:
            logits = mx.tanh(logits / self.final_logit_softcapping) * self.final_logit_softcapping
        return logits

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return sanitize_muse_glimmer_weights(
            weights,
            tie_word_embeddings=self.args.tie_word_embeddings,
        )

    @property
    def layers(self) -> list[DecoderLayer]:
        return self.model.layers

    def make_cache(self) -> list[Any]:
        return [
            RotatingKVCache(max_size=self.args.sliding_window, keep=0)
            if layer_type == "sliding_attention"
            else KVCache()
            for layer_type in self.model.layer_types
        ]
