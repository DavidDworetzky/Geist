# Local Muse Glimmer Support Plan

## Summary

Add first-class local inference support for Meta's Apache-2.0 ungated Muse Glimmer
30B models (`meta-models/Muse-Glimmer-1.5-30B` and `meta-models/Muse-Glimmer-30B`)
with pinned Apple Silicon MLX 4-bit snapshots and Linux/Windows `llama_server`
GGUF artifacts, without modifying `pyproject.toml`, `uv.lock`, or `.github/`.

## Architecture Decisions

1. **In-repo MLX `muse_glimmer` architecture (`agents/architectures/muse_glimmer/`)**:
   - Geist pins `mlx-lm==0.31.3` and `mlx==0.32.2`, whereas upstream `mlx-lm`
     added `muse_glimmer` in `v0.32.0`.
   - Implementing `ModelArgs` / `sanitize_muse_glimmer_weights` in pure-Python
     `config.py` and the MLX text decoder (`CenteredRMSNorm`, GQA `Attention` with
     scaleless QK RMSNorm + per-layer RoPE/NoPE + sigmoid output gate, SwiGLU
     `MLP`, 3:1 `RotatingKVCache`/`KVCache` hybrid cache, `output_multiplier`, and
     `final_logit_softcapping`) in `model.py` enables Apple Silicon execution on
     the existing pinned lockfile.
   - Vision tower weights (`vision_tower.*`, `vision_adapter.*`,
     `vision_projection.*`) are stripped in `sanitize()` for text-only local
     inference.

2. **Recipient-channel & ATEM tool protocol (`agents/architectures/chat_template_tools.py` & `mlx_lm_backend.py`)**:
   - Muse Glimmer models emit recipient-addressed messages (`to=self<|message|>`,
     `to=commentary<|message|>`, `to=user<|message|>`, `to=<tool><|message|>`)
     and ATEM `<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">`
     blocks.
   - Add fail-closed ATEM parsing with JSON-schema-aware parameter typing,
     `strip_muse_glimmer_response_markup()`, and `_MuseGlimmerStreamFilter` for
     streaming plain text while suppressing private `to=self` reasoning and tool
     payloads.
   - Resolve `eos_token_ids` from `config.json` with `generation_config.json`
     fallback so both `<|end_of_text|>` (200001) and `<|eot|>` (200008) terminate
     generation while `<|eom|>` (200007) continues across channels.

3. **Catalog & Curated Artifacts (`agents/model_catalog.py`, `app/services/local_models.py`)**:
   - Register `meta-models/Muse-Glimmer-1.5-30B` (1M context) and
     `meta-models/Muse-Glimmer-30B` (131K context) with `family="muse"`,
     `backend="mlx_llama"`, `recommended=False`, and `min_transformers_version="5.15.0"`.
   - Pin immutable 40-char commit revisions, exact byte counts, and LFS SHA-256
     checksums for both MLX 4-bit snapshots (`mlx-community`) and Meta's official
     GGUFs (`meta-models/*-GGUF`).
   - Note: `agents/architectures/llama/dflash_model.py` mentions `muse_glimmer`
     only in a vendored upstream DFlash 2 comment on `output_multiplier`; DFlash
     acceleration remains scoped to `Qwen/Qwen3.8-27B` until a Muse Glimmer
     drafter artifact is curated and qualified.

## Verification

- Unit tests in `tests/agents/test_muse_glimmer.py`,
  `tests/agents/test_model_catalog.py`, and `tests/services/test_local_models.py`
  covering catalog metadata, alias/repo inference, artifact integrity, runner
  routing, `ModelArgs` / weight sanitization, EOS fallback, `_MuseGlimmerStreamFilter`,
  ATEM tool parsing (valid, parallel, multi-line strings, typed parameters,
  fail-closed malformed cases), and MLX tiny-model forward/KV-cache parity when
  `mlx` is available (darwin-arm64 CI).
