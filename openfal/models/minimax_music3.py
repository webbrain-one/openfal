"""
MiniMax Music 3 (Standalone Text-to-Music) checkpoint mapping.

Architecture (`MiniMaxAI/MiniMax-Music3`, Comfy-Org repack `Comfy-Org/MiniMax-Music-3`):
- Global LLM: 8B Qwen3 autoregressive backbone. Emits one semantic RVQ code per audio frame (25 Hz).
- Local LLM: `MiniMaxMusic3RVQDepthDecoder` (4 blocks x 4096) predicts the seven residual codebooks inside
  every frame and exposes the per-step hidden states.
- Flow Matching: 2.4B `MiniMaxMusic3Transformer1DModel` (36 blocks, hidden 2048) denoises Flow-VAE latents in
  200-frame windows conditioned on the fused hidden states.
- Flow-VAE decoder: `MiniMaxMusic3Vocoder` (DAC-style, 123M) -> 44.1 kHz stereo waveform.

This component is deliberately standalone: it shares no checkpoint, no config folder and no download bundle
with the MiniMax-H3 video/image pack (`fl2va` / `ref2va` / `h3-image` / `qwen3_vl` / `vae`).

Checkpoint contract (Comfy-Org repack):
- `diffusion_models/minimax_music3_dit_{int8_convrot,fp16,fp32}.safetensors`
    `diffusion_transformer.*` (flow transformer) + `latent_conditioners.*` + `cond_layer_*` (condition encoder)
- `text_encoders/minimax_music3_text_encoder_pruned_{int8_convrot,bf16}.safetensors`
    `model.layers.*` (global LLM, fused `self_attn.qkv_proj` / `mlp.gate_up_proj`), `model.audio_decoder.*`
    (local LLM), `model.embed_tokens_prefill` + `model.embed_tokens_audio`, `model.lm_head_pruned`
- `vae/minimax_music3_dav.safetensors` (Flow-VAE decoder, already in diffusers layout)

The pruned text encoder ships only the logits the autoregressive loop can ever sample
(`<|audio_end|>` plus the 16,384 semantic codes); `expand_pruned_lm_head` re-materialises the dense row
layout the diffusers pipeline expects.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

# --- Checkpoint token contract (mirrors diffusers' minimax_music3 encoders) ------------------------------
AUDIO_END_TOKEN_ID = 151670
AUDIO_CFG_TOKEN_ID = 151654
AUDIO_CODE_OFFSET = 151675
SEMANTIC_VOCAB_SIZE = 16384
MAX_PROMPT_TOKENS = 5_000
MAX_AUDIO_FRAMES = 9_000

_QUANT_COMPANIONS = ("weight_scale", "comfy_quant")


@dataclass(frozen=True)
class MiniMaxMusic3Specs:
    model_family: str = "MiniMaxAI/MiniMax-Music3"
    component_id: str = "minimax_music3"
    weight_subdir: str = "MiniMax-Music-3"
    global_llm_params_b: float = 8.0
    local_llm_params_b: float = 0.6
    flow_transformer_params_b: float = 2.4
    flow_transformer_blocks: int = 36
    flow_hidden_size: int = 2048
    flow_num_attention_heads: int = 32
    flow_head_dim: int = 64
    latent_channels: int = 128
    frames_per_second: float = 25.0
    sampling_rate: int = 44100
    max_song_seconds: float = 300.0


SPECS = MiniMaxMusic3Specs()


def pruned_lm_vocab_size() -> int:
    """Dense vocabulary size implied by the pruned embedding tables (token ids `0 .. 168058`)."""
    return AUDIO_CODE_OFFSET + SEMANTIC_VOCAB_SIZE


# --- State-dict plumbing ---------------------------------------------------------------------------------
def _move(
    state: Dict[str, torch.Tensor],
    source_base: str,
    target_base: str,
    dest: Optional[Dict[str, torch.Tensor]] = None,
) -> None:
    """Move every tensor under `source_base.` (weight, bias, `weight_scale`, `comfy_quant`) to `target_base.`."""
    dest = state if dest is None else dest
    prefix = f"{source_base}."
    keys = [key for key in state if key.startswith(prefix)]
    if not keys:
        raise KeyError(f"checkpoint has no tensors under '{source_base}'")
    for key in keys:
        dest[f"{target_base}.{key[len(prefix) :]}"] = state.pop(key)


def _split_fused(
    state: Dict[str, torch.Tensor],
    source_base: str,
    targets: Iterable[Tuple[str, int]],
) -> None:
    """Split `<source_base>.weight` (and its `weight_scale`) into absolute target module bases.

    `comfy_quant` describes the quantization scheme rather than the fused tensor shape, so it is shared with
    every target (the same convention the MiniMax-H3 checkpoint converter uses).
    """
    weight = state.pop(f"{source_base}.weight", None)
    if weight is None:
        return
    scale = state.pop(f"{source_base}.weight_scale", None)
    quant = state.pop(f"{source_base}.comfy_quant", None)
    others = {
        key[len(source_base) + 1 :]: state.pop(key)
        for key in list(state)
        if key.startswith(f"{source_base}.")
    }

    sizes = [size for _, size in targets]
    if sum(sizes) != weight.shape[0]:
        raise ValueError(
            f"fused checkpoint tensor '{source_base}.weight' has {weight.shape[0]} rows, expected {sum(sizes)} "
            f"({', '.join(f'{name}:{size}' for name, size in targets)})"
        )
    if scale is not None and scale.shape[0] != weight.shape[0]:
        raise ValueError(
            f"'{source_base}.weight_scale' has {scale.shape[0]} rows, expected {weight.shape[0]}"
        )

    cursor = 0
    for target_base, size in targets:
        state[f"{target_base}.weight"] = weight.narrow(0, cursor, size).contiguous()
        if scale is not None:
            state[f"{target_base}.weight_scale"] = scale.narrow(0, cursor, size).contiguous()
        if quant is not None:
            state[f"{target_base}.comfy_quant"] = quant
        for suffix, value in others.items():
            state[f"{target_base}.{suffix}"] = value
        cursor += size


# --- Global language model + local RVQ depth decoder -----------------------------------------------------
def expand_pruned_lm_head(pruned_lm_head: torch.Tensor) -> torch.Tensor:
    """Re-expand `model.lm_head_pruned` into the dense `[vocab_size, hidden]` row layout.

    The pruned checkpoint stores exactly the rows the autoregressive loop can sample, in ascending token-id
    order: `<|audio_end|>` (151670) first, then the 16,384 semantic codes (151675 .. 168058).
    """
    rows, hidden = pruned_lm_head.shape
    if rows != SEMANTIC_VOCAB_SIZE + 1:
        raise ValueError(
            f"unexpected pruned lm_head shape {tuple(pruned_lm_head.shape)}; "
            f"expected {SEMANTIC_VOCAB_SIZE + 1} rows"
        )
    dense = torch.zeros(pruned_lm_vocab_size(), hidden, dtype=pruned_lm_head.dtype)
    dense[AUDIO_END_TOKEN_ID] = pruned_lm_head[0]
    dense[AUDIO_CODE_OFFSET : AUDIO_CODE_OFFSET + SEMANTIC_VOCAB_SIZE] = pruned_lm_head[1:]
    return dense


def convert_minimax_music3_language_model_state_dict(
    raw: Dict[str, torch.Tensor],
    *,
    hidden_size: int,
    num_key_value_heads: int,
    head_dim: int,
    intermediate_size: int,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Map the Comfy-Org text-encoder checkpoint onto `(language_model, rvq_depth_decoder)` state dicts."""
    state = {key: value for key, value in raw.items() if key != "tokenizer_json"}

    # 1. Global language model: dense embedding table and lm_head from the pruned fragments.
    embed_prefill = state.pop("model.embed_tokens_prefill.weight")
    embed_audio = state.pop("model.embed_tokens_audio.weight")
    if embed_prefill.shape[0] > AUDIO_CODE_OFFSET or embed_audio.shape[0] != SEMANTIC_VOCAB_SIZE:
        raise ValueError(
            f"unexpected embedding tables {tuple(embed_prefill.shape)} / {tuple(embed_audio.shape)}"
        )
    if embed_prefill.shape[1] != embed_audio.shape[1]:
        raise ValueError("language model embedding tables disagree on hidden size")
    vocab_size = pruned_lm_vocab_size()
    if embed_prefill.shape[0] + embed_audio.shape[0] > vocab_size:
        raise ValueError(
            f"embedding tables need {embed_prefill.shape[0] + embed_audio.shape[0]} rows, "
            f"the token contract only defines {vocab_size}"
        )
    embed = torch.zeros(vocab_size, embed_prefill.shape[1], dtype=embed_prefill.dtype)
    embed[: embed_prefill.shape[0]] = embed_prefill
    embed[AUDIO_CODE_OFFSET : AUDIO_CODE_OFFSET + SEMANTIC_VOCAB_SIZE] = embed_audio

    language_model: Dict[str, torch.Tensor] = {"model.embed_tokens.weight": embed}
    language_model["model.norm.weight"] = state.pop("model.norm.weight")
    pruned_head = state.pop("model.lm_head_pruned.weight", None)
    if pruned_head is not None:
        language_model["lm_head.weight"] = expand_pruned_lm_head(pruned_head)

    for key in [k for k in state if k.startswith("model.layers.")]:
        language_model[key] = state.pop(key)

    kv_dim = num_key_value_heads * head_dim
    for layer in _layer_indices(language_model, "model.layers."):
        _split_fused(
            language_model,
            f"model.layers.{layer}.self_attn.qkv_proj",
            (
                (f"model.layers.{layer}.self_attn.q_proj", hidden_size),
                (f"model.layers.{layer}.self_attn.k_proj", kv_dim),
                (f"model.layers.{layer}.self_attn.v_proj", kv_dim),
            ),
        )
        _split_fused(
            language_model,
            f"model.layers.{layer}.mlp.gate_up_proj",
            (
                (f"model.layers.{layer}.mlp.gate_proj", intermediate_size),
                (f"model.layers.{layer}.mlp.up_proj", intermediate_size),
            ),
        )

    # 2. Local (depth) language model: Comfy `model.audio_decoder.*` -> `MiniMaxMusic3RVQDepthDecoder`.
    depth: Dict[str, torch.Tensor] = {
        "audio_embeddings.weight": state.pop("model.audio_extra_embedding.weight"),
        "projection.weight": state.pop("model.audio_decoder.projection.weight"),
        "pos_embedding.weight": state.pop("model.audio_decoder.pos_embedding.weight"),
        "norm.weight": state.pop("model.audio_decoder.norm.weight"),
    }
    for key in [k for k in state if k.startswith("model.audio_decoder.")]:
        depth[key[len("model.audio_decoder.") :]] = state.pop(key)

    depth_dim = depth["projection.weight"].shape[0]
    for layer in _layer_indices(depth, "layers."):
        gate_up_rows = depth[f"layers.{layer}.mlp.gate_up_proj.weight"].shape[0]
        _split_fused(
            depth,
            f"layers.{layer}.self_attn.qkv_proj",
            (
                (f"layers.{layer}.attn.to_q", depth_dim),
                (f"layers.{layer}.attn.to_k", depth_dim),
                (f"layers.{layer}.attn.to_v", depth_dim),
            ),
        )
        _split_fused(
            depth,
            f"layers.{layer}.mlp.gate_up_proj",
            (
                (f"layers.{layer}.gate_proj", gate_up_rows // 2),
                (f"layers.{layer}.up_proj", gate_up_rows // 2),
            ),
        )
        for suffix in ("weight", "weight_scale", "comfy_quant"):
            attention = f"layers.{layer}.self_attn.o_proj.{suffix}"
            if attention in depth:
                depth[f"layers.{layer}.attn.to_out.{suffix}"] = depth.pop(attention)
            down = f"layers.{layer}.mlp.down_proj.{suffix}"
            if down in depth:
                depth[f"layers.{layer}.down_proj.{suffix}"] = depth.pop(down)

    if state:
        raise ValueError(f"unmapped text-encoder checkpoint keys: {', '.join(sorted(state)[:8])}")
    _reject_unmapped(language_model, _LM_ALLOWED_KEYS, "global language model")
    _reject_unmapped(depth, _DEPTH_ALLOWED_KEYS, "RVQ depth decoder")
    return language_model, depth


_LM_ALLOWED_KEYS = re.compile(
    r"^(model\.(embed_tokens|norm)\.weight|lm_head\.weight|"
    r"model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj|q_norm|k_norm)"
    r"|mlp\.(gate_proj|up_proj|down_proj)|input_layernorm|post_attention_layernorm)"
    r"\.(weight|weight_scale|comfy_quant))$"
)

_DEPTH_ALLOWED_KEYS = re.compile(
    r"^(?:(?:audio_embeddings|projection|pos_embedding|norm)\.weight|audio_heads\.\d+\.weight|"
    r"layers\.\d+\.(?:attn\.(?:to_q|to_k|to_v|to_out)|gate_proj|up_proj|down_proj"
    r"|input_layernorm|post_attention_layernorm)\.(?:weight|weight_scale|comfy_quant))$"
)


def _reject_unmapped(state: Dict[str, torch.Tensor], allowed: "re.Pattern[str]", label: str) -> None:
    stray = sorted(key for key in state if not allowed.match(key))
    if stray:
        raise ValueError(f"unmapped {label} checkpoint keys: {', '.join(stray[:8])}")


def _layer_indices(state: Dict[str, torch.Tensor], prefix: str) -> List[int]:
    layers = set()
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)\.")
    for key in state:
        match = pattern.match(key)
        if match:
            layers.add(int(match.group(1)))
    return sorted(layers)


# --- Flow-matching transformer + condition encoder -------------------------------------------------------
_FLOW_TAIL_RENAMES = {
    "self_attn.to_qkv.": "attn.to_qkv.",          # split into `attn.to_q|to_k|to_v` below
    "self_attn.to_out.": "attn.to_out.0.",        # `attn.to_out` is `Sequential(Linear, Dropout)`
    "pre_norm.gamma": "norm1.weight",
    "pre_norm.beta": "norm1.bias",
    "ff_norm.gamma": "norm2.weight",
    "ff_norm.beta": "norm2.bias",
    "ff.ff.0.proj.": "ff_in.",
    "ff.ff.2.": "ff_out.",
}


def convert_minimax_music3_flow_state_dict(
    raw: Dict[str, torch.Tensor],
    *,
    num_attention_heads: int,
    attention_head_dim: int,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Map the Comfy-Org diffusion checkpoint onto `(transformer, condition_encoder)` state dicts."""
    state = dict(raw)
    transformer: Dict[str, torch.Tensor] = {}

    _move(state, "diffusion_transformer.timestep_features", "time_proj", transformer)
    _move(state, "diffusion_transformer.to_timestep_embed.0", "time_embed.linear_1", transformer)
    _move(state, "diffusion_transformer.to_timestep_embed.2", "time_embed.linear_2", transformer)
    _move(state, "diffusion_transformer.preprocess_conv", "preprocess_conv", transformer)
    _move(state, "diffusion_transformer.postprocess_conv", "postprocess_conv", transformer)
    _move(state, "diffusion_transformer.transformer.project_in", "proj_in", transformer)
    _move(state, "diffusion_transformer.transformer.project_out", "proj_out", transformer)
    # `MiniMaxMusic3RotaryEmbedding` derives `inv_freq` from `rotary_dim`; the checkpoint table is checked
    # against it in `test_minimax_music3_checkpoint_loading` and then dropped.
    state.pop("diffusion_transformer.transformer.rotary_pos_emb.inv_freq", None)

    condition_encoder: Dict[str, torch.Tensor] = {
        "layer_weight_logits": state.pop("cond_layer_logits"),
        "layer_scale": state.pop("cond_layer_scale"),
    }
    conditioner_keys = sorted(key for key in state if key.startswith("latent_conditioners."))
    if len(conditioner_keys) != 2:
        raise ValueError(
            "expected exactly `latent_conditioners.*.weight` and `latent_conditioners.*.bias`, "
            f"found: {', '.join(conditioner_keys)}"
        )
    for key in conditioner_keys:
        tail = re.sub(r"^latent_conditioners\.\d+\.", "", key)
        condition_encoder[f"proj.{tail}"] = state.pop(key)

    for key in [k for k in state if k.startswith("diffusion_transformer.transformer.layers.")]:
        tail = key[len("diffusion_transformer.transformer.layers.") :]
        match = re.match(r"^(\d+)\.(.+)$", tail)
        if not match:
            raise ValueError(f"unmapped flow-transformer checkpoint key: {key}")
        layer, remainder = match.group(1), match.group(2)
        for source_prefix, target_prefix in _FLOW_TAIL_RENAMES.items():
            if remainder.startswith(source_prefix):
                remainder = target_prefix + remainder[len(source_prefix) :]
                break
        else:
            raise ValueError(f"unmapped flow-transformer checkpoint key: {key}")
        transformer[f"transformer_blocks.{layer}.{remainder}"] = state.pop(key)
    if state:
        raise ValueError(f"unmapped flow checkpoint keys: {', '.join(sorted(state)[:8])}")

    inner_dim = num_attention_heads * attention_head_dim
    for layer in _layer_indices(transformer, "transformer_blocks."):
        _split_fused(
            transformer,
            f"transformer_blocks.{layer}.attn.to_qkv",
            (
                (f"transformer_blocks.{layer}.attn.to_q", inner_dim),
                (f"transformer_blocks.{layer}.attn.to_k", inner_dim),
                (f"transformer_blocks.{layer}.attn.to_v", inner_dim),
            ),
        )

    return transformer, condition_encoder


# --- Flow-VAE decoder (`vae/minimax_music3_dav.safetensors`) -------------------------------------------
_VOCODER_RESUNIT_STEPS = {0: "snake1", 1: "conv1", 2: "snake2", 3: "conv2"}
_VOCODER_BLOCK_STEPS = {0: "snake1", 1: "conv_t1", 2: "res_unit1", 3: "res_unit2", 4: "res_unit3"}


def convert_minimax_music3_vocoder_state_dict(raw: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Rename the DAC-style `decoder.model.*` layout of the Flow-VAE decoder to `MiniMaxMusic3Vocoder` names."""
    mapped: Dict[str, torch.Tensor] = {}
    for key, value in raw.items():
        if key.startswith("dec_in_proj."):
            mapped[key] = value
            continue
        match = re.match(r"^decoder\.model\.(\d+)\.(.+)$", key)
        if not match:
            raise ValueError(f"unmapped Flow-VAE decoder checkpoint key: {key}")
        index, tail = int(match.group(1)), match.group(2)
        if index == 0:
            mapped[f"conv_in.{tail}"] = value
        elif index == 5:
            mapped[f"snake_out.{tail}"] = value
        elif index == 6:
            mapped[f"conv_out.{tail}"] = value
        else:
            block_match = re.match(r"^block\.(\d+)\.(?:block\.(\d+)\.)?(.+)$", tail)
            if not block_match:
                raise ValueError(f"unmapped Flow-VAE decoder checkpoint key: {key}")
            step, sub_step, remainder = int(block_match.group(1)), block_match.group(2), block_match.group(3)
            target = _VOCODER_BLOCK_STEPS.get(step)
            if target is None:
                raise ValueError(f"unmapped Flow-VAE decoder checkpoint key: {key}")
            if sub_step is not None:
                sub_target = _VOCODER_RESUNIT_STEPS.get(int(sub_step))
                if sub_target is None:
                    raise ValueError(f"unmapped Flow-VAE decoder checkpoint key: {key}")
                target = f"{target}.{sub_target}"
            mapped[f"blocks.{index - 1}.{target}.{remainder}"] = value
    return mapped


def checkpoint_rope_matches(raw_inv_freq: torch.Tensor, rotary_dim: int, theta: float = 10000.0) -> bool:
    """True when the checkpoint RoPE table equals the one diffusers derives from `rotary_dim`.

    Checkpoint tables are commonly stored in fp16, so the comparison tolerates that precision while still
    rejecting a table built for a different `rotary_dim` (which differs by orders of magnitude).
    """
    table = raw_inv_freq.detach().float().cpu().reshape(-1)
    expected = torch.tensor(
        [1.0 / (theta ** (index / rotary_dim)) for index in range(0, rotary_dim, 2)],
        dtype=torch.float32,
    )
    if table.shape != expected.shape:
        return False
    return bool(torch.allclose(table, expected, rtol=2e-2, atol=1e-6))


def music3_lm_config_overrides(vocab_size: Optional[int] = None) -> Dict[str, Any]:
    """Config overrides needed to build the global language model from the pruned checkpoint."""
    return {"vocab_size": vocab_size or pruned_lm_vocab_size(), "tie_word_embeddings": False}


def describe_components() -> List[str]:
    return [
        "language_model (Qwen3ForCausalLM, 8B)",
        "rvq_depth_decoder (MiniMaxMusic3RVQDepthDecoder, 0.6B)",
        "condition_encoder (MiniMaxMusic3ConditionEncoder)",
        "transformer (MiniMaxMusic3Transformer1DModel, 2.4B)",
        "vocoder (MiniMaxMusic3Vocoder, 123M)",
    ]
