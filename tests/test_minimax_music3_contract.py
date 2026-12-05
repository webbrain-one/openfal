"""Contract checks for the standalone MiniMax Music 3 component (no weights required)."""

import pytest
import torch
from pydantic import ValidationError

from openfal.engine.downloader import COMPONENT_BUNDLES, MODEL_COMPONENTS
from openfal.engine.runner import OpenFalRunner
from openfal.models.minimax_music3 import (
    AUDIO_CODE_OFFSET,
    AUDIO_END_TOKEN_ID,
    SEMANTIC_VOCAB_SIZE,
    checkpoint_rope_matches,
    convert_minimax_music3_flow_state_dict,
    convert_minimax_music3_language_model_state_dict,
    convert_minimax_music3_vocoder_state_dict,
    expand_pruned_lm_head,
    pruned_lm_vocab_size,
)
from openfal.server.schemas import MiniMaxH3Input, MiniMaxMusic3Input

HIDDEN = 8
KV_DIM = 4
INTERMEDIATE = 16
DEPTH_HIDDEN = 8
DEPTH_INTERMEDIATE = 12
FLOW_DIM = 8
FLOW_HEADS = 2
FLOW_HEAD_DIM = 4


def _quant_pair(rows: int, cols: int):
    weight = torch.arange(rows * cols, dtype=torch.int8).reshape(rows, cols)
    scale = torch.full((rows, 1), 0.5, dtype=torch.float32)
    quant = torch.tensor(list(b'{"dtype":"int8"}'), dtype=torch.uint8)
    return weight, scale, quant


def _quant_entries(prefix: str, rows: int, cols: int) -> dict:
    weight, scale, quant = _quant_pair(rows, cols)
    return {
        f"{prefix}.weight": weight,
        f"{prefix}.weight_scale": scale,
        f"{prefix}.comfy_quant": quant,
    }


def _text_encoder_raw() -> dict:
    raw = {
        "tokenizer_json": torch.zeros(4, dtype=torch.uint8),
        "model.embed_tokens_prefill.weight": torch.zeros(AUDIO_CODE_OFFSET, HIDDEN),
        "model.embed_tokens_audio.weight": torch.ones(SEMANTIC_VOCAB_SIZE, HIDDEN),
        "model.lm_head_pruned.weight": torch.arange(
            (SEMANTIC_VOCAB_SIZE + 1) * HIDDEN, dtype=torch.float32
        ).reshape(SEMANTIC_VOCAB_SIZE + 1, HIDDEN),
        "model.norm.weight": torch.ones(HIDDEN),
        "model.audio_extra_embedding.weight": torch.ones(7 * 1024, HIDDEN),
        "model.audio_decoder.projection.weight": torch.ones(HIDDEN, HIDDEN),
        "model.audio_decoder.pos_embedding.weight": torch.ones(16, HIDDEN),
        "model.audio_decoder.norm.weight": torch.ones(HIDDEN),
    }
    for head in range(7):
        raw[f"model.audio_decoder.audio_heads.{head}.weight"] = torch.full((1024, HIDDEN), float(head))
    raw.update(_quant_entries("model.layers.0.self_attn.qkv_proj", HIDDEN + 2 * KV_DIM, HIDDEN))
    raw.update(_quant_entries("model.layers.0.self_attn.o_proj", HIDDEN, HIDDEN))
    raw.update(_quant_entries("model.layers.0.mlp.gate_up_proj", 2 * INTERMEDIATE, HIDDEN))
    raw.update(_quant_entries("model.layers.0.mlp.down_proj", HIDDEN, INTERMEDIATE))
    for name in ("input_layernorm", "post_attention_layernorm"):
        raw[f"model.layers.0.{name}.weight"] = torch.ones(HIDDEN)
    raw["model.layers.0.self_attn.q_norm.weight"] = torch.ones(4)
    raw["model.layers.0.self_attn.k_norm.weight"] = torch.ones(4)
    raw.update(_quant_entries("model.audio_decoder.layers.0.self_attn.qkv_proj", 3 * DEPTH_HIDDEN, DEPTH_HIDDEN))
    raw.update(_quant_entries("model.audio_decoder.layers.0.self_attn.o_proj", DEPTH_HIDDEN, DEPTH_HIDDEN))
    raw.update(
        _quant_entries("model.audio_decoder.layers.0.mlp.gate_up_proj", 2 * DEPTH_INTERMEDIATE, DEPTH_HIDDEN)
    )
    raw.update(_quant_entries("model.audio_decoder.layers.0.mlp.down_proj", DEPTH_HIDDEN, DEPTH_INTERMEDIATE))
    for name in ("input_layernorm", "post_attention_layernorm"):
        raw[f"model.audio_decoder.layers.0.{name}.weight"] = torch.ones(DEPTH_HIDDEN)
    return raw


def _convert_language_models():
    return convert_minimax_music3_language_model_state_dict(
        _text_encoder_raw(),
        hidden_size=HIDDEN,
        num_key_value_heads=2,
        head_dim=2,
        intermediate_size=INTERMEDIATE,
    )


# --- download contract --------------------------------------------------------------------------------

def test_music_component_is_never_part_of_the_minimax_or_all_bundles():
    assert "minimax_music3" in MODEL_COMPONENTS
    assert "minimax_music3" not in COMPONENT_BUNDLES["all"]
    assert "minimax_music3" not in COMPONENT_BUNDLES["minimax-only"]
    assert "minimax_music3" not in COMPONENT_BUNDLES["minimax-omni-compact"]
    assert COMPONENT_BUNDLES["music-only"] == ["minimax_music3"]


def test_music_endpoint_resolves_to_its_own_backend_and_native_defaults():
    backend, partition = OpenFalRunner.resolve_backend_and_partition("minimax/music3/text-to-music")
    assert (backend, partition) == ("minimax_music3", "MiniMax-Music-3")
    assert OpenFalRunner.resolve_backend_defaults(backend, partition) == (30, 1.7)
    # MiniMax-H3 routes must stay on the image/video backend.
    assert OpenFalRunner.resolve_backend_and_partition("minimax/h3/text-to-image")[0] == "minimax_h3"
    assert OpenFalRunner.resolve_backend_and_partition("minimax/h3-max/text-to-video")[0] == "minimax_h3"


def test_music_input_schema_requires_lyrics_and_allows_song_durations():
    validated = MiniMaxMusic3Input.model_validate(
        {"prompt": "acoustic pop", "lyrics": "[Verse]\nhello", "audio_duration": 120.0}
    ).model_dump()
    assert validated["duration"] == 120.0
    with pytest.raises(ValidationError):
        MiniMaxMusic3Input.model_validate({"prompt": "acoustic pop"})
    with pytest.raises(ValidationError):
        MiniMaxH3Input.model_validate({"prompt": "x", "lyrics": "y", "duration": 120.0})


# --- global language model ----------------------------------------------------------------------------

def test_language_model_conversion_targets_transformers_module_names():
    language_model, depth = _convert_language_models()
    layer = "model.layers.0"
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        assert f"{layer}.self_attn.{name}.weight" in language_model
    for name in ("gate_proj", "up_proj", "down_proj"):
        assert f"{layer}.mlp.{name}.weight" in language_model
    assert not any("qkv_proj" in key or "gate_up_proj" in key for key in language_model)

    torch.testing.assert_close(
        language_model[f"{layer}.self_attn.q_proj.weight"],
        torch.arange(HIDDEN * HIDDEN, dtype=torch.int8).reshape(HIDDEN, HIDDEN),
    )
    assert language_model[f"{layer}.self_attn.k_proj.weight"].shape == (KV_DIM, HIDDEN)
    assert language_model[f"{layer}.mlp.up_proj.weight"].shape == (INTERMEDIATE, HIDDEN)
    # Quant companions follow their split tensor.
    assert language_model[f"{layer}.self_attn.k_proj.weight_scale"].shape == (KV_DIM, 1)
    assert language_model[f"{layer}.mlp.gate_proj.comfy_quant"].dtype == torch.uint8
    assert language_model[f"{layer}.self_attn.o_proj.weight_scale"].shape == (HIDDEN, 1)


def test_language_model_rebuilds_dense_embedding_and_logits_rows():
    language_model, _ = _convert_language_models()
    vocab = pruned_lm_vocab_size()
    embed = language_model["model.embed_tokens.weight"]
    head = language_model["lm_head.weight"]
    assert embed.shape == (vocab, HIDDEN) and head.shape == (vocab, HIDDEN)
    torch.testing.assert_close(embed[AUDIO_CODE_OFFSET], torch.ones(HIDDEN))
    torch.testing.assert_close(embed[AUDIO_CODE_OFFSET - 1], torch.zeros(HIDDEN))
    torch.testing.assert_close(head[AUDIO_END_TOKEN_ID], expand_pruned_lm_head(
        torch.arange((SEMANTIC_VOCAB_SIZE + 1) * HIDDEN, dtype=torch.float32).reshape(SEMANTIC_VOCAB_SIZE + 1, HIDDEN)
    )[AUDIO_END_TOKEN_ID])
    torch.testing.assert_close(head[AUDIO_CODE_OFFSET + 1], head[AUDIO_CODE_OFFSET] + HIDDEN)


def test_depth_decoder_conversion_targets_diffusers_module_names():
    _, depth = _convert_language_models()
    for key in (
        "layers.0.attn.to_q.weight",
        "layers.0.attn.to_k.weight",
        "layers.0.attn.to_v.weight",
        "layers.0.attn.to_out.weight",
        "layers.0.gate_proj.weight",
        "layers.0.up_proj.weight",
        "layers.0.down_proj.weight",
        "layers.0.input_layernorm.weight",
        "audio_embeddings.weight",
        "audio_heads.6.weight",
        "projection.weight",
        "pos_embedding.weight",
        "norm.weight",
    ):
        assert key in depth, key
    assert depth["layers.0.attn.to_q.weight"].shape == (DEPTH_HIDDEN, DEPTH_HIDDEN)
    assert depth["layers.0.gate_proj.weight"].shape == (DEPTH_INTERMEDIATE, DEPTH_HIDDEN)
    assert torch.all(depth["audio_heads.6.weight"] == 6.0)
    assert not any(key.startswith("model.") for key in depth)


def test_unmapped_text_encoder_keys_are_rejected():
    raw = _text_encoder_raw()
    raw["model.layers.0.self_attn.mystery_proj.weight"] = torch.ones(HIDDEN, HIDDEN)
    with pytest.raises(ValueError, match="unmapped .*checkpoint keys"):
        convert_minimax_music3_language_model_state_dict(
            raw, hidden_size=HIDDEN, num_key_value_heads=2, head_dim=2, intermediate_size=INTERMEDIATE
        )


def test_fused_split_rejects_inconsistent_shapes():
    raw = _text_encoder_raw()
    raw["model.layers.0.self_attn.qkv_proj.weight"] = torch.ones(HIDDEN, HIDDEN)  # too few rows
    with pytest.raises(ValueError, match="expected 16"):
        convert_minimax_music3_language_model_state_dict(
            raw, hidden_size=HIDDEN, num_key_value_heads=2, head_dim=2, intermediate_size=INTERMEDIATE
        )


# --- flow transformer + condition encoder -------------------------------------------------------------

def _flow_raw() -> dict:
    raw = {
        "cond_layer_logits": torch.zeros(8),
        "cond_layer_scale": torch.ones(1),
        "latent_conditioners.0.weight": torch.ones(FLOW_DIM, 16, 3),
        "latent_conditioners.0.bias": torch.ones(FLOW_DIM),
        "diffusion_transformer.timestep_features.weight": torch.ones(4, 1),
        "diffusion_transformer.to_timestep_embed.0.weight": torch.ones(FLOW_DIM, 8),
        "diffusion_transformer.to_timestep_embed.0.bias": torch.ones(FLOW_DIM),
        "diffusion_transformer.to_timestep_embed.2.weight": torch.ones(FLOW_DIM, FLOW_DIM),
        "diffusion_transformer.to_timestep_embed.2.bias": torch.ones(FLOW_DIM),
        "diffusion_transformer.preprocess_conv.weight": torch.ones(2 * FLOW_DIM, 2 * FLOW_DIM, 1),
        "diffusion_transformer.postprocess_conv.weight": torch.ones(FLOW_DIM, FLOW_DIM, 1),
        "diffusion_transformer.transformer.project_in.weight": torch.ones(FLOW_DIM, 2 * FLOW_DIM),
        "diffusion_transformer.transformer.project_out.weight": torch.ones(2 * FLOW_DIM, FLOW_DIM),
        "diffusion_transformer.transformer.rotary_pos_emb.inv_freq": torch.ones(2),
        "diffusion_transformer.transformer.layers.0.pre_norm.gamma": torch.ones(FLOW_DIM),
        "diffusion_transformer.transformer.layers.0.pre_norm.beta": torch.ones(FLOW_DIM),
        "diffusion_transformer.transformer.layers.0.ff_norm.gamma": torch.full((FLOW_DIM,), 2.0),
        "diffusion_transformer.transformer.layers.0.ff_norm.beta": torch.full((FLOW_DIM,), 3.0),
    }
    raw.update(_quant_entries("diffusion_transformer.transformer.layers.0.self_attn.to_qkv", 3 * FLOW_DIM, FLOW_DIM))
    raw["diffusion_transformer.transformer.layers.0.self_attn.to_out.bias"] = torch.ones(FLOW_DIM)
    raw.update(_quant_entries("diffusion_transformer.transformer.layers.0.self_attn.to_out", FLOW_DIM, FLOW_DIM))
    raw["diffusion_transformer.transformer.layers.0.ff.ff.0.proj.bias"] = torch.ones(2 * FLOW_DIM)
    raw.update(_quant_entries("diffusion_transformer.transformer.layers.0.ff.ff.0.proj", 2 * FLOW_DIM, FLOW_DIM))
    raw["diffusion_transformer.transformer.layers.0.ff.ff.2.bias"] = torch.ones(FLOW_DIM)
    raw.update(_quant_entries("diffusion_transformer.transformer.layers.0.ff.ff.2", FLOW_DIM, 4 * FLOW_DIM))
    return raw


def test_flow_conversion_matches_diffusers_transformer_layout():
    transformer, condition_encoder = convert_minimax_music3_flow_state_dict(
        _flow_raw(), num_attention_heads=FLOW_HEADS, attention_head_dim=FLOW_HEAD_DIM
    )
    block = "transformer_blocks.0"
    for key in (
        "attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight", "attn.to_out.0.weight", "attn.to_out.0.bias",
        "ff_in.weight", "ff_in.bias", "ff_out.weight", "ff_out.bias",
        "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias",
    ):
        assert f"{block}.{key}" in transformer, key
    assert not any("to_qkv" in key for key in transformer)
    assert transformer[f"{block}.attn.to_q.weight"].shape == (FLOW_HEADS * FLOW_HEAD_DIM, FLOW_DIM)
    torch.testing.assert_close(transformer[f"{block}.norm1.weight"], torch.ones(FLOW_DIM))
    torch.testing.assert_close(transformer[f"{block}.norm2.weight"], torch.full((FLOW_DIM,), 2.0))
    torch.testing.assert_close(transformer[f"{block}.norm2.bias"], torch.full((FLOW_DIM,), 3.0))
    for key in ("time_proj.weight", "time_embed.linear_1.weight", "time_embed.linear_2.bias",
                "preprocess_conv.weight", "postprocess_conv.weight", "proj_in.weight", "proj_out.weight"):
        assert key in transformer, key
    assert condition_encoder["proj.weight"].shape == (FLOW_DIM, 16, 3)
    assert condition_encoder["layer_weight_logits"].shape == (8,)


def test_flow_conversion_rejects_unknown_checkpoint_keys():
    raw = _flow_raw()
    raw["diffusion_transformer.transformer.layers.0.mystery.weight"] = torch.ones(FLOW_DIM)
    with pytest.raises(ValueError, match="unmapped flow-transformer checkpoint key"):
        convert_minimax_music3_flow_state_dict(
            raw, num_attention_heads=FLOW_HEADS, attention_head_dim=FLOW_HEAD_DIM
        )


def test_rope_table_check_tolerates_fp16_checkpoint_tables():
    rotary_dim = 32
    table = torch.tensor(
        [1.0 / (10000 ** (index / rotary_dim)) for index in range(0, rotary_dim, 2)], dtype=torch.float16
    )
    assert checkpoint_rope_matches(table, rotary_dim)
    assert not checkpoint_rope_matches(table, 64)
    assert not checkpoint_rope_matches(torch.ones(3, 3), 6)


# --- Flow-VAE decoder ---------------------------------------------------------------------------------

def test_vocoder_conversion_renames_dac_decoder_layers():
    mapped = convert_minimax_music3_vocoder_state_dict({
        "dec_in_proj.weight": torch.ones(4, 128),
        "dec_in_proj.bias": torch.ones(4),
        "decoder.model.0.weight_g": torch.ones(4, 128, 1),
        "decoder.model.0.weight_v": torch.ones(4, 128, 1),
        "decoder.model.0.bias": torch.ones(4),
        "decoder.model.1.block.0.alpha": torch.ones(4),
        "decoder.model.1.block.1.weight_g": torch.ones(8, 4, 2),
        "decoder.model.1.block.2.block.0.alpha": torch.ones(8),
        "decoder.model.1.block.2.block.1.weight_g": torch.ones(8, 8, 3),
        "decoder.model.1.block.4.block.3.bias": torch.ones(8),
        "decoder.model.5.alpha": torch.ones(8),
        "decoder.model.6.weight_g": torch.ones(2, 8, 7),
    })
    assert mapped["conv_in.weight_g"].shape == (4, 128, 1)
    assert mapped["blocks.0.snake1.alpha"].shape == (4,)
    assert mapped["blocks.0.conv_t1.weight_g"].shape == (8, 4, 2)
    assert mapped["blocks.0.res_unit1.snake1.alpha"].shape == (8,)
    assert mapped["blocks.0.res_unit3.conv2.bias"].shape == (8,)
    assert mapped["snake_out.alpha"].shape == (8,)
    assert mapped["conv_out.weight_g"].shape == (2, 8, 7)
    assert mapped["dec_in_proj.weight"].shape == (4, 128)

    with pytest.raises(ValueError, match="unmapped Flow-VAE decoder checkpoint key"):
        convert_minimax_music3_vocoder_state_dict({"decoder.whatever": torch.ones(1)})


def test_music_api_serves_wav_and_rejects_ref2va_reference_edge(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from openfal.config import EngineConfig
    from openfal.server.app import create_app

    monkeypatch.setenv("OPENFAL_SYNTHETIC_FALLBACK", "1")
    cfg = EngineConfig(
        profile_id="dual_5060ti_32gb",
        weights_dir=tmp_path / "weights",
        output_dir=tmp_path / "outputs",
        cache_dir=tmp_path / "cache",
    )
    client = TestClient(create_app(cfg))

    bad = client.post(
        "/minimax/music3/text-to-music",
        json={"prompt": "acoustic pop", "lyrics": "[Verse]\nhi", "reference_image_short_edge": 1024},
    )
    assert bad.status_code == 422

    resp = client.post(
        "/minimax/music3/text-to-music",
        json={"prompt": "acoustic pop", "lyrics": "[Verse]\nhello world", "duration": 1.0, "seed": 7},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["audio"]["content_type"] == "audio/wav"
    assert body["audio"]["sample_rate"] == 44100
    assert body["audio"]["channels"] == 2
    wav_resp = client.get(f"/files/{body['audio']['file_name']}")
    assert wav_resp.status_code == 200
    assert wav_resp.headers["content-type"].startswith("audio/wav")
    assert wav_resp.content[:4] == b"RIFF"
