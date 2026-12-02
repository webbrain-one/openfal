from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from PIL import Image
from torch import nn

from openfal.config import EngineConfig
from openfal.runtime import minimax_h3_memory as memory
from openfal.runtime import minimax_h3_runner as h3


def test_workload_counts_joint_sequence_after_reference_encoding():
    pytest.importorskip("diffusers")
    pipe = SimpleNamespace(
        vae_frames_per_chunk=17, vae_latents_per_chunk=5, patch_size=(1, 2, 2),
        vae_spatial_compression_ratio=16, audio_channels=2, vae=nn.Identity(), audio_vae=nn.Identity(),
    )
    state = dict(width=832, height=480, num_frames=72, text_token_tags=torch.empty(12))
    # 72 requested frames snap to 73 = 22 video latent frames, 122 stereo audio latents.
    base_rows, decode = memory.video_workload(pipe, state)
    assert base_rows == 22 * 26 * 15 + 122 * 2 + 12
    assert decode == memory.vae_working_bytes(73 * 832 * 480)
    # Encoded still image followed by a short video and a reference soundtrack.
    state.update(
        condition_latents=[torch.empty(1, 24, 1, 128, 128), torch.empty(1, 24, 7, 16, 32)],
        audio_condition_latents=[torch.empty(240, 32)],
    )
    rows, same_decode = memory.video_workload(pipe, state)
    assert rows - base_rows == 64 * 64 + 7 * 8 * 16 + 240
    assert same_decode == decode
    state.update(width=1664, num_frames=90)
    more_rows, more_decode = memory.video_workload(pipe, state)
    assert more_rows > rows and more_decode > decode


def test_selected_device_budget_reuses_only_reclaimable_memory(monkeypatch):
    device = torch.device("cuda:1")
    read_usage = Mock(return_value=(3 * memory.GIB, 24 * memory.GIB))
    monkeypatch.setattr(torch.cuda, "mem_get_info", read_usage)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev: 8 * memory.GIB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev: 6 * memory.GIB)
    assert memory.device_budget_bytes(device, 32, resident_bytes=4 * memory.GIB) == 9 * memory.GIB
    read_usage.assert_called_once_with(device)
    assert memory.device_budget_bytes(device, 8, resident_bytes=4 * memory.GIB) == 8 * memory.GIB

    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 36 * memory.GIB, raising=False)
    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: 2 * memory.GIB)
    assert memory.device_budget_bytes(torch.device("mps"), 48) == 34 * memory.GIB


def test_planner_reserves_streaming_slots_and_decoder_space():
    gb = memory.GIB
    sizes = [gb] * 8
    small = memory.plan_video_memory(sizes, 0, 13 * gb, 100, torch.bfloat16, gb, "cuda")
    assert small.resident_blocks == 8 and small.keep_warm
    decode_heavy = memory.plan_video_memory(sizes, 0, 13 * gb, 100, torch.bfloat16, 6 * gb, "cuda")
    assert decode_heavy.resident_blocks == 8 and not decode_heavy.keep_warm
    for backend, expected in (("cuda", 3), ("mps", 4)):
        plan = memory.plan_video_memory(sizes, gb, 12 * gb, 4096, torch.bfloat16, gb, backend)
        assert plan.resident_blocks == expected and not plan.keep_warm
        fp32 = memory.plan_video_memory(sizes, gb, 12 * gb, 4096, torch.float32, gb, backend)
        assert fp32.resident_blocks < plan.resident_blocks
    assert memory.plan_video_memory(sizes, gb, gb, 4096, torch.float32, gb, "cuda").resident_blocks == 0


def test_reproducible_ref2va_pair_selects_full_and_partial_residency():
    # Approximate the pruned 19.5 GiB checkpoint and observed 30 GiB usable
    # budget; the row counts are for the 73-frame portrait/street fixture.
    gb = memory.GIB
    block_sizes = [384 * 1024**2] * 50
    fixed_bytes = 3 * gb // 4
    def plan(rows):
        return memory.plan_video_memory(block_sizes, fixed_bytes, 30 * gb, rows, torch.bfloat16, 7 * gb, "cuda")

    reduced = plan(14512)
    original = plan(31408)
    assert reduced.resident_blocks == 50 and reduced.keep_warm
    assert original.resident_blocks == 39 and not original.keep_warm


def test_qwen_plan_tracks_language_prefill_and_unmerged_vision_patches():
    mib = 1024**2
    # 50 real decoder blocks and the pruned checkpoint's identity layer.
    sizes = [465 * mib] * 50 + [0]
    fixed = 2630 * mib  # BF16 token embeddings and the vision tower
    capacity = 30 * memory.GIB

    def resident(visual_tokens, dtype=torch.bfloat16, text_tokens=55):
        space = memory.encoder_working_bytes(visual_tokens + text_tokens, 4 * visual_tokens, dtype)
        return memory.resident_blocks_for_stage(sizes, fixed, capacity, space, "cuda")

    assert resident(2816) == 51
    assert resident(11264) == 39
    assert resident(11264, torch.float32) < 39
    assert resident(2816, text_tokens=20_000) < 51


def test_video_encoder_replans_from_exact_processor_tensors_and_cleans_hooks(monkeypatch, tmp_path):
    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = nn.Linear(1, 1)
            self.language_model = nn.Module()
            self.language_model.layers = nn.ModuleList(nn.Linear(1, 1) for _ in range(8))
            self.language_model.embed_tokens = nn.Identity()
            self.language_model.rotary_emb = nn.Identity()
            self.language_model.norm = nn.Identity()

        def forward(self, **kwargs):
            if kwargs.get("fail"):
                raise RuntimeError("conditioning failure")
            for layer in self.language_model.layers:
                layer(torch.ones(1))

    encoder = nn.Module()
    encoder.model = Backbone()
    encoder.lm_head = nn.Linear(1, 1)  # Video uses the backbone without the output head.
    runner = h3.RealMiniMaxH3Runner(EngineConfig(weights_dir=tmp_path), Mock())
    runner._te_default_resident = 3
    def encode(pipe, state):
        pipe.text_encoder.model(**state)
        return pipe, state

    pipe = SimpleNamespace(text_encoder=encoder, blocks=SimpleNamespace(sub_blocks={"text_encoder": encode}))
    # Scale each tiny linear to one GiB, including the fixed vision tower.
    monkeypatch.setattr(h3, "module_bytes", lambda module: memory.module_bytes(module) * memory.GIB // 8)
    monkeypatch.setattr(h3, "device_budget_bytes", lambda *_: 13 * memory.GIB)
    monkeypatch.setattr(h3, "clear_device_cache", lambda *_: None)
    device = torch.device("cpu")
    log = []
    inputs = dict(
        input_ids=torch.empty(1, 10_055), pixel_values=torch.empty(30_000, 1),
        pixel_values_videos=torch.empty(10_000, 1),
    )
    with pytest.raises(RuntimeError, match="conditioning failure"):
        runner._run_stage1_text_encoder(pipe, dict(inputs, fail=True), device, log.append, video_dtype=torch.bfloat16)
    old = runner._te_offloader
    assert old is not None and 0 < old.resident_vram_blocks < 8
    assert any("10055 tokens, 40000 vision patches" in msg and "1.00 GiB fixed weights" in msg for msg in log)
    assert not old._handles and not encoder.model._forward_pre_hooks
    runner._run_stage1_text_encoder(pipe, inputs, device, video_dtype=torch.bfloat16)
    assert runner._te_offloader is old
    runner._run_stage1_text_encoder(pipe, {"input_ids": torch.empty(1, 24)}, device, video_dtype=torch.bfloat16)
    assert runner._te_offloader is None
    # The next image call returns to its original profile-based layer count.
    runner._run_stage1_text_encoder(pipe, {}, device)
    assert runner._te_offloader.resident_vram_blocks == 3
    assert not any(layer._forward_hooks or layer._forward_pre_hooks for layer in encoder.model.language_model.layers)


@pytest.mark.parametrize("free_gib,keep_warm", [(2, False), (8, True)])
def test_cached_keyframe_checks_space_before_moving_vae(monkeypatch, tmp_path, free_gib, keep_warm):
    class CheckedVaeTransfer(Exception):
        pass

    runner = h3.RealMiniMaxH3Runner(EngineConfig(weights_dir=tmp_path), Mock(sleeping=False))
    runner._dit_on_gpu = True

    class Vae(nn.Identity):
        def to(self, device):
            assert runner._dit_on_gpu is keep_warm
            raise CheckedVaeTransfer

    runner._pipe = SimpleNamespace(
        blocks=SimpleNamespace(sub_blocks={"before_encode": lambda p, s: (p, s)}),
        vae=Vae(), transformer=nn.Identity(),
    )
    image = Image.new("RGB", (32, 32))
    cache_key = f"FL2VA|prompt|832x480|{h3._image_digest(image)}|none"
    runner._prompt_embed_cache[cache_key] = (torch.zeros(1), torch.zeros(1))
    monkeypatch.setattr(runner, "_ensure_loaded", Mock())
    monkeypatch.setattr(h3, "resolve_compute_device_and_dtype", lambda: (torch.device("cpu"), torch.float32))
    monkeypatch.setattr(h3, "_build_minimax_pipeline_state", lambda p, inputs: Mock())
    monkeypatch.setattr(h3, "device_budget_bytes", lambda *_: free_gib * memory.GIB)
    with pytest.raises(CheckedVaeTransfer):
        runner.generate_video("FL2VA", "prompt", 832, 480, 73, 20, 42, start_image=image)


def test_warm_video_replans_and_releases_previous_offload_hooks(monkeypatch, tmp_path):
    # Exercise the real block manager's lifecycle entirely on CPU.
    model = nn.Module()
    model.transformer_blocks = nn.ModuleList(nn.Linear(1, 1) for _ in range(8))
    runner = h3.RealMiniMaxH3Runner(EngineConfig(weights_dir=tmp_path), Mock())
    runner._dit_on_gpu = True
    runner._dit_stager = Mock()
    old_stager = runner._dit_stager
    pipe = SimpleNamespace(transformer=model, blocks=SimpleNamespace(sub_blocks={"denoise": lambda p, s: (p, s)}))
    real_manager = h3.StrataBlockOffloadManager
    def cpu_manager(blocks, device, resident_vram_blocks):
        return real_manager(blocks, torch.device("cpu"), resident_vram_blocks)

    monkeypatch.setattr(h3, "StrataBlockOffloadManager", cpu_manager)
    monkeypatch.setattr(h3, "PinnedModuleStager", lambda module, device: Mock())
    monkeypatch.setattr(h3, "clear_device_cache", lambda device: None)
    monkeypatch.setattr(h3, "prefer_cudnn_sdpa", lambda device: nullcontext())
    # Each tiny linear simulates one GiB of loaded checkpoint tensors.
    monkeypatch.setattr(h3, "module_bytes", lambda module: memory.module_bytes(module) * memory.GIB // 8)
    budget = Mock(return_value=13 * memory.GIB)
    monkeypatch.setattr(h3, "device_budget_bytes", budget)

    def denoise(rows):
        counts = {}
        runner._run_stage2_denoise(
            "FL2VA", pipe, {}, torch.device("cuda"), torch.bfloat16, True,
            lambda resident, streamed: "", workload=(rows, memory.GIB), block_residency=counts,
        )
        return counts

    counts = denoise(4096)
    old_stager.release.assert_called_once()
    assert budget.call_args.args[2] == 8 * memory.GIB
    offloader = runner._dit_offloader
    assert counts == {"vram_counter_blocks": offloader.resident_vram_blocks,
                      "ram_pantry_blocks": 8 - offloader.resident_vram_blocks}
    assert offloader.resident_vram_blocks < 8 and not runner._dit_on_gpu
    assert not offloader._handles
    denoise(4096)
    assert runner._dit_offloader is offloader
    assert denoise(100) == {"vram_counter_blocks": 8, "ram_pantry_blocks": 0}
    assert runner._dit_offloader is None and runner._dit_on_gpu
    assert not any(block._forward_hooks or block._forward_pre_hooks for block in model.transformer_blocks)
    assert pipe.transformer is model
