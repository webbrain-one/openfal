"""Estimate working space for the real H3 video pipeline from its current request."""

from dataclasses import dataclass
from typing import Any, Sequence

import torch

GIB = 1024**3


def module_bytes(module: torch.nn.Module) -> int:
    parameters = sum(t.numel() * t.element_size() for t in module.parameters())
    return parameters + sum(t.numel() * t.element_size() for t in module.buffers())


def device_budget_bytes(device: torch.device, profile_gib: float, resident_bytes: int = 0) -> int:
    """Capacity available to this stage, including cache and its own warm weights."""
    limit = int(profile_gib * GIB)
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        cached = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
        return min(limit, total, free + cached + resident_bytes)
    if device.type == "mps" and hasattr(torch.mps, "recommended_max_memory"):
        try:
            recommended = torch.mps.recommended_max_memory()
        except RuntimeError:  # The SDK method can be unavailable on older macOS versions.
            recommended = 0
        if recommended > 0:
            limit = min(limit, recommended)
        return max(0, min(limit, limit - torch.mps.current_allocated_memory() + resident_bytes))
    return limit


def video_workload(pipe: Any, state: Any) -> tuple[int, int]:
    """Count packed denoiser rows and estimate the memory for the later VAE decode."""
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
        align_num_frames, audio_latent_num_frames, video_latent_num_frames,
    )

    frames = align_num_frames(state.get("num_frames"), pipe.vae_frames_per_chunk, pipe.vae_latents_per_chunk)
    latent_frames = video_latent_num_frames(frames, pipe.vae_frames_per_chunk, pipe.vae_latents_per_chunk)
    _, patch_h, patch_w = pipe.patch_size
    ratio = pipe.vae_spatial_compression_ratio
    height, width = state.get("height"), state.get("width")
    target_rows = latent_frames * (height // (ratio * patch_h)) * (width // (ratio * patch_w))
    target_rows += audio_latent_num_frames(frames) * pipe.audio_channels
    # Encoded conditions already include the configured image short edge, the video
    # time compression and any reference soundtrack. Read shapes without moving tensors.
    visual_rows = sum(
        t.shape[2] * (t.shape[3] // patch_h) * (t.shape[4] // patch_w)
        for t in (state.get("condition_latents") or [])
    )
    audio_rows = sum(t.shape[0] for t in (state.get("audio_condition_latents") or []))
    rows = target_rows + visual_rows + audio_rows + state.get("text_token_tags").shape[0]
    pixels = frames * height * width
    decode_bytes = module_bytes(pipe.vae) + module_bytes(pipe.audio_vae) + vae_working_bytes(pixels)
    return rows, decode_bytes


def vae_working_bytes(pixels: int) -> int:
    # Allow for tiled VAE workspaces and one full RGB FP32 input/output tensor.
    return 3 * GIB + pixels * 3 * 4


def encoder_working_bytes(tokens: int, vision_patches: int, dtype: torch.dtype) -> int:
    # The 5090's pruned INT8 encoder reached 32 GiB allocated with 48 resident
    # layers and 11,264 visual tokens. Allow workspace for the language prefill
    # and visual features at their actual shapes (four unmerged patches per
    # visual token), plus fixed kernel scratch and allocator headroom.
    return 2 * GIB + dtype.itemsize * 1024 * (176 * tokens + 32 * vision_patches)


def resident_blocks_for_stage(
    block_sizes: Sequence[int], fixed_bytes: int, capacity: int, workspace: int, device_type: str,
) -> int:
    remaining = capacity - workspace - fixed_bytes
    if sum(block_sizes) <= remaining:
        return len(block_sizes)
    # CUDA overlaps one active block with one prefetched block.
    slots = 2 if device_type == "cuda" else 1
    remaining -= slots * max(block_sizes, default=0)
    resident = 0
    for size in block_sizes:
        if size > remaining:
            break
        remaining -= size
        resident += 1
    return resident


@dataclass(frozen=True)
class VideoMemoryPlan:
    resident_blocks: int
    workspace_bytes: int
    keep_warm: bool


def plan_video_memory(
    block_sizes: Sequence[int], fixed_bytes: int, capacity: int, rows: int,
    dtype: torch.dtype, decode_bytes: int, device_type: str,
) -> VideoMemoryPlan:
    # The RTX 5090 Ref2VA fixture adds 16,896 packed rows at 2048 vs 1024:
    # each still adds both VAE rows and Qwen vision tokens. The whole-request
    # allocator peak grew by 5,005 MiB. Use 320 KiB per BF16 row as a planning
    # estimate, plus 4 GiB for fixed workspaces, and scale the row term for FP32.
    workspace = 4 * GIB + rows * (160 * 1024) * dtype.itemsize
    resident = resident_blocks_for_stage(block_sizes, fixed_bytes, capacity, workspace, device_type)
    keep_warm = (
        resident == len(block_sizes) and device_type == "cuda"
        and sum(block_sizes) + fixed_bytes + decode_bytes <= capacity
    )
    return VideoMemoryPlan(resident, workspace, keep_warm)
