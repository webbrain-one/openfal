"""
MIT-licensed PyTorch quantized linear/embedding layers and Strata 3-Tier asynchronous
block streaming offloader.

Supports:
1. `int8_convrot`: Regular Hadamard activation/embedding rotation (`group_size=256`) paired with
   `torch.int8` weights and per-output-channel (or scalar) `float32` scales — matching the
   pre-quantized `Comfy-Org` checkpoints (`Qwen-Image-2.1`, `Qwen3-VL`, `MiniMax-H3`) while
   keeping weights 8-bit in GPU VRAM and pinned CPU RAM.
2. `fp8_scaled`: `torch.float8_e4m3fn` weights paired with `weight_scale` / `scale_weight`
   `float32` scaling factors (`Wan 2.2`, `MiniMax-H3`).
3. `int8_tensorwise`: plain per-row `torch.int8` weights with `float32` scales and no Hadamard
   rotation. The Hadamard transform is applied only when the checkpoint's per-tensor `.comfy_quant`
   metadata declares `"convrot": true`; tensors that omit it (for example `SulphurAI/Sulphur-3`
   `quantized/s3_raw_int8.safetensors`) are dequantized directly.
4. `StrataBlockOffloadManager`: Keeps `resident_vram_blocks` permanently on GPU (Counter) and
   streams remaining DiT blocks from read-only pinned host CPU RAM (Pantry) via async CUDA
   H2D `Stream` prefetching — evicting by restoring O(1) pinned CPU tensor handles with zero
   D2H copy overhead.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from openfal.runtime.common import mps_supports_fp8

_FP8_DTYPES = frozenset(
    getattr(torch, name) for name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
    if hasattr(torch, name)
)

_FP8_SCALED_MM_CAPABLE: Dict[int, bool] = {}
_INT8_MM_CAPABLE: Dict[int, bool] = {}


def _cuda_fp8_scaled_mm_supported(device: torch.device) -> bool:
    if device.type != "cuda" or os.environ.get("OPENFAL_FP8_SCALED_MM", "1") == "0":
        return False
    if not hasattr(torch, "_scaled_mm") or not hasattr(torch, "float8_e4m3fn"):
        return False
    idx = 0 if device.index is None else int(device.index)
    cached = _FP8_SCALED_MM_CAPABLE.get(idx)
    if cached is not None:
        return cached
    ok = False
    try:
        if torch.cuda.is_available() and torch.cuda.get_device_capability(idx) >= (8, 9):
            a = torch.zeros((16, 16), device=device, dtype=torch.float8_e4m3fn)
            b = torch.zeros((16, 16), device=device, dtype=torch.float8_e4m3fn).t()
            s = torch.ones((1,), device=device, dtype=torch.float32)
            out = torch._scaled_mm(a, b, scale_a=s, scale_b=s, out_dtype=torch.bfloat16, use_fast_accum=True)
            if isinstance(out, tuple):
                out = out[0]
            ok = out.shape == (16, 16)
    except Exception:
        ok = False
    _FP8_SCALED_MM_CAPABLE[idx] = ok
    return ok


def _cuda_int8_mm_supported(device: torch.device) -> bool:
    if device.type != "cuda" or os.environ.get("OPENFAL_INT8_MM", "1") == "0":
        return False
    if not hasattr(torch, "_int_mm"):
        return False
    idx = 0 if device.index is None else int(device.index)
    cached = _INT8_MM_CAPABLE.get(idx)
    if cached is not None:
        return cached
    ok = False
    try:
        if torch.cuda.is_available() and torch.cuda.get_device_capability(idx) >= (8, 0):
            a = torch.zeros((32, 16), device=device, dtype=torch.int8)
            b = torch.zeros((16, 16), device=device, dtype=torch.int8).t()
            out = torch._int_mm(a, b)
            ok = out.shape == (32, 16) and out.dtype == torch.int32
    except Exception:
        ok = False
    _INT8_MM_CAPABLE[idx] = ok
    return ok


def _storage_device(tensor: torch.Tensor, device: torch.device) -> torch.device:
    if device.type == "mps" and tensor.dtype in _FP8_DTYPES and not mps_supports_fp8(tensor.dtype):
        return torch.device("cpu")
    return device


class _QuantizedStorageMixin:
    """Keep checkpoint bytes/scales intact when a parent moves or casts models."""

    _weight_buffer_name: str

    def _apply(self, fn, recurse=True):
        weight = self._buffers.pop(self._weight_buffer_name)
        scale = self._buffers.pop("weight_scale")
        moved_weight, moved_scale = weight, scale
        try:
            result = super()._apply(fn, recurse=recurse)
            device = self._dtype_anchor.device
            moved_weight = weight.to(device=_storage_device(weight, device))
            moved_scale = scale.to(device=device, dtype=torch.float32)
            return result
        finally:
            # Even a failed device transfer must leave a recoverable state_dict.
            self._buffers[self._weight_buffer_name] = moved_weight
            self._buffers["weight_scale"] = moved_scale


_HADAMARD_CACHE: Dict[Tuple[int, str, str], torch.Tensor] = {}


def build_hadamard_matrix(
    group_size: int = 256,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Construct the normalized regular orthogonal Hadamard matrix H_G used by ConvRot.

    For powers of 4 (including group_size=256), matches `comfy_kitchen` via Kronecker
    powers of the regular H_4 block:
        [[ 1,  1,  1, -1],
         [ 1,  1, -1,  1],
         [ 1, -1,  1,  1],
         [-1,  1,  1,  1]] / sqrt(G)
    so activations/outliers spread uniformly across rows while remaining symmetric orthogonal
    (H_G^T == H_G and H_G @ H_G^T == I_G).
    """
    if group_size <= 0 or (group_size & (group_size - 1)) != 0:
        raise ValueError(f"group_size must be a positive power of 2, got {group_size}")

    dev = torch.device(device) if device is not None else torch.device("cpu")
    key = (group_size, str(dev), str(dtype))
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached

    if group_size >= 4 and int(round(math.log(group_size, 4))) ** 2 >= 0 and (4 ** int(round(math.log(group_size, 4))) == group_size):
        h4 = torch.tensor(
            [[1.0, 1.0, 1.0, -1.0], [1.0, 1.0, -1.0, 1.0], [1.0, -1.0, 1.0, 1.0], [-1.0, 1.0, 1.0, 1.0]],
            dtype=torch.float32,
        )
        cur = h4
        size = 4
        while size < group_size:
            cur = torch.kron(cur, h4)
            size *= 4
        cur = cur / math.sqrt(float(group_size))
    else:
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        h2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32) * inv_sqrt2
        cur = h2
        size = 2
        while size < group_size:
            cur = torch.kron(h2, cur)
            size *= 2

    out = cur.to(device=dev, dtype=dtype).contiguous()
    _HADAMARD_CACHE[key] = out
    return out


def apply_group_hadamard(x: torch.Tensor, group_size: int = 256) -> torch.Tensor:
    """Apply block-diagonal orthogonal Hadamard transform along the last dimension."""
    if group_size <= 1 or x.shape[-1] % group_size != 0:
        return x
    h = build_hadamard_matrix(group_size=group_size, device=x.device, dtype=x.dtype)
    orig_shape = x.shape
    return (x.reshape(-1, group_size) @ h).reshape(orig_shape)


def _norm_scale_tensor(scale: Optional[torch.Tensor], out_features: int) -> torch.Tensor:
    if scale is None:
        return torch.ones((1, 1), dtype=torch.float32)
    s = scale.detach().to(dtype=torch.float32)
    if s.ndim == 0:
        return s.reshape(1, 1)
    if s.ndim == 1:
        if s.numel() == 1:
            return s.reshape(1, 1)
        if s.numel() == out_features:
            return s.reshape(out_features, 1)
    return s.reshape(out_features, -1) if s.shape[0] == out_features else s


class StrataConvRotLinear(_QuantizedStorageMixin, nn.Module):
    """
    8-bit INT8 weight-resident Linear layer with optional ConvRot activation rotation.

    Parameters remain stored as `torch.int8` (1 byte/weight) in CPU RAM or GPU VRAM and are
    scaled to the activation dtype on the fly during forward computation.
    """

    _weight_buffer_name = "weight_i8"

    def __init__(
        self,
        weight_i8: torch.Tensor,
        weight_scale: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        convrot: bool = True,
        group_size: int = 256,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        if weight_i8.ndim != 2:
            raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight_i8.shape)}")
        self.out_features, self.in_features = weight_i8.shape
        self.convrot = bool(convrot and (self.in_features % group_size == 0))
        self.group_size = int(group_size)
        self._dtype_anchor = nn.Parameter(torch.empty(0, dtype=compute_dtype), requires_grad=False)

        self.register_buffer("weight_i8", weight_i8.detach().to(torch.int8).contiguous(), persistent=True)
        self.register_buffer(
            "weight_scale",
            _norm_scale_tensor(weight_scale, self.out_features).contiguous(),
            persistent=True,
        )
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
        else:
            self.bias = None

    def dequantized_weight(self, dtype: torch.dtype) -> torch.Tensor:
        w = self.weight_i8.to(dtype=dtype) * self.weight_scale.to(device=self.weight_i8.device, dtype=dtype)
        if self.convrot:
            # Since W_rot = W_orig @ H_G and H_G is symmetric orthogonal, W_orig = W_rot @ H_G
            w = apply_group_hadamard(w, group_size=self.group_size)
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Rotate input x along K -> compute INT8*scale matmul without permanently rotating W
        # (equivalent because (x H_G) (W_rot)^T = x H_G H_G^T W_orig^T = x W_orig^T).
        x_in = apply_group_hadamard(x, group_size=self.group_size) if self.convrot else x
        b = (
            self.bias
            if (self.bias is None or (self.bias.device == x.device and self.bias.dtype == x.dtype))
            else self.bias.to(device=x.device, dtype=x.dtype)
        )

        # Native INT8 Tensor Core GEMM on CUDA (ConvRot smooths activation outliers for clean INT8)
        if (
            self.weight_i8.device == x.device
            and x.dtype in (torch.bfloat16, torch.float16)
            and self.in_features % 8 == 0
            and self.out_features % 8 == 0
            and self.weight_scale.shape[-1] == 1
            and _cuda_int8_mm_supported(x.device)
        ):
            x_2d = x_in.reshape(-1, self.in_features)
            m = x_2d.shape[0]
            if m > 0:
                x_amax = (
                    torch.linalg.vector_norm(x_2d, ord=float("inf"), dim=-1, keepdim=True)
                    .to(torch.float32)
                    .clamp_(min=1e-12)
                )
                x_scale = x_amax / 127.0
                x_i8 = (x_2d * (127.0 / x_amax).to(x_2d.dtype)).round_().clamp_(-127, 127).to(torch.int8)
                target_m = max(24, ((m + 7) // 8) * 8)
                pad = target_m - m
                if pad > 0:
                    x_i8 = F.pad(x_i8, (0, 0, 0, pad))
                out_i32 = torch._int_mm(x_i8.contiguous(), self.weight_i8.t())
                if pad > 0:
                    out_i32 = out_i32[:m]
                scale_b = self.weight_scale.reshape(1, -1)
                out = (out_i32.to(torch.float32) * (x_scale * scale_b)).to(x.dtype)
                if b is not None:
                    out = out + b
                return out.reshape(*x.shape[:-1], self.out_features)

        # Output-scaled fallback avoids allocating a second [out, in] weight matrix when scale is per-row/scalar
        if self.weight_scale.shape[-1] == 1:
            out = F.linear(x_in, self.weight_i8.to(device=x.device, dtype=x.dtype))
            out = out * self.weight_scale.to(device=x.device, dtype=x.dtype).reshape(-1)
            if b is not None:
                out = out + b
            return out

        w_deq = self.weight_i8.to(device=x.device, dtype=x.dtype) * self.weight_scale.to(
            device=x.device, dtype=x.dtype
        )
        return F.linear(x_in, w_deq, b)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, convrot={self.convrot}, group_size={self.group_size}"
        )


class StrataConvRotEmbedding(_QuantizedStorageMixin, nn.Module):
    """8-bit INT8 Embedding table supporting ConvRot unrotation on looked-up rows."""

    _weight_buffer_name = "weight_i8"

    def __init__(
        self,
        weight_i8: torch.Tensor,
        weight_scale: Optional[torch.Tensor] = None,
        convrot: bool = True,
        group_size: int = 256,
        padding_idx: Optional[int] = None,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.num_embeddings, self.embedding_dim = weight_i8.shape
        self.convrot = bool(convrot and (self.embedding_dim % group_size == 0))
        self.group_size = int(group_size)
        self.padding_idx = padding_idx
        self._dtype_anchor = nn.Parameter(torch.empty(0, dtype=compute_dtype), requires_grad=False)

        self.register_buffer("weight_i8", weight_i8.detach().to(torch.int8).contiguous(), persistent=True)
        self.register_buffer(
            "weight_scale",
            _norm_scale_tensor(weight_scale, self.num_embeddings).contiguous(),
            persistent=True,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        rows_i8 = F.embedding(input_ids, self.weight_i8, padding_idx=self.padding_idx)
        compute_dtype = self._dtype_anchor.dtype
        if self.weight_scale.shape[0] == self.num_embeddings:
            scales = F.embedding(input_ids, self.weight_scale)
        else:
            scales = self.weight_scale
        rows = rows_i8.to(dtype=compute_dtype) * scales.to(device=rows_i8.device, dtype=compute_dtype)
        if self.convrot:
            rows = apply_group_hadamard(rows, group_size=self.group_size)
        return rows


class StrataFP8ScaledLinear(_QuantizedStorageMixin, nn.Module):
    """
    1-byte-per-weight FP8 E4M3 Linear layer with `weight_scale` / `scale_weight` support.

    Compatible with `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` (`scale_weight`) and
    `Comfy-Org/MiniMax-H3` (`weight_scale`).
    """

    _weight_buffer_name = "weight_fp8"

    def __init__(
        self,
        weight_fp8: torch.Tensor,
        weight_scale: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        if weight_fp8.ndim != 2:
            raise ValueError(f"Expected 2D FP8 weight tensor, got shape {tuple(weight_fp8.shape)}")
        self.out_features, self.in_features = weight_fp8.shape
        self._dtype_anchor = nn.Parameter(torch.empty(0, dtype=compute_dtype), requires_grad=False)
        self.register_buffer("weight_fp8", weight_fp8.detach().contiguous(), persistent=True)
        self.register_buffer(
            "weight_scale",
            _norm_scale_tensor(weight_scale, self.out_features).contiguous(),
            persistent=True,
        )
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
        else:
            self.bias = None

    @property
    def weight(self) -> torch.Tensor:
        """Expose a normal compute-dtype weight for Linear-compatible callers.

        Transformers' UMT5 feed-forward layers inspect ``wo.weight.dtype`` before
        calling it. Exposing the stored FP8 buffer would make them cast activations
        to FP8, which is not the computation dtype. Do not cache this dense view:
        the persistent weight must remain one byte per element.
        """
        return self._dequantized_weight(self._dtype_anchor.device, self._dtype_anchor.dtype)

    def _dequantized_weight(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        # Decode BEFORE crossing devices: Tensor.to(device=..., dtype=...) can
        # otherwise try allocating unsupported FP8 storage on Metal first.
        weight = self.weight_fp8.to(dtype=dtype).to(device=device)
        return weight * self.weight_scale.to(device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = (
            self.bias
            if (self.bias is None or (self.bias.device == x.device and self.bias.dtype == x.dtype))
            else self.bias.to(device=x.device, dtype=x.dtype)
        )

        # Native FP8 Tensor Core GEMM (`torch._scaled_mm`) on CUDA SM >= 8.9 (Ada/Hopper/Blackwell)
        if (
            self.weight_fp8.device == x.device
            and self.weight_fp8.dtype == torch.float8_e4m3fn
            and x.dtype in (torch.bfloat16, torch.float16)
            and self.weight_scale.numel() == 1
            and self.in_features % 16 == 0
            and self.out_features % 16 == 0
            and _cuda_fp8_scaled_mm_supported(x.device)
        ):
            x_2d = x.reshape(-1, self.in_features)
            m = x_2d.shape[0]
            if m > 0:
                x_amax = torch.linalg.vector_norm(x_2d, ord=float("inf")).to(torch.float32).clamp_(min=1e-12)
                scale_a = (x_amax / 448.0).reshape(1)
                inv_scale = (448.0 / x_amax).to(x_2d.dtype)
                x_fp8 = (x_2d * inv_scale).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn)
                out = torch._scaled_mm(
                    x_fp8,
                    self.weight_fp8.t(),
                    scale_a=scale_a,
                    scale_b=self.weight_scale.reshape(1),
                    bias=b,
                    out_dtype=x.dtype,
                    use_fast_accum=True,
                )
                if isinstance(out, tuple):
                    out = out[0]
                return out.reshape(*x.shape[:-1], self.out_features)

        if self.weight_fp8.device == x.device and self.weight_scale.shape[-1] == 1:
            out = F.linear(x, self.weight_fp8.to(dtype=x.dtype))
            out = out * self.weight_scale.to(device=x.device, dtype=x.dtype).reshape(-1)
            if b is not None:
                out = out + b
            return out

        w_deq = self._dequantized_weight(x.device, x.dtype)
        return F.linear(x, w_deq, b)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, dtype={self.weight_fp8.dtype}"
        )


def parse_comfy_quant_meta(raw: Optional[torch.Tensor]) -> Dict[str, Any]:
    """Decode Comfy's uint8 UTF-8 JSON tensor metadata (`*.comfy_quant`)."""
    if raw is None:
        return {}
    try:
        arr = raw.detach().cpu().to(torch.uint8).numpy().tobytes()
        return json.loads(arr.decode("utf-8"))
    except Exception:
        return {}


def _get_parent_and_attr(root: nn.Module, dotted_name: str) -> Tuple[nn.Module, str]:
    parts = dotted_name.split(".")
    cur: nn.Module = root
    for p in parts[:-1]:
        cur = getattr(cur, p)
    return cur, parts[-1]


def quantized_module_swap_from_state_dict(
    model: nn.Module,
    state_dict: Dict[str, torch.Tensor],
    compute_dtype: torch.dtype = torch.bfloat16,
    embedding_names: Iterable[str] = (),
) -> Tuple[List[str], List[str]]:
    """
    Replace `nn.Linear` (and optionally `nn.Embedding`) modules inside `model` with
    `StrataConvRotLinear` / `StrataFP8ScaledLinear` / `StrataConvRotEmbedding` wherever
    the checkpoint `state_dict` stores quantized weights, and load all remaining unquantized
    parameters directly into `model`.

    Returns `(missing_keys, unexpected_keys)` relative to remaining modules.
    """
    consumed: set[str] = set()
    handled_missing: set[str] = set()
    emb_set = set(embedding_names)
    swapped = 0

    module_map = dict(model.named_modules())
    for mod_name, mod in module_map.items():
        w_key = f"{mod_name}.weight" if mod_name else "weight"
        if w_key not in state_dict:
            continue
        w_tensor = state_dict[w_key]
        scale_key = None
        for candidate in (f"{mod_name}.weight_scale", f"{mod_name}.scale_weight"):
            if candidate in state_dict:
                scale_key = candidate
                break
        qmeta_key = f"{mod_name}.comfy_quant"
        qmeta = parse_comfy_quant_meta(state_dict.get(qmeta_key))
        is_i8 = w_tensor.dtype == torch.int8
        is_fp8 = w_tensor.dtype in _FP8_DTYPES

        b_key = f"{mod_name}.bias"
        b_tensor = state_dict.get(b_key)
        s_tensor = state_dict.get(scale_key) if scale_key else None

        is_convrot = bool(qmeta.get("convrot", False))
        group_size = int(qmeta.get("convrot_groupsize", 256))

        if (isinstance(mod, nn.Embedding) or mod_name in emb_set) and is_i8:
            parent, attr = _get_parent_and_attr(model, mod_name)
            rep = StrataConvRotEmbedding(
                weight_i8=w_tensor,
                weight_scale=s_tensor,
                convrot=is_convrot,
                group_size=group_size,
                padding_idx=getattr(mod, "padding_idx", None),
                compute_dtype=compute_dtype,
            )
            setattr(parent, attr, rep)
            consumed.update(k for k in (w_key, scale_key, qmeta_key) if k)
            swapped += 1
        elif isinstance(mod, nn.Linear) and is_i8:
            parent, attr = _get_parent_and_attr(model, mod_name)
            rep = StrataConvRotLinear(
                weight_i8=w_tensor,
                weight_scale=s_tensor,
                bias=b_tensor.to(compute_dtype) if b_tensor is not None else None,
                convrot=is_convrot,
                group_size=group_size,
                compute_dtype=compute_dtype,
            )
            setattr(parent, attr, rep)
            consumed.update(k for k in (w_key, scale_key, qmeta_key, b_key) if k and k in state_dict)
            if b_key in state_dict:
                handled_missing.add(b_key)
            swapped += 1
        elif isinstance(mod, nn.Linear) and is_fp8:
            parent, attr = _get_parent_and_attr(model, mod_name)
            rep = StrataFP8ScaledLinear(
                weight_fp8=w_tensor,
                weight_scale=s_tensor,
                bias=b_tensor.to(compute_dtype) if b_tensor is not None else None,
                compute_dtype=compute_dtype,
            )
            setattr(parent, attr, rep)
            for k in (
                w_key,
                scale_key,
                qmeta_key,
                b_key,
                f"{mod_name}.scale_input",
                f"{mod_name}.input_scale",
            ):
                if k and k in state_dict:
                    consumed.add(k)
            if b_key in state_dict:
                handled_missing.add(b_key)
            swapped += 1

    # Load all remaining unquantized tensors (norms, RoPE tables, biases, BF16/FP16 layers, etc.)
    keep_fp32 = list(getattr(model, "_keep_in_fp32_modules", None) or [])
    if "quant_conv" in keep_fp32 and "decoder.proj_in" not in keep_fp32:
        keep_fp32.append("decoder.proj_in")

    remainder: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if k in consumed:
            continue
        if k.endswith((".comfy_quant", ".config", ".scale_input", ".input_scale", "scaled_fp8")):
            continue
        if v.is_floating_point():
            target_dt = torch.float32 if any(pat in k for pat in keep_fp32) else compute_dtype
            remainder[k] = v.to(dtype=target_dt)
        else:
            remainder[k] = v

    res = model.load_state_dict(remainder, strict=False, assign=True)
    # Filter out keys owned by swapped modules from missing_keys if assign didn't touch them
    missing = [
        k
        for k in res.missing_keys
        if k not in handled_missing and not k.endswith((".weight_i8", ".weight_fp8", ".weight_scale", "._dtype_anchor"))
    ]
    return missing, list(res.unexpected_keys)


class StrataBlockOffloadManager:
    """
    Strata 3-Tier Async Block Streamer for real PyTorch Transformer blocks (`nn.ModuleList`).

    - Tier 1 (VRAM Counter): Blocks `[0 .. resident_vram_blocks - 1]` stay permanently on `device`.
    - Tier 2 (Host RAM Pantry): Blocks `[resident_vram_blocks .. N - 1]` stay backed by read-only
      pinned CPU tensors (`pin_memory=True` on CUDA) occupying 0 VRAM at rest.
      Before each Pantry block executes:
        * Wait for its async H2D prefetch event (or load synchronously if not prefetched).
        * Enqueue async H2D prefetch for `block_idx + 1` on a dedicated CUDA transfer stream.
      After each Pantry block finishes:
        * Restore the module's tensor references directly to the read-only pinned CPU backing
          buffers in O(1) microseconds (zero D2H copy back over PCIe!).
    """

    def __init__(
        self,
        blocks: nn.ModuleList,
        device: torch.device,
        resident_vram_blocks: int,
        pin_memory: bool = True,
        on_block_step: Optional[Callable[[int, Optional[int], float], None]] = None,
    ):
        self.blocks = blocks
        self.total_blocks = len(blocks)
        self.device = torch.device(device)
        self.resident_vram_blocks = max(0, min(int(resident_vram_blocks), self.total_blocks))
        self.on_block_step = on_block_step

        self._use_cuda_stream = self.device.type == "cuda" and torch.cuda.is_available()
        self._prefetch_stream: Optional[Any] = (
            torch.cuda.Stream(device=self.device) if self._use_cuda_stream else None
        )
        self._pinned_cpu_backing: Dict[int, Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]] = {}
        self._staged_gpu_tensors: Dict[int, Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Any]] = {}
        self._active_gpu_blocks: set[int] = set()
        self._retired_compute_events: deque[Any] = deque()
        self._handles: List[Any] = []
        self._pin_cpu = bool(pin_memory and self._use_cuda_stream)

    def prepare(self) -> None:
        """Place Counter blocks on GPU and pin Pantry blocks in host CPU RAM (idempotent for Pantry)."""
        for idx, block in enumerate(self.blocks):
            if idx < self.resident_vram_blocks:
                block.to(self.device)
                continue

            if idx in self._pinned_cpu_backing:
                continue

            # Ensure Pantry blocks sit on CPU first (and optionally pin floating/int8 tensors)
            block.to("cpu")
            p_back: Dict[str, torch.Tensor] = {}
            b_back: Dict[str, torch.Tensor] = {}
            for name, param in block.named_parameters(recurse=True):
                t = param.data.detach().contiguous()
                if self._pin_cpu and not t.is_pinned():
                    try:
                        t = t.pin_memory()
                    except RuntimeError:
                        pass
                param.data = t
                p_back[name] = t
            for name, buf in block.named_buffers(recurse=True):
                if buf is None:
                    continue
                t = buf.detach().contiguous()
                # Keep float8 CPU backing unpinned/safe or pinned when supported
                if self._pin_cpu and not t.is_pinned():
                    try:
                        t = t.pin_memory()
                    except RuntimeError:
                        pass
                self._assign_nested_buffer(block, name, t)
                b_back[name] = t

            self._pinned_cpu_backing[idx] = (p_back, b_back)

    @staticmethod
    def _assign_nested_parameter(root: nn.Module, dotted: str, tensor: torch.Tensor) -> None:
        parent, attr = _get_parent_and_attr(root, dotted)
        param = getattr(parent, attr)
        param.data = tensor

    @staticmethod
    def _assign_nested_buffer(root: nn.Module, dotted: str, tensor: torch.Tensor) -> None:
        parent, attr = _get_parent_and_attr(root, dotted)
        parent._buffers[attr] = tensor

    def _wait_for_staging_slot(self) -> None:
        """Bound active, prefetched, and not-yet-reclaimable weights to two blocks.

        A post hook runs before CUDA forward kernels finish. ``record_stream``
        keeps their allocations alive, but by itself allows the host to enqueue
        the whole model and grow VRAM far beyond the two streaming slots. Reclaim
        the previous block before allocating the next prefetch. The next transfer
        can then overlap the current block's forward as usual.
        """
        if not self._use_cuda_stream:
            return
        while self._retired_compute_events and self._retired_compute_events[0].query():
            self._retired_compute_events.popleft()
        while len(self._active_gpu_blocks) + len(self._staged_gpu_tensors) + len(self._retired_compute_events) >= 2:
            if not self._retired_compute_events:
                raise RuntimeError("Both CUDA streaming slots are still active; cannot prefetch another block")
            self._retired_compute_events.popleft().synchronize()

    def _start_prefetch(self, idx: int) -> None:
        if idx < self.resident_vram_blocks or idx >= self.total_blocks:
            return
        if idx in self._staged_gpu_tensors:
            return
        self._wait_for_staging_slot()
        p_back, b_back = self._pinned_cpu_backing[idx]
        p_gpu: Dict[str, torch.Tensor] = {}
        b_gpu: Dict[str, torch.Tensor] = {}

        if self._prefetch_stream is not None:
            evt = torch.cuda.Event()
            with torch.cuda.stream(self._prefetch_stream):
                for name, t in p_back.items():
                    p_gpu[name] = t.to(self.device, non_blocking=True)
                for name, t in b_back.items():
                    b_gpu[name] = t.to(_storage_device(t, self.device), non_blocking=True)
                evt.record(self._prefetch_stream)
            self._staged_gpu_tensors[idx] = (p_gpu, b_gpu, evt)
        else:
            for name, t in p_back.items():
                p_gpu[name] = t.to(self.device)
            for name, t in b_back.items():
                b_gpu[name] = t.to(_storage_device(t, self.device))
            self._staged_gpu_tensors[idx] = (p_gpu, b_gpu, None)

    def _activate_block(self, idx: int) -> float:
        t0 = time.perf_counter()
        block = self.blocks[idx]
        if idx < self.resident_vram_blocks:
            return 0.0
        if idx not in self._staged_gpu_tensors:
            self._start_prefetch(idx)
        p_gpu, b_gpu, evt = self._staged_gpu_tensors.pop(idx)
        if evt is not None:
            compute_stream = torch.cuda.current_stream(self.device)
            compute_stream.wait_event(evt)
            # These allocations belong to the transfer stream. Forward kernels
            # execute asynchronously on the compute stream, while the post hook
            # immediately restores CPU backing and releases the GPU references.
            # Without record_stream the transfer allocator can overwrite weights
            # that are still being read by an in-flight forward pass.
            for tensor in (*p_gpu.values(), *b_gpu.values()):
                tensor.record_stream(compute_stream)
        for name, t in p_gpu.items():
            self._assign_nested_parameter(block, name, t)
        for name, t in b_gpu.items():
            self._assign_nested_buffer(block, name, t)
        if self._use_cuda_stream:
            self._active_gpu_blocks.add(idx)
        return (time.perf_counter() - t0) * 1000.0

    def _evict_block(self, idx: int) -> None:
        if idx < self.resident_vram_blocks:
            return
        block = self.blocks[idx]
        p_back, b_back = self._pinned_cpu_backing[idx]
        for name, t in p_back.items():
            self._assign_nested_parameter(block, name, t)
        for name, t in b_back.items():
            self._assign_nested_buffer(block, name, t)
        if idx in self._active_gpu_blocks:
            self._active_gpu_blocks.remove(idx)
            # Record after dropping module references so allocator retirement
            # events inserted by record_stream precede this completion marker.
            done = torch.cuda.Event()
            done.record(torch.cuda.current_stream(self.device))
            self._retired_compute_events.append(done)

    def attach_hooks(self) -> None:
        self.detach_hooks()
        if self.resident_vram_blocks >= self.total_blocks:
            return

        for idx, block in enumerate(self.blocks):
            def _make_pre(block_idx: int):
                def _pre_hook(_mod, _inputs):
                    dma_ms = self._activate_block(block_idx)
                    next_idx = block_idx + 1
                    prefetch_idx = next_idx if next_idx < self.total_blocks else None
                    if prefetch_idx is not None and prefetch_idx >= self.resident_vram_blocks:
                        self._start_prefetch(prefetch_idx)
                    if self.on_block_step is not None:
                        self.on_block_step(block_idx, prefetch_idx, dma_ms)
                return _pre_hook

            def _make_post(block_idx: int):
                def _post_hook(_mod, _inputs, _outputs):
                    self._evict_block(block_idx)
                return _post_hook

            self._handles.append(block.register_forward_pre_hook(_make_pre(idx)))
            self._handles.append(block.register_forward_hook(_make_post(idx)))

    def detach_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._staged_gpu_tensors.clear()

    def release_all_to_cpu(self) -> None:
        """Evict all Counter & Pantry blocks from GPU cleanly (preserving pinned CPU handles)."""
        self.detach_hooks()
        for idx in range(self.resident_vram_blocks):
            self.blocks[idx].to("cpu")
        for idx in range(self.resident_vram_blocks, self.total_blocks):
            if idx in self._pinned_cpu_backing:
                self._evict_block(idx)
            else:
                # Loading can fail before prepare(), or midway through it. A
                # shared runner may also evict this manager more than once.
                self.blocks[idx].to("cpu")
        if self._use_cuda_stream:
            while self._retired_compute_events:
                self._retired_compute_events.popleft().synchronize()
            if self._prefetch_stream is not None:
                self._prefetch_stream.synchronize()
            torch.cuda.empty_cache()


def _host_has_headroom_for_pinning(byte_count: int) -> bool:
    """Return True if host RAM has ample headroom to page-lock `byte_count` bytes."""
    if os.environ.get("OPENFAL_PIN_SWAP", "1") == "0":
        return False
    try:
        import psutil

        avail = int(psutil.virtual_memory().available)
        # Keep at least 2x model size + 8 GiB free so OS/page-pool never starves.
        return avail >= (byte_count * 2 + 8 * 1024 * 1024 * 1024)
    except Exception:
        return False


class PinnedModuleStager:
    """Fast pinned-RAM H2D + O(1) zero-D2H eviction helper for read-only inference modules.

    Instead of `module.to(device)` copying pageable host memory at ~4.5 GB/s and
    `module.to("cpu")` copying every weight back over PCIe on eviction, this helper
    pins read-only CPU weights once (when ample host RAM is available), streams H2D
    non-blockingly at ~22+ GB/s, and evicts in O(1) by restoring the cached pinned CPU
    tensor handles.
    """

    def __init__(self, module: nn.Module, device: torch.device):
        self.module = module
        self.device = torch.device(device)
        self._enabled = self.device.type == "cuda" and torch.cuda.is_available()
        self._prepared = False
        self._on_device = False
        self._pinned_params: List[Tuple[nn.Parameter, torch.Tensor]] = []
        self._pinned_buffers: List[Tuple[nn.Module, str, torch.Tensor]] = []

    def _prepare_if_needed(self) -> None:
        if self._prepared or not self._enabled:
            return
        self._prepared = True

        total_bytes = 0
        seen_ids: set[int] = set()
        for p in self.module.parameters(recurse=True):
            if id(p) not in seen_ids:
                seen_ids.add(id(p))
                total_bytes += p.numel() * p.element_size()
        for b in self.module.buffers(recurse=True):
            if b is not None and id(b) not in seen_ids:
                seen_ids.add(id(b))
                total_bytes += b.numel() * b.element_size()

        if total_bytes <= 0 or not _host_has_headroom_for_pinning(total_bytes):
            self._enabled = False
            return

        # Ensure baseline tensors sit on CPU, then pin once and cache handles.
        self.module.to("cpu")
        pinned_by_key: Dict[Tuple[int, Tuple[int, ...], torch.dtype, Tuple[int, ...]], torch.Tensor] = {}

        def _pin(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.numel() == 0:
                return tensor.detach().contiguous()
            key = (tensor.data_ptr(), tuple(tensor.shape), tensor.dtype, tuple(tensor.stride()))
            cached = pinned_by_key.get(key)
            if cached is not None:
                return cached
            t = tensor.detach().contiguous()
            if not t.is_pinned():
                try:
                    t = t.pin_memory()
                except RuntimeError:
                    pass
            pinned_by_key[key] = t
            return t

        params: List[Tuple[nn.Parameter, torch.Tensor]] = []
        for _, param in self.module.named_parameters(recurse=True):
            t = _pin(param.data)
            param.data = t
            params.append((param, t))

        buffers: List[Tuple[nn.Module, str, torch.Tensor]] = []
        for mod in self.module.modules():
            for bname, buf in list(mod._buffers.items()):
                if buf is None:
                    continue
                t = _pin(buf)
                mod._buffers[bname] = t
                buffers.append((mod, bname, t))

        self._pinned_params = params
        self._pinned_buffers = buffers

    def stage_to_device(self, device: Optional[torch.device] = None) -> None:
        dev = torch.device(device) if device is not None else self.device
        if dev != self.device or not self._enabled:
            self.module.to(dev)
            self._on_device = True
            return
        self._prepare_if_needed()
        if not self._enabled:
            self.module.to(dev)
            self._on_device = True
            return
        if self._on_device:
            return
        gpu_by_id: Dict[int, torch.Tensor] = {}

        def _move(cpu_t: torch.Tensor, target_dev: torch.device) -> torch.Tensor:
            tid = id(cpu_t)
            cached = gpu_by_id.get(tid)
            if cached is not None:
                return cached
            moved = cpu_t.to(target_dev, non_blocking=True)
            gpu_by_id[tid] = moved
            return moved

        for param, cpu_t in self._pinned_params:
            param.data = _move(cpu_t, dev)
        for mod, bname, cpu_t in self._pinned_buffers:
            mod._buffers[bname] = _move(cpu_t, _storage_device(cpu_t, dev))
        torch.cuda.current_stream(dev).synchronize()
        self._on_device = True

    def evict_to_cpu(self) -> None:
        if not self._enabled or not self._prepared:
            self.module.to("cpu")
            self._on_device = False
            return
        for param, cpu_t in self._pinned_params:
            param.data = cpu_t
        for mod, bname, cpu_t in self._pinned_buffers:
            mod._buffers[bname] = cpu_t
        self._on_device = False

    def release(self) -> None:
        self.evict_to_cpu()
        self._pinned_params.clear()
        self._pinned_buffers.clear()
        self._prepared = False
