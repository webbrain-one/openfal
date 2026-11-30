"""
Shared utilities for real PyTorch inference runners:
- Dependency verification (fail-fast with actionable pip instructions if weights exist)
- Verifying local HF config/tokenizer files without network access
- Device & dtype resolution (CUDA BF16-FP16 / MPS BF16-FP32 / CPU)
- Checkpoint loading (`safetensors.torch.load_file`) + file discovery helpers
"""

from __future__ import annotations

import importlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import torch
from safetensors.torch import load_file as safetensors_load_file

from openfal.config import EngineConfig
from openfal.model_assets import HF_CONFIGS, unsupported_checkpoint_format


def check_inference_dependencies(
    packages: Iterable[str] = ("diffusers", "transformers", "accelerate", "torchvision"),
) -> None:
    """
    Ensure PyTorch neural inference dependencies are importable.

    Called only when real `.safetensors` weights are present on disk so CPU unit tests
    without downloaded weights do not require heavyweight ML libraries, while real runs
    never silently fall back to synthetic placeholders.
    """
    missing: List[str] = []
    for pkg in packages:
        try:
            importlib.import_module(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        raise RuntimeError(
            "Real model weights are present on disk, but required inference packages are missing: "
            f"{', '.join(missing)}.\n"
            "Install them cleanly into this Python environment with:\n"
            '  pip install -e ".[inference]"   (or: pip install "torchvision>=0.19.0" "diffusers>=0.43.0" '
            '"transformers>=5.23.0" "accelerate>=1.0.0" "sentencepiece>=0.2.0" "protobuf>=4.25.0" "einops>=0.7.0")'
        )

    # Guard against stale/ABI-mismatched optional torchaudio wheels (e.g. after upgrading torch for Blackwell)
    # triggering an OSError when transformers imports audio_utils for vision/text pipelines.
    try:
        import torchaudio  # noqa: F401
    except OSError:
        import transformers.utils as _tf_utils
        import transformers.utils.import_utils as _tf_import_utils

        _tf_utils.is_torchaudio_available = lambda: False
        _tf_import_utils.is_torchaudio_available = lambda: False
    except ImportError:
        pass


@lru_cache(maxsize=1)
def mps_supports_bfloat16() -> bool:
    """Probe the installed Metal runtime, rather than guessing from an OS version."""
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return False
    try:
        with torch.inference_mode():
            x = torch.ones((2, 2), device="mps", dtype=torch.bfloat16)
            y = torch.nn.functional.layer_norm(x @ x, (2,))
            y = torch.nn.functional.scaled_dot_product_attention(y[None, None], x[None, None], x[None, None])
            # Video patch embedding and causal VAEs also require Conv3D. A
            # working BF16 matrix kernel alone does not establish support.
            volume = torch.ones((1, 1, 2, 2, 2), device="mps", dtype=torch.bfloat16)
            kernel = torch.ones((1, 1, 1, 1, 1), device="mps", dtype=torch.bfloat16)
            convolved = torch.nn.functional.conv3d(volume, kernel)
            return all(
                result.dtype == torch.bfloat16 and bool(torch.isfinite(result).all().item())
                for result in (y, convolved)
            )
    except (RuntimeError, TypeError, NotImplementedError):
        return False


@lru_cache(maxsize=8)
def mps_supports_fp8(dtype: torch.dtype) -> bool:
    """Newer PyTorch/Mac combinations can store FP8; older ones cannot even copy it."""
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return False
    try:
        with torch.inference_mode():
            source = torch.tensor([1.0, -0.5], dtype=torch.float32).to(dtype)
            decoded = source.to("mps").to(torch.float32).cpu()
            return bool(torch.equal(decoded, source.float()))
    except (RuntimeError, TypeError, NotImplementedError):
        return False


def resolve_compute_device_and_dtype() -> Tuple[torch.device, torch.dtype]:
    """Select the active compute device (`cuda`, `mps`, or `cpu`) and optimal native dtype."""
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.device("cuda", 0), dtype
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        # FP16 can overflow BF16-trained text/DiT activations. FP32 is the safe
        # fallback when this OS/PyTorch combination cannot execute BF16 kernels.
        dtype = torch.bfloat16 if mps_supports_bfloat16() else torch.float32
        return torch.device("mps"), dtype
    return torch.device("cpu"), torch.float32


def clear_device_cache(device: Optional[torch.device] = None) -> None:
    """Release cached allocator blocks back to VRAM/Unified Memory."""
    if device is None:
        device, _ = resolve_compute_device_and_dtype()
    device = torch.device(device)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def ensure_hf_configs(
    repo_id: str,
    target_dir: Path,
    required_files: Iterable[str],
    allow_patterns: Iterable[str],
    subfolder: Optional[str] = None,
    on_log: Optional[Callable[[str], None]] = None,
) -> Path:
    """Require setup assets locally; an inference request must never install models."""
    root = target_dir / subfolder.strip("/") if subfolder else target_dir
    missing = [rel for rel in required_files
               if not (root / rel).is_file() or (root / rel).stat().st_size == 0]
    if missing:
        raise FileNotFoundError(
            f"Incomplete model setup for '{repo_id}' in {root}: missing {', '.join(missing)}. "
            "Run `openfal download --component all --runtime-assets-only` with the same "
            "--weights-dir before starting inference. Runtime model downloads are disabled."
        )
    return root


def ensure_model_configs(
    config_id: str, weights_dir: Path, on_log: Optional[Callable[[str], None]] = None,
) -> Path:
    """Use the same exact metadata manifest as the installer and readiness API."""
    assets = HF_CONFIGS[config_id]
    return ensure_hf_configs(
        repo_id=assets.repo_id, target_dir=weights_dir / assets.subdir,
        required_files=assets.required_files, allow_patterns=assets.allow_patterns, on_log=on_log,
    )


def find_first_safetensors(root: Path, candidates: Iterable[str]) -> Optional[Path]:
    """Return the first existing safetensors file matching candidate relative paths or filename globs."""
    if not root.exists():
        return None
    for rel in candidates:
        p = root / rel
        if p.is_file() and p.stat().st_size and not unsupported_checkpoint_format(p.name):
            return p
        # Fallback match anywhere inside root by basename
        basename = Path(rel).name
        # Generic diffusers names are shared by VAEs and transformers. Retain the
        # requested subdirectory so a missing VAE cannot select a DiT checkpoint.
        pattern = rel if basename in ("diffusion_pytorch_model.safetensors", "model.safetensors") else basename
        hits = sorted(p for p in root.rglob(pattern)
                      if p.is_file() and p.stat().st_size and "strata_blocks" not in p.parts
                      and not unsupported_checkpoint_format(p.name))
        if hits:
            return hits[0]
    return None


def find_matching_safetensors(root: Path, substrings: Iterable[str]) -> Optional[Path]:
    """Find a `.safetensors` file inside `root` whose name contains all lowercase `substrings`."""
    if not root.exists():
        return None
    subs = [s.lower() for s in substrings]
    for p in sorted(root.rglob("*.safetensors")):
        name = p.name.lower()
        if (all(s in name for s in subs) and p.is_file() and p.stat().st_size
                and "strata_blocks" not in p.parts and not unsupported_checkpoint_format(name)):
            return p
    return None


def load_safetensors_state_dict(path: Path, device: str = "cpu") -> Dict[str, torch.Tensor]:
    """Load a `.safetensors` checkpoint cleanly onto `device` (CPU by default for Strata staging)."""
    return safetensors_load_file(str(path), device=device)


def compute_resident_blocks(
    config: EngineConfig,
    total_blocks: int,
    estimated_model_vram_gb: float,
    headroom_gb: float = 5.0,
) -> int:
    """
    Compute how many Transformer blocks stay permanently resident on the compute device
    while any overflow streams asynchronously from pinned host RAM.
    """
    profile = config.profile
    if total_blocks <= 0:
        return 0

    effective_vram_gb = float(profile.total_vram_gb)
    if profile.offload_strategy.value != "unified_memory" and torch.cuda.is_available():
        try:
            phys_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if phys_gb > 0:
                effective_vram_gb = min(effective_vram_gb, phys_gb)
        except Exception:
            pass

    usable_vram_gb = max(4.0, effective_vram_gb - headroom_gb)
    if estimated_model_vram_gb <= usable_vram_gb:
        return total_blocks

    fit_ratio = usable_vram_gb / max(0.1, estimated_model_vram_gb)
    resident = max(2, min(total_blocks, int(total_blocks * fit_ratio)))
    return resident


def plan_resident_budget(
    config: EngineConfig,
    components: list[tuple[int, float]],
    headroom_gb: float = 5.0,
    reserve_gb: float = 0.0,
) -> list[int]:
    """
    Allocate one shared VRAM budget across multiple model components that must be resident
    at the same time (e.g. a diffusion transformer plus its text encoder).

    `components` is a list of `(total_blocks, estimated_model_vram_gb)` tuples in priority
    order: earlier components fill first, later ones get whatever remains. `reserve_gb` is
    set aside for non-blocked resident weights (VAE, adapters) and activation buffers before
    any component is sized. Returns one resident block count per component. This prevents
    the classic overcommit bug where two independent `compute_resident_blocks` calls each
    assume the whole device is available to them and together reserve more VRAM than the
    card actually has.
    """
    profile = config.profile
    if not components:
        return []

    effective_vram_gb = float(profile.total_vram_gb)
    if profile.offload_strategy.value != "unified_memory" and torch.cuda.is_available():
        try:
            phys_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if phys_gb > 0:
                effective_vram_gb = min(effective_vram_gb, phys_gb)
        except Exception:
            pass

    remaining_gb = max(4.0, effective_vram_gb - headroom_gb - reserve_gb)
    residents = []
    for total_blocks, est_gb in components:
        if total_blocks <= 0:
            residents.append(0)
            continue
        fit_ratio = min(1.0, remaining_gb / max(0.1, est_gb))
        resident = max(2, min(total_blocks, int(total_blocks * fit_ratio)))
        residents.append(resident)
        remaining_gb -= resident * est_gb / max(1, total_blocks)
    return residents


def use_synthetic_fallback() -> bool:
    """Explicit opt-in override for synthetic test rendering even if weights exist."""
    return os.environ.get("OPENFAL_SYNTHETIC_FALLBACK", "0") == "1"


def save_audio_wav(wav_path: Path, waveform: "Any", sample_rate: int = 32000) -> None:
    """Save float waveform `(channels, samples)` or `(samples, channels)` in [-1, 1] as 16-bit PCM WAV."""
    import wave
    import numpy as np

    if isinstance(waveform, torch.Tensor):
        arr = waveform.detach().float().cpu().numpy()
    else:
        arr = np.asarray(waveform, dtype=np.float32)

    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim == 2 and arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
        arr = arr.T

    pcm16 = np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16)
    n_channels = pcm16.shape[1]
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())


def encode_frames_to_mp4(
    frames: List[Any],
    out_path: Path,
    fps: int = 16,
    audio_waveform: Optional[Any] = None,
    audio_sample_rate: int = 32000,
) -> Path:
    """Encode a list of PIL Images (and optional audio waveform) into an H.264/AAC MP4 container."""
    import shutil
    import subprocess
    import tempfile

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        try:
            import imageio_ffmpeg  # type: ignore

            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_bin = None
    if ffmpeg_bin:
        with tempfile.TemporaryDirectory(prefix="openfal_mp4_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            for idx, frame in enumerate(frames):
                frame.save(tmp_dir / f"frame_{idx:05d}.png")
            wav_path = tmp_dir / "audio.wav"
            has_audio = False
            if audio_waveform is not None:
                save_audio_wav(wav_path, audio_waveform, sample_rate=audio_sample_rate)
                has_audio = wav_path.exists()

            cmd = [
                ffmpeg_bin,
                "-y",
                "-framerate",
                str(fps),
                "-i",
                str(tmp_dir / "frame_%05d.png"),
            ]
            if has_audio:
                cmd.extend(["-i", str(wav_path), "-c:a", "aac", "-b:a", "192k", "-shortest"])
            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(out_path),
                ]
            )
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return out_path

    # Fallback using diffusers' built-in exporter when ffmpeg isn't on PATH
    from diffusers.utils import export_to_video

    export_to_video(frames, str(out_path), fps=fps)
    return out_path
