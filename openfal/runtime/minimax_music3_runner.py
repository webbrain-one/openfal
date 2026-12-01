"""
Real inference runner for the standalone `minimax_music3` component (MiniMax Music 3 text-to-music).

Checkpoints (Comfy-Org repack, installed under `<weights-dir>/MiniMax-Music-3/`):
- `diffusion_models/minimax_music3_dit_int8_convrot.safetensors`  (2.4B flow transformer + condition encoder)
- `text_encoders/minimax_music3_text_encoder_pruned_int8_convrot.safetensors` (8B global LLM + 0.6B local LLM)
- `vae/minimax_music3_dav.safetensors` (Flow-VAE decoder -> 44.1 kHz stereo)

Generation runs as three stages, staging each group of weights onto the compute device only while it is
needed, so the 11.9 GB INT8 stack fits a 16 GB card even when other components are resident:

1. Autoregressive (Qwen3 global LLM + RVQ depth decoder) -> per-frame hidden states.
2. Flow matching (condition encoder + 36-block 1D transformer, 200-frame windows).
3. Waveform decode (DAC-style vocoder) -> stereo WAV.
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn

from openfal.config import EngineConfig
from openfal.engine.memory_hierarchy import StrataMemoryHierarchy
from openfal.models.minimax_music3 import (
    MAX_AUDIO_FRAMES,
    MiniMaxMusic3Specs,
    checkpoint_rope_matches,
    convert_minimax_music3_flow_state_dict,
    convert_minimax_music3_language_model_state_dict,
    convert_minimax_music3_vocoder_state_dict,
    music3_lm_config_overrides,
    pruned_lm_vocab_size,
)
from openfal.runtime.common import (
    check_inference_dependencies,
    clear_device_cache,
    ensure_model_configs,
    find_matching_safetensors,
    load_safetensors_state_dict,
    resolve_compute_device_and_dtype,
    save_audio_wav,
)
from openfal.runtime.quant import quantized_module_swap_from_state_dict

SPECS = MiniMaxMusic3Specs()

WEIGHT_SUBDIR = "MiniMax-Music-3"
DIT_CANDIDATES = ("minimax_music3_dit",)
TEXT_ENCODER_CANDIDATES = ("minimax_music3_text_encoder",)
VOCODER_CANDIDATES = ("minimax_music3_dav",)

DEFAULT_NUM_STEPS = 30
DEFAULT_GUIDANCE_SCALE = 1.7
MIN_SONG_SECONDS = 1.0
MAX_SONG_SECONDS = min(300.0, MAX_AUDIO_FRAMES / SPECS.frames_per_second)


def _validate_checkpoint_keys(component: str, missing: list, unexpected: list, allowed: Tuple[str, ...] = ()) -> None:
    """Reject incomplete or mismatched checkpoints instead of generating with fabricated weights."""
    unexplained = sorted(set(missing) - set(allowed))
    if unexplained or unexpected:
        raise RuntimeError(
            f"MiniMax Music 3 {component} checkpoint is incompatible: missing={unexplained}, "
            f"unexpected={unexpected}. Reinstall with `openfal download --component minimax_music3`."
        )


def _materialize_remaining_meta(module: nn.Module, dtype: torch.dtype, allowed: Tuple[str, ...]) -> None:
    """Fill parameters the INT8 checkpoint intentionally omits (unused heads, masked lm_head rows)."""
    allowed_names = set(allowed)
    for name, param in list(module.named_parameters(recurse=True)):
        if not param.is_meta:
            continue
        if name not in allowed_names:
            raise RuntimeError(f"Unloaded MiniMax Music 3 parameter: {name}")
        fill = torch.ones if "norm" in name else torch.zeros
        target_dtype = dtype if param.is_floating_point() else param.dtype
        parts = name.split(".")
        parent = module
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(
            parent,
            parts[-1],
            nn.Parameter(fill(param.shape, dtype=target_dtype, device="cpu"), requires_grad=False),
        )


def _build_music3_pipeline_state(pipe: Any, init_inputs: Dict[str, Any]) -> Any:
    """Populate a `diffusers.modular_pipelines.PipelineState` from named inputs and block defaults."""
    from diffusers.modular_pipelines.modular_pipeline import PipelineState

    state = PipelineState()
    remaining = dict(init_inputs)
    for expected in pipe.blocks.inputs:
        name = expected.name
        kwargs_type = expected.kwargs_type
        if name in remaining:
            state.set(name, remaining.pop(name), kwargs_type)
        elif kwargs_type is not None and kwargs_type in remaining:
            for key, value in remaining.pop(kwargs_type).items():
                state.set(key, value, kwargs_type)
        elif name is not None and name not in state.values and expected.default is not None:
            state.set(name, expected.default, kwargs_type)
    return state


class RealMiniMaxMusic3Runner:
    """Lyrics + music description -> 44.1 kHz stereo WAV, fully local (`minimax_music3` component)."""

    def __init__(self, config: EngineConfig, memory: StrataMemoryHierarchy):
        self.config = config
        self.memory = memory
        self.model_root = config.weights_dir / WEIGHT_SUBDIR
        self._cfg_dir: Optional[Path] = None
        self._pipe: Any = None
        self._language_model: Optional[nn.Module] = None
        self._rvq_depth_decoder: Optional[nn.Module] = None
        self._staged: Dict[str, torch.device] = {}

    # --- asset resolution -----------------------------------------------------------------------------
    def resolve_weight_paths(self) -> Dict[str, Optional[Path]]:
        return {
            "flow_transformer": find_matching_safetensors(self.model_root, DIT_CANDIDATES),
            "language_model": find_matching_safetensors(self.model_root, TEXT_ENCODER_CANDIDATES),
            "vocoder": find_matching_safetensors(self.model_root, VOCODER_CANDIDATES),
        }

    def has_weights(self) -> bool:
        paths = self.resolve_weight_paths()
        return all(paths.values())

    def missing_weights(self) -> list:
        labels = {
            "flow_transformer": "diffusion_models/minimax_music3_dit_*.safetensors",
            "language_model": "text_encoders/minimax_music3_text_encoder_pruned_*.safetensors",
            "vocoder": "vae/minimax_music3_dav.safetensors",
        }
        paths = self.resolve_weight_paths()
        return [label for key, label in labels.items() if paths.get(key) is None]

    def _ensure_configs(self, on_log: Optional[Callable[[str], None]] = None) -> Path:
        if self._cfg_dir is None:
            self._cfg_dir = ensure_model_configs("minimax_music3", self.config.weights_dir, on_log=on_log)
        return self._cfg_dir

    def _load_json_config(self, cfg_dir: Path, name: str) -> Dict[str, Any]:
        return json.loads((cfg_dir / name / "config.json").read_text(encoding="utf-8"))

    # --- component loading -----------------------------------------------------------------------------
    def _load_language_models(
        self,
        cfg_dir: Path,
        checkpoint_path: Path,
        device: torch.device,
        compute_dtype: torch.dtype,
        on_log: Optional[Callable[[str], None]],
    ) -> Tuple[nn.Module, nn.Module]:
        from accelerate import init_empty_weights
        from diffusers import MiniMaxMusic3RVQDepthDecoder
        from transformers import Qwen3Config, Qwen3ForCausalLM

        lm_cfg = self._load_json_config(cfg_dir, "language_model")
        lm_cfg.update(music3_lm_config_overrides(pruned_lm_vocab_size()))
        depth_cfg = self._load_json_config(cfg_dir, "rvq_depth_decoder")

        raw = load_safetensors_state_dict(checkpoint_path, device="cpu")
        lm_state, depth_state = convert_minimax_music3_language_model_state_dict(
            raw,
            hidden_size=int(lm_cfg["hidden_size"]),
            num_key_value_heads=int(lm_cfg["num_key_value_heads"]),
            head_dim=int(lm_cfg.get("head_dim", lm_cfg["hidden_size"] // lm_cfg["num_attention_heads"])),
            intermediate_size=int(lm_cfg["intermediate_size"]),
        )
        del raw

        with init_empty_weights():
            language_model = Qwen3ForCausalLM(Qwen3Config(**lm_cfg))
        missing, unexpected = quantized_module_swap_from_state_dict(
            language_model, lm_state, compute_dtype=compute_dtype
        )
        del lm_state
        _validate_checkpoint_keys("global language model", missing, unexpected)
        _materialize_remaining_meta(language_model, compute_dtype, ())

        with init_empty_weights():
            depth_decoder = MiniMaxMusic3RVQDepthDecoder.from_config(depth_cfg)
        missing, unexpected = quantized_module_swap_from_state_dict(
            depth_decoder, depth_state, compute_dtype=compute_dtype
        )
        del depth_state
        _validate_checkpoint_keys("RVQ depth decoder", missing, unexpected)
        _materialize_remaining_meta(depth_decoder, compute_dtype, ())

        language_model.eval()
        depth_decoder.eval()
        if on_log:
            on_log(
                f"[MiniMax Music 3] Loaded '{checkpoint_path.name}' -> global LLM "
                f"({lm_cfg['num_hidden_layers']}x{lm_cfg['hidden_size']}, vocab {lm_cfg['vocab_size']}) "
                f"+ local LLM ({depth_cfg['num_layers']}x{depth_cfg['hidden_size']})"
            )
        return language_model, depth_decoder

    def _load_flow_stack(
        self,
        cfg_dir: Path,
        dit_path: Path,
        vocoder_path: Path,
        device: torch.device,
        compute_dtype: torch.dtype,
        on_log: Optional[Callable[[str], None]],
    ) -> Tuple[nn.Module, nn.Module, nn.Module]:
        from accelerate import init_empty_weights
        from diffusers import (
            MiniMaxMusic3ConditionEncoder,
            MiniMaxMusic3Transformer1DModel,
            MiniMaxMusic3Vocoder,
        )

        transformer_cfg = self._load_json_config(cfg_dir, "transformer")
        condition_cfg = self._load_json_config(cfg_dir, "condition_encoder")
        vocoder_cfg = self._load_json_config(cfg_dir, "vocoder")

        raw = load_safetensors_state_dict(dit_path, device="cpu")
        if "diffusion_transformer.transformer.rotary_pos_emb.inv_freq" in raw and not checkpoint_rope_matches(
            raw["diffusion_transformer.transformer.rotary_pos_emb.inv_freq"],
            int(transformer_cfg["rotary_dim"]),
        ):
            raise RuntimeError(
                "MiniMax Music 3 flow transformer ships a RoPE table that disagrees with its "
                f"`rotary_dim={transformer_cfg['rotary_dim']}` config; refusing to generate."
            )
        transformer_state, condition_state = convert_minimax_music3_flow_state_dict(
            raw,
            num_attention_heads=int(transformer_cfg["num_attention_heads"]),
            attention_head_dim=int(transformer_cfg["attention_head_dim"]),
        )
        del raw

        with init_empty_weights():
            transformer = MiniMaxMusic3Transformer1DModel.from_config(transformer_cfg)
        missing, unexpected = quantized_module_swap_from_state_dict(
            transformer, transformer_state, compute_dtype=compute_dtype
        )
        del transformer_state
        _validate_checkpoint_keys("flow transformer", missing, unexpected)
        _materialize_remaining_meta(transformer, compute_dtype, ())

        with init_empty_weights():
            condition_encoder = MiniMaxMusic3ConditionEncoder.from_config(condition_cfg)
        missing, unexpected = quantized_module_swap_from_state_dict(
            condition_encoder, condition_state, compute_dtype=compute_dtype
        )
        del condition_state
        _validate_checkpoint_keys("condition encoder", missing, unexpected)
        _materialize_remaining_meta(condition_encoder, compute_dtype, ())

        vocoder = MiniMaxMusic3Vocoder.from_config(vocoder_cfg)
        vocoder_raw = load_safetensors_state_dict(vocoder_path, device="cpu")
        vocoder_state = convert_minimax_music3_vocoder_state_dict(vocoder_raw)
        del vocoder_raw
        result = vocoder.load_state_dict(vocoder_state, strict=False, assign=True)
        del vocoder_state
        _validate_checkpoint_keys("Flow-VAE decoder", list(result.missing_keys), list(result.unexpected_keys))
        # The DAC decoder is numerically sensitive; keep it in the checkpoint's fp32 precision.
        vocoder = vocoder.to(torch.float32)

        transformer.eval()
        condition_encoder.eval()
        vocoder.eval()
        if on_log:
            on_log(
                f"[MiniMax Music 3] Loaded '{dit_path.name}' -> {transformer_cfg['num_layers']}-block flow "
                f"transformer + condition encoder; '{vocoder_path.name}' -> {vocoder_cfg['sampling_rate']} Hz decoder"
            )
        return transformer, condition_encoder, vocoder

    def _wrap_pipeline_device(self, pipe: Any, device: torch.device) -> Any:
        base_cls = pipe.__class__

        class _StrataMusic3ModularPipeline(base_cls):  # type: ignore[misc,valid-type]
            @property
            def _execution_device(self):
                override = getattr(self, "_strata_device", None)
                if override is not None:
                    return torch.device(override)
                return super()._execution_device

        pipe.__class__ = _StrataMusic3ModularPipeline
        pipe._strata_device = device
        return pipe

    def _ensure_loaded(self, on_log: Optional[Callable[[str], None]] = None) -> None:
        if self._pipe is not None:
            return

        check_inference_dependencies(("diffusers", "transformers", "accelerate"))

        paths = self.resolve_weight_paths()
        missing = [label for key, label in {
            "flow_transformer": "diffusion_models/minimax_music3_dit_*",
            "language_model": "text_encoders/minimax_music3_text_encoder_pruned_*",
            "vocoder": "vae/minimax_music3_dav",
        }.items() if paths.get(key) is None]
        if missing:
            raise RuntimeError(
                f"MiniMax Music 3 weights incomplete in '{self.model_root}' (missing: {', '.join(missing)}). "
                "Run: openfal download --component minimax_music3"
            )

        cfg_dir = self._ensure_configs(on_log=on_log)
        device, compute_dtype = resolve_compute_device_and_dtype()

        from diffusers import ClassifierFreeGuidance, FlowMatchEulerDiscreteScheduler, MiniMaxMusic3Blocks
        from transformers import Qwen2Tokenizer

        language_model, depth_decoder = self._load_language_models(
            cfg_dir, paths["language_model"], device, compute_dtype, on_log
        )
        transformer, condition_encoder, vocoder = self._load_flow_stack(
            cfg_dir, paths["flow_transformer"], paths["vocoder"], device, compute_dtype, on_log
        )

        tokenizer = Qwen2Tokenizer.from_pretrained(str(cfg_dir / "tokenizer"), local_files_only=True)
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            str(cfg_dir / "scheduler"), local_files_only=True
        )

        pipe = MiniMaxMusic3Blocks().init_pipeline(str(cfg_dir))
        pipe.update_components(
            tokenizer=tokenizer,
            language_model=language_model,
            rvq_depth_decoder=depth_decoder,
            condition_encoder=condition_encoder,
            transformer=transformer,
            vocoder=vocoder,
            scheduler=scheduler,
            guider=ClassifierFreeGuidance(guidance_scale=DEFAULT_GUIDANCE_SCALE),
        )
        pipe.set_progress_bar_config(disable=True)

        self._language_model = language_model
        self._rvq_depth_decoder = depth_decoder
        self._pipe = self._wrap_pipeline_device(pipe, torch.device("cpu"))
        self._staged = {}

    # --- device staging ------------------------------------------------------------------------------
    def _stage(self, names: Tuple[str, ...], device: torch.device) -> torch.device:
        """Move the named components to `device`; fall back to CPU when the card cannot hold them."""
        if device.type != "cuda":
            device = torch.device("cpu")
        components = [getattr(self._pipe, name) for name in names]
        if device.type == "cuda":
            try:
                for component in components:
                    if component is not None:
                        component.to(device)
            except torch.cuda.OutOfMemoryError:
                self._release(names)
                clear_device_cache(device)
                device = torch.device("cpu")
        for name, component in zip(names, components):
            if component is not None:
                component.to(device)
                self._staged[name] = device
        return device

    def _release(self, names: Tuple[str, ...]) -> None:
        for name in names:
            component = getattr(self._pipe, name, None)
            if component is not None:
                component.to("cpu")
            self._staged.pop(name, None)

    def _free_device(self, device: torch.device) -> None:
        if device.type == "cuda":
            clear_device_cache(device)

    # --- generation -----------------------------------------------------------------------------------
    def generate_music(
        self,
        prompt: str,
        lyrics: str,
        audio_duration: float = 15.0,
        num_steps: int = DEFAULT_NUM_STEPS,
        guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
        seed: int = 0,
        output_path: Optional[Path] = None,
        on_log: Optional[Callable[[str], None]] = None,
    ) -> Path:
        """Generate one song: `prompt` is the music description, `lyrics` the section-tagged lyric sheet."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("`prompt` (the music description) must be a non-empty string")
        if not isinstance(lyrics, str) or not lyrics.strip():
            raise ValueError("`lyrics` must be a non-empty string")
        duration = float(audio_duration)
        if not math.isfinite(duration) or duration < MIN_SONG_SECONDS:
            raise ValueError(f"`audio_duration` must be at least {MIN_SONG_SECONDS} seconds, got {audio_duration}")
        if duration > MAX_SONG_SECONDS:
            if on_log:
                on_log(f"[MiniMax Music 3] Clamping audio_duration {duration:.1f}s to {MAX_SONG_SECONDS:.0f}s")
            duration = MAX_SONG_SECONDS
        steps = max(4, int(num_steps))
        guidance = float(guidance_scale)
        if not math.isfinite(guidance) or guidance < 0.0:
            raise ValueError(f"`guidance_scale` must be a finite non-negative number, got {guidance_scale}")

        if self.memory.sleeping:
            self.memory.wake()
        self._ensure_loaded(on_log=on_log)

        pipe = self._pipe
        pipe.guider.guidance_scale = guidance

        requested_frames = int(round(duration * SPECS.frames_per_second))
        if on_log:
            on_log(
                f"[MiniMax Music 3] Stage 1/3 autoregressive generation "
                f"(<= {min(requested_frames, MAX_AUDIO_FRAMES)} frames at {SPECS.frames_per_second} Hz)..."
            )
        if self._language_model is not None and self._rvq_depth_decoder is not None:
            ar_device = self._stage(("language_model", "rvq_depth_decoder"), resolve_compute_device_and_dtype()[0])
            pipe._strata_device = ar_device
            if on_log and ar_device.type == "cuda":
                on_log("[MiniMax Music 3] Global + local LLM staged on GPU")
            elif on_log:
                on_log("[MiniMax Music 3] Insufficient free VRAM for the language models; running them on CPU")

        generator_device = "cpu" if pipe._execution_device.type == "cpu" else pipe._execution_device
        init_inputs: Dict[str, Any] = {
            "prompt": prompt,
            "lyrics": lyrics,
            "audio_duration": duration,
            "num_inference_steps": steps,
            "guidance_scale": guidance,
            "output_type": "pt",
            "generator": torch.Generator(device=generator_device).manual_seed(int(seed)),
        }
        state = _build_music3_pipeline_state(pipe, init_inputs)
        sub_blocks = pipe.blocks.sub_blocks

        pipe, state = sub_blocks["semantic_generator"](pipe, state)
        self._release(("language_model", "rvq_depth_decoder"))
        self._free_device(pipe._execution_device)

        frame_hiddens = state.get("frame_hiddens")
        frames = 0 if frame_hiddens is None else int(frame_hiddens.shape[1])
        if on_log:
            on_log(
                f"[MiniMax Music 3] Stage 2/3 flow matching {frames} frames "
                f"({frames / SPECS.frames_per_second:.1f}s) with {steps} steps, guidance {guidance:.2f}..."
            )
        flow_device = self._stage(
            ("condition_encoder", "transformer", "vocoder"), resolve_compute_device_and_dtype()[0]
        )
        pipe._strata_device = flow_device
        pipe, state = sub_blocks["denoise"](pipe, state)
        pipe, state = sub_blocks["decode"](pipe, state)

        audios = state.get("audios")
        if audios is None:
            raise RuntimeError("MiniMax Music 3 produced no waveform")
        waveform = audios[0] if hasattr(audios, "ndim") else audios
        sample_rate = int(getattr(pipe.vocoder.config, "sampling_rate", SPECS.sampling_rate))
        self._release(("condition_encoder", "transformer", "vocoder"))
        self._free_device(flow_device)
        self.memory.finish_generation()

        out_path = output_path or (self.config.output_dir / f"minimax_music3_{int(seed)}.wav")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_audio_wav(out_path, waveform, sample_rate)
        if on_log:
            seconds = waveform.shape[-1] / sample_rate if hasattr(waveform, "shape") else 0.0
            on_log(f"[MiniMax Music 3] Wrote {out_path.name} ({seconds:.2f}s, {sample_rate} Hz stereo)")
        return out_path

    def evict(self) -> None:
        """Drop every MiniMax Music 3 weight from the compute device."""
        if self._pipe is not None:
            for attr in ("language_model", "rvq_depth_decoder", "condition_encoder", "transformer", "vocoder"):
                component = getattr(self._pipe, attr, None)
                if component is not None:
                    component.to("cpu")
        self._staged = {}
        self._pipe = None
        self._language_model = None
        self._rvq_depth_decoder = None
        gc.collect()
        device, _ = resolve_compute_device_and_dtype()
        clear_device_cache(device)
