"""Subprocess adapter for the upstream H3-Image and Qwen-Image-2.1-Turbo Vulkan executables."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Sequence

from PIL import Image


_EXECUTABLES = {
    "h3image": "h3image-ncnn-vulkan",
    "qwenimage21-turbo": "qwenimage-ncnn-vulkan",
}


class NcnnImageRunner:
    def __init__(
        self, family: str, executable: str | Path | None, model_dir: str | Path, gpu_id: int = 0,
        *, enable_cache: bool = True,
    ) -> None:
        if family not in _EXECUTABLES:
            raise ValueError(f"Unsupported NCNN image model: {family}")
        if type(gpu_id) is not int or gpu_id < 0:
            raise ValueError("NCNN Vulkan GPU index must be a nonnegative integer")
        self.family = family
        self.executable = os.fspath(executable) if executable else _EXECUTABLES[family]
        # Upstream selects Qwen's schedule and sibling model by this directory's *name*.
        self.model_dir = Path(model_dir).expanduser().absolute()
        self.gpu_id = gpu_id
        self.enable_cache = enable_cache

    def validate_seed(self, seed: int) -> None:
        # Both CLIs parse uint64. Qwen narrows it to uint32 before seeding mt19937.
        bits = 64 if self.family == "h3image" else 32
        if type(seed) is not int or not 0 <= seed < 1 << bits:
            raise ValueError(f"{self.family} Vulkan seed must be between 0 and {(1 << bits) - 1}")

    def validate_options(
        self, *, num_steps: int, guidance_scale: float, negative_prompt: str | None = None, reference_count: int = 0,
    ) -> None:
        if not 0 <= reference_count <= 10:
            raise ValueError("NCNN supports at most 10 reference images")
        if negative_prompt is not None and not isinstance(negative_prompt, str):
            raise ValueError("NCNN negative_prompt must be text")
        if self.family == "h3image":
            if num_steps != 6 or guidance_scale != 1.0 or negative_prompt:
                raise ValueError("H3-Image Vulkan uses six PDD steps, guidance_scale=1 and no negative prompt")
        else:
            if num_steps != 8:
                raise ValueError("Qwen-Image-2.1-Turbo Vulkan requires exactly eight denoising steps")
            if not math.isfinite(guidance_scale) or guidance_scale < 0:
                raise ValueError("Qwen guidance_scale must be finite and nonnegative")

    def check_ready(self, *, editing: bool = False) -> Path:
        """Validate the selected installation and return the path of the executable."""
        binary = shutil.which(self.executable)
        if binary is None:
            raise RuntimeError(f"NCNN executable not found or not executable: {self.executable}")
        if os.name == "nt" and Path(binary).suffix.lower() != ".exe":
            raise ValueError(f"NCNN requires a Windows executable (.exe): {binary}")
        if not self.model_dir.is_dir():
            raise RuntimeError(f"NCNN model directory not found: {self.model_dir}")

        def present(name: str, directory: Path = self.model_dir) -> bool:
            file = directory / name
            return file.is_file() and file.stat().st_size > 0

        stems = ["text_encoder/text_encoder", "vae/decoder"]
        files = ["processor/vocab.txt", "processor/merges.txt"]
        directories = [self.model_dir]
        if self.family == "h3image":
            stems.extend(["transformer/transformer-core", "vae/encoder", "vision/vision_encoder"])
            files.extend([
                "transformer/transformer-core.ncnn.bin.sha256", "processor/added_tokens.txt",
                "text_encoder/embedding.bin", "vision/vision_pos_embed.f32",
            ])
            has_bank = any(present(f"transformer/fixed-modulations-{name}.bin") for name in ("bf16", "vulkan"))
            legacy_producer = "transformer/.fixed-build/modulations.ncnn"
            has_legacy_producer = all(present(f"{legacy_producer}.{ext}") for ext in ("param", "bin"))
            if not has_bank and not has_legacy_producer:
                stems.append("transformer/fixed-build/modulations")
        else:
            if not self.model_dir.name.lower().endswith("-turbo"):
                raise ValueError("Qwen Turbo model directory name must end in '-turbo' to select the eight-step schedule")
            directories.append(self.model_dir.parent / "qwenimage21")
            for name in ("input", "blocks", "output"):
                stem = f"transformer/{name}"
                # Allow a shared graph, but never run base weights with the Turbo schedule.
                if not present(f"{stem}.ncnn.bin"):
                    raise RuntimeError(f"Missing Qwen Turbo weights: {self.model_dir / (stem + '.ncnn.bin')}")
                stems.append(stem)
            if editing:
                stems.extend(["vae/encoder", "vision/vision_encoder"])
                files.append("vision/vision_pos_embed.f32")
        files.extend(f"{stem}.ncnn.{ext}" for stem in stems for ext in ("param", "bin"))
        for name in files:
            if not any(present(name, directory) for directory in directories):
                locations = " or ".join(str(p / name) for p in directories)
                raise RuntimeError(f"Missing or empty NCNN model file: {locations}")
        return Path(binary).absolute()

    def generate(
        self, *, prompt: str, width: int, height: int, num_steps: int, seed: int,
        guidance_scale: float, output_path: Path, negative_prompt: str | None = None,
        reference_images: Sequence[Image.Image] | None = None, on_log: Callable[[str], None] | None = None,
    ) -> Image.Image:
        refs = reference_images or ()
        self.validate_options(
            num_steps=num_steps, guidance_scale=guidance_scale, negative_prompt=negative_prompt, reference_count=len(refs),
        )
        if not prompt.strip():
            raise ValueError("NCNN requires a nonempty prompt")
        self.validate_seed(seed)
        if type(width) is not int or type(height) is not int:
            raise ValueError("NCNN image dimensions must be integers")
        if self.family == "h3image":
            if not (32 <= width <= 4096 and 32 <= height <= 4096):
                raise ValueError("H3-Image Vulkan dimensions must be between 32 and 4096 pixels")
        else:
            alignment = 32 if refs else 16
            if any(side <= 0 or side > 65535 or side % alignment for side in (width, height)):
                raise ValueError(f"Qwen Vulkan dimensions must be positive multiples of {alignment} below 65536")
        binary = self.check_ready(editing=bool(refs))
        output_path = Path(output_path)
        if output_path.suffix.lower() != ".png":
            raise ValueError("OpenFAL NCNN image output must be a PNG")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Stage on the output volume so a failed or interrupted generation cannot publish a partial PNG.
        with tempfile.TemporaryDirectory(prefix=".ncnn-", dir=output_path.parent) as work:
            work_dir = Path(work).absolute()
            generated = work_dir / "result.png"
            cmd = [
                str(binary), "-m", str(self.model_dir), "-g", str(self.gpu_id), "-p", prompt,
                "-s", f"{width},{height}", "-r", str(seed), "-l", str(num_steps),
                "-w", str(guidance_scale), "-o", str(generated),
            ]
            if self.family != "h3image" and negative_prompt is not None:
                cmd.extend(["-n", negative_prompt])
            if self.family == "h3image" and not self.enable_cache:
                cmd.extend(["--cache-size", "0"])
            for i, ref in enumerate(refs):
                path = work_dir / f"reference-{i + 1}.png"
                ref.save(path, format="PNG")
                cmd.extend(["-i", str(path)])
            if on_log:
                on_log(f"Running {_EXECUTABLES[self.family]} on Vulkan GPU {self.gpu_id}")
            with tempfile.TemporaryFile() as log:
                proc = subprocess.run(
                    cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if proc.returncode:
                    log.seek(max(0, log.tell() - 4096))
                    detail = log.read().decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"{binary.name} exited with code {proc.returncode}: {detail}")
            if not generated.is_file():
                raise RuntimeError(f"{binary.name} completed without producing a PNG")
            with Image.open(generated) as image:
                if image.format != "PNG" or image.size != (width, height):
                    raise RuntimeError(
                        f"{binary.name} produced {image.format} {image.size}, expected PNG {(width, height)}"
                    )
                result = image.copy()
            generated.replace(output_path)
        return result
