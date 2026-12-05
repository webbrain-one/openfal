"""Paired real Ref2VA reference-size experiment. Run with python -m benchmark.bench_minimax_reference."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from openfal.config import HARDWARE_PROFILES, EngineConfig


ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "tests/client/samples"
REFERENCES = [SAMPLES / "sample_portrait_photo.png", SAMPLES / "sample_street_photo.png"]
PROMPT = (
    "The character in <Picture 1> walks through the sunlit cobblestone street of <Picture 2> "
    "while a tabby cat chases a poodle in the background, warm ambient sound"
)
WIDTH, HEIGHT, FRAMES, STEPS = 832, 480, 73, 30


def cases(edges, seeds):
    """Rotate the order per paired seed so each size occurs once at each position."""
    for index, seed in enumerate(seeds):
        offset = index % len(edges)
        for edge in edges[offset:] + edges[:offset]:
            yield seed, edge


def write_record(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def monitor_mps(mps, record):
    """Metal only exposes instantaneous allocator counters, so report sampled peaks."""
    stop = threading.Event()

    def sample():
        for key, counter in (("peak_mps_allocated_mib", mps.current_allocated_memory),
                             ("peak_mps_driver_mib", mps.driver_allocated_memory)):
            record[key] = max(record.get(key, 0), counter() // 2**20)

    def poll():
        while not stop.wait(0.25):
            sample()

    sample()
    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        sample()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/bench_minimax_reference")
    parser.add_argument("--weights-dir", type=Path, default=EngineConfig().weights_dir)
    parser.add_argument("--profile", choices=HARDWARE_PROFILES, default=os.environ.get("OPENFAL_PROFILE", "single_5090_32gb"))
    parser.add_argument("--edges", type=int, nargs="+", choices=(2048, 1024, 512), default=[2048, 1024, 512])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--prompt", default=PROMPT, help="Override the client fixture prompt for a separate quality check.")
    parser.add_argument("--no-warmup", action="store_true", help="For a smoke test; saved results are labeled separately.")
    parser.add_argument("--warmup-steps", type=int, default=STEPS, choices=range(6, STEPS + 1), metavar="6..30",
                        help="Scheduler points for the discarded warm-up. Measured cases always use 30.")
    args = parser.parse_args()
    if len(set(args.edges)) != len(args.edges) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Each edge and seed must be listed once.")

    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    from PIL import Image
    from benchmark.bench_runner import GpuMonitor
    from openfal.engine.memory_hierarchy import StrataMemoryHierarchy
    from openfal.runtime.common import resolve_compute_device_and_dtype
    from openfal.runtime.minimax_h3_runner import RealMiniMaxH3Runner

    device, dtype = resolve_compute_device_and_dtype()
    if device.type not in ("cuda", "mps"):
        parser.error("This GPU benchmark needs CUDA or MPS.")
    is_cuda = device.type == "cuda"
    synchronize = torch.cuda.synchronize if is_cuda else torch.mps.synchronize

    class TimedRunner(RealMiniMaxH3Runner):
        stage2_seconds = None

        @contextmanager
        def measure_stage_memory(self, name):
            if not is_cuda:
                yield
                return
            self.record_peak("between_stages")
            torch.cuda.reset_peak_memory_stats(device)
            try:
                yield
            finally:
                self.record_peak(name)
                torch.cuda.reset_peak_memory_stats(device)

        def record_peak(self, stage):
            for metric, counter in (("allocated", torch.cuda.max_memory_allocated),
                                    ("reserved", torch.cuda.max_memory_reserved)):
                key = f"peak_{stage}_torch_{metric}_mib"
                value = counter(device) // 2**20
                self.stage_peaks[key] = max(value, self.stage_peaks.get(key, 0))

        def _run_stage1_text_encoder(self, *stage_args, **stage_kwargs):
            with self.measure_stage_memory("stage1"):
                return super()._run_stage1_text_encoder(*stage_args, **stage_kwargs)

        def _run_stage2_denoise(self, *stage_args, **stage_kwargs):
            synchronize()
            start = time.perf_counter()
            try:
                with self.measure_stage_memory("stage2"):
                    return super()._run_stage2_denoise(*stage_args, **stage_kwargs)
            finally:
                synchronize()
                self.stage2_seconds = round(time.perf_counter() - start, 3)

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # The MP4 encoder stages lossless frames. Put them on the output volume.
    tempfile.tempdir = str(out)
    cfg = EngineConfig(profile_id=args.profile, weights_dir=args.weights_dir.resolve(), output_dir=out)
    runner = TimedRunner(cfg, StrataMemoryHierarchy(cfg))
    refs = []
    for path in REFERENCES:
        with Image.open(path) as img:
            refs.append(img.convert("RGB"))
    checkpoints = runner._find_weights("Ref2VA")
    required = ("dit", "text_encoder", "video_vae", "audio_vae")
    missing = [key for key in required if not checkpoints.get(key)]
    if missing:
        parser.error(f"Missing local checkpoint(s) in {cfg.weights_dir}: {', '.join(missing)}.")
    generation = {
        "partition": "Ref2VA", "prompt": args.prompt, "width": WIDTH, "height": HEIGHT,
        "num_frames": FRAMES, "num_steps": STEPS, "enable_audio": True,
    }
    device_info = torch.cuda.get_device_properties(device) if is_cuda else None
    metadata = {
        "generation": generation, "fps": 24, "profile": args.profile,
        "device": str(device), "gpu": device_info.name if is_cuda else platform.machine(),
        "cuda_total_mib": device_info.total_memory // 2**20 if is_cuda else None,
        "dtype": str(dtype), "platform": platform.platform(), "python": platform.python_version(),
        "versions": {name: version(name) for name in ("torch", "diffusers", "transformers", "av")},
        "cuda_runtime": torch.version.cuda, "warmup_enabled": not args.no_warmup,
        "runner_sha256": digest(ROOT / "openfal/runtime/minimax_h3_runner.py"),
        "memory_planner_sha256": digest(ROOT / "openfal/runtime/minimax_h3_memory.py"),
        "references": [{"file": p.name, "sha256": digest(p)} for p in REFERENCES],
        "checkpoints": {key: {"file": str(checkpoints[key]), "bytes": checkpoints[key].stat().st_size,
                             "mtime_ns": checkpoints[key].stat().st_mtime_ns} for key in required},
    }
    if not args.no_warmup and args.warmup_steps != STEPS:
        metadata["warmup_steps"] = args.warmup_steps
    if os.environ.get("OPENFAL_PIN_SWAP") == "0":
        metadata["pin_swap_enabled"] = False
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    metadata["revision"] = revision.stdout.strip() or None

    def run_case(seed, edge, label, warmup):
        video = out / f"{label}.mp4"
        partial = out / f"{label}.partial.mp4"
        record_path = out / f"{label}.json"
        record = {
            "status": "running", "seed": seed, "reference_image_short_edge": edge,
            "warmup": warmup, "metadata": metadata, "started": datetime.now(timezone.utc).isoformat(),
        }
        runner.stage2_seconds = None
        runner.stage_peaks = {}
        synchronize()
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(device)
            record["cuda_free_start_mib"] = torch.cuda.mem_get_info(device)[0] // 2**20
        write_record(record_path, record)
        print(f"{label}: start", flush=True)
        monitor = GpuMonitor() if is_cuda else monitor_mps(torch.mps, record)
        try:
            with monitor:
                start = time.perf_counter()
                inputs = dict(generation, num_steps=args.warmup_steps) if warmup else generation
                runner.generate_video(
                    **inputs, reference_images=refs, reference_image_short_edge=edge,
                    seed=seed, output_path=partial, on_log=lambda msg: print(msg, flush=True),
                )
                synchronize()
                record["wall_seconds"] = round(time.perf_counter() - start, 3)
            if not partial.is_file() or not partial.stat().st_size:
                raise RuntimeError(f"Missing video from generation: {partial}")
            partial.replace(video)
            record.update(status="ok", video=video.name, bytes=video.stat().st_size)
        except Exception as exc:
            record.update(status="error", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            record["stage2_seconds"] = runner.stage2_seconds
            if is_cuda:
                runner.record_peak("between_stages")
                record.update(runner.stage_peaks)
                for metric in ("allocated", "reserved"):
                    record[f"peak_torch_{metric}_mib"] = max(
                        value for key, value in runner.stage_peaks.items() if key.endswith(f"_{metric}_mib")
                    )
                record["peak_entire_device_smi_mib"] = monitor.peak_vram_mib
            write_record(record_path, record)
            print(f"{label}: {record['status']}, wall={record.get('wall_seconds')}s, "
                  f"stage2={runner.stage2_seconds}s", flush=True)

    pending = []
    for seed, edge in cases(args.edges, args.seeds):
        label = f"seed-{seed}-edge-{edge}"
        record_path = out / f"{label}.json"
        if record_path.is_file():
            previous = json.loads(record_path.read_text(encoding="utf-8"))
            if previous["metadata"] != metadata:
                parser.error(f"Settings in {record_path} differ from this run. Choose another output directory.")
            video = out / f"{label}.mp4"
            if previous["status"] == "ok" and video.is_file() and video.stat().st_size == previous["bytes"]:
                print(f"{label}: already complete", flush=True)
                continue
        pending.append((seed, edge, label))
    if pending and not args.no_warmup:
        edge = args.edges[0]
        run_case(41, edge, f"warmup-edge-{edge}", warmup=True)
    for seed, edge, label in pending:
        run_case(seed, edge, label, warmup=False)


if __name__ == "__main__":
    main()
