"""Build a matched visual and audio comparison of two short Ref2VA MP4s.

Usage: python -m benchmark.inspect_minimax_reference baseline.mp4 candidate.mp4
       --output-dir comparison [--reference portrait.png --reference street.png]

Requires ffmpeg and ffprobe on PATH. The left column and baseline.wav come
from the first MP4. Listen to the exported files at the same playback volume.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps


WIDTH, HEIGHT = 400, 224
FIT = (
    f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,"
    f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2,setsar=1"
)


def run(*args: str | Path) -> bytes:
    proc = subprocess.run(args, capture_output=True)
    if proc.returncode:
        raise ValueError(proc.stderr.decode(errors="replace").strip())
    return proc.stdout


def probe(path: Path, *args: str) -> dict:
    return json.loads(run("ffprobe", "-v", "error", *args, "-of", "json", path))


def inspect_clip(path: Path) -> tuple[dict, list[float]]:
    info = probe(path, "-show_streams", "-show_format")
    frames = probe(
        path, "-select_streams", "v:0", "-show_frames", "-show_entries", "frame=best_effort_timestamp_time"
    ).get("frames", [])
    times = [float(frame["best_effort_timestamp_time"]) for frame in frames]
    if not times:
        raise ValueError(f"No decoded video frames in {path}")
    return info, [t - times[0] for t in times]


def sample_frames(path: Path, indices: list[int]) -> list[Image.Image]:
    unique = sorted(set(indices))
    select = "+".join(f"eq(n\\,{i})" for i in unique)
    raw = run(
        "ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0", "-vf", f"select={select},{FIT}",
        "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    )
    stride = WIDTH * HEIGHT * 3
    if len(raw) != stride * len(unique):
        raise ValueError(f"Decoded an unexpected number of preview frames from {path}")
    images = {
        index: Image.frombytes("RGB", (WIDTH, HEIGHT), raw[i * stride:(i + 1) * stride])
        for i, index in enumerate(unique)
    }
    return [images[i] for i in indices]


def contact_sheet(
    output: Path, labels: list[str], frames: list[list[Image.Image]], times: list[float], references: list[Path]
) -> None:
    label_h = 28
    row_h = label_h + HEIGHT
    reference_rows = (len(references) + 1) // 2
    sheet = Image.new("RGB", (WIDTH * 2, (reference_rows + len(times)) * row_h), "#181818")
    draw = ImageDraw.Draw(sheet)
    for i, path in enumerate(references):
        x, y = (i % 2) * WIDTH, (i // 2) * row_h
        draw.text((x + 6, y + 5), f"Picture {i + 1}   {path.name}", fill="white")
        with Image.open(path) as source:
            ref = ImageOps.contain(ImageOps.exif_transpose(source).convert("RGB"), (WIDTH, HEIGHT))
        sheet.paste(ref, (x + (WIDTH - ref.width) // 2, y + label_h + (HEIGHT - ref.height) // 2))
    for row, timestamp in enumerate(times):
        y = (reference_rows + row) * row_h
        for col, label in enumerate(labels):
            x = col * WIDTH
            draw.text((x + 6, y + 5), f"{label}   {timestamp:.2f} s", fill="white")
            sheet.paste(frames[col][row], (x, y + label_h))
    sheet.save(output)


def dbfs(value: float) -> float | str:
    return round(20 * math.log10(value), 2) if value > 0 else "-inf"


def export_audio(path: Path, wav: Path, streams: list[dict]) -> dict | None:
    source = next((s for s in streams if s["codec_type"] == "audio"), None)
    if source is None:
        return None
    run("ffmpeg", "-v", "error", "-y", "-i", path, "-map", "0:a:0", "-c:a", "pcm_s16le", wav)
    with wave.open(str(wav), "rb") as audio:
        channels = audio.getnchannels()
        rate = audio.getframerate()
        values = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
    if not values.size:
        raise ValueError(f"Audio stream had no decoded samples in {path}")
    samples = values.reshape(-1, channels).astype(np.float64) / 32768
    rms = np.sqrt(np.mean(np.square(samples), axis=0))
    data = {
        "wav": wav.name, "source_codec": source["codec_name"], "channels": channels,
        "source_layout": source.get("channel_layout"), "sample_rate_hz": rate,
        "source_start_s": source.get("start_time"), "source_duration_s": source.get("duration"),
        "decoded_duration_s": len(samples) / rate,
        "rms_dbfs_per_channel": [dbfs(v) for v in rms],
        "peak_dbfs_per_channel": [dbfs(v) for v in np.abs(samples).max(axis=0)],
    }
    if channels == 2:
        data["left_minus_right_rms_dbfs"] = dbfs(np.sqrt(np.mean(np.square(samples[:, 0] - samples[:, 1]))))
    return data


def compare(baseline: Path, candidate: Path, output: Path, references: list[Path]) -> None:
    paths = [baseline, candidate]
    clips = [inspect_clip(path) for path in paths]
    last = min(times[-1] for _, times in clips)
    targets = [last * i / 4 for i in range(5)] if last else [0.0]
    indices = [
        [min(range(len(times)), key=lambda i: abs(times[i] - t)) for t in targets]
        for _, times in clips
    ]
    frames = [sample_frames(p, samples) for p, samples in zip(paths, indices)]
    contact_sheet(output / "contact.png", [p.stem for p in paths], frames, targets, references)
    filters = (
        f"[0:v:0]setpts=PTS-STARTPTS,{FIT}[l];[1:v:0]setpts=PTS-STARTPTS,{FIT}[r];"
        "[l][r]hstack=shortest=1"
    )
    run(
        "ffmpeg", "-v", "error", "-i", baseline, "-i", candidate, "-filter_complex", filters, "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", output / "motion.mp4",
    )
    report = {
        "contact_sheet": "contact.png", "motion_preview": "motion.mp4",
        "reference_images": [str(p.resolve()) for p in references],
        "target_times_s": targets, "clips": {},
    }
    for name, path, (info, times), positions in zip(("baseline", "candidate"), paths, clips, indices):
        video = next(s for s in info["streams"] if s["codec_type"] == "video")
        report["clips"][name] = {
            "path": str(path.resolve()), "codec": video["codec_name"], "width": video["width"],
            "height": video["height"], "average_frame_rate": video["avg_frame_rate"],
            "frame_count": len(times), "duration_s": float(video.get("duration") or info["format"]["duration"]),
            "source_start_s": video.get("start_time"),
            "sampled_frames": positions, "sampled_times_s": [times[i] for i in positions],
            "audio": export_audio(path, output / f"{name}.wav", info["streams"]),
        }
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare synchronized Ref2VA frames, motion and audio.")
    parser.add_argument("baseline", type=Path, help="MP4 displayed on the left")
    parser.add_argument("candidate", type=Path, help="MP4 displayed on the right")
    parser.add_argument("--reference", type=Path, action="append", default=[], help="Reference image in prompt order")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        filenames = ("contact.png", "motion.mp4", "baseline.wav", "candidate.wav", "comparison.json")
        if any((args.output_dir / name).exists() for name in filenames):
            raise ValueError(f"Comparison artifacts already exist in {args.output_dir}. Choose a fresh directory.")
        with tempfile.TemporaryDirectory(dir=args.output_dir) as tmp:
            staging = Path(tmp)
            compare(args.baseline, args.candidate, staging, args.reference)
            for name in filenames:
                artifact = staging / name
                if artifact.exists():
                    artifact.rename(args.output_dir / name)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Comparison failed: {error}\n")
    print(args.output_dir.resolve() / "comparison.json")


if __name__ == "__main__":
    main()
