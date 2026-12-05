import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from openfal.runtime.ncnn_image_runner import NcnnImageRunner


def install_models(root, family):
    model = root / family
    shared = model if family == "h3image" else root / "qwenimage21"
    stems = ["text_encoder/text_encoder", "vision/vision_encoder", "vae/encoder", "vae/decoder"]
    assets = ["processor/vocab.txt", "processor/merges.txt", "vision/vision_pos_embed.f32"]
    if family == "h3image":
        stems.append("transformer/transformer-core")
        assets += ["processor/added_tokens.txt", "text_encoder/embedding.bin",
                   "transformer/fixed-modulations-bf16.bin", "transformer/transformer-core.ncnn.bin.sha256"]
    else:
        for name in ("input", "blocks", "output"):
            local_bin = model / f"transformer/{name}.ncnn.bin"
            local_bin.parent.mkdir(parents=True, exist_ok=True)
            local_bin.write_bytes(b"turbo")
            assets.append(f"transformer/{name}.ncnn.param")
    assets += [f"{stem}.ncnn.{extension}" for stem in stems for extension in ("param", "bin")]
    for name in assets:
        path = shared / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    return model


@pytest.mark.parametrize("family,steps,guidance,negative", [
    ("h3image", 6, 1.0, None), ("qwenimage21-turbo", 8, 2.5, "-unlikely & blurry"),
])
def test_publishes_valid_png_and_keeps_reference_order(tmp_path, monkeypatch, family, steps, guidance, negative):
    model = install_models(tmp_path, family)
    runner = NcnnImageRunner(family, sys.executable, model, gpu_id=2, enable_cache=False)
    seed = (1 << (64 if family == "h3image" else 32)) - 1
    output = tmp_path / "output with spaces" / "final.png"
    prompt = '-p "ağaç" & cat $(x)'
    refs = [Image.new("RGB", (7, 8), color) for color in ("red", "blue")]

    def run(args, **kwargs):
        assert isinstance(args, list) and not kwargs.get("shell")
        assert args[args.index("-p") + 1] == prompt
        for key, value in {"-m": str(model), "-g": "2", "-s": "64,96", "-r": str(seed),
                           "-l": str(steps), "-w": str(guidance)}.items():
            assert args[args.index(key) + 1] == value
        if negative is None:
            assert "-n" not in args
            assert args[args.index("--cache-size") + 1] == "0"
        else:
            assert args[args.index("-n") + 1] == negative
            assert "--cache-size" not in args
        ref_paths = [Path(args[i + 1]) for i, option in enumerate(args) if option == "-i"]
        assert len(ref_paths) == 2
        for ref_path, original in zip(ref_paths, refs):
            with Image.open(ref_path) as saved:
                assert saved.tobytes() == original.tobytes()
        staging = Path(args[args.index("-o") + 1])
        assert not output.exists() and staging.parent != output.parent
        Image.new("RGBA", (64, 96), (42, 20, 80, 33)).save(staging)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", run)
    image = runner.generate(prompt=prompt, width=64, height=96, num_steps=steps, seed=seed, guidance_scale=guidance,
                            negative_prompt=negative, reference_images=refs, output_path=output)
    assert image.getpixel((0, 0)) == (42, 20, 80, 33)
    with Image.open(output) as saved:
        assert saved.tobytes() == image.tobytes()
    assert list(output.parent.iterdir()) == [output]


def test_true_child_process_round_trips_unicode_empty_and_quoted_args(tmp_path, monkeypatch):
    family = "qwenimage21-turbo"
    model = install_models(tmp_path / "a model folder", family)
    args_record = tmp_path / "received.json"
    fake_cli = tmp_path / "test vendor.py"
    fake_cli.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "from PIL import Image\n"
        "args = sys.argv[1:]\n"
        "Path(os.environ['NCNN_TEST_RECORD']).write_text(json.dumps(args), encoding='utf-8')\n"
        "size = tuple(map(int, args[args.index('-s') + 1].split(',')))\n"
        "Image.new('RGBA', size, (12, 34, 56, 0)).save(args[args.index('-o') + 1])\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("NCNN_TEST_RECORD", str(args_record))
    real_run = subprocess.run

    # Use the test interpreter as a portable fake executable. All vendor flags go
    # through the real OS argv and subprocess handle/stream implementation.
    def start_fake_cli(args, **kwargs):
        return real_run([sys.executable, str(fake_cli), *args[1:]], **kwargs)

    monkeypatch.setattr(subprocess, "run", start_fake_cli)
    prompt = '-h İstanbul "yeşil" 雨 & $PATH'
    image = NcnnImageRunner(family, sys.executable, model).generate(
        prompt=prompt, width=64, height=64, num_steps=8, guidance_scale=2.0,
        negative_prompt="", seed=2147483655, output_path=tmp_path / "sonuç.png",
    )
    args = json.loads(args_record.read_text(encoding="utf-8"))
    assert args[args.index("-p") + 1] == prompt and args[args.index("-n") + 1] == ""
    assert args[args.index("-r") + 1] == "2147483655"
    assert image.getpixel((0, 0)) == (12, 34, 56, 0)


def test_qwen_requires_turbo_weights_but_needs_vision_only_for_edits(tmp_path):
    model = install_models(tmp_path, "qwenimage21-turbo")
    runner = NcnnImageRunner("qwenimage21-turbo", sys.executable, model)
    shared = model.parent / "qwenimage21"
    (shared / "vision/vision_pos_embed.f32").unlink()
    assert runner.check_ready().is_file()
    with pytest.raises(RuntimeError, match="vision_pos_embed"):
        runner.check_ready(editing=True)
    (model / "transformer/blocks.ncnn.bin").rename(shared / "transformer/blocks.ncnn.bin")
    with pytest.raises(RuntimeError, match="Missing Qwen Turbo weights"):
        runner.check_ready()
    with pytest.raises(ValueError, match="eight-step schedule"):
        NcnnImageRunner("qwenimage21-turbo", sys.executable, shared).check_ready()


@pytest.mark.parametrize("family,options,error", [
    ("h3image", {"negative_prompt": "blur"}, "no negative prompt"),
    ("h3image", {"guidance_scale": 2}, "guidance_scale"),
    ("h3image", {"width": 4100}, "4096"),
    ("h3image", {"seed": -1}, "18446744073709551615"),
    ("h3image", {"seed": 1 << 64}, "18446744073709551615"),
    ("qwenimage21-turbo", {"num_steps": 6}, "eight"),
    ("qwenimage21-turbo", {"seed": 1 << 32}, "4294967295"),
    ("qwenimage21-turbo", {"seed": -1}, "4294967295"),
    ("qwenimage21-turbo", {"width": 40}, "multiples of 16"),
    ("qwenimage21-turbo", {"width": 48, "reference_images": [None]}, "multiples of 32"),
    ("h3image", {"reference_images": [None] * 11}, "10 reference"),
])
def test_rejects_unsupported_requests_before_launch(tmp_path, family, options, error):
    args = dict(prompt="cat", width=64, height=64, num_steps=6 if family == "h3image" else 8,
                guidance_scale=1, seed=9, output_path=tmp_path / "out.png")
    args.update(options)
    with pytest.raises(ValueError, match=error):
        NcnnImageRunner(family, sys.executable, tmp_path).generate(**args)


@pytest.mark.parametrize("outcome,error", [
    ("exit", "out of VRAM"), ("missing", "without producing"), ("dimensions", "expected PNG"),
])
def test_failure_preserves_existing_output(tmp_path, monkeypatch, outcome, error):
    model = install_models(tmp_path, "h3image")
    output = tmp_path / "out.png"
    output.write_bytes(b"previous result")

    def run(args, **kwargs):
        staging = Path(args[args.index("-o") + 1])
        if outcome == "exit":
            staging.write_bytes(b"partial")
            kwargs["stdout"].write(b"out of VRAM")
            return subprocess.CompletedProcess(args, 1)
        if outcome == "dimensions":
            Image.new("RGB", (8, 8)).save(staging)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(RuntimeError, match=error):
        NcnnImageRunner("h3image", sys.executable, model).generate(
            prompt="a cup", width=64, height=64, num_steps=6, guidance_scale=1, seed=42, output_path=output,
        )
    assert output.read_bytes() == b"previous result"
    assert not list(tmp_path.glob(".ncnn-*"))
