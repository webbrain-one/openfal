"""Exercise native Vulkan image selection through the fal API and its real queue."""

import base64
import io
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from openfal.config import EngineConfig, ImageBackend, get_default_config
from openfal.runtime.ncnn_image_runner import NcnnImageRunner
from openfal.server.app import create_app


@pytest.fixture
def vulkan_app(tmp_path, monkeypatch):
    # Explicit native routing must work even when synthetic fallback is enabled.
    monkeypatch.setenv("OPENFAL_SYNTHETIC_FALLBACK", "1")
    cfg = EngineConfig(image_backend=ImageBackend.NCNN_VULKAN, image_vulkan_gpu=2,
                       weights_dir=tmp_path / "weights", output_dir=tmp_path / "outputs", cache_dir=tmp_path / "cache")
    return create_app(cfg)


@pytest.mark.parametrize("endpoint,family,steps,queued,edit", [
    ("fal-ai/minimax/h3/text-to-image", "h3image", 6, False, False),
    ("minimax/h3/image-to-image", "h3image", 6, True, True),
    ("qwen-image-2.1/turbo", "qwenimage21-turbo", 8, True, False),
    ("fal-ai/qwen/image-2.1/edit", "qwenimage21-turbo", 8, False, True),
])
def test_vulkan_image_response_and_dispatch(vulkan_app, monkeypatch, tmp_path, endpoint, family, steps, queued, edit):
    calls = []
    ready = Mock()
    monkeypatch.setattr(NcnnImageRunner, "check_ready", ready)

    def generate(self, **kwargs):
        assert self.family == family and self.gpu_id == 2
        assert self.model_dir == tmp_path / "weights" / "ncnn" / family
        calls.append(kwargs)
        result = Image.new("RGB", (kwargs["width"], kwargs["height"]), "white")
        result.save(kwargs["output_path"])
        return result

    monkeypatch.setattr(NcnnImageRunner, "generate", generate)
    request = {"prompt": "Two dogs", "seed": 0, "resolution": "480P", "num_images": 2, "sync_mode": not queued}
    if edit:
        reference_paths = []
        for color in ("red", "blue"):
            path = tmp_path / f"{color}.png"
            Image.new("RGB", (32, 32), color).save(path)
            reference_paths.append(str(path))
        request["reference_image_urls"] = reference_paths

    with TestClient(vulkan_app) as client:
        assert client.get("/health").json()["image_backend"] == "ncnn-vulkan"
        if queued:
            response = client.post(f"/queue/{endpoint}", json={"input": request})
            assert response.status_code == 200, response.text
            submitted = response.json()
            job = vulkan_app.state.queue_mgr.get_job(submitted["request_id"])
            assert job.done_event.wait(timeout=5)
            response = client.get(submitted["response_url"])
        else:
            response = client.post(f"/{endpoint}", json=request)
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["strata_engine"]["mode"] == "real_ncnn_vulkan"
        assert data["strata_engine"]["vulkan_gpu"] == 2
        assert data["seed"] == 0 and data["prompt"] == request["prompt"]
        assert len(data["images"]) == 2 and data["has_nsfw_concepts"] == [False, False]
        for image in data["images"]:
            assert image["content_type"] == "image/png"
            if queued:
                raw = client.get(image["url"]).content
            else:
                prefix, encoded = image["url"].split(",")
                assert prefix == "data:image/png;base64"
                raw = base64.b64decode(encoded)
            assert len(raw) == image["file_size"]
            with Image.open(io.BytesIO(raw)) as output:
                assert output.size == (image["width"], image["height"]) == (832, 480)
        assert [call["seed"] for call in calls] == [0, 1]
        assert all(call["num_steps"] == steps and call["guidance_scale"] == 1.0 for call in calls)
        if edit:
            assert [ref.getpixel((0, 0)) for ref in calls[0]["reference_images"]] == [(255, 0, 0), (0, 0, 255)]
        else:
            assert calls[0]["reference_images"] is None
        ready.assert_called_once_with(editing=edit)


def test_missing_native_installation_fails_without_fallback(vulkan_app, tmp_path):
    missing = tmp_path / "missing" / "h3image-ncnn-vulkan"
    vulkan_app.state.config.h3image_ncnn_executable = str(missing)
    with TestClient(vulkan_app) as client:
        response = client.post("/minimax/h3/text-to-image", json={"prompt": "A cat"})
    assert response.status_code == 500
    assert str(missing) in response.json()["detail"]
    assert not list(vulkan_app.state.config.output_dir.glob("*.png"))


@pytest.mark.parametrize("endpoint,expected_mode", [
    ("qwen/image-2.1/edit", "RGBA"),
    ("minimax/h3/image-to-image", "RGB"),
])
def test_uploaded_and_palette_references_reach_native_edit_encoder(
    vulkan_app, monkeypatch, endpoint, expected_mode,
):
    transparent = Image.new("RGBA", (2, 1), (10, 20, 30, 0))
    transparent.putpixel((1, 0), (10, 20, 30, 127))
    source = io.BytesIO()
    transparent.save(source, "PNG")
    indexed = Image.new("P", (2, 1))
    indexed.putpalette([10, 20, 30, 10, 20, 30] + [0] * (768 - 6))
    indexed.putdata([0, 1])
    palette_png = io.BytesIO()
    indexed.save(palette_png, "PNG", transparency=0)
    data_uri = "data:image/png;base64," + base64.b64encode(palette_png.getvalue()).decode()

    monkeypatch.setattr(NcnnImageRunner, "check_ready", Mock())

    def generate(self, *, reference_images, output_path, **kwargs):
        assert len(reference_images) == 2
        for ref, second_alpha in zip(reference_images, (127, 255)):
            assert ref.mode == expected_mode
            if expected_mode == "RGBA":
                assert ref.getpixel((0, 0)) == (10, 20, 30, 0)
                assert ref.getpixel((1, 0)) == (10, 20, 30, second_alpha)
            else:
                assert ref.tobytes() == transparent.convert("RGB").tobytes()
        output = Image.new("RGB", (32, 32))
        output.save(output_path)
        return output

    monkeypatch.setattr(NcnnImageRunner, "generate", generate)
    with TestClient(vulkan_app) as client:
        upload = client.post("/v1/storage/upload", content=source.getvalue(), headers={"Content-Type": "image/png"})
        upload.raise_for_status()
        response = client.post("/" + endpoint, json={"reference_image_urls": [upload.json()["url"], data_uri]})
    assert response.status_code == 200, response.text


@pytest.mark.parametrize("endpoint,options", [
    ("minimax/h3/text-to-image", {"num_inference_steps": 7}),
    ("minimax/h3/text-to-image", {"guidance_scale": 0}),
    ("minimax/h3/text-to-image", {"negative_prompt": "noise"}),
    ("qwen-image-2.1/turbo", {"negative_prompt": ["noise"]}),
    ("minimax/h3/text-to-image", {"seed": 2**64}),
    ("qwen-image-2.1/turbo", {"seed": -1}),
    ("qwen-image-2.1/turbo", {"seed": 2**32 - 1, "num_images": 2}),
    ("qwen-image-2.1/turbo", {"num_inference_steps": 7}),
    ("qwen/image-2.1/edit", {"reference_image_urls": ["portrait.png"] * 11}),
    ("qwen/image-2.1/edit", {}),
    ("qwen-image-2.1/turbo", {"reference_video_urls": ["clip.mp4"]}),
])
@pytest.mark.parametrize("prefix", ["/", "/queue/"])
def test_invalid_vulkan_options_return_422_before_submission(vulkan_app, monkeypatch, endpoint, options, prefix):
    submit = Mock(side_effect=AssertionError("Invalid request reached queue"))
    monkeypatch.setattr(vulkan_app.state.queue_mgr, "submit_job", submit)
    with TestClient(vulkan_app) as client:
        response = client.post(prefix + endpoint, json={"input": {"prompt": "test", **options}})
    assert response.status_code == 422, response.text
    submit.assert_not_called()


def test_vulkan_error_rolls_back_the_image_batch(vulkan_app, monkeypatch):
    monkeypatch.setattr(NcnnImageRunner, "check_ready", Mock())

    def generate(self, *, seed, output_path, **kwargs):
        image = Image.new("RGB", (16, 16))
        image.save(output_path)
        if seed == 2:
            raise RuntimeError("native generation failed")
        return image

    monkeypatch.setattr(NcnnImageRunner, "generate", generate)
    with TestClient(vulkan_app) as client:
        response = client.post("/qwen-image-2.1/turbo", json={"prompt": "test", "num_images": 2, "seed": 1})
    assert response.status_code == 500 and "native generation failed" in response.text
    assert not list(vulkan_app.state.config.output_dir.glob("*.png"))


def test_vulkan_image_selection_leaves_video_on_pytorch(vulkan_app, monkeypatch):
    monkeypatch.delenv("OPENFAL_SYNTHETIC_FALLBACK")
    prepare = Mock(side_effect=RuntimeError("PyTorch video selected"))
    monkeypatch.setattr(vulkan_app.state.runner, "_prepare_real_partition", prepare)
    with TestClient(vulkan_app) as client:
        response = client.post("/minimax/h3/text-to-video", json={"prompt": "test"})
    assert "PyTorch video selected" in response.text
    prepare.assert_called_once_with("FL2VA")


def test_image_backend_config_defaults_and_override(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENFAL_IMAGE_BACKEND", raising=False)
    monkeypatch.setenv("OPENFAL_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("OPENFAL_CACHE_DIR", str(tmp_path / "cache"))
    assert EngineConfig().image_backend == ImageBackend.PYTORCH
    monkeypatch.setenv("OPENFAL_IMAGE_BACKEND", "ncnn-vulkan")
    monkeypatch.setenv("OPENFAL_H3IMAGE_NCNN_MODEL_DIR", str(tmp_path / "custom"))
    monkeypatch.setenv("OPENFAL_IMAGE_VULKAN_GPU", "1")
    cfg = get_default_config()
    assert cfg.image_backend == ImageBackend.NCNN_VULKAN and cfg.image_vulkan_gpu == 1
    assert Path(cfg.h3image_ncnn_model_dir) == tmp_path / "custom"
    assert get_default_config(image_backend="pytorch").image_backend == ImageBackend.PYTORCH
