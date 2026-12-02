from pathlib import Path

from PIL import Image
import pytest
import torch

from openfal.config import EngineConfig
from openfal.engine.runner import OpenFalRunner


@pytest.fixture
def runner(tmp_path, monkeypatch):
    import openfal.runtime.common as common

    monkeypatch.delenv("OPENFAL_SYNTHETIC_FALLBACK", raising=False)
    monkeypatch.setattr(common, "resolve_compute_device_and_dtype", lambda: (torch.device("cpu"), torch.float32))
    instance = OpenFalRunner(EngineConfig(
        profile_id="single_5090_32gb",
        weights_dir=tmp_path / "weights",
        output_dir=tmp_path / "outputs",
        cache_dir=tmp_path / "cache",
    ))

    class RuntimeStub:
        calls = []

        def has_weights_for(self, partition):
            return True

        def generate_video(self, **kwargs):
            self.calls.append(kwargs)
            Path(kwargs["output_path"]).write_bytes(b"stub video")

        def evict(self):
            pass

    instance._real_minimax_runner = RuntimeStub()
    return instance


@pytest.mark.parametrize("payload", [
    {"reference_image_urls": ["portrait.png"]},
    {"face_image_url": "portrait.png"},
    {"source_face_url": "portrait.png"},
    {"start_image_url": "first.png", "reference_image_urls": ["portrait.png"]},
])
def test_fl2va_rejects_references_it_cannot_condition_on(runner, payload):
    with pytest.raises(ValueError, match="reference-to-video endpoint"):
        runner.execute("minimax/h3/image-to-video", payload)
    assert not runner._real_minimax_runner.calls


def test_fl2va_rejects_conflicting_start_frame_aliases(runner):
    with pytest.raises(ValueError, match="same starting frame"):
        runner.execute("minimax/h3/image-to-video", {
            "start_image_url": "first.png", "image_url": "other.png",
        })
    assert not runner._real_minimax_runner.calls


@pytest.mark.parametrize("payload,start,end", [
    ({"start_image_url": "first.png"}, "first.png", None),
    ({"image_url": "first.png"}, "first.png", None),
    ({"end_image_url": "last.png"}, None, "last.png"),
    ({"start_image_url": "first.png", "end_image_url": "last.png"}, "first.png", "last.png"),
    ({"start_image_url": "first.png", "image_url": "first.png"}, "first.png", None),
])
def test_fl2va_reuses_decoded_anchors_and_preserves_last_frame_only(runner, monkeypatch, payload, start, end):
    images = {url: Image.new("RGB", (32, 32)) for url in payload.values()}
    loaded = []

    def load_once(url):
        assert url not in loaded, "A validated anchor must not be fetched a second time"
        loaded.append(url)
        return images[url]

    monkeypatch.setattr(runner.face_conditioner, "load_image_from_url_or_path", load_once)
    runner.execute("minimax/h3/image-to-video", payload)
    call, = runner._real_minimax_runner.calls
    assert call["start_image"] is images.get(start)
    assert call["end_image"] is images.get(end)
    assert set(loaded) == set(images)


def test_fl2va_unreadable_anchor_fails_before_generation(runner, monkeypatch):
    monkeypatch.setattr(runner.face_conditioner, "load_image_from_url_or_path", lambda url: None)
    with pytest.raises(ValueError, match="Could not load reference image"):
        runner.execute("minimax/h3/image-to-video", {"end_image_url": "broken.png"})
    assert not runner._real_minimax_runner.calls


@pytest.mark.parametrize("endpoint", ["minimax/h3/reference-to-video", "minimax/h3-max/recast"])
def test_minimax_rejects_wan_driving_alias_before_generation(runner, monkeypatch, endpoint):
    def unexpected_dispatch(*args, **kwargs):
        pytest.fail("Unsupported driving alias must be rejected before real inference dispatch")

    monkeypatch.setattr(runner, "_try_execute_real", unexpected_dispatch)
    with pytest.raises(ValueError, match="driving_video_url requires Wan Animate"):
        runner.execute(endpoint, {"face_image_url":"identity.png", "driving_video_url":"motion.mp4"})
    assert not runner._real_minimax_runner.calls


@pytest.mark.parametrize("options,expected", [
    ({}, 2048),
    ({"reference_image_short_edge": None}, 2048),
    ({"reference_image_short_edge": 2048}, 2048),
    ({"reference_image_short_edge": 1024}, 1024),
])
def test_ref2va_dispatches_reference_image_size(runner, tmp_path, options, expected):
    portrait = tmp_path / "portrait.png"
    Image.new("RGB", (32, 32)).save(portrait)
    runner.execute("minimax/h3/reference-to-video", {"reference_image_urls": [str(portrait)], **options})

    call, = runner._real_minimax_runner.calls
    assert call["partition"] == "Ref2VA"
    assert len(call["reference_images"]) == 1
    # Omitting the keyword invokes RealMiniMaxH3Runner.generate_video's 2048 default.
    assert call.get("reference_image_short_edge", 2048) == expected


def test_real_video_response_uses_only_the_current_requests_block_counts(runner, monkeypatch):
    runtime = runner._real_minimax_runner
    generate = runtime.generate_video

    def planned_video(**kwargs):
        kwargs["block_residency"].update(vram_counter_blocks=39, ram_pantry_blocks=11)
        generate(**kwargs)

    monkeypatch.setattr(runtime, "generate_video", planned_video)
    stats = runner.execute("minimax/h3/text-to-video", {})["strata_engine"]
    assert (stats["vram_counter_blocks"], stats["ram_pantry_blocks"]) == (39, 11)

    # A subsequent unplanned run reports its profile defaults.
    monkeypatch.setattr(runtime, "generate_video", generate)
    stats = runner.execute("minimax/h3/text-to-video", {})["strata_engine"]
    resident = runner.config.profile.resident_vram_blocks
    assert (stats["vram_counter_blocks"], stats["ram_pantry_blocks"]) == (
        resident, runner.config.profile.total_dit_blocks - resident,
    )


@pytest.mark.parametrize("endpoint,edge", [
    ("minimax/h3/reference-to-video", 512),
    ("minimax/h3/text-to-video", 2048),
])
def test_direct_runner_rejects_invalid_reference_size_before_inference(runner, endpoint, edge):
    with pytest.raises(ValueError, match="reference_image_short_edge"):
        runner.execute(endpoint, {"reference_image_short_edge": edge})
    assert not runner._real_minimax_runner.calls
