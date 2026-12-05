"""Exercise Ref2VA preprocessing on CPU without loading a checkpoint."""

from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from openfal.config import EngineConfig
from openfal.engine.memory_hierarchy import StrataMemoryHierarchy
from openfal.runtime import minimax_h3_runner as mm


@pytest.fixture
def runner(monkeypatch, tmp_path):
    pytest.importorskip("diffusers")
    from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import MiniMaxH3Blocks

    config = EngineConfig(weights_dir=tmp_path)
    runner = mm.RealMiniMaxH3Runner(config, StrataMemoryHierarchy(config))
    runner._pipe = runner._wrap_modular_pipeline_device(MiniMaxH3Blocks().init_pipeline(), torch.device("cpu"))
    monkeypatch.setattr(runner, "_ensure_loaded", Mock())
    monkeypatch.setattr(mm, "resolve_compute_device_and_dtype", lambda: (torch.device("cpu"), torch.float32))
    return runner


def generate_reference(runner, image, **kwargs):
    runner.generate_video(
        partition="Ref2VA", prompt="portrait", width=832, height=480, num_frames=73,
        num_steps=20, seed=42, reference_images=[image], **kwargs,
    )


def test_request_changes_only_the_still_reference_size(runner, monkeypatch):
    class PreprocessingComplete(Exception):
        pass

    stage_one = Mock(side_effect=PreprocessingComplete)
    monkeypatch.setattr(runner, "_run_stage1_text_encoder", stage_one)
    image = Image.new("RGB", (160, 128))
    for options, edge in [
        ({"reference_image_short_edge": 512}, 512),
        ({"reference_image_short_edge": 1024}, 1024),
        ({}, 2048),
    ]:
        with pytest.raises(PreprocessingComplete):
            generate_reference(runner, image, **options)
        state = stage_one.call_args.args[1]
        assert state.get("normalized_references")[0].image.size == (edge * 5 // 4, edge)
        assert (state.get("width"), state.get("height"), state.get("num_frames")) == (832, 480, 73)
        assert runner._pipe.config.reference_image_short_edge == 2048


def test_bad_reference_restores_the_previous_pipeline_setting(runner):
    runner._pipe.update_components(reference_image_short_edge=1024)
    with pytest.raises(ValueError, match="aspect ratio|within 1:4 and 4:1"):
        generate_reference(runner, Image.new("RGB", (160, 16)), reference_image_short_edge=512)
    assert runner._pipe.config.reference_image_short_edge == 1024
