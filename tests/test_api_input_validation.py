"""Invalid generation requests return 422 before any job/model execution."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from openfal.config import EngineConfig
from openfal.server.app import create_app
from openfal.server.schemas import MiniMaxH3Input


@pytest.fixture
def client_and_submit(tmp_path):
    app = create_app(EngineConfig(
        weights_dir=tmp_path / "weights", output_dir=tmp_path / "outputs", cache_dir=tmp_path / "cache",
    ))
    job = SimpleNamespace(
        status="COMPLETED", result={"images": []},
        to_status_dict=lambda **kwargs: {"status": "IN_QUEUE", "request_id": "test-request"},
    )
    submit = Mock(return_value=job)
    app.state.queue_mgr.submit_job = submit
    with TestClient(app) as client:
        yield client, submit


@pytest.fixture(params=[
    ("/minimax/h3/text-to-image", {}),
    ("/queue/minimax/h3/text-to-image", {}),
    ("/minimax/h3/text-to-image?queue=true", {}),
    ("/minimax/h3/text-to-image", {"x-fal-queue": "true"}),
])
def submission_route(request):
    return request.param


@pytest.mark.parametrize("raw,location,error_type", [
    ('{"duration": 0}', ["body", "duration"], "greater_than_equal"),
    ('{"input": {"resolution": "invalid"}}', ["body", "input", "resolution"], "enum"),
    ('{"duration": 0, "input": {"prompt": "valid"}}', ["body", "duration"], "greater_than_equal"),
    ('{"input": []}', ["body", "input"], "dict_type"),
    ('{"input": null}', ["body", "input"], "dict_type"),
    ('[]', ["body"], "dict_type"),
    ('"prompt"', ["body"], "dict_type"),
    ('42', ["body"], "dict_type"),
    ('null', ["body"], "missing"),
    ('{"prompt":', None, "json_invalid"),
])
def test_invalid_generation_body_returns_422_without_submission(
    client_and_submit, submission_route, raw, location, error_type,
):
    client, submit = client_and_submit
    route, headers = submission_route
    response = client.post(route, content=raw, headers={"Content-Type": "application/json", **headers})
    assert response.status_code == 422, response.text
    error = response.json()["detail"][0]
    assert error["type"] == error_type
    if location is not None:
        assert error["loc"] == location
    submit.assert_not_called()


@pytest.mark.parametrize("wrapped", [False, True])
def test_valid_flat_and_wrapped_inputs_preserve_payload(client_and_submit, submission_route, wrapped):
    client, submit = client_and_submit
    route, headers = submission_route
    fields = {"prompt": "a poodle", "duration": 2, "seed": 0, "custom_option": "preserved"}
    body = {"prompt": "overridden", "input": fields} if wrapped else fields
    response = client.post(route, json=body, headers=headers)
    assert response.status_code == 200, response.text
    submit.assert_called_once()
    actual = submit.call_args.kwargs["payload"]
    for key, value in fields.items():
        assert actual[key] == value
    assert actual["num_inference_steps"] is None
    assert "input" not in actual


@pytest.mark.parametrize("route,wrapped", [
    ("/fal-ai/minimax/h3/reference-to-video", False),
    ("/queue/minimax/h3-max/reference-to-video", True),
])
@pytest.mark.parametrize("edge", [None, 1024, 2048], ids=["omitted", "1024", "2048"])
def test_ref2va_submits_supported_reference_image_size(client_and_submit, route, wrapped, edge):
    client, submit = client_and_submit
    fields = {"reference_image_urls": ["portrait.png"]}
    if edge is not None:
        fields["reference_image_short_edge"] = edge
    response = client.post(route, json={"input": fields} if wrapped else fields)

    assert response.status_code == 200, response.text
    submit.assert_called_once()
    payload = submit.call_args.kwargs["payload"]
    assert payload.get("reference_image_short_edge", 2048) == (2048 if edge is None else edge)


@pytest.mark.parametrize("route", ["/minimax/h3/reference-to-video", "/qwen/image-2.1/text-to-image"])
def test_reusing_generic_input_does_not_set_a_reference_size(client_and_submit, route):
    client, submit = client_and_submit
    response = client.post(route, json=MiniMaxH3Input(prompt="example").model_dump())
    assert response.status_code == 200, response.text
    assert "reference_image_short_edge" not in submit.call_args.kwargs["payload"]


@pytest.mark.parametrize("prefix,wrapped", [("/", False), ("/queue/", True)])
@pytest.mark.parametrize("endpoint,edge", [
    ("minimax/h3/reference-to-video", 512),
    ("minimax/h3/reference-to-video", "1024"),
    ("minimax/h3/reference-to-video", 1024.0),
    ("minimax/h3/text-to-video", 2048),
    ("minimax/h3/text-to-image", 1024),
    ("qwen/image-2.1/edit", 1024),
    ("wan/v2.2/recast", 2048),
])
def test_invalid_reference_image_size_rejected_before_submission(
    client_and_submit, prefix, wrapped, endpoint, edge,
):
    client, submit = client_and_submit
    fields = {"reference_image_short_edge": edge}
    response = client.post(prefix + endpoint, json={"input": fields} if wrapped else fields)

    assert response.status_code == 422, response.text
    expected_loc = ["body", "input", "reference_image_short_edge"] if wrapped else ["body", "reference_image_short_edge"]
    assert response.json()["detail"][0]["loc"] == expected_loc
    submit.assert_not_called()
