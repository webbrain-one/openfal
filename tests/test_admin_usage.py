from pathlib import Path

from fastapi.testclient import TestClient

from openfal.config import EngineConfig
from openfal.server.app import create_app


def _make_client(tmp_path: Path, *, api_key=None) -> TestClient:
    cfg = EngineConfig(
        profile_id="dual_5060ti_32gb",
        api_key=api_key,
        weights_dir=tmp_path / "weights",
        output_dir=tmp_path / "outputs",
        cache_dir=tmp_path / "cache",
    )
    return TestClient(create_app(cfg))


def test_admin_usage_totals_endpoints_and_recent_jobs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENFAL_SYNTHETIC_FALLBACK", "1")
    client = _make_client(tmp_path)

    for prompt in ("first image", "second image"):
        resp = client.post(
            "/qwen/image-2.1/text-to-image",
            json={"prompt": prompt, "resolution": "768P"},
        )
        assert resp.status_code == 200, resp.text
    resp = client.post(
        "/wan/v2.2/text-to-video",
        json={"prompt": "a short video", "resolution": "480P", "duration": 2},
    )
    assert resp.status_code == 200, resp.text

    usage_resp = client.get("/v1/admin/usage")
    assert usage_resp.status_code == 200
    usage = usage_resp.json()["usage"]

    assert usage["total_requests"] == 3
    assert usage["completed"] == 3
    assert usage["failed"] == 0
    assert usage["cancelled"] == 0
    assert usage["in_progress"] == 0
    assert usage["in_queue"] == 0
    assert usage["status_counts"] == {
        "IN_QUEUE": 0,
        "IN_PROGRESS": 0,
        "COMPLETED": 3,
        "FAILED": 0,
        "CANCELLED": 0,
    }
    assert usage["success_rate_pct"] == 100.0
    assert usage["total_inference_seconds"] >= 0
    assert usage["avg_inference_seconds"] is not None

    by_endpoint = {row["endpoint_id"]: row for row in usage["jobs_by_endpoint"]}
    assert set(by_endpoint) == {
        "qwen/image-2.1/text-to-image",
        "wan/v2.2/text-to-video",
    }
    assert by_endpoint["qwen/image-2.1/text-to-image"]["requests"] == 2
    assert by_endpoint["qwen/image-2.1/text-to-image"]["completed"] == 2
    assert by_endpoint["qwen/image-2.1/text-to-image"]["failed"] == 0
    assert by_endpoint["qwen/image-2.1/text-to-image"]["avg_inference_seconds"] is not None
    assert by_endpoint["wan/v2.2/text-to-video"]["requests"] == 1
    assert by_endpoint["wan/v2.2/text-to-video"]["completed"] == 1

    recent = usage["recent_jobs"]
    assert len(recent) == 3
    assert all(job["status"] == "COMPLETED" for job in recent)
    assert all(job["request_id"] for job in recent)
    assert all(job["duration_seconds"] is not None for job in recent)
    assert {job["endpoint_id"] for job in recent} == {
        "qwen/image-2.1/text-to-image",
        "wan/v2.2/text-to-video",
    }
    timestamps = [job["created_at"] for job in recent]
    assert timestamps == sorted(timestamps, reverse=True)


def test_admin_usage_survives_server_restart(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENFAL_SYNTHETIC_FALLBACK", "1")
    first_client = _make_client(tmp_path)
    resp = first_client.post(
        "/qwen/image-2.1/text-to-image",
        json={"prompt": "survive restart", "resolution": "768P"},
    )
    assert resp.status_code == 200, resp.text

    before = first_client.get("/v1/admin/usage").json()["usage"]
    assert before["total_requests"] == 1
    assert before["completed"] == 1

    second_client = _make_client(tmp_path)
    after = second_client.get("/v1/admin/usage").json()["usage"]
    assert after["total_requests"] == before["total_requests"] == 1
    assert after["completed"] == 1
    assert after["status_counts"]["COMPLETED"] == 1
    assert after["total_inference_seconds"] == before["total_inference_seconds"]
    assert after["avg_inference_seconds"] == before["avg_inference_seconds"]
    by_endpoint = {row["endpoint_id"]: row for row in after["jobs_by_endpoint"]}
    assert by_endpoint["qwen/image-2.1/text-to-image"]["requests"] == 1
    assert by_endpoint["qwen/image-2.1/text-to-image"]["completed"] == 1
    assert len(after["recent_jobs"]) == 1
    assert after["recent_jobs"][0]["request_id"] == before["recent_jobs"][0]["request_id"]
    assert after["recent_jobs"][0]["status"] == "COMPLETED"


def test_admin_usage_endpoint_requires_api_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENFAL_SYNTHETIC_FALLBACK", "1")
    key = "admin-secret-key"
    client = _make_client(tmp_path, api_key=key)

    assert client.get("/admin").status_code == 200
    assert client.get("/v1/admin/usage").status_code == 401
    assert client.get(
        "/v1/admin/usage", headers={"Authorization": "Key wrong"}
    ).status_code == 401
    assert client.get(
        "/v1/admin/usage", headers={"X-API-Key": "wrong"}
    ).status_code == 401

    ok = client.get("/v1/admin/usage", headers={"Authorization": f"Key {key}"})
    assert ok.status_code == 200
    body = ok.json()
    assert body["server"]["auth_enabled"] is True
    assert body["usage"]["total_requests"] == 0
    assert client.get(
        "/v1/admin/usage", headers={"X-API-Key": key}
    ).status_code == 200
