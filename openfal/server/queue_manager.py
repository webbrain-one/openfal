"""
fal.ai-Compatible Asynchronous Queue & Log Stream Manager for openfal.

Supports both:
- Direct synchronous execution (`fal.run` / `POST /minimax/h3/text-to-video`)
- Queue lifecycle (`fal.subscribe` / `queue.submit` -> `status` -> `result` + SSE `/status/stream`)
"""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from openfal.engine.runner import OpenFalRunner
from openfal.server.schemas import FalLogEntry


@dataclass
class QueuedJob:
    request_id: str
    endpoint_id: str
    payload: Dict[str, Any]
    base_url: str
    status: str = "IN_QUEUE"  # IN_QUEUE, IN_PROGRESS, COMPLETED, FAILED, CANCELLED
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    logs: List[FalLogEntry] = field(default_factory=list)
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    done_event: threading.Event = field(default_factory=threading.Event)

    def add_log(self, message: str, level: str = "INFO") -> None:
        ts = datetime.now(timezone.utc).isoformat()
        self.logs.append(FalLogEntry(message=message, level=level, timestamp=ts))

    def to_status_dict(self, include_logs: bool = True) -> dict:
        base = self.base_url.rstrip("/")
        ep = self.endpoint_id.strip("/")
        data: Dict[str, Any] = {
            "status": self.status,
            "request_id": self.request_id,
            "response_url": f"{base}/{ep}/requests/{self.request_id}",
            "status_url": f"{base}/{ep}/requests/{self.request_id}/status",
            "cancel_url": f"{base}/{ep}/requests/{self.request_id}/cancel",
        }
        if self.status == "IN_QUEUE":
            data["queue_position"] = 0
        if include_logs:
            data["logs"] = [log.model_dump() for log in self.logs]
        if self.started_at and self.completed_at:
            data["metrics"] = {"inference_time": round(self.completed_at - self.started_at, 3)}
        if self.error:
            data["error"] = self.error
        return data


class FalQueueManager:
    def __init__(self, runner: OpenFalRunner):
        self.runner = runner
        self._jobs: Dict[str, QueuedJob] = {}
        self._lock = threading.RLock()
        self._execution_lock = runner.execution_lock

    def submit_job(
        self,
        endpoint_id: str,
        payload: Dict[str, Any],
        base_url: str = "http://localhost:8000",
        run_async: bool = True,
    ) -> QueuedJob:
        req_id = str(uuid.uuid4())
        job = QueuedJob(
            request_id=req_id,
            endpoint_id=endpoint_id,
            payload=payload,
            base_url=base_url,
        )
        with self._lock:
            self._jobs[req_id] = job

        if run_async:
            worker = threading.Thread(target=self._execute_job, args=(job,), daemon=True)
            worker.start()
        else:
            self._execute_job(job)

        return job

    def _execute_job(self, job: QueuedJob) -> None:
        # Keep waiting requests IN_QUEUE and serialize every use of the shared models.
        with self._execution_lock:
            self._execute_exclusive(job)

    def _execute_exclusive(self, job: QueuedJob) -> None:
        # Cancellation uses _lock too. Checking and changing state must be one
        # transition, otherwise a cancellation can be overwritten by this worker.
        with self._lock:
            if job.status == "CANCELLED":
                job.done_event.set()
                return

            job.status = "IN_PROGRESS"
            job.started_at = time.time()
            job.add_log(f"Dispatching '{job.endpoint_id}' on openfal Strata-DiT engine")

        try:
            res = self.runner.execute(
                endpoint_id=job.endpoint_id,
                payload=job.payload,
                base_url=job.base_url,
                on_log=lambda msg: job.add_log(msg),
            )
            with self._lock:
                if job.status == "CANCELLED":
                    return
                job.result = res
                job.status = "COMPLETED"
                job.completed_at = time.time()
                job.add_log(f"Completed '{job.endpoint_id}' in {job.completed_at - job.started_at:.2f}s")
        except Exception as exc:
            with self._lock:
                if job.status == "CANCELLED":
                    return
                job.error = str(exc)
                job.status = "FAILED"
                job.completed_at = time.time()
                job.add_log(f"Generation failed: {exc}", level="ERROR")
        finally:
            job.done_event.set()

    def get_job(self, request_id: str) -> Optional[QueuedJob]:
        with self._lock:
            return self._jobs.get(request_id)

    def cancel_job(self, request_id: str) -> Optional[QueuedJob]:
        with self._lock:
            job = self._jobs.get(request_id)
            if job and job.status in ("IN_QUEUE", "IN_PROGRESS"):
                job.status = "CANCELLED"
                job.completed_at = time.time()
                job.add_log("Request cancelled by client", level="WARNING")
                job.done_event.set()
            return job

    def list_recent_jobs(self, limit: int = 20) -> List[dict]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)[:limit]
            return [
                {
                    **j.to_status_dict(include_logs=False),
                    "endpoint_id": j.endpoint_id,
                    "prompt": j.payload.get("prompt", ""),
                    "created_at": j.created_at,
                    "result": j.result,
                }
                for j in jobs
            ]

    def usage_stats(self, recent_limit: int = 25) -> dict:
        """Aggregate request counts, timings and per-endpoint usage for the admin panel."""
        with self._lock:
            jobs = list(self._jobs.values())
            recent = sorted(jobs, key=lambda j: j.created_at, reverse=True)[:recent_limit]
            status_counts = {
                "IN_QUEUE": 0,
                "IN_PROGRESS": 0,
                "COMPLETED": 0,
                "FAILED": 0,
                "CANCELLED": 0,
            }
            by_endpoint: Dict[str, dict] = {}
            total_inference_seconds = 0.0
            timed_jobs = 0
            for job in jobs:
                status_counts[job.status] = status_counts.get(job.status, 0) + 1
                bucket = by_endpoint.setdefault(
                    job.endpoint_id,
                    {
                        "endpoint_id": job.endpoint_id,
                        "requests": 0,
                        "completed": 0,
                        "failed": 0,
                        "cancelled": 0,
                        "in_progress": 0,
                        "in_queue": 0,
                        "total_inference_seconds": 0.0,
                        "avg_inference_seconds": None,
                    },
                )
                bucket["requests"] += 1
                if job.status == "COMPLETED":
                    bucket["completed"] += 1
                elif job.status == "FAILED":
                    bucket["failed"] += 1
                elif job.status == "CANCELLED":
                    bucket["cancelled"] += 1
                elif job.status == "IN_PROGRESS":
                    bucket["in_progress"] += 1
                elif job.status == "IN_QUEUE":
                    bucket["in_queue"] += 1
                if job.started_at and job.completed_at:
                    duration = max(0.0, job.completed_at - job.started_at)
                    total_inference_seconds += duration
                    timed_jobs += 1
                    bucket["total_inference_seconds"] = round(
                        bucket["total_inference_seconds"] + duration, 3
                    )
                    completed_count = bucket["completed"] + bucket["failed"] + bucket["cancelled"]
                    bucket["avg_inference_seconds"] = round(
                        bucket["total_inference_seconds"] / max(1, completed_count), 3
                    )

            finished = status_counts["COMPLETED"] + status_counts["FAILED"]
            recent_jobs = []
            for job in recent:
                duration = None
                if job.started_at and job.completed_at:
                    duration = round(max(0.0, job.completed_at - job.started_at), 3)
                recent_jobs.append({
                    "request_id": job.request_id,
                    "endpoint_id": job.endpoint_id,
                    "status": job.status,
                    "prompt": str(job.payload.get("prompt", ""))[:140],
                    "created_at": job.created_at,
                    "started_at": job.started_at,
                    "completed_at": job.completed_at,
                    "duration_seconds": duration,
                    "error": job.error,
                })

            return {
                "total_requests": len(jobs),
                "status_counts": status_counts,
                "completed": status_counts["COMPLETED"],
                "failed": status_counts["FAILED"],
                "cancelled": status_counts["CANCELLED"],
                "in_progress": status_counts["IN_PROGRESS"],
                "in_queue": status_counts["IN_QUEUE"],
                "success_rate_pct": round(
                    (status_counts["COMPLETED"] / finished) * 100.0, 1
                ) if finished else None,
                "total_inference_seconds": round(total_inference_seconds, 3),
                "avg_inference_seconds": round(
                    total_inference_seconds / max(1, timed_jobs), 3
                ) if timed_jobs else None,
                "jobs_by_endpoint": sorted(
                    by_endpoint.values(), key=lambda item: item["requests"], reverse=True
                ),
                "recent_jobs": recent_jobs,
            }
