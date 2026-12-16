"""
fal.ai-Compatible Asynchronous Queue & Log Stream Manager for openfal.

Supports both:
- Direct synchronous execution (`fal.run` / `POST /minimax/h3/text-to-video`)
- Queue lifecycle (`fal.subscribe` / `queue.submit` -> `status` -> `result` + SSE `/status/stream`)
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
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
    usage_recorded: bool = False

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
    def __init__(self, runner: OpenFalRunner, usage_path: Optional[Path] = None):
        self.runner = runner
        self._jobs: Dict[str, QueuedJob] = {}
        self._lock = threading.RLock()
        self._execution_lock = runner.execution_lock
        self._usage_path = Path(usage_path) if usage_path is not None else None
        self._persisted_usage = self._load_persisted_usage()

    @staticmethod
    def _empty_endpoint_bucket(endpoint_id: str) -> dict:
        return {
            "endpoint_id": endpoint_id,
            "requests": 0,
            "completed": 0,
            "failed": 0,
            "cancelled": 0,
            "timed_jobs": 0,
            "total_inference_seconds": 0.0,
        }

    @staticmethod
    def _empty_persisted_usage() -> dict:
        return {
            "version": 1,
            "total_finished": 0,
            "status_counts": {"COMPLETED": 0, "FAILED": 0, "CANCELLED": 0},
            "total_inference_seconds": 0.0,
            "timed_jobs": 0,
            "by_endpoint": {},
            "recent_jobs": [],
        }

    @staticmethod
    def _job_usage_entry(job: QueuedJob) -> dict:
        duration = None
        if job.started_at and job.completed_at:
            duration = round(max(0.0, job.completed_at - job.started_at), 3)
        return {
            "request_id": job.request_id,
            "endpoint_id": job.endpoint_id,
            "status": job.status,
            "prompt": str(job.payload.get("prompt", ""))[:140],
            "created_at": job.created_at,
            "started_at": job.started_at,
            "completed_at": job.completed_at,
            "duration_seconds": duration,
            "error": job.error,
        }

    def _load_persisted_usage(self) -> dict:
        state = self._empty_persisted_usage()
        if self._usage_path is None or not self._usage_path.exists():
            return state
        try:
            loaded = json.loads(self._usage_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return state
        if not isinstance(loaded, dict):
            return state
        try:
            state["total_finished"] = int(loaded.get("total_finished", 0) or 0)
            state["timed_jobs"] = int(loaded.get("timed_jobs", 0) or 0)
            state["total_inference_seconds"] = float(loaded.get("total_inference_seconds", 0.0) or 0.0)
            counts = loaded.get("status_counts") or {}
            for key in ("COMPLETED", "FAILED", "CANCELLED"):
                state["status_counts"][key] = int(counts.get(key, 0) or 0)
            by_endpoint = loaded.get("by_endpoint") or {}
            if isinstance(by_endpoint, dict):
                for endpoint_id, bucket in by_endpoint.items():
                    if not isinstance(bucket, dict):
                        continue
                    normalized = FalQueueManager._empty_endpoint_bucket(str(endpoint_id))
                    normalized["requests"] = int(bucket.get("requests", 0) or 0)
                    normalized["completed"] = int(bucket.get("completed", 0) or 0)
                    normalized["failed"] = int(bucket.get("failed", 0) or 0)
                    normalized["cancelled"] = int(bucket.get("cancelled", 0) or 0)
                    normalized["timed_jobs"] = int(bucket.get("timed_jobs", 0) or 0)
                    normalized["total_inference_seconds"] = float(bucket.get("total_inference_seconds", 0.0) or 0.0)
                    state["by_endpoint"][str(endpoint_id)] = normalized
            recent_jobs = loaded.get("recent_jobs") or []
            if isinstance(recent_jobs, list):
                state["recent_jobs"] = [job for job in recent_jobs if isinstance(job, dict)]
        except (TypeError, ValueError):
            return self._empty_persisted_usage()
        return state

    def _save_persisted_usage(self) -> None:
        if self._usage_path is None:
            return
        try:
            self._usage_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._usage_path.with_name(self._usage_path.name + ".tmp")
            tmp_path.write_text(
                json.dumps(self._persisted_usage, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            os.replace(tmp_path, self._usage_path)
        except OSError:
            pass

    def _record_terminal_job(self, job: QueuedJob) -> None:
        """Add a finished job to the persistent usage summary once."""
        with self._lock:
            if job.usage_recorded or job.status not in ("COMPLETED", "FAILED", "CANCELLED"):
                return
            state = self._persisted_usage
            status = job.status
            job.usage_recorded = True
            entry = self._job_usage_entry(job)
            duration = entry["duration_seconds"]
            state["total_finished"] += 1
            state["status_counts"][status] = state["status_counts"].get(status, 0) + 1
            bucket = state["by_endpoint"].setdefault(
                job.endpoint_id, self._empty_endpoint_bucket(job.endpoint_id)
            )
            bucket["requests"] += 1
            bucket[status.lower()] += 1
            if duration is not None:
                state["timed_jobs"] += 1
                state["total_inference_seconds"] = round(state["total_inference_seconds"] + duration, 3)
                bucket["timed_jobs"] += 1
                bucket["total_inference_seconds"] = round(bucket["total_inference_seconds"] + duration, 3)
            state["recent_jobs"].insert(0, entry)
            state["recent_jobs"] = sorted(
                state["recent_jobs"], key=lambda item: item.get("created_at") or 0.0, reverse=True
            )[:50]
            self._save_persisted_usage()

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
                self._record_terminal_job(job)
        except Exception as exc:
            with self._lock:
                if job.status == "CANCELLED":
                    return
                job.error = str(exc)
                job.status = "FAILED"
                job.completed_at = time.time()
                job.add_log(f"Generation failed: {exc}", level="ERROR")
                self._record_terminal_job(job)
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
                self._record_terminal_job(job)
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
        """Aggregate persisted and in-session usage for the admin panel."""
        with self._lock:
            active_jobs = [
                job for job in self._jobs.values()
                if job.status in ("IN_QUEUE", "IN_PROGRESS")
            ]
            persisted = self._persisted_usage
            status_counts = {
                "IN_QUEUE": 0,
                "IN_PROGRESS": 0,
                "COMPLETED": int(persisted["status_counts"].get("COMPLETED", 0)),
                "FAILED": int(persisted["status_counts"].get("FAILED", 0)),
                "CANCELLED": int(persisted["status_counts"].get("CANCELLED", 0)),
            }
            by_endpoint: Dict[str, dict] = {}
            for endpoint_id, bucket in persisted["by_endpoint"].items():
                row = self._empty_endpoint_bucket(endpoint_id)
                for key in ("requests", "completed", "failed", "cancelled", "timed_jobs"):
                    row[key] = int(bucket.get(key, 0))
                row["total_inference_seconds"] = round(float(bucket.get("total_inference_seconds", 0.0)), 3)
                row["in_progress"] = 0
                row["in_queue"] = 0
                row["avg_inference_seconds"] = None
                by_endpoint[endpoint_id] = row
            for job in active_jobs:
                status_counts[job.status] = status_counts.get(job.status, 0) + 1
                bucket = by_endpoint.setdefault(job.endpoint_id, {
                    **self._empty_endpoint_bucket(job.endpoint_id),
                    "in_progress": 0,
                    "in_queue": 0,
                    "avg_inference_seconds": None,
                })
                bucket["requests"] += 1
                if job.status == "IN_PROGRESS":
                    bucket["in_progress"] += 1
                elif job.status == "IN_QUEUE":
                    bucket["in_queue"] += 1

            for bucket in by_endpoint.values():
                timed_jobs_for_endpoint = bucket["timed_jobs"]
                bucket["avg_inference_seconds"] = round(
                    bucket["total_inference_seconds"] / timed_jobs_for_endpoint, 3
                ) if timed_jobs_for_endpoint else None

            recent_jobs: List[dict] = []
            seen_ids = set()
            candidates = [dict(entry) for entry in persisted["recent_jobs"]]
            candidates.extend(self._job_usage_entry(job) for job in self._jobs.values())
            for entry in sorted(candidates, key=lambda item: item.get("created_at") or 0.0, reverse=True):
                request_id = entry.get("request_id")
                if request_id in seen_ids:
                    continue
                seen_ids.add(request_id)
                recent_jobs.append(entry)
                if len(recent_jobs) >= recent_limit:
                    break

            finished = status_counts["COMPLETED"] + status_counts["FAILED"]
            total_inference_seconds = round(float(persisted["total_inference_seconds"]), 3)
            timed_jobs = int(persisted["timed_jobs"])
            return {
                "total_requests": int(persisted["total_finished"]) + len(active_jobs),
                "status_counts": status_counts,
                "completed": status_counts["COMPLETED"],
                "failed": status_counts["FAILED"],
                "cancelled": status_counts["CANCELLED"],
                "in_progress": status_counts["IN_PROGRESS"],
                "in_queue": status_counts["IN_QUEUE"],
                "success_rate_pct": round(
                    (status_counts["COMPLETED"] / finished) * 100.0, 1
                ) if finished else None,
                "total_inference_seconds": total_inference_seconds,
                "avg_inference_seconds": round(
                    total_inference_seconds / max(1, timed_jobs), 3
                ) if timed_jobs else None,
                "jobs_by_endpoint": sorted(
                    by_endpoint.values(), key=lambda item: item["requests"], reverse=True
                ),
                "recent_jobs": recent_jobs,
            }
