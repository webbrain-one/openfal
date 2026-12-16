"""Usage, system and GPU statistics for the admin panel.

GPU values come from a live source when one is available:
1. ``nvidia-smi`` for NVIDIA devices (utilization, VRAM, temperature, power).
2. PyTorch CUDA/MPS allocation counters.
3. The configured hardware profile estimate as a clearly labelled fallback.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _round(value: Optional[float], digits: int = 2) -> Optional[float]:
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _nvidia_smi_devices() -> List[dict]:
    query = (
        "index,name,utilization.gpu,utilization.memory,memory.used,memory.total,"
        "temperature.gpu,power.draw,power.limit"
    )
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2.5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []

    devices: List[dict] = []
    for line in proc.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            index = int(parts[0])
            name = parts[1]
            memory_used_mb = float(parts[4])
            memory_total_mb = float(parts[5])
        except ValueError:
            continue

        def _num(text: str) -> Optional[float]:
            try:
                return float(text)
            except ValueError:
                return None

        memory_used_mb = max(0.0, memory_used_mb)
        memory_total_mb = max(0.0, memory_total_mb)
        devices.append({
            "device_id": index,
            "name": name,
            "source": "nvidia-smi",
            "utilization_pct": _num(parts[2]),
            "memory_utilization_pct": _num(parts[3]),
            "memory_used_mb": _round(memory_used_mb, 1),
            "memory_total_mb": _round(memory_total_mb, 1),
            "memory_used_gb": _round(memory_used_mb / 1024.0, 2),
            "memory_total_gb": _round(memory_total_mb / 1024.0, 2),
            "memory_used_pct": _round(
                (memory_used_mb / memory_total_mb) * 100.0, 1
            ) if memory_total_mb > 0 else None,
            "temperature_c": _num(parts[6]),
            "power_draw_w": _num(parts[7]),
            "power_limit_w": _num(parts[8]),
        })
    return devices


def _torch_gpu_info() -> dict:
    info: Dict[str, Any] = {
        "available": False,
        "cuda_available": False,
        "mps_available": False,
        "device_count": 0,
        "cuda_devices": [],
        "mps": None,
    }
    try:
        import torch
    except Exception:
        return info

    info["available"] = True
    info["torch_version"] = getattr(torch, "__version__", None)
    try:
        info["cuda_available"] = bool(torch.cuda.is_available())
    except Exception:
        info["cuda_available"] = False

    if info["cuda_available"]:
        try:
            count = torch.cuda.device_count()
            info["device_count"] = count
            for index in range(count):
                try:
                    free_bytes, total_bytes = torch.cuda.mem_get_info(index)
                    used_bytes = max(0, total_bytes - free_bytes)
                except Exception:
                    free_bytes = total_bytes = used_bytes = None
                try:
                    allocated = torch.cuda.memory_allocated(index)
                    reserved = torch.cuda.memory_reserved(index)
                except Exception:
                    allocated = reserved = None
                info["cuda_devices"].append({
                    "device_id": index,
                    "name": torch.cuda.get_device_name(index),
                    "memory_used_gb": _round(used_bytes / (1024 ** 3), 2) if used_bytes is not None else None,
                    "memory_total_gb": _round(total_bytes / (1024 ** 3), 2) if total_bytes is not None else None,
                    "memory_used_pct": _round(
                        (used_bytes / total_bytes) * 100.0, 1
                    ) if used_bytes is not None and total_bytes else None,
                    "torch_allocated_gb": _round(allocated / (1024 ** 3), 2) if allocated is not None else None,
                    "torch_reserved_gb": _round(reserved / (1024 ** 3), 2) if reserved is not None else None,
                })
        except Exception:
            pass

    try:
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            info["mps_available"] = True
            mps_info: Dict[str, Any] = {}
            try:
                mps_info["torch_allocated_gb"] = _round(
                    torch.mps.current_allocated_memory() / (1024 ** 3), 2
                )
            except Exception:
                pass
            try:
                mps_info["torch_driver_allocated_gb"] = _round(
                    torch.mps.driver_allocated_memory() / (1024 ** 3), 2
                )
            except Exception:
                pass
            try:
                mps_info["recommended_working_set_gb"] = _round(
                    torch.mps.recommended_max_memory() / (1024 ** 3), 2
                )
            except Exception:
                pass
            info["mps"] = mps_info
    except Exception:
        pass
    return info


def collect_gpu_stats(engine_telemetry: dict) -> dict:
    """Return live GPU stats when possible, otherwise the profile estimate."""
    torch_info = _torch_gpu_info()
    devices = _nvidia_smi_devices()

    cuda_by_index = {
        item["device_id"]: item for item in torch_info.get("cuda_devices", [])
    }
    if devices:
        for device in devices:
            torch_device = cuda_by_index.get(device["device_id"])
            if torch_device:
                device["torch_allocated_gb"] = torch_device.get("torch_allocated_gb")
                device["torch_reserved_gb"] = torch_device.get("torch_reserved_gb")
        source = "nvidia-smi"
    elif cuda_by_index:
        devices = [
            {
                "device_id": item["device_id"],
                "name": item["name"],
                "source": "torch.cuda",
                "utilization_pct": None,
                "memory_utilization_pct": None,
                "memory_used_mb": _round((item["memory_used_gb"] or 0) * 1024.0, 1),
                "memory_total_mb": _round((item["memory_total_gb"] or 0) * 1024.0, 1),
                "memory_used_gb": item["memory_used_gb"],
                "memory_total_gb": item["memory_total_gb"],
                "memory_used_pct": item["memory_used_pct"],
                "temperature_c": None,
                "power_draw_w": None,
                "power_limit_w": None,
                "torch_allocated_gb": item.get("torch_allocated_gb"),
                "torch_reserved_gb": item.get("torch_reserved_gb"),
            }
            for item in torch_info["cuda_devices"]
        ]
        source = "torch.cuda"
    elif torch_info.get("mps_available") and torch_info.get("mps"):
        mps = torch_info["mps"]
        total_gb = mps.get("recommended_working_set_gb")
        used_gb = mps.get("torch_driver_allocated_gb")
        devices = [{
            "device_id": 0,
            "name": "Apple Metal (MPS)",
            "source": "torch.mps",
            "utilization_pct": None,
            "memory_utilization_pct": None,
            "memory_used_mb": _round((used_gb or 0) * 1024.0, 1),
            "memory_total_mb": _round((total_gb or 0) * 1024.0, 1),
            "memory_used_gb": used_gb,
            "memory_total_gb": total_gb,
            "memory_used_pct": _round(
                (used_gb / total_gb) * 100.0, 1
            ) if used_gb is not None and total_gb else None,
            "temperature_c": None,
            "power_draw_w": None,
            "power_limit_w": None,
            "torch_allocated_gb": mps.get("torch_allocated_gb"),
        }]
        source = "torch.mps"
    else:
        profile_gpus = engine_telemetry.get("gpus") or []
        devices = [
            {
                "device_id": gpu.get("device_id"),
                "name": gpu.get("name"),
                "source": "profile_estimate",
                "utilization_pct": None,
                "memory_utilization_pct": None,
                "memory_used_mb": _round((gpu.get("used_vram_gb") or 0) * 1024.0, 1),
                "memory_total_mb": _round((gpu.get("total_vram_gb") or 0) * 1024.0, 1),
                "memory_used_gb": gpu.get("used_vram_gb"),
                "memory_total_gb": gpu.get("total_vram_gb"),
                "memory_used_pct": _round(
                    ((gpu.get("used_vram_gb") or 0) / gpu.get("total_vram_gb")) * 100.0, 1
                ) if gpu.get("total_vram_gb") else None,
                "temperature_c": None,
                "power_draw_w": None,
                "power_limit_w": None,
                "resident_blocks_count": gpu.get("resident_blocks_count"),
                "assigned_blocks": gpu.get("assigned_blocks"),
            }
            for gpu in profile_gpus
        ]
        source = "profile_estimate"

    return {
        "source": source,
        "is_live": source != "profile_estimate",
        "devices": devices,
        "torch": torch_info,
    }


def _system_memory() -> Optional[dict]:
    try:
        import psutil

        vm = psutil.virtual_memory()
        return {
            "source": "psutil",
            "total_gb": _round(vm.total / (1024 ** 3), 2),
            "used_gb": _round((vm.total - vm.available) / (1024 ** 3), 2),
            "available_gb": _round(vm.available / (1024 ** 3), 2),
            "used_pct": _round(vm.percent, 1),
        }
    except Exception:
        pass

    try:
        if Path("/proc/meminfo").exists():
            values: Dict[str, float] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                key, _, rest = line.partition(":")
                parts = rest.strip().split()
                if parts:
                    values[key] = float(parts[0]) * 1024.0
            total = values.get("MemTotal")
            available = values.get("MemAvailable")
            if total and available is not None:
                used = total - available
                return {
                    "source": "proc_meminfo",
                    "total_gb": _round(total / (1024 ** 3), 2),
                    "used_gb": _round(used / (1024 ** 3), 2),
                    "available_gb": _round(available / (1024 ** 3), 2),
                    "used_pct": _round((used / total) * 100.0, 1),
                }
    except Exception:
        pass

    try:
        if sys.platform == "darwin":
            total_bytes = int(
                subprocess.run(
                    ["sysctl", "-n", "hw.memsize"],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    check=False,
                ).stdout.strip()
            )
            vm_stat = subprocess.run(
                ["vm_stat"], capture_output=True, text=True, timeout=1.5, check=False
            ).stdout
            page_size = 16384
            free_pages = 0
            for line in vm_stat.splitlines():
                if "page size of" in line:
                    try:
                        page_size = int(line.split("page size of")[1].split()[0])
                    except (IndexError, ValueError):
                        pass
                if line.startswith(("Pages free", "Pages inactive", "Pages speculative")):
                    try:
                        free_pages += int(line.split(":")[1].strip().rstrip("."))
                    except (IndexError, ValueError):
                        pass
            available = min(total_bytes, free_pages * page_size)
            used = max(0, total_bytes - available)
            return {
                "source": "vm_stat",
                "total_gb": _round(total_bytes / (1024 ** 3), 2),
                "used_gb": _round(used / (1024 ** 3), 2),
                "available_gb": _round(available / (1024 ** 3), 2),
                "used_pct": _round((used / total_bytes) * 100.0, 1) if total_bytes else None,
            }
    except Exception:
        pass
    return None


def _disk_stats(path: Path) -> dict:
    try:
        usage = shutil.disk_usage(path)
        return {
            "path": str(path),
            "total_gb": _round(usage.total / (1024 ** 3), 2),
            "used_gb": _round(usage.used / (1024 ** 3), 2),
            "free_gb": _round(usage.free / (1024 ** 3), 2),
            "used_pct": _round((usage.used / usage.total) * 100.0, 1) if usage.total else None,
        }
    except OSError:
        return {"path": str(path), "total_gb": None, "used_gb": None, "free_gb": None, "used_pct": None}


def _directory_stats(path: Path) -> dict:
    files = 0
    total_bytes = 0
    uploads = 0
    try:
        if path.exists():
            for entry in path.iterdir():
                if entry.is_file():
                    files += 1
                    try:
                        total_bytes += entry.stat().st_size
                    except OSError:
                        pass
                    if entry.name.startswith("upload_"):
                        uploads += 1
    except OSError:
        pass
    return {
        "path": str(path),
        "files": files,
        "total_mb": _round(total_bytes / (1024 ** 2), 2),
        "uploads": uploads,
    }


def collect_system_stats(config) -> dict:
    load_avg = None
    try:
        if hasattr(os, "getloadavg"):
            load_avg = [round(v, 2) for v in os.getloadavg()]
    except OSError:
        load_avg = None

    weights_dir = Path(getattr(config, "weights_dir", "."))
    output_dir = Path(getattr(config, "output_dir", "."))
    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "load_average": load_avg,
        "memory": _system_memory(),
        "disk_weights": _disk_stats(weights_dir),
        "disk_outputs": _disk_stats(output_dir),
        "outputs_dir": _directory_stats(output_dir),
    }


def collect_admin_usage(
    *,
    config,
    runner,
    queue_mgr,
    started_at: float,
    version: str = "0.1.0",
) -> dict:
    from openfal.config import use_synthetic_fallback

    telemetry = runner.memory.get_telemetry()
    engine_summary = {
        key: telemetry.get(key)
        for key in (
            "engine",
            "compute_backend",
            "active_partition",
            "active_stage",
            "sleeping",
            "current_step",
            "total_steps",
            "profile",
            "tiers",
            "gpus",
            "text_encoder_cache",
        )
    }
    engine_summary["text_encoder_cache"] = runner.text_cache.stats()
    engine_summary["telemetry_kind"] = "profile_estimate"

    return {
        "generated_at": time.time(),
        "generated_at_iso": datetime.now(timezone.utc).isoformat(),
        "server": {
            "version": version,
            "started_at": started_at,
            "uptime_seconds": round(max(0.0, time.time() - started_at), 1),
            "profile_id": getattr(config, "profile_id", None),
            "image_backend": getattr(config, "image_backend", None),
            "auth_enabled": bool(getattr(config, "api_key", None)),
            "synthetic_mode": use_synthetic_fallback(),
            "sleeping": bool(getattr(runner.memory, "sleeping", False)),
            "active_partition": getattr(runner.memory, "active_partition", None),
            "active_stage": getattr(runner.memory, "active_stage", None),
        },
        "usage": queue_mgr.usage_stats(),
        "gpu": collect_gpu_stats(engine_summary),
        "engine": engine_summary,
        "system": collect_system_stats(config),
    }
