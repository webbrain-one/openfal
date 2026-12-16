"""Usage, system and GPU statistics for the admin panel.

GPU values come from a live source when one is available:
1. ``nvidia-smi`` for NVIDIA devices (utilization, VRAM, temperature, power).
2. PyTorch CUDA/MPS allocation counters.
3. ``xpu-smi`` or ``intel_gpu_top`` for Intel devices.
4. The configured hardware profile estimate as a clearly labelled fallback.
"""

from __future__ import annotations

import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from openfal.config import use_synthetic_fallback


_CPU_SAMPLE_LOCK = threading.Lock()
_CPU_SAMPLE_CACHE: Dict[str, Any] = {"at": 0.0, "value": None}
_CPU_SAMPLE_TTL_SECONDS = 1.0


def _round(value: Optional[float], digits: int = 2) -> Optional[float]:
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _to_float(text: Optional[str]) -> Optional[float]:
    try:
        return float(text) if text is not None else None
    except (TypeError, ValueError):
        return None


def _make_gpu_device(
    *,
    device_id: Optional[int],
    name: Optional[str],
    source: str,
    utilization_pct: Optional[float] = None,
    memory_used_gb: Optional[float] = None,
    memory_total_gb: Optional[float] = None,
    temperature_c: Optional[float] = None,
    power_draw_w: Optional[float] = None,
    power_limit_w: Optional[float] = None,
    torch_allocated_gb: Optional[float] = None,
    torch_reserved_gb: Optional[float] = None,
    resident_blocks_count: Optional[int] = None,
    assigned_blocks: Optional[list] = None,
) -> dict:
    used_pct = None
    if memory_used_gb is not None and memory_total_gb:
        used_pct = _round((memory_used_gb / memory_total_gb) * 100.0, 1)
    return {
        "device_id": device_id,
        "name": name,
        "source": source,
        "utilization_pct": _round(utilization_pct, 1),
        "memory_used_gb": _round(memory_used_gb, 2),
        "memory_total_gb": _round(memory_total_gb, 2),
        "memory_used_pct": used_pct,
        "temperature_c": _round(temperature_c, 1),
        "power_draw_w": _round(power_draw_w, 1),
        "power_limit_w": _round(power_limit_w, 1),
        "torch_allocated_gb": _round(torch_allocated_gb, 2),
        "torch_reserved_gb": _round(torch_reserved_gb, 2),
        "resident_blocks_count": resident_blocks_count,
        "assigned_blocks": assigned_blocks,
    }


def _nvidia_smi_devices() -> List[dict]:
    query = (
        "index,name,utilization.gpu,memory.used,memory.total,"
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
    for row in csv.reader(proc.stdout.splitlines()):
        if len(row) < 5:
            continue
        try:
            device_id = int(row[0].strip())
            memory_used_mb = max(0.0, float(row[3]))
            memory_total_mb = max(0.0, float(row[4]))
        except ValueError:
            continue
        row = [part.strip() for part in row]
        devices.append(_make_gpu_device(
            device_id=device_id,
            name=row[1],
            source="nvidia-smi",
            utilization_pct=_to_float(row[2]),
            memory_used_gb=memory_used_mb / 1024.0,
            memory_total_gb=memory_total_mb / 1024.0,
            temperature_c=_to_float(row[5]) if len(row) > 5 else None,
            power_draw_w=_to_float(row[6]) if len(row) > 6 else None,
            power_limit_w=_to_float(row[7]) if len(row) > 7 else None,
        ))
    return devices


def _import_torch():
    try:
        import torch
    except Exception:
        return None
    return torch


def _torch_cuda_devices(torch) -> List[dict]:
    try:
        if not torch.cuda.is_available():
            return []
    except Exception:
        return []

    devices: List[dict] = []
    try:
        count = torch.cuda.device_count()
    except Exception:
        return []
    for index in range(count):
        used_gb = total_gb = allocated = reserved = None
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(index)
            total_gb = total_bytes / (1024 ** 3)
            used_gb = max(0, total_bytes - free_bytes) / (1024 ** 3)
        except Exception:
            pass
        try:
            allocated = torch.cuda.memory_allocated(index) / (1024 ** 3)
            reserved = torch.cuda.memory_reserved(index) / (1024 ** 3)
        except Exception:
            pass
        try:
            name = torch.cuda.get_device_name(index)
        except Exception:
            name = f"CUDA {index}"
        devices.append(_make_gpu_device(
            device_id=index,
            name=name,
            source="torch.cuda",
            memory_used_gb=used_gb,
            memory_total_gb=total_gb,
            torch_allocated_gb=allocated,
            torch_reserved_gb=reserved,
        ))
    return devices


def _torch_mps_device(torch) -> Optional[dict]:
    try:
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            return None
    except Exception:
        return None

    def _gb(call) -> Optional[float]:
        try:
            return call() / (1024 ** 3)
        except Exception:
            return None

    return _make_gpu_device(
        device_id=0,
        name="Apple Metal (MPS)",
        source="torch.mps",
        memory_used_gb=_gb(torch.mps.driver_allocated_memory),
        memory_total_gb=_gb(torch.mps.recommended_max_memory),
        torch_allocated_gb=_gb(torch.mps.current_allocated_memory),
    )


def _first_number(mapping: dict, *keys: str) -> Optional[float]:
    for key in keys:
        value = mapping.get(key)
        if value is None or isinstance(value, bool):
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _run_json_command(args: List[str], timeout: float = 2.5) -> Any:
    if shutil.which(args[0]) is None:
        return None
    try:
        proc = subprocess.run(
            args, capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    try:
        return json.loads(proc.stdout)
    except ValueError:
        return None


def _intel_xpu_smi_devices() -> List[dict]:
    discovery = _run_json_command(["xpu-smi", "discovery", "-j"])
    if isinstance(discovery, dict):
        entries = discovery.get("device_list") or []
    elif isinstance(discovery, list):
        entries = discovery
    else:
        entries = []
    if not isinstance(entries, list):
        return []

    devices: List[dict] = []
    for fallback_id, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        device_type = str(entry.get("device_type") or "").upper()
        if device_type and device_type != "GPU":
            continue
        try:
            device_id = int(entry.get("device_id"))
        except (TypeError, ValueError):
            device_id = fallback_id
        name = entry.get("device_name") or entry.get("name") or f"Intel GPU {device_id}"

        stats = _run_json_command(["xpu-smi", "stats", "-d", str(device_id), "-j"])
        if isinstance(stats, list):
            stats = next((item for item in stats if isinstance(item, dict)), None)
        if not isinstance(stats, dict):
            continue

        memory_used_mib = _first_number(
            stats, "memory_used", "memory_used_mib", "gpu_memory_used"
        )
        memory_total_mib = _first_number(
            stats, "memory_total", "memory_total_mib", "gpu_memory_total"
        )
        devices.append(_make_gpu_device(
            device_id=device_id,
            name=name,
            source="xpu-smi",
            utilization_pct=_first_number(
                stats, "gpu_utilization", "gpu_utilization_pct", "utilization"
            ),
            memory_used_gb=memory_used_mib / 1024.0 if memory_used_mib is not None else None,
            memory_total_gb=memory_total_mib / 1024.0 if memory_total_mib is not None else None,
            temperature_c=_first_number(
                stats, "gpu_temperature", "gpu_core_temperature", "temperature"
            ),
            power_draw_w=_first_number(stats, "gpu_power", "power", "gpu_power_w"),
            power_limit_w=_first_number(stats, "gpu_power_limit", "power_limit"),
        ))
    return devices


def _parse_gpu_top_sample(text: str) -> Optional[dict]:
    decoder = json.JSONDecoder()
    index = 0
    sample = None
    while index < len(text):
        if text[index] in " \t\r\n,[]":
            index += 1
            continue
        try:
            obj, index = decoder.raw_decode(text, index)
        except ValueError:
            break
        if isinstance(obj, dict):
            sample = obj
    return sample


def _intel_gpu_top_devices() -> List[dict]:
    if shutil.which("intel_gpu_top") is None:
        return []
    stdout = ""
    try:
        proc = subprocess.run(
            ["intel_gpu_top", "-J", "-s", "500"],
            capture_output=True,
            text=True,
            timeout=2.5,
            check=False,
        )
        stdout = proc.stdout or ""
    except subprocess.TimeoutExpired as exc:
        if exc.stdout:
            stdout = (
                exc.stdout.decode("utf-8", "replace")
                if isinstance(exc.stdout, bytes)
                else exc.stdout
            )
    except (OSError, subprocess.SubprocessError):
        return []

    sample = _parse_gpu_top_sample(stdout)
    if not sample:
        return []

    busy_values: List[float] = []
    engines = sample.get("engines")
    if isinstance(engines, dict):
        for engine in engines.values():
            if isinstance(engine, dict):
                busy = _first_number(engine, "busy")
                if busy is not None:
                    busy_values.append(busy)
    utilization = max(busy_values) if busy_values else None

    power = None
    power_block = sample.get("power")
    if isinstance(power_block, dict):
        power = _first_number(power_block, "GPU")
        if power is not None and not (0.0 <= power <= 5000.0):
            power = None
    if utilization is None and power is None:
        return []

    return [_make_gpu_device(
        device_id=0,
        name="Intel GPU",
        source="intel_gpu_top",
        utilization_pct=utilization,
        power_draw_w=power,
    )]


def _profile_gpu_devices(engine_telemetry: dict) -> List[dict]:
    return [
        _make_gpu_device(
            device_id=gpu.get("device_id"),
            name=gpu.get("name"),
            source="profile_estimate",
            memory_used_gb=gpu.get("used_vram_gb"),
            memory_total_gb=gpu.get("total_vram_gb"),
            resident_blocks_count=gpu.get("resident_blocks_count"),
            assigned_blocks=gpu.get("assigned_blocks"),
        )
        for gpu in engine_telemetry.get("gpus") or []
    ]


def collect_gpu_stats(engine_telemetry: dict) -> dict:
    """Return live GPU stats when possible, otherwise the profile estimate."""
    devices = _nvidia_smi_devices()
    torch = _import_torch()
    cuda_devices = _torch_cuda_devices(torch) if torch is not None else []

    if devices:
        cuda_by_index = {device["device_id"]: device for device in cuda_devices}
        for device in devices:
            torch_device = cuda_by_index.get(device["device_id"])
            if torch_device:
                device["torch_allocated_gb"] = torch_device["torch_allocated_gb"]
                device["torch_reserved_gb"] = torch_device["torch_reserved_gb"]
        source = "nvidia-smi"
    elif cuda_devices:
        devices = cuda_devices
        source = "torch.cuda"
    else:
        mps = _torch_mps_device(torch) if torch is not None else None
        if mps is not None:
            devices = [mps]
            source = "torch.mps"
        else:
            devices = _intel_xpu_smi_devices()
            source = "xpu-smi"
            if not devices:
                devices = _intel_gpu_top_devices()
                source = "intel_gpu_top"
            if not devices:
                devices = _profile_gpu_devices(engine_telemetry)
                source = "profile_estimate"

    return {
        "source": source,
        "is_live": source != "profile_estimate",
        "devices": devices,
    }


def _memory_stats(source: str, total_bytes: float, available_bytes: float) -> Optional[dict]:
    if not total_bytes:
        return None
    used_bytes = max(0.0, total_bytes - available_bytes)
    return {
        "source": source,
        "total_gb": _round(total_bytes / (1024 ** 3), 2),
        "used_gb": _round(used_bytes / (1024 ** 3), 2),
        "available_gb": _round(available_bytes / (1024 ** 3), 2),
        "used_pct": _round((used_bytes / total_bytes) * 100.0, 1),
    }


def _system_memory() -> Optional[dict]:
    try:
        import psutil

        vm = psutil.virtual_memory()
        result = _memory_stats("psutil", vm.total, vm.available)
        if result:
            return result
    except Exception:
        pass

    try:
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            values: Dict[str, float] = {}
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                key, _, rest = line.partition(":")
                parts = rest.strip().split()
                if parts:
                    values[key] = float(parts[0]) * 1024.0
            if "MemTotal" in values and "MemAvailable" in values:
                result = _memory_stats("proc_meminfo", values["MemTotal"], values["MemAvailable"])
                if result:
                    return result
    except Exception:
        pass

    if sys.platform == "darwin":
        try:
            total_bytes = float(subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            ).stdout.strip())
            vm_stat = subprocess.run(
                ["vm_stat"], capture_output=True, text=True, timeout=1.5, check=False
            ).stdout
            page_size = 16384
            available_pages = 0
            for line in vm_stat.splitlines():
                if "page size of" in line:
                    try:
                        page_size = int(line.split("page size of")[1].split()[0])
                    except (IndexError, ValueError):
                        pass
                if line.startswith(("Pages free", "Pages inactive", "Pages speculative")):
                    try:
                        available_pages += int(line.split(":")[1].strip().rstrip("."))
                    except (IndexError, ValueError):
                        pass
            return _memory_stats("vm_stat", total_bytes, min(total_bytes, available_pages * page_size))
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
                if not entry.is_file():
                    continue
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


def _parse_top_cpu_pct(text: str) -> Optional[float]:
    """Parse macOS ``top`` output and return total busy CPU percent."""
    samples = [line for line in text.splitlines() if line.strip().startswith("CPU usage:")]
    if not samples:
        return None
    for part in samples[-1].split("CPU usage:", 1)[1].split(","):
        tokens = part.strip().split()
        if len(tokens) >= 2 and tokens[1].startswith("idle"):
            try:
                idle = float(tokens[0].rstrip("%"))
            except ValueError:
                return None
            return _round(max(0.0, min(100.0, 100.0 - idle)), 1)
    return None


def _sample_cpu_utilization() -> dict:
    """Return one fresh CPU utilization sample from the best available source."""
    try:
        import psutil

        per_core = psutil.cpu_percent(interval=0.1, percpu=True)
        if per_core:
            return {
                "utilization_pct": _round(sum(per_core) / len(per_core), 1),
                "per_core_pct": [_round(v, 1) for v in per_core],
                "source": "psutil",
                "sampled_over_seconds": 0.1,
            }
    except Exception:
        pass

    proc_stat = Path("/proc/stat")
    try:
        if proc_stat.exists():
            def _read_cpu_totals() -> Dict[str, tuple]:
                totals: Dict[str, tuple] = {}
                for line in proc_stat.read_text(encoding="utf-8").splitlines():
                    fields = line.split()
                    if not fields or not fields[0].startswith("cpu"):
                        continue
                    nums = [int(value) for value in fields[1:] if value.isdigit()]
                    if len(nums) < 4:
                        continue
                    idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
                    totals[fields[0]] = (sum(nums), idle)
                return totals

            first = _read_cpu_totals()
            time.sleep(0.1)
            second = _read_cpu_totals()
            total_pct: Optional[float] = None
            per_core: List[float] = []
            for key, (total2, idle2) in second.items():
                if key not in first:
                    continue
                total1, idle1 = first[key]
                delta_total = total2 - total1
                if delta_total <= 0:
                    continue
                busy_pct = max(0.0, min(100.0, 100.0 * (delta_total - (idle2 - idle1)) / delta_total))
                if key == "cpu":
                    total_pct = busy_pct
                else:
                    per_core.append(_round(busy_pct, 1))
            if total_pct is not None:
                return {
                    "utilization_pct": _round(total_pct, 1),
                    "per_core_pct": per_core or None,
                    "source": "proc_stat",
                    "sampled_over_seconds": 0.1,
                }
    except Exception:
        pass

    if sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["top", "-l", "2", "-n", "0", "-s", "1"],
                capture_output=True,
                text=True,
                timeout=4.0,
                check=False,
            )
            if proc.returncode == 0:
                pct = _parse_top_cpu_pct(proc.stdout)
                if pct is not None:
                    return {
                        "utilization_pct": pct,
                        "per_core_pct": None,
                        "source": "top",
                        "sampled_over_seconds": 1.0,
                    }
        except (OSError, subprocess.SubprocessError):
            pass

    return {
        "utilization_pct": None,
        "per_core_pct": None,
        "source": "unavailable",
        "sampled_over_seconds": None,
    }


def collect_cpu_utilization() -> dict:
    """Cached live CPU utilization so quick successive refreshes are cheap."""
    with _CPU_SAMPLE_LOCK:
        cached = _CPU_SAMPLE_CACHE["value"]
        if cached is not None and time.monotonic() - _CPU_SAMPLE_CACHE["at"] < _CPU_SAMPLE_TTL_SECONDS:
            return cached
        value = _sample_cpu_utilization()
        _CPU_SAMPLE_CACHE["at"] = time.monotonic()
        _CPU_SAMPLE_CACHE["value"] = value
        return value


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
        "cpu": collect_cpu_utilization(),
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
        )
    }
    engine_summary["text_encoder_cache"] = runner.text_cache.stats()
    engine_summary["telemetry_kind"] = "profile_estimate"

    return {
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
