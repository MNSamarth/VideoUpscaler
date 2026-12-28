"""Hardware inspection, balanced resource budgeting, and render telemetry heartbeat."""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import torch

TELEMETRY_PATH = Path(__file__).resolve().parent.parent / ".render_telemetry.json"


@dataclass(frozen=True)
class HardwareProfile:
    """Detected host hardware capacities and balanced pipeline settings."""

    cpu_threads: int
    opencv_threads: int
    ram_total_gb: float
    ram_free_gb: float
    gpu_name: str | None
    vram_total_mb: int
    compute_capability: str | None
    nvenc_available: bool
    recommended_tile_fp16: int
    recommended_tile_fp32: int


def _memory_gb() -> tuple[float, float]:
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32),
                ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            gib = float(1024 ** 3)
            return round(status.ullTotalPhys / gib, 2), round(status.ullAvailPhys / gib, 2)
    try:
        info: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, _, rest = line.partition(":")
            parts = rest.strip().split()
            if parts:
                info[key] = int(parts[0])
        gib = float(1024 ** 2)
        total = round(info.get("MemTotal", 0) / gib, 2)
        avail = round(info.get("MemAvailable", info.get("MemFree", 0)) / gib, 2)
        return total, avail
    except OSError:
        return 0.0, 0.0


@lru_cache(maxsize=1)
def has_nvenc(ffmpeg_bin: str = "ffmpeg") -> bool:
    """Return True if FFmpeg exposes NVIDIA's hardware H.264 NVENC encoder."""
    if not shutil.which(ffmpeg_bin):
        return False
    try:
        result = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return "h264_nvenc" in result.stdout
    except (OSError, subprocess.SubprocessError):
        return False


def detect_hardware_profile() -> HardwareProfile:
    """Inspect CPU, RAM, CUDA GPU, and NVENC to pick balanced runtime limits."""
    cpu_threads = os.cpu_count() or 4
    # Cap OpenCV thread pool to half of logical CPUs (max 8) so FFmpeg decode/encode
    # threads are not starved by OpenCV resize/bilateral workers.
    opencv_threads = min(8, max(2, cpu_threads // 2))
    ram_total_gb, ram_free_gb = _memory_gb()

    gpu_name = None
    vram_total_mb = 0
    compute_capability = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        vram_total_mb = int(props.total_memory // (1024 ** 2))
        compute_capability = f"{props.major}.{props.minor}"

    nvenc = bool(gpu_name and has_nvenc())
    if vram_total_mb >= 10_000:
        tile_fp16, tile_fp32 = 512, 384
    elif vram_total_mb >= 5_500:
        tile_fp16, tile_fp32 = 384, 256
    else:
        tile_fp16, tile_fp32 = 256, 192

    return HardwareProfile(
        cpu_threads=cpu_threads,
        opencv_threads=opencv_threads,
        ram_total_gb=ram_total_gb,
        ram_free_gb=ram_free_gb,
        gpu_name=gpu_name,
        vram_total_mb=vram_total_mb,
        compute_capability=compute_capability,
        nvenc_available=nvenc,
        recommended_tile_fp16=tile_fp16,
        recommended_tile_fp32=tile_fp32,
    )


def apply_balanced_runtime() -> HardwareProfile:
    """Apply balanced CPU/OpenCV/CUDA runtime settings for this host."""
    profile = detect_hardware_profile()
    cv2.setNumThreads(profile.opencv_threads)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    return profile


def write_render_telemetry(payload: dict, path: Path = TELEMETRY_PATH) -> None:
    """Atomically publish render progress so the player overlay can track CLI renders."""
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass
