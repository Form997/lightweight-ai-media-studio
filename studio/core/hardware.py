"""Hardware inspection, Win32 memory telemetry, and deterministic CPU guardrails."""

from __future__ import annotations

import ctypes
import gc
import os
import platform
import random
import sys
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MemorySnapshot:
    total_ram_mb: float
    avail_ram_mb: float
    memory_load_pct: float
    process_rss_mb: float
    process_peak_rss_mb: float
    process_private_mb: float


class _MEMORYSTATUSEX(ctypes.Structure):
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


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def _get_memory_snapshot_windows() -> MemorySnapshot:
    mib = 1024.0 * 1024.0
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
    kernel32.GlobalMemoryStatusEx.restype = ctypes.c_int
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p

    mem_status = _MEMORYSTATUSEX()
    mem_status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    if not kernel32.GlobalMemoryStatusEx(ctypes.byref(mem_status)):
        raise OSError(ctypes.get_last_error(), "GlobalMemoryStatusEx failed")

    counters = _PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS_EX)
    h_proc = kernel32.GetCurrentProcess()

    ok = False
    if hasattr(kernel32, "K32GetProcessMemoryInfo"):
        kernel32.K32GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX),
            ctypes.c_uint32,
        ]
        kernel32.K32GetProcessMemoryInfo.restype = ctypes.c_int
        ok = bool(kernel32.K32GetProcessMemoryInfo(h_proc, ctypes.byref(counters), counters.cb))
    if not ok:
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX),
            ctypes.c_uint32,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        ok = bool(psapi.GetProcessMemoryInfo(h_proc, ctypes.byref(counters), counters.cb))
    if not ok:
        raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo failed")

    return MemorySnapshot(
        total_ram_mb=round(mem_status.ullTotalPhys / mib, 2),
        avail_ram_mb=round(mem_status.ullAvailPhys / mib, 2),
        memory_load_pct=float(mem_status.dwMemoryLoad),
        process_rss_mb=round(counters.WorkingSetSize / mib, 2),
        process_peak_rss_mb=round(counters.PeakWorkingSetSize / mib, 2),
        process_private_mb=round(counters.PrivateUsage / mib, 2),
    )


def _get_memory_snapshot_posix() -> MemorySnapshot:
    import resource  # POSIX only

    mib = 1024.0 * 1024.0
    total_mb = 0.0
    avail_mb = 0.0
    if os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            info: dict[str, int] = {}
            for line in fh:
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    info[parts[0].rstrip(":")] = int(parts[1])
            total_mb = info.get("MemTotal", 0) / 1024.0
            avail_mb = info.get("MemAvailable", info.get("MemFree", 0)) / 1024.0
    usage = resource.getrusage(resource.RUSAGE_SELF)
    # ru_maxrss is KiB on Linux, bytes on macOS
    divisor = mib if sys.platform == "darwin" else 1024.0
    rss_mb = usage.ru_maxrss / divisor
    load_pct = ((total_mb - avail_mb) / total_mb * 100.0) if total_mb > 0 else 0.0
    return MemorySnapshot(
        total_ram_mb=round(total_mb, 2),
        avail_ram_mb=round(avail_mb, 2),
        memory_load_pct=round(load_pct, 2),
        process_rss_mb=round(rss_mb, 2),
        process_peak_rss_mb=round(rss_mb, 2),
        process_private_mb=round(rss_mb, 2),
    )


def get_memory_snapshot() -> MemorySnapshot:
    """Capture current system and process memory usage without heavy dependencies."""
    if sys.platform == "win32":
        return _get_memory_snapshot_windows()
    return _get_memory_snapshot_posix()


def get_cpu_info() -> dict[str, Any]:
    """Return CPU and PyTorch thread runtime information (lazy-imports torch)."""
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    import torch

    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count() or 1,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "num_threads": int(torch.get_num_threads()),
        "interop_threads": int(torch.get_num_interop_threads()),
    }


def configure_runtime(
    num_threads: int = 2,
    interop_threads: int = 1,
    seed: int | None = 42,
    deterministic: bool = True,
) -> dict[str, Any]:
    """Apply CPU thread caps and deterministic seeding safely and idempotently."""
    if num_threads < 1:
        raise ValueError("num_threads must be >= 1")
    if interop_threads < 1:
        raise ValueError("interop_threads must be >= 1")

    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ["MKL_NUM_THREADS"] = str(num_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(num_threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(num_threads)

    import torch

    torch.set_num_threads(num_threads)
    try:
        torch.set_num_interop_threads(interop_threads)
    except RuntimeError:
        # PyTorch raises RuntimeError if interop threads are set after parallel work started
        pass

    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)
        try:
            import numpy as np

            np.random.seed(seed)
        except ImportError:
            pass

    if deterministic and hasattr(torch, "use_deterministic_algorithms"):
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass

    snap = get_memory_snapshot()
    return {
        "num_threads": int(torch.get_num_threads()),
        "interop_threads": int(torch.get_num_interop_threads()),
        "omp_num_threads": os.environ["OMP_NUM_THREADS"],
        "mkl_num_threads": os.environ["MKL_NUM_THREADS"],
        "seed": seed,
        "deterministic": deterministic,
        "cuda_available": bool(torch.cuda.is_available()),
        "memory": snap,
    }


def check_memory_headroom(
    min_free_mb: float = 128.0,
    max_process_rss_mb: float = 1536.0,
) -> tuple[bool, MemorySnapshot, str]:
    """Verify host free memory and current process RSS remain within safe bounds."""
    snap = get_memory_snapshot()
    reasons: list[str] = []
    if snap.process_rss_mb > max_process_rss_mb:
        reasons.append(
            f"process RSS {snap.process_rss_mb:.2f} MB exceeds limit {max_process_rss_mb:.2f} MB"
        )
    if snap.avail_ram_mb < min_free_mb:
        reasons.append(
            f"available RAM {snap.avail_ram_mb:.2f} MB is below {min_free_mb:.2f} MB"
        )
    if reasons:
        return False, snap, "; ".join(reasons)
    return True, snap, "OK"


def release_memory() -> MemorySnapshot:
    """Trigger garbage collection and return updated memory snapshot."""
    gc.collect()
    return get_memory_snapshot()
