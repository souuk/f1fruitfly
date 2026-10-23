"""Translate a requested CPU share into a bounded PyTorch training thread pool."""

import math
import os


def available_cpu_count() -> int:
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.GetProcessAffinityMask.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        )
        kernel.GetProcessAffinityMask.restype = wintypes.BOOL
        process_mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
        if kernel.GetProcessAffinityMask(
            kernel.GetCurrentProcess(), ctypes.byref(process_mask), ctypes.byref(system_mask)
        ):
            return max(1, process_mask.value.bit_count())
    return os.cpu_count() or 1


def training_thread_count(*, cpu_percent: float = 75, threads: int | None = None) -> int:
    available = available_cpu_count()
    if threads is not None:
        if type(threads) is not int or not 1 <= threads <= available:
            raise ValueError(f"Training threads must be an integer from 1 to {available}")
        return threads
    if not math.isfinite(cpu_percent) or not 0 < cpu_percent <= 100:
        raise ValueError("CPU percent must be greater than 0 and at most 100")
    return max(1, math.floor(available * cpu_percent / 100))
