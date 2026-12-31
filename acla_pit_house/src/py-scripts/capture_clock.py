import ctypes
from ctypes import wintypes
import sys
import time


if sys.platform == 'win32':
    _kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    _query_counter = _kernel32.QueryPerformanceCounter
    _query_counter.argtypes = [ctypes.POINTER(ctypes.c_int64)]
    _query_counter.restype = wintypes.BOOL

    _query_frequency = _kernel32.QueryPerformanceFrequency
    _query_frequency.argtypes = [ctypes.POINTER(ctypes.c_int64)]
    _query_frequency.restype = wintypes.BOOL
    _frequency = ctypes.c_int64()
    if not _query_frequency(ctypes.byref(_frequency)):
        raise ctypes.WinError(ctypes.get_last_error())
else:
    _query_counter = None


def capture_time_us():
    """Return monotonic microseconds on the same QPC clock as Windows capture."""
    if _query_counter is None:
        return time.perf_counter_ns() // 1000
    counter = ctypes.c_int64()
    if not _query_counter(ctypes.byref(counter)):
        raise ctypes.WinError(ctypes.get_last_error())
    return counter.value * 1_000_000 // _frequency.value
