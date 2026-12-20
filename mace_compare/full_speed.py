"""Opt the current process out of Windows power throttling (EcoQoS). Without it, runs launched in the
background are parked on the efficiency cores (~0.5 core each on the i5-12600K), which inflates every
time column and makes exact solvers hit their time limit. No-op off Windows. No third-party imports:
also used by ocean_server.py under the OCEAN Python."""
import os


def full_speed():
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    st = State(1, 1, 0)  # current version, EXECUTION_SPEED, throttling off
    k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(st), ctypes.sizeof(st))  # 4 = ProcessPowerThrottling
