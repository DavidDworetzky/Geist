"""Start a Windows process tree inside a kill-on-close Job Object."""

from __future__ import annotations

import ctypes
import subprocess  # nosec B404 - parent selects and approves the backend
import sys
from collections.abc import Callable
from ctypes import wintypes
from typing import Any


class _ThreadEntry(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD),
        ("usage", wintypes.DWORD),
        ("thread_id", wintypes.DWORD),
        ("owner_id", wintypes.DWORD),
        ("base_priority", wintypes.LONG),
        ("delta_priority", wintypes.LONG),
        ("flags", wintypes.DWORD),
    ]


def _release_child(kernel: Any, pid: int) -> None:
    """Popen closes the primary thread handle. Reopen only our suspended child's thread."""
    if sys.platform != "win32":
        raise OSError("Windows job control is unavailable")
    handle, dword = wintypes.HANDLE, wintypes.DWORD
    kernel.CreateToolhelp32Snapshot.argtypes = [dword, dword]
    kernel.CreateToolhelp32Snapshot.restype = handle
    kernel.Thread32First.argtypes = [handle, ctypes.POINTER(_ThreadEntry)]
    kernel.Thread32Next.argtypes = [handle, ctypes.POINTER(_ThreadEntry)]
    kernel.OpenThread.argtypes = [dword, wintypes.BOOL, dword]
    kernel.OpenThread.restype = handle
    kernel.GetProcessIdOfThread.argtypes = [handle]
    kernel.GetProcessIdOfThread.restype = dword
    kernel.ResumeThread.argtypes = [handle]
    snapshot = kernel.CreateToolhelp32Snapshot(4, 0)  # TH32CS_SNAPTHREAD
    if snapshot == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        entry = _ThreadEntry()
        entry.size = ctypes.sizeof(entry)
        found = kernel.Thread32First(snapshot, ctypes.byref(entry))
        while found:
            if entry.owner_id == pid:
                access = 0x0002 | 0x0800  # THREAD_SUSPEND_RESUME | THREAD_QUERY_LIMITED_INFORMATION
                thread = kernel.OpenThread(access, False, entry.thread_id)
                if not thread:
                    raise ctypes.WinError(ctypes.get_last_error())
                try:
                    if (
                        kernel.GetProcessIdOfThread(thread) == pid
                        and kernel.ResumeThread(thread) == 1
                    ):
                        return
                finally:
                    kernel.CloseHandle(thread)
                break
            found = kernel.Thread32Next(snapshot, ctypes.byref(entry))
    finally:
        kernel.CloseHandle(snapshot)
    raise OSError("Failed to release the owned job")


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimits),
        ("IoInfo", ctypes.c_uint64 * 6),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def spawn_in_job(
    argv: list[str], cwd: str | None, env: dict[str, str]
) -> tuple[subprocess.Popen[bytes], Callable[[], bool]]:
    if sys.platform != "win32":
        raise OSError("Windows job control is unavailable")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    handle, dword = wintypes.HANDLE, wintypes.DWORD
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = handle
    kernel.SetInformationJobObject.argtypes = [handle, ctypes.c_int, ctypes.c_void_p, dword]
    kernel.AssignProcessToJobObject.argtypes = [handle, handle]
    kernel.OpenProcess.argtypes = [dword, wintypes.BOOL, dword]
    kernel.OpenProcess.restype = handle
    kernel.TerminateJobObject.argtypes = [handle, wintypes.UINT]
    kernel.CloseHandle.argtypes = [handle]
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    child = None
    try:
        limits = _ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            raise ctypes.WinError(ctypes.get_last_error())
        if argv[1:4] == ["/d", "/s", "/c"]:
            command = subprocess.list2cmdline(argv[:4]) + ' "' + argv[4] + '"'
        else:
            command = subprocess.list2cmdline(argv)
        # Never run user code outside the job, even during startup. A frozen
        # Geist executable cannot act as a Python subprocess bootstrap.
        child = subprocess.Popen(  # nosec B603 - explicitly approved terminal command
            command,
            creationflags=subprocess.CREATE_NO_WINDOW | 0x0004,  # CREATE_SUSPENDED
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        access = 0x0100 | 0x0001  # PROCESS_SET_QUOTA | PROCESS_TERMINATE
        process = kernel.OpenProcess(access, False, child.pid)
        if not process:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if not kernel.AssignProcessToJobObject(job, process):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            kernel.CloseHandle(process)
        _release_child(kernel, child.pid)
    except BaseException:
        kernel.CloseHandle(job)
        if child:
            child.kill()
            child.wait(timeout=2)
        raise

    def stop() -> bool:
        terminated = kernel.TerminateJobObject(job, 1)
        closed = kernel.CloseHandle(job)
        return bool(terminated and closed)

    return child, stop
