"""Assign an OS-suspended bootstrap before even interpreter startup may run."""
import ctypes as C
from ctypes import wintypes as W
import psutil
from .windows_job_v2 import WindowsJob as BaseJob


class WindowsJob(BaseJob):
    def resume_primary(self,process):
        # CREATE_SUSPENDED guarantees the primary thread has not run. Popen closes
        # its thread handle, so reopen the sole initial thread and verify its PID.
        threads=psutil.Process(process.pid).threads()
        if len(threads)!=1:raise RuntimeError('Suspended bootstrap must have one initial thread')
        self.api.OpenThread.argtypes=[W.DWORD,W.BOOL,W.DWORD];self.api.OpenThread.restype=W.HANDLE
        self.api.GetProcessIdOfThread.argtypes=[W.HANDLE];self.api.GetProcessIdOfThread.restype=W.DWORD
        self.api.ResumeThread.argtypes=[W.HANDLE];self.api.ResumeThread.restype=W.DWORD
        handle=self.api.OpenThread(0x0002|0x0800,False,threads[0].id)
        if not handle:raise C.WinError(C.get_last_error())
        try:
            if self.api.GetProcessIdOfThread(handle)!=process.pid:
                raise RuntimeError('Primary thread PID changed before resume')
            previous=self.api.ResumeThread(handle)
            if previous==0xffffffff:raise C.WinError(C.get_last_error())
            if previous!=1:raise RuntimeError('Unexpected primary thread suspend count')
        finally:self._ok(self.api.CloseHandle(handle))
