"""Versioned Windows job containment. No breakaway; never targets a reused PID.

The bootstrap waits for the parent to assign this job before launching work.
Job CPU includes exited members. Peak commit bytes are not mislabeled as RSS.
See Microsoft Learn job-objects and JOBOBJECT_BASIC_ACCOUNTING_INFORMATION.
"""
import ctypes as C
from ctypes import wintypes as W
import os


class BasicLimit(C.Structure):
    _fields_ = [('process_time', C.c_int64), ('job_time', C.c_int64), ('flags', W.DWORD),
        ('min_ws', C.c_size_t), ('max_ws', C.c_size_t), ('active_limit', W.DWORD),
        ('affinity', C.c_size_t), ('priority', W.DWORD), ('scheduling', W.DWORD)]


class IoCounters(C.Structure):
    _fields_ = [(n, C.c_uint64) for n in ('read_ops','write_ops','other_ops','read_bytes','write_bytes','other_bytes')]


class ExtendedLimit(C.Structure):
    _fields_ = [('basic', BasicLimit), ('io', IoCounters), ('process_memory', C.c_size_t),
        ('job_memory', C.c_size_t), ('peak_process_memory', C.c_size_t), ('peak_job_memory', C.c_size_t)]


class Accounting(C.Structure):
    _fields_ = [(n, C.c_int64) for n in ('user','kernel','period_user','period_kernel')] + [
        (n, W.DWORD) for n in ('faults','total_processes','active_processes','terminated_processes')]


class WindowsJob:
    def __init__(self):
        if os.name != 'nt':
            raise RuntimeError('Windows-only owned host')
        self.api = C.WinDLL('kernel32', use_last_error=True)
        signatures = {
            'CreateJobObjectW': ([C.c_void_p, W.LPCWSTR], W.HANDLE),
            'SetInformationJobObject': ([W.HANDLE, C.c_int, C.c_void_p, W.DWORD], W.BOOL),
            'QueryInformationJobObject': ([W.HANDLE, C.c_int, C.c_void_p, W.DWORD, C.c_void_p], W.BOOL),
            'AssignProcessToJobObject': ([W.HANDLE, W.HANDLE], W.BOOL),
            'TerminateJobObject': ([W.HANDLE, W.UINT], W.BOOL),
            'CloseHandle': ([W.HANDLE], W.BOOL)}
        for name,(args,result) in signatures.items():
            fn=getattr(self.api,name); fn.argtypes=args; fn.restype=result
        self.handle=self.api.CreateJobObjectW(None,None)
        if not self.handle: raise C.WinError(C.get_last_error())
        try:
            limits=ExtendedLimit(); limits.basic.flags=0x2000  # KILL_ON_JOB_CLOSE; no breakaway flags
            self._ok(self.api.SetInformationJobObject(self.handle,9,C.byref(limits),C.sizeof(limits)))
        except BaseException:
            self.close(); raise

    @staticmethod
    def _ok(value):
        if not value: raise C.WinError(C.get_last_error())

    def assign(self, process):
        self._ok(self.api.AssignProcessToJobObject(self.handle,int(process._handle)))

    def query(self, kind, value):
        self._ok(self.api.QueryInformationJobObject(self.handle,kind,C.byref(value),C.sizeof(value),None))
        return value

    def pids(self):
        size=64
        while size <= 65536:
            class Ids(C.Structure):
                _fields_=[('assigned',W.DWORD),('count',W.DWORD),('ids',C.c_size_t*size)]
            row=Ids()
            ok=self.api.QueryInformationJobObject(self.handle,3,C.byref(row),C.sizeof(row),None)
            if ok and row.count == row.assigned:
                return [int(x) for x in row.ids[:row.count]]
            error=C.get_last_error()
            if not ok and error != 234: raise C.WinError(error)
            size=max(size*2,int(row.assigned))
        raise RuntimeError('Job process list exceeds explicit bound')

    def accounting(self):
        row=self.query(1,Accounting()); mem=self.query(9,ExtendedLimit())
        return {'cpu_seconds':(row.user+row.kernel)/10**7,'total_processes':row.total_processes,
            'active_processes':row.active_processes,'peak_commit_bytes':mem.peak_job_memory}

    def terminate(self):
        self._ok(self.api.TerminateJobObject(self.handle,1))

    def close(self):
        if self.handle:
            self._ok(self.api.CloseHandle(self.handle)); self.handle=None
