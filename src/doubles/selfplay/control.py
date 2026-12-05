"""Trusted native switch/request control checks, separate from learner views."""
from __future__ import annotations
import ctypes as C
import json
from .retention import NativeRetentionPool

class NativeControlPool(NativeRetentionPool):
    def __init__(self,build_path,width=2):
        super().__init__(build_path,width)
        if self.build.get('diagnostic_extension')!='native-control-v1':
            self.close();raise ValueError('Native control extension required')

    def control_trusted(self,index):
        self._index(index);n=C.c_size_t()
        self._error(self.lib.pfs_json(self.handle,index,5,None,0,C.byref(n)))
        out=(C.c_uint8*n.value)();self._error(self.lib.pfs_json(self.handle,index,5,out,len(out),C.byref(n)))
        return json.loads(bytes(out).decode('utf-8'))
