"""Trusted selected Dex/rule and exact raw-protocol diagnostics."""
import ctypes as C
import json
from .queue import NativeQueuePool

class NativeDependenciesPool(NativeQueuePool):
    def __init__(self,build_path,width=2):
        super().__init__(build_path,width)
        if self.build.get('dependencies_extension')!='native-dependencies-logging-v1':
            self.close();raise ValueError('Native dependency/logging extension required')

    def _trusted_json(self,index,kind):
        self._index(index);n=C.c_size_t()
        self._error(self.lib.pfs_json(self.handle,index,kind,None,0,C.byref(n)))
        out=(C.c_uint8*n.value)();self._error(self.lib.pfs_json(self.handle,index,kind,out,len(out),C.byref(n)))
        return json.loads(bytes(out).decode('utf-8'))

    def dependencies_trusted(self,index):
        return self._trusted_json(index,11)

    def logging_trusted(self,index):
        return self._trusted_json(index,12)
