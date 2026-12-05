"""Trusted complete pending queue export, separate from learner observations."""
import ctypes as C
import json
from .forward import NativeForwardPool

class NativeQueuePool(NativeForwardPool):
    def __init__(self,build_path,width=2):
        super().__init__(build_path,width)
        if self.build.get('queue_extension')!='native-queue-v1':
            self.close();raise ValueError('Native queue extension required')

    def queue_trusted(self,index):
        self._index(index);n=C.c_size_t()
        self._error(self.lib.pfs_json(self.handle,index,10,None,0,C.byref(n)))
        out=(C.c_uint8*n.value)();self._error(self.lib.pfs_json(self.handle,index,10,out,len(out),C.byref(n)))
        return json.loads(bytes(out).decode('utf-8'))
