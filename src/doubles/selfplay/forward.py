"""Trusted forward-owner export, separate from learner observations."""
import ctypes as C
import json
from .payload import NativePayloadPool

class NativeForwardPool(NativePayloadPool):
    def __init__(self,build_path,width=2):
        super().__init__(build_path,width)
        if self.build.get('forward_extension')!='native-forward-v1':
            self.close();raise ValueError('Native forward extension required')

    def forward_trusted(self,index):
        self._index(index);n=C.c_size_t()
        self._error(self.lib.pfs_json(self.handle,index,9,None,0,C.byref(n)))
        out=(C.c_uint8*n.value)();self._error(self.lib.pfs_json(self.handle,index,9,out,len(out),C.byref(n)))
        return json.loads(bytes(out).decode('utf-8'))
