"""Read-only native raw requests, never a learner observation."""
import ctypes as C
import json
from .control import NativeControlPool

class NativeTransportPool(NativeControlPool):
    def __init__(self,build_path,width=2):
        super().__init__(build_path,width)
        if self.build.get('transport_extension')!='native-transport-v1':
            self.close();raise ValueError('Native transport extension required')

    def transport_trusted(self,index):
        self._index(index);n=C.c_size_t()
        self._error(self.lib.pfs_json(self.handle,index,6,None,0,C.byref(n)))
        out=(C.c_uint8*n.value)();self._error(self.lib.pfs_json(self.handle,index,6,out,len(out),C.byref(n)))
        return json.loads(bytes(out).decode('utf-8'))
