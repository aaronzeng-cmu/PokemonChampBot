"""Trusted constructor/primitive export, separate from learner observations."""
import ctypes as C
import json
from .transport import NativeTransportPool

class NativeConstructorPool(NativeTransportPool):
    def __init__(self,build_path,width=2):
        super().__init__(build_path,width)
        if self.build.get('constructor_extension')!='native-constructor-v1':
            self.close();raise ValueError('Native constructor extension required')

    def constructor_trusted(self,index):
        self._index(index);n=C.c_size_t()
        self._error(self.lib.pfs_json(self.handle,index,7,None,0,C.byref(n)))
        out=(C.c_uint8*n.value)();self._error(self.lib.pfs_json(self.handle,index,7,out,len(out),C.byref(n)))
        return json.loads(bytes(out).decode('utf-8'))
