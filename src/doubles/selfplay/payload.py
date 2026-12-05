"""Trusted supported payloads; never learner or policy input."""
import ctypes as C
import json
from .constructor import NativeConstructorPool

class NativePayloadPool(NativeConstructorPool):
    def __init__(self,build_path,width=2):
        super().__init__(build_path,width)
        if self.build.get('payload_extension')!='native-payload-v1':
            self.close();raise ValueError('Native payload extension required')

    def payload_trusted(self,index):
        self._index(index);n=C.c_size_t()
        self._error(self.lib.pfs_json(self.handle,index,8,None,0,C.byref(n)))
        out=(C.c_uint8*n.value)();self._error(self.lib.pfs_json(self.handle,index,8,out,len(out),C.byref(n)))
        return json.loads(bytes(out).decode('utf-8'))
