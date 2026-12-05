"""Trusted startup and semantic chance diagnostics over the sealed native backend."""
import ctypes as C
from .dependencies import NativeDependenciesPool

class NativeChancePool(NativeDependenciesPool):
    def __init__(self,build_path,width=2):
        super().__init__(build_path,width)
        if self.build.get('chance_extension')!='native-chance-lifecycle-v1':
            self.close();raise ValueError('Native lifecycle chance extension required')
        for name,args in {'pch_gen5':[C.POINTER(C.c_uint32),C.POINTER(C.c_uint32),C.c_size_t],
                          'pch_range':[C.c_uint32,C.c_uint32,C.c_uint32,C.POINTER(C.c_uint32)],
                          'pch_shuffle':[C.POINTER(C.c_uint32),C.POINTER(C.c_uint32),C.c_size_t]}.items():
            fn=getattr(self.lib,name);fn.argtypes=args;fn.restype=C.c_uint32
    def startup_chance_trusted(self,index):return self._trusted_json(index,13)
    def semantic_chance_trusted(self,index):return self._trusted_json(index,14)
