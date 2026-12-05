"""Opt-in trusted continuous Gen5 diagnostics; training admission remains closed."""
import ctypes as C
from .chance import NativeChancePool
from scripts.check_selfplay_preview import reset as reset_legacy

class NativeGen5Pool(NativeChancePool):
    def __init__(self,build_path,width=2):
        super().__init__(build_path,width)
        if self.build.get('gen5_extension')!='native-continuous-gen5-v1':
            self.close();raise ValueError('Continuous Gen5 extension required')
        self.lib.pgn_enable.argtypes=[C.c_void_p,C.c_size_t];self.lib.pgn_enable.restype=C.c_uint32
    def enable_gen5_diagnostic(self,index):
        self._index(index);self._error(self.lib.pgn_enable(self.handle,index))
    def stream_trusted(self,index):return self._trusted_json(index,15)

def reset(pool,row):
    mode=row.get('chance_mode','legacy')
    if mode not in ('legacy','gen5') or mode=='gen5' and row.get('patches'):raise ValueError('Unpatched explicit Gen5 or legacy mode required')
    reset_legacy(pool,row)
    if mode=='gen5':pool.enable_gen5_diagnostic(0)
