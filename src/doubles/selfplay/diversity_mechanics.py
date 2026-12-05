"""Three-team actual-mechanic diagnostics; no training capability is issued."""
import ctypes as C
import json
from .diversity_connected import NativeDiversityConnectedPool


class NativeDiversityMechanicsPool(NativeDiversityConnectedPool):
    def __init__(self, build_path, width=2):
        super().__init__(build_path, width)
        if self.build.get('diversity_mechanics_extension') != 'three-team-actual-mechanic-audit-v1':
            self.close()
            raise ValueError('Separate actual-mechanic audit build required')
        self.lib.pdm_enable.argtypes = [C.c_void_p, C.c_size_t]
        self.lib.pdm_enable.restype = C.c_uint32
        self.lib.pdm_json.argtypes = [C.c_void_p, C.c_size_t, C.POINTER(C.c_uint8), C.c_size_t, C.POINTER(C.c_size_t)]
        self.lib.pdm_json.restype = C.c_uint32

    def enable_mechanic_audit(self, index):
        self._index(index)
        self._error(self.lib.pdm_enable(self.handle, index))

    def mechanic_events_trusted(self, index):
        self._index(index)
        n = C.c_size_t()
        self._error(self.lib.pdm_json(self.handle, index, None, 0, C.byref(n)))
        out = (C.c_uint8 * n.value)()
        self._error(self.lib.pdm_json(self.handle, index, out, len(out), C.byref(n)))
        return json.loads(bytes(out).decode('utf-8'))
