"""Explicit diagnostic reads; no historical certificate or training admission."""
from .dependencies import NativeDependenciesPool
from .diversity_certification import NativeDiversityCertificationPool


class NativeDiversityConnectedPool(NativeDiversityCertificationPool):
    def __init__(self, build_path, width=2):
        super().__init__(build_path, width)
        if self.build.get('diversity_connected_extension') != 'three-team-connected-diagnostic-v1':
            self.close()
            raise ValueError('Separate connected diagnostic binding required')

    def connected_state_trusted(self, index):
        # These retained native values were already compiled in P3AU. Calling
        # them under new diagnostic names does not endorse the old arguments.
        result = {}
        for name, kind in [('future', 0), ('control', 5), ('transport', 6),
                           ('payload', 8), ('forward', 9), ('queue', 10)]:
            try:
                result[name] = NativeDependenciesPool._trusted_json(self, index, kind)
            except ValueError as exc:
                raise ValueError('Connected diagnostic '+name+': '+str(exc)) from exc
        return result
