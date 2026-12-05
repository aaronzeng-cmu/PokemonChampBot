"""Three-team proof diagnostics. This is not a training capability certificate."""
from .diversity import NativeDiversityPool
from .dependencies import NativeDependenciesPool

class NativeDiversityCertificationPool(NativeDiversityPool):
    def __init__(self,build_path,width=2):
        super().__init__(build_path,width)
        if self.build.get('diversity_certification_extension')!='native-diversity-certification-diagnostic-v1':
            self.close();raise ValueError('Separate diversity certification diagnostic build required')

    def _trusted_json(self,index,kind):
        if kind in (17,18,19):return NativeDependenciesPool._trusted_json(self,index,kind)
        return super()._trusted_json(index,kind)

    def certification_state_trusted(self,index):return self._trusted_json(index,17)
    def certification_protocol_trusted(self,index):return self._trusted_json(index,18)
    def certification_semantic_trusted(self,index):return self._trusted_json(index,19)
