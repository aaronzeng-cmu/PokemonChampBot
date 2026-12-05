"""Exact-three-team adapter using the immutable transactional learner ABI."""
import ctypes as C

from .diversity_mechanics import NativeDiversityMechanicsPool
from .restricted_capability import require
from .three_team_capability import ThreeTeamCapability
from .three_team_admission import ThreeTeamAdmission
from .training_adapter import RestrictedTrainingPool


class ThreeTeamTrainingPool(RestrictedTrainingPool):
    def __init__(self,capability,width=2,*,admission=None):
        require(type(capability) is ThreeTeamCapability, 'Exact three-team capability type required')
        require(type(width) is int and 1 <= width <= 4095, 'Invalid restricted pool width')
        capability.guard()
        require(admission is None or type(admission) is ThreeTeamAdmission, 'Explicit three-team admission type required')
        if admission is not None:admission.guard(capability)
        self._capability=capability;self._admission=admission;self.width=width
        # Preserve all frozen choice/actor/reward/transactional/snapshot logic.
        # The diversity backend alone accepts the third certified roster selector.
        self._backend=NativeDiversityMechanicsPool(capability.build_path,width=width+1)
        self._episodes=[None]*width;self._snapshots={};self._closed=False
        self._actor_buffer=(C.c_uint8*65536)()
