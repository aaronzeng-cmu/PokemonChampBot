"""Explicit three-team admission after independently reviewed adapter evidence.

This module consumes operator-pinned review input. It never issues a review,
updates the old two-team basis, or authorizes learner scaling.
"""
from pathlib import Path
import math
from . import archival_contract as archive
from .campaign_preparation import binding,fresh_output,seal
from .provenance import file_hash
from .restricted_capability import require


def reviewed(capability,path,sha):
    from .three_team_capability import ThreeTeamCapability
    require(type(capability) is ThreeTeamCapability, 'Exact three-team capability required')
    capability.guard();path=Path(path).resolve()
    require(file_hash(path) == sha, 'Three-team review hash changed')
    review=archive.manifest(path);m=capability._document
    require(review['schema'] == 'independent-three-team-runtime-review-v1'
        and review['accepted'] is True and review['training_admission_allowed'] is True
        and review['capability'] == binding(capability.path)
        and all(review[k] == m[k] for k in ('source_digest','opponent_pool_sha256','information_modes','operations','chance_mode'))
        and review['team_ids'] == list(capability.team_ids)
        and review['learner_scaling_allowed'] is False, 'Separate exact three-team integration acceptance required')
    archive.checked(review['report'])
    v=archive.manifest(archive.checked(review['validation']))
    require(v['schema'] == 'restricted-three-team-adapter-validation-v1'
        and v['capability'] == binding(capability.path) and v['training_admitted'] is False
        and v['source_verification']['source_digest'] == m['source_digest']
        and v['source_verification']['source_count'] == len(m['sources'])
        and v['source_verification']['checked_before_and_after'] is True
        and type(v['admitted_teams']) is int and v['admitted_teams'] == 0
        and type(v['differential']['errors']) is int and v['differential']['errors'] == 0,
        'Reviewed complete three-team adapter validation required')
    rows=archive.strict_json(archive.checked(v['schedule']))
    require(type(rows) is list and 18 <= len(rows) <= 72 and len(rows)%18 == 0
        and type(v['differential']['complete_games']) is int and v['differential']['complete_games'] == len(rows)
        and len({r['id'] for r in rows}) == len(rows)
        and len({tuple(r['seed']) for r in rows}) == len(rows)
        and {(r['mode'],*r['teams']) for r in rows} == {(mode,a,b) for mode in ('cts','ots') for a in range(3) for b in range(3)},
        'All ordered pairings and CTS/OTS modes required')
    measured=v['benchmark']
    require(len(measured) == 4 and [r['backend'] for r in measured] == ['native','reference','reference','native']
        and len({r['trajectory_sha256'] for r in measured}) == 1
        and all(type(r['complete_games']) is int and r['complete_games'] == len(rows)
            and type(r['boundaries']) is int and r['boundaries'] > 0
            and type(r['seconds']) in (int,float) and math.isfinite(r['seconds']) and r['seconds'] > 0 for r in measured),
        'Reviewed matched three-team collector evidence required')
    return path,review


def issue(capability,review_path,review_sha256,out):
    from .three_team_capability import ThreeTeamCapability
    require(type(capability) is ThreeTeamCapability, 'Exact three-team capability required')
    out=fresh_output(out);path,review=reviewed(capability,review_path,review_sha256);out.mkdir()
    return seal(out,{'schema':'restricted-three-team-training-admission-v1','capability':binding(capability.path),
        'integration_review':binding(path),'validation':review['validation'],'source_digest':capability._document['source_digest'],
        'team_ids':list(capability.team_ids),'opponent_pool_sha256':capability._document['opponent_pool_sha256'],
        'training_admitted':True,'native_training_teams_admitted':3,'learner_scaling_allowed':False,
        'scope':'Exact three-team pool and certified CTS/OTS operations only; no learner scaling authority',
        'strength':'unmeasured'})


class ThreeTeamAdmission:
    def __init__(self,capability,path,sha):
        self._path=Path(path).resolve();self._sha256=sha
        require(file_hash(self._path) == sha, 'Three-team admission hash changed')
        m=archive.manifest(self._path)
        _,review=reviewed(capability,m['integration_review']['path'],m['integration_review']['sha256'])
        require(m['schema'] == 'restricted-three-team-training-admission-v1'
            and m['capability'] == binding(capability.path) and m['validation'] == review['validation']
            and m['team_ids'] == list(capability.team_ids) and m['source_digest'] == capability._document['source_digest']
            and m['opponent_pool_sha256'] == capability._document['opponent_pool_sha256']
            and m['training_admitted'] is True and type(m['native_training_teams_admitted']) is int
            and m['native_training_teams_admitted'] == 3 and m['learner_scaling_allowed'] is False,
            'Three-team admission scope changed')
        self._capability=binding(capability.path);self._review=m['integration_review']

    def guard(self,capability):
        capability.guard()
        require(binding(capability.path) == self._capability and file_hash(self._path) == self._sha256,
            'Three-team admission/capability changed during runtime')
        archive.checked(self._review)
