"""Explicit two-team admission, issued only after a separate integration review.

This never edits a capability, corpus, old diagnostic build or active basis.
Review documents are trusted orchestration input, supplied with an exact hash;
they are not generated or accepted automatically by the runtime validator.
"""
from pathlib import Path

from . import archival_contract as archive
from .campaign_preparation import binding, fresh_output, seal
from .provenance import file_hash
from .restricted_capability import RestrictedCapability, require


def reviewed(capability, review_path, review_sha256):
    capability.guard()
    path=Path(review_path).resolve()
    require(file_hash(path)==review_sha256,'Integration review hash changed')
    review=archive.manifest(path)
    require(review['schema']=='independent-restricted-runtime-review-v1'
            and review['accepted'] is True and review['training_admission_allowed'] is True
            and review['capability']==binding(capability.path)
            and review['source_digest']==capability._document['source_digest']
            and review['team_ids']==list(capability.team_ids)
            and review['opponent_pool_sha256']==capability._document['opponent_pool_sha256']
            and review['information_modes']==capability._document['information_modes']
            and review['operations']==capability._document['operations']
            and review['chance_mode']==capability._document['chance_mode'],
            'Separate exact restricted integration acceptance required')
    archive.checked(review['report'])
    validation=archive.manifest(archive.checked(review['validation']))
    require(validation['schema']=='restricted-adapter-validation-v1'
            and validation['capability']==binding(capability.path)
            and validation['differential']['complete_games']>=8
            and validation['differential']['errors']==0
            and validation['training_admitted'] is False and validation['admitted_teams']==0,
            'Reviewed complete adapter validation required')
    measured=validation['benchmark']
    require(len(measured)==4 and {r['backend'] for r in measured}=={'native','reference'}
            and len({r['trajectory_sha256'] for r in measured})==1
            and all(r['complete_games']>=8 and r['boundaries']>0 and r['seconds']>0 for r in measured),
            'Reviewed matched collector evidence required')
    return path,review


def issue(capability,review_path,review_sha256,out):
    out=fresh_output(out)
    path,review=reviewed(capability,review_path,review_sha256)
    out.mkdir()
    return seal(out,{'schema':'restricted-native-training-admission-v1',
        'capability':binding(capability.path),'integration_review':binding(path),
        'validation':review['validation'],'source_digest':capability._document['source_digest'],
        'team_ids':list(capability.team_ids),'opponent_pool_sha256':capability._document['opponent_pool_sha256'],
        'training_admitted':True,'native_training_teams_admitted':2,
        'scope':'Only this exact two-team pool, certified CTS/OTS operations and continuous Gen5; no other corpus team or broader P3 claim',
        'strength':'unmeasured'})


class RestrictedAdmission:
    def __init__(self,capability:RestrictedCapability,path,expected_sha256):
        self._path=Path(path).resolve();self._sha256=expected_sha256
        require(file_hash(self._path)==expected_sha256,'Admission hash changed')
        m=archive.manifest(self._path)
        _,review=reviewed(capability,m['integration_review']['path'],m['integration_review']['sha256'])
        require(m['schema']=='restricted-native-training-admission-v1'
                and m['capability']==binding(capability.path) and m['validation']==review['validation']
                and m['source_digest']==capability._document['source_digest']
                and m['team_ids']==list(capability.team_ids)
                and m['opponent_pool_sha256']==capability._document['opponent_pool_sha256']
                and m['training_admitted'] is True and m['native_training_teams_admitted']==2,
                'Restricted admission scope changed')
        self._capability=binding(capability.path)
        self._review=m['integration_review']

    def guard(self,capability):
        capability.guard()
        require(binding(capability.path)==self._capability and file_hash(self._path)==self._sha256,
                'Admission/capability changed during runtime')
        archive.checked(self._review)
