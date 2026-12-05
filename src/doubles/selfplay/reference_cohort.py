"""Training-only family cohort with a separate, fail-closed reference adapter.

This scope never constructs or widens a native capability. The reference route
requires its own reviewed admission before reset_training is reachable.
"""
from collections import Counter
from pathlib import Path

from . import archival_contract as archive
from .admission import requirements
from .campaign_preparation import binding, fresh_output, seal
from .provenance import digest, write_json
from .restricted_capability import ROOT, require
from .three_team_learner import assets
from .session_checkpoint import source_guard


def select(corpus, dex, inventory, admitted, count=32):
    require(type(count) is int and 24 <= count <= 64, '24..64 team cohort required')
    known = set().union(*(set(requirements(corpus.team(t), dex, inventory)) for t in admitted))
    families = {corpus.team(t)['family_id'] for t in admitted}
    candidates = []; rejected = []
    for team_id in corpus.team_ids:
        team = corpus.team(team_id)
        require(team['split'] == 'train', 'Held-out family cannot enter cohort selection')
        if team['family_id'] in families: continue
        reason = None
        if len({s['species'] for s in team['sets']}) != 6: reason = 'nonunique-species-coordinate-contract'
        try: corpus.runtime_team(team_id)
        except ValueError as exc: reason = str(exc)
        if reason:
            rejected.append({'team_id': team_id, 'reason': reason}); continue
        extra = set(requirements(team, dex, inventory)) - known
        candidates.append({'team_id': team_id, 'family_id': team['family_id'], 'extra': sorted(extra)})
    frequency = Counter(m for r in candidates for m in r['extra'])
    selected = []; covered = set()
    while len(selected) < count:
        available = [r for r in candidates if r['family_id'] not in families]
        require(available, 'Insufficient training-only new families')
        # Prefer few new requirements, then high reuse across the remaining
        # corpus. Already selected mechanics reduce marginal implementation cost.
        row = min(available, key=lambda r: (len(set(r['extra'])-covered),
            -sum(frequency[m] for m in set(r['extra'])-covered), len(r['extra']), r['team_id']))
        selected.append(row); families.add(row['family_id']); covered.update(row['extra'])
    return selected, rejected, frequency


def prepare(out, sources, count=32):
    out = fresh_output(Path(out)); _, _, _, cap, _, _, dex_path, _ = assets()
    corpus = cap._corpus; dex = archive.strict_json(dex_path)
    recipe = archive.strict_json(ROOT/cap._document['policy']['corpus_recipe'])
    inventory_path = ROOT/recipe['mechanics_inventory']; inventory = archive.strict_json(inventory_path)
    rows, rejected, frequency = select(corpus, dex, inventory, cap.team_ids, count)
    out.mkdir(); ids = [r['team_id'] for r in rows]
    write_json(out/'selection.json', rows); write_json(out/'rejections.json', rejected)
    write_json(out/'shared-mechanics.json', dict(sorted(frequency.items(), key=lambda r: (-r[1], r[0]))))
    write_json(out/'provenance.json', [{'team_id': t, 'binding': corpus.binding(t), 'sources': corpus.team(t)['sources']} for t in ids])
    return seal(out, {'schema': 'reference-cohort-proposal-v1', 'team_ids': ids, 'pool_sha256': digest(ids),
        'families': [corpus.team(t)['family_id'] for t in ids], 'corpus': binding(corpus.path),
        'native_basis': binding(cap.path), 'dex': binding(dex_path), 'inventory': binding(inventory_path),
        'sources': sources, 'source_digest': digest(sources), 'backend': 'reference-only',
        'new_native_capability': False, 'training_admitted': False, 'strength': 'unmeasured',
        'spread_policy': 'Exact sealed training corpus sets; source-confirmed and assumed spreads retain separate source status; no reimputation',
        'selection_rule': 'One representative per new training family; greedy shared missing-mechanic reuse; no development/final teams loaded'})


class ReferenceScope:
    """Private reference-reset validator; deliberately not a native certificate."""
    def __init__(self, base, ids):
        self._corpus, self.build_path, self.ids = base._corpus, base.build_path, tuple(ids)

    def validate_reset(self, team_ids, mode):
        require(type(team_ids) in (list, tuple) and len(team_ids) == 2
            and all(t in self.ids for t in team_ids) and mode in ('cts', 'ots'), 'Reference cohort reset outside frozen pool')
        return None


class ReferenceCohortAdapter:
    def __init__(self, path, sha, *, width=6, admission=None):
        from scripts.check_selfplay_runtime import ReferenceAdapter
        require(type(width) is int and 1 <= width <= 32, 'Bounded reference width required')
        self.path = archive.checked({'path': str(Path(path).resolve()), 'sha256': sha})
        self.document = archive.manifest(self.path); m = self.document
        require(m['schema'] == 'reference-cohort-proposal-v1' and m['backend'] == 'reference-only'
            and m['training_admitted'] is False and m['new_native_capability'] is False,
            'Separate unadmitted reference-only proposal required')
        source_guard(m)
        _, _, _, cap, _, _, _, _ = assets()
        require(binding(cap.path) == m['native_basis'] and binding(cap._corpus.path) == m['corpus']
            and len(set(m['team_ids'])) == len(m['team_ids']) and digest(m['team_ids']) == m['pool_sha256']
            and len(set(m['families'])) == len(m['team_ids']) >= 24
            and m['families'] == [cap._corpus.team(t)['family_id'] for t in m['team_ids']], 'Cohort source/family binding drift')
        self.team_ids, self.width = tuple(m['team_ids']), width
        self.admission = admission
        if admission is not None:
            a = archive.manifest(archive.checked(admission))
            require(a['schema'] == 'independent-reference-cohort-admission-v1' and a['accepted'] is True
                and a['cohort'] == binding(self.path) and a['backend'] == 'reference-only'
                and a['native_admission_allowed'] is False and a['source_digest'] == m['source_digest'],
                'Separate exact reference admission required')
        self.adapter = ReferenceAdapter(ReferenceScope(cap, self.team_ids))

    def reset_validation(self, index, team_ids, seed, *, information_mode='cts', permutations=None):
        require(type(index) is int and 0 <= index < self.width, 'Reference slot out of bounds')
        require(type(seed) is list and len(seed) == 4 and all(type(s) is int and 0 <= s < 65536 for s in seed), 'Reference seed shape')
        if permutations is not None:
            require(type(permutations) is list and len(permutations) == 2 and all(type(p) is list
                and len(p) == 6 and all(type(i) is int for i in p) and sorted(p) == list(range(6)) for p in permutations),
                'Reference permutation shape')
        return self.adapter.reset_validation(index, team_ids, seed, information_mode=information_mode, permutations=permutations)

    def reset_training(self, *args, **kwargs):
        require(self.admission is not None, 'Reference cohort training requires separate admission; native admission is insufficient')
        return self.reset_validation(*args, **kwargs)

    def step(self, index, choices):
        require(type(index) is int and 0 <= index < self.width, 'Reference slot out of bounds')
        return self.adapter.step(index, choices)

    def administrative_cutoff(self, index, reason):
        return self.adapter.administrative_cutoff(index, reason)

    def close(self):
        self.adapter.close()
