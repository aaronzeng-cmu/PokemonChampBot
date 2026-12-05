"""Separate reference-only training and evaluation domains; no native widening.

The candidate is executable for validation. Training and held-out evaluation
each require their own exact reviewed capability, never an inferred admission.
"""
from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

from config.regulation import REGULATION
from . import archival_contract as archive
from .admission import TrainingCorpus, requirements
from .campaign_preparation import binding
from .corpus import load_corpus_manifest
from .provenance import digest
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard


class SplitCorpus(TrainingCorpus):
    """Evaluation-only read access to an explicitly pinned sealed corpus."""
    def __init__(self, path, sha, engine, split):
        require(split in ('train', 'development', 'final'), 'Explicit corpus split required')
        self.path, self.sha256 = Path(path).resolve(), sha
        self._data = load_corpus_manifest(self.path, expected_sha256=sha,
            engine_tree_sha256=engine, required_split=split, allow_sealed=split != 'train')
        require(self._data['format_id'] == REGULATION.doubles_format, 'Corpus regulation drift')
        self._teams = {t['semantic_team_id']: t for t in self._data['teams']}


def eligible(corpus):
    good, excluded = [], []
    for t in corpus.team_ids:
        team = corpus.team(t)
        try:
            require(len({s['species'] for s in team['sets']}) == 6, 'canonical unique-species requirement')
            corpus.runtime_team(t)
        except ValueError as exc:
            excluded.append({'team_id': t, 'family_id': team['family_id'], 'reason': str(exc)})
        else:
            good.append(t)
    return good, excluded


def choose_holdouts(corpus, count, dex, inventory, training_requirements):
    """Metadata-only deterministic selection, before any performance is read."""
    ids, excluded = eligible(corpus)
    ordered = sorted(ids, key=lambda t: (
        len(set(requirements(corpus.team(t), dex, inventory)) - training_requirements),
        corpus.team(t)['family_id'], t))
    selected, families = [], set()
    for t in ordered:
        family = corpus.team(t)['family_id']
        if family in families:
            continue
        selected.append(t); families.add(family)
        if len(selected) == count:
            break
    require(len(selected) == count, 'Insufficient eligible held-out families')
    return selected, excluded


def pool_document(corpora, selected):
    families = {}; teams = {}
    for split, ids in selected.items():
        require(len(ids) == len(set(ids)), 'Duplicate selected team')
        for t in ids:
            team = corpora[split].team(t); f = team['family_id']
            require(t not in teams and f not in families and team['split'] == split,
                'Training/evaluation family or team overlap')
            families[f] = split
            teams[t] = {'split': split, 'family_id': f, 'binding': corpora[split].binding(t),
                'sources': team['sources']}
    return {'schema': 'diverse-reference-pool-v1', 'backend': 'reference-only',
        'selected': selected, 'teams': teams,
        'corpora': {s: binding(c.path) for s,c in corpora.items()},
        'family_assignments': families, 'native_training_teams': 3,
        'reference_training_admitted': False,
        'sampling': 'Uniform families; one exact representative per family; cyclic non-self cross-family opponents; no anchors',
        'spread_policy': 'Exact original sealed sets; known and imputed source annotations retained; no reconstruction',
        'selection': 'Original32 training families; evaluation metadata ranked by additional requirements then family/team ID; no outcome selection'}


def diagnostic_counts(m):
    c=m['design'];n=len(c['training_seeds']);selected=m['pool']['selected']
    return {'adapter':8*len(selected['train']),'split_adapter':4*(len(selected['development'])+len(selected['final'])),
        'validation_update_games':2*c['games_per_rollout']*n,'replays':c['games_per_rollout']*n,
        'evaluation':4*len(selected['development'])*len(c['evaluation_opponents'])*len(c['evaluation_policies'])*n,
        'calibration':336,'learned_controls':8*len(selected['train'])*n}


def validate_review(m, proposal, row, purpose):
    r = archive.manifest(archive.checked(row))
    require(r.get('schema') == 'independent-diverse-reference-integration-v1'
        and r.get('accepted') is True and r.get('proposal') == proposal
        and r.get('source_digest') == m['source_digest']
        and r.get('pool_sha256') == digest(m['pool'])
        and r.get('reference_training_team_ids') == m['pool']['selected']['train']
        and r.get('evaluation_only_team_ids') == {
            s:m['pool']['selected'][s] for s in ('development','final')}
        and r.get('native_widening_allowed') is False
        and r.get('training_allowed') is True and r.get('evaluation_allowed') is True,
        'Exact independent reference integration/admission required')
    require(purpose in ('train', 'development', 'final'), 'Unknown pool purpose')
    d=archive.manifest(archive.checked(r['diagnostic']));a=archive.manifest(archive.checked(r['audit']))
    require(d['schema']=='diverse-reference-integration-diagnostic-v1' and d['passed'] is True
        and d['proposal']==proposal and d['source_digest']==m['source_digest'] and d['pool_sha256']==digest(m['pool'])
        and d['counts']==diagnostic_counts(m) and d['training_credit']==0 and d['reference_admission_issued'] is False
        and d['long_run_launched'] is False and d['information_controls']==12
        and d['all32_mode_role_cells']==4*len(m['pool']['selected']['train'])
        and a['schema']=='diverse-reference-integration-audit-v1' and a['passed'] is True
        and a['proposal']==proposal and a['diagnostic']==r['diagnostic'] and a['verified_counts']==d['counts']
        and a['verified_updates']==2*len(m['design']['training_seeds']) and a['training_credit']==0,
        'Complete exact cohort/learner diagnostic and passive audit required before admission')
    archive.checked(r['report'])
    return r


class DiversePool:
    """One persistent reference worker; immutable actor DTO is the policy input.

    Validation is always non-credit diagnostic execution. The admission receipt
    is checked once per verified pool lifetime. No checks are removed at launch,
    checkpoint or finalization boundaries.
    """
    def __init__(self, m, proposal, corpora, build, *, purpose='train', width=6,
                 admission=None, optimized=False):
        from scripts.check_selfplay_runtime import ReferenceAdapter
        require(purpose in m['pool']['selected'] and type(width) is int and 1 <= width <= 16,
            'Explicit bounded split pool required')
        source_guard(m)
        self.m, self.proposal, self.purpose = m, proposal, purpose
        self.width, self.admitted = width, admission is not None
        self.ids = tuple(m['pool']['selected'][purpose])
        self.corpus = corpora[purpose]
        if admission is not None:
            validate_review(m, proposal, admission, purpose)
        scope = SimpleNamespace(_corpus=self.corpus, build_path=Path(build))
        scope.validate_reset = self._validate_reset
        self.adapter = ReferenceAdapter(scope)
        self.optimized = optimized
        self._closed = False
        self.metrics = {'resets':0, 'steps':0, 'reset_seconds':0., 'step_seconds':0.}
        if optimized:
            from .diverse_projector import Projector
            projector = Projector(self.adapter.dex)
            def read(index, views):
                self.adapter.actors[index] = tuple(projector(v) for v in views)
                return self.adapter.views(index)
            self.adapter._read = read

    def _validate_reset(self, team_ids, mode):
        require(type(team_ids) in (tuple,list) and len(team_ids) == 2
            and all(t in self.ids for t in team_ids) and mode in ('cts','ots'),
            'Reset crosses frozen family split/pool')

    def _index(self, index):
        require(not self._closed and type(index) is int and 0 <= index < self.width, 'Closed/out-of-range reference slot')

    def reset_validation(self, index, team_ids, seed, *, information_mode='cts', permutations=None):
        import time
        self._index(index); self._validate_reset(team_ids, information_mode)
        require(type(seed) is list and len(seed) == 4
            and all(type(s) is int and 0 <= s < 65536 for s in seed), 'Invalid reference constructor seed')
        require(type(permutations) is list and len(permutations) == 2 and all(type(p) is list
            and len(p) == 6 and all(type(i) is int for i in p) and sorted(p) == list(range(6)) for p in permutations),
            'Exact roster permutations required')
        start = time.perf_counter()
        result = self.adapter.reset_validation(index, team_ids, seed,
            information_mode=information_mode, permutations=permutations)
        self.metrics['resets'] += 1; self.metrics['reset_seconds'] += time.perf_counter()-start
        return result

    def reset_training(self, *args, **kwargs):
        require(self.purpose == 'train' and self.admitted, 'Reference training requires reviewed train-only admission')
        return self.reset_validation(*args, **kwargs)

    def step(self, index, choices):
        import time
        from .training_adapter import JointChoice
        self._index(index)
        require(type(choices) is list and len(choices) == 2, 'Two reference choices required')
        for side,(view,choice) in enumerate(zip(self.adapter.views(index), choices, strict=True)):
            require((choice is None and view.action_count == 0) or
                (type(choice) is JointChoice and view.action_count > 0 and choice.side == side
                and choice.phase == view.actor.phase and choice.ticket == view.ticket
                and choice.revision == view.actor.revision and type(choice.candidate) is int
                and 0 <= choice.candidate < view.action_count), 'Invalid/wrong-side/stale reference choice')
        start = time.perf_counter(); result = self.adapter.step(index, choices)
        require(sum(result.rewards) == 0 and (result.terminated or result.rewards == (0,0)), 'Reference reward contract')
        self.metrics['steps'] += 1; self.metrics['step_seconds'] += time.perf_counter()-start
        return result

    def administrative_cutoff(self, index, reason):
        self._index(index)
        return self.adapter.administrative_cutoff(index, reason)

    def close(self):
        if not self._closed:
            self.adapter.close(); self._closed = True

    def __enter__(self): return self
    def __exit__(self, *args): self.close()
