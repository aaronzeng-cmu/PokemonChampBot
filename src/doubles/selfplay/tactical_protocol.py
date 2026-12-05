"""A new tactical experiment contract; the closed 360-source basis is immutable."""
from __future__ import annotations
import copy
from pathlib import Path
import random
import re
import shutil
from collections import Counter
from types import SimpleNamespace
from config.regulation import REGULATION
from . import archival_contract as archive
from .campaign_preparation import binding, fresh_output, seal
from .diverse_design import load as old_load, load_corpora as old_corpora, runtime_fingerprint, contexts
from .diverse_scope import DiversePool, choose_holdouts
from .provenance import digest, file_hash, write_json
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard
from .validation_sources import import_closure
from .tactical_corrections import CONTRACT as REQUEST_CORRECTION_CONTRACT

BASE = 'tmp/selfplay-p3bo-proposal-01/run-manifest.json'
BASE_RESULT = 'tmp/selfplay-diverse-runs/4b96c724a68646b6ae18a7c91829510e'
OUTCOME = 'tmp/p3bo-outcome-review-01/review/run-manifest.json'
CONFIG = 'config/selfplay/tactical_learning.json'
REPAIR_REVIEW = {'path': str(ROOT/'tmp/p3br-independent-review-01/review/run-manifest.json'),
    'sha256': 'de0da4f957a2470fb58092f1639e148a4164c1fada85bfe59cf44ae871e2064d'}
EXPOSURE = {'path': str(ROOT/'tmp/selfplay-p3br-final-release-01/replacement-preparation.json'),
    'sha256': '088fc2dd864a45e40829d46228809affe1089ec008806a1386028f30d01cd5e6'}


def supervised(arm):return arm in ('teacher-mixed','typed-teacher-mixed')


def representation_contract():
    return {'schema':'named-tactical-representation-contract-v1','added_arm':'typed-teacher-mixed',
        'feature_schema':'typed-public-dex-policy-residual-v1','parent':'All inherited tensors and vocabulary retained',
        'new_policy':'Shared neural action/member scores over public typed Dex facts;zero output initialization;gain10',
        'value_path':'Inherited value encoder;no typed value residual',
        'optimizer':'Inherited moments transferred by parameter name;new moments uninitialized at parameter clock0;inherited clocks256 retained',
        'cache':'At most96MiB model-local derived public atom/member facts;fullSHA256 input keys;not checkpointed'}


def source_names(base):
    names = set(base['sources']) | {CONFIG}
    names.add('tests/fixtures/selfplay/p3bq_imprison_correction.json.gz')
    for folder, pattern in (('src/doubles/selfplay', 'tactical*.py'), ('scripts', '*tactical*.py'),
                            ('tests/selfplay', 'test_tactical*.py')):
        names |= {p.relative_to(ROOT).as_posix() for p in (ROOT/folder).glob(pattern)}
    return import_closure(ROOT, names)


def validate(c):
    require(c['schema'] == 'tactical-reference-learning-design-v1' and c['launch_approved'] is False,
        'A design is not tactical launch authority')
    require(c['training_seeds'] == [2026103001, 2026103002, 2026103003]
        and c['parent_seeds'] == [2026102801, 2026102802, 2026102803]
        and c['arms'] == ['control', 'mixed', 'teacher-mixed', 'typed-teacher-mixed'] and c['primary_arm'] == 'typed-teacher-mixed',
        'Three ancestries and four matched treatments required')
    require(c['games_per_seed_arm'] == 1536 and c['games_per_rollout'] == 64 and c['epochs'] == 2
        and c['microbatch'] == 16 and c['teacher_microbatch'] == 8
        and c['mix'] == {'current': .5, 'heuristic': .25, 'ensemble': .25}, 'Frozen treatment/game/update contract')
    require(c['evaluation_opponents'] == ['predecessor', 'ensemble', 'heuristic', 'variant']
        and c['primary_opponent'] == 'heuristic' and c['minimum_useful_paired_gain'] == .10
        and c['absolute_competence_score'] == .5 and c['neural_nonregression_margin'] == .05
        and c['bootstrap_draws'] == 10000 and c['fresh_final_families'] == 16, 'Frozen primary/secondary endpoints')
    require(c['teacher_source_rounds'] == [0, 31, 63] and 128 <= c['teacher_max_samples'] <= 4096
        and c['teacher_steps'] in (32, 128, 512) and c['teacher_batch'] == 64 and c['teacher_validation_modulus'] == 5,
        'Bounded separate supervision contract')
    for k in ('pool_width', 'maximum_inference_batch', 'maximum_boundaries', 'evaluation_chunk_games',
              'wall_seconds', 'cpu_seconds', 'rss_bytes', 'gpu_reserved_bytes', 'output_bytes'):
        require(type(c[k]) is int and c[k] > 0, 'Positive tactical cap:' + k)
    require(c['pool_width'] <= 16 and c['maximum_inference_batch'] <= 32 and c['evaluation_chunk_games'] <= 64
        and c['maximum_cuda_processes'] == 2 and c['device'] in ('cpu', 'cuda'), 'Bounded tactical execution')
    return c


def treatment_rows(rows, arm, c):
    """Opponents are sampled independently of family, information mode and role."""
    require(arm in c['arms'], 'Unknown tactical arm')
    result = []
    for row in rows:
        rng = random.Random(int(row.get('mixture_key', digest(['tactical-mixture-v1', row['context_id']])), 16))
        u = rng.random()
        role = 'current' if arm == 'control' or u < c['mix']['current'] else (
            'heuristic' if u < c['mix']['current'] + c['mix']['heuristic'] else f'prior-{rng.randrange(3)}')
        result.append(dict(row, opponent=role))
    return result


def opponent_rows(rows, opponent):
    return [dict(r, opponent=(f'prior-{r["ensemble_member"] % 3}' if opponent == 'ensemble' else opponent)) for r in rows]


def schedules(c, pool):
    result = {}
    for seed in c['training_seeds']:
        result[str(seed)] = {}
        for arm in c['arms']:
            rows = contexts(seed, 'tactical-train-' + arm, pool['selected']['train'], c['games_per_seed_arm'])
            rows = [dict(r, mixture_key=digest(['tactical-mixture-allocation-v1', seed, r['id']])) for r in rows]
            result[str(seed)][arm] = treatment_rows(rows, arm, c)
        for split, key in (('train', 'train_contexts_per_family'), ('development', 'development_contexts_per_family'),
                           ('final', 'final_contexts_per_family')):
            result[str(seed)][split] = contexts(seed, 'tactical-evaluation-' + split,
                pool['selected'][split], len(pool['selected'][split])*c[key])
    rows = [r for v in result.values() for rows in v.values() for r in rows]
    require(len({r['context_id'] for r in rows}) == len(rows)
        and len({tuple(r['seed']) for r in rows}) == len(rows), 'Cross-arm/phase RNG overlap')
    return result


def budget(c, pool):
    n = len(c['training_seeds']); arms = len(c['arms']); width = len(c['evaluation_opponents'])
    contexts_ = sum(len(pool['selected'][s])*c[k] for s, k in (
        ('train', 'train_contexts_per_family'), ('development', 'development_contexts_per_family'), ('final', 'final_contexts_per_family')))
    result = {'primary_training_games': n*arms*c['games_per_seed_arm'],
        'treatment_evaluation_games': n*arms*contexts_*width,
        'shared_baseline_evaluation_games': n*contexts_*width,
        'recovery_replays': n*arms*c['games_per_rollout'], 'learned_reference_controls': n*arms*128*2,
        'deterministic_ablation_games': n*32*2, 'new_teacher_collection_games': 0,
        'maximum_primary_ppo_steps': n*arms*(c['games_per_seed_arm']//64)*c['epochs'],
        'maximum_supervised_steps': n*sum(supervised(a) for a in c['arms'])*c['teacher_steps'], 'maximum_replayed_ppo_steps': n*arms*c['epochs'],
        'independent_ancestries': n}
    result['total_backend_executions'] = sum(result[k] for k in ('primary_training_games',
        'treatment_evaluation_games', 'shared_baseline_evaluation_games', 'recovery_replays',
        'learned_reference_controls', 'deterministic_ablation_games', 'new_teacher_collection_games'))
    result['maximum_additional_correction_replays'] = 2*result['total_backend_executions']-result['recovery_replays']
    result['correction_replay_policy'] = 'Replay each corrected complete game in producer and passive audit; recovery once; no primary credit, no sample replacement; all within unchanged wall/CPU/RAM/GPU/storage caps'
    return result


def diagnostic_counts():
    return {'validation_training_games': 1536, 'recovery_replays': 768,
        'evaluation_games': 1920, 'deterministic_ablation_games': 192,
        'initial_reference_controls': 256, 'learned_reference_controls': 192,
        'fresh_final_legality_games': 64}


def execution_counts(m):
    return {k: m['budget'][k] for k in ('primary_training_games', 'treatment_evaluation_games',
        'shared_baseline_evaluation_games', 'recovery_replays', 'learned_reference_controls',
        'deterministic_ablation_games', 'new_teacher_collection_games')}


def base_assets():
    base = old_load(ROOT/BASE, file_hash(ROOT/BASE)); source_guard(base)
    review = archive.manifest(ROOT/OUTCOME)
    require(review['schema'] == 'independent-diverse-outcome-review-v1' and review['accepted'] is True
        and review['proposal'] == binding(ROOT/BASE), 'Accepted P3BO outcome required')
    return base, old_corpora(base)


def pool_document(base, corpora, c):
    # All previously exposed families are excluded before looking at any new
    # final-family battle. The original final benchmark remains immutable data.
    review = archive.manifest(archive.checked(REPAIR_REVIEW))
    require(review['repair_accepted'] is True and review['training_contract_semantics_reviewed'] is True,
            'Reviewed correction learning law required')
    exposure = archive.strict_json(archive.checked(EXPOSURE))
    used = set(base['pool']['family_assignments']) | set(exposure['excluded_families'])
    excluded = sorted(used)
    final = corpora['final']; candidates = sorted(final.team_ids,
        key=lambda t: (final.team(t)['family_id'], t))
    fresh = []
    for t in candidates:
        family = final.team(t)['family_id']
        if family in used or len({s['species'] for s in final.team(t)['sets']}) != 6:
            continue
        try: final.runtime_team(t)
        except ValueError: continue
        fresh.append(t); used.add(family)
        if len(fresh) == c['fresh_final_families']: break
    require(len(fresh) == 16, 'Insufficient untouched final families')
    require(fresh == [r['team_id'] for r in exposure['candidate_final_families']],
            'Replacement metadata selection differs from reviewed exposure preparation')
    selected = {'train': base['pool']['selected']['train'],
        'development': base['pool']['selected']['development'], 'final': fresh}
    teams = {t: {'family_id': corpora[s].team(t)['family_id'], 'split': s, 'binding': corpora[s].binding(t)}
        for s, ids in selected.items() for t in ids}
    require(len({r['family_id'] for r in teams.values()}) == sum(map(len, selected.values())), 'Tactical family overlap')
    return {'schema': 'tactical-reference-family-pool-v1', 'selected': selected, 'teams': teams,
        'corpora': base['pool']['corpora'], 'previously_exposed_family_ids': excluded,
        'prior_repair_review': REPAIR_REVIEW, 'prior_exposure_record': EXPOSURE,
        'original_final_regression_team_ids': base['pool']['selected']['final'],
        'fresh_selection': 'First legal unique-species representative per untouched sealed final family;metadata only',
        'native_training_teams': 3, 'reference_training_teams': 32}


def prepare(out, run_id, *, dataset=None):
    from .tactical_supervision import build_dataset
    out = fresh_output(Path(out)); require(re.fullmatch('[a-f0-9]{32}', run_id), 'Fresh tactical identity required')
    base, corpora = base_assets(); c = validate(archive.strict_json(ROOT/CONFIG)); pool = pool_document(base, corpora, c)
    m = {'design': c, 'pool': pool, 'dex': base['dex']}
    out.mkdir()
    if dataset is None: dataset = build_dataset(out/'teacher-data', m, base, ROOT/BASE_RESULT)
    from .tactical_supervision import checked_labels
    checked_labels(dataset, m, base, ROOT/BASE_RESULT)
    checkpoints = []
    for seed in c['parent_seeds']:
        p = ROOT/BASE_RESULT/str(seed)/'round-63/after/run-manifest.json'; ck = archive.manifest(p)
        require(ck['cursor'] == {'games': 4096, 'steps': 256}, 'Exact P3BO final continuation required')
        checkpoints.append({'seed': seed, 'checkpoint': binding(p), 'parameters': ck['versions']['learner']})
    names = source_names(base); sources = {n: file_hash(ROOT/n) for n in sorted(names)}
    require(all(sources.get(n) == h for n, h in base['sources'].items()), 'Preserve all360 P3BO sources')
    rows = schedules(c, pool); write_json(out/'schedule.json', rows)
    for n in sources:
        p = out/'source'/n; p.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(ROOT/n, p)
    canonical = (ROOT/'tmp/selfplay-tactical-runs'/run_id).resolve()
    m.update(schema='tactical-reference-proposal-v1', format_id=REGULATION.doubles_format,
        sources=sources, source_digest=digest(sources), preserved_sources=base['sources'],
        base_proposal=binding(ROOT/BASE), base_outcome_review=binding(ROOT/OUTCOME),
        base_result=binding(ROOT/BASE_RESULT/'run-manifest.json'), parent_checkpoints=checkpoints,
        build=base['build'], vocabulary=base['vocabulary'], learner=base['learner'], representation_contract=representation_contract(),
        dataset=binding(Path(dataset)), schedule=binding(out/'schedule.json'), budget=budget(c, pool),
        runtime=runtime_fingerprint(c), run_id=run_id, canonical_output=str(canonical),
        claim=str(canonical.parent/(run_id+'.claim.json')), launch_approved=False,
        training_contract_accepted=False, native_training_teams=3, reference_training_teams=32,
        competitive_strength_claim=False, request_correction_contract=dict(REQUEST_CORRECTION_CONTRACT))
    return seal(out, m)


def load(path, sha):
    path = archive.checked({'path': str(Path(path).resolve()), 'sha256': sha}); m = archive.manifest(path)
    require(m['schema'] == 'tactical-reference-proposal-v1' and m['format_id'] == REGULATION.doubles_format,
        'Tactical proposal/regulation drift')
    validate(m['design']); source_guard(m)
    require(m.get('request_correction_contract') == REQUEST_CORRECTION_CONTRACT,
            'Explicit reference correction/held-choice learning contract required')
    require(m['representation_contract'] == representation_contract(), 'Named representation/migration contract drift')
    base = old_load(archive.checked(m['base_proposal']), m['base_proposal']['sha256'])
    require(m['base_proposal'] == binding(ROOT/BASE) and m['base_result'] == binding(ROOT/BASE_RESULT/'run-manifest.json')
        and m['base_outcome_review'] == binding(ROOT/OUTCOME), 'Exact reviewed P3BO ancestry required')
    outcome = archive.manifest(archive.checked(m['base_outcome_review']))
    require(outcome['accepted'] is True and outcome['proposal'] == m['base_proposal'], 'Tactical parent outcome not accepted')
    require(set(m['sources']) == source_names(base) and m['preserved_sources'] == base['sources']
        and all(m['sources'].get(n) == h for n, h in base['sources'].items()), 'Tactical source closure drift')
    require(m['learner'] == base['learner'] and m['vocabulary'] == base['vocabulary']
        and m['build'] == base['build'] and m['dex'] == base['dex'], 'Representation/build migration is a separate treatment')
    corpora = old_corpora(base)
    require(m['pool'] == pool_document(base, corpora, m['design']), 'Fresh family selection/binding drift')
    require(m['budget'] == budget(m['design'], m['pool'])
        and archive.strict_json(archive.checked(m['schedule'])) == schedules(m['design'], m['pool']), 'Tactical budget/schedule drift')
    expected_parents = []
    for seed in m['design']['parent_seeds']:
        p = ROOT/BASE_RESULT/str(seed)/'round-63/after/run-manifest.json'; ck = archive.manifest(p)
        require(ck['cursor'] == {'games': 4096, 'steps': 256}, 'Tactical checkpoint ancestry cursor changed')
        expected_parents.append({'seed': seed, 'checkpoint': binding(p), 'parameters': ck['versions']['learner']})
    require(m['parent_checkpoints'] == expected_parents and m['native_training_teams'] == 3
        and m['reference_training_teams'] == 32, 'Tactical parent/model order or admission drift')
    archive.checked(m['dataset']); archive.checked(m['base_outcome_review'])
    canonical = (ROOT/'tmp/selfplay-tactical-runs'/m['run_id']).resolve()
    require(re.fullmatch('[a-f0-9]{32}', m['run_id']) and Path(m['canonical_output']) == canonical
        and Path(m['claim']) == canonical.parent/(m['run_id']+'.claim.json'), 'Tactical canonical identity drift')
    return m, base, corpora


def accepted(m, pin, review):
    r = archive.manifest(archive.checked(review))
    require(m.get('request_correction_contract') == REQUEST_CORRECTION_CONTRACT
        and r.get('request_correction_contract_sha256') == digest(REQUEST_CORRECTION_CONTRACT)
        and r.get('request_correction_replay_accepted') is True,
        'Reviewed reference correction/held-choice semantics and replay evidence required')
    require(r.get('schema') == 'independent-tactical-learning-integration-v1' and r.get('accepted') is True
        and r.get('proposal') == pin and r.get('source_digest') == m['source_digest']
        and r.get('representation_contract_sha256') == digest(m['representation_contract'])
        and r.get('typed_migration_accepted') is True and r.get('learner_role_controls_accepted') is True
        and r.get('pool_sha256') == digest(m['pool']) and r.get('training_contract_accepted') is True
        and r.get('reference_training_team_ids') == m['pool']['selected']['train']
        and r.get('fresh_evaluation_only_team_ids') == m['pool']['selected']['final']
        and r.get('native_widening_allowed') is False, 'Exact independent tactical contract/evaluation-scope review required')
    d = archive.manifest(archive.checked(r['diagnostic'])); v = archive.manifest(archive.checked(r['audit']))
    diagnostic_pin=pin
    if d.get('proposal')!=pin or v.get('proposal')!=pin:
        require(isinstance(r.get('diagnostic_bridge'),dict),'Different diagnostic proposal requires an explicit reviewed parity-only bridge')
        from .tactical_coverage_bridge import verify
        bridge=verify(m,pin,r['diagnostic_bridge'])
        require(bridge['prior_diagnostic']==r['diagnostic'] and bridge['prior_audit']==r['audit'], 'Coverage bridge does not bind the exact prior diagnostic/audit')
        diagnostic_pin=bridge['prior_proposal']
    require(d['schema'] == 'tactical-learning-integration-diagnostic-v1'  and d['passed'] is True
        and d['proposal'] == diagnostic_pin and d['counts'] == diagnostic_counts()
        and d['primary_training_credit'] == 0 and d['fresh_final_learned_scores_inspected'] is False
        and v['schema'] == 'tactical-learning-integration-audit-v1' and v['passed'] is True and v['proposal'] == diagnostic_pin
        and v['diagnostic'] == r['diagnostic'] and v['counts'] == d['counts']
        and v['verified_ppo_updates'] == 24 and v['verified_supervised_replays'] == 6
        and v.get('verified_typed_migrations') == 3 and v.get('verified_migration_actor_contexts') == 384 and v['primary_training_credit'] == 0
        and v.get('verified_information_controls') == 12 and v.get('verified_tactical_fixtures') == 24
        and v.get('diagnosis_recomputed') is True,
        'Complete tactical diagnostics/independent objective/recovery audit required')
    require(d.get('corrected_learner_gae_controls') == v.get('verified_corrected_learner_gae_controls') == 48
        and d.get('request_correction_contract_sha256') == v.get('request_correction_contract_sha256') == digest(REQUEST_CORRECTION_CONTRACT),
        'Complete corrected-learner GAE coverage and exact correction contract required')
    archive.checked(r['report']); return r


def authority(path, sha, review, approval, out):
    m, base, corpora = load(path, sha); pin = binding(Path(path)); accepted(m, pin, review)
    r = archive.manifest(archive.checked(approval))
    require(r.get('schema') == 'human-tactical-launch-approval-v1' and r.get('launch_approved') is True
        and r.get('proposal') == pin and r.get('integration') == review
        and r.get('source_digest') == m['source_digest'] and r.get('budget') == m['budget']
        and r.get('canonical_output') == m['canonical_output'] and r.get('run_id') == m['run_id']
        and Path(out).resolve() == Path(m['canonical_output']), 'Separate exact tactical compute approval required')
    require(runtime_fingerprint(m['design']) == m['runtime'], 'Tactical runtime changed')
    return m, base, corpora


class TacticalPool(DiversePool):
    """Same transactional reference adapter, new explicitly reviewed final scope."""
    def __init__(self, m, pin, corpora, *, purpose='train', review=None, optimized=True):
        from .tactical_corrections import CorrectionAdapter as ReferenceAdapter
        from .diverse_projector import Projector
        source_guard(m)
        require(purpose in ('train', 'development', 'final'), 'Explicit tactical pool purpose required')
        self.m, self.proposal, self.purpose = m, pin, purpose
        self.width, self.admitted = m['design']['pool_width'], review is not None
        self.ids = tuple(m['pool']['selected'][purpose]); self.corpus = corpora[purpose]
        if review is not None: accepted(m, pin, review)
        scope = SimpleNamespace(_corpus=self.corpus, build_path=Path(m['build']['path']))
        scope.validate_reset = self._validate_reset
        self.adapter = ReferenceAdapter(scope); self.optimized = optimized; self._closed = False
        self.metrics = {'resets': 0, 'steps': 0, 'reset_seconds': 0., 'step_seconds': 0.}
        if optimized:
            projector = Projector(self.adapter.dex)
            def read(index, views):
                self.adapter.actors[index] = tuple(projector(v) for v in views)
                return self.adapter.views(index)
            self.adapter._read = read
