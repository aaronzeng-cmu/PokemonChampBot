"""Fresh competence proposal, exposure selection, exact contracts and authority."""
from pathlib import Path
import copy
import random
import re
import shutil

from config.regulation import REGULATION
from . import archival_contract as archive
from .campaign_preparation import binding, fresh_output, seal
from .competence_assets import historical_assets, saved_state, PROPOSAL, FINAL, REVIEW
from .diverse_design import contexts, runtime_fingerprint
from .provenance import digest, file_hash, write_json
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard
from .tactical_corrections import CONTRACT as CORRECTION_CONTRACT
from .tactical_protocol import TacticalPool
from .validation_sources import import_closure

CONFIG = 'config/selfplay/competence_learning.json'
DIAGNOSIS = ROOT/'tmp/selfplay-p3bt-attribution-01/run-manifest.json'
DIAGNOSIS_AUDIT = ROOT/'tmp/selfplay-p3bt-attribution-audit-01/run-manifest.json'


def validate(c):
    require(c['schema'] == 'typed-competence-design-v1' and c['launch_approved'] is False,
            'A competence proposal is not launch authority')
    require(c['training_seeds'] == [2026110101, 2026110102, 2026110103]
            and c['parent_seeds'] == [2026103001, 2026103002, 2026103003]
            and c['arms'] == ['continuation', 'candidate']
            and c['evaluation_policies'] == ['parent', 'warm-only', 'continuation', 'candidate'],
            'Exact two-arm/three-ancestry design required')
    require(c['games_per_seed_arm'] == 3072 and c['games_per_rollout'] == 64 and c['epochs'] == 2
            and c['microbatch'] == 16 and c['pool_width'] == 6 and c['maximum_inference_batch'] == 12,
            'Matched bounded PPO allocation required')
    require(c['control_mix'] == {'current': .5, 'heuristic': .25, 'legacy': .25}
            and c['candidate_mix'] == {'current': .25, 'heuristic': .5, 'typed': .25}
            and c['variant_is_training_opponent'] is False,
            'Frozen control/candidate opponent mixture required')
    require(c['evaluation_opponents'] == ['predecessor', 'ensemble', 'heuristic', 'variant']
            and c['primary_arm'] == 'candidate' and c['primary_opponent'] == 'heuristic'
            and c['absolute_competence_score'] == .5 and c['bootstrap_draws'] == 10000
            and c['neural_nonregression_margin'] == .05 and c['fresh_final_families'] == 16,
            'Frozen primary/secondary/final scope required')
    require(c['teacher_collection_games_per_seed'] == 128 and c['teacher_max_samples'] == 4096
            and c['teacher_steps'] == 512 and c['teacher_batch'] == 64 and c['teacher_microbatch'] == 8
            and c['teacher_validation_modulus'] == 5, 'Bounded new training-state supervision required')
    require(c['device'] == 'cuda' and c['maximum_cuda_processes'] == 2 and c['maximum_boundaries'] == 512
            and c['evaluation_chunk_games'] == 32 and c['wall_seconds'] == 43200
            and c['cpu_seconds'] == 86400 and c['rss_bytes'] == 8*2**30
            and c['gpu_reserved_bytes'] == 4*2**30 and c['output_bytes'] == 24*2**30,
            'Unchanged hard execution caps required')
    return c


def treatment_rows(rows, arm, c):
    require(arm in c['arms'], 'Unknown competence training arm')
    result = []
    for row in rows:
        rng = random.Random(int(digest(['p3bt-mixture-v1', row['context_id']]), 16)); u = rng.random()
        mix = c['control_mix'] if arm == 'continuation' else c['candidate_mix']
        role = 'current' if u < mix['current'] else ('heuristic' if u < mix['current']+mix['heuristic']
                else f'{"legacy" if arm == "continuation" else "prior"}-{rng.randrange(3)}')
        result.append(dict(row, opponent=role))
    return result


def pool_document(parent, corpora, c):
    excluded = set(parent['pool']['previously_exposed_family_ids'])
    excluded.update(row['family_id'] for row in parent['pool']['teams'].values())
    used = set(excluded); fresh = []
    final = corpora['final']
    for team in sorted(final.team_ids, key=lambda t: (final.team(t)['family_id'], t)):
        data = final.team(team); family = data['family_id']
        if family in used or len({s['species'] for s in data['sets']}) != 6: continue
        try: final.runtime_team(team)
        except ValueError: continue
        fresh.append(team); used.add(family)
        if len(fresh) == c['fresh_final_families']: break
    require(len(fresh) == 16, 'Insufficient unexposed confirmation families')
    selected = {'train': parent['pool']['selected']['train'],
                'development': parent['pool']['selected']['development'], 'final': fresh}
    teams = {t: {'family_id': corpora[s].team(t)['family_id'], 'split': s, 'binding': corpora[s].binding(t)}
             for s, ids in selected.items() for t in ids}
    require(len({r['family_id'] for r in teams.values()}) == 56, 'Family split overlap')
    return {'schema': 'competence-reference-family-pool-v1', 'selected': selected, 'teams': teams,
            'corpora': parent['pool']['corpora'], 'previously_exposed_family_ids': sorted(excluded),
            'exposure_source': binding(PROPOSAL),
            'selection': 'First legal unique-species representative per unexposed sealed final family;metadata only',
            'native_training_teams': 3, 'reference_training_teams': 32}


def schedules(c, pool):
    result = {}
    for seed in c['training_seeds']:
        shared = contexts(seed, 'p3bt-primary', pool['selected']['train'], c['games_per_seed_arm'])
        result[str(seed)] = {arm: treatment_rows(shared, arm, c) for arm in c['arms']}
        result[str(seed)]['teacher-collection'] = treatment_rows(contexts(seed, 'p3bt-teacher-collection',
            pool['selected']['train'], c['teacher_collection_games_per_seed']), 'candidate', c)
        for split, key in (('train', 'train_contexts_per_family'),
                           ('development', 'development_contexts_per_family'), ('final', 'final_contexts_per_family')):
            result[str(seed)][split] = contexts(seed, 'p3bt-evaluation-'+split,
                pool['selected'][split], len(pool['selected'][split])*c[key])
    # Live arms intentionally share constructor/policy streams for matching.
    unique = [r for row in result.values() for key, rows in row.items() if key != 'candidate' for r in rows]
    require(len({r['context_id'] for r in unique}) == len(unique)
            and len({tuple(r['seed']) for r in unique}) == len(unique), 'Cross-phase RNG overlap')
    return result


def execution_counts(m, *, diagnostic=False):
    c = m['design']; n = 3; arms = 2
    if diagnostic:
        return {'validation_training_games': 768, 'recovery_replays': 384, 'evaluation_games': 1536,
                'initial_reference_controls': 256, 'learned_reference_controls': 96,
                'fresh_final_legality_games': 64, 'fixed_law_ablations': 192}
    e = sum(len(m['pool']['selected'][s])*c[k] for s, k in (
        ('train', 'train_contexts_per_family'), ('development', 'development_contexts_per_family'),
        ('final', 'final_contexts_per_family')))*len(c['evaluation_opponents'])*n
    return {'primary_training_games': n*arms*c['games_per_seed_arm'],
            'treatment_evaluation_games': arms*e, 'frozen_parent_evaluation_games': e,
            'frozen_warm_only_evaluation_games': e, 'recovery_replays': n*arms*64,
            'learned_reference_controls': n*arms*128*2, 'fixed_law_ablations': 192}


def budget(m):
    counts = execution_counts(m)
    return {'execution_counts': counts, 'post_launch_nominal_executions': sum(counts.values()),
            'preparation_teacher_state_games': 384,
            'total_package_nominal_executions': sum(counts.values())+384,
            'primary_ppo_updates': 288, 'maximum_primary_ppo_steps': 576, 'maximum_cold_replayed_ppo_steps': 12,
            'supervised_fits': 3, 'supervised_steps': 1536, 'passive_supervised_replay_steps': 1536,
            'independent_ancestries': 3,
            'correction_replay_policy': 'Producer+passive raw-reference replay of every corrected complete game;recovery once;zero additional statistical credit;within unchanged caps'}


def source_names(parent):
    names = set(parent['sources']) | {CONFIG}
    for folder in ('src/doubles/selfplay', 'tests/selfplay', 'scripts'):
        names |= {p.relative_to(ROOT).as_posix() for p in (ROOT/folder).glob('*competence*.py')}
    return import_closure(ROOT, names)


def prepare(out, run_id, dataset, decision):
    parent, result, corpora = historical_assets(); c = validate(archive.strict_json(ROOT/CONFIG))
    diagnosis = archive.manifest(DIAGNOSIS); audit = archive.manifest(DIAGNOSIS_AUDIT)
    require(diagnosis['passed'] is audit['passed'] is True and audit['diagnosis'] == binding(DIAGNOSIS),
            'Completed bounded attribution and passive audit required')
    choice = archive.manifest(decision)
    require(choice['schema'] == 'competence-development-decision-v1' and choice['diagnosis'] == binding(DIAGNOSIS)
            and choice['audit'] == binding(DIAGNOSIS_AUDIT) and choice['configuration'] == binding(ROOT/CONFIG)
            and choice['final_scores_used'] is False, 'Development-only configuration decision required')
    require(re.fullmatch('[a-f0-9]{32}', run_id), 'Fresh canonical run identity required')
    pool = pool_document(parent, corpora, c); out = fresh_output(Path(out)); out.mkdir()
    rows = schedules(c, pool); write_json(out/'schedule.json', rows)
    parents = []
    for seed in c['parent_seeds']:
        ck, _ = saved_state(parent, result, seed, 'final')
        from .competence_assets import checkpoint_path
        parents.append({'seed': seed, 'checkpoint': binding(checkpoint_path(seed, 'final')),
                        'parameters': ck['versions']['learner'], 'ppo_steps': 304})
    sources = {n: file_hash(ROOT/n) for n in sorted(source_names(parent))}
    require(all(sources[n] == h for n, h in parent['sources'].items()), 'Preserve all388 accepted P3BS sources')
    for name in sources:
        p = out/'source'/name; p.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(ROOT/name, p)
    canonical = ROOT/'tmp/selfplay-competence-runs'/run_id
    m = {'schema': 'typed-competence-proposal-v1', 'run_id': run_id, 'canonical_output': str(canonical),
         'claim': str(canonical.parent/(run_id+'.claim.json')), 'format_id': REGULATION.doubles_format,
         'launch_capture_folder': str(ROOT/'tmp/selfplay-p3bt-start-01/long-cli'),
         'completion_output': str(ROOT/'tmp/selfplay-p3bt-long-final-release-01'),
         'design': c, 'pool': pool, 'parent_proposal': binding(PROPOSAL), 'parent_final': binding(FINAL),
         'parent_review': binding(REVIEW), 'parent_checkpoints': parents,
         'sources': sources, 'source_digest': digest(sources), 'preserved_sources': parent['sources'],
         'diagnosis': binding(DIAGNOSIS), 'diagnosis_audit': binding(DIAGNOSIS_AUDIT),
         'development_decision': binding(Path(decision)), 'dataset': binding(Path(dataset)),
         'schedule': binding(out/'schedule.json'), 'request_correction_contract': dict(CORRECTION_CONTRACT),
         'representation_contract': parent['representation_contract'],
         **{k: parent[k] for k in ('build', 'dex', 'learner', 'vocabulary')},
         'runtime': runtime_fingerprint(c), 'launch_approved': False,
         'native_training_teams': 3, 'reference_training_teams': 32, 'competitive_strength_claim': False}
    m['budget'] = budget(m)
    from .competence_supervision import checked_labels
    checked_labels(dataset, m)
    return seal(out, m)


def load(path, sha):
    path = archive.checked({'path': str(Path(path).resolve()), 'sha256': sha}); m = archive.manifest(path)
    require(m['schema'] == 'typed-competence-proposal-v1' and m['format_id'] == REGULATION.doubles_format,
            'Competence proposal/regulation drift')
    validate(m['design']); source_guard(m); parent, result, corpora = historical_assets()
    require(m['launch_approved'] is False and m['native_training_teams'] == 3
            and m['reference_training_teams'] == 32 and m['competitive_strength_claim'] is False,
            'A competence proposal cannot change admission or assert strength')
    require(m['parent_proposal'] == binding(PROPOSAL) and m['parent_final'] == binding(FINAL)
            and m['parent_review'] == binding(REVIEW) and m['preserved_sources'] == parent['sources']
            and set(m['sources']) == source_names(parent), 'Exact accepted source/parent lineage required')
    require(m['pool'] == pool_document(parent, corpora, m['design']) and m['budget'] == budget(m)
            and archive.strict_json(archive.checked(m['schedule'])) == schedules(m['design'], m['pool']),
            'Competence schedule/exposure/budget drift')
    for key in ('build', 'dex', 'learner', 'vocabulary', 'representation_contract'):
        require(m[key] == parent[key], 'Unapproved representation/build change: '+key)
    for row in m['parent_checkpoints']:
        ck, _ = saved_state(parent, result, row['seed'], 'final')
        from .competence_assets import checkpoint_path
        require(row == {'seed': row['seed'], 'checkpoint': binding(checkpoint_path(row['seed'], 'final')),
                        'parameters': ck['versions']['learner'], 'ppo_steps': 304}, 'Inherited endpoint drift')
    require([r['seed'] for r in m['parent_checkpoints']] == m['design']['parent_seeds'], 'Ancestry order changed')
    require(m['request_correction_contract'] == CORRECTION_CONTRACT, 'Correction learning law drift')
    canonical = ROOT/'tmp/selfplay-competence-runs'/m['run_id']
    require(re.fullmatch('[a-f0-9]{32}', m['run_id']) and Path(m['canonical_output']) == canonical
            and Path(m['claim']) == canonical.parent/(m['run_id']+'.claim.json'), 'Canonical competence identity drift')
    require(m['launch_capture_folder'] == str(ROOT/'tmp/selfplay-p3bt-start-01/long-cli')
            and m['completion_output'] == str(ROOT/'tmp/selfplay-p3bt-long-final-release-01'),
            'Once-only launcher/completion paths changed')
    for key in ('diagnosis', 'diagnosis_audit', 'development_decision', 'dataset'): archive.checked(m[key])
    return m, parent, result, corpora


def accepted(m, pin, review):
    r = archive.manifest(archive.checked(review))
    require(r['schema'] == 'independent-competence-integration-v1' and r['accepted'] is True
            and r['proposal'] == pin and r['source_digest'] == m['source_digest']
            and r['budget'] == m['budget'] and r['parent_optimizer_migration_accepted'] is True
            and r['teacher_lineage_accepted'] is True and r['warm_only_comparison_accepted'] is True
            and r['fresh_evaluation_only_team_ids'] == m['pool']['selected']['final']
            and r['native_widening_allowed'] is False, 'Complete separate competence integration review required')
    d = archive.manifest(archive.checked(r['diagnostic'])); v = archive.manifest(archive.checked(r['audit']))
    require(d['passed'] is v['passed'] is True and d['proposal'] == v['proposal'] == pin
            and v['diagnostic'] == r['diagnostic'] and d['counts'] == v['counts'] == execution_counts(m, diagnostic=True)
            and v['verified_ppo_updates'] == 12 and v['verified_supervised_replays'] == 3
            and v['verified_cold_recoveries'] == 6 and v['corrected_learner_gae_controls'] == 24
            and d['fresh_final_learned_scores_inspected'] is False, 'Full exact competence diagnostic/audit gates required')
    archive.checked(r['report']); return r


def authority(path, sha, review, approval, out):
    m, parent, result, corpora = load(path, sha); accepted(m, binding(Path(path)), review)
    r = archive.manifest(archive.checked(approval))
    require(r['schema'] == 'human-competence-launch-approval-v1' and r['launch_approved'] is True
            and r['proposal'] == binding(Path(path)) and r['integration'] == review
            and r['budget'] == m['budget'] and r['source_digest'] == m['source_digest']
            and r['run_id'] == m['run_id'] and r['canonical_output'] == m['canonical_output']
            and Path(out).resolve() == Path(m['canonical_output']), 'Separate exact-run human launch grant required')
    require(runtime_fingerprint(m['design']) == m['runtime'], 'Execution environment drift')
    return m, parent, result, corpora


class CompetencePool(TacticalPool):
    def __init__(self, m, pin, corpora, *, purpose='train', review=None, optimized=True):
        if review is not None: accepted(m, pin, review)
        super().__init__(m, pin, corpora, purpose=purpose, optimized=optimized)
        self.admitted = review is not None
