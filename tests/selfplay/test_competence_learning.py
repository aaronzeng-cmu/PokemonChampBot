"""P3BT must preserve pairing, stage attribution and fresh confirmation scope."""
import pytest
import copy
from pathlib import Path
from src.doubles.selfplay import archival_contract as archive
from src.doubles.selfplay.restricted_capability import ROOT
from src.doubles.selfplay.competence_diagnosis import schedule, summarize, STAGES, OPPONENTS
from src.doubles.selfplay import competence_protocol as protocol
from src.doubles.selfplay.competence_statistics import statistics


def fixture_design():
    return {'design': {'training_seeds': [2026103001, 2026103002, 2026103003]},
            'pool': {'selected': {'train': [f't{i}' for i in range(32)],
                                  'development': [f'd{i}' for i in range(8)],
                                  'final': [f'f{i}' for i in range(16)]}}}


def test_attribution_uses_training_development_all_strata_and_distinct_streams():
    m = fixture_design(); s = schedule(m); all_rows = []
    for by_split in s.values():
        assert set(by_split) == {'train', 'development'}
        for rows in by_split.values():
            assert len(rows) == 32
            assert {(r['mode'], r['learner_side']) for r in rows} == {
                ('cts', 0), ('cts', 1), ('ots', 0), ('ots', 1)}
            assert {r['teams'][r['learner_side']] for r in rows} == set(range(8))
            all_rows += rows
    assert len({r['context_id'] for r in all_rows}) == len(all_rows)
    assert len({tuple(r['seed']) for r in all_rows}) == len(all_rows)


def test_attribution_rejects_partial_and_duplicate_endpoint_records():
    with pytest.raises(ValueError, match='Duplicate/missing'):
        summarize([])
    r = {'seed': 1, 'arm': 'pre-fit', 'phase': 'train', 'opponent': 'heuristic', 'context_id': 'same'}
    with pytest.raises(ValueError, match='Duplicate/missing'):
        summarize([r]*1728)


def config():
    return archive.strict_json(ROOT/'config/selfplay/competence_learning.json')


def pool():
    selected = {s: [s+str(i) for i in range(n)] for s, n in [('train', 32), ('development', 8), ('final', 16)]}
    return {'selected': selected, 'teams': {t: {'family_id': t+'-family', 'split': s}
            for s, ids in selected.items() for t in ids}}


def test_exact_two_arm_work_and_supervised_allocation():
    c = protocol.validate(config()); m = {'design': c, 'pool': pool()}; budget = protocol.budget(m)
    assert budget['post_launch_nominal_executions'] == 40512
    assert budget['total_package_nominal_executions'] == 40896
    assert budget['execution_counts']['primary_training_games'] == 18432
    assert budget['execution_counts']['frozen_warm_only_evaluation_games'] == 4992
    assert budget['primary_ppo_updates'] == 288 and budget['maximum_primary_ppo_steps'] == 576
    assert budget['maximum_cold_replayed_ppo_steps'] == 12
    assert budget['supervised_steps'] == budget['passive_supervised_replay_steps'] == 1536
    assert sum(protocol.execution_counts(m, diagnostic=True).values()) == 3296


@pytest.mark.parametrize('key,value', [('launch_approved', True), ('games_per_seed_arm', 4096),
    ('teacher_steps', 1024), ('wall_seconds', 50000), ('output_bytes', 25*2**30),
    ('primary_opponent', 'variant'), ('variant_is_training_opponent', True),
    ('arms', ['candidate']), ('parent_seeds', [2026103001]*3)])
def test_no_silent_design_caps_or_endpoint_mutation(key, value):
    c = config(); c[key] = value
    with pytest.raises(ValueError): protocol.validate(c)


def test_training_matching_and_frozen_opponents_have_distinct_phase_streams():
    c = config(); s = protocol.schedules(c, pool()); phases = []
    for seed in c['training_seeds']:
        rows = s[str(seed)]; a, b = rows['continuation'], rows['candidate']
        assert [{k: v for k, v in r.items() if k != 'opponent'} for r in a] == [
                {k: v for k, v in r.items() if k != 'opponent'} for r in b]
        assert {r['opponent'] for r in a} == {'current', 'heuristic', 'legacy-0', 'legacy-1', 'legacy-2'}
        assert {r['opponent'] for r in b} == {'current', 'heuristic', 'prior-0', 'prior-1', 'prior-2'}
        assert all(r['opponent'] != 'variant' for r in a+b+rows['teacher-collection'])
        phases += [r for key, part in rows.items() if key != 'candidate' for r in part]
    assert len({r['context_id'] for r in phases}) == len(phases)
    assert len({tuple(r['seed']) for r in phases}) == len(phases)


def test_unknown_arm_is_rejected():
    with pytest.raises(ValueError, match='Unknown competence'):
        protocol.treatment_rows([], 'warm-only', config())


def test_primary_statistics_reject_missing_duplicate_and_foreign_rows():
    m = {'design': config(), 'pool': pool()}; s = protocol.schedules(m['design'], m['pool'])
    with pytest.raises(ValueError, match='Missing competence'):
        statistics([], m, s)
    row = {'seed': 1, 'arm': 'candidate', 'phase': 'final', 'opponent': 'heuristic', 'context_id': 'x'}
    with pytest.raises(ValueError, match='Duplicate competence'):
        statistics([row, row], m, s)


def test_old_acceptance_and_human_grants_are_not_new_authority(monkeypatch):
    monkeypatch.setattr(protocol.archive, 'checked', lambda x: Path('old'))
    monkeypatch.setattr(protocol.archive, 'manifest', lambda x: {'schema': 'independent-tactical-learning-integration-v1'})
    with pytest.raises(ValueError, match='Complete separate competence'):
        protocol.accepted({}, {}, {})


def test_primary_is_strict_absolute_threshold_and_warm_only_is_secondary(monkeypatch):
    c = config(); p = pool(); m = {'design': c, 'pool': p}; s = protocol.schedules(c, p); records = []
    for seed in c['training_seeds']:
        for split in ('train', 'development', 'final'):
            for arm in c['evaluation_policies']:
                for opponent in c['evaluation_opponents']:
                    for row in s[str(seed)][split]:
                        records.append(dict(row, seed=seed, arm=arm, phase=split, opponent=opponent,
                            selected_opponent=f'prior-{row["ensemble_member"] % 3}' if opponent == 'ensemble' else opponent,
                            families=[p['teams'][p['selected'][split][i]]['family_id'] for i in row['teams']],
                            law='stochastic-v1', reward=1))
    import src.doubles.selfplay.competence_statistics as cs
    def interval(part, **kwargs):
        return {'mean': .8, 'lower95': .5, 'upper95': .9}
    monkeypatch.setattr(cs, 'crossed_interval', interval)
    result = statistics(records, m, s)
    assert result['primary']['verdict'] == 'inconclusive'
    assert 'paired:candidate-vs-warm-only:heuristic' in result
    assert result['competitive_strength_claim'] is False
    bad = copy.deepcopy(records); bad[0]['law'] = 'canonical-argmax-evaluation-v1'
    with pytest.raises(ValueError, match='action-law drift'): statistics(bad, m, s)


def test_refreshed_supervision_keeps_actual_inherited_typed_adam_moments():
    from src.doubles.selfplay.competence_assets import stage_models, RESULT, PROPOSAL
    from src.doubles.selfplay.competence_supervision import fit
    from src.doubles.selfplay.tactical_supervision import pack_labels
    from src.doubles.selfplay.rollout_storage import loads
    from src.doubles.selfplay.smoke_model import parameter_hash
    from src.doubles.selfplay.smoke_ppo import state_hash
    from src.doubles.selfplay.tactical_model import optimizer_boundary
    m = copy.deepcopy(archive.envelope(PROPOSAL)); m['design']['device'] = 'cpu'
    m['design'].update(teacher_steps=1, teacher_batch=2, teacher_microbatch=1)
    historical = archive.envelope(RESULT/'run-manifest.json')
    models, optimizer, steps = stage_models(m, historical, 2026103001, 'final')
    assert steps == 304
    optimizer_boundary(optimizer, models['learner'], m['learner'], 304)
    data = archive.envelope(archive.checked(m['dataset']))
    labels = copy.deepcopy(loads(archive.checked(data['chunks'][0]).read_bytes())[:2])
    for i, row in enumerate(labels): row.update(episode_id=f'unit-{i}', partition=('train', 'validation')[i])
    samples = pack_labels(labels, m['learner']['model'])
    before = state_hash(optimizer.state_dict()); parameters = parameter_hash(models['learner'])
    metrics, supervised_optimizer = fit(models, optimizer, m, samples)
    assert metrics['optimizer_steps'] == 1 and metrics['ppo_samples'] == 0
    assert before == state_hash(optimizer.state_dict())
    assert parameters != parameter_hash(models['learner'])
    optimizer_boundary(optimizer, models['learner'], m['learner'], 304)
    assert supervised_optimizer is not optimizer


def test_candidate_saved_warm_boundary_replays_with_actual_postfit_model(tmp_path, monkeypatch):
    from src.doubles.selfplay import competence_learning as learning
    from src.doubles.selfplay.competence_assets import stage_models, RESULT, PROPOSAL
    from src.doubles.selfplay.tactical_supervision import pack_labels
    from src.doubles.selfplay.rollout_storage import loads
    from src.doubles.selfplay.smoke_model import parameter_hash
    from src.doubles.selfplay.provenance import digest, file_hash
    historical_m = copy.deepcopy(archive.envelope(PROPOSAL)); historical_m['design']['device'] = 'cpu'
    historical = archive.envelope(RESULT/'run-manifest.json')
    m = copy.deepcopy(historical_m); m['design'] = dict(config(), device='cpu', teacher_steps=1, teacher_batch=2, teacher_microbatch=1)
    m['parent_checkpoints'] = [{'seed': 2026103001, 'parameters': 'test-inherited'}]
    name = 'src/doubles/selfplay/competence_learning.py'; m['sources'] = {name: file_hash(ROOT/name)}
    m['source_digest'] = digest(m['sources'])
    data = archive.envelope(archive.checked(m['dataset']))
    labels = copy.deepcopy(loads(archive.checked(data['chunks'][0]).read_bytes())[:2])
    for i, row in enumerate(labels): row.update(episode_id=f'warm-unit-{i}', partition=('train', 'validation')[i])
    samples = pack_labels(labels, m['learner']['model'])
    def init(*args): return stage_models(historical_m, historical, 2026103001, 'final')
    monkeypatch.setattr(learning, 'initialize', init)
    models, opt, _ = init(); folder = tmp_path/'new-warm'
    learning.warm(folder, m, PROPOSAL, 2026110101, models, opt, samples, diagnostic=True)
    after = parameter_hash(models['learner'])
    replay, _, receipt = learning.audit_warm(folder, m, PROPOSAL, 2026110101, historical_m, historical, samples, diagnostic=True)
    assert receipt['exact_replay'] is True and receipt['teacher_steps'] == 1 and receipt['ppo_steps'] == 0
    assert parameter_hash(replay['learner']) == after


def test_descriptive_family_outcomes_keep_ownership_and_sample_counts_separate():
    from src.doubles.selfplay.competence_statistics import family_outcomes
    base = {'seed': 1, 'arm': 'candidate', 'phase': 'final', 'opponent': 'heuristic',
            'learner_side': 1, 'families': ['opposing-family', 'own-family']}
    report = family_outcomes([dict(base, reward=1), dict(base, reward=0), dict(base, reward=-1)])
    assert len(report['rows']) == 2
    for row in report['rows']:
        assert row['games'] == 3 and row['score'] == .5
        assert row['family'] == row['ownership']+'-family'


@pytest.mark.parametrize('script', ['launch_competence_once.py', 'complete_competence_once.py', 'competence_progress.py'])
def test_operational_helpers_are_import_safe(script):
    import runpy
    values = runpy.run_path(str(ROOT/'scripts'/script), run_name='p3bt-helper-import-test')
    assert callable(values['main'])


def test_population_construction_cannot_replace_the_learners_inherited_rng():
    from src.doubles.selfplay.competence_assets import RESULT, PROPOSAL, saved_state
    from src.doubles.selfplay.competence_learning import initialize
    from src.doubles.selfplay.smoke_ppo import rng_state, state_hash
    parent = copy.deepcopy(archive.envelope(PROPOSAL)); parent['design']['device'] = 'cpu'
    m = copy.deepcopy(parent); m['design'] = dict(config(), device='cpu')
    historical = archive.envelope(RESULT/'run-manifest.json')
    _, expected = saved_state(parent, historical, 2026103001, 'final')
    _, _, steps = initialize(m, parent, historical, 2026110101)
    assert steps == 304 and state_hash(rng_state()) == state_hash(expected['rng'])
