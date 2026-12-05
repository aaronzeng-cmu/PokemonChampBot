"""Contract, source preservation, actor privacy, soft-label and objective controls."""
import copy
import json
from pathlib import Path
from dataclasses import replace
import random
import numpy as np
import pytest
import torch
from src.doubles.selfplay import archival_contract as a
from src.doubles.selfplay import tactical_protocol as protocol
from src.doubles.selfplay.tactical_teacher import TacticalTeacher, label
from src.doubles.selfplay.tactical_supervision import episode_partition, pack_labels, supervised_step, warm_start, TeacherSample
from src.doubles.selfplay.tactical_learning import TacticalPopulation, ArgmaxBank
from src.doubles.selfplay.diverse_coordinates import relabel, canonical
from src.doubles.selfplay.coordinate_policy import CoordinateModel
from src.doubles.selfplay.smoke_model import from_json, parameter_hash, seed_runtime
from src.doubles.selfplay.smoke_ppo import state_hash, Sample
from src.doubles.selfplay.provenance import canonical_bytes, file_hash, digest
from src.doubles.selfplay.rollout_storage import read
from src.doubles.selfplay.batched_pilot import optimizer_for
from src.doubles.selfplay.restricted_capability import ROOT


@pytest.fixture(scope='module')
def assets():
    base = a.envelope(ROOT/protocol.BASE); dex = a.strict_json(Path(base['dex']['path']))
    actors = []
    for round_, id_ in ((0, 0), (0, 63), (1, 64), (1, 127)):
        p = ROOT/protocol.BASE_RESULT/'2026102801'/f'round-{round_}/games'
        records = a.strict_json(p/'games.json'); r = next(r for r in records if r['id'] == id_)
        g = read(p/r['file'], r['storage']['sha256'])
        for side in (0, 1):
            for phase in ('preview', 'move'):
                actors.append(from_json(next(t['actor'] for t in g['trajectories'][side] if t['phase'] == phase)))
    return base, dex, actors


@pytest.mark.parametrize('index', range(16))
@pytest.mark.parametrize('permutation_seed', range(3))
def test_full_soft_distribution_and_coordinate_mapping(assets, index, permutation_seed):
    _, dex, actors = assets; t = TacticalTeacher(dex); actor = actors[index]
    rng = random.Random(permutation_seed); order = tuple(rng.sample(range(6), 6))
    other = relabel(actor, roster=order, opponent_preview=order,
        ally=(1, 0) if actor.phase != 'preview' else (0, 1), foe=(1, 0) if actor.phase != 'preview' else (0, 1))
    x, y = label(actor, t), label(other, t)
    assert abs(sum(x['target_original'])-1) < 1e-12
    assert np.allclose(x['target_original'], y['target_original'], atol=1e-12)
    assert np.allclose(x['target_canonical'], y['target_canonical'], atol=1e-12)
    assert x['ppo_credit'] == 0 and x['objective'] == 'separate-supervised-cross-entropy'
    scores = t.scores(actor)
    for score in set(scores):
        assert np.ptp(np.asarray(x['target_original'])[scores == score]) < 1e-12
    d = t.decision(actor)
    assert 0 <= d.candidate < len(x['target_original']) and d.log_probability == d.value == 0


@pytest.mark.parametrize('index', (1, 3, 5, 7, 9, 11, 13, 15))
def test_unknown_foe_ability_payload_is_not_teacher_truth(assets, index):
    _, dex, actors = assets; t = TacticalTeacher(dex); raw = actors[index].as_json()
    c = json.loads(bytes(raw['observation']['context'])); keys = [k for k, v in c['public']['creatures'].items() if v['side'] == 'foe']
    for k in keys: c['public']['creatures'][k]['ability'] = {'known': False, 'value': 'Levitate'}
    raw['observation']['context'] = list(canonical_bytes(c)); before = t.targets(from_json(raw))
    for k in keys: c['public']['creatures'][k]['ability']['value'] = 'Flash Fire'
    raw['observation']['context'] = list(canonical_bytes(c))
    assert np.array_equal(before, t.targets(from_json(raw)))


def test_static_immunities_and_new_teacher_are_separately_named(assets):
    _, dex, _ = assets; t = TacticalTeacher(dex); v = TacticalTeacher(dex, conservative=True)
    assert t.effectiveness('Electric', ('Ground',)) == 0
    assert t.effectiveness('Ground', ('Water',), 'levitate') == 0
    assert t.effectiveness('Water', ('Fire',)) == 2
    assert t.version != v.version and 'public-tactical' in t.version


@pytest.mark.parametrize('key,value', [('launch_approved', True), ('arms', ['teacher-mixed']), ('games_per_seed_arm', 4096),
    ('epochs', 4), ('minimum_useful_paired_gain', .01), ('primary_arm', 'control'), ('fresh_final_families', 15),
    ('teacher_steps', 1000), ('teacher_source_rounds', [1]), ('microbatch', 32), ('pool_width', 100),
    ('mix', {'current': 1.}), ('evaluation_opponents', ['uniform']), ('device', 'invalid'), ('maximum_cuda_processes', 3)])
def test_tactical_contract_rejects_drift(key, value):
    c = a.strict_json(ROOT/protocol.CONFIG); c[key] = value
    with pytest.raises(ValueError): protocol.validate(c)


def test_matched_exposure_independent_streams_and_identical_mixture_allocations():
    c = a.strict_json(ROOT/protocol.CONFIG)
    pool = {'selected': {'train': list(range(32)), 'development': list(range(8)), 'final': list(range(16))}}
    rows = protocol.schedules(c, pool)
    from collections import Counter
    for seed, phases in rows.items():
        exposure = []
        for arm in c['arms']:
            part = phases[arm]
            exposure.append(Counter((r['teams'][r['learner_side']], r['mode'], r['learner_side']) for r in part))
        assert exposure[0] == exposure[1] == exposure[2] == exposure[3] and set(exposure[0].values()) == {12}
        assert [r['opponent'] for r in phases['mixed']] == [r['opponent'] for r in phases['teacher-mixed']] == [r['opponent'] for r in phases['typed-teacher-mixed']]
        assert all(r['opponent'] == 'current' for r in phases['control'])
        assert {'current', 'heuristic'} <= {r['opponent'] for r in phases['mixed']}
        assert set(r['context_id'] for r in phases['control']).isdisjoint(r['context_id'] for r in phases['mixed'])
    b = protocol.budget(c, pool)
    assert b['primary_training_games'] == 18432 and b['maximum_primary_ppo_steps'] == 576
    assert b['maximum_supervised_steps'] == 3072 and b['shared_baseline_evaluation_games'] == 4992
    assert b['total_backend_executions'] == 47424
    assert sum(protocol.diagnostic_counts().values()) == 4928


def test_source_basis_preserved_and_new_controller_is_in_closure(assets):
    base, _, _ = assets
    assert len(base['sources']) == 360 and all(file_hash(ROOT/n) == sha for n, sha in base['sources'].items())
    names = protocol.source_names(base)
    assert set(base['sources']) < names
    assert {'src/doubles/selfplay/tactical_host.py', 'src/doubles/selfplay/tactical_supervision.py',
        'src/doubles/selfplay/tactical_campaign.py', 'scripts/selfplay_tactical_learning.py',
        'tests/selfplay/test_tactical_learning.py'} <= names


def teacher_rows(assets):
    _, dex, actors = assets; t = TacticalTeacher(dex); result = []
    for i, actor in enumerate(actors):
        r = label(actor, t); r.update(episode_id=f'episode-{i}', partition='validation' if i % 4 == 0 else 'train', source={'purpose': 'train'})
        result.append(r)
    return result


@pytest.mark.parametrize('value', (-.1, float('nan'), 2.))
def test_invalid_soft_target_rejected(assets, value):
    base, _, _ = assets; rows = teacher_rows(assets); rows[0]['target_canonical'][0] = value
    with pytest.raises(ValueError): pack_labels(rows, base['learner']['model'])


def test_supervision_is_separate_from_ppo_and_preserves_ppo_moments(assets):
    base, _, _ = assets; seed_runtime(318)
    model = CoordinateModel(base['learner']['model'], base['vocabulary']).eval()
    samples = pack_labels(teacher_rows(assets), base['learner']['model'])
    ppo = optimizer_for(model, base['learner'])
    for p in model.parameters(): p.grad = torch.ones_like(p)*.001
    ppo.step(); ppo.zero_grad(set_to_none=True); before = state_hash(ppo.state_dict())
    optimizer = optimizer_for(model, base['learner']); c = a.strict_json(ROOT/protocol.CONFIG)
    weights = parameter_hash(model); r = warm_start(model, optimizer, samples, c, steps=1)
    assert parameter_hash(model) != weights and state_hash(ppo.state_dict()) == before
    assert r['ppo_samples'] == 0 and r['new_training_games'] == 0 and not r['value_labels_used']
    assert r['optimizer_steps'] == 1 and r['pre']['validation']['samples'] > 0
    with pytest.raises(ValueError): supervised_step(model, optimizer, [s for s in samples if s.partition == 'validation'], c)
    with pytest.raises(ValueError): supervised_step(model, optimizer, [object()], c)
    with pytest.raises(ValueError): warm_start(model, optimizer, samples+[replace(samples[0], partition='train')], c, steps=1)


def test_teacher_episode_split_is_stable_not_action_wise():
    assert len({episode_partition('one-game', 123, 5) for _ in range(100)}) == 1
    assert {episode_partition(str(i), 123, 5) for i in range(100)} == {'train', 'validation'}


def test_argmax_is_a_different_evaluation_law_without_rng_consumption(assets):
    base, dex, actors = assets; seed_runtime(21)
    model = CoordinateModel(base['learner']['model'], base['vocabulary']).eval(); rows = [{'id': 0, 'policy_seeds': [51, 52], 'learner_side': 1, 'opponent': 'heuristic'}]
    pop = TacticalPopulation({'learner': model}, rows, 4, dex, deterministic=True)
    bank = pop.banks['learner']; before = bank.generators[(0, 1)].get_state().clone()
    d = pop.select_many([((0, 1), actors[1])])[(0, 1)]
    assert d.log_probability == 0 and d.version.startswith('canonical-argmax-evaluation-v1:')
    assert torch.equal(before, bank.generators[(0, 1)].get_state())
    again = pop.select_many([((0, 1), actors[1])])[(0, 1)]
    assert d == again

@pytest.mark.parametrize('ability,move,expected,factor', [
    ('liquidvoice','hypervoice','Water',1.),('liquidvoice','surf','Water',1.),
    ('aerilate','hypervoice','Flying',4915/4096),('pixilate','hypervoice','Fairy',4915/4096),
    ('refrigerate','hypervoice','Ice',4915/4096),('galvanize','hypervoice','Electric',4915/4096),
    ('dragonize','hypervoice','Dragon',4915/4096),('normalize','thunderbolt','Normal',4915/4096),
    ('aerilate','weatherball','Normal',1.),('normalize','weatherball','Normal',1.),
    ('pressure','hypervoice','Normal',1.)])
def test_disclosed_type_conversion_matches_pinned_champions_callbacks(assets, ability, move, expected, factor):
    import subprocess,shutil
    base,dex,_=assets;teacher=TacticalTeacher(dex)
    assert teacher.move_type(teacher.moves[move],ability)==(expected,factor)
    engine=Path(a.strict_json(Path(base['build']['path']))['engine_root'])
    source=r"""const {Dex}=require(process.argv[1]+'/dist/sim');const dex=Dex.forFormat(process.argv[4]);
const ability=dex.abilities.get(process.argv[2]),move=Object.assign({},dex.moves.get(process.argv[3]));
const fake={effect:ability,activeMove:null,chainModify:x=>Array.isArray(x)?x[0]/x[1]:x};
if(ability.onModifyType)ability.onModifyType.call(fake,move,{volatiles:{},terastallized:false});
const boost=ability.onBasePower?ability.onBasePower.call(fake,1,{},null,move):undefined;
process.stdout.write(JSON.stringify([move.type,boost===undefined?1:boost]));"""
    result=subprocess.run([shutil.which('node'),'-e',source,str(engine),ability,move,base['format_id']],check=True,capture_output=True,text=True,timeout=15)
    assert json.loads(result.stdout)==[expected,factor]


def test_known_own_mega_form_and_current_public_types_are_used(assets):
    _,dex,actors=assets;teacher=TacticalTeacher(dex);row=actors[0].observation['own'][0].copy()
    species={r['id']:r['numeric_id'] for r in dex['species']};items={r['id']:r['numeric_id'] for r in dex['items']}
    abilities={r['id']:r['numeric_id'] for r in dex['abilities']}
    row[0]=species['salamence'];row[1]=items['salamencite'];row[2]=abilities['intimidate']
    assert teacher.attack_profile(row,('Water',),'none')==(('Water',),'intimidate')
    types,ability=teacher.attack_profile(row,('Water',),'mega')
    assert types==('Dragon','Flying') and ability=='aerilate'
    assert teacher.move_type(teacher.moves['hypervoice'],ability)==('Flying',4915/4096)
    assert teacher.effectiveness('Normal',('Ghost',),'','scrappy','tackle')==1
    assert teacher.effectiveness('Ground',('Water',),'levitate','moldbreaker','earthquake')==1
    assert teacher.effectiveness('Normal',('Ghost',),'','','struggle')==1
    assert teacher.effectiveness('Ground',('Steel',),'eartheater','','thousandarrows')==0
    assert teacher.effectiveness('Ice',('Water','Dragon'),'','','freezedry')==4
