"""Actual P3AL overlap and strict rejection of missing/false owned effects."""
import copy
import json
from pathlib import Path
import subprocess

import pytest

from src.doubles.selfplay.effects_statistics import application

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / 'tests/fixtures/selfplay_effects/parting_shot_overlap.json'
NODE = """
const fs=require('node:fs');
const {applicationWindow}=require('./scripts/selfplay_effects_state');
const p=JSON.parse(fs.readFileSync(0,'utf8')),before=JSON.stringify(p.log);
const result=applicationWindow(p.log,p.start,p.end);
if(JSON.stringify(p.log)!==before)throw Error('Observer mutated protocol');
process.stdout.write(JSON.stringify(result));
"""


@pytest.fixture
def event():
    return json.loads(FIXTURE.read_text(encoding='utf-8'))['event']


def window(lines):
    run = subprocess.run(['node', '-e', NODE], cwd=ROOT, capture_output=True,
        text=True, input=json.dumps({'log': ['prior log', *lines, 'outside range'],
                                    'start': 1, 'end': len(lines) + 1}), timeout=20)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def scoped(event):
    result = copy.deepcopy(event)
    result['application'].update(window(event['application']['lines']))
    return result


def design():
    return json.loads((ROOT / 'config/selfplay/effects_statistics.json').read_text())


def test_original_failed_moonblast_followed_by_parting_shot_is_reproduced(event):
    original = copy.deepcopy(event)
    assert event['result'] == 18 and event['move']['secondaries'] == [{'chance': 10}]
    with pytest.raises(ValueError, match='actual=1 expected=0 ordinal=326'):
        application(event, design())
    fixed = scoped(event)
    assert fixed['application']['lines'] == []
    assert fixed['application']['raw_lines'] == original['application']['lines']
    assert fixed['application']['scope']['stop'] == 'move'
    assert application(fixed, design())['success'] == 0
    assert event == original


def test_successful_secondary_preserves_own_drop_and_excludes_later_drop(event):
    event['result'] = 1
    event['application']['lines'].insert(0, '|-unboost|p2b: r2|spa|1')
    fixed = scoped(event)
    assert fixed['application']['lines'] == ['|-unboost|p2b: r2|spa|1']
    assert application(fixed, design())['success'] == 1


def test_later_parting_shot_cannot_cover_up_missing_successful_secondary(event):
    event['result'] = 1
    with pytest.raises(ValueError, match='actual=0 expected=1'):
        application(scoped(event), design())


def test_false_owned_drop_still_rejects_even_with_a_later_action(event):
    event['application']['lines'].insert(0, '|-unboost|p2b: r2|spa|1')
    with pytest.raises(ValueError, match='actual=1 expected=0'):
        application(scoped(event), design())


def test_duplicate_owned_markers_are_not_deduplicated(event):
    event['result'] = 1
    event['application']['lines'][:0] = ['|-unboost|p2b: r2|spa|1'] * 2
    with pytest.raises(ValueError, match='actual=2 expected=1'):
        application(scoped(event), design())


def test_blocked_stat_cap_keeps_zero_change_and_rejects_a_false_drop(event):
    event['result'] = 1
    event['application']['before']['target']['boosts']['spa'] = -6
    event['application']['lines'].insert(0, '|-unboost|p2b: r2|spa|0')
    fixed = scoped(event)
    result = application(fixed, design())
    assert result['blocked'] == 'lower-stat-cap' and not result['eligible']
    fixed['application']['lines'].insert(0, '|-unboost|p2b: r2|spa|1')
    with pytest.raises(ValueError, match='actual=1 expected=0'):
        application(fixed, design())


@pytest.mark.parametrize('tag', ['move', 'switch', 'drag', 'replace', 'upkeep', 'turn', 'win', 'tie'])
def test_later_action_or_step_end_is_excluded_without_losing_raw_evidence(tag):
    lines = ['|-status|p1a: r0|par', f'|{tag}|p2b: r2', '|-status|p1a: r0|par']
    result = window(lines)
    assert result['lines'] == lines[:1] and result['raw_lines'] == lines
    assert result['scope'] == {'schema': 'action-delimited-application-v1',
        'start': 1, 'end': 2, 'raw_end': 4, 'stop': tag}


def test_private_split_and_faint_markers_are_not_new_actions():
    lines = ['|split|p2', '|-damage|p2b: r2|0 fnt', '|faint|p2b: r2', '|-unboost|p2a: r1|spa|1']
    assert window(lines)['lines'] == lines


@pytest.mark.parametrize('role,success', [('paralysis', True), ('paralysis', False),
                                       ('thaw', True), ('thaw', False),
                                       ('protect', True), ('protect', False),
                                       ('static', True), ('static', False)])
def test_status_and_protect_keep_their_own_markers_before_the_next_move(event, role, success):
    owner = event['application']['before']['source']
    owner['ident'] = 'p2b: r2'
    owner['status'] = {'paralysis': 'par', 'thaw': 'frz'}.get(role, '')
    owner['stall'] = 3
    event.update(role=role, call={'returned': success}, **{'from': 0, 'to': 3})
    if role == 'paralysis':
        lines = ['|cant|p2b: r2|par'] if success else []
    elif role == 'thaw':
        lines = ['|-curestatus|p2b: r2|frz'] if success else ['|cant|p2b: r2|frz']
    elif role == 'protect':
        lines = ['|-singleturn|p2b: r2|Protect'] if success else ['|-fail|p2b: r2']
    else:
        lines = ['|-status|p2b: r2|par'] if success else []
    event['application']['lines'] = [*lines, '|move|p1a: r5|Parting Shot|p2b: r2',
        '|cant|p2b: r2|par', '|cant|p2b: r2|frz', '|-curestatus|p2b: r2|frz',
        '|-singleturn|p2b: r2|Protect', '|-status|p2b: r2|par']
    assert application(scoped(event), design())['success'] == int(success)


def test_actual_drain_uses_scoped_windows_and_retains_context():
    # Exercise the wrapper with a deterministic observation-only Base, without
    # replacing randomness or mutating a battle in the real engine.
    script = """
const base=require.resolve('./scripts/selfplay_stochastic_state');let record;
require.cache[base]={id:base,filename:base,loaded:true,exports:{
 attachGen5(e,s,t,c,r){record=r;return {};},close(){},
 drain(){return [{word:5,channel:7,log_position:1}]}}};
const observer=require('./scripts/selfplay_effects_state');
const e={battle:{log:['prior','|-unboost|p2b: r2|spa|1','|move|p1a: r5|Parting Shot|p2b: r2','|-unboost|p2b: r2|spa|1'],queue:{willAct(){return true;}},field:{weather:'',terrain:''}}};
observer.attachGen5(e,null,null,null,()=>{});record(5);
const result=observer.drain(e);observer.close(e);
process.stdout.write(JSON.stringify(result));
"""
    run = subprocess.run(['node', '-e', script], cwd=ROOT, capture_output=True, text=True, timeout=20)
    assert run.returncode == 0, run.stderr
    app = json.loads(run.stdout)[0]['application']
    assert app['before']['word'] == 5
    assert app['lines'] == ['|-unboost|p2b: r2|spa|1'] and len(app['raw_lines']) == 3


@pytest.mark.parametrize('start,end', [(-1, 1), (1, 0), (0, 2), (0.1, 1), (False, 1)])
def test_invalid_protocol_offsets_reject(start, end):
    run = subprocess.run(['node', '-e', NODE], cwd=ROOT, capture_output=True, text=True,
        input=json.dumps({'log': ['|move|x'], 'start': start, 'end': end}), timeout=20)
    assert run.returncode != 0 and 'Applied observer log bounds' in run.stderr
