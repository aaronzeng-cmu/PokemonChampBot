"""Normal transient trace semantics, native ownership and closed input guards."""
import copy,ctypes as C,json
from pathlib import Path
from functools import lru_cache
import pytest
from src.doubles.selfplay.flinch_audit import NativeFlinchPool,validate_schedule,verify_events
from src.doubles.selfplay.gen5 import reset
from scripts.check_selfplay_gen5 import references
from scripts.check_selfplay_flinch_evidence import game_evidence
ROOT=Path(__file__).resolve().parents[2];BUILD=ROOT/'tmp/selfplay-p3aa-build-02/build-manifest.json'

@lru_cache(maxsize=1)
def dev():
    schedule=json.loads((ROOT/'tmp/selfplay-p3aa-start-01/dev-schedule.json').read_text());games=list(references(ROOT/'tmp/selfplay-p3aa-dev-02/reference.jsonl'));return schedule,games
def event(kind='apply',hp=10,existing=False):
    before={'uid':6,'hp':hp,'status':'','actions':0,'pp':[8]*4,'flinch':existing,'volatile':existing};after={**before,'pp':list(before['pp']),'flinch':existing or hp>0,'volatile':existing or hp>0}
    if kind=='expire':after.update(flinch=False,volatile=False)
    return {'kind':kind,'turn':1,'position':4,'cursor':[1,2,3,4],'move':'fakeout','source':0,'before':before if kind=='apply' else None,'after':after}

@pytest.mark.parametrize('hp,existing',[(10,False),(0,False),(0,True),(10,True)])
def test_apply_living_and_ko_preserves_existing_flag(hp,existing):assert verify_events([event(hp=hp,existing=existing)])

@pytest.mark.parametrize('change',['move','missing_before','pp','hp','uid','new_flag','volatile','unknown'])
def test_false_application_claims_reject(change):
    e=event()
    if change=='move':e['move']='rockslide'
    if change=='missing_before':e['before']=None
    if change=='pp':e['after']['pp'][0]-=1
    if change=='hp':e['after']['hp']-=1
    if change=='uid':e['after']['uid']=7
    if change=='new_flag':e['after'].update(flinch=False,volatile=False)
    if change=='volatile':e['after']['volatile']=False
    if change=='unknown':e['kind']='unknown'
    with pytest.raises(ValueError):verify_events([e])

@pytest.mark.parametrize('move',['flareblitz','scald'])
def test_frozen_self_thawing_move_can_be_flinch_blocked(move):
    e=event('block');e['move']=move;e['after']['status']='frz';assert verify_events([e])
def test_frozen_ordinary_move_cannot_reach_flinch_callback():
    e=event('block');e['move']='protect';e['after']['status']='frz'
    with pytest.raises(ValueError):verify_events([e])
def test_expiry_cannot_leave_flinch():
    e=event('expire');e['after']['flinch']=e['after']['volatile']=True
    with pytest.raises(ValueError):verify_events([e])

def test_actual_normal_smoke_trace_and_word_ownership():
    schedule,games=dev();assert len(games)==4 and sum(len(g['boundaries']) for g in games)==91
    out=[game_evidence(g) for g in games];assert sum(r['events'].get('apply',0) for r in out)==4

@pytest.mark.parametrize('change',['missing_apply','missing_block','word_position','draw_range','draw_probability','target_hp','block_pp','block_actions'])
def test_missing_or_corrupted_normal_trace_rejects(change):
    _,games=dev();g=copy.deepcopy(next(g for g in games if any(s['flinch'] for s in g['boundaries'])))
    step=next(s for s in g['boundaries'] if any(e['kind']=='apply' for e in s['flinch']));a=next(e for e in step['flinch'] if e['kind']=='apply');roll=next(x for x in step['mechanics'] if x['role']=='secondary' and x['move']['id']=='fakeout')
    if change=='missing_apply':step['flinch'].remove(a)
    if change=='missing_block':
        s=next(s for s in g['boundaries'] if any(e['kind']=='block' for e in s['flinch']));s['flinch']=[e for e in s['flinch'] if e['kind']!='block']
    if change=='word_position':a['position']+=1
    if change=='draw_range':roll['to']=101
    if change=='draw_probability':roll['move']['secondaries'][0]['chance']=99
    if change=='target_hp':roll['application']['before']['target']['hp']-=1
    if change in ('block_pp','block_actions'):
        b=next(e for s in g['boundaries'] for e in s['flinch'] if e['kind']=='block')
        if change=='block_pp':b['after']['pp'][0]-=1
        else:b['after']['actions']+=1
    with pytest.raises(ValueError):game_evidence(g)

def entered(pool,index=0):
    row=dev()[0]['games'][index];reset(pool,row);pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0);return row

def before_observed_trace(pool):
    index=next(i for i,g in enumerate(dev()[1]) if any(s['flinch'] for s in g['boundaries']));entered(pool,index)
    for step in dev()[1][index]['boundaries']:
        revision=pool.state_trusted(0)['core']['roster']['revision']
        if step['flinch']:return step,revision
        pool.step_diagnostic(0,step['choices'],revision)
    raise AssertionError('No observed trace')

def test_native_enable_is_entry_only_and_duplicate_atomic():
    with NativeFlinchPool(BUILD) as pool:
        row=dev()[0]['games'][0];reset(pool,row);old=pool.preview_state_trusted(0)
        assert pool.lib.pfa_enable(pool.handle,0)==2 and pool.preview_state_trusted(0)==old
        pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0);old=pool.future_trusted(0,1)
        assert pool.lib.pfa_enable(pool.handle,0)==2 and pool.future_trusted(0,1)==old

def test_native_export_capacity_and_detached_ownership():
    with NativeFlinchPool(BUILD) as pool:
        entered(pool);buffer=(C.c_uint8*1)(90);size=C.c_size_t()
        assert pool.lib.pfa_json(pool.handle,0,buffer,1,C.byref(size))==2 and list(buffer)==[90]
        value=pool.flinch_trusted(0);value.append({'bad':True});assert pool.flinch_trusted(0)==[]

def test_invalid_submission_does_not_clear_trace():
    with NativeFlinchPool(BUILD) as pool:
        step,revision=before_observed_trace(pool);pool.step_diagnostic(0,step['choices'],revision)
        assert pool.flinch_trusted(0);old=pool.future_trusted(0,1)
        with pytest.raises(ValueError):pool.step_diagnostic(0,step['choices'],0)
        assert pool.future_trusted(0,1)==old

def test_native_snapshot_retains_and_replays_transient_audit():
    with NativeFlinchPool(BUILD) as pool:
        step,revision=before_observed_trace(pool);snap=pool.snapshot_trusted(0);pool.step_diagnostic(0,step['choices'],revision);expected=pool.flinch_trusted(0);assert expected
        pool.restore_trusted(1,snap);pool.step_diagnostic(1,step['choices'],revision)
        assert expected==pool.flinch_trusted(1) and pool.future_trusted(0,1)==pool.future_trusted(1,1)

def test_old_build_cannot_silently_omit_flinch_extension():
    with pytest.raises(ValueError,match='Flinch diagnostic'):NativeFlinchPool(ROOT/'tmp/selfplay-p3w-build-01/build-manifest.json')

@pytest.mark.parametrize('change',['extra','patch','seed','legacy'])
def test_closed_flinch_input_before_loading(change):
    schedule=copy.deepcopy(dev()[0]);r=schedule['games'][0]
    if change=='extra':schedule['extra']=True
    if change=='patch':r['patches']=[]
    if change=='seed':r['construction_seed'][0]=True
    if change=='legacy':r['chance_mode']='legacy'
    with pytest.raises(ValueError):validate_schedule(schedule)

def test_current_regulation_guard_before_output(monkeypatch,tmp_path):
    from config import regulation
    from types import SimpleNamespace
    from scripts.check_selfplay_flinch_audit import check
    monkeypatch.setattr(regulation,'REGULATION',SimpleNamespace(doubles_format='wrong-regulation'))
    out=ROOT/'tmp'/('p3aa-regulation-reject-'+tmp_path.name)
    with pytest.raises(ValueError,match='regulation'):check(out,BUILD,ROOT/'tmp/selfplay-p3aa-start-01/dev-schedule.json')
    assert not out.exists()
