import random
from types import SimpleNamespace

import pytest

import src.doubles.selfplay.pikapro_env as env

to_id = lambda s: ''.join(ch for ch in str(s).lower() if ch.isalnum())


def test_flags_and_status_spellings_map_to_showdown_codes():
    assert not env.flag('None') and not env.flag(None) and not env.flag('') and env.flag('Fainted') and env.flag(True)
    assert env.state_status('SleepTurns(3)',to_id)=='slp' and env.state_status('Paralysis',to_id)=='par'
    assert env.state_status('None',to_id)=='' and env.state_status('tox',to_id)=='tox'
    assert env.state_status('Freeze(turns=3)',to_id)=='frz' and env.state_status('Sleep(turns=1)',to_id)=='slp'
    assert env.state_status('Toxic(stage=2)',to_id)=='tox' and env.state_status('Poison',to_id)=='psn'


def member(i, hp, status='None', flag='None'):
    stats = SimpleNamespace(hp=100,atk=1,spa=1,spd=1,spe=1); setattr(stats,'def',1)
    return SimpleNamespace(id=i,hp=hp,status=status,switch_flag=flag,item='Leftovers',ability='Intimidate',stats=stats,
                           moves=[SimpleNamespace(id='Fake Out',pp=10,max_pp=16)])


def test_live_records_take_status_from_the_request_and_fnt_only_from_marks():
    state = SimpleNamespace(sides=[SimpleNamespace(team=[member(0,50,'None'),member(3,0),member(5,0,'Burn'),member(4,0,'Burn')],
                                                   active=[0,None])])
    request = {'side':{'pokemon':[{'ident':'p1: r0','condition':'50/100 brn','active':True},
                                  {'ident':'p1: r3','condition':'0 fnt','active':True},
                                  {'ident':'p1: r5','condition':'0 fnt','active':False},
                                  {'ident':'p1: r4','condition':'0 fnt','active':True}]}}
    out = env.live_records(state, 0, to_id, {'r3'}, request)
    # r3 marked by checkFainted; r5 replaced; r4 fainted mid-turn keeps its burn until checkFainted runs.
    assert [(r['id'],r['status'],r['active_slot'],r['item']) for r in out]==[('r0','brn',0,'leftovers'),('r3','fnt',None,'leftovers'),
                                                                           ('r5','',None,'leftovers'),('r4','brn',None,'leftovers')]
    assert out[0]['moves']==[{'id':'fakeout','pp':10,'max_pp':16}] and out[0]['maxhp']==100


def game_stub():
    g = object.__new__(env.PikaproGame); g.marked = [set(),set()]
    g.battle = SimpleNamespace(over=False)
    return g


def req(entries, force=None):
    r = {'side':{'pokemon':[{'ident':f'p1: {i}','condition':c,'active':a} for i,c,a in entries]}}
    if force:
        r['forceSwitch'] = force
    return r


def test_fainted_marks_follow_showdown_check_fainted():
    g = game_stub()
    fainted = [('r0','0 fnt',True),('r1','90/100',True),('r2','80/100',False)]
    # A mid-turn pivot by a standing member: checkFainted has not run yet.
    g._mark_fainted([req(fainted,[False,True]), req([('r0','50/50',True)])])
    assert g.marked==[set(),set()]
    # End of the action queue: the fainted member still in its slot is marked.
    g._mark_fainted([req(fainted,[True,False]), None])
    assert g.marked[0]=={'r0'}
    # Replaced: it leaves the slot and the status clears.
    g._mark_fainted([req([('r2','80/100',True),('r1','90/100',True),('r0','0 fnt',False)]), None])
    assert g.marked[0]==set()
    g.battle.over = True; g._mark_fainted([req(fainted), None]); assert g.marked[0]==set()


def test_lockstep_views_match_the_reference_through_terminal():
    from pathlib import Path
    from src.doubles.selfplay import archival_contract as archive
    from src.doubles.selfplay.pikapro_parity import lockstep, random_chooser
    from src.doubles.selfplay.preview_study import assets
    from src.doubles.selfplay.reference_env import ReferencePool
    if not env.PACKAGE.exists():
        pytest.skip('Pikapro 0.2.0 wheel not installed in tmp/')
    try:
        _,_,proposal,corpora = assets(open_corpora=True)
    except ValueError as e:
        pytest.skip(f'sealed inputs unavailable: {e}')
    build = archive.strict_json(archive.checked(proposal['build'])); train = proposal['pool']['selected']['train']
    ref = ReferencePool(Path(build['engine_root']), Path(build['engine']['manifest_path']))
    try:
        with env.ViewBridge(build['engine_root']) as bridge:
            rng = random.Random(20261125); a,b = rng.sample(range(len(train)),2); seed = [rng.randrange(65536) for _ in range(4)]
            r = lockstep(ref, bridge, 't0', [corpora['train'].runtime_team(train[a]),corpora['train'].runtime_team(train[b])],
                         seed, 'cts', random_chooser(random.Random(0)))
    finally:
        ref.close()
    assert r['first_difference'] is None and r['rosters_equal'] and r['outcome']['reference_terminal'] and r['outcome']['pikapro_over']
    assert r['phases'].get('pivot') and r['phases'].get('replacement') and r['phases'].get('wait')
    assert all(not d['only_pikapro'] for d in r['menu_differences'])


def test_corrected_request_marks_only_newly_disabled_moves():
    import json
    g = object.__new__(env.PikaproGame)
    before = {'active':[{'moves':[{'id':'a','disabled':True}]},{'moves':[{'id':'b','disabled':False},{'id':'c','disabled':False}]}]}
    after = {'active':[{'moves':[{'id':'a','disabled':True}]},{'moves':[{'id':'b','disabled':True},{'id':'c','disabled':False}]}]}
    g.battle = SimpleNamespace(over=False, request_json=lambda s: json.dumps(after) if s==0 else '')
    g.corrected = {0:before}
    req = g._requests()[0]
    assert 'disabledSource' not in req['active'][0]['moves'][0] and req['active'][1]['moves'][0]['disabledSource']==''
    assert 'disabledSource' not in req['active'][1]['moves'][1]
    g.corrected = {}
    assert 'disabledSource' not in g._requests()[0]['active'][1]['moves'][0]


def test_project_collector_produces_identical_games_on_pikapro(tmp_path):
    from pathlib import Path
    from src.doubles.selfplay import archival_contract as archive
    from src.doubles.selfplay.campaign_preparation import binding
    from src.doubles.selfplay.defensive_pilot import collect, store_games
    from src.doubles.selfplay.diverse_design import contexts
    from src.doubles.selfplay.preview_study import assets, with_ancestry
    from src.doubles.selfplay.tactical_protocol import TacticalPool
    plan_path = env.ROOT/'tmp/selfplay-p3cc-play-01/basis/run-manifest.json'
    if not env.PACKAGE.exists() or not plan_path.exists():
        pytest.skip('Pikapro wheel or sealed P3CC basis unavailable')
    plan = archive.manifest(plan_path); parent, accepted, proposal, corpora = assets(open_corpora=True)
    work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    dex = archive.strict_json(archive.checked(proposal['dex'])); seed = parent['design']['training_seeds'][0]
    rows = contexts(seed, 'm2-collector-test', proposal['pool']['selected']['train'], 4)
    for i,r in enumerate(rows):
        r.update(id=i, opponent='heuristic')
    hashes = {}
    def run(model):
        for name,factory in (('reference', lambda: TacticalPool(work, binding(plan_path), corpora, purpose='train')),
                             ('pikapro', lambda: env.pikapro_tactical_pool(work, binding(plan_path), corpora, purpose='train'))):
            folder = tmp_path/name; folder.mkdir(); pool = factory()
            try:
                batch, done, _ = collect(folder, pool, {'learner':model}, rows, dex, float('inf'))
                index,_ = store_games(folder, batch, done)
            finally:
                pool.close()
            hashes[name] = [r['semantic_sha256'] for r in index]
    with_ancestry(parent, accepted, seed, run)
    assert hashes['reference']==hashes['pikapro'] and len(hashes['pikapro'])==4


def test_snapshot_reproduces_views_and_forks_future_chance():
    """A snapshot sees the root views exactly; unseeded it shares the future, seeded it re-rolls chance."""
    import json
    from src.doubles.selfplay import archival_contract as archive
    from src.doubles.selfplay.preview_study import assets
    if not env.PACKAGE.exists():
        pytest.skip('Pikapro 0.2.0 wheel not installed in tmp/')
    try:
        _,_,proposal,corpora = assets(open_corpora=True)
    except ValueError as e:
        pytest.skip(f'sealed inputs unavailable: {e}')
    build = archive.strict_json(archive.checked(proposal['build'])); train = proposal['pool']['selected']['train']
    pool = env.PikaproReferencePool(build['engine_root'])
    try:
        rng = random.Random(20261126); a,b = rng.sample(range(len(train)),2)
        teams = [corpora['train'].runtime_team(train[a]), corpora['train'].runtime_team(train[b])]
        views = pool.call(pool.reset_operation('src', teams, [rng.randrange(65536) for _ in range(4)]))['views']
        game = pool.games['src']; pick = random.Random(1)
        def choose(v):
            r = v['request']
            if r['phase'] == 'preview':
                return {'decision_id':r['decision_id'],'order':pick.choice(r['preview_orders'])}
            if not r.get('requires_action'):
                return None
            return {'decision_id':r['decision_id'],'codes':pick.choice(r['legal_pairs'])}
        for _ in range(4):
            pool.step('src', [choose(v) for v in views]); views = game.views()
        same, other = game.snapshot('same'), game.snapshot('other', seed=[7, 8, 9, 10])
        assert json.dumps(same.views(), sort_keys=True) == json.dumps(views, sort_keys=True) == json.dumps(other.views(), sort_keys=True)
        choices = [choose(v) for v in views]
        for g in (game, same):
            assert g.step(choices)[0]
        assert json.dumps(game.views(), sort_keys=True) == json.dumps(same.views(), sort_keys=True)
        assert game.battle.raw_log() == same.battle.raw_log()
        assert other.step(choices)[0] and other.battle.turn == game.battle.turn
    finally:
        pool.close()
