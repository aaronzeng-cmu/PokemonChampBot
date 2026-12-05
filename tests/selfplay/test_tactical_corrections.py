"""Hidden-disable correction, held decision, raw-stream and recovery controls."""
import copy, gzip, json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import pytest
from src.doubles.selfplay import tactical_corrections as c
from src.doubles.selfplay.general_observation import project_actor
from src.doubles.selfplay.training_adapter import immutable_actor, StepResult
from src.doubles.selfplay.smoke_model import from_json
from src.doubles.selfplay.restricted_collector import PolicyDecision
from src.doubles.selfplay.three_team_pilot_audit import validate_stream
from src.doubles.selfplay.provenance import canonical_bytes
ROOT = Path(__file__).resolve().parents[2]

@pytest.fixture(scope="module")
def fixture():
    x = json.loads(gzip.decompress((ROOT/"tests/fixtures/selfplay/p3bq_imprison_correction.json.gz").read_bytes()))
    m = json.loads((ROOT/"tmp/selfplay-p3bp-proposal-07/run-manifest.json").read_text())
    return x, json.loads(Path(m["dex"]["path"]).read_text())

def adapter(fixture, result=None):
    x, dex = fixture
    a = c.CorrectionAdapter.__new__(c.CorrectionAdapter); a.dex = dex
    a.actors = {0: tuple(immutable_actor(project_actor(v,dex)) for v in x["before_views"])}
    a.tokens, a.episodes, a.ids = {0:"ticket"}, {0:"episode"}, {0:"env"}
    a.pool = SimpleNamespace(step=lambda *_: copy.deepcopy(result if result is not None else x["result"]))
    return a

def wire_choices(a,x):
    return [v.select(next(i for i,p in enumerate(v.actor.pairs.tolist()) if p==ch["codes"]))
            for v,ch in zip(a.views(0),x["choices"],strict=True)]

def test_reproduced_imprison_correction_updates_only_affected_actor(fixture):
    x,_=fixture; a=adapter(fixture); before=a.views(0)
    result=a.step(0,wire_choices(a,x))
    assert result.correction_side==0 and result.rewards==(0,0) and not result.terminated
    assert result.views[1].actor.as_json()==before[1].actor.as_json()
    assert result.views[0].actor.revision==before[0].actor.revision+1
    assert "Trick Room" in x["result"]["rejection"]["error"]
    assert x["choices"][0]["codes"] not in result.views[0].actor.pairs.tolist()

@pytest.mark.parametrize("mutation",range(10))
def test_invalid_reference_corrections_fail_closed(fixture,mutation):
    x,_=fixture; r=copy.deepcopy(x["result"])
    if mutation==0:r["accepted"]="false"
    if mutation==1:r["rejection"]["side"]=True
    if mutation==2:r["rejection"]["side"]=2
    if mutation==3:r["rewards"]=[1,-1]
    if mutation==4:r["completed_turns"]=1
    if mutation==5:r["views"][1]["observation"]["turn"]+=1
    if mutation==6:r["views"][0]["request"]["decision_id"]="7"
    if mutation==7:r["views"][0]["observation"]["turn"]+=1
    if mutation==8:r["views"][0]=copy.deepcopy(x["before_views"][0])
    if mutation==9:r["views"][0]["observation"]["own_menu"]=copy.deepcopy(x["before_views"][0]["observation"]["own_menu"])
    a=adapter(fixture,r)
    with pytest.raises(ValueError):a.step(0,wire_choices(a,x))

@pytest.mark.parametrize("field,value",[("side",1),("ticket","foreign"),("revision",-1),("candidate",True),("phase","preview")])
def test_existing_choice_guards_remain(fixture,field,value):
    x,_=fixture; a=adapter(fixture); choices=wire_choices(a,x)
    choices[0]=replace(choices[0],**{field:value})
    with pytest.raises(ValueError):a.step(0,choices)

def changed(view):
    raw=view.actor.as_json();raw["revision"]+=1
    ctx=json.loads(bytes(raw["observation"]["context"]))
    ctx["own_menu"][0]["maybeDisabled"]=not ctx["own_menu"][0].get("maybeDisabled",False)
    raw["observation"]["context"]=list(canonical_bytes(ctx))
    return replace(view,actor=immutable_actor(from_json(raw)))

class ScriptedPool:
    def __init__(self,views,sides):
        self.initial,self.current,self.sides,self.cursor=views,views,list(sides),0
    def reset_validation(self,*_a,**_kw):
        self.current,self.cursor=self.initial,0;return self.current
    def step(self,_index,_choices):
        if self.cursor<len(self.sides):
            side=self.sides[self.cursor];views=list(self.current);views[side]=changed(views[side])
            self.current=tuple(views);self.cursor+=1
            return c.CorrectedStep(self.current,(0,0),False,False,None,correction_side=side)
        views=[]
        for view in self.current:
            raw=view.actor.as_json();raw.update(phase="terminal",pairs=[],preview_orders=[]);raw["revision"]+=1
            views.append(replace(view,actor=immutable_actor(from_json(raw))))
        self.current=tuple(views);return StepResult(self.current,(1,-1),True,False,"battle-ended")

def make_session(fixture,sides):
    pool=ScriptedPool(adapter(fixture).views(0),sides)
    spec={"id":1,"seed":[1,2,3,4],"mode":"cts","permutations":[list(range(6))]*2}
    return c.CorrectionSession(pool,0,spec,["a","b"],["v0","v1"],training=False)

def choose(session,counts):
    selected={}
    for key,_ in session.requests():
        counts[key[1]]+=1;selected[key]=PolicyDecision(0,0.,0.,"v"+str(key[1]))
    return session.staged_decisions(selected)

@pytest.mark.parametrize("sides",([0],[1],[0,0],[1,1],[0,1],[1,0],[0,1,0,1]))
def test_only_affected_player_resamples_or_receives_new_credit(fixture,sides):
    s=make_session(fixture,sides);counts=[0,0]
    while s.game is None:s.advance(choose(s,counts))
    assert counts==[1+sides.count(0),1+sides.count(1)]
    assert [len(t) for t in s.game["trajectories"]]==counts and s.game["actor_decisions"]==sum(counts)
    assert c.validate_corrections(s.game)==len(sides)
    for side in (0,1):validate_stream(s.game,side,"v"+str(side))

@pytest.mark.parametrize("sides",([0],[1],[0,1],[1,0,1]))
def test_checkpoint_inside_correction_preserves_held_choice(fixture,sides):
    s=make_session(fixture,sides);counts=[0,0];s.advance(choose(s,counts))
    r=c.CorrectionSession.recover(ScriptedPool(s.pool.initial,sides),0,s.state())
    assert r.held==s.held and [k for k,_ in r.requests()]==[k for k,_ in s.requests()]
    while s.game is None:
        d=choose(s,counts);r.advance(copy.deepcopy(d));s.advance(d)
    assert r.game==s.game

@pytest.mark.parametrize("mutation",range(9))
def test_fabricated_or_missing_correction_receipts_fail(fixture,mutation):
    s=make_session(fixture,[0]);counts=[0,0]
    while s.game is None:s.advance(choose(s,counts))
    g=copy.deepcopy(s.game)
    if mutation==0:del g["reference_corrections"]
    if mutation==1:g["reference_corrections"]["history"][0]["correction_side"]=1
    if mutation==2:g["reference_corrections"]["history"][0]["rewards"]=[1,-1]
    if mutation==3:g["reference_corrections"]["history"][1]["decisions"][1]["candidate"]+=1
    if mutation==4:g["reference_corrections"]["history"][0]["after"][1]="foreign"
    if mutation==5:g["trajectories"][0][0]["request_correction"]=False
    if mutation==6:g["trajectories"][0][0]["candidate"]+=1
    if mutation==7:g["reference_corrections"]["history"]=[]
    if mutation==8:
        del g['reference_corrections']; del g['trajectories'][0][0]['request_correction']
    with pytest.raises(ValueError):c.validate_corrections(g)

def test_held_choice_cannot_be_replaced_and_failed_checkpoint_cannot_resume(fixture):
    s=make_session(fixture,[0]);counts=[0,0];s.advance(choose(s,counts));d=choose(s,counts)
    d[1]=replace(d[1],candidate=1)
    with pytest.raises(ValueError,match="resampled"):s.advance(d)
    state=s.state();state["failed_attempt"]={}
    with pytest.raises(ValueError,match="not resumable"):c.CorrectionSession.recover(s.pool,0,state)

def test_correction_cap_keeps_failed_attempt(fixture):
    s=make_session(fixture,[0]);s.maximum_boundaries=1
    with pytest.raises(ValueError,match="control-boundary cap"):s.advance(choose(s,[0,0]))
    assert s.state()["failed_attempt"]["decisions"] and s.game is None


def test_uncorrected_game_keeps_the_original_session_semantics(fixture):
    from src.doubles.selfplay.experiment_population import RoleSession
    s=make_session(fixture,[])
    legacy=RoleSession(ScriptedPool(s.pool.initial,[]),0,s.spec,s.team_ids,s.version,training=False)
    d=choose(s,[0,0]);assert s.advance(d)==legacy.advance(d)
    assert s.game==legacy.game and 'reference_corrections' not in s.game

