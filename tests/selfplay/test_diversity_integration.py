"""Historical application integrity and bounded execution failure semantics."""
from pathlib import Path
import copy,json,subprocess,sys
import pytest
from scripts.build_selfplay_diversity_integration import driver_sources,BASE
from src.doubles.selfplay.diversity_historical import collect,historical_game
from src.doubles.selfplay import diversity_integration_execution as X
from src.doubles.selfplay.provenance import digest,file_hash

ROOT=Path(__file__).resolve().parents[2]


@pytest.fixture
def recorded():
    p=ROOT/'tmp/selfplay-p3ax-probe-02/reference.jsonl'
    if not p.exists():pytest.skip('Bound local development replay required')
    g=json.loads(next(p.open(encoding='utf-8')))
    r=json.loads((ROOT/'tmp/selfplay-p3ax-probe-schedule-01.json').read_text())['games'][0]
    return g,r


def test_sources_and_native_foundation():
    for n,t in driver_sources().items():assert (ROOT/n).read_text()==t
    assert file_hash(BASE)=='24f755a3ef41f7470286f4aadef3c23a5cc471c4c578a48783f0b7664da1f79c'
    from scripts.audit_selfplay_admission import verify_manifest
    m=verify_manifest(ROOT/'tmp/selfplay-p3aw-freeze-01/run-manifest.json')
    assert all(file_hash(ROOT/n)==h for n,h in m['sources'].items())


def test_replay_all_applications_and_exact_prior_samples(recorded):
    g,r=recorded;s=collect(g,r)
    assert s['all_application_checks']==len([e for b in g['boundaries'] for e in b['historical']])
    original=json.loads((ROOT/'tmp/selfplay-p3ax-probe-02/historical-samples.json').read_text())[0]
    assert s==original


@pytest.mark.parametrize('field,value',[('historical_audit',False),('audit_rng',False),('perturb','owners'),('id',-1)])
def test_collection_scope_rejected(recorded,field,value):
    g,r=recorded;r[field]=value
    with pytest.raises(ValueError):collect(g,r)


@pytest.mark.parametrize('kind',['incomplete','nonterminal','entry-word','entry-event','genders','word','ordinal',
    'semantic','missing-word','extra-word','lines','raw-lines','stop','start','end','raw-end','source-call'])
def test_collection_mutations_rejected(recorded,kind):
    g,r=recorded;frame=next(b for b in g['boundaries'] if b['historical']);e=frame['historical'][0]
    if kind=='incomplete':g['complete']=False
    elif kind=='nonterminal':g['boundaries'][-1]['state']['phase']=1
    elif kind=='entry-word':g['initial']['words']=[0]
    elif kind=='entry-event':g['initial']['historical']=[e]
    elif kind=='genders':g['preview']['constructor_genders'][0].pop()
    elif kind=='word':e['word']^=1
    elif kind=='ordinal':e['ordinal']+=1
    elif kind=='semantic':frame['proof']['semantic'][-1]['result']+=1
    elif kind=='missing-word':frame['historical'].pop()
    elif kind=='extra-word':frame['historical'].append(copy.deepcopy(e))
    elif kind=='lines':e['application']['lines'].append('|-status|p1a: r0|par')
    elif kind=='raw-lines':e['application']['raw_lines'].append('|move|p1a: r0|Protect|p1a: r0')
    elif kind in ('stop','start','end','raw-end'):
        key=kind.replace('-','_');e['application']['scope'][key]='unknown' if kind=='stop' else -1
    elif kind=='source-call':
        e=next(e for b in g['boundaries'] for e in b['historical'] if e['call'] and e['call']['kind']=='chance');e['call']['returned']=not e['call']['returned']
    with pytest.raises(ValueError):collect(g,r)


def test_real_suffix_witness_is_not_pooled(recorded):
    p=ROOT/'tmp/selfplay-p3ax-suffix-probe-02/reference.jsonl'
    if not p.exists():pytest.skip('Development policy witness required')
    from src.doubles.selfplay.diversity_mechanics_statistics import sample
    m=json.loads(BASE.read_text());ids={r['id']:r['numeric_id'] for r in json.loads(Path(m['artifacts']['dex.json']['path']).read_text())['abilities']}
    g=json.loads(next(p.open()));r=json.loads((ROOT/'tmp/selfplay-p3ax-suffix-probe-schedule-01.json').read_text())['games'][0]
    assert 'aerilate_pending_suffix' in sample(g,r,ids)['coverage']
    assert collect(g,r)['complete']


def test_hook_calls_returns_identity_restore_and_guard():
    js=r'''
const assert=require('assert'),H=require('./scripts/selfplay_diversity_historical_state');
let h,ordinal=0,trace=[],seed=0;const target={side:{id:'p1',n:0},set:{name:'r0'},position:0,hp:100,status:'',types:['Normal'],ability:'x',boosts:{},volatiles:{},getSlot(){return 'p1a';}};
const p={random(a,b){const word=seed++;h.word(word);trace.push({word,channel:7,occurrence:ordinal++,from:a,to:b,result:a,role:'test'});return a;},randomChance(a,b){return this.random(0,b)<a;},sample(xs){return xs[this.random(0,xs.length)];},shuffle(xs,start=0,end=xs.length){const j=this.random(start,end);[xs[start],xs[j]]=[xs[j],xs[start]];}};
const original=p.randomChance,e={battle:{prng:p,activeMove:null,activePokemon:target,activeTarget:target,event:{target},field:{weather:'',terrain:''},queue:{willAct(){return null;}},log:[]}};
h=H.attach(e,()=>trace);assert.strictEqual(p.randomChance(1,3),true);assert.strictEqual(p.sample([target]),target);p.shuffle([target,target]);
const events=h.drain();assert.strictEqual(events.length,3);assert.deepStrictEqual(events.map(x=>x.ordinal),[0,1,2]);
const hook=p.randomChance;p.randomChance=original;assert.throws(()=>h.guard(),/hook identity/);p.randomChance=hook;h.close();assert.strictEqual(p.randomChance,original);assert.throws(()=>h.drain(),/closed/);
'''
    r=subprocess.run(['node','-e',js],cwd=ROOT,capture_output=True,text=True,timeout=20)
    assert r.returncode==0,r.stderr


def test_public_policy_deterministic_legal_and_nonmutating(recorded):
    g,_=recorded;data=json.dumps([v for b in g['boundaries'] for v in b['views']])
    js=r'''
const P=require('./scripts/selfplay_diversity_integration_policy'),assert=require('assert');
const views=JSON.parse(require('fs').readFileSync(0,'utf8'));
for(const v of views){const before=JSON.stringify(v),a=P.choose(v,0,123,3),b=P.choose(v,0,123,3);assert.deepStrictEqual(a,b);assert.strictEqual(JSON.stringify(v),before);if(a)assert(v.request.legal_pairs.some(p=>JSON.stringify(p)===JSON.stringify(a.codes)));}
'''
    r=subprocess.run(['node','-e',js],cwd=ROOT,input=data,capture_output=True,text=True,timeout=20)
    assert r.returncode==0,r.stderr


def test_source_guard_missing_and_drift(tmp_path,monkeypatch):
    monkeypatch.setattr(X,'ROOT',tmp_path);p=tmp_path/'a.py';p.write_text('one')
    f={'sources':{'a.py':file_hash(p)}};f['source_digest']=digest(f['sources']);X.source_guard(f)
    p.write_text('two')
    with pytest.raises(ValueError,match='drift'):X.source_guard(f)
    with pytest.raises(ValueError,match='set changed'):X.source_guard({'sources':{},'source_digest':digest({})})


def command_fixture(tmp_path):
    args=[sys.executable,'-c','print(1)'];inv={'args':args,'cwd':str(X.ROOT),'attempt':1}
    X.write_once(tmp_path/'invocation.json',inv);(tmp_path/'stdout.txt').write_text('1\n');(tmp_path/'stderr.txt').write_text('')
    c={'invocation':X.binding(tmp_path/'invocation.json'),'exit_code':0,'launch_error':None,
       'stdout':X.binding(tmp_path/'stdout.txt'),'stderr':X.binding(tmp_path/'stderr.txt')}
    X.write_once(tmp_path/'command.json',c);return args,c


@pytest.mark.parametrize('kind',['exit','bool-exit','unknown-exit','launch','invocation','attempt','args','stdout','stderr'])
def test_command_integrity_and_actual_exit(tmp_path,kind):
    args,c=command_fixture(tmp_path);X.audit_command(tmp_path,args)
    if kind in ('stdout','stderr'):(tmp_path/(kind+'.txt')).write_text('changed')
    else:
        if kind=='exit':c['exit_code']=1
        elif kind=='bool-exit':c['exit_code']=False
        elif kind=='unknown-exit':c['exit_code']=None
        elif kind=='launch':c['launch_error']='OSError'
        elif kind=='invocation':c['invocation']['sha256']='0'*64
        else:
            inv=json.loads((tmp_path/'invocation.json').read_text());inv['attempt' if kind=='attempt' else 'args']=2 if kind=='attempt' else []
            (tmp_path/'invocation.json').write_text(json.dumps(inv));c['invocation']=X.binding(tmp_path/'invocation.json')
        (tmp_path/'command.json').write_text(json.dumps(c))
    with pytest.raises(ValueError):X.audit_command(tmp_path,args)


@pytest.mark.parametrize('exit_code',[0,1,None])
def test_controller_single_attempt_and_stop(tmp_path,monkeypatch,exit_code):
    path=tmp_path/'job.json';m={'lanes':1};f={'shards':[{'index':0},{'index':1}]}
    monkeypatch.setattr(X,'read_job',lambda p:(m,f,{'engine':{'manifest_path':'unused'},'engine_root':'unused'}))
    monkeypatch.setattr(X,'source_guard',lambda f:None);monkeypatch.setattr(X,'verify_engine_manifest',lambda *a:None)
    monkeypatch.setattr(X,'shard_args',lambda *a:['bound-comparator'])
    called=[]
    def fake(args,p):
        called.append(p);X.write_once(p/'command.json',{'exit_code':exit_code,'launch_error':None})
    monkeypatch.setattr(X,'execute',fake)
    assert X.controller(path)==(exit_code==0)
    assert len(called)==(2 if exit_code==0 else 1)
    with pytest.raises(ValueError,match='Single controller'):X.controller(path)
    assert len(called)==(2 if exit_code==0 else 1)


def test_controller_interruption_is_durable(tmp_path,monkeypatch):
    monkeypatch.setattr(X,'read_job',lambda p:({'lanes':1},{'shards':[{'index':0}]},{'engine':{'manifest_path':'unused'},'engine_root':'unused'}))
    monkeypatch.setattr(X,'source_guard',lambda f:None);monkeypatch.setattr(X,'verify_engine_manifest',lambda *a:None)
    monkeypatch.setattr(X,'shard_args',lambda *a:['bound-comparator'])
    def interrupt(*a):raise OSError('interrupted')
    monkeypatch.setattr(X,'execute',interrupt)
    with pytest.raises(OSError):X.controller(tmp_path/'job.json')
    assert (tmp_path/'controller-started.json').exists()
    assert not (tmp_path/'controller-result.json').exists()
    with pytest.raises(ValueError,match='Single controller'):X.controller(tmp_path/'job.json')


@pytest.mark.parametrize('removed',[
    'scripts/run_selfplay_diversity_integration.py','src/doubles/selfplay/diversity_integration_execution.py',
    'src/doubles/selfplay/campaign_execution.py','src/doubles/selfplay/execution_host.py',
    'src/doubles/selfplay/diversity_historical.py','src/doubles/selfplay/campaign_statistics.py',
    'scripts/selfplay_diversity_historical_state.js','scripts/selfplay_diversity_integration_policy.js',
    'scripts/build_selfplay_diversity_integration.py'])
def test_runtime_binding_omission_rejected(monkeypatch,removed):
    p=ROOT/'tmp/selfplay-p3ax-production-probe-freeze-02/run-manifest.json'
    if not p.exists():pytest.skip('Bounded production preparation required')
    f=X.verify_manifest(p);f['sources'].pop(removed);f['source_digest']=digest(f['sources'])
    real=X.verify_manifest
    monkeypatch.setattr(X,'verify_manifest',lambda path:f if path==p else real(path))
    # Isolate source-set completeness from the independent content-drift check.
    monkeypatch.setattr(X,'source_guard',lambda f:None)
    with pytest.raises(ValueError,match='source missing|dependency missing'):X.read_freeze(p)


@pytest.mark.parametrize('run_exit,assess_exit,integrity',[(0,0,True),(1,1,False),(0,1,False)])
def test_host_actual_completion_separates_statistical_failure(tmp_path,monkeypatch,run_exit,assess_exit,integrity):
    job=tmp_path/'job.json';job.write_text('{}')
    monkeypatch.setattr(X,'read_job',lambda p:({}, {}, {}))
    awake=X.AwakeRequest
    monkeypatch.setattr(X,'AwakeRequest',lambda record:awake(setter=lambda flags:1,record=record))
    calls=[]
    def invoke(phase,path,m):
        calls.append(phase)
        if phase=='assess' and assess_exit==0:
            out=tmp_path/'assessment';out.mkdir()
            X.seal(out,{'collection_integrity_pass':True,'job':X.binding(job),
                        'historical_family_pass':False,'extension_validation_pass':False})
        return {'exit_code':run_exit if phase=='run' else assess_exit}
    monkeypatch.setattr(X,'invoke',invoke)
    assert X.host(job) is integrity
    assert calls==['run','assess']
    r=json.loads((tmp_path/'host-result.json').read_text());assert r['statistical_validation_pass'] is False
    assert r['admission'] is False and r['complete_admission_certificate'] is False
    assert json.loads((tmp_path/'power-released.json').read_text())['release_succeeded'] is True
    with pytest.raises(ValueError,match='Single host'):X.host(job)


def test_host_interruption_preserves_unknown_exit_and_releases_power(tmp_path,monkeypatch):
    job=tmp_path/'job.json';job.write_text('{}')
    monkeypatch.setattr(X,'read_job',lambda p:({}, {}, {}));awake=X.AwakeRequest
    monkeypatch.setattr(X,'AwakeRequest',lambda record:awake(setter=lambda flags:1,record=record))
    def invoke(*a):raise OSError('interrupted before durable command')
    monkeypatch.setattr(X,'invoke',invoke)
    with pytest.raises(OSError):X.host(job)
    assert (tmp_path/'host-error.json').exists() and not (tmp_path/'host-result.json').exists()
    assert (tmp_path/'power-released.json').exists()
    with pytest.raises(ValueError,match='Single host'):X.host(job)


@pytest.mark.parametrize('drift',[None,'changed runtime file','added runtime file'])
def test_readiness_runs_actual_engine_verifier_before_ready(monkeypatch,capsys,drift):
    import runpy
    import src.doubles.selfplay.engine_validation as engine
    monkeypatch.setattr(X,'read_freeze',lambda p:({'games':4},{'engine':{'manifest_path':'pinned'},'engine_root':'root'}))
    calls=[]
    def verify(manifest,root):
        calls.append((str(manifest),str(root)))
        if drift:raise ValueError(drift)
    monkeypatch.setattr(engine,'verify_engine_manifest',verify)
    monkeypatch.setattr(sys,'argv',['run_selfplay_diversity_integration.py','check','--freeze','candidate.json'])
    if drift:
        with pytest.raises(ValueError,match=drift):runpy.run_path(str(ROOT/'scripts/run_selfplay_diversity_integration.py'),run_name='__main__')
        assert 'ready_for_bounded_diagnostic' not in capsys.readouterr().out
    else:
        runpy.run_path(str(ROOT/'scripts/run_selfplay_diversity_integration.py'),run_name='__main__')
        assert json.loads(capsys.readouterr().out)['ready_for_bounded_diagnostic'] is True
    assert calls==[('pinned','root')]
