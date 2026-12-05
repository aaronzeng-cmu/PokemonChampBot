"""Narrow source bridge plus fresh learned role/mode controls.

The full prior training/audit evidence stays immutable. Only adapter-control
scheduling and its budget/acceptance checks may differ;no learner,teacher,
collector,feature,checkpoint or PPO-auditor implementation may change.
"""
from pathlib import Path
import ast,copy,time
import torch
from . import archival_contract as a,experiment_checkpoint as ckpt
from .campaign_preparation import binding,fresh_output,seal
from .provenance import digest,write_json
from .restricted_capability import ROOT,require
from .session_checkpoint import source_guard
from .three_team_pilot_audit import exact_manifest,normal_exit
from .smoke_model import parameter_hash
from .smoke_ppo import state_hash,restore_rng
from .tactical_protocol import load,diagnostic_counts
from .tactical_learning import initialize,optimizer_boundary
from .tactical_campaign import session_contract
from .tactical_control_scope import control_rows

INPUT=ROOT/'tmp/selfplay-p3bp-proposal-06/run-manifest.json'
INPUT_SHA='f53f4dfd7a1dbbc26e5551049b3dab4953bd855f81dae8cebe59fdd8ecaa0e2e'
DIAGNOSTIC=ROOT/'tmp/selfplay-p3bp-typed-diagnostic-01/run-manifest.json'
AUDIT=ROOT/'tmp/selfplay-p3bp-typed-diagnostic-audit-01/run-manifest.json'
START=ROOT/'tmp/selfplay-p3bp-typed-start-01'
RUNTIME={'src/doubles/selfplay/tactical_protocol.py','src/doubles/selfplay/tactical_campaign.py','src/doubles/selfplay/tactical_diagnostic.py'}
TESTS={'tests/selfplay/test_tactical_learning.py','tests/selfplay/test_tactical_gates.py'}
ADDED={'src/doubles/selfplay/tactical_control_scope.py','src/doubles/selfplay/tactical_coverage_bridge.py','scripts/check_tactical_control_scope.py','tests/selfplay/test_tactical_control_scope.py'}


def normalized(name,text,*,prior):
    tree=ast.parse(text);changes=[]
    if name.endswith('/tactical_protocol.py'):
        tree.body=[n for n in tree.body if not isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) or n.name!='accepted']
        budget=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='budget')
        for node in ast.walk(budget):
            if isinstance(node,ast.Dict):
                for k,v in zip(node.keys,node.values):
                    if isinstance(k,ast.Constant) and k.value=='learned_reference_controls':
                        expected=ast.parse('n*arms*'+('64' if prior else '128')+'*2',mode='eval').body
                        require(ast.dump(v)==ast.dump(expected),'Unexpected parity budget expression')
                        node.values[node.keys.index(k)]=ast.Constant('reviewed-reference-control-budget');changes.append('budget')
        require(changes==['budget'],'One exact parity budget change required')
    elif name.endswith('/tactical_campaign.py'):
        for node in ast.walk(tree):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in ('learned_control','audit_learned_control'):
                kw=next(k for k in node.keywords if k.arg=='count')
                require(isinstance(kw.value,ast.Constant) and kw.value.value==(64 if prior else 128),'Unexpected campaign parity count')
                kw.value=ast.Constant('reviewed-reference-control-count');changes.append(node.func.id)
        require(sorted(changes)==['audit_learned_control','learned_control'],'Exactly maker/auditor parity count changes required')
    elif name.endswith('/tactical_diagnostic.py'):
        imports=[n for n in tree.body if isinstance(n,ast.ImportFrom) and n.module=='tactical_control_scope']
        require(len(imports)==(0 if prior else 1) and (not imports or imports[0].level==1 and [(x.name,x.asname) for x in imports[0].names]==[('control_rows',None)]),'Unexpected control scope import')
        tree.body=[n for n in tree.body if n not in imports]
        for fn in tree.body:
            if isinstance(fn,ast.FunctionDef) and fn.name in ('learned_control','audit_learned_control'):
                rows=[n for n in fn.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='rows' for t in n.targets)]
                require(len(rows)==1,'One control row assignment per reader/writer')
                expression="opponent_rows(contexts(seed,'tactical-control-'+arm,m['pool']['selected']['train'],count),'predecessor')" if prior else "control_rows(seed,arm,m['pool']['selected']['train'],count)"
                require(ast.dump(rows[0].value)==ast.dump(ast.parse(expression,mode='eval').body),'Unexpected learned control schedule change')
                rows[0].value=ast.Constant('reviewed-balanced-control-rows');changes.append(fn.name)
        require(sorted(changes)==['audit_learned_control','learned_control'],'Exactly two control row assignments required')
    return digest(ast.dump(tree,include_attributes=False))


def compatible(old,new):
    require(set(new['sources'])-set(old['sources'])==ADDED and not set(old['sources'])-set(new['sources']),'Foreign/missing source in parity-only bridge')
    changed={n for n in old['sources'] if old['sources'][n]!=new['sources'][n]}
    require(changed-RUNTIME<=TESTS and changed & RUNTIME==RUNTIME,'Only reviewed parity scheduling,admission checks and tests may change')
    ignored={'sources','source_digest','artifacts','manifest_sha256','run_id','canonical_output','claim','budget','schedule'}
    require({k:v for k,v in old.items() if k not in ignored}=={k:v for k,v in new.items() if k not in ignored},'Ancestry,design,teacher,data,pool,representation,runtime or other proposal field changed')
    require(a.strict_json(a.checked(old['schedule']))==a.strict_json(a.checked(new['schedule'])),'Training/evaluation schedule changed')
    expected=dict(old['budget']);expected['learned_reference_controls']+=1536;expected['total_backend_executions']+=1536
    require(new['budget']==expected,'Only complete128-per-adapter final controls may change budget')
    hashes={}
    for name in sorted(RUNTIME):
        original=a.checked(old['artifacts']['source/'+name]).read_text(encoding='utf-8-sig')
        current=(ROOT/name).read_text(encoding='utf-8-sig')
        x,y=normalized(name,original,prior=True),normalized(name,current,prior=False)
        require(x==y,'Training/evaluation/control implementation differs beyond the narrow bridge:'+name);hashes[name]=x
    return {'changed_sources':sorted(changed),'added_sources':sorted(ADDED),'normalized_runtime_ast_sha256':hashes,
        'unchanged_old_sources':len(old['sources'])-len(changed),'unchanged_model_teacher_collector_and_ppo':True}


def inputs(m,pin):
    old=a.manifest(a.checked({'path':str(INPUT),'sha256':INPUT_SHA}));a.capsule(old,old['sources'])
    proof=compatible(old,m);source_guard(m)
    d=exact_manifest(DIAGNOSTIC);v=exact_manifest(AUDIT)
    require(d['passed'] is v['passed'] is True and d['proposal']==v['proposal']==binding(INPUT)
        and v['diagnostic']==binding(DIAGNOSTIC) and d['counts']==v['counts']==diagnostic_counts()
        and v['verified_ppo_updates']==24 and v['verified_supervised_replays']==6
        and v['verified_information_controls']==12 and v['verified_typed_migrations']==3
        and v['verified_migration_actor_contexts']==384 and v['verified_tactical_fixtures']==24
        and d['primary_training_credit']==v['primary_training_credit']==0,'Complete prior training/teacher/privacy/migration audit required')
    for phase in ('diagnostic-01','audit-01'):
        r=a.strict_json(START/phase/'command.json');normal_exit(r,outer=True)
        require(r['normal_completion'] is True and a.strict_json(START/phase/'power-released.json')['released'] is True,'Missing normal prior capture')
    for seed in old['design']['training_seeds']:
        for arm in old['design']['arms']:
            folder=DIAGNOSTIC.parent/str(seed)/arm/'round-1/recovery-command'
            normal_exit(a.strict_json(folder/'command.json'),outer=True)
            require(a.strict_json(folder/'power-released.json')['released'] is True,'Prior recovery power was not released')
    return old,proof


def models_after(m,old,seed,arm):
    folder=DIAGNOSTIC.parent/str(seed)/arm
    models,opt,_=initialize(m,seed,arm)
    p=folder/'round-1/after/run-manifest.json';r=exact_manifest(p)
    expected=session_contract(old,INPUT,seed,arm,folder,True)
    state=torch.load(a.checked(r['artifacts']['state.pt']),map_location='cpu',weights_only=True)
    require(r['contract']==state['contract']==expected and state_hash(state)==r['state_sha256']
        and r['cursor']==state['cursor'] and state['cursor']['games']==128 and set(state['models'])==set(models),'Prior checkpoint binding/contract/cursor drift')
    for k,model in models.items():
        model.load_state_dict(state['models'][k],strict=True)
        if hasattr(model,'check_static'):model.check_static()
    require({k:parameter_hash(v) for k,v in models.items()}==r['versions'],'Prior learned model versions differ')
    opt.load_state_dict(state['optimizer']);optimizer_boundary(opt,models['learner'],m['learner'],r['cursor']['steps']);restore_rng(state['rng'])
    return models,binding(p)


def execute(proposal,sha,out):
    from .tactical_diagnostic import learned_control
    m,_,corpora=load(proposal,sha);pin=binding(Path(proposal));old,proof=inputs(m,pin)
    out=fresh_output(Path(out));out.mkdir();cases=[];deadline=time.perf_counter()+800
    for seed in m['design']['training_seeds']:
        for arm in m['design']['arms']:
            models,ck=models_after(m,old,seed,arm);folder=out/str(seed)/arm;folder.parent.mkdir(exist_ok=True)
            learned_control(folder,m,proposal,corpora,models,seed,arm,deadline,count=8)
            rows=control_rows(seed,arm,m['pool']['selected']['train'],8)
            cases.append({'seed':seed,'arm':arm,'checkpoint':ck,'parameters':parameter_hash(models['learner']),
                'contexts_sha256':digest(rows),'strata':sorted({(r['mode'],r['learner_side']) for r in rows}),
                'own_teams':sorted({m['pool']['selected']['train'][r['teams'][r['learner_side']]] for r in rows}),'executions':16})
            write_json(out/'progress.json',{'completed_cases':len(cases),'executions':sum(r['executions'] for r in cases)})
    source_guard(m)
    return seal(out,{'schema':'tactical-learned-role-controls-v1','passed':True,'proposal':pin,'prior_proposal':binding(INPUT),
        'prior_diagnostic':binding(DIAGNOSTIC),'prior_audit':binding(AUDIT),'compatibility':proof,'cases':cases,
        'executions':192,'primary_training_credit':0,'new_optimizer_steps':0,'fresh_final_scores_inspected':False,'long_launch_authority':False})




def audit_prior_control_records(folder,m,models,seed,arm):
    # Explicit historical selector. Never use this legacy scope for new output.
    from .diverse_design import contexts
    from .tactical_protocol import opponent_rows
    from .experiment_storage import checked_index,read_batch
    from .tactical_learning import TacticalPopulation,pack_and_audit
    rows=opponent_rows(contexts(seed,'tactical-control-'+arm,m['pool']['selected']['train'],8),'predecessor')
    indices=[];dex=a.strict_json(a.checked(m['dex']))
    for name in ('original','cached'):
        index=checked_index(folder/name,rows);indices.append(index)
        games=read_batch(folder/name,rows,index)
        pop=TacticalPopulation(models,rows,m['design']['maximum_inference_batch'],dex)
        pack_and_audit(models,pop,games,rows,m['learner'],for_ppo=False)
    require([r['semantic_sha256'] for r in indices[0]]==[r['semantic_sha256'] for r in indices[1]]
        and a.strict_json(folder/'control.json')['passed'] is True,'Prior learned controls changed')
    return 16


def capture_boundary(phase):
    folder=START/phase;r=a.strict_json(folder/'command.json');normal_exit(r,outer=True)
    require(r['normal_completion'] is True and r.get('resource_violation') is None and not r.get('owned_cleanup_pids')
        and a.strict_json(folder/'power-released.json')['released'] is True,'Scope supplement must have a normal durable capture/power release')
    return binding(folder/'command.json')


def audit(proposal,sha,result,out):
    from .tactical_diagnostic import audit_learned_control
    producer_exit=capture_boundary('scope-execute-01')
    m,_,_=load(proposal,sha);pin=binding(Path(proposal));old,proof=inputs(m,pin)
    d=exact_manifest(result);root=Path(result).parent
    require(d['schema']=='tactical-learned-role-controls-v1' and d['passed'] is True and d['proposal']==pin
        and d['prior_proposal']==binding(INPUT) and d['prior_diagnostic']==binding(DIAGNOSTIC)
        and d['prior_audit']==binding(AUDIT) and d['compatibility']==proof,'Wrong supplementary lineage')
    expected=[]
    for seed in m['design']['training_seeds']:
        for arm in m['design']['arms']:
            models,ck=models_after(m,old,seed,arm)
            require(audit_prior_control_records(DIAGNOSTIC.parent/str(seed)/arm/'learned-control',m,models,seed,arm)==16,'Incomplete prior controls')
            require(audit_learned_control(root/str(seed)/arm,m,models,seed,arm,count=8)==16,'Incomplete fresh role controls')
            rows=control_rows(seed,arm,m['pool']['selected']['train'],8)
            expected.append({'seed':seed,'arm':arm,'checkpoint':ck,'parameters':parameter_hash(models['learner']),
                'contexts_sha256':digest(rows),'strata':sorted({(r['mode'],r['learner_side']) for r in rows}),
                'own_teams':sorted({m['pool']['selected']['train'][r['teams'][r['learner_side']]] for r in rows}),'executions':16})
    # JSON stores tuples as lists.
    import json
    expected=json.loads(json.dumps(expected))
    require(d['cases']==expected and d['executions']==192 and d['primary_training_credit']==d['new_optimizer_steps']==0
        and d['fresh_final_scores_inspected'] is False,'Supplementary scope/count/model drift')
    out=fresh_output(Path(out));out.mkdir();source_guard(m)
    return seal(out,{'schema':'tactical-learned-role-controls-audit-v1','passed':True,'proposal':pin,'supplement':binding(Path(result)),
        'prior_proposal':binding(INPUT),'prior_diagnostic':binding(DIAGNOSTIC),'prior_audit':binding(AUDIT),'compatibility':proof,
        'producer_exit':producer_exit,'verified_prior_control_executions':192,'executions':192,'verified_cases':12,'strata_per_case':[['cts',0],['cts',1],['ots',0],['ots',1]],
        'primary_training_credit':0,'new_optimizer_steps':0,'unchanged_prior_executions':4928,'total_diagnostic_executions':5120})


def verify(m,pin,receipt):
    """Used only with a separately issued independent integration receipt."""
    old,proof=inputs(m,pin);r=exact_manifest(a.checked(receipt));s=exact_manifest(a.checked(r['supplement']))
    producer_exit=capture_boundary('scope-execute-01');capture_boundary('scope-audit-01')
    require(r['schema']=='tactical-learned-role-controls-audit-v1' and r['passed'] is True and r['proposal']==pin
        and r['prior_proposal']==binding(INPUT) and r['prior_diagnostic']==binding(DIAGNOSTIC) and r['prior_audit']==binding(AUDIT)
        and r['producer_exit']==producer_exit and r['compatibility']==proof and r['executions']==192 and r['verified_cases']==12
        and r['verified_prior_control_executions']==192 and r['strata_per_case']==[['cts',0],['cts',1],['ots',0],['ots',1]]
        and r['primary_training_credit']==r['new_optimizer_steps']==0 and r['total_diagnostic_executions']==5120
        and s['proposal']==pin and s['passed'] is True and s['compatibility']==proof,'Exact fresh learned role/mode supplement required')
    return r
