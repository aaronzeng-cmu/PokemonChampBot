"""Zero-residual behavior/moment migration checks,not new battle executions."""
import torch
from .tactical_features import encode
from .tactical_learning import initialize
from .smoke_model import from_json,collate
from .diverse_coordinates import canonical
from .provenance import digest
from .restricted_capability import require


def migration_controls(m,labels):
    rows=[]
    for phase in ('preview','move','pivot','replacement'):
        part=sorted([r for r in labels if r['actor']['phase']==phase],key=lambda r:digest(['migration-actors-v1',r['actor_sha256']]))
        require(len(part)>=32,'Migration actor phase floor');rows+=part[:32]
    result=[]
    for seed in m['design']['training_seeds']:
        base,_,_=initialize(m,seed);models,optimizer,_=initialize(m,seed,'typed-teacher-mixed')
        old,new=base['learner'],models['learner'];error=value_error=0.
        for start in range(0,len(rows),8):
            actors=[canonical(from_json(r['actor'])).actor for r in rows[start:start+8]]
            with torch.no_grad():
                x=old(collate([encode(a,old.config) for a in actors],next(old.parameters()).device))
                y=new(collate([encode(a,new.config) for a in actors],next(new.parameters()).device))
            valid=torch.isfinite(x[0]);require(torch.equal(valid,torch.isfinite(y[0])),'Migration candidate mask drift')
            error=max(error,float((x[0][valid]-y[0][valid]).abs().max()))
            value_error=max(value_error,float((x[1]-y[1]).abs().max()))
        require(error<=1e-5 and value_error<=1e-6,'Zero-residual parent function migration drift')
        new.check_static()
        result.append({'seed':seed,'actor_contexts':len(rows),'actor_sha256':[r['actor_sha256'] for r in rows],
            'maximum_log_probability_error':error,'maximum_value_error':value_error,'migration':new.migration,
            'new_battles':0,'primary_training_credit':0})
    return result
