"""Named public-fact policy residual with explicit parent/AdamW migration.

All parent tensors and inherited moments transfer exactly. New output layers
start at zero, preserving the mathematical parent policy (normalization may
round at floating point precision). New Adam moments are zero at the continuing
per-parameter clock zero; inherited parameters retain their existing clocks.
"""
from __future__ import annotations
import copy,time
from collections import OrderedDict
from torch.nn import functional as F
import torch
from torch import nn
from .coordinate_policy import CoordinateModel
from .batched_rollout import BatchedPolicy
from .diverse_coordinates import canonical
from .actor_coordinates import canonical as original_canonical
from .smoke_model import collate,parameter_hash
from .smoke_ppo import state_hash,rng_state
from .restricted_collector import PolicyDecision
from .restricted_capability import require
from .batched_pilot import optimizer_for
from .tactical_features import SCHEMA,codec,encode
from .provenance import digest
from .tactical_static import PublicFacts,take


class TypedDexModel(CoordinateModel):
    def __init__(self,config,vocabulary,dex):
        super().__init__(config,vocabulary)
        self.config={**config,'public_dex_codec':codec(dex)}
        self.facts=PublicFacts(dex);self.schema=SCHEMA
        self.typed_action=nn.Sequential(nn.Linear(2*self.facts.T+38,64),nn.GELU(),nn.Linear(64,1))
        self.typed_member=nn.Sequential(nn.Linear(self.facts.T+14,64),nn.GELU(),nn.Linear(64,1))
        self._fact_cache=OrderedDict();self.cache_bytes=0;self.cache_limit=96*2**20
        self.cache_hits=self.cache_misses=0
        self.typed_order=nn.Parameter(torch.tensor([4.,3.,2.,1.]))
        for head in (self.typed_action,self.typed_member):nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)

    def forward(self,batch):
        numeric=batch['numeric'].clone();kind=batch['kind']
        for k,a,b in ((1,7,16),(2,10,18),(7,8,29)):
            numeric[:,:,a:b]=numeric[:,:,a:b].masked_fill((kind==k).unsqueeze(-1),0)
        legacy=dict(batch,numeric=numeric);base,value,_=super().forward(legacy)
        state=self.facts.rows(batch);delta=torch.zeros_like(base)
        normal=(~batch['preview']).nonzero().flatten();preview=batch['preview'].nonzero().flatten()
        if len(normal):
            sub={k:v[normal] for k,v in batch.items()};s={k:v[normal] for k,v in state.items()}
            a,b=self.cached_features(sub,s,preview=False)
            delta[normal]=(self.typed_action(a)+self.typed_action(b)).squeeze(-1)*10
        if len(preview):
            sub={k:v[preview] for k,v in batch.items()};s={k:v[preview] for k,v in state.items()}
            features=self.cached_features(sub,s,preview=True);member=self.typed_member(features).squeeze(-1)
            orders=sub['candidates'][:,:,:4];scores=member[:,None,:].expand(-1,orders.shape[1],-1).gather(2,orders)
            delta[preview]=(scores*self.typed_order).sum(-1)*10
        logits=(base+delta).masked_fill(~batch['candidate_valid'],-torch.inf)
        lp=logits.log_softmax(-1);safe=lp.masked_fill(~batch['candidate_valid'],0)
        return lp,value,-(lp.exp()*safe).sum(-1)

    def cached_features(self,batch,state,*,preview):
        # Full SHA256 of every categorical/numeric/candidate fact read by this
        # pure encoder. Twelve22-bit limbs are exact float32 integers. Public
        # static tables are immutable and model-local. No cache is checkpointed.
        fi=self.facts.index(batch,7,0)[0];br=torch.arange(len(fi),device=fi.device)
        keys=[tuple(int(x) for x in row) for row in batch['numeric'][br,fi,17:29].detach().cpu().tolist()]
        entries={};missing=[]
        for i,key in enumerate(keys):
            if key in self._fact_cache:
                entry,size=self._fact_cache.pop(key);self._fact_cache[key]=(entry,size);entries[i]=entry;self.cache_hits+=1
            else:missing.append(i);self.cache_misses+=1
        if missing:
            ix=torch.tensor(missing,device=fi.device);sub={k:v[ix] for k,v in batch.items()};s={k:v[ix] for k,v in state.items()}
            values=self.facts.member_features(sub,s) if preview else [self.facts.action_features(sub,s,k) for k in (0,1)]
            for j,i in enumerate(missing):
                if preview:
                    entry=values[j].detach().clone();size=entry.numel()*entry.element_size()
                else:
                    n=int(batch['candidate_valid'][i].sum());entry=[];size=0
                    for slot in (0,1):
                        positions={}
                        for pos,code in enumerate(batch['candidates'][i,:n,slot].detach().cpu().tolist()):positions.setdefault(code,pos)
                        codes=sorted(positions);index=torch.full((147,),-1,device=fi.device,dtype=torch.long)
                        index[torch.tensor(codes,device=fi.device)]=torch.arange(len(codes),device=fi.device)
                        data=values[slot][j,[positions[c] for c in codes]].detach().clone();entry.append((index,data))
                        size+=index.numel()*index.element_size()+data.numel()*data.element_size()
                    entry=(n,entry)
                entries[i]=entry
                if size<=self.cache_limit:
                    if keys[i] in self._fact_cache:
                        _,old_size=self._fact_cache.pop(keys[i]);self.cache_bytes-=old_size
                    while self.cache_bytes+size>self.cache_limit and self._fact_cache:
                        _,(_,old_size)=self._fact_cache.popitem(last=False);self.cache_bytes-=old_size
                    self._fact_cache[keys[i]]=(entry,size);self.cache_bytes+=size
        if preview:return torch.stack([entries[i] for i in range(len(keys))])
        result=[];width=batch['candidates'].shape[1]
        for slot in (0,1):
            rows=[]
            for i in range(len(keys)):
                n,data=entries[i];lookup,features=data[slot];index=lookup[batch['candidates'][i,:n,slot]]
                require(bool((index>=0).all()),'Public feature cache candidate/key mismatch')
                rows.append(F.pad(features[index],(0,0,0,width-n)))
            result.append(torch.stack(rows))
        require(self.cache_bytes<=self.cache_limit,'Public fact cache exceeded its bound')
        return result

    def check_static(self):self.facts.check()


def migrate(parent,optimizer,m,seed):
    from . import archival_contract as archive
    dex=archive.strict_json(archive.checked(m['dex']));device=next(parent.parameters()).device
    rng_before=state_hash(rng_state())
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(int(digest([SCHEMA,seed]),16) % (2**31))
        model=TypedDexModel(parent.config,parent.vocabulary,dex).to(device).eval()
    require(state_hash(rng_state())==rng_before,'Typed migration changed continuing random streams')
    old=parent.state_dict();missing,unexpected=model.load_state_dict(old,strict=False)
    require(not unexpected and set(missing)==set(model.state_dict())-set(old),'Unexpected parent tensor migration')
    require(all(torch.equal(model.state_dict()[k],v) for k,v in old.items()),'Parent tensors changed during migration')
    opt=optimizer_for(model,m['learner']);old_params=dict(parent.named_parameters());old_moments={}
    for group,target in zip(optimizer.param_groups,opt.param_groups,strict=True):
        target.update({k:copy.deepcopy(v) for k,v in group.items() if k!='params'})
    new=[]
    for name,p in model.named_parameters():
        if name in old_params:
            original=optimizer.state[old_params[name]]
            opt.state[p]={k:v.detach().clone() for k,v in original.items()};old_moments[name]=opt.state[p]
            require(state_hash(opt.state[p])==state_hash(original),'Inherited Adam moment migration drift')
        else:
            new.append(name) # AdamW creates fresh zero moments/step0 on the first actual PPO gradient.
    model.migration={'schema':'public-dex-policy-migration-v1','seed':seed,'parent_parameters':parameter_hash(parent),
        'inherited_tensor_names':sorted(old),'inherited_tensors_sha256':state_hash(old),
        'inherited_moments_sha256':state_hash(old_moments),'new_parameter_names':new,
        'new_parameters_sha256':state_hash({n:p for n,p in model.named_parameters() if n in new}),
        'new_moments':'Uninitialized AdamW state;zero moments and per-parameter clock0 at first PPO gradient',
        'inherited_parameter_clock':256,'new_parameter_clock':0,'initial_output':'Zero residual;normalized mathematical parent policy',
        'static_facts_sha256':model.facts.expected_hash,'value_path':'Inherited value backbone;no static value residual'}
    return model,opt


def optimizer_boundary(optimizer,model,config,global_steps):
    from .three_team_pilot_audit import optimizer_check
    state=optimizer.state_dict()
    if not isinstance(model,TypedDexModel):return optimizer_check(state,config,global_steps)
    names={id(p):n for n,p in model.named_parameters()};mapped={}
    for group,saved in zip(optimizer.param_groups,state['param_groups'],strict=True):
        for p,key in zip(group['params'],saved['params'],strict=True):mapped[key]=(names[id(p)],p)
    require(set(mapped)==set(k for g in state['param_groups'] for k in g['params'])
        and len(mapped)==len(list(model.parameters())),'Typed optimizer parameter coverage drift')
    require(set(state['state'])<=set(mapped),'Foreign typed optimizer state')
    fresh=set(model.migration['new_parameter_names'])
    for is_new,steps in ((False,global_steps),(True,global_steps-256)):
        require(steps>=0,'Typed optimizer clock precedes migration')
        selected={k:r for k,r in state['state'].items() if (mapped[k][0] in fresh)==is_new}
        expected={k for k,(name,p) in mapped.items() if (name in fresh)==is_new} if steps else set()
        require(set(selected)==expected,'Missing/unearned AdamW parameter moments')
        optimizer_check(dict(state,state=selected),config,steps)
        for k,r in selected.items():require(r['exp_avg'].shape==mapped[k][1].shape,'AdamW state mapped to wrong parameter shape')


class TypedBank(BatchedPolicy):
    def __init__(self,*args,optimized=True,deterministic=False,**kwargs):
        super().__init__(*args,**kwargs);self.optimized=optimized;self.deterministic=deterministic
        self.metrics['coordinate_seconds']=0.
        if deterministic:self.version='canonical-argmax-evaluation-v1:'+self.version

    def select_many(self,requests):
        require(len({k for k,_ in requests})==len(requests),'Duplicate typed actor sampling key')
        begin=time.perf_counter();canonicalize=canonical if self.optimized else original_canonical
        charts={k:canonicalize(a) for k,a in requests};self.metrics['coordinate_seconds']+=time.perf_counter()-begin
        begin=time.perf_counter();rows=[(k,encode(c.actor,self.model.config)) for k,c in charts.items()]
        rows.sort(key=lambda x:(x[1].phase==0,len(x[1].context).bit_length(),x[0]))
        self.metrics['encoding_seconds']+=time.perf_counter()-begin;begin=time.perf_counter();result={}
        width=1 if self.deterministic else self.maximum_batch
        for offset in range(0,len(rows),width):
            part=rows[offset:offset+width];batch=collate([r for _,r in part],self.device)
            with torch.no_grad():
                lp,values,_=self.model(batch)
                for i,(key,row) in enumerate(part):
                    n=len(row.candidates)
                    candidate=int(lp[i,:n].argmax()) if self.deterministic else int(torch.multinomial(lp[i,:n].exp(),1,generator=self.generators[key]))
                    result[key]=PolicyDecision(charts[key].to_original[candidate],0. if self.deterministic else float(lp[i,candidate]),float(values[i]),self.version)
            self.metrics['forward_calls']+=1;self.metrics['largest_batch']=max(self.metrics['largest_batch'],len(part))
            self.metrics['maximum_context_chunks']=max(self.metrics['maximum_context_chunks'],max(len(r.context) for _,r in part))
        self.metrics['actors']+=len(rows);self.metrics['inference_seconds']+=time.perf_counter()-begin
        return result
