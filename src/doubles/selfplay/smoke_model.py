"""Small from-scratch typed transformer and exact conditional legal policies.

Smoke architecture only, not full P4 or a disclosed author's network. All model
input derives from one GeneralActorView. Persistent context is never truncated;
only the explicitly versioned public event window is bounded.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import time

import numpy as np
import torch
from torch import nn

from .actions import CODEC_SIZE
from .general_observation import GeneralActorView
from .provenance import canonical_bytes
from .restricted_capability import require
from .restricted_collector import PolicyDecision

FEATURE_VERSION='typed-actor-smoke-v1'
ACTION_VERSION='conditional-request-slot-v2+ordered-four-ar-v1'
KINDS={'own':0,'own_move':1,'foe':2,'foe_move':3,'preview':4,'sheet':5,'sheet_move':6,'field':7}
PHASES=['preview','move','pivot','replacement','wait','terminal']


def seed_runtime(seed,threads=1):
    import random
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def from_json(data):
    require(set(data)=={'schema','phase','revision','pairs','preview_orders','observation'},'Actor DTO keys changed')
    return GeneralActorView({k:np.array(v,dtype=np.uint8 if k=='context' else np.int32)
        for k,v in data['observation'].items()},data['phase'],data['revision'],
        np.array(data['pairs'],dtype=np.int32),np.array(data['preview_orders'],dtype=np.int32),data['schema'])


@dataclass
class Encoded:
    kind:np.ndarray
    position:np.ndarray
    categories:np.ndarray
    numeric:np.ndarray
    context:np.ndarray
    context_kind:np.ndarray
    candidates:np.ndarray
    phase:int


def encode(actor,config):
    require(type(actor) is GeneralActorView and actor.schema=='general-doubles-v2','Actor contract changed')
    require(actor.phase in PHASES and actor.phase not in ('wait','terminal'),'Only decision actors may enter policy')
    o=actor.observation;tokens=[]
    def add(kind,pos,cats,nums):
        require(len(cats)==5 and len(nums)<=27,'Typed feature layout overflow')
        known=[float(c>=0) for c in cats]
        tokens.append((KINDS[kind],pos,[max(0,int(c)) for c in cats],list(nums)+known+[0.]*(27-len(nums))))
    for i,(own,stats,alloc) in enumerate(zip(o['own'],o['stats'],o['allocations'],strict=True)):
        add('own',i,[own[0],0,own[1],own[2],own[3]],
            [own[4]/3,own[5]/100,own[6]/512,own[7]/512,own[8],own[9],own[10]/7]
            +list(stats/512)+list(alloc[:6]/32)+list(alloc[6:]/31))
    require(len(o['own'])==6,'Six own roster slots required')
    for i,moves in enumerate(o['own_moves']):
        for j,m in enumerate(moves):add('own_move',i*4+j,[0,m[0],0,0,0],[m[1]/64,m[2]/64])
    for p in o['foe']:
        add('foe',int(p[0]),[p[1],0,p[7],p[8],0],list(p[2:7]/100))
    for i,m in enumerate(o['foe_moves']):add('foe_move',i,[0,m[1],0,0,0],[m[0]/6])
    for i,p in enumerate(o['preview']):add('preview',i,[p[0],0,0,0,0],[p[1]/100,p[2]/3])
    for i,p in enumerate(o['sheet']):add('sheet',i,[p[0],0,p[1],p[2],p[3]],[p[4]/3,p[5]/100])
    for i,moves in enumerate(o['sheet_moves']):
        for j,m in enumerate(moves):add('sheet_move',i*4+j,[0,m,0,0,0],[])
    add('field',0,[0]*5,list(o['field']/100))
    context=json.loads(o['context'].tobytes())
    require(set(context)=={'public','own_menu','terminal','own_status_ranges'},'Public context schema changed')
    public=dict(context['public']);events=public.pop('events')
    persistent=dict(context,public=public)
    byte_rows=[];byte_kinds=[];chunk=config['byte_chunk']
    for kind,value in enumerate((persistent,events[-config['recent_events']:])):
        data=np.frombuffer(canonical_bytes(value),dtype=np.uint8).astype(np.int64)+1
        require(math.ceil(len(data)/chunk)<=config['max_context_chunks'],'Persistent context exceeds declared model capacity')
        for offset in range(0,len(data),chunk):
            row=np.zeros(chunk,dtype=np.int64);part=data[offset:offset+chunk];row[:len(part)]=part
            byte_rows.append(row);byte_kinds.append(kind)
    candidates=actor.preview_orders if actor.phase=='preview' else actor.pairs
    require(len(candidates)>0 and len({tuple(r) for r in candidates})==len(candidates),'Empty/duplicate legal candidates')
    if actor.phase=='preview':
        require(candidates.shape==(360,4) and all(len(set(r))==4 and min(r)>=0 and max(r)<6 for r in candidates),'Complete ordered preview required')
    else:require(candidates.shape[1:]==(2,) and candidates.min()>=0 and candidates.max()<CODEC_SIZE,'Action codec changed')
    return Encoded(np.array([t[0] for t in tokens]),np.array([t[1] for t in tokens]),
        np.array([t[2] for t in tokens]),np.array([t[3] for t in tokens],dtype=np.float32),
        np.array(byte_rows),np.array(byte_kinds),candidates.copy(),PHASES.index(actor.phase))


def collate(rows,device):
    b=len(rows);n=max(len(r.kind) for r in rows);c=max(len(r.context) for r in rows);p=max(len(r.candidates) for r in rows)
    result={'kind':torch.zeros(b,n,dtype=torch.long),'position':torch.zeros(b,n,dtype=torch.long),
        'categories':torch.zeros(b,n,5,dtype=torch.long),'numeric':torch.zeros(b,n,32),'valid':torch.zeros(b,n,dtype=torch.bool),
        'context':torch.zeros(b,c,rows[0].context.shape[1],dtype=torch.long),'context_kind':torch.zeros(b,c,dtype=torch.long),
        'context_valid':torch.zeros(b,c,dtype=torch.bool),'candidates':torch.zeros(b,p,4,dtype=torch.long),
        'candidate_valid':torch.zeros(b,p,dtype=torch.bool),'preview':torch.tensor([r.phase==0 for r in rows]),
        'phase':torch.tensor([r.phase for r in rows])}
    for i,r in enumerate(rows):
        n,c,p=len(r.kind),len(r.context),len(r.candidates)
        for name in ('kind','position','categories','numeric'):result[name][i,:n]=torch.as_tensor(getattr(r,name))
        result['valid'][i,:n]=True
        result['context'][i,:c]=torch.as_tensor(r.context);result['context_kind'][i,:c]=torch.as_tensor(r.context_kind)
        result['context_valid'][i,:c]=True
        result['candidates'][i,:p,:r.candidates.shape[1]]=torch.as_tensor(r.candidates)
        result['candidate_valid'][i,:p]=True
    return {k:v.to(device) for k,v in result.items()}


def conditional_log_prob(first_logits,pair_logits,pairs,valid):
    """pi0(feasible first) * pi1(legal second | first), all pairs enumerated."""
    a=pairs[:,:,0];feasible=torch.zeros_like(first_logits,dtype=torch.long).scatter_add(1,a,valid.long())>0
    lp0=first_logits.masked_fill(~feasible,-torch.inf).log_softmax(-1)
    maximum=torch.full_like(first_logits,-torch.inf).scatter_reduce(1,a,pair_logits.masked_fill(~valid,-torch.inf),reduce='amax')
    maximum=maximum.masked_fill(~feasible,0)
    shifted=(pair_logits-maximum.gather(1,a)).masked_fill(~valid,0)
    sums=torch.zeros_like(first_logits).scatter_add(1,a,shifted.exp()*valid)
    normalizer=maximum+sums.clamp_min(torch.finfo(sums.dtype).tiny).log()
    return (lp0.gather(1,a)+pair_logits-normalizer.gather(1,a)).masked_fill(~valid,-torch.inf)


class SmokeModel(nn.Module):
    def __init__(self,config,vocabulary):
        super().__init__();self.config=dict(config);self.vocabulary=dict(vocabulary);d=config['width']
        self.categories=nn.ModuleList(nn.Embedding(vocabulary[k]+1,d) for k in ('species','moves','items','abilities','natures'))
        self.kind=nn.Embedding(8,d);self.position=nn.Embedding(1024,d);self.numeric=nn.Linear(32,d)
        self.byte=nn.Embedding(257,16,padding_idx=0);self.byte_conv=nn.Conv1d(16,16,3,padding=1)
        self.byte_project=nn.Linear(16,d);self.context_kind=nn.Embedding(2,d)
        self.context_position=nn.Embedding(2*config['max_context_chunks'],d)
        self.cls=nn.Parameter(torch.zeros(1,1,d));self.phase=nn.Embedding(6,d)
        layer=nn.TransformerEncoderLayer(d,config['heads'],config['ffn'],dropout=0,batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,config['blocks'],enable_nested_tensor=False)
        self.norm=nn.LayerNorm(d);self.value=nn.Linear(d,1)
        self.action=nn.Embedding(CODEC_SIZE,d);self.queries=nn.Linear(d,3*d)
        self.preview_query=nn.Linear(d,d);self.preview_recurrence=nn.GRUCell(d,d)

    def forward(self,batch):
        d=self.config['width'];x=self.kind(batch['kind'])+self.position(batch['position'])+self.numeric(batch['numeric'])
        for i,embedding in enumerate(self.categories):x=x+embedding(batch['categories'][:,:,i])
        raw=batch['context'];b,c,l=raw.shape;mask=raw.ne(0)
        byte=self.byte(raw).reshape(b*c,l,16).transpose(1,2)
        byte=torch.nn.functional.gelu(self.byte_conv(byte)).transpose(1,2).reshape(b,c,l,16)
        pooled=(byte*mask.unsqueeze(-1)).sum(2)/mask.sum(2).clamp_min(1).unsqueeze(-1)
        pos=torch.arange(c,device=x.device).unsqueeze(0).expand(b,c)
        context=self.byte_project(pooled)+self.context_kind(batch['context_kind'])+self.context_position(pos)
        cls=self.cls.expand(b,1,d)+self.phase(batch['phase']).unsqueeze(1)
        valid=torch.cat((torch.ones(b,1,dtype=torch.bool,device=x.device),batch['valid'],batch['context_valid']),1)
        encoded=self.norm(self.encoder(torch.cat((cls,x,context),1),src_key_padding_mask=~valid))
        state=encoded[:,0];own=encoded[:,1:7];value=self.value(state).squeeze(-1).tanh()
        result=torch.full(batch['candidate_valid'].shape,-torch.inf,device=x.device)
        move=(~batch['preview']).nonzero().flatten()
        if len(move):
            pairs=batch['candidates'][move,:,:2];q0,q1,qi=self.queries(state[move]).chunk(3,-1)
            first=q0@self.action.weight.T/math.sqrt(d)
            aa=self.action(pairs[:,:,0]);bb=self.action(pairs[:,:,1])
            score=((q1.unsqueeze(1)*bb)+(qi.unsqueeze(1)*aa*bb)).sum(-1)/math.sqrt(d)
            result[move]=conditional_log_prob(first,score,pairs,batch['candidate_valid'][move])
        preview=batch['preview'].nonzero().flatten()
        if len(preview):
            orders=batch['candidates'][preview,:,:4];n,p,_=orders.shape
            h=self.preview_query(state[preview]).unsqueeze(1).expand(n,p,d).reshape(-1,d)
            roster=own[preview];chosen=torch.zeros(n,p,6,dtype=torch.bool,device=x.device);lp=torch.zeros(n,p,device=x.device)
            for k in range(4):
                scores=torch.einsum('npd,nrd->npr',h.reshape(n,p,d),roster)/math.sqrt(d)
                logs=scores.masked_fill(chosen,-torch.inf).log_softmax(-1)
                pick=orders[:,:,k];lp=lp+logs.gather(2,pick.unsqueeze(-1)).squeeze(-1)
                # New masks avoid in-place changes to an autograd-saved tensor.
                chosen=chosen.scatter(2,pick.unsqueeze(-1),True)
                selected=roster.gather(1,pick.unsqueeze(-1).expand(n,p,d))
                h=self.preview_recurrence(selected.reshape(-1,d),h)
            result[preview]=lp.masked_fill(~batch['candidate_valid'][preview],-torch.inf)
        safe=result.masked_fill(~batch['candidate_valid'],0)
        entropy=-(result.exp()*safe).sum(-1)
        return result,value,entropy


def parameter_hash(model):
    h=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):h.update(name.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class NeuralPolicy:
    def __init__(self,model,seed,version):
        self.model=model;self.version=version;self.device=next(model.parameters()).device
        self.generator=torch.Generator(device=self.device).manual_seed(seed)
        self.encoding_seconds=self.inference_seconds=0.;self.calls=0;self.maximum_context_chunks=0

    def select(self,actor):
        start=time.perf_counter();row=encode(actor,self.model.config);batch=collate([row],self.device)
        if self.device.type=='cuda':torch.cuda.synchronize()
        self.encoding_seconds+=time.perf_counter()-start;start=time.perf_counter()
        with torch.no_grad():
            lp,v,_=self.model(batch);candidate=int(torch.multinomial(lp[0].exp(),1,generator=self.generator).item())
            result=PolicyDecision(candidate,float(lp[0,candidate]),float(v[0]),self.version)
        self.inference_seconds+=time.perf_counter()-start;self.calls+=1
        self.maximum_context_chunks=max(self.maximum_context_chunks,len(row.context))
        return result
