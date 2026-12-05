"""Separate policy contract over a reversible canonical actor representation."""
from __future__ import annotations

import torch
import time
import math
from dataclasses import replace

from .actor_coordinates import canonical
from .batched_rollout import BatchedPolicy, BatchedCollector
from .restricted_capability import require
from .restricted_collector import PolicyDecision
from .smoke_model import SmokeModel, NeuralPolicy, from_json, encode, conditional_log_prob
from .smoke_ppo import prepare_game
from . import session_checkpoint

FEATURE_VERSION = 'canonical-actor-coordinates-v1'
MODEL_VERSION = 'canonical-shared-preview-score-v2'


class CoordinateModel(torch.nn.Module):
    def __init__(self, config, vocabulary):
        super().__init__()
        self.config, self.vocabulary = dict(config), dict(vocabulary)
        self.base = SmokeModel(config, vocabulary)
        self.preview_member_score = torch.nn.Sequential(torch.nn.Linear(32,64),torch.nn.GELU(),torch.nn.Linear(64,1))

    def forward(self, batch):
        # Same typed backbone and conditional move policy as the frozen smoke
        # model. The new shared member score augments each autoregressive pick;
        # it neither fixes lead order nor changes the complete360-party law.
        m=self.base;d=self.config['width']
        x=m.kind(batch['kind'])+m.position(batch['position'])+m.numeric(batch['numeric'])
        for i,embedding in enumerate(m.categories):x=x+embedding(batch['categories'][:,:,i])
        raw=batch['context'];b,c,length=raw.shape;mask=raw.ne(0)
        byte=m.byte(raw).reshape(b*c,length,16).transpose(1,2)
        byte=torch.nn.functional.gelu(m.byte_conv(byte)).transpose(1,2).reshape(b,c,length,16)
        pooled=(byte*mask.unsqueeze(-1)).sum(2)/mask.sum(2).clamp_min(1).unsqueeze(-1)
        pos=torch.arange(c,device=x.device).unsqueeze(0).expand(b,c)
        context=m.byte_project(pooled)+m.context_kind(batch['context_kind'])+m.context_position(pos)
        cls=m.cls.expand(b,1,d)+m.phase(batch['phase']).unsqueeze(1)
        valid=torch.cat((torch.ones(b,1,dtype=torch.bool,device=x.device),batch['valid'],batch['context_valid']),1)
        encoded=m.norm(m.encoder(torch.cat((cls,x,context),1),src_key_padding_mask=~valid))
        state,own=encoded[:,0],encoded[:,1:7];value=m.value(state).squeeze(-1).tanh()
        result=torch.full(batch['candidate_valid'].shape,-torch.inf,device=x.device)
        move=(~batch['preview']).nonzero().flatten()
        if len(move):
            pairs=batch['candidates'][move,:,:2];q0,q1,qi=m.queries(state[move]).chunk(3,-1)
            first=q0@m.action.weight.T/math.sqrt(d)
            aa,bb=m.action(pairs[:,:,0]),m.action(pairs[:,:,1])
            scores=((q1.unsqueeze(1)*bb)+(qi.unsqueeze(1)*aa*bb)).sum(-1)/math.sqrt(d)
            result[move]=conditional_log_prob(first,scores,pairs,batch['candidate_valid'][move])
        preview=batch['preview'].nonzero().flatten()
        if len(preview):
            orders=batch['candidates'][preview,:,:4];n,p,_=orders.shape
            h=m.preview_query(state[preview]).unsqueeze(1).expand(n,p,d).reshape(-1,d)
            roster=own[preview]
            member=self.preview_member_score(batch['numeric'][preview,:6]).squeeze(-1)
            chosen=torch.zeros(n,p,6,dtype=torch.bool,device=x.device);lp=torch.zeros(n,p,device=x.device)
            for k in range(4):
                scores=torch.einsum('npd,nrd->npr',h.reshape(n,p,d),roster)/math.sqrt(d)+member.unsqueeze(1)
                logs=scores.masked_fill(chosen,-torch.inf).log_softmax(-1)
                pick=orders[:,:,k];lp=lp+logs.gather(2,pick.unsqueeze(-1)).squeeze(-1)
                chosen=chosen.scatter(2,pick.unsqueeze(-1),True)
                selected=roster.gather(1,pick.unsqueeze(-1).expand(n,p,d))
                h=m.preview_recurrence(selected.reshape(-1,d),h)
            result[preview]=lp.masked_fill(~batch['candidate_valid'][preview],-torch.inf)
        safe=result.masked_fill(~batch['candidate_valid'],0)
        return result,value,-(result.exp()*safe).sum(-1)


class CoordinatePolicy(NeuralPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.coordinate_seconds = 0.

    def select(self, actor):
        begin = time.perf_counter()
        chart = canonical(actor)
        self.coordinate_seconds += time.perf_counter() - begin
        decision = super().select(chart.actor)
        return PolicyDecision(chart.to_original[decision.candidate], decision.log_probability, decision.value, decision.version)


class CoordinateBank(BatchedPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.metrics['coordinate_seconds'] = 0.

    def select_many(self, requests):
        begin = time.perf_counter()
        charts = {key: canonical(actor) for key, actor in requests}
        self.metrics['coordinate_seconds'] += time.perf_counter() - begin
        require(len(charts) == len(requests), 'Duplicate actor sampling key')
        result = super().select_many([(key, chart.actor) for key, chart in charts.items()])
        return {key: PolicyDecision(charts[key].to_original[d.candidate], d.log_probability, d.value, d.version)
                for key, d in result.items()}


def collector(pool, team_ids, model, rows, **kwargs):
    result = BatchedCollector(pool, team_ids, model, rows, **kwargs)
    result.policy = CoordinateBank(model, rows, result.policy.maximum_batch)
    return result


def prepare(game, config, version, gamma=1., lam=.95):
    # Validate the original request-relative chains before changing coordinates.
    # Otherwise an erroneous relabeling in next_actor could be normalized away.
    raw_samples=iter(prepare_game(game,config,version,gamma,lam))
    samples=[]
    for rows in game['trajectories']:
        for t in rows:
            chart = canonical(from_json(t['actor']))
            samples.append(replace(next(raw_samples),encoded=encode(chart.actor,config),candidate=chart.to_canonical[t['candidate']]))
    return samples


def resume_checkpoint(path, sha256, model, optimizer, pool, contract):
    require(contract['feature_version'] == FEATURE_VERSION, 'Coordinate checkpoint feature version changed')
    result, cursor = session_checkpoint.load(path, sha256, model, optimizer, pool, contract)
    bank = CoordinateBank(model, result.rows, result.policy.maximum_batch)
    bank.restore(result.policy.state())
    result.policy = bank
    return result, cursor
