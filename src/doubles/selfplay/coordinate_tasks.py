"""Full-network learnability diagnostics with explicit synthetic task semantics.

The one-step task oracle is not a damage calculator or a battle policy input.
These labels/weights never feed battle PPO. Held-out examples are coordinate
changes of visible toy states, not held-out team-family or strength evaluation.
"""
from __future__ import annotations

import copy
import itertools
import json
import shutil
from pathlib import Path
import time

import numpy as np
import torch

from .actions import SemanticAction
from .actor_coordinates import canonical, relabel
from .campaign_preparation import binding, fresh_output, seal
from .coordinate_policy import CoordinateModel, FEATURE_VERSION, MODEL_VERSION
from .general_observation import GeneralActorView
from .provenance import canonical_bytes, write_json, digest
from .restricted_capability import ROOT, require
from .smoke_model import from_json, encode, collate, seed_runtime, parameter_hash


def _move(slot, move=1, target=1):
    return SemanticAction('move', slot, move_slot=move, target=target).encode()


def dataset(dex):
    move_ids = {row['id']: row['numeric_id'] for row in dex['moves']}
    base = json.loads((ROOT/'tmp/selfplay-p3aq-start-01/actor-move-0.json').read_text())
    preview = json.loads((ROOT/'tmp/selfplay-p3aq-start-01/actor-preview-0.json').read_text())
    tasks = {name: [] for name in ('coordinated-targeting', 'protect-plus-attack', 'switching-restrictions',
                                   'target-remapping', 'ordered-preview')}
    for variant in range(4):
        def state():
            dto = copy.deepcopy(base)
            return dto, json.loads(bytes(dto['observation']['context']))
        def hp(dto, context, *, own=False, ordinal=0, amount=50):
            if own:
                p = dto['observation']['own'][ordinal];p[6] = amount
                row = context['public']['creatures'].get(f'ally:r{ordinal}')
                if row:
                    row['hp']['exact'] = {'hp': amount, 'max_hp': p[7]}
                    row['hp']['fraction'] = amount / p[7]
            else:
                row = dto['observation']['foe'][ordinal];row[2:5] = [amount]*3
                value = context['public']['creatures'][f'foe:seen{ordinal}']['hp']
                value['fraction'] = amount / 100;value['fraction_interval'] = [amount/100]*2
        def finish(name, dto, context, pairs, wanted, description):
            dto['observation']['context'] = list(canonical_bytes(context))
            dto['pairs'] = [list(p) for p in pairs]
            actor = from_json(dto)
            target = pairs.index(wanted)
            tasks[name].append({'actor': actor, 'target': target, 'description': description, 'variant': variant})
        low = variant % 2
        dto, context = state()
        hp(dto, context, ordinal=low, amount=10+variant);hp(dto, context, ordinal=1-low, amount=85)
        pairs = list(itertools.product([_move(0,target=t) for t in (1,2)], [_move(1,target=t) for t in (1,2)]))
        wanted = (_move(0,target=low+1), _move(1,target=low+1))
        finish('coordinated-targeting', dto, context, pairs, wanted, 'Both attacks target the visibly lower-HP foe; one-step oracle, no battle damage claim')
        moved = relabel(tasks['coordinated-targeting'][-1]['actor'], roster=(2,5,1,4,0,3),
            ally=(1,0) if variant%2 else (0,1), foe=(1,0))
        tasks['target-remapping'].append({'actor': moved, 'target': pairs.index(wanted),
            'description': 'Same focus-fire oracle after own/foe active-slot and roster remapping', 'variant': variant})

        dto, context = state();vulnerable = variant % 2
        for slot in range(2):
            hp(dto, context, own=True, ordinal=slot, amount=10 if slot==vulnerable else 160)
            dto['observation']['own_moves'][slot][3] = [move_ids['protect'],16,16]
            context['own_menu'][slot]['moves'][3] = {'id':'protect','move':'Protect','pp':16,'maxpp':16,
                                                    'target':'self','disabled':False}
        options = [[_move(slot,target=1),_move(slot,move=4,target=-(slot+1))] for slot in range(2)]
        pairs = list(itertools.product(*options))
        wanted = tuple(options[slot][int(slot==vulnerable)] for slot in range(2))
        finish('protect-plus-attack', dto, context, pairs, wanted, 'Synthetic sets: vulnerable ally Protects; partner attacks; only both legal commands succeed')

        dto, context = state();bench = 2 + variant%2
        for ordinal in (2,3):
            hp(dto, context, own=True, ordinal=ordinal, amount=165 if ordinal==bench else 20)
        context['own_menu'][1]['trapped'] = True
        hp(dto, context, own=True, ordinal=0, amount=10)
        hp(dto, context, ordinal=low, amount=12);hp(dto, context, ordinal=1-low, amount=85)
        first = [_move(0,target=1),3,4] # switch codes3/4 -> own r2/r3
        second = [_move(1,target=1),_move(1,target=2)]
        pairs = list(itertools.product(first,second))
        wanted = (bench+1,_move(1,target=low+1))
        finish('switching-restrictions', dto, context, pairs, wanted,
               'Switch vulnerable ally to healthier brought bench; trapped partner attacks lower-HP foe; active/unbrought/double switches excluded')

        dto = copy.deepcopy(preview)
        scores = np.roll([200,180,160,140,120,100],variant).tolist()
        for i,value in enumerate(scores):
            dto['observation']['own'][i][6:8] = [value,value]
            dto['observation']['stats'][i][0] = value
        actor = from_json(dto);wanted = sorted(range(6),key=lambda i:-scores[i])[:4]
        target = dto['preview_orders'].index(wanted)
        tasks['ordered-preview'].append({'actor':actor,'target':target,
            'description':'Synthetic visible max-HP ranking: submit highest four in descending order, including two ordered leads', 'variant':variant})
    return tasks


def encoded_task(rows, model_config):
    charts = [canonical(row['actor']) for row in rows]
    return [encode(chart.actor,model_config) for chart in charts], [chart.to_canonical[row['target']]
            for row,chart in zip(rows,charts,strict=True)]


def run(out, device, config, learner_config, vocabulary, dex, source_contract):
    out=fresh_output(out);out.mkdir();tasks=dataset(dex);settings=config['tasks'];results=[]
    require(list(tasks)==settings['names'],'Curated task design changed')
    for name in source_contract:
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    begin=time.perf_counter()
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    for task_index,(name,rows) in enumerate(tasks.items()):
        seed_runtime(settings['seed']+task_index)
        model=CoordinateModel(learner_config['model'],vocabulary).to(device).eval()
        optimizer=torch.optim.AdamW(model.parameters(),lr=settings['learning_rate'],weight_decay=0.)
        encoded,targets=encoded_task(rows,model.config);batch=collate(encoded,device)
        target=torch.tensor(targets,device=device);initial_hash=parameter_hash(model)
        def score():
            with torch.no_grad():
                lp,v,_=model(batch);return lp.gather(1,target[:,None]).flatten().exp().cpu().tolist(),(lp.argmax(1)==target).cpu().tolist()
        initial,_=score();losses=[];gradient_heads=set();start=time.perf_counter()
        for step in range(settings['steps']):
            optimizer.zero_grad(set_to_none=True);lp,value,_=model(batch)
            loss=-lp.gather(1,target[:,None]).mean()+.05*(value-1).square().mean()
            require(bool(torch.isfinite(loss)),'Nonfinite curated objective')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            require(float(norm)>0,'Zero curated gradient')
            if step in (0,settings['steps']-1):
                for key,p in model.named_parameters():
                    if p.grad is not None and bool(p.grad.abs().sum()>0):gradient_heads.add(key)
            optimizer.step()
            if step in (0,settings['steps']-1):losses.append(float(loss.detach()))
        final,correct=score();maximum_error=0.;transfer=[]
        for i,row in enumerate(rows):
            transformed=relabel(row['actor'],roster=(5,3,0,2,1,4),opponent_preview=(4,0,3,5,2,1),
                ally=(0,1) if row['actor'].phase=='preview' else (1,0),
                foe=(0,1) if row['actor'].phase=='preview' else (1,0))
            chart=canonical(transformed);require(chart.actor.as_json()==canonical(row['actor']).actor.as_json(),
                'Held-out coordinate chart changed')
            with torch.no_grad():
                lp,_,_=model(collate([encode(chart.actor,model.config)],device))
                probability=float(lp[0,chart.to_canonical[row['target']]].exp())
            maximum_error=max(maximum_error,abs(probability-final[i]));transfer.append(probability)
        passed=min(final)>=settings['minimum_winning_probability'] and all(correct) and sum(final)/len(final)-sum(initial)/len(initial)>=settings['minimum_mean_probability_gain'] and maximum_error<5e-5
        results.append({'name':name,'states':len(rows),'steps':settings['steps'],'initial_probabilities':initial,
            'final_probabilities':final,'uniform_probabilities':[1/len(r['actor'].preview_orders if r['actor'].phase=='preview' else r['actor'].pairs) for r in rows],
            'greedy_correct':correct,'held_out_coordinate_probabilities':transfer,'maximum_coordinate_probability_error':maximum_error,
            'losses':losses,'gradient_parameters':sorted(gradient_heads),'initial_parameter_sha256':initial_hash,
            'final_parameter_sha256':parameter_hash(model),'seconds':time.perf_counter()-start,'passed':passed})
        folder=out/name;folder.mkdir()
        from . import rollout_storage
        rollout_storage.write(folder/'states.json.gz',[dict(row,actor=row['actor'].as_json()) for row in rows])
        torch.save(model.state_dict(),folder/'diagnostic-model.pt')
        write_json(out/'progress.json',{'tasks':results})
    payload={'schema':'canonical-policy-curated-tasks-v1','feature_version':FEATURE_VERSION,'model_version':MODEL_VERSION,
        'config':config['tasks'],'sources':source_contract,'source_digest':digest(source_contract),'results':results,
        'passed':all(r['passed'] for r in results),'training_credit':0,'new_environment_games':0,
        'initialization':'Each task independently from scratch; these weights never enter the battle PPO pilot',
        'objective':'Supervised diagnostic NLL from explicit one-step oracles, with value regression to +1; not battle PPO',
        'parameter_count':sum(p.numel() for p in model.parameters()),'device':device,
        'fixture_inputs':{name:binding(ROOT/name) for name in ('tmp/selfplay-p3aq-start-01/actor-move-0.json',
                                                            'tmp/selfplay-p3aq-start-01/actor-preview-0.json')},
        'seconds':time.perf_counter()-begin,'strength':'unmeasured',
        'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else 0,
        'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved() if device=='cuda' else 0}
    from .session_checkpoint import source_guard
    source_guard({'sources':source_contract,'source_digest':digest(source_contract)})
    return seal(out,payload)
