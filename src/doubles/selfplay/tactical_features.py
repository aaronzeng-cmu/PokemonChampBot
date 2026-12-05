"""Public static facts in unused learner feature slots; P2 DTO is unchanged.

The inherited network receives exactly its legacy numeric input. The named
residual reads these extra slots; frozen collate/PPO/auditors need no changes.
Every extra fact derives from a detached actor and a pinned public Dex.
"""
from __future__ import annotations
from dataclasses import replace
import json
import hashlib
import numpy as np
from .smoke_model import encode as legacy_encode
from .provenance import digest
from .restricted_capability import require

SCHEMA='typed-public-dex-policy-residual-v1'
STATS=('hp','atk','def','spa','spd','spe')


def codec(dex):
    return {'schema':SCHEMA,'dex_sha256':digest(dex),
        'types':{r['id']:r['numeric_id'] for r in dex['types']},
        'moves':{r['id']:r['numeric_id'] for r in dex['moves']}|{'recharge':0},
        'species':{r['id']:r['numeric_id'] for r in dex['species']},
        'species_types':{str(r['numeric_id']):r['types'] for r in dex['species']}}


def augment(row, rules):
    require(rules['schema']==SCHEMA,'Typed static codec schema drift')
    chunks=row.context[row.context_kind==0].reshape(-1);data=bytes((chunks[chunks!=0]-1).astype(np.uint8))
    context=json.loads(data);public=context['public'];creatures=public['creatures'];numeric=row.numeric.copy()
    def types(record, fallback):
        values=record.get('types')
        if values is None:values=fallback
        require(len(values)<=3,'Explicit triple-type feature capacity exceeded')
        return [rules['types'][t.lower()] for t in values]+[0]*(3-len(values))
    def species_id(value, fallback):
        return rules['species'].get(''.join(c for c in (value or '').lower() if c.isalnum()),fallback)
    def boosts(record):return [record.get('boosts',{}).get(s,0) for s in STATS[1:]]
    for i in range(6):
        own=int(row.categories[i,0]);slot=int(round(row.numeric[i,5]))
        key=public['active']['ally'][slot] if slot>=0 else 'ally:r'+str(i)
        record=creatures.get(key,{})
        idx=np.flatnonzero((row.kind==1)&(row.position==i*4));require(len(idx)==1,'One first move token per own member')
        extra=types(record,rules['species_types'].get(str(own),[]))
        extra+=[species_id(record.get('species'),own)]+boosts(record)
        numeric[idx[0],7:16]=extra
    for idx in np.flatnonzero(row.kind==2):
        record=next((r for r in creatures.values() if r['side']=='foe' and int(r['id'].removeprefix('seen'))==int(row.position[idx])),{})
        species=int(row.categories[idx,0]);numeric[idx,10:18]=types(record,rules['species_types'].get(str(species),[]))+boosts(record)
    field=np.flatnonzero(row.kind==7);require(len(field)==1,'One field token required')
    menu=context['own_menu'];moves=[]
    for slot in (0,1):
        options=menu[slot].get('moves',[]) if menu and menu[slot] else []
        require(len(options)<=4 and all(m['id'] in rules['moves'] for m in options),'Unknown own current move menu')
        moves += [rules['moves'][m['id']] for m in options]+[0]*(4-len(options))
    numeric[field[0],8:16]=moves
    numeric[field[0],16]=1 # Internal encoding marker;cleared before inherited backbone.
    numeric[field[0],17:29]=0
    h=hashlib.sha256()
    for value in (row.kind,row.position,row.categories,numeric,row.candidates):
        h.update(str((value.shape,value.dtype.str)).encode());h.update(value.tobytes())
    h.update(str(row.phase).encode());key=int.from_bytes(h.digest(),'little')
    numeric[field[0],17:29]=[(key>>(22*i))&((1<<22)-1) for i in range(12)]
    return replace(row,numeric=numeric)


def encode(actor, config):
    row=legacy_encode(actor,config)
    return augment(row,config['public_dex_codec']) if 'public_dex_codec' in config else row


def for_model(samples, model):
    if 'public_dex_codec' not in model.config:return samples
    if all(s.encoded.numeric[np.flatnonzero(s.encoded.kind==7)[0],16]==1 and
        np.any(s.encoded.numeric[np.flatnonzero(s.encoded.kind==7)[0],17:29]) for s in samples):return samples
    return [replace(s,encoded=augment(s.encoded,model.config['public_dex_codec'])) for s in samples]
