"""Typed public Dex features for the separately named policy residual.

No corpus, trusted battle, hidden spread or opponent request is accepted.
Static base defenses are species facts, never the opponent's actual stats.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .tactical_features import STATS
from .smoke_ppo import state_hash
from .restricted_capability import require


def take(value, index):
    return value.gather(1,index.unsqueeze(-1).expand(*index.shape,value.shape[-1]))


class PublicFacts(nn.Module):
    def __init__(self,dex):
        super().__init__();self.T=max(r['numeric_id'] for r in dex['types'])
        species={r['id']:r for r in dex['species']};abilities={r['id']:r['numeric_id'] for r in dex['abilities']}
        moves={r['id']:r['numeric_id'] for r in dex['moves']};types={r['id']:r['numeric_id'] for r in dex['types']}
        self.normal,self.water,self.flying,self.ghost,self.fighting=[types[t] for t in ('normal','water','flying','ghost','fighting')]
        self.struggle,self.freeze,self.arrows=[moves.get(m,-1) for m in ('struggle','freezedry','thousandarrows')]
        S=max(r['numeric_id'] for r in dex['species'])+1;M=max(moves.values())+1;A=max(abilities.values())+1
        I=max(r['numeric_id'] for r in dex['items'])+1
        def buffer(name,value,dtype=torch.float32):self.register_buffer(name,torch.tensor(value,dtype=dtype))
        stats=np.zeros((S,6));st=np.zeros((S,3),dtype=np.int64);sa=np.zeros(S,dtype=np.int64);sb=np.zeros(S,dtype=np.int64)
        for r in dex['species']:
            i=r['numeric_id'];stats[i]=[r['base_stats'][s] for s in STATS]
            st[i,:len(r['types'])]=[types[t.lower()] for t in r['types']]
            sa[i]=abilities.get(r['abilities'][0],0);sb[i]=species.get(r.get('base_species'),r)['numeric_id']
        buffer('species_stats',stats);buffer('species_types',st,torch.long);buffer('species_ability',sa,torch.long);buffer('species_base',sb,torch.long)
        forms=np.zeros((I,max(1,max(len(r.get('mega_forms',{})) for r in dex['items'])),2),dtype=np.int64)
        for r in dex['items']:
            for k,(base,form) in enumerate(r.get('mega_forms',{}).items()):forms[r['numeric_id'],k]=[species[base]['numeric_id'],species[form]['numeric_id']]
        buffer('item_forms',forms,torch.long)
        chart=np.ones((self.T+1,self.T+1))
        for defensive in dex['types']:
            for attacking in dex['types']:
                chart[attacking['numeric_id'],defensive['numeric_id']]={0:1.,1:2.,2:.5,3:0.}[(defensive['damage_taken'] or {}).get(attacking['id'].title(),0)]
        buffer('chart',chart)
        # These are public ModifyType facts, not teacher scores or targets.
        mt=np.zeros(M,dtype=np.int64);power=np.zeros(M);accuracy=np.ones(M);priority=np.zeros(M)
        category=np.zeros(M,dtype=np.int64);sound=np.zeros(M,dtype=bool);bullet=sound.copy();friendly=sound.copy()
        eligible=np.ones(M,dtype=bool);normalizable=eligible.copy()
        excluded={'judgment','multiattack','naturalgift','revelationdance','technoblast','terrainpulse','weatherball','struggle'}
        for r in dex['moves']:
            i=r['numeric_id'];mt[i]=types.get(r['type'].lower(),0);category[i]={'Status':0,'Physical':1,'Special':2}[r['category']]
            power[i]=r['base_power'] or (50 if category[i] else 0);accuracy[i]=1 if r['accuracy'] is True else r['accuracy']/100
            priority[i]=r['priority'];sound[i]=bool(r.get('flags',{}).get('sound'));bullet[i]=bool(r.get('flags',{}).get('bullet'))
            friendly[i]=r['target'] in ('allAdjacent','all');eligible[i]=r['id'] not in excluded;normalizable[i]=eligible[i] and r['id']!='hiddenpower'
        for name,v,dtype in [('move_type',mt,torch.long),('move_power',power,torch.float32),('move_accuracy',accuracy,torch.float32),('move_priority',priority,torch.float32),
            ('move_category',category,torch.long),('move_sound',sound,torch.bool),('move_bullet',bullet,torch.bool),('move_friendly',friendly,torch.bool),
            ('can_convert',eligible,torch.bool),('can_normalize',normalizable,torch.bool)]:buffer(name,v,dtype)
        style=np.zeros(A,dtype=np.int64);conversion=np.zeros(A,dtype=np.int64)
        for name,kind in [('aerilate','flying'),('pixilate','fairy'),('refrigerate','ice'),('galvanize','electric'),('dragonize','dragon')]:
            if name in abilities:style[abilities[name]]=1;conversion[abilities[name]]=types[kind]
        if 'liquidvoice' in abilities:style[abilities['liquidvoice']]=2
        if 'normalize' in abilities:style[abilities['normalize']]=3
        buffer('conversion_style',style,torch.long);buffer('conversion_type',conversion,torch.long)
        for name,ids in [('breaker',('moldbreaker','teravolt','turboblaze')),('scrappy',('scrappy','mindseye')),('soundproof',('soundproof',)),
                         ('bulletproof',('bulletproof',)),('wonderguard',('wonderguard',)),('telepathy',('telepathy',)),('adaptability',('adaptability',)),('noguard',('noguard',))]:
            row=np.zeros(A,dtype=bool)
            for id_ in ids:
                if id_ in abilities:row[abilities[id_]]=True
            buffer(name,row,torch.bool)
        immunities=np.zeros((A,self.T+1),dtype=bool)
        for kind,ids in {'ground':('levitate','eelevate','eartheater'),'water':('waterabsorb','stormdrain','dryskin'),
            'electric':('voltabsorb','lightningrod','motordrive'),'fire':('flashfire',),'grass':('sapsipper',)}.items():
            for id_ in ids:
                if id_ in abilities:immunities[abilities[id_],types[kind]]=True
        buffer('immunities',immunities,torch.bool)
        air=np.zeros(A,dtype=bool)
        for name in ('levitate','eelevate'):
            if name in abilities:air[abilities[name]]=True
        buffer('airborne_ability',air,torch.bool)
        self.expected_hash=state_hash(self.state_dict())

    def check(self):require(state_hash(self.state_dict())==self.expected_hash,'Immutable public Dex feature tables changed')

    def index(self,b,kind,position):
        mask=(b['kind']==kind)&b['valid']&(b['position']==position)
        return mask.long().argmax(-1),mask.any(-1)

    def rows(self,b):
        n=b['numeric'];own_cat=b['categories'][:,:6];own=n[:,:6]
        first=torch.stack([self.index(b,1,4*i)[0] for i in range(6)],1)
        extra=take(n,first);own_types=extra[:,:,7:10].round().long();own_species=extra[:,:,10].round().long()
        own_boosts=extra[:,:,11:16]
        indices=[];found=[]
        for slot in (0,1):
            mask=(b['kind']==2)&b['valid']&(n[:,:,4].mul(100).round()==slot)
            indices.append(mask.long().argmax(-1));found.append(mask.any(-1))
        fi=torch.stack(indices,1);present=torch.stack(found,1);foe_num=take(n,fi);foe_cat=take(b['categories'],fi)
        foe_species=foe_cat[:,:,0]*present;foe_types=foe_num[:,:,10:13].round().long()*present.unsqueeze(-1)
        foe_ability=foe_cat[:,:,3]*present*(foe_num[:,:,8]>0)
        field=self.index(b,7,0)[0];row=torch.arange(len(field),device=n.device)
        require(bool((n[row,field,16]==1).all()),'Missing typed fact marker;legacy encoder cannot feed typed policy')
        menu=n[row,field,8:16].round().long().reshape(-1,2,4)
        active=[]
        for slot in (0,1):active.append((own[:,:,5].round()==slot).long().argmax(-1))
        return dict(own=own,own_cat=own_cat,own_types=own_types,own_species=own_species,own_boosts=own_boosts,
            active=torch.stack(active,1),foe_species=foe_species,foe_types=foe_types,foe_ability=foe_ability,
            foe_hp=foe_num[:,:,0].clamp(0,1),foe_present=present,foe_boosts=foe_num[:,:,13:18],menu=menu)

    def converted(self,move,ability):
        kind=self.move_type[move];style=self.conversion_style[ability]
        normal=(kind==self.normal)&(style==1)&self.can_convert[move]
        normalize=(style==3)&self.can_normalize[move]
        liquid=(style==2)&self.move_sound[move]
        kind=torch.where(normal,self.conversion_type[ability],kind)
        kind=torch.where(normalize,self.normal,kind);kind=torch.where(liquid,self.water,kind)
        factor=torch.where(normal|normalize,4915/4096,1.)
        return kind,factor

    def effectiveness(self,move,kind,attacker,def_types,def_ability):
        parts=self.chart[kind.unsqueeze(-1),def_types]
        parts=torch.where((def_types==self.ghost)&((kind==self.normal)|(kind==self.fighting)).unsqueeze(-1)&self.scrappy[attacker].unsqueeze(-1),1.,parts)
        parts=torch.where((def_types==self.water)&(move==self.freeze).unsqueeze(-1),2.,parts)
        parts=torch.where((def_types==self.flying)&(move==self.arrows).unsqueeze(-1),1.,parts)
        value=parts.prod(-1);def_ability=torch.where(self.breaker[attacker],0,def_ability)
        immune=self.immunities[def_ability,kind]&~((move==self.arrows)&self.airborne_ability[def_ability])
        immune|=self.soundproof[def_ability]&self.move_sound[move]
        immune|=self.bulletproof[def_ability]&self.move_bullet[move]
        immune|=self.wonderguard[def_ability]&(value<=1)
        value=torch.where(immune,0.,value)
        return torch.where(move==self.struggle,1.,value)

    def onehot_types(self,types):return F.one_hot(types,self.T+1).sum(-2)[...,1:].clamp_max(1).float()

    def member_features(self,b,s):
        # Full own move slots, and only public opponent PREVIEW species/types.
        pos=torch.stack([self.index(b,1,i)[0] for i in range(24)],1)
        moves=take(b['categories'],pos)[:,:,1].reshape(-1,6,4);ability=s['own_cat'][:,:,3]
        ids=torch.stack([self.index(b,4,i)[0] for i in range(6)],1)
        foes=take(b['categories'],ids)[:,:,0];ft=self.species_types[foes]
        move=moves[:,:,:,None].expand(-1,-1,-1,6);a=ability[:,:,None,None].expand_as(move)
        kind,_=self.converted(move,a);types=ft[:,None,None,:,:].expand(-1,6,4,-1,-1)
        eff=self.effectiveness(move,kind,a,types,torch.zeros_like(move))
        eff=eff.masked_fill(self.move_category[move]==0,0).amax(2)
        hp=s['own'][:,:,2]/s['own'][:,:,3].clamp_min(1/512)
        count=(self.move_category[moves]>0).float().sum(-1)/4
        return torch.cat((self.species_stats[s['own_species']]/255,self.onehot_types(s['own_types']),eff/4,hp.unsqueeze(-1),count.unsqueeze(-1)),-1)

    def action_features(self,b,s,slot):
        code=b['candidates'][:,:,slot];move_flag=code>=7;switch=(code>0)&(code<7);pass_=code==0
        active=s['active'][:,slot,None].expand_as(code);roster=torch.where(switch,(code-1).clamp(0,5),active)
        cat=take(s['own_cat'],roster);num=take(s['own'],roster);species=take(s['own_species'].unsqueeze(-1),roster).squeeze(-1)
        own_types=take(s['own_types'],roster);ability=cat[:,:,3]
        block=((code-7).clamp_min(0)//20);mega=move_flag&((block==1)|(block==5)|(block==6))
        forms=self.item_forms[cat[:,:,2]];base=self.species_base[species]
        hit=((forms[:,:,:,0]==species.unsqueeze(-1))|(forms[:,:,:,0]==base.unsqueeze(-1)))&(forms[:,:,:,0]>0)
        form=forms[:,:,:,1].gather(-1,hit.long().argmax(-1,keepdim=True)).squeeze(-1);evolve=mega&hit.any(-1)
        species=torch.where(evolve,form,species);ability=torch.where(evolve,self.species_ability[species],ability)
        own_types=torch.where(evolve.unsqueeze(-1),self.species_types[species],own_types)
        move_slot=(((code-7).clamp_min(0)%20)//5).clamp(0,3)
        move=s['menu'][:,slot,:].gather(1,move_slot);move=torch.where(move_flag,move,0)
        target=((code-7).clamp_min(0)%5)-2;target=torch.where(move_flag,target,0)
        kind,boost=self.converted(move,ability);category=self.move_category[move]
        attack=torch.where(category==1,num[:,:,8],num[:,:,10]) # Actual own unboosted stored stat/512.
        types_match=(own_types==kind.unsqueeze(-1)).any(-1)&(kind>0)
        stab=torch.where(types_match,torch.where(self.adaptability[ability],2.,1.5),1.)
        stab=torch.where(move==self.struggle,1.,stab)
        p=code.shape[1];value=code.float()*0;defense=value.clone();hp=value.clone();count=value.clone();base_stats=torch.zeros((*code.shape,6),device=code.device)
        for foe in (0,1):
            dt=s['foe_types'][:,foe,None,:].expand(-1,p,-1);da=s['foe_ability'][:,foe,None].expand_as(code)
            enabled=((target==foe+1)|(target==0))&s['foe_present'][:,foe,None]
            mult=self.effectiveness(move,kind,ability,dt,da)
            value=value+mult*enabled;stats=self.species_stats[s['foe_species'][:,foe,None].expand_as(code)]
            defense=defense+torch.where(category==1,stats[:,:,2],stats[:,:,4])*enabled
            hp=hp+s['foe_hp'][:,foe,None]*enabled;count=count+enabled.float();base_stats+=stats*enabled.unsqueeze(-1)
        ally=target<0;ally_slot=(-target-1).clamp(0,1);ally_roster=s['active'].gather(1,ally_slot)
        at=take(s['own_types'],ally_roster);ac=take(s['own_cat'],ally_roster);an=take(s['own'],ally_roster)
        asp=take(s['own_species'].unsqueeze(-1),ally_roster).squeeze(-1);ast=self.species_stats[asp]
        av=self.effectiveness(move,kind,ability,at,ac[:,:,3]);ah=an[:,:,2]/an[:,:,3].clamp_min(1/512)
        value=torch.where(ally,av,value);count=torch.where(ally,1.,count);hp=torch.where(ally,ah,hp)
        defense=torch.where(ally,torch.where(category==1,ast[:,:,2],ast[:,:,4]),defense);base_stats=torch.where(ally.unsqueeze(-1),ast,base_stats)
        # A visible type-pressure prior for defensive switches,not hidden moves.
        danger=value*0
        for foe in (0,1):
            for k in range(3):
                incoming=s['foe_types'][:,foe,k,None].expand_as(code);eff=self.chart[incoming.unsqueeze(-1),own_types].prod(-1)
                danger=danger+eff*(incoming>0)*s['foe_present'][:,foe,None]
        value=torch.where(switch,-danger,value)
        other=s['active'][:,1-slot,None].expand_as(code);ot=take(s['own_types'],other);oa=take(s['own_cat'],other)[:,:,3]
        friendly=self.effectiveness(move,kind,ability,ot,oa)*self.move_friendly[move]
        friendly=torch.where(self.telepathy[oa],0.,friendly)
        own_hp=num[:,:,2]/num[:,:,3].clamp_min(1/512)
        numbers=torch.stack((self.move_power[move]*boost/200,self.move_accuracy[move],self.move_priority[move]/5,attack,
            defense/count.clamp_min(1)/255,own_hp,hp/count.clamp_min(1),value/8,stab/2,move_flag.float(),switch.float(),pass_.float(),
            count/2,target.float()/2,friendly/8,mega.float(),self.noguard[ability].float()),-1)
        phase=F.one_hot(b['phase'],6).float()[:,None,:].expand(-1,p,-1)
        features=torch.cat((F.one_hot(kind,self.T+1)[:,:,1:].float(),F.one_hot(category,3).float(),numbers,
            self.species_stats[species]/255,base_stats/count.clamp_min(1).unsqueeze(-1)/255,self.onehot_types(own_types),phase),-1)
        return features
