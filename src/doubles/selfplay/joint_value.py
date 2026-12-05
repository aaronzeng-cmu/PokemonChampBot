"""A public, deduplicated joint-action menu and a small candidate value head."""
from dataclasses import replace

import numpy as np
import torch

from .actions import SemanticAction
from .defensive_tactics import actor_context
from .diverse_coordinates import canonical
from .provenance import digest
from .restricted_capability import require
from .smoke_model import collate
from .tactical_features import encode
from .tactical_static import PublicFacts
from .tactical_teacher import TacticalTeacher


WIDTH = 4
MARGIN = .06
RIDGE = 24.
KINDS = ('switch', 'support', 'damage')
GUARDS = frozenset(('protect','detect','spikyshield','kingsshield','banefulbunker',
                    'obstruct','silktrap','burningbulwark','maxguard'))
CHEAP = 10
FEATURE_SCHEMA = 'public-joint-action-value-v1'


def choices(records, parent):
    """Keep the exact parent and fill by policy, action-family coverage, and tactics."""
    require(len(records)>0 and 0<=parent<len(records), 'Missing sampled legal fallback')
    best_policy = sorted(range(len(records)), key=lambda i:(-records[i]['logp'],i))
    best_tactic = sorted(range(len(records)), key=lambda i:(-records[i]['tactical'],i))
    selected = []
    signatures = set()

    def add(i):
        if i is not None and len(selected)<WIDTH and records[i]['signature'] not in signatures:
            selected.append(i); signatures.add(records[i]['signature'])

    add(parent)
    add(best_policy[0])
    support_flag = 'non_guard_support' if any(r['non_guard_support'] for r in records) else 'support'
    for flag in ('switch',support_flag,'damage'):
        if not any(records[i][flag] for i in selected):
            candidates = [i for i in best_tactic if records[i][flag] and records[i]['signature'] not in signatures]
            add(candidates[0] if candidates else None)
    for i in best_tactic:
        add(i)
        if len(selected)==WIDTH:
            break
    return selected, best_policy[0], best_tactic[0]


def compact(records, selected, modal, tactical):
    kept = [records[i] for i in selected]
    support = [k for k in KINDS if any(r[k] for r in records)]
    covered = [k for k in KINDS if any(r[k] for r in kept)]
    signatures = {r['signature'] for r in records}
    return {'raw_legal':len(records),'distinct_without_mega':len(signatures),'kept':len(selected),
            'available_kinds':support,'represented_kinds':covered,
            'non_guard_support_available':any(r['non_guard_support'] for r in records),
            'non_guard_support_represented':any(r['non_guard_support'] for r in kept),
            'policy_mode_excluded':modal not in selected,'tactical_mode_excluded':tactical not in selected,
            'excluded_distinct':len(signatures)-len(selected),'deduplicated_mega_variants':len(records)-len(signatures)}


class CandidateFeatures:
    """A frozen candidate generator and CPU facts over the detached actor only."""

    def __init__(self, dex, config):
        self.teacher = TacticalTeacher(dex, conservative=True)
        self.facts = PublicFacts(dex).eval()
        self.config = config

    def menu(self, actor, parent, logp):
        require(actor.phase=='move' and len(logp)==len(actor.pairs) and np.isfinite(logp).all(), 'Invalid joint policy menu')
        chart = canonical(actor)
        pairs = chart.actor.pairs.tolist()
        own_menu = actor_context(chart.actor)['own_menu']
        tactical = self.teacher.scores(chart.actor)
        decoded = []
        for s in (0,1):
            by_code = {}
            for code in {p[s] for p in pairs}:
                a = SemanticAction.decode(code,s)
                name = own_menu[s]['moves'][a.move_slot-1]['id'] if a.kind=='move' else None
                is_status = self.teacher.moves.get(name,{}).get('category')=='Status'
                by_code[code] = (a,is_status,name)
            decoded.append(by_code)
        records = []
        for i,p in enumerate(pairs):
            actions = [decoded[s][c] for s,c in enumerate(p)]
            flags = [a.kind=='switch' for a,_,_ in actions]
            supports = [m for _,m,_ in actions]
            damage = [a.kind=='move' and not m and n!='recharge' for a,m,n in actions]
            foes = [a.target for (a,_,_),use in zip(actions,damage,strict=True) if use and a.target in (1,2)]
            effect = tuple((a.kind,a.roster_id,a.move_slot,a.target) for a,_,_ in actions)
            l = float(logp[chart.to_original[i]])
            t = float(tactical[i])
            cheap = [max(-20.,l)/8., np.clip(t/220.,-2.,3.), sum(damage)/2.,sum(flags)/2.,sum(supports)/2.,
                     float(len(foes)==2 and foes[0]==foes[1]),float(len(set(foes))==2),
                     sum(n in GUARDS for _,_,n in actions)/2.,sum(a.target<0 for a,_,_ in actions)/2.,
                     sum(a.mechanic!='none' for a,_,_ in actions)/2.]
            records.append({'signature':effect,'logp':l,'tactical':t,'switch':any(flags),'support':any(supports),
                            'non_guard_support':any(is_status and name not in GUARDS for _,is_status,name in actions),
                            'damage':any(damage),'cheap':[float(v) for v in cheap]})
        selected,modal,tactic = choices(records,chart.to_canonical[parent])
        stats = compact(records,selected,modal,tactic)
        stats['actor_digest'] = digest(actor.as_json())
        encoded = encode(chart.actor,self.config)
        # This compact batch is used directly with the static fact extractor.
        # The parent model and its full-menu cache are never called on this subset.
        batch = collate([replace(encoded,candidates=encoded.candidates[selected])],'cpu')
        with torch.no_grad():
            state = self.facts.rows(batch)
            slot_facts = [self.facts.action_features(batch,state,s)[0,:,self.facts.T+3:self.facts.T+20].numpy() for s in (0,1)]
        output = []
        for j,i in enumerate(selected):
            r = records[i]; a,b = [v[j] for v in slot_facts]
            # Symmetric summaries preserve interactions without fitting a high-dimensional 144-root model.
            interaction = [float(a[0]*a[7]*b[0]*b[7]),float(max(a[4],b[4])*min(a[1],b[1])),
                           float(a[10]*b[0]+b[10]*a[0]),float(a[14]+b[14])]
            features = r['cheap']+((a+b)/2.).tolist()+np.abs(a-b).tolist()+interaction
            require(np.isfinite(features).all(), 'Nonfinite public action value features')
            original = chart.to_original[i]
            output.append({'candidate':original,'codes':actor.pairs[original].tolist(),'features':features,
                           'logp':r['logp'],'tactical':r['tactical'], 'kinds':[k for k in KINDS if r[k]]})
        return {'candidates':output,'coverage':stats}


def feature_matrix(candidates, simple=False):
    x = np.asarray([r['features'] for r in candidates], dtype=np.float64)
    require(x.ndim==2 and x.shape[1]==CHEAP+38 and len(x)>0, 'Unknown action value features')
    x = x[:,:CHEAP] if simple else x
    return x-x[:1]


def fit(cases, *, simple=False):
    """Fit relative score with one total unit of weight per source game."""
    features,targets,weights = [],[],[]
    for c in cases:
        require(c['partition']=='train', 'Joint action fitting is training only')
        x = feature_matrix(c['menu']['candidates'],simple)
        y = np.asarray(c['terminal_mean'],dtype=np.float64)
        require(len(y)==len(x), 'Incomplete candidate outcome vector')
        weights.extend([1/(len(x)-1)]*(len(x)-1) if len(x)>1 else [])
        features.extend(x[1:]); targets.extend((y-y[0])[1:])
    require(features, 'Joint action value has no informative training menu')
    x = np.array(features); w = np.array(weights); y = np.array(targets)
    scale = np.maximum(np.sqrt(np.average(np.square(x),axis=0,weights=w)),.08)
    z = x/scale
    coef = np.linalg.solve(z.T@(w[:,None]*z)+RIDGE*np.eye(len(scale)),z.T@(w*y))/scale
    require(np.isfinite(coef).all(), 'Nonfinite candidate-conditioned value fit')
    return {'schema':FEATURE_SCHEMA,'simple':simple,'coefficient':coef.tolist(),'margin':MARGIN,
            'penalty':RIDGE,'roots':len(cases),'relative_labels':len(features)}


def rank(candidates, head):
    require(head['schema']==FEATURE_SCHEMA and head['margin']==MARGIN and head['penalty']==RIDGE,
            'Action value checkpoint contract changed')
    values = feature_matrix(candidates,head['simple']) @ head['coefficient']
    return values.tolist()


def choose(values, margin=MARGIN):
    i = int(np.argmax(values))
    return i if i==0 or values[i]-values[0]>=margin else 0
