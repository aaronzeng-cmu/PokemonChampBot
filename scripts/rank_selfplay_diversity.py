"""Rank training-only expansion work; this cannot issue capability or admission."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.doubles.selfplay import archival_contract as archive
from src.doubles.selfplay.admission import requirements
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.provenance import digest, write_json
from src.doubles.selfplay.restricted_capability import RestrictedCapability, require


def rank(corpus,dex,inventory,accepted_ids):
    accepted=set(accepted_ids)
    supported=set().union(*(set(requirements(corpus.team(t),dex,inventory)) for t in accepted))
    families={corpus.team(t)['family_id'] for t in accepted}
    rows=[]
    for team_id in corpus.team_ids:
        if team_id in accepted:continue
        team=corpus.team(team_id)
        require(team['split']=='train','Diversity ranking must use training teams only')
        needed=set(requirements(team,dex,inventory));additional=sorted(needed-supported)
        rows.append({'semantic_team_id':team_id,'family_id':team['family_id'],
            'additional_requirement_count':len(additional),'additional_requirements':additional,
            'requirement_sha256':digest(sorted(needed)),
            'species':[s['species'] for s in team['sets']],
            'spread_provenance_by_source':[{'source_url':s['source_url'],
                'statuses':dict(Counter(p['status'] for p in s.get('spread_provenance',[])))}
                for s in team['sources']],
            'training_admitted':False})
    # Cover new families before allocating another variant to an existing one.
    # Every cost stays relative to the accepted pool: ranking a requirement
    # never promotes it to supported, even when an earlier candidate needs it.
    rows.sort(key=lambda r:(r['additional_requirement_count'],r['semantic_team_id']))
    first,variants=[],[]
    for row in rows:
        if row['family_id'] in families:variants.append(row)
        else:first.append(row);families.add(row['family_id'])
    return first+variants,supported,len(first)


def run(path,sha,out):
    out=fresh_output(out);capability=RestrictedCapability(path,sha)
    recipe=strict_json(ROOT/capability._document['policy']['corpus_recipe'])
    corpus=capability._corpus
    corpus_release=archive.manifest(corpus.path.parent/'run-manifest.json')
    inventory_path=(ROOT/recipe['mechanics_inventory']).resolve()
    require(binding(inventory_path) in corpus_release['artifacts'].values(),'Unbound mechanics inventory')
    inventory=strict_json(inventory_path)
    build=archive.manifest(capability.build_path)
    dex_path=archive.checked(build['artifacts']['dex.json']);dex=strict_json(dex_path)
    rows,baseline,new_families=rank(corpus,dex,inventory,capability.team_ids)
    out.mkdir();write_json(out/'ranking.json',rows)
    write_json(out/'accepted-requirements.json',sorted(baseline))
    frequency=Counter(r for row in rows for r in row['additional_requirements'])
    write_json(out/'additional-requirement-frequency.json',dict(sorted(frequency.items(),key=lambda r:(-r[1],r[0]))))
    return seal(out,{'schema':'training-diversity-worklist-v1','capability':binding(Path(path)),
        'source':binding(Path(__file__)),'requirements_source':binding(ROOT/'src/doubles/selfplay/admission.py'),
        'corpus':binding(corpus.path),'corpus_release':binding(corpus.path.parent/'run-manifest.json'),
        'inventory':binding(inventory_path),'dex':binding(dex_path),
        'corpus_teams':len(corpus.team_ids),'accepted_validation_teams':len(capability.team_ids),
        'candidate_teams':len(rows),'new_family_representatives':new_families,
        'top20':[r['semantic_team_id'] for r in rows[:20]],
        'method':'Fewest additional conservative requirements relative to accepted two-team union; one representative per new family before remaining variants; deterministic semantic-ID tie break',
        'limitation':'Requirement overlap is an implementation work estimate, not semantic or interaction evidence. Even zero-addition variants require exact new capability/corpus bindings and review. No held-out teams loaded.',
        'training_admitted':False,'admitted_teams':0,'strength':'unmeasured'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capability',required=True,type=Path)
    parser.add_argument('--sha256',required=True)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args();print(run(args.capability,args.sha256,args.out))
