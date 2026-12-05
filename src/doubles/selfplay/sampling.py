"""Offline corpus sampler: family, then base, then variant, with explicit event caps."""
import math
import random
from collections import Counter,defaultdict


def event_groups(team: dict) -> list[str]:
    groups=set()
    for p in team["sources"]:
        s=p["source"]
        event=s.get("event_id") or s.get("event") or s.get("tournament")
        if event and event!="-": groups.add(str(event))
        else:
            source=s.get("collection",s.get("name",s.get("source","unknown")))
            groups.add("source:"+("vgcpastes" if source in ("vgcpastes-sheet","vgcpastes") else source))
    return sorted(groups)


def sampling_event_groups(team: dict) -> list[str]:
    groups=event_groups(team)
    published=[g for g in groups if not g.startswith("source:")]
    return published or groups


def sample_training_batch(teams: list[dict], *, size: int, seed: int, max_event_fraction: float=.25) -> list[dict]:
    if not teams or size<=0 or not 0<max_event_fraction<=1: raise ValueError("Invalid sampling bounds")
    if any(t["split"]!="train" for t in teams): raise ValueError("Training sampler cannot access sealed teams")
    rng=random.Random(seed); by_family=defaultdict(lambda:defaultdict(list))
    for t in sorted(teams,key=lambda t:t["semantic_team_id"]):
        by_family[t["family_id"]][t.get("base_team_id",t["semantic_team_id"])].append(t)
    counts=Counter(); result=[]; cap=math.ceil(size*max_event_fraction)
    for _ in range(size):
        eligible={}
        for family,bases in by_family.items():
            rows={base:[t for t in variants if all(counts[g]<cap for g in sampling_event_groups(t))] for base,variants in bases.items()}
            rows={k:v for k,v in rows.items() if v}
            if rows: eligible[family]=rows
        if not eligible: raise ValueError("Event cap infeasible for this batch; do not silently relax it")
        family=rng.choice(sorted(eligible)); base=rng.choice(sorted(eligible[family])); chosen=rng.choice(eligible[family][base])
        counts.update(sampling_event_groups(chosen)); result.append(chosen)
    return result
