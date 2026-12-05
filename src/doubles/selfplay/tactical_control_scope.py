"""Fixed actor-role and sheet-mode coverage for learned adapter parity."""
from .diverse_design import contexts
from .tactical_protocol import opponent_rows
from .provenance import digest
from .restricted_capability import require


def control_rows(seed,arm,ids,count):
    require(count in (8,64,128) and len(ids)==32,'Explicit32-family tactical parity scope')
    full=contexts(seed,'tactical-control-'+arm,ids,4*len(ids))
    if count==len(full):selected=full
    else:
        families=sorted(range(len(ids)),key=lambda i:digest(['tactical-parity-families-v2',seed,arm,ids[i]]))[:count//4]
        selected=[r for r in full if r['teams'][r['learner_side']] in families]
    require(len(selected)==count and {(r['mode'],r['learner_side']) for r in selected}=={('cts',0),('ots',0),('cts',1),('ots',1)},'Both roles and sheet modes are mandatory')
    families={r['teams'][r['learner_side']] for r in selected}
    require(all({(r['mode'],r['learner_side']) for r in selected if r['teams'][r['learner_side']]==f}=={('cts',0),('ots',0),('cts',1),('ots',1)} for f in families),'Incomplete per-family parity strata')
    return opponent_rows(selected,'predecessor')
