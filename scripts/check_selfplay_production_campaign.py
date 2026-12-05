"""Reviewed native/original-oracle separation through the production comparator."""
from pathlib import Path
import argparse,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.reviewed_validation import preflight,SPEC,source_names
from scripts import check_selfplay_campaign as legacy
from src.doubles.selfplay.flinch_audit import verify_events

def check(out,build,schedule):
    preflight(build,schedule)
    from scripts.check_selfplay_flinch_repair import check as compare_repair
    # Reuse the complete, strict comparator and unchanged original oracle guard.
    # Its run source inventory includes this entry point via the adapter below.
    path=ROOT/'scripts/check_selfplay_flinch_repair.py';text=path.read_text()
    old="scope['SOURCES']+=SOURCES+('scripts/check_selfplay_flinch_repair.py',)"
    new="scope['SOURCES']+=SOURCES+('scripts/check_selfplay_flinch_repair.py',)+tuple(production_sources)"
    if text.count(old)!=1:raise ValueError('Production comparator inventory adapter drift')
    text=text.replace(old,new)
    scope={'__file__':str(path),'__name__':'production_comparator_adapter','production_sources':source_names()}
    exec(compile(text,str(path),'exec'),scope)
    return scope['check'](out,build,schedule)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('out','build','schedule'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();check(a.out,a.build,a.schedule)
