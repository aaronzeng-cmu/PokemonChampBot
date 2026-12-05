"""Run full existing comparisons with additive real-mechanic observations."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.provenance import write_json

EXTRA_SOURCES=('scripts/check_selfplay_stochastic_mechanics.py','scripts/selfplay_stochastic_oracle.js','scripts/selfplay_stochastic_state.js','config/selfplay/mechanics_statistics.json')
def checker():
    path=ROOT/'scripts/check_selfplay_gen5.py';source=path.read_text(encoding='utf-8')
    old="ROOT/'scripts/selfplay_gen5_oracle.js'";new="ROOT/'scripts/selfplay_stochastic_oracle.js'"
    if source.count(old)!=1:raise ValueError('Gen5 checker source drift')
    scope={'__file__':str(path),'__name__':'mechanic_comparison_adapter'}
    exec(compile(source.replace(old,new),str(path),'exec'),scope)
    scope['SOURCES']+=EXTRA_SOURCES
    return scope['check']

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True);p.add_argument('--schedule',type=Path,required=True);a=p.parse_args()
    schedule=json.loads(a.schedule.read_text())
    if any(row.get('chance_mode')!='gen5' or row.get('patches') or row.get('diagnostic_prefix') or row.get('mechanics_policy') not in ('uniform','ice','protect','focus') for row in schedule['games']):raise ValueError('Unpatched complete Gen5 games with a fixed policy required')
    checker()(a.out,a.build,schedule_path=a.schedule)
