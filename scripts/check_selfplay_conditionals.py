"""Fresh fixed conditional-startup campaigns with every existing comparison."""
from pathlib import Path
import argparse,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.check_selfplay_coverage import check as base_check,SOURCES as BASE
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.provenance import file_hash
SOURCES=BASE+('scripts/check_selfplay_conditionals.py','config/selfplay/conditional_chance.json')

def check(out,build,schedule):
    d=strict_json(ROOT/'config/selfplay/conditional_chance.json')
    if d['schema']!='conditional-startup-design-v1' or d['admission'] or d['complete_supported_domain_contract'] or file_hash(build)!=d['build_sha256']:raise ValueError('Conditional campaign scope drift')
    # A checked adapter adds source bindings; all full comparisons stay original.
    path=ROOT/'scripts/check_selfplay_coverage.py';s=path.read_text(encoding='utf-8');scope={'__file__':str(path),'__name__':'conditional_comparison_adapter'}
    exec(compile(s,str(path),'exec'),scope);scope['SOURCES']=SOURCES
    return scope['check'](out,build,schedule)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True);p.add_argument('--schedule',type=Path,required=True);a=p.parse_args();check(a.out,a.build,a.schedule)
