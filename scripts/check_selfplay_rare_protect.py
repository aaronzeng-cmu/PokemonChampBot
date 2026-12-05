"""Complete original/native rare Protect witnesses; no supplied states or words."""
from pathlib import Path
import argparse,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.rare_protect import preflight
from scripts.check_selfplay_coverage import SOURCES as BASE
SOURCES=BASE+('scripts/check_selfplay_rare_protect.py','scripts/selfplay_rare_protect_oracle.js','scripts/selfplay_rare_protect_driver.js','scripts/selfplay_rare_protect_policy.js','src/doubles/selfplay/rare_protect.py','config/selfplay/rare_protect.json','config/selfplay/rare_protect_driver.json')
def check(out,build,schedule):
    preflight(build,schedule)
    path=ROOT/'scripts/check_selfplay_gen5.py';text=path.read_text(encoding='utf-8')
    old="ROOT/'scripts/selfplay_gen5_oracle.js'"
    if text.count(old)!=1:raise ValueError('Rare Protect comparator adapter drift')
    text=text.replace(old,"ROOT/'scripts/selfplay_rare_protect_oracle.js'")
    scope={'__file__':str(path),'__name__':'rare_protect_full_comparison'};exec(compile(text,str(path),'exec'),scope);scope['SOURCES']+=SOURCES
    return scope['check'](out,build,schedule_path=schedule)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True);p.add_argument('--schedule',type=Path,required=True);a=p.parse_args();check(a.out,a.build,a.schedule)
