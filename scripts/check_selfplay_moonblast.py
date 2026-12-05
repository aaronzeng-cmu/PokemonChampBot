"""Fresh Moonblast games, retaining all original full Gen5 comparisons."""
from __future__ import annotations
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.moonblast_driver import preflight
from scripts.check_selfplay_coverage import SOURCES as COVERAGE_SOURCES
SOURCES=COVERAGE_SOURCES+('scripts/check_selfplay_moonblast.py','scripts/selfplay_moonblast_oracle.js','scripts/selfplay_moonblast_driver.js','scripts/selfplay_moonblast_policy.js','src/doubles/selfplay/moonblast_driver.py','config/selfplay/moonblast_driver.json','config/selfplay/moonblast_statistics.json')

def check(out,build_path,schedule_path):
    preflight(build_path,schedule_path)
    path=ROOT/'scripts/check_selfplay_gen5.py';source=path.read_text(encoding='utf-8');old="ROOT/'scripts/selfplay_gen5_oracle.js'"
    if source.count(old)!=1:raise ValueError('Moonblast comparator source drift')
    scope={'__file__':str(path),'__name__':'moonblast_comparison_adapter'}
    exec(compile(source.replace(old,"ROOT/'scripts/selfplay_moonblast_oracle.js'"),str(path),'exec'),scope);scope['SOURCES']+=SOURCES
    return scope['check'](out,build_path,schedule_path=schedule_path)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True);p.add_argument('--schedule',type=Path,required=True);a=p.parse_args();check(a.out,a.build,a.schedule)
