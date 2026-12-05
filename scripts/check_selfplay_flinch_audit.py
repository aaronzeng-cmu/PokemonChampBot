"""Full normal-game comparisons plus independent transient native/source flinch."""
from pathlib import Path
import argparse,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.flinch_audit import preflight,verify_events
from scripts.check_selfplay_coverage import SOURCES as BASE
SOURCES=BASE+('scripts/check_selfplay_flinch_audit.py','scripts/selfplay_flinch_oracle.js','scripts/selfplay_flinch_state.js','scripts/selfplay_flinch_inspector.js','scripts/selfplay_flinch_driver.js','src/doubles/selfplay/flinch_audit.py','config/selfplay/flinch_driver.json','config/selfplay/flinch_audit.json')
def check(out,build,schedule):
    preflight(build,schedule)
    path=ROOT/'scripts/check_selfplay_gen5.py';text=path.read_text(encoding='utf-8')
    edits=[("ROOT/'scripts/selfplay_gen5_oracle.js'","ROOT/'scripts/selfplay_flinch_oracle.js'"),
      ('from src.doubles.selfplay.gen5 import NativeGen5Pool','from src.doubles.selfplay.flinch_audit import NativeFlinchPool as NativeGen5Pool'),
      ("        def stream(ref,row,index=0,stage='boundary'):\n", "        def stream(ref,row,index=0,stage='boundary'):\n            if stage!='preview':\n                fa=pool.flinch_trusted(index);compare(fa,ref['flinch'],'normal-native-source-transient-flinch');verify_events(fa)\n                key='flinch_restored_boundaries' if index else 'flinch_'+stage;counts[key]=counts.get(key,0)+1\n                if not index and stage=='boundary':\n                    for event in fa:\n                        key='flinch_events_'+event['kind'];counts[key]=counts.get(key,0)+1\n")]
    for a,b in edits:
        if text.count(a)!=1:raise ValueError('Flinch full comparator adapter drift')
        text=text.replace(a,b)
    scope={'__file__':str(path),'__name__':'flinch_full_comparison_adapter','verify_events':verify_events};exec(compile(text,str(path),'exec'),scope);scope['SOURCES']+=SOURCES
    return scope['check'](out,build,schedule_path=schedule)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True);p.add_argument('--schedule',type=Path,required=True);a=p.parse_args();check(a.out,a.build,a.schedule)
