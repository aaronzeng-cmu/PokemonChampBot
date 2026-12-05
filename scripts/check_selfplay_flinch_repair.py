"""Full offline diagnostic regression for the repaired, still unadmitted build."""
from pathlib import Path
import argparse,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_campaign import SOURCES
from src.doubles.selfplay.flinch_audit import verify_events
from src.doubles.selfplay.campaign_preparation import validate_schedule
from src.doubles.selfplay.closed_driver import strict_json
from scripts.check_selfplay_gen5 import verify_reference_inputs

def check(out,build,schedule):
    b=verify_manifest(build)
    if b.get('flinch_move_identity_repair')!='canonical-struggle-v1' or b['native_training_teams_admitted']:
        raise ValueError('Explicit unadmitted repaired build required')
    validate_schedule(strict_json(schedule))
    foundation=Path(b['repair_foundation']['path']);original=verify_manifest(foundation)
    verify_reference_inputs(b,original)
    path=ROOT/'scripts/check_selfplay_gen5.py';text=path.read_text(encoding='utf-8')
    edits=[("ROOT/'scripts/selfplay_gen5_oracle.js'","ROOT/'scripts/selfplay_campaign_oracle.js'"),
        ('from src.doubles.selfplay.gen5 import NativeGen5Pool','from src.doubles.selfplay.flinch_audit import NativeFlinchPool as NativeGen5Pool'),
        ("        def stream(ref,row,index=0,stage='boundary'):\n","        def stream(ref,row,index=0,stage='boundary'):\n            if stage!='preview':\n                fa=pool.flinch_trusted(index);compare(fa,ref['flinch'],'normal-native-source-transient-flinch');verify_events(fa)\n                key='flinch_restored_boundaries' if index else 'flinch_'+stage;counts[key]=counts.get(key,0)+1\n")]
    for a,b in edits:
        if text.count(a)!=1:raise ValueError('Full comparator adapter drift')
        text=text.replace(a,b)
    scope={'__name__':'flinch_repair_diagnostic','__file__':str(path),'verify_events':verify_events}
    exec(compile(text,str(path),'exec'),scope)
    scope['SOURCES']+=SOURCES+('scripts/check_selfplay_flinch_repair.py',)
    # Keep the unchanged original JS oracle's exact accepted input guard. Only
    # the native comparator uses the repaired DLL; oracle/data/engine stay old.
    oracle=scope['run_oracle']
    scope['run_oracle']=lambda out,build,schedule,result,certificate,build_path:oracle(out,original,schedule,result,certificate,foundation)
    return scope['check'](out,build,schedule_path=schedule)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('out','build','schedule'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();check(a.out,a.build,a.schedule)
