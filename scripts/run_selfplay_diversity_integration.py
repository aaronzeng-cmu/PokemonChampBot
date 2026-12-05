"""Bounded diagnostic production adapter; no admission or long-campaign path."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.diversity_integration_execution import create,host,controller,assess,read_freeze
from src.doubles.selfplay.campaign_preparation import binding
from src.doubles.selfplay.engine_validation import verify_engine_manifest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['create','host','run','assess','check'])
    p.add_argument('--job',type=Path);p.add_argument('--freeze',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    if a.phase=='create':print(json.dumps(binding(create(a.out,a.freeze))))
    elif a.phase=='check':
        f,b=read_freeze(a.freeze)
        verify_engine_manifest(Path(b['engine']['manifest_path']),Path(b['engine_root']))
        print(json.dumps({'ready_for_bounded_diagnostic':True,'games':f['games'],'admission':False}))
    elif a.phase=='assess':print(json.dumps(binding(assess(a.job.resolve()))))
    else:sys.exit(0 if (host if a.phase=='host' else controller)(a.job.resolve()) else 1)
