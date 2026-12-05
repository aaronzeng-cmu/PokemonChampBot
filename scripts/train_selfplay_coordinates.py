"""Run one source-bound coordinate-policy diagnostic, benchmark or pilot."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import ctypes
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.doubles.selfplay.coordinate_pilot import tasks,benchmark,run,resume

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['tasks','benchmark','run','resume'],required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'])
    p.add_argument('--benchmark',type=Path);p.add_argument('--tasks',type=Path)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--checkpoint-sha');p.add_argument('--contract',type=Path)
    p.add_argument('--wall-seconds',type=int,default=900);a=p.parse_args();held=False
    if a.mode=='tasks' and not a.device:p.error('--device required')
    if a.mode=='run' and not all((a.benchmark,a.tasks)):p.error('--benchmark and --tasks required')
    if a.mode=='resume' and not all((a.checkpoint,a.checkpoint_sha,a.contract)):p.error('Exact checkpoint hash and contract required')
    if os.name=='nt':held=bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
    try:
        if a.mode=='tasks':result=tasks(a.out,a.device)
        elif a.mode=='benchmark':result=benchmark(a.out)
        elif a.mode=='run':result=run(a.out,a.benchmark,a.tasks,a.wall_seconds)
        else:result=resume(a.out,a.checkpoint,a.checkpoint_sha,a.contract)
        print(result)
    finally:
        if held:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
