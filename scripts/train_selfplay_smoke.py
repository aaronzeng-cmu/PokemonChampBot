"""Run one bounded, explicitly admitted from-scratch PPO smoke pilot."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import ctypes
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.doubles.selfplay.smoke_pilot import run

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'],required=True)
    p.add_argument('--wall-seconds',type=int,default=900)
    a=p.parse_args();held=False
    if os.name=='nt':held=bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
    try:print(run(a.out,a.device,a.wall_seconds))
    finally:
        if held:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
