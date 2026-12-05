"""Benchmark or execute one bounded batched PPO systems pilot."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import ctypes
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.doubles.selfplay.batched_pilot import benchmark, run, resume

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['benchmark', 'run', 'resume'], required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--benchmark', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--checkpoint-sha')
    p.add_argument('--contract', type=Path)
    p.add_argument('--wall-seconds', type=int, default=900)
    a = p.parse_args(); held = False
    if a.mode == 'run' and a.benchmark is None: p.error('--benchmark required')
    if a.mode == 'resume' and not all((a.checkpoint, a.checkpoint_sha, a.contract)):
        p.error('resume requires checkpoint, its hash and exact contract')
    if os.name == 'nt': held = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
    try:
        if a.mode == 'benchmark': result = benchmark(a.out)
        elif a.mode == 'run': result = run(a.out, a.benchmark, a.wall_seconds)
        else: result = resume(a.out, a.checkpoint, a.checkpoint_sha, a.contract)
        print(result)
    finally:
        if held: ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
