"""Run one command while holding off Windows idle sleep, then release the hold (as the original campaign launchers did).

Usage: python scripts/run_with_power_hold.py RECORD.json -- command args...
Writes RECORD.json with the command, exit code, timing and whether the hold was released. Prevents idle sleep only;
a closed lid or an explicit Sleep still sleeps, and no setting is changed.
"""
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import time

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def main():
    record = Path(sys.argv[1]); require_sep = sys.argv[2] == '--'
    if not require_sep:
        raise SystemExit('usage: run_with_power_hold.py RECORD.json -- command args...')
    args = sys.argv[3:]; started = time.time()
    held = bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))
    code = None
    try:
        code = subprocess.call(args)
    finally:
        released = bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS))
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps({'args':args,'exit_code':code,'started_unix':started,'finished_unix':time.time(),
                                      'seconds':time.time()-started,'power_hold':held,'power_released':released}, indent=1))
    sys.exit(code if code is not None else 1)


if __name__ == '__main__':
    main()
