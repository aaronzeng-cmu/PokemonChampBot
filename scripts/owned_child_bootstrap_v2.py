"""Wait for job assignment before launching any workload; explicit local child wait."""
from pathlib import Path
import json, os, subprocess, sys, time

def main():
    folder=Path(sys.argv[1]);args=json.loads((folder/'workload.json').read_text(encoding='utf-8'))
    if sys.stdin.buffer.readline()!=b'job-assigned\n':
        raise RuntimeError('No ownership handshake;workload not launched')
    sys.stdin.close()
    p=subprocess.Popen(args,cwd=Path(__file__).resolve().parents[1],stdin=subprocess.DEVNULL,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    # Written before wait so the outer registry can bind the actual workload identity.
    (folder/'workload-start.json').write_text(json.dumps({'pid':p.pid,'parent_pid':os.getpid(),'launched_at':time.time()}),encoding='utf-8')
    code=p.wait()
    (folder/'workload-exit.json').write_text(json.dumps({'pid':p.pid,'exit_code':code,'waited':True,'at':time.time()}),encoding='utf-8')
    return code

if __name__=='__main__':sys.exit(main())
