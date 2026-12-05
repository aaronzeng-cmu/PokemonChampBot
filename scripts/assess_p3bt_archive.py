"""One separately pinned passive assessment,under the repaired host."""
from pathlib import Path
import argparse,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['capture','assess'])
    p.add_argument('--policy',required=True);p.add_argument('--sha256',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();pin={'path':str(Path(a.policy).resolve()),'sha256':a.sha256}
    if a.command=='assess':
        from src.doubles.selfplay.p3bt_archive_v1 import assess
        print(assess(pin,a.out),flush=True)
    else:
        from src.doubles.selfplay.owned_host_v2 import run_owned
        out=Path(a.out).resolve();result=out.parent/(out.name+'-result')
        assert not out.exists() and not result.exists()
        command=run_owned([sys.executable,'-u',str(Path(__file__).resolve()),'assess',
            '--policy',pin['path'],'--sha256',pin['sha256'],'--out',str(result)],out,
            {'wall_seconds':7200,'cpu_seconds':14400,'rss_bytes':8*2**30,'output_bytes':2*2**30},[out,result])
        print(command,flush=True)
        if not command['normal_completion']:raise RuntimeError('Archival assessor failed;preserve without silently repeating')

if __name__=='__main__':main()
