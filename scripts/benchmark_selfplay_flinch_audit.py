"""Sequential complete diagnostic benchmark including transient flinch exports."""
from pathlib import Path
import sys,argparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def benchmark(run,out):
    path=ROOT/'scripts/benchmark_selfplay_gen5.py';text=path.read_text(encoding='utf-8')
    for a,b in [
      ('from src.doubles.selfplay.gen5 import NativeGen5Pool','from src.doubles.selfplay.flinch_audit import NativeFlinchPool as NativeGen5Pool'),
      ("                    if stream!=step['gen5']:raise ValueError('Boundary Gen5 mismatch')", "                    if stream!=step['gen5']:raise ValueError('Boundary Gen5 mismatch')\n                    fa=pool.flinch_trusted(0)\n                    if fa!=step['flinch']:raise ValueError('Boundary transient flinch mismatch')\n                    hashes.append(digest(fa))"),
      ('shutil.copyfile(Path(__file__),source)',"shutil.copyfile(ROOT/'scripts/benchmark_selfplay_flinch_audit.py',source)"),
      ("'included':'Original set", "'included':'Opt-in native flinch recording plus complete transient exports, original equality and hashing; Original set")]:
        if text.count(a)!=1:raise ValueError('Flinch benchmark source drift: '+a)
        text=text.replace(a,b)
    scope={'__file__':str(path),'__name__':'flinch_benchmark_adapter'};exec(compile(text,str(path),'exec'),scope);return scope['benchmark'](run,out)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();benchmark(a.run,a.out)
