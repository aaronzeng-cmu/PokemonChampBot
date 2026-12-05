"""Prepare an unadmitted three-team runtime certificate; executes no battles."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.three_team_capability import prepare
from src.doubles.selfplay.campaign_preparation import binding

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    print(json.dumps(binding(prepare(a.out))))
