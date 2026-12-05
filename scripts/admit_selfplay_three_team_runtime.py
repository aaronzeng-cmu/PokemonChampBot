"""Issue exact three-team admission only with a separately pinned integration review."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.three_team_capability import ThreeTeamCapability
from src.doubles.selfplay.three_team_admission import issue
from src.doubles.selfplay.campaign_preparation import binding

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('capability','review','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--sha256',required=True);p.add_argument('--review-sha256',required=True);a=p.parse_args()
    print(json.dumps(binding(issue(ThreeTeamCapability(a.capability,a.sha256),a.review,a.review_sha256,a.out))))
