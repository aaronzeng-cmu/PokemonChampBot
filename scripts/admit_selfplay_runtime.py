"""Issue explicit restricted admission after independent adapter review only."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.doubles.selfplay.restricted_capability import RestrictedCapability
from src.doubles.selfplay.restricted_admission import issue

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capability',required=True,type=Path)
    p.add_argument('--sha256',required=True)
    p.add_argument('--review',required=True,type=Path)
    p.add_argument('--review-sha256',required=True)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    print(issue(RestrictedCapability(a.capability,a.sha256),a.review,a.review_sha256,a.out))
