"""Capture the bounded public P1b source batch; no team is admitted by this step."""
import argparse,json,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.acquisition import PublicCapture
from src.doubles.selfplay.provenance import file_hash,write_json
from src.doubles.selfplay.sources import discover_expansion


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=ROOT/"config/selfplay/p1b.json")
    p.add_argument("--cache",type=Path,default=ROOT/"tmp/selfplay-p1b-cache")
    p.add_argument("--fetch",action="store_true"); p.add_argument("--out",type=Path,required=True)
    args=p.parse_args(); out=args.out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/"tmp") or not args.cache.resolve().is_relative_to(ROOT/"tmp"):
        p.error("Use new workspace tmp output and a workspace tmp cache")
    out.mkdir(parents=True); config=json.loads(args.config.read_text(encoding="utf-8"))
    index_path=ROOT/config["discovery_index"]; index=json.loads(index_path.read_text(encoding="utf-8"))
    capture=PublicCapture(args.cache,limits=config["limits"],allow_fetch=args.fetch)
    candidates,audit=discover_expansion(index,capture,config)
    write_json(out/"candidates.json",candidates); write_json(out/"acquisition.json",audit)
    write_json(out/"manifest.json",{"config_path":str(args.config.resolve()),"config_sha256":file_hash(args.config),
        "index_sha256":file_hash(index_path),"invocation":[sys.executable,*sys.argv],
        "candidates_sha256":file_hash(out/"candidates.json"),"audit_sha256":file_hash(out/"acquisition.json")})
    print(json.dumps({"candidates":len(candidates),"failures":len(audit["failures"]),"paste_urls":audit["paste_urls"],
        "sheet_urls":audit["sheet_urls"],"metavgc_records":audit["metavgc_records"],"requests":capture.requests},indent=2))


if __name__=="__main__": main()
