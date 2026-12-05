"""Summarize a preview probe without decoding unreviewed numeric identities."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import lzma
from pathlib import Path


def summarize(session: Path) -> dict:
    counts: Counter = Counter()
    samples, reasons, layouts = [], set(), []
    path = session if session.is_file() else session / "events.jsonl"
    if not path.is_file():
        path = session / "events.jsonl.xz"
    opener = lzma.open if path.suffix == ".xz" else open
    fingerprint = ""
    tuples: Counter = Counter()
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            kind = row.get("kind", "")
            if kind == "metadata":
                fingerprint = str((row.get("payload") or {}).get("sha256") or "")
            if not kind.startswith("preview_identity_"):
                continue
            counts[kind] += 1
            payload = row.get("payload") or {}
            if kind == "preview_identity_candidate":
                samples.append({"sequence": row.get("sequence"), "host_utc": row.get("host_utc"),
                                "generation": payload.get("generation"), "rows": payload.get("rows")})
                for item in payload.get("rows") or ():
                    if isinstance(item, dict) and all(type(item.get(key)) is int
                                                       for key in ("personal_id", "form", "gender")):
                        tuples[tuple(item[key] for key in ("personal_id", "form", "gender"))] += 1
            if kind == "preview_identity_layout":
                layouts.append({"sequence": row.get("sequence"), "layout": payload.get("layout")})
            if payload.get("reason"):
                reasons.add(str(payload["reason"]))
    review_path = Path(__file__).resolve().parents[1] / "src/cv_bridge/resources/preview_identity_review_v1.json"
    try:
        review = json.loads(review_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        review = {}
    reviewed = {tuple(entry.get(key) for key in ("personal_id", "form", "gender"))
                for entry in review.get("entries", ()) if isinstance(entry, dict)}
    build_matches = bool(fingerprint and fingerprint == review.get("metadata_sha256"))
    candidate_tuples = [
        {"personal_id": key[0], "form": key[1], "gender": key[2], "samples": count,
         "reviewed_for_build": build_matches and key in reviewed}
        for key, count in sorted(tuples.items())
    ]
    return {"counts": dict(counts), "samples": samples, "layouts": layouts, "unavailable_reasons": sorted(reasons),
            "metadata_sha256": fingerprint, "review_build_matches": build_matches,
            "candidate_tuples": candidate_tuples,
            "promotion": False, "next_step": "Review rows against preview screenshots; numeric form codes are not inferred."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.session), indent=2, ensure_ascii=False))
