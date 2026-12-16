"""Rebuild the team-preview type-icon exemplars from saved TEAM_PREVIEW keyframes.

Opponent rows whose sprite the species CNN reads with >= 0.9 confidence are labelled with that
species' dex types (left icon = type 1, right = type 2, a single type shows only the right icon,
the empty left slot is labelled ``none``). Up to ``--per-type`` exemplars per label are written,
spread over sessions. Then a leave-one-frame-out check reports nearest-exemplar accuracy.

  python scripts/build_type_icon_templates.py [--keyframes "logs/switch_live/*/keyframes/*TEAM_PREVIEW*.jpg"]
"""
from __future__ import annotations

import argparse
import glob
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from src.cv_bridge.perception import PerceptionModule  # noqa: E402
from src.cv_bridge.type_icons import ICON_DIR, MAX_DISTANCE, NO_TYPE, icon_box, icon_feature, species_types  # noqa: E402

DEX = ROOT / "data" / REGULATION.slug / "showdown_dex_fa76963.json"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--keyframes", default=str(ROOT / "logs/switch_live/*/keyframes/*TEAM_PREVIEW*.jpg"))
    ap.add_argument("--out", type=Path, default=ICON_DIR)
    ap.add_argument("--per-type", type=int, default=8)
    ap.add_argument("--min-prob", type=float, default=0.9)
    args = ap.parse_args()

    perc = PerceptionModule(ocr_enabled=False)
    cnn = perc.sprite_matcher._cnn_model()
    types_of = species_types(str(DEX))
    slots = perc.teampreview_regions["enemy_sprite_slots"]
    samples: list[tuple[str, str, str, np.ndarray]] = []  # label, frame path, session, crop
    for path in sorted(glob.glob(args.keyframes)):
        frame = cv2.imread(path)
        if frame is None or frame.shape[:2] != (1080, 1920):
            continue
        session = Path(path).parents[1].name
        for row in range(6):
            x, y, w, h = slots[f"slot_{row + 1}"]
            res = cnn.rank_sprite(frame[y:y + h, x:x + w], top_n=1, exclude_forms=True)
            sid, prob = res["best_species_id"], float(res["best_prob"] or 0.0)
            types = types_of.get(sid or "")
            if not types or prob < args.min_prob:
                continue
            labels = {"left": types[0], "right": types[1]} if len(types) == 2 else {"left": NO_TYPE, "right": types[0]}
            for side, label in labels.items():
                bx, by, bw, bh = icon_box(row, side)
                samples.append((label, path, session, frame[by:by + bh, bx:bx + bw].copy()))
    if not samples:
        raise SystemExit("no confident preview rows found")

    feats = np.stack([icon_feature(s[3]) for s in samples])
    correct, wrong = 0, []
    for k, (label, path, _, _) in enumerate(samples):
        d = np.linalg.norm(feats - feats[k], axis=1) / np.sqrt(feats.shape[1])
        d[[m for m, s in enumerate(samples) if s[1] == path]] = np.inf
        j = int(np.argmin(d))
        if samples[j][0] == label:
            correct += 1
        else:
            wrong.append((label, samples[j][0], round(float(d[j]), 1), d[j] <= MAX_DISTANCE))
    print(f"{len(samples)} labelled icons, {Counter(s[0] for s in samples)}")
    print(f"leave-one-frame-out nearest exemplar: {correct}/{len(samples)}; wrong (true, got, dist, accepted): {wrong}")

    by_label: dict[str, list[int]] = defaultdict(list)
    for k, s in enumerate(samples):
        by_label[s[0]].append(k)
    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("*.png"):
        old.unlink()
    written = 0
    for label, idxs in sorted(by_label.items()):
        picked, seen = [], set()
        for k in idxs:  # one per session first, then fill
            if samples[k][2] not in seen:
                picked.append(k)
                seen.add(samples[k][2])
        picked += [k for k in idxs if k not in picked]
        for n, k in enumerate(picked[: args.per_type]):
            cv2.imwrite(str(args.out / f"{label}__{samples[k][2]}_{n}.png"), samples[k][3])
            written += 1
    print(f"wrote {written} exemplars for {len(by_label)} labels to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
