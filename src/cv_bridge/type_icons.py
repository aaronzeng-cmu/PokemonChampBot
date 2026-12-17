"""Read the opponent's type icons on the Champions team-preview screen.

Each opponent row shows its type icons to the right of the sprite: a dual-type Pokemon shows
type 1 (left) and type 2 (right), a single-type one only the right icon. The icons are static and
do not change with shiny colours or sprite animation, so they constrain the sprite read
(Dec 8 B3: a white Tatsugiri flickered between Castform, Alcremie and Espeon; its Dragon/Water
icons leave only the Tatsugiri forms).

Exemplars live in ``assets/type_icons/<Type>__<tag>.png`` (``none__*`` = empty left slot) and are
rebuilt from saved preview keyframes with ``scripts/build_type_icon_templates.py``.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ICON_DIR = Path(__file__).resolve().parent / "assets" / "type_icons"
FEATURE_SIZE = 24
# Nearest-exemplar distance on brightness-normalised Lab pixels. Held-out correct matches:
# median 2.8, p99 14.6; the one wrong nearest match (an occluded icon) was 35.1.
MAX_DISTANCE = 22.0
NO_TYPE = "none"

# 1920x1080 frame geometry (Switch 1.3.0): icon top-left x per side, first row top y, row pitch, size.
DEFAULT_GEOMETRY = {"left_x": 1747, "right_x": 1798, "top_y": 168, "row_step": 126, "size": 45}


def icon_feature(crop: np.ndarray) -> np.ndarray:
    """Brightness-normalised Lab pixels, so fade-in frames match full-brightness exemplars."""
    small = cv2.resize(crop, (FEATURE_SIZE, FEATURE_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
    scale = 235.0 / max(float(np.percentile(small.max(axis=2), 97)), 40.0)
    small = np.clip(small * scale, 0, 255).astype(np.uint8)
    return cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1)


def icon_box(row: int, side: str, geometry: dict[str, int] | None = None) -> tuple[int, int, int, int]:
    g = geometry or DEFAULT_GEOMETRY
    return (int(g[f"{side}_x"]), int(g["top_y"]) + int(g["row_step"]) * row, int(g["size"]), int(g["size"]))


class TypeIconReader:
    def __init__(self, icon_dir: Path | str = ICON_DIR, *, max_distance: float = MAX_DISTANCE,
                 geometry: dict[str, int] | None = None) -> None:
        self.max_distance = max_distance
        self.geometry = geometry or DEFAULT_GEOMETRY
        labels, feats = [], []
        for path in sorted(Path(icon_dir).glob("*.png")):
            img = cv2.imread(str(path))
            if img is None:
                continue
            labels.append(path.stem.split("__", 1)[0])
            feats.append(icon_feature(img))
        self.labels = labels
        self._feats = np.stack(feats) if feats else np.zeros((0, FEATURE_SIZE * FEATURE_SIZE * 3), np.float32)

    @property
    def ready(self) -> bool:
        return bool(self.labels)

    def classify(self, crop: np.ndarray | None) -> tuple[str | None, float]:
        """Return (type or 'none', distance); type is None when no exemplar is close enough."""
        if crop is None or crop.size == 0 or not self.ready:
            return None, float("inf")
        d = np.linalg.norm(self._feats - icon_feature(crop), axis=1) / np.sqrt(self._feats.shape[1])
        j = int(np.argmin(d))
        dist = float(d[j])
        return (self.labels[j] if dist <= self.max_distance else None), dist

    def read_row(self, frame: np.ndarray, row: int) -> dict[str, Any]:
        """Types of opponent preview row ``row`` (0-5); ``types`` is None unless both icons read cleanly."""
        out: dict[str, Any] = {"types": None}
        for side in ("left", "right"):
            x, y, w, h = icon_box(row, side, self.geometry)
            label, dist = self.classify(frame[y:y + h, x:x + w])
            out[side], out[f"{side}_distance"] = label, round(dist, 2)
        left, right = out["left"], out["right"]
        if left is not None and right not in (None, NO_TYPE):
            out["types"] = [right] if left == NO_TYPE else [left, right]
        return out


@lru_cache(maxsize=4)
def species_types(dex_path: str) -> dict[str, tuple[str, ...]]:
    """Showdown species id -> ordered types, from the pinned dex JSON."""
    species = json.loads(Path(dex_path).read_text(encoding="utf-8"))["species"]
    return {sid: tuple(entry.get("types") or ()) for sid, entry in species.items()}
