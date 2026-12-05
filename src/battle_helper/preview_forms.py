"""Conservative, one-frame recognition of public alternate forms at team preview.

This module is imported only by the live follower's preview worker. The normal
memory reader and damage path do not load the image-recognition dependencies.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.core.data.species_forms import public_form_alternatives
from .dex import ChampionsDex, to_id

_COORDINATES = Path(__file__).resolve().parents[1] / "cv_bridge" / "ui_coordinates.json"
_MAX_DISTANCE = 0.58
_FULL_MARGIN = 0.025
_FORM_MARGIN = 0.12
_FRAME_MAX_DISTANCE = 0.72
_FRAME_MARGIN = 0.04


def recognize_preview_forms(
    png: bytes, dex: ChampionsDex, *, matcher: Any = None,
) -> dict[str, str]:
    """Return unique, visually distinguished base→form hints or no hints.

    Four recognizable icons confirm that the frame is a team preview. Both
    alternatives must be present in the icon index; missing female/region
    assets cannot silently turn an ambiguous icon into a base-form verdict.
    """

    import cv2
    import numpy as np
    from src.cv_bridge.sprite_matcher import SpriteMatcher

    frame = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        return {}
    height, width = frame.shape[:2]
    if width < 960 or height < 540 or abs(width / height - 16 / 9) > 0.08:
        return {}
    config = json.loads(_COORDINATES.read_text(encoding="utf-8"))
    slots = config.get("teampreview", {}).get("enemy_sprite_slots", {})
    recognizer = matcher or SpriteMatcher()
    known_icons = recognizer.known_species_ids()
    candidates: dict[str, list[str]] = defaultdict(list)
    recognized = 0
    for index in range(1, 7):
        box = slots.get(f"slot_{index}")
        if not isinstance(box, list) or len(box) != 4:
            continue
        x, y, w, h = (int(value) for value in box)
        x0, y0 = round(x * width / 1920), round(y * height / 1080)
        x1, y1 = round((x + w) * width / 1920), round((y + h) * height / 1080)
        crop = frame[max(0, y0):min(height, y1), max(0, x0):min(width, x1)]
        if crop.size == 0:
            continue
        full = recognizer.rank_sprite(crop, exclude_forms=True, top_n=2)
        best = to_id(full.get("best_species_id"))
        distance = full.get("best_distance")
        margin = full.get("margin")
        if not best or type(distance) not in (int, float) or type(margin) not in (int, float):
            continue
        if distance > _FRAME_MAX_DISTANCE or margin < _FRAME_MARGIN:
            continue
        recognized += 1
        if distance > _MAX_DISTANCE or margin < _FULL_MARGIN:
            continue
        species = dex.species(best)
        if not species:
            continue
        base = to_id(species.get("base_species") or species.get("name"))
        forms = public_form_alternatives(base, dex=dex)
        if len(forms) < 2 or best not in forms or not set(forms) <= known_icons:
            continue
        closed = recognizer.rank_sprite(crop, allowed=set(forms), top_n=2)
        if (
            to_id(closed.get("best_species_id")) == best
            and type(closed.get("best_distance")) in (int, float)
            and type(closed.get("margin")) in (int, float)
            and closed["best_distance"] <= _MAX_DISTANCE
            and closed["margin"] >= _FORM_MARGIN
        ):
            candidates[base].append(best)
    if recognized < 4:
        return {}
    return {base: forms[0] for base, forms in candidates.items() if len(forms) == 1}
