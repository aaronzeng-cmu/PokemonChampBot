"""One-shot preview icon evidence must stay bounded and form-specific."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from config.regulation import REGULATION
from src.battle_helper.dex import get_dex
from src.battle_helper.preview_forms import recognize_preview_forms


class _Matcher:
    def __init__(self, species):
        self.species = species

    def known_species_ids(self):
        return {"goodra", "goodrahisui", *self.species}

    def rank_sprite(self, crop, *, exclude_forms=False, allowed=None, top_n=2):
        species = self.species[int(crop[0, 0, 0]) - 1]
        return {
            "best_species_id": species,
            "best_distance": 0.3,
            "margin": 0.2,
        }


def _preview_frame(species, *, matcher=None):
    from src.battle_helper.preview_forms import _COORDINATES

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    slots = json.loads(_COORDINATES.read_text(encoding="utf-8"))["teampreview"]["enemy_sprite_slots"]
    for index in range(1, 7):
        x, y, _, _ = slots[f"slot_{index}"]
        frame[y, x] = (index, 0, 0)
    ok, png = cv2.imencode(".png", frame)
    assert ok
    return recognize_preview_forms(png.tobytes(), get_dex(format_id=REGULATION.singles_format),
                                   matcher=matcher or _Matcher(species))


def test_preview_recognizes_unique_hisuian_goodra():
    assert _preview_frame(["goodrahisui", "cinderace", "lucario", "metagross", "rillaboom", "hippowdon"]) == {
        "goodra": "goodrahisui",
    }


def test_preview_with_both_goodra_forms_stays_unresolved():
    assert _preview_frame(["goodrahisui", "goodra", "lucario", "metagross", "rillaboom", "hippowdon"]) == {}


def test_preview_missing_alternate_icon_stays_unresolved():
    species = ["goodrahisui", "cinderace", "lucario", "metagross", "rillaboom", "hippowdon"]
    matcher = _Matcher(species)
    matcher.known_species_ids = lambda: {"goodra"}
    assert _preview_frame(species, matcher=matcher) == {}


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        (("goodrahisui", "cinderace", "lucario", "metagross", "rillaboom", "hippowdon"),
         {"goodra": "goodrahisui"}),
        (("indeedeef", "cinderace", "lucario", "metagross", "rillaboom", "hippowdon"),
         {"indeedee": "indeedeef"}),
    ],
)
def test_real_form_icon_survives_preview_sized_crops(names, expected):
    from src.battle_helper.preview_forms import _COORDINATES

    slots = json.loads(_COORDINATES.read_text(encoding="utf-8"))["teampreview"]["enemy_sprite_slots"]
    icons = Path(__file__).resolve().parents[1] / "src/cv_bridge/assets/pokemon_icons"
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for index, name in enumerate(names, 1):
        x, y, w, h = slots[f"slot_{index}"]
        frame[y:y+h, x:x+w] = (75, 50, 105)
        icon = cv2.imread(str(icons / f"{name}.png"), cv2.IMREAD_UNCHANGED)
        assert icon is not None and icon.shape[2] == 4
        icon = cv2.resize(icon, (w - 8, h - 8))
        region = frame[y+4:y+h-4, x+4:x+w-4]
        alpha = icon[:, :, 3:4].astype(np.float32) / 255
        region[:] = (icon[:, :, :3] * alpha + region * (1 - alpha)).astype(np.uint8)
    ok, png = cv2.imencode(".png", frame)
    assert ok
    assert recognize_preview_forms(png.tobytes(), get_dex(format_id=REGULATION.singles_format)) == expected
