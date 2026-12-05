"""Icon download maps hyphenated base names (Kommo-o) to Menu CP NNNN.png."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.cv_bridge.tools.download_icons import (
    _DEFAULT_OUT,
    _build_species_lookup,
    resolve_species_id,
)


def test_hyphenated_base_species_map_to_empty_suffix():
    lookup = _build_species_lookup()
    # Previously mis-keyed as form suffix "o" / "z" / "oh" from the display name.
    assert lookup.get((784, "")) == "kommoo"
    assert lookup.get((782, "")) == "jangmoo"
    assert lookup.get((474, "")) == "porygonz"
    assert lookup.get((250, "")) == "hooh"
    assert lookup.get((1002, "")) == "chienpao"
    assert lookup.get((1001, "")) == "wochien"


def test_mega_forms_still_use_forme_suffix():
    lookup = _build_species_lookup()
    assert lookup.get((248, "mega")) == "tyranitarmega"
    assert lookup.get((26, "megax")) == "raichumegax"


def test_resolve_kommoo_menu_title():
    lookup = _build_species_lookup()
    assert resolve_species_id("File:Menu CP 0784.png", lookup) == "kommoo"
    assert resolve_species_id("File:Menu Champs 0784.png", lookup) == "kommoo"


def test_champions_menu_form_titles_map_to_current_dex():
    lookup = _build_species_lookup()
    assert resolve_species_id("File:Menu Champs 0666.png", lookup) == "vivillon"
    assert resolve_species_id("File:Menu Champs 0666-High Plains.png", lookup) == "vivillonhighplains"
    assert resolve_species_id("File:Menu Champs 0666-Poké Ball.png", lookup) == "vivillonpokeball"
    assert resolve_species_id("File:Menu Champs 0869-Caramel Swirl.png", lookup) == "alcremiecaramelswirl"
    assert resolve_species_id("File:Menu Champs 0671-Yellow.png", lookup) == "florgesyellow"
    assert resolve_species_id("File:Menu Champs 0676-Star.png", lookup) == "furfroustar"
    assert resolve_species_id("File:Menu Champs 0869-Salted Cream.png", lookup) == "alcremiesaltedcream"
    assert resolve_species_id("File:Menu Champs 0876-Female.png", lookup) == "indeedeef"
    assert resolve_species_id("File:Menu Champs 0711-Jumbo.png", lookup) == "gourgeistsuper"
    assert resolve_species_id("File:Menu Champs 0925-Three.png", lookup) == "maushold"
    assert resolve_species_id("File:Menu Champs 0925.png", lookup) == "mausholdfour"


def test_local_icon_pack_includes_kommoo_when_present():
    """If the Champions icon pack is checked out, Kommo-o must be in it.

    Regression for the hyphenated-name download bug: Menu CP 0784.png was
    skipped, so closed-set recognition could never recover Kommo-o via pHash.
    """
    icons = Path(_DEFAULT_OUT)
    if not icons.is_dir() or not any(icons.glob("*.png")):
        pytest.skip("pokemon_icons pack not present")
    assert (icons / "kommoo.png").is_file()
    # Spot-check a few other common Champions species.
    for sid in ("raichu", "sinistcha", "ninetalesalola", "tyranitar", "drampa"):
        assert (icons / f"{sid}.png").is_file(), sid
