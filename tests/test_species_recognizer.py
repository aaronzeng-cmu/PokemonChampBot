"""SpeciesRecognizer: CNN-first with pHash fallback + closed-set handling."""

from __future__ import annotations

import numpy as np

from src.cv_bridge.species_classifier.recognizer import SpeciesRecognizer


class _FakeMatcher:
    ready = True

    def __init__(self):
        self.calls = 0

    def build_index(self):
        pass

    def identify_sprite(self, crop, *, exclude_forms=False, allowed=None):
        self.calls += 1
        return "fallback_species"

    def rank_sprite(self, crop, *, top_n=10, exclude_forms=False, allowed=None):
        return {"ranked": [("fallback_species", 1.0)], "best_species_id": "fallback_species"}


class _FakeCNN:
    def __init__(self, species, prob):
        self.species, self.prob = species, prob

    def rank_sprite(self, crop, *, top_n=1, exclude_forms=False, allowed=None):
        return {
            "ranked": [(self.species, self.prob)],
            "best_species_id": self.species,
            "best_prob": self.prob,
            "margin": self.prob,
        }


def _rec(cnn, matcher):
    r = SpeciesRecognizer(matcher=matcher, conf_min=0.5)
    r._cnn = cnn  # inject, skip real load
    return r


CROP = np.zeros((8, 8, 3), dtype=np.uint8)


def test_high_confidence_cnn_wins():
    m = _FakeMatcher()
    r = _rec(_FakeCNN("garchomp", 0.95), m)
    assert r.identify_sprite(CROP) == "garchomp"
    assert m.calls == 0  # fallback untouched


def test_low_confidence_cnn_falls_back_to_phash():
    m = _FakeMatcher()
    r = _rec(_FakeCNN("garchomp", 0.20), m)
    assert r.identify_sprite(CROP) == "fallback_species"
    assert m.calls == 1


def test_closed_set_trusts_confident_cnn_pick():
    m = _FakeMatcher()
    r = _rec(_FakeCNN("garchomp", 0.80), m)
    assert r.identify_sprite(CROP, allowed={"garchomp", "staraptor"}) == "garchomp"
    assert m.calls == 0  # closed set: confident CNN wins, no pHash fallback


def test_closed_set_low_conf_falls_back_to_phash():
    """CNN may lack a class (e.g. Kommo-o) and score ~0 on a real icon.

    Fall through to pHash, which indexes every downloaded menu icon. pHash still
    applies its own closed_max_distance gate so empty/animating slots stay unknown.
    """
    m = _FakeMatcher()
    r = _rec(_FakeCNN("garchomp", 0.20), m)
    assert r.identify_sprite(CROP, allowed={"garchomp", "staraptor"}) == "fallback_species"
    assert m.calls == 1


def test_falls_back_when_cnn_unavailable():
    m = _FakeMatcher()
    r = SpeciesRecognizer(matcher=m)
    r._cnn_failed = True  # simulate missing weights / ultralytics
    assert r.identify_sprite(CROP) == "fallback_species"
    assert m.calls == 1
