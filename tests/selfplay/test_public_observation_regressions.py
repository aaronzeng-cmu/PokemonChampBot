"""Pinned-engine reproductions of the four independent P2 review findings."""
import json
import subprocess

import pytest

from config.settings import ROOT_DIR
from scripts.check_selfplay_reference import bindings, prepare

CASES = (
    "real-tailwind-both-player-orientations",
    "training-side-condition-inventory-and-bench-references",
    "real-baton-pass-and-public-volatile-transfer",
    "real-illusion-damaging-reveal",
    "illusion-public-status-boosts-volatiles-and-later-damage",
    "ots-published-fields-and-separate-reset-privacy",
    "illusion-appearance-evidence-reattribution",
)


@pytest.fixture(scope="module")
def fixture_input(tmp_path_factory):
    recipe = json.loads((ROOT_DIR / "config/selfplay/p2.json").read_text(encoding="utf-8"))
    _, fixture = prepare(recipe, bindings(recipe))
    path = tmp_path_factory.mktemp("observation-input") / "input.json"
    path.write_text(json.dumps(fixture), encoding="utf-8")
    return ROOT_DIR / recipe["engine_root"], path


@pytest.mark.parametrize("name", CASES)
def test_review_public_observation_case(name, fixture_input, tmp_path):
    engine, source = fixture_input
    output = tmp_path / "evidence.json"
    result = subprocess.run(["node", str(ROOT_DIR / "scripts/selfplay_observation_checks.js"), str(engine),
                             str(source), str(output), name], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    evidence = json.loads(output.read_text(encoding="utf-8"))
    assert evidence["passed"] == [name]
    assert evidence["fixtures"]
