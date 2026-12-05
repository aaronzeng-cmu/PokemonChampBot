"""Independent pinned-method witnesses for the prepared native P3b kernels."""
import ctypes as C
import itertools
import json
import os
from pathlib import Path
import subprocess

import pytest

from config.settings import ROOT_DIR
from scripts.check_selfplay_mechanics import evaluate, make_schedule, word
from src.doubles.selfplay.mechanics import KERNELS, PreparedMechanics, _fill
from src.doubles.selfplay.provenance import write_json

BUILD = ROOT_DIR / os.environ.get("SELFPLAY_MECHANICS_BUILD", "tmp/selfplay-p3b-mechanics-build-05/build-manifest.json")


@pytest.fixture(scope="module")
def api():
    return PreparedMechanics(BUILD)


@pytest.fixture(scope="module")
def independent(api, tmp_path_factory):
    out = tmp_path_factory.mktemp("prepared-oracle")
    data = json.loads(Path(api.build["artifacts"]["mechanics-data.json"]["path"]).read_text(encoding="utf-8"))
    schedule = make_schedule(api, data)
    # Fresh PS method calls for every category/effect, adversarial targets and
    # real hook examples. Keep the 50k campaign as a separately sealed run.
    selected = {}
    for row in schedule["rows"]:
        i = row["input"]; kind = row["kind"]
        key = (kind, i.get("move_id"), i.get("kind"), i.get("source"), i.get("secondary"), i.get("critical"),
            i.get("ratio"), i.get("blocked"), tuple(i.get("alive", [])), json.dumps(row.get("fixture", {}), sort_keys=True))
        selected[key] = row
    schedule["rows"] = list(selected.values())
    write_json(out / "schedule.json", schedule)
    args = ["node", str(ROOT_DIR / "scripts/selfplay_mechanics_oracle.js"), api.build["engine_root"],
        api.build["artifacts"]["cohort.json"]["path"], api.build["artifacts"]["dex.json"]["path"],
        str(out / "schedule.json"), str(out / "oracle.json")]
    result = subprocess.run(args, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    expected = json.loads((out / "oracle.json").read_text(encoding="utf-8"))
    assert expected["complete_games"] == 0 and expected["fixture_mutations"]
    return [(row, ref["expected"]) for row, ref in zip(schedule["rows"], expected["results"])]


@pytest.mark.parametrize("kind", ["order", "targets", "damage", "accuracy", "critical", "effects", "hp"])
def test_fresh_pinned_methods_match_native_prepared_results(api, independent, kind):
    rows = [(r, e) for r, e in independent if r["kind"] == kind]
    assert rows
    for row, expected in rows:
        actual = evaluate(api, row)
        assert {k: actual[k] for k in expected} == expected, row


@pytest.mark.parametrize("size", [2, 3, 4])
def test_multiway_ties_enumerate_every_permutation_once(api, size):
    counts = {}
    for indexes in itertools.product(*(range(n) for n in range(size, 1, -1))):
        draws = [word(k, n) for k, n in zip(indexes, range(size, 1, -1))]
        out = api.evaluate("order", {"count":size,"actions":[{"id":i+1,"speed":100} for i in range(4)],
            "draws":draws + [0]*(3-len(draws))})
        key = tuple(out["ids"][:size]); counts[key] = counts.get(key, 0) + 1
        assert out["draws_used"] == size-1
    assert set(counts) == set(itertools.permutations(range(1, size+1)))
    assert set(counts.values()) == {1}


@pytest.mark.parametrize("kind", list(KERNELS))
def test_native_rejections_preserve_entire_output_buffer(api, kind):
    move = api.ids["moves"]["flamethrower"]
    invalid = {"order":{"count":5}, "targets":{"source":4},
        "damage":{"move_id":move,"roll":16}, "accuracy":{"move_id":move,"accuracy_stage":7},
        "effects":{"move_id":move,"secondary":2}, "hp":{"move_id":move,"max_hp":0}}
    source, result = KERNELS[kind]
    inputs = _fill(source(), invalid[kind]); output = result()
    C.memset(C.byref(output), 0xA5, C.sizeof(output)); before = bytes(output)
    code = getattr(api.lib, "pm_"+kind)(C.byref(inputs), C.byref(output))
    assert code in (2,3) and bytes(output) == before


@pytest.mark.parametrize("value", [-1,2**32,True,1.5,"1"])
def test_python_bridge_rejects_silent_integer_wrap(api, value):
    with pytest.raises(ValueError):
        api.evaluate("order", {"count":value})


@pytest.mark.parametrize("field", range(6))
def test_named_draw_identity_includes_each_key_component(api, field):
    key = [12345, 21, 0, 2, 5, 0]; before = api.chance(*key)
    key[field] += 1
    assert api.chance(*key) != before


def test_accuracy_hook_can_force_zero_after_stages(api):
    out = api.evaluate("accuracy", {"move_id":api.ids["moves"]["focusblast"], "accuracy_stage":6,
        "evasion_stage":-6, "post_override":1, "post_accuracy":0, "draw":0})
    assert out == {"accuracy":0,"hit":0,"draws_used":1}


def test_unsupported_move_and_invalid_critical_ratio_reject(api):
    with pytest.raises(ValueError, match="error 3"):
        api.evaluate("damage", {"move_id":api.ids["moves"]["metronome"]})
    with pytest.raises(ValueError, match="critical ratio"):
        api.critical(0,5)


def test_kernel_build_does_not_admit_training_or_expose_battle_step(api):
    assert api.build["transition_backend"] == "prepared-kernels-only"
    assert api.build["native_training_teams_admitted"] == 0
    assert not hasattr(api, "step")
    assert api.contract["limitations"]
