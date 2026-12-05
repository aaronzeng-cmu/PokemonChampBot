"""P3b exact data and rejection gates; no native battle coverage is claimed."""
import copy
import json
import os
from pathlib import Path
import subprocess

import pytest

from config.settings import ROOT_DIR
from src.doubles.selfplay.admission import STATS, CapabilityGate, TrainingCorpus, requirements
from src.doubles.selfplay.general_observation import project_actor
from src.doubles.selfplay.general_state import GeneralRosterPool
from src.doubles.selfplay.provenance import digest, file_hash, write_json

BUILD = ROOT_DIR / os.environ.get("SELFPLAY_GENERAL_BUILD", "tmp/selfplay-p3b-build-07/build-manifest.json")


@pytest.fixture(scope="module")
def assets():
    build = json.loads(BUILD.read_text(encoding="utf-8"))
    recipe = json.loads((ROOT_DIR / "config/selfplay/p3b.json").read_text(encoding="utf-8"))
    corpus = TrainingCorpus(ROOT_DIR / recipe["corpus"], recipe["corpus_sha256"], build["engine"]["tree_sha256"])
    dex = json.loads(Path(build["artifacts"]["dex.json"]["path"]).read_text(encoding="utf-8"))
    return recipe, corpus, dex


@pytest.fixture()
def native():
    with GeneralRosterPool(BUILD, width=2) as pool:
        yield pool


def test_training_projection_preserves_original_orders_and_provenance(assets):
    recipe, corpus, _ = assets
    assert len(corpus.team_ids) == 1250
    bindings = []
    for team_id in recipe["candidate_team_ids"]:
        source, runtime = corpus.team(team_id), corpus.runtime_team(team_id)
        for original, row in zip(source["sets"], runtime):
            assert row["moves"] == original["move_order"]
            assert sorted(row["moves"]) == original["moves"]
            assert set(row) == {"species", "item", "ability", "nature", "gender", "level", "points", "ivs", "moves"}
            assert all(row[k] == original[k] for k in set(row) - {"moves"})
        assert source["split"] == "train"
        bindings.append(corpus.binding(team_id))
        runtime[0]["points"]["hp"] = 999
        assert corpus.runtime_team(team_id)[0]["points"]["hp"] != 999
    assert len({r["family_id"] for r in bindings}) == 2


@pytest.mark.parametrize("candidate", [0, 1])
@pytest.mark.parametrize("orientation", [0, 1])
def test_unchanged_native_rosters_match_pinned_reference_all_stats_and_four_pp(assets, native, candidate, orientation):
    recipe, corpus, dex = assets
    team_ids = [recipe["candidate_team_ids"][candidate], recipe["candidate_team_ids"][1 - candidate]]
    if orientation:
        team_ids.reverse()
    state = native.initialize_diagnostic(0, corpus, team_ids)
    reference = {r["semantic_team_id"]: r["sets"] for r in dex["reference"]}
    for side, team_id in enumerate(team_ids):
        for slot, (expected, source) in enumerate(zip(reference[team_id], corpus.team(team_id)["sets"])):
            actual = state["mons"][side * 6 + slot]
            assert actual["stats"] == [expected["stats"][k] for k in STATS] == [source["stats"][k] for k in STATS]
            assert actual["hp"] == expected["stats"]["hp"] == actual["max_hp"]
            assert actual["pp"] == actual["max_pp"] == [m["max_pp"] for m in expected["moves"]]
            assert actual["moves"] == [native.ids["moves"][m] for m in source["move_order"]]
            assert actual["points"] == [source["points"][k] for k in STATS]
            assert actual["ivs"] == [source["ivs"][k] for k in STATS]
    assert state["active"] == [-1] * 4 and state["brought"] == [-1] * 12
    assert state["mega_used"] == [0, 0]


def test_detached_snapshot_and_rejected_training_reset_preserve_both_sides(assets, native):
    recipe, corpus, _ = assets
    ids = recipe["candidate_team_ids"]
    before = native.initialize_diagnostic(0, corpus, ids)
    snap = native.snapshot_trusted(0)
    native.initialize_diagnostic(0, corpus, ids[::-1])
    native.restore_trusted(0, snap)
    assert native.state_trusted(0) == before
    gate = CapabilityGate(BUILD.parent / "capability-manifest.json", BUILD, corpus)
    with pytest.raises(ValueError, match="admission rejected"):
        native.reset_training(0, corpus, ids, gate)
    assert native.state_trusted(0) == before
    native.free_snapshot(snap)
    with pytest.raises(ValueError, match="owned"):
        native.restore_trusted(0, snap)


def test_requirement_gate_covers_selected_mega_and_conditional_core(assets):
    recipe, corpus, _ = assets
    gate = CapabilityGate(BUILD.parent / "capability-manifest.json", BUILD, corpus)
    result = gate.inspect_pool(recipe["candidate_team_ids"])
    assert not result["admitted"]
    assert set(result["blockers"]) == {"build_has_roster_initialization_only", "unimplemented_team_requirements", "opponent_pool_not_certified"}
    needed = set().union(*(r["missing_requirements"] for r in result["teams"]))
    assert {"species:garchompmegaz", "species:raichumegay", "moves:struggle", "core:pp-and-struggle",
            "core:mega-order-and-once-per-side", "core:reviewed-semantic-dependency-closure"} <= needed
    assert any(r.startswith("callback:") for r in needed)
    assert "moves:partingshot" in needed and "abilities:goodasgold" in needed


@pytest.mark.parametrize("ids", [[], ["missing"], ["same", "same"]])
def test_unknown_empty_or_repeated_opponent_pool_rejected(assets, ids):
    _, corpus, _ = assets
    gate = CapabilityGate(BUILD.parent / "capability-manifest.json", BUILD, corpus)
    with pytest.raises(ValueError):
        gate.require_pool(ids)


def test_bad_corpus_hash_rejected_before_projection(assets):
    recipe, _, dex = assets
    with pytest.raises(ValueError, match="hash"):
        TrainingCorpus(ROOT_DIR / recipe["corpus"], "0" * 64, "0" * 64)


def test_claimed_counts_cannot_admit_a_roster_only_build(assets, tmp_path):
    recipe, corpus, _ = assets
    cap = json.loads((BUILD.parent / "capability-manifest.json").read_text(encoding="utf-8"))
    ids = sorted(recipe["candidate_team_ids"])
    cap["implemented_requirements"] = sorted(set().union(*(set(cap["teams"][i]["requirements"]) for i in ids)))
    cap["approved_opponent_pools"][digest(ids)] = {"team_ids": ids, "checked_boundaries": 100000, "full_games": 1000,
        "mismatches": 0, "unexplained_exits": 0, "stochastic_checks_passed": True, "interaction_witnesses_passed": True,
        "canonical_and_actor_checks_passed": True, "complete_game_benchmark_passed": True}
    cap["manifest_sha256"] = digest({k: v for k, v in cap.items() if k != "manifest_sha256"})
    path = tmp_path / "claimed.json"; write_json(path, cap)
    result = CapabilityGate(path, BUILD, corpus).inspect_pool(ids)
    assert not result["admitted"] and "build_has_roster_initialization_only" in result["blockers"]


def test_capability_artifact_and_build_bindings_are_verified(assets, tmp_path):
    _, corpus, _ = assets
    cap = json.loads((BUILD.parent / "capability-manifest.json").read_text(encoding="utf-8"))
    cap["build_sha256"] = "0" * 64
    cap["manifest_sha256"] = digest({k: v for k, v in cap.items() if k != "manifest_sha256"})
    path = tmp_path / "changed.json"; write_json(path, cap)
    with pytest.raises(ValueError, match="binding"):
        CapabilityGate(path, BUILD, corpus)


@pytest.mark.parametrize("candidate", [0, 1])
def test_independent_general_actor_adapters_match_variable_natures_and_four_moves(assets, tmp_path, candidate):
    _, _, dex = assets
    views = dex["reference"][candidate]["preview_actor_views"]
    source, target = tmp_path / "input.json", tmp_path / "encoded.json"
    write_json(source, views)
    run = subprocess.run(["node", str(ROOT_DIR / "scripts/selfplay_general_observation.js"),
        str(BUILD.parent / "dex.json"), str(source), str(target)], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    expected = json.loads(target.read_text(encoding="utf-8"))
    for view, encoded in zip(views, expected):
        actual = project_actor(view, dex)
        assert actual.as_json() == encoded
        assert actual.observation["own_moves"].shape == (6, 4, 3)
        assert len(set(actual.observation["sheet"][:, 3])) > 1
        assert len(actual.preview_orders) == 360
        assert not actual.observation["own"].flags.writeable
        assert "aliases" not in json.loads(actual.observation["context"].tobytes())["public"]


def test_general_actor_rejects_diagnostic_truth(assets):
    _, _, dex = assets
    view = copy.deepcopy(dex["reference"][0]["preview_actor_views"][0])
    view["observation"]["diagnostic_truth"] = {"seed": "forbidden"}
    with pytest.raises(ValueError, match="detached"):
        project_actor(view, dex)


def test_general_actor_journal_after_illusion_matches_independent_adapter(assets, tmp_path):
    recipe, _, dex = assets
    fixture_path = (ROOT_DIR / recipe["reference_release"]).parent / "fixtures.json"
    program = """
      const fs=require('fs'), {ReferenceBattle,loadEngine}=require(process.argv[1]);
      const S=loadEngine(process.argv[2]), fixtures=JSON.parse(fs.readFileSync(process.argv[3],'utf8')).fixtures;
      const views=[];
      for(const f of fixtures.filter(f=>f.name.startsWith('illusion-identity-player-'))) {
        const s=f.after, e=new ReferenceBattle(S,{format_id:s.format_id,information_mode:s.mode,
          teams:s.rosters.map(t=>t.map(r=>r.set)),seed:[1,2,3,4]});
        e.restore(s); views.push(...e.views(),...f.views);
      }
      fs.writeFileSync(process.argv[4],JSON.stringify(views));
    """
    source, target = tmp_path / "views.json", tmp_path / "projected.json"
    run = subprocess.run(["node", "-e", program, str(ROOT_DIR / "scripts/selfplay_reference_env.js"),
        str(ROOT_DIR / recipe["engine_root"]), str(fixture_path), str(source)], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    views = json.loads(source.read_text(encoding="utf-8")); assert len(views) == 48
    run = subprocess.run(["node", str(ROOT_DIR / "scripts/selfplay_general_observation.js"),
        str(BUILD.parent / "dex.json"), str(source), str(target)], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    for raw, expected in zip(views, json.loads(target.read_text(encoding="utf-8"))):
        assert project_actor(raw, dex).as_json() == expected
