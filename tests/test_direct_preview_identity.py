"""Public preview evidence must remain build-bound, scoped, and replayable."""
import copy
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from src.cv_bridge.direct_preview_identity import POLICY, PreviewIdentityCache


def row(kind, **payload):
    return {"kind": "preview_identity_" + kind, "payload": {
        "capture_policy": POLICY, "generation": 1, **payload}}


def sample(**overrides):
    rows = [{"slot": slot, "name": "Goodra" if slot == 0 else f"Public {slot}",
             "personal_id": 706 if slot == 0 else slot, "form": 1 if slot == 0 else 0,
             "gender": 0} for slot in range(6)]
    return row("candidate", preview_active=True, settled=True, rows=rows, **overrides)


def reviewed():
    # Synthetic numbers prove transport, not the game's form-number mapping.
    review = {"schema_version": 1, "capture_policy": POLICY, "metadata_sha256": "test-build",
              "entries": [{"personal_id": 706, "form": 1, "gender": 0,
                           "base_species": "goodra", "species": "goodrahisui",
                           "visually_distinguishable": True, "evidence": "synthetic test only"}]}
    cache = PreviewIdentityCache(review)
    cache.consume({"kind": "metadata", "payload": {"sha256": "test-build"}})
    cache.consume(row("opened"))
    return cache


def test_reviewed_preview_survives_close_and_first_sendout_but_not_next_match():
    cache = reviewed()
    cache.consume(sample())
    assert cache.for_stage("preview") == {"goodra": "goodrahisui"}
    cache.consume(row("closed"))
    cache.consume(row("unavailable", reason="Preview UI destroyed after close"))
    cache.begin_battle()
    assert cache.for_stage("battle") == {"goodra": "goodrahisui"}
    cache.begin_battle()
    assert cache.for_stage("battle") == {}


@pytest.mark.parametrize("kind", ["opened", "unavailable"])
def test_new_or_invalid_preview_clears_prior_forms(kind):
    cache = reviewed()
    cache.consume(sample())
    cache.consume(row(kind))
    assert cache.forms == {}


@pytest.mark.parametrize("kind", ["integrity_failed", "sequence_gap", "overflow", "metadata", "detached"])
def test_transport_reset_discards_preview(kind):
    cache = reviewed()
    cache.consume(sample())
    cache.consume({"kind": kind})
    assert cache.forms == {}


def test_closed_preview_cannot_read_new_values_and_end_clears_cache():
    cache = reviewed()
    cache.consume(row("closed"))
    cache.consume(sample())
    assert cache.forms == {}
    cache.consume(row("opened"))
    cache.consume(sample())
    assert cache.for_stage("ended") == {}
    assert cache.for_stage("battle") == {}


def test_enemy_rows_need_no_nonexistent_name_label():
    cache = reviewed()
    event = sample()
    for item in event["payload"]["rows"]:
        del item["name"]
    cache.consume(event)
    assert cache.forms == {"goodra": "goodrahisui"}
    cache.consume({"kind": "preview_identity_layout", "payload": {"layout": []}})
    assert cache.forms == {"goodra": "goodrahisui"}


def test_installed_metadata_has_distinct_opponent_row_base():
    path = Path(__file__).parent / "fixtures/direct_reader/preview_row_metadata_v1.json"
    fixture = json.loads(path.read_text())
    types = fixture["types"]
    assert fixture["row_parent"] == "PKB.Battle.UserInterface.EnemyItemBase"
    fields = types[fixture["row_parent"]]["fields"]
    assert "_pokemonData" in fields
    assert not {"Name", "_manager", "<BattlePokemon>k__BackingField"} & set(fields)
    view = types[".ViewData"]["field_type_indexes"]
    assert view["PersonalId"] == view["FormNo"] == view["Gender"]


@pytest.mark.parametrize("mutation", ["unknown", "duplicate", "hidden", "wrong_slot", "bool", "unsettled", "inactive", "partial"])
def test_bad_or_ambiguous_rosters_cannot_resolve_forms(mutation):
    cache = reviewed()
    event = sample()
    payload = event["payload"]
    if mutation == "unknown": payload["rows"][0]["form"] = 99
    if mutation == "duplicate": payload["rows"][1]["personal_id"] = 706
    if mutation == "hidden": payload["rows"][0]["item"] = "secret"
    if mutation == "wrong_slot": payload["rows"][0]["slot"] = 1
    if mutation == "bool": payload["rows"][0]["personal_id"] = True
    if mutation == "unsettled": payload["settled"] = False
    if mutation == "inactive": payload["preview_active"] = False
    if mutation == "partial": payload["rows"].pop()
    cache.consume(event)
    assert cache.forms == {}


def test_no_guessed_mapping_or_cross_build_promotion():
    cache = PreviewIdentityCache()
    cache.consume(row("opened"))
    cache.consume(sample())
    assert cache.forms == {}
    cache = reviewed()
    cache.fingerprint = "another-build"
    cache.consume(sample())
    assert cache.forms == {}
    cache = reviewed()
    cache.review["entries"].append(copy.deepcopy(cache.review["entries"][0]))
    cache.consume(sample())
    assert cache.forms == {}


def test_preview_state_machine_executes_against_memory_read_spy(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node required for JavaScript reader test")
    script = Path(__file__).resolve().parents[1] / "src/cv_bridge/direct_preview_identity.js"
    test = tmp_path / "preview.js"
    fixture = json.loads((Path(__file__).parent / "fixtures/direct_reader/preview_row_metadata_v1.json").read_text())
    test.write_text(script.read_text() + "\nconst metadataFixture = " + json.dumps(fixture) + ";\n" + r'''
const assert = require("node:assert/strict");
let active = false, reads = [], emitted = [], race = false, badOwner = false, ownerReads = 0, layoutReady = false;
const io = {
  hub: () => "hub",
  assertType(object, type) {
    if (typeof object === "number") assert.equal(type, "PKB.Battle.UserInterface.SelectionEnemyItem");
  },
  bool: (object, type, name) => name === "<IsActiveController>k__BackingField" ? active : false,
  ref(object, type, name) {
    // Bound to real installed metadata, not a permissive fake where arbitrary
    // player-only fields appear to exist on opponent rows.
    if (typeof object === "number") {
      assert.equal(type, metadataFixture.row_parent);
      assert(metadataFixture.types[type].fields.includes(name), "Nonexistent opponent field: " + name);
    }
    reads.push(name);
    if (name === "<BattleSelectionManager>k__BackingField") return "manager";
    if (name === "_selectionEnemy") {
      ownerReads++;
      if (badOwner && ownerReads > 1) return "changed-owner";
    }
    return name;
  },
  label(object, type, name) {
    assert.equal(name, "_helpMessageText", "Opponent preview rows have no Name label");
    return "Select 3 Pokémon to send into battle.";
  },
  items: () => [0, 1, 2, 3, 4, 5],
  inline(object, type, name) { reads.push(name); if (!layoutReady) throw new Error("Uninitialized preview layout"); return "view"; },
  int(object, type, name) { reads.push(name); if (race) active = false; return name === "PersonalId" ? 706 : 0; },
  emit: (kind, payload) => emitted.push({kind, payload}),
};
const poll = createPreviewIdentityReader(io);
poll();
assert(!reads.includes("_pokemonData"));
active = true; poll();
assert.equal(emitted.at(-1).kind, "preview_identity_unavailable");
layoutReady = true; poll(); poll();
assert.equal(emitted.filter(e => e.kind === "preview_identity_opened").length, 1);
assert.equal(emitted.filter(e => e.kind === "preview_identity_candidate").length, 1);
poll(); // settled roster emits once, never every poll
assert.equal(emitted.filter(e => e.kind === "preview_identity_candidate").length, 1);
assert.deepEqual(Object.keys(emitted.find(e => e.kind === "preview_identity_candidate").payload.rows[0]).sort(),
 ["slot", "personal_id", "form", "gender"].sort());
active = false; reads = []; poll();
assert.equal(emitted.at(-1).kind, "preview_identity_closed");
assert(!reads.includes("UIViewData"));
active = true; race = true; poll();
assert.equal(emitted.at(-1).kind, "preview_identity_unavailable");
assert.equal(emitted.filter(e => e.kind === "preview_identity_candidate").length, 1);
race = false; active = true; badOwner = true; ownerReads = 0; reads = []; poll();
assert(!reads.includes("_pokemonData"));
badOwner = false; poll(); poll();
assert.equal(emitted.filter(e => e.kind === "preview_identity_candidate").length, 2);
assert(emitted.at(-1).payload.generation > 1);
''', encoding="utf-8")
    subprocess.run([node, str(test)], check=True, capture_output=True, text=True)


def test_reader_source_feature_is_explicit_and_existing_graph_policy_stays_opaque():
    from src.cv_bridge.direct_reader import build_source
    from src.cv_bridge.direct_ui_policy import CAPTURE_FIELDS
    root = Path(__file__).resolve().parents[1]
    # Metadata is an optional local capture asset in CI.
    if not (root / "vendor/direct_reader/global-metadata.dat").exists():
        pytest.skip("Installed metadata not available")
    ordinary = build_source("memory-battle", Path("unused"), 100)
    preview = build_source("memory-battle", Path("unused"), 100, preview_identities=True)
    assert '"previewIdentities": false' in ordinary
    assert "function createPreviewIdentityReader" not in ordinary
    assert '"previewIdentities": true' in preview
    assert "function createPreviewIdentityReader" in preview
    assert "UIViewData" not in CAPTURE_FIELDS[".PokemonData"]
    assert "not_proven_player_owned" in preview


def test_reviewed_preview_flows_through_live_and_replay_helper_packets():
    from src.cv_bridge.direct_policy_source import DirectPolicySource
    for mode in ("live", "replay"):
        source = DirectPolicySource(clock_mode=mode)
        source._preview_identity = reviewed()
        events = [row("opened"), sample()]
        for sequence, event in enumerate(events, 1):
            event.update(sequence=sequence, host_monotonic_ns=sequence * 1_000_000)
            result = source.consume_row(event)
            packet = source.helper_packet(result)
        assert packet["match_stage"] == "preview"
        assert packet["preview_forms"] == {"goodra": "goodrahisui"}
        assert packet["preview_forms_source"] == "native_preview_reviewed"


def test_summary_reports_blocked_capture(tmp_path):
    import runpy
    root = Path(__file__).resolve().parents[1]
    summarize = runpy.run_path(str(root / "scripts/summarize_preview_identity.py"))["summarize"]
    (tmp_path / "events.jsonl").write_text(json.dumps(row("unavailable", reason="layout mismatch")) + "\n")
    report = summarize(tmp_path)
    assert report["promotion"] is False
    assert report["unavailable_reasons"] == ["layout mismatch"]


def test_summary_reads_archived_capture_and_flags_unreviewed_form(tmp_path):
    import lzma
    import runpy

    root = Path(__file__).resolve().parents[1]
    summarize = runpy.run_path(str(root / "scripts/summarize_preview_identity.py"))["summarize"]
    review = json.loads((root / "src/cv_bridge/resources/preview_identity_review_v1.json").read_text())
    rows = [
        {"kind": "metadata", "payload": {"sha256": review["metadata_sha256"]}},
        {"kind": "preview_identity_candidate", "sequence": 2,
         "payload": {"generation": 1, "rows": [
             {"slot": 0, "personal_id": 26, "form": 0, "gender": 0},
             {"slot": 1, "personal_id": 26, "form": 1, "gender": 0},
         ]}},
    ]
    (tmp_path / "events.jsonl.xz").write_bytes(lzma.compress(
        "".join(json.dumps(item) + "\n" for item in rows).encode("utf-8")
    ))
    report = summarize(tmp_path)
    assert report["review_build_matches"] is True
    assert [item["reviewed_for_build"] for item in report["candidate_tuples"]] == [True, False]
    assert report["promotion"] is False


def test_recorded_preview_roster_matches_review_and_survives_preview_teardown():
    fixture = json.loads((Path(__file__).parent / "fixtures/direct_reader/preview_session_20260929_174436_v1.json").read_text())
    cache = PreviewIdentityCache()
    expected = dict(zip(fixture["expected_species"], fixture["expected_species"]))
    saw_candidate = False
    for event in fixture["events"]:
        cache.consume(event)
        if event["kind"] == "preview_identity_candidate":
            saw_candidate = True
            assert cache.for_stage("preview") == expected
        if saw_candidate and event["kind"] in {"preview_identity_closed", "preview_identity_unavailable"}:
            assert cache.for_stage("battle") == expected
    assert saw_candidate
    # In particular: base Raichu is now distinguished from unreviewed Alola.
    assert cache.forms["raichu"] == "raichu"
    cache.begin_battle()
    assert cache.forms == {}


def test_recorded_multi_form_roster_resolves_only_exact_reviewed_tuples():
    fixture = json.loads((Path(__file__).parent / "fixtures/direct_reader/preview_session_20260930_223718_v1.json").read_text())
    cache = PreviewIdentityCache()
    for event in fixture["events"]:
        cache.consume(event)
        if event["kind"] == "preview_identity_candidate":
            assert cache.for_stage("preview") == fixture["expected_forms"]
            assert cache.roster == ["indeedee", "raichu", "rotomheat", "goodrahisui", "basculegion", "ninetalesalola"]
    assert cache.for_stage("battle") == fixture["expected_forms"]
    changed = copy.deepcopy(fixture["events"])
    changed[2]["payload"]["rows"][3]["gender"] = 0
    unknown = PreviewIdentityCache()
    for event in changed:
        unknown.consume(event)
    assert "goodra" not in unknown.for_stage("battle")
    assert len(unknown.for_stage("battle")) == 5


def test_user_reviewed_female_indeedee_survives_preview_close():
    fixture = json.loads((Path(__file__).parent / "fixtures/direct_reader/preview_session_20261001_102701_v1.json").read_text())
    cache = PreviewIdentityCache()
    for event in fixture["events"]:
        cache.consume(event)
        if event["kind"] == "preview_identity_candidate":
            assert cache.for_stage("preview") == fixture["expected_forms"]
    assert cache.for_stage("battle") == {"indeedee": "indeedeef"}
    cache.consume({"kind": "sequence_gap", "payload": {}})
    assert cache.for_stage("battle") == {}


def test_recorded_base_forms_do_not_authorize_unknown_regional_or_gender_tuples():
    fixture = json.loads((Path(__file__).parent / "fixtures/direct_reader/preview_session_20260929_174436_v1.json").read_text())
    for key in ("form", "gender"):
        cache = PreviewIdentityCache()
        for original in fixture["events"]:
            event = copy.deepcopy(original)
            if event["kind"] == "preview_identity_candidate":
                event["payload"]["rows"][-1][key] = 1
            cache.consume(event)
        assert "raichu" not in cache.forms
        assert len(cache.forms) == 5
