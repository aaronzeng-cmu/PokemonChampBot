"""Real current-format legality/stat/provenance tests without poke-env imports."""
import json
import re
import shutil
import subprocess

import pytest

from config.regulation import REGULATION
from config.settings import ROOT_DIR, SHOWDOWN_DIR, TEAM_PATH


def validate(candidate):
    if not shutil.which("node") or not (SHOWDOWN_DIR / "dist/sim/index.js").exists():
        pytest.skip("Node and built local Showdown required")
    source = ('const fs=require("fs");const v=require(process.argv[1]);const S=require(process.argv[2]);'
              'const x=JSON.parse(fs.readFileSync(0,"utf8"));process.stdout.write(JSON.stringify(v.validateCandidate(x.c,S,x.format)));')
    run = subprocess.run(["node","-e",source,str(ROOT_DIR/"scripts/selfplay_corpus_validator.js"),str(SHOWDOWN_DIR/"dist/sim")],
        input=json.dumps({"c":candidate,"format":REGULATION.doubles_format}),capture_output=True,text=True,timeout=30)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def candidate(paste=None):
    text = paste if paste is not None else TEAM_PATH.read_text(encoding="utf-8")
    return {"candidate_id":"test", "paste":text, "original_paste":text,
            "original_source_kind":"local_test_fixture", "stat_system":"champions_points"}


def test_actual_engine_stats_and_semantic_unit_labels():
    row = validate(candidate())
    assert row["passed"], row["problems"]
    assert len(row["sets"]) == 6
    assert all(s["stats"] == s["independently_calculated_stats"] for s in row["sets"])
    assert all(s["stat_system"] == "champions_points" for s in row["sets"])
    assert all(p["status"] == "known" and p["imputation"] is None for p in row["spread_provenance"])


@pytest.mark.parametrize("mutation", ["missing_spread", "missing_nature", "conventional_evs", "negative", "fractional", "duplicate", "over_budget", "nonmax_iv"])
def test_unknown_invalid_or_mislabeled_stats_never_get_defaults(mutation):
    c = candidate()
    if mutation == "missing_spread": c["paste"] = re.sub(r"^EVs:.*\n", "",c["paste"],count=1,flags=re.M)
    if mutation == "missing_nature": c["paste"] = re.sub(r"^\w+ Nature\n", "",c["paste"],count=1,flags=re.M)
    if mutation == "conventional_evs": c["stat_system"] = "conventional_evs"
    if mutation in ("negative", "fractional", "duplicate", "over_budget"):
        tokens = {"negative":"-1 HP", "fractional":"0.5 HP", "duplicate":"1 HP / 1 HP", "over_budget":"32 HP / 32 Atk / 32 Def"}
        c["paste"] = re.sub(r"^EVs:.*$", "EVs: "+tokens[mutation],c["paste"],count=1,flags=re.M)
    if mutation == "nonmax_iv": c["paste"] = c["paste"].replace("Ability:","IVs: 0 Atk\nAbility:",1)
    row=validate(c)
    assert not row["passed"]
    assert row["problems"]


def test_explicit_zero_points_are_known_and_not_missing():
    c=candidate()
    c["paste"] = re.sub(r"^EVs:.*$", "EVs: 0 HP",c["paste"],count=1,flags=re.M)
    c["original_paste"] = c["paste"]
    row=validate(c)
    assert row["passed"],row["problems"]
    assert sum(row["sets"][0]["points"].values()) == 0
    assert row["spread_provenance"][0]["status"] == "known"


def test_missing_original_spread_requires_an_exact_archived_source():
    c=candidate(); normal=validate(c)
    c["original_paste"] = re.sub(r"^EVs:.*\n", "", c["original_paste"],flags=re.M)
    assert not validate(c)["passed"]
    c["secondary_records"]=[{"id":"archived-source", "pokemon":[
        {"species":s["species"],"item":s["item"],"evs":s["points"],"nature":s["nature"]} for s in normal["sets"]]}]
    row=validate(c)
    assert row["passed"],row["problems"]
    assert all(p["source"] == "archived_structured_source" and p["secondary_source_id"] == "archived-source" for p in row["spread_provenance"])
    for m in c["secondary_records"][0]["pokemon"]: m["species"] = "WrongSpecies"
    assert not validate(c)["passed"]


def test_move_order_deduplicates_semantically_but_preserves_runtime_order():
    c=candidate(); before=validate(c)
    blocks=c["paste"].strip().split("\n\n")
    lines=blocks[0].splitlines(); moves=[l for l in lines if l.startswith("- ")]
    blocks[0]="\n".join([l for l in lines if not l.startswith("- ")]+list(reversed(moves)))
    c["paste"]="\n\n".join(blocks)
    after=validate(c)
    assert after["passed"],after["problems"]
    assert before["semantic_team_id"] == after["semantic_team_id"]
    assert before["sets"][0]["move_order"] != after["sets"][0]["move_order"]


@pytest.mark.parametrize("case", ["regional_missing", "regional_recorded", "regional_conflict", "mega_map", "mega_wrong_item", "alias_missing", "alias_recorded"])
def test_source_form_identity_requires_exact_declared_or_engine_evidence(case):
    source = ('const v=require(process.argv[1]);const S=require(process.argv[2]);'
              'const d=S.Dex.forFormat(process.argv[3]);'
              'const cases={regional_missing:[{name:"Samurott [Hisuian Form]",slug:"samurott"},{species:"Samurott-Hisui"},[],{}],'
              'regional_recorded:[{name:"Samurott [Hisuian Form]",slug:"samurott"},{species:"Samurott-Hisui"},'
              '[{field:"species",pokepaste_value:"Samurott [Hisuian Form]",metavgc_value:"Samurott-Hisui"}],{}],'
              'regional_conflict:[{name:"Samurott [Hisuian Form]"},{species:"Samurott-Hisui"},'
              '[{field:"species",pokepaste_value:"Samurott [Hisuian Form]",metavgc_value:"Samurott-Hisui"},'
              '{field:"species",pokepaste_value:"Samurott [Hisuian Form]",metavgc_value:"Samurott"}],{}],'
              'mega_map:[{name:"Aerodactyl Mega",item:"Aerodactylite"},{species:"Aerodactyl"},[],{}],'
              'mega_wrong_item:[{name:"Aerodactyl Mega",item:"Venusaurite"},{species:"Aerodactyl"},[],{}],'
              'alias_missing:[{name:"Sinistcha [Unremarkable Form]",slug:"sinistcha"},{species:"Sinistcha"},[],{}],'
              'alias_recorded:[{name:"Sinistcha [Unremarkable Form]"},{species:"Sinistcha"},[],{"Sinistcha [Unremarkable Form]":"Sinistcha"}]};'
              'const [m,s,n,a]=cases[process.argv[4]];process.stdout.write(JSON.stringify(v.sourceSpeciesEvidence(m,s,d,n,a)));')
    run = subprocess.run(["node", "-e", source, str(ROOT_DIR/"scripts/selfplay_corpus_validator.js"),
                          str(SHOWDOWN_DIR/"dist/sim"), REGULATION.doubles_format, case],
                         capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    evidence = json.loads(run.stdout)
    if case.endswith(("missing", "conflict", "wrong_item")):
        assert evidence is None
    else:
        assert evidence["conversion"] in ("archived_species_normalization", "engine_item_mega_transition", "explicit_project_alias")


def test_lossy_original_spread_parsing_cannot_claim_exact_source_evidence():
    c = candidate()
    c["original_paste"] = re.sub(r"^(EVs:.*)$", r"\1 / 0 SpD / 0 SpD", c["original_paste"], count=1, flags=re.M)
    assert not validate(c)["passed"]
