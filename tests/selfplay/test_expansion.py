import json,re,subprocess
from collections import Counter

import pytest

from config.regulation import REGULATION
from config.settings import ROOT_DIR,SHOWDOWN_DIR,TEAM_PATH
from src.doubles.selfplay.provenance import digest
from src.doubles.selfplay.sampling import sample_training_batch,event_groups,sampling_event_groups
from src.doubles.selfplay.sources import limitless_paste,metavgc_records,table_rows


def node_case(case, *, mutation=None):
    paste=TEAM_PATH.read_text(encoding="utf-8")
    if mutation=="missing": paste=re.sub(r"^EVs:.*\n","",paste,count=1,flags=re.M)
    if mutation=="missing_nature": paste=re.sub(r"^\w+ Nature\n","",paste,count=1,flags=re.M)
    if mutation=="zero": paste=re.sub(r"^EVs:.*$","EVs: 0 HP",paste,count=1,flags=re.M)
    if mutation=="conventional": paste=re.sub(r"^EVs:.*$","EVs: 252 Atk / 252 Spe",paste,count=1,flags=re.M)
    if mutation=="incomplete": paste=re.sub(r"^Ability:.*\n","",paste,count=1,flags=re.M)
    if mutation=="male_form": paste=paste.replace("Basculegion (M) @","Basculegion [Male] @")
    if mutation in ("mega_base_ability","mega_ambiguous"):
        paste=paste.replace("Charizard @","Charizard-Mega-Y @")
        if mutation=="mega_ambiguous": paste=paste.replace("Ability: Blaze","Ability: Drought")
    if mutation=="accented_nature": paste=paste.replace("Jolly Nature","Naïve Nature")
    c={"candidate_id":"fixture","original_paste":paste,"paste":paste,"stat_system":"champions_points","sources":[]}
    recipe=json.loads((ROOT_DIR/"config/selfplay/p1b.json").read_text())["imputation"]
    recipe["donor_pool_sha256"]=digest([])
    script='''const fs=require("fs"),v=require(process.argv[1]),p=require(process.argv[2]),S=require(process.argv[3]);
const x=JSON.parse(fs.readFileSync(0,"utf8")),d=S.Dex.forFormat(x.format),a=v.prepare(x.c,S,x.format);
if(x.case==="prepare"||!a.passed){process.stdout.write(JSON.stringify(a));process.exit(0)}
const sets=S.Teams.unpack(a.packed_composition),o=a.observed_members[0],s=sets[0];let donors=[];
if(x.case==="partial"){o.allocation_kind="partial";o.points={hp:0,spe:16}}
if(x.case==="impossible"){o.allocation_kind="partial";o.points={hp:32,atk:32,def:32}}
if(x.case==="donor"||x.case==="sealed_donor"){
o.allocation_kind="missing";o.points=null;donors=[{species:o.species,ability:o.ability,item:o.item,moves:o.moves,nature:o.nature,
points:{hp:30,atk:0,def:2,spa:0,spd:2,spe:32},role:p.role(s,d,sets.some(s=>s.moves.map(x=>x.toLowerCase().replace(/[^a-z]/g,"")).includes("trickroom"))),
semantic_set_id:"frozen-donor",split:x.case==="sealed_donor"?"final":"train"}];}
x.recipe.donor_pool_sha256=p.hash(donors);
if(x.case==="wrong_hash")x.recipe.donor_pool_sha256="bad";
if(["partial","impossible","donor","sealed_donor","wrong_hash"].includes(x.case)){
try{process.stdout.write(JSON.stringify(p.inferSpread(o,s,donors,x.recipe,d,66)))}catch(e){process.stdout.write(JSON.stringify({error:e.message}))}
}else{process.stdout.write(JSON.stringify(v.finish(x.c,a,donors,x.recipe,S,x.format)))}'''
    r=subprocess.run(["node","-e",script,str(ROOT_DIR/"scripts/selfplay_expand_validator.js"),str(ROOT_DIR/"scripts/selfplay_spreads.js"),str(SHOWDOWN_DIR/"dist/sim")],
        input=json.dumps({"c":c,"format":REGULATION.doubles_format,"case":case,"recipe":recipe}),capture_output=True,text=True,timeout=30)
    assert r.returncode==0,r.stderr
    return json.loads(r.stdout)


@pytest.mark.parametrize("mutation",["missing","missing_nature"])
def test_missing_allocations_and_natures_are_explicit_assumptions(mutation):
    result=node_case("finish",mutation=mutation)
    assert result["passed"],result.get("problems")
    p=result["spread_provenance"][0]
    assert p["status"]=="imputed" and p["imputation"]["method"]=="role_template"
    assert sum(p["points"].values())<=66
    if mutation=="missing":
        assert p["imputation"]["assumed_nature"] is None
        assert p["nature"]==result["observed_members"][0]["nature"]
    else:
        assert p["imputation"]["assumed_nature"]==p["nature"]


def test_explicit_zero_is_known_and_never_imputed():
    result=node_case("finish",mutation="zero")
    assert result["passed"],result.get("problems")
    assert result["spread_provenance"][0]["status"]=="known"
    assert sum(result["sets"][0]["points"].values())==0


def test_partial_constraints_freeze_zero_and_observed_coordinates():
    result=node_case("partial")
    assert result["points"]["hp"]==0 and result["points"]["spe"]==16
    assert sum(result["points"].values())==66
    assert max(result["points"].values())<=32
    assert "error" in node_case("impossible")


def test_donors_are_deterministic_frozen_training_only_and_hashed():
    a=node_case("donor");b=node_case("donor")
    assert a==b
    assert a["imputation"]["donor_semantic_set_id"]=="frozen-donor"
    assert "Sealed donor" in node_case("sealed_donor")["error"]
    assert "hash mismatch" in node_case("wrong_hash")["error"]


@pytest.mark.parametrize("mutation",["conventional","incomplete"])
def test_composition_is_not_filled_and_conventional_evs_are_not_clipped(mutation):
    assert not node_case("prepare",mutation=mutation)["passed"]


@pytest.mark.parametrize("mutation",["male_form","mega_base_ability","accented_nature"])
def test_explicit_source_spellings_and_mega_forms_preserve_known_fields(mutation):
    result=node_case("finish",mutation=mutation)
    assert result["passed"],result.get("problems")
    assert all(p["status"]=="known" for p in result["spread_provenance"])
    assert result["normalizations"]


def test_ambiguous_pre_mega_ability_is_quarantined_not_assumed():
    result=node_case("prepare",mutation="mega_ambiguous")
    assert not result["passed"]
    assert "ambiguous" in result["problems"][0]


def test_sampler_weights_families_then_bases_then_variants():
    def t(name,family,base,event):
        return {"semantic_team_id":name,"family_id":family,"base_team_id":base,"split":"train","sources":[{"source":{"event":event}}]}
    teams=[t("a","a","a","event-a")]+[t(str(i),"b","b","event-b") for i in range(3)]
    batch=sample_training_batch(teams,size=4000,seed=1701,max_event_fraction=1)
    counts=Counter(t["family_id"] for t in batch)
    assert 1850<counts["a"]<2150
    assert batch==sample_training_batch(teams,size=4000,seed=1701,max_event_fraction=1)
    events=[t(str(i),str(i),str(i),f"event-{i}") for i in range(4)]
    batch=sample_training_batch(events,size=16,seed=1,max_event_fraction=.25)
    assert set(Counter(event_groups(t)[0] for t in batch).values())=={4}
    with pytest.raises(ValueError,match="infeasible"): sample_training_batch(teams,size=16,seed=1,max_event_fraction=.25)
    teams[0]["split"]="final"
    with pytest.raises(ValueError,match="sealed"): sample_training_batch(teams,size=1,seed=1)


def test_public_extractors_preserve_literal_unknowns_and_hydration_records():
    literal="Pikachu @ Light Ball\nAbility: Static\n- Thunderbolt"
    assert limitless_paste('<script>const teamlist = `'+literal+'`</script>')==literal
    with pytest.raises(ValueError): limitless_paste("private sheet unavailable")
    payload='0:{"initialTeams":[{"_doc":{"pokemon":[],"pokepaste":"public"}}]}'
    text='<script>self.__next_f.push([1,'+json.dumps(payload)+'])</script>'
    assert metavgc_records(text)==[{"pokemon":[],"pokepaste":"public"}]
    assert table_rows('<tr><td><a href="/event">A &amp; B</a></td></tr>')[0][0]["text"]=="A & B"
    assert table_rows('<tr data-date="2026-10-10T20:30:00.000Z"><td></td></tr>')[0][0]["row_date"]=="2026-10-10T20:30:00.000Z"


def test_event_cap_covers_every_published_copy_not_only_first_source():
    rows=[]
    for i in range(8):
        sources=[{"source":{"event":f"event-{i}"}}]
        if i<4: sources.append({"source":{"event":"shared-event"}})
        sources.append({"source":{"collection":"vgcpastes-sheet"}})
        rows.append({"semantic_team_id":str(i),"family_id":str(i),"base_team_id":str(i),"split":"train","sources":sources})
    batch=sample_training_batch(rows,size=8,seed=1701,max_event_fraction=.25)
    counts=Counter(g for t in batch for g in sampling_event_groups(t))
    assert max(counts.values())<=2
    assert not any(g.startswith("source:") for g in counts)


def test_mechanics_inventory_follows_champions_mega_transition_maps():
    result=node_case("finish")
    assert result["passed"]
    script='''const fs=require("fs"),v=require(process.argv[1]),S=require(process.argv[2]);
const x=JSON.parse(fs.readFileSync(0,"utf8"));process.stdout.write(JSON.stringify(v.mechanicsInventory([x.result],S,x.format)));'''
    r=subprocess.run(["node","-e",script,str(ROOT_DIR/"scripts/selfplay_corpus_validator.js"),str(SHOWDOWN_DIR/"dist/sim")],
        input=json.dumps({"result":result,"format":REGULATION.doubles_format}),capture_output=True,text=True,timeout=30)
    assert r.returncode==0,r.stderr
    inventory=json.loads(r.stdout)
    assert "charizardmegay" in inventory["corpus_transitive"]["species"]
    assert "drought" in inventory["corpus_transitive"]["abilities"]
    assert "objectobject" not in inventory["corpus_and_witness_transitive"]["species"]
