import copy

import pytest

from src.doubles.selfplay.corpus import load_corpus_manifest
from src.doubles.selfplay.provenance import digest,file_hash,write_json
from src.doubles.selfplay.seals import append_generation,empty_registry,registry_envelope
from test_corpus import make_manifest


def v2_manifest(tmp_path):
    path,data=make_manifest(tmp_path)
    for t in data["teams"]:
        t["sources"][0]["spread_provenance"]=[{"status":"known","points":s["points"],"nature":s["nature"],
            "source_identity":{"target_species":s["species"]}} for s in t["sets"]]
    registry=append_generation(empty_registry(),data["teams"],{"kind":"test"})
    rp=tmp_path/"seals.json";write_json(rp,registry)
    data.update(schema_version=2,seal_registry={"path":str(rp),"sha256":file_hash(rp),"registry_sha256":registry["registry_sha256"]})
    write_json(path,data)
    return path,data,registry


def test_v2_reader_keeps_v1_readable_and_requires_persistent_seal(tmp_path):
    path,data,_=v2_manifest(tmp_path)
    assert load_corpus_manifest(path,expected_sha256=file_hash(path),engine_tree_sha256="engine")["schema_version"]==2
    data["schema_version"]=1;data.pop("seal_registry");write_json(path,data)
    assert load_corpus_manifest(path,expected_sha256=file_hash(path),engine_tree_sha256="engine")["schema_version"]==1


@pytest.mark.parametrize("mutation",["registry_bytes","unbound_team","wrong_split","wrong_spread","fake_imputation","sealed_donor"])
def test_v2_reader_rejects_broken_seals_and_assumption_provenance(tmp_path,mutation):
    path,data,registry=v2_manifest(tmp_path);rp=tmp_path/"seals.json"
    if mutation=="registry_bytes": rp.write_bytes(b"corrupt")
    if mutation in ("unbound_team","wrong_split"):
        payload=copy.deepcopy({k:v for k,v in registry.items() if k!="registry_sha256"})
        if mutation=="unbound_team": payload["assignments"][0]["semantic_team_id"]="unbound"
        else: payload["assignments"][0]["split"]="final"
        registry=registry_envelope(payload);write_json(rp,registry)
        data["seal_registry"].update(sha256=file_hash(rp),registry_sha256=registry["registry_sha256"])
    evidence=data["teams"][0]["sources"][0]["spread_provenance"][0]
    if mutation=="wrong_spread": evidence["points"]={"hp":0}
    if mutation=="fake_imputation": evidence.update(status="imputed",imputation={})
    if mutation=="sealed_donor":
        donors=[{"split":"final"}];dp=tmp_path/"donors.json";write_json(dp,donors)
        data.update(donor_pool={"path":str(dp),"sha256":file_hash(dp)},imputation={"donor_pool_sha256":digest(donors)})
    write_json(path,data)
    with pytest.raises(ValueError): load_corpus_manifest(path,expected_sha256=file_hash(path),engine_tree_sha256="engine")
