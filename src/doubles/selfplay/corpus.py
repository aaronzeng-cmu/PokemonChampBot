"""Strict source provenance and family sealing for offline self-play corpora."""
from __future__ import annotations

import copy
import itertools
import json
import re
import ssl
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from .provenance import digest, engine_inventory, file_hash, write_json

SPLITS = ("train", "development", "final")
LEGACY = {"train": "train", "validation": "development", "holdout": "final"}


def discover_candidates(root: Path, config: dict) -> tuple[list[dict], dict]:
    structured_path = root / config["structured_source"]
    structured = json.loads(structured_path.read_text(encoding="utf-8"))
    lookup = {t["id"]: t for t in structured}
    candidates, inputs = {}, []
    for spec in config["sources"]:
        path = root / spec["manifest"]
        data = json.loads(path.read_text(encoding="utf-8"))
        inputs.append({"path": str(path), "sha256": file_hash(path)})
        rules_label = None
        if spec.get("rules_label_file"):
            label_path = root / spec["rules_label_file"]
            rules_label = label_path.read_text(encoding="utf-8").splitlines()[0]
            inputs.append({"path": str(label_path), "sha256": file_hash(label_path)})
        for row in data["teams"]:
            team_path = (path.parent / row["file"]).resolve()
            if not team_path.is_relative_to(path.parent.resolve()):
                raise ValueError("Source team escapes its manifest directory")
            actual = file_hash(team_path)
            if row.get("sha256") and row["sha256"] != actual:
                raise ValueError(f"Source manifest hash mismatch: {team_path}")
            if spec["kind"] == "legacy":
                source = row["source"]
                public_url = source["pokepaste"]
                secondary = lookup.get(source.get("metavgc_team_id"))
                evidence = {"parent_manifest": str(path), "parent_manifest_sha256": file_hash(path),
                            "parent_team_id": row["team_id"], "parent_family_id": row["family_id"],
                            "parent_split": row["split"], "source": source,
                            "original_rules": (secondary or {}).get("regulation") or row.get("verification", {}).get("format"),
                            "source_retrieved_at": source.get("retrieved_at"),
                            "structured_record": secondary}
            else:
                public_url = f"https://pokepast.es/{row['paste_id']}"
                evidence = {"parent_manifest": str(path), "parent_manifest_sha256": file_hash(path),
                            "parent_team_id": row["team_id"], "parent_family_id": None,
                            "parent_split": None, "source": row, "original_rules": rules_label,
                            "source_retrieved_at": None, "structured_record": None}
            if not re.fullmatch(r"https://pokepast\.es/[a-f0-9]{16}", public_url):
                raise ValueError(f"Unexpected public source URL: {public_url}")
            key = (public_url, actual)
            if key not in candidates:
                candidates[key] = {"candidate_id": digest(key), "paste": team_path.read_text(encoding="utf-8"),
                                   "local_source_path": str(team_path), "local_sha256": actual,
                                   "public_url": public_url, "stat_system": spec["stat_system"], "provenance": []}
            if candidates[key]["stat_system"] != spec["stat_system"]:
                raise ValueError("Conflicting source stat systems")
            candidates[key]["provenance"].append(evidence)
    inputs.extend({"path": str(root / config[k]), "sha256": file_hash(root / config[k])}
                  for k in ("structured_source", "prior_rejections"))
    mapped = {p["source"].get("metavgc_team_id") for c in candidates.values() for p in c["provenance"]}
    duplicates = {d["metavgc_team_id"] for c in candidates.values() for p in c["provenance"]
                  for d in p["source"].get("duplicate_source_records", [])}
    excluded = [t for t in structured if t["id"] not in mapped | duplicates]
    return sorted(candidates.values(), key=lambda c: c["candidate_id"]), {
        "inputs": inputs, "structured_record_count": len(structured),
        "mapped_structured_records": len(mapped - {None}), "duplicate_source_records": len(duplicates),
        "unadmitted_structured_records": excluded,
        "prior_rejections": json.loads((root / config["prior_rejections"]).read_text(encoding="utf-8"))}


def fetch_originals(candidates: list[dict], cache: Path, limits: dict, *, allow_fetch: bool) -> list[dict]:
    """Fetch only declared public paste IDs; keep exact bytes and retrieval receipts."""
    urls = sorted({c["public_url"] for c in candidates})
    if any(not re.fullmatch(r"https://pokepast\.es/[a-f0-9]{16}", url) for url in urls):
        raise ValueError("Unexpected public source URL")
    if len(urls) > limits["max_downloads"]:
        raise ValueError("Original-paste request budget exceeded")
    cache.mkdir(parents=True, exist_ok=True)
    import certifi
    context = ssl.create_default_context(cafile=certifi.where())

    def one(url):
        paste_id = url.rsplit("/", 1)[1]
        target, receipt_path = cache / f"{paste_id}.txt", cache / f"{paste_id}.json"
        if target.exists() and receipt_path.exists():
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if receipt["url"] != url + "/raw" or file_hash(target) != receipt["sha256"]:
                raise ValueError(f"Original-paste cache corrupted: {target}")
            return {**receipt, "path": str(target.resolve())}
        if not allow_fetch:
            return {"url": url + "/raw", "status": "missing_original", "path": None}
        try:
            request = urllib.request.Request(url + "/raw", headers={"User-Agent": "PokemonChampBot/1.0 reproducible-offline-corpus"})
            with urllib.request.urlopen(request, context=context, timeout=limits["download_timeout_seconds"]) as response:
                body = response.read(limits["max_paste_bytes"] + 1)
                if len(body) > limits["max_paste_bytes"]:
                    raise ValueError("Original paste exceeds byte limit")
            body.decode("utf-8")
            target.write_bytes(body)
            receipt = {"url": url + "/raw", "status": "retrieved", "sha256": file_hash(target),
                       "bytes": len(body), "retrieved_at": datetime.now(timezone.utc).isoformat()}
            write_json(receipt_path, receipt)
            return {**receipt, "path": str(target.resolve())}
        except (OSError, ValueError) as exc:
            return {"url": url + "/raw", "status": "retrieval_failed", "path": None, "error": str(exc)}

    results = []
    with ThreadPoolExecutor(max_workers=limits["download_workers"]) as pool:
        for future in as_completed([pool.submit(one, url) for url in urls]):
            results.append(future.result())
            if len(results) % 40 == 0 or len(results) == len(urls):
                print(f"Original pastes: {len(results)}/{len(urls)}", flush=True)
    return sorted(results, key=lambda r: r["url"])


def group_and_split(teams: list[dict], *, seed: int, fractions: dict) -> tuple[list[dict], dict]:
    """Conservative connected components; inherited sealed labels only move outward."""
    parents = list(range(len(teams)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(a, b):
        parents[find(a)] = find(b)

    seen = {}
    for i, team in enumerate(teams):
        keys = [("roster", tuple(sorted(s["species"] for s in team["sets"])))]
        cores = sorted(s["core_id"] for s in team["sets"])
        keys += [("five_core", combo) for combo in itertools.combinations(cores, 5)]
        keys += [("source", p["source_url"]) for p in team["sources"]]
        keys += [("lineage", p["lineage_id"]) for p in team["sources"] if p.get("lineage_id")]
        keys += [("parent_family", p["parent_family_id"]) for p in team["sources"] if p.get("parent_family_id")]
        for key in keys:
            if key in seen:
                union(i, seen[key])
            seen[key] = i
    groups = defaultdict(list)
    for i, team in enumerate(teams):
        groups[find(i)].append(team)
    components = []
    for members in groups.values():
        family_id = digest(sorted(t["semantic_team_id"] for t in members))
        inherited = {LEGACY[s["parent_split"]] for t in members for s in t["sources"] if s.get("parent_split")}
        previous = {t["split"] for t in members if t.get("split") in SPLITS}
        if len(previous) > 1:
            raise ValueError("Prior seals bridge different splits; quarantine additions before assignment")
        split = next(iter(previous)) if previous else max(inherited, key=SPLITS.index) if inherited else None
        if previous and inherited and SPLITS.index(split) < max(map(SPLITS.index, inherited)):
            raise ValueError("Prior seal conflicts with a legacy restriction")
        components.append({"family_id": family_id, "members": members, "split": split,
                           "inherited_splits": sorted(inherited)})
    counts = Counter(c["split"] for c in components if c["split"])
    targets = {s: round(len(components) * fractions[s]) for s in SPLITS}
    for c in sorted(components, key=lambda c: digest([seed, c["family_id"]])):
        if c["split"] is None:
            split = max(SPLITS, key=lambda s: (targets[s] - counts[s], -SPLITS.index(s)))
            c["split"] = split
            counts[split] += 1
        for team in c["members"]:
            team.update({"family_id": c["family_id"], "split": c["split"]})
    assert_no_leakage(teams)
    return sorted(teams, key=lambda t: t["semantic_team_id"]), {
        "family_counts": dict(counts), "target_family_counts": targets,
        "team_counts": dict(Counter(t["split"] for t in teams)),
        "family_count": len(components), "largest_family_teams": max((len(c["members"]) for c in components), default=0),
        "merged_parent_split_conflicts": sum(len(c["inherited_splits"]) > 1 for c in components),
        "rationale": "Approximate 80/10/10 is subordinate to preserving every legacy validation/holdout restriction and transitive near-family grouping.",
        "families": [{k: v for k, v in c.items() if k != "members"} for c in sorted(components, key=lambda c: c["family_id"])]}


def assert_no_leakage(teams: list[dict]) -> None:
    seen = {}
    for t in teams:
        keys = [("family", t["family_id"]), ("team", t["semantic_team_id"]),
                ("roster", tuple(sorted(s["species"] for s in t["sets"])))]
        keys += [("source", s["source_url"]) for s in t["sources"]]
        keys += [("lineage", s["lineage_id"]) for s in t["sources"] if s.get("lineage_id")]
        keys += [("parent_family", s["parent_family_id"]) for s in t["sources"] if s.get("parent_family_id")]
        keys += [("five_core", x) for x in itertools.combinations(sorted(s["core_id"] for s in t["sets"]), 5)]
        for key in keys:
            if key in seen and seen[key] != t["split"]:
                raise ValueError(f"Corpus split leakage: {key}")
            seen[key] = t["split"]
        for source in t["sources"]:
            if source.get("parent_split") and SPLITS.index(t["split"]) < SPLITS.index(LEGACY[source["parent_split"]]):
                raise ValueError("A sealed legacy family moved into a less restrictive split")


def merge_admitted_teams(teams: list[dict]) -> list[dict]:
    """One semantic team, retaining distinct primary and aggregator evidence."""
    merged={}
    for row in teams:
        identity=row["semantic_team_id"]
        if identity not in merged:
            merged[identity]=copy.deepcopy(row)
        else:
            seen={digest(s) for s in merged[identity]["sources"]}
            merged[identity]["sources"].extend(copy.deepcopy(s) for s in row["sources"] if digest(s) not in seen)
    return list(merged.values())


def merge_validated(candidates: list[dict], results: list[dict], originals: list[dict]) -> tuple[list[dict], list[dict]]:
    by_id = {c["candidate_id"]: c for c in candidates}
    raw = {r["url"].removesuffix("/raw"): r for r in originals}
    teams, rejected = {}, []
    for row in results:
        c = by_id[row["candidate_id"]]
        if not row["passed"]:
            rejected.append({"candidate_id": c["candidate_id"], "source_url": c["public_url"],
                             "problems": row["problems"], "provenance": c["provenance"]})
            continue
        team_id = row["semantic_team_id"]
        if team_id not in teams:
            teams[team_id] = {k: row[k] for k in ("semantic_team_id", "sets", "normalized_paste", "packed_team", "tags")}
            teams[team_id]["sources"] = []
        for p in c["provenance"]:
            teams[team_id]["sources"].append({**p, "source_url": c["public_url"],
                "normalized_input_path": c["local_source_path"], "normalized_input_sha256": c["local_sha256"],
                "original_paste": raw[c["public_url"]], "stat_system": c["stat_system"],
                "spread_provenance": row["spread_provenance"], "source_differences": row["source_differences"]})
    return list(teams.values()), rejected


def verify_engine_manifest(path: Path, simulator_root: Path) -> dict:
    engine = json.loads(path.read_text(encoding="utf-8"))
    tree = engine["runtime_tree"]
    if Path(tree["root"]).resolve() != simulator_root.resolve():
        raise ValueError("P0 engine manifest belongs to a different simulator root")
    if digest(tree["files"]) != tree["tree_sha256"]:
        raise ValueError("P0 engine tree manifest is corrupt")
    if engine["pin_discrepancies"] or engine["rebuild"]["mismatches"]:
        raise ValueError("P0 engine gate did not pass")
    current = engine_inventory(simulator_root, engine.get("loaded_modules", []))
    recorded_paths = {r["path"] for r in tree["files"]}
    current_paths = {r["path"] for r in current["files"]}
    if recorded_paths != current_paths:
        raise ValueError(f"P0 engine inventory changed: added={sorted(current_paths-recorded_paths)}, removed={sorted(recorded_paths-current_paths)}")
    for row in tree["files"]:
        file = (simulator_root / row["path"]).resolve()
        if not file.is_relative_to(simulator_root.resolve()) or not file.is_file() or file_hash(file) != row["sha256"]:
            raise ValueError(f"P0 engine content changed: {row['path']}")
    return {"manifest_path": str(path.resolve()), "manifest_sha256": file_hash(path),
            "tree_sha256": tree["tree_sha256"], "actual": engine["actual"],
            "verified_files": len(tree["files"])}


def corpus_manifest(teams: list[dict], *, split: str, engine: dict, format_id: str, protocol: dict) -> dict:
    selected = [t for t in teams if t["split"] == split] if split in SPLITS else teams
    return {"schema_version": 1, "split": split, "sealed": split in ("development", "final"),
            "format_id": format_id, "engine_tree_sha256": engine["tree_sha256"],
            "selection_protocol_sha256": digest(protocol), "teams": selected,
            "semantic_teams_sha256": digest(sorted(t["semantic_team_id"] for t in selected))}


def load_corpus_manifest(path: Path, *, expected_sha256: str, engine_tree_sha256: str,
                         required_split: str | None = None, allow_sealed: bool = False) -> dict:
    """Consumer boundary: exact manifest and original bytes, no implicit holdout access."""
    if file_hash(path) != expected_sha256:
        raise ValueError("Corpus manifest hash mismatch")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["schema_version"] not in (1,2) or data["engine_tree_sha256"] != engine_tree_sha256:
        raise ValueError("Corpus schema/engine mismatch")
    if data["split"] not in (*SPLITS, "smoke") or data["sealed"] != (data["split"] in ("development", "final")):
        raise ValueError("Invalid sealed split contract")
    if required_split and data["split"] != required_split:
        raise ValueError("Wrong corpus split")
    if data["sealed"] and not allow_sealed:
        raise ValueError("Sealed corpus requires explicit evaluation access")
    if not data["teams"]:
        raise ValueError("Empty corpus")
    if len({t["semantic_team_id"] for t in data["teams"]}) != len(data["teams"]):
        raise ValueError("Duplicate semantic teams")
    assert_no_leakage(data["teams"])
    if data["schema_version"] == 2:
        from .seals import seal_keys, validate_registry, quarantined_keys
        binding=data["seal_registry"]
        registry_path=Path(binding["path"]).resolve()
        if not registry_path.is_relative_to(path.parent.resolve()) or file_hash(registry_path) != binding["sha256"]:
            raise ValueError("Seal registry integrity mismatch")
        registry=json.loads(registry_path.read_text(encoding="utf-8"))
        validate_registry(registry,binding["registry_sha256"])
        assignments={a["semantic_team_id"]:a for a in registry["assignments"]}
        for t in data["teams"]:
            a=assignments.get(t["semantic_team_id"])
            if quarantined_keys(registry).intersection(seal_keys(t)):
                raise ValueError("Corpus contains a quarantined historical lineage")
            if not a or a["split"] != t["split"] or not set(seal_keys(t)).issubset(a["keys"]):
                raise ValueError("Team is not covered by its persistent seal")
        if donor_binding := data.get("donor_pool"):
            donor_path=Path(donor_binding["path"]).resolve()
            if not donor_path.is_relative_to(path.parent.resolve()) or file_hash(donor_path)!=donor_binding["sha256"]:
                raise ValueError("Donor pool integrity mismatch")
            donors=json.loads(donor_path.read_text(encoding="utf-8"))
            if digest(donors)!=data["imputation"]["donor_pool_sha256"] or any(d["split"]!="train" for d in donors):
                raise ValueError("Invalid training-only donor contract")
    for team in data["teams"]:
        expected_team_split = "train" if data["split"] == "smoke" else data["split"]
        if team["split"] != expected_team_split:
            raise ValueError("Wrong team split")
        if len(team["sets"]) != 6 or not team["sources"]:
            raise ValueError("Six sets and source provenance required")
        for s in team["sets"]:
            semantics = {k: s[k] for k in ("species", "item", "ability", "nature", "gender", "level", "stat_system", "points", "ivs", "moves", "tera_type")}
            if digest(semantics) != s["semantic_set_id"]:
                raise ValueError("Set semantic hash mismatch")
            if digest({k: semantics[k] for k in ("species", "item", "ability", "moves")}) != s["core_id"]:
                raise ValueError("Set core hash mismatch")
            if s["stat_system"] != "champions_points" or s["stats"] != s["independently_calculated_stats"]:
                raise ValueError("Unvalidated stat contract")
        if digest(sorted(s["semantic_set_id"] for s in team["sets"])) != team["semantic_team_id"]:
            raise ValueError("Team semantic hash mismatch")
        for source in team["sources"]:
            original = source["original_paste"]
            target = Path(original["path"]).resolve()
            if not target.is_relative_to(path.parent.resolve()) or file_hash(target) != original["sha256"]:
                raise ValueError("Original-paste integrity mismatch")
            if data["schema_version"]==2:
                if len(source["spread_provenance"])!=6: raise ValueError("Missing member spread evidence")
                for evidence in source["spread_provenance"]:
                    if evidence["status"] not in ("known","imputed"): raise ValueError("Unknown admitted allocation")
                    identity=evidence.get("source_identity") or evidence.get("observed_fields") or {}
                    species=identity.get("target_species",identity.get("species"))
                    if not any((not species or s["species"]==species) and s["points"]==evidence["points"]
                               and s["nature"]==evidence["nature"].lower() for s in team["sets"]):
                        raise ValueError("Spread evidence does not describe an admitted member")
                    if evidence["status"]=="imputed":
                        imp=evidence["imputation"]
                        if (not data.get("donor_pool") or imp["config_sha256"]!=digest(data["imputation"])
                                or imp["donor_pool_sha256"]!=data["imputation"]["donor_pool_sha256"]):
                            raise ValueError("Imputation configuration/donor provenance mismatch")
    if digest(sorted(t["semantic_team_id"] for t in data["teams"])) != data["semantic_teams_sha256"]:
        raise ValueError("Corpus semantic digest mismatch")
    return data
