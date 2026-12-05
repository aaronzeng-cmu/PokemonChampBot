"""Exact training-set projection and fail-closed native capability admission.

Roster initialization and reference diagnostics are distinct from battle support.
No synthetic-set substitution, mechanic disabling or reference fallback can
produce a native admission. This module never loads sealed evaluation teams.
"""
from __future__ import annotations

import copy
from collections import Counter
import json
from pathlib import Path

from config.regulation import REGULATION
from .corpus import load_corpus_manifest
from .provenance import digest, file_hash

STATS = ("hp", "atk", "def", "spa", "spd", "spe")
CORE_REQUIREMENTS = (
    "core:complete-joint-choices", "core:priority-and-multiway-ties", "core:targeting-and-retargeting",
    "core:spread-and-redirection", "core:general-damage-and-stats", "core:accuracy-immunity-crit-rolls",
    "core:secondary-effects", "core:status-and-volatile-lifecycle", "core:entry-and-residual-order",
    "core:switching-and-replacement", "core:pp-and-struggle", "core:terminal-rewards",
    "core:private-actor-observations", "core:canonical-future-state-and-queue", "core:transactional-errors",
)


def read_envelope(path: Path, schema: str) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data.get("schema") != schema or digest({k: v for k, v in data.items() if k != "manifest_sha256"})
            != data.get("manifest_sha256")):
        raise ValueError("Invalid manifest schema/envelope")
    return data


class TrainingCorpus:
    def __init__(self, path: Path, expected_sha256: str, engine_tree_sha256: str):
        self.path = path.resolve()
        self.sha256 = expected_sha256
        self._data = load_corpus_manifest(self.path, expected_sha256=expected_sha256,
            engine_tree_sha256=engine_tree_sha256, required_split="train")
        if self._data["format_id"] != REGULATION.doubles_format:
            raise ValueError("Corpus differs from the regulation switch")
        self._teams = {t["semantic_team_id"]: t for t in self._data["teams"]}

    @property
    def team_ids(self):
        return tuple(sorted(self._teams))

    def team(self, team_id: str) -> dict:
        try:
            return copy.deepcopy(self._teams[team_id])
        except KeyError as exc:
            raise ValueError("Team is absent from the verified training corpus") from exc

    def runtime_team(self, team_id: str) -> list[dict]:
        """Keep source slot/move order; discard only corpus provenance metadata."""
        team = self.team(team_id)
        runtime = []
        for slot, source in enumerate(team["sets"]):
            moves = source.get("move_order")
            if (source["slot"] != slot or not isinstance(moves, list) or not 1 <= len(moves) <= 4
                    or Counter(moves) != Counter(source["moves"]) or len(set(moves)) != len(moves)):
                raise ValueError("Source slot/move-order contract is invalid")
            if source.get("tera_type"):
                raise ValueError("Unimplemented runtime mechanic field: tera_type")
            runtime.append({k: copy.deepcopy(source[k]) for k in
                ("species", "item", "ability", "nature", "gender", "level", "points", "ivs")})
            runtime[-1]["moves"] = copy.deepcopy(moves)
        return runtime

    def binding(self, team_id):
        team = self.team(team_id)
        return {"semantic_team_id": team_id, "base_team_id": team["base_team_id"],
            "family_id": team["family_id"], "split": team["split"],
            "runtime_sha256": digest(self.runtime_team(team_id)), "source_team_sha256": digest(team)}


def requirements(team: dict, dex: dict, inventory: dict) -> list[str]:
    """Conservative worklist, including selected Mega forms and source callbacks.

    Literal dependency closure is intentionally insufficient for approval: a
    native semantic-closure witness is also mandatory below.
    """
    tables = {kind: {row["id"]: row for row in dex[kind]} for kind in ("species", "moves", "items", "abilities")}
    effects = set(CORE_REQUIREMENTS)
    for s in team["sets"]:
        effects.update(["species:" + s["species"], "abilities:" + s["ability"]])
        effects.update("moves:" + m for m in s["moves"])
        if s["item"]:
            effects.add("items:" + s["item"])
            form = tables["items"][s["item"]].get("mega_forms", {}).get(s["species"])
            if form:
                effects.add("core:mega-order-and-once-per-side")
                effects.add("species:" + form)
                effects.update("abilities:" + a for a in tables["species"][form]["abilities"])
    effects.add("moves:struggle")
    # Base-species alternative abilities are not reachable merely because
    # they are listed in the Dex. Selected abilities above are explicit roots.
    edges = inventory["dependency_edges"]
    while True:
        added = {e["to"] for e in edges if e["from"] in effects and
                 e["via"] != "species.abilities" and e["via"] != "megaStone"} - effects
        if not added:
            break
        effects.update(added)
    for row in inventory["unresolved_callbacks_and_references"]:
        if row["effect"] in effects:
            effects.add("callback:" + digest(row))
    # Dynamic effects may cross team boundaries. This certificate is required
    # for every proposed opponent pool, even if individual team worklists pass.
    effects.add("core:reviewed-semantic-dependency-closure")
    return sorted(effects)


class CapabilityGate:
    """Trusted orchestration gate, executed before any training reset mutates state."""
    def __init__(self, manifest_path: Path, build_path: Path, corpus: TrainingCorpus):
        self.manifest = read_envelope(manifest_path, "native-training-capability-v1")
        self.build = read_envelope(build_path, "general-roster-build-v1")
        if self.build["transition_backend"] != "roster-initialization-only":
            raise ValueError("Roster build schema cannot declare a battle transition backend")
        self.corpus = corpus
        m = self.manifest
        if (m["format_id"] != REGULATION.doubles_format or m["corpus_sha256"] != corpus.sha256
                or m["build_sha256"] != file_hash(build_path)):
            raise ValueError("Capability build/corpus/regulation binding mismatch")
        for row in [*self.build["artifacts"].values(), *m["evidence"]]:
            if file_hash(Path(row["path"])) != row["sha256"]:
                raise ValueError("Capability evidence/build artifact changed")

    def inspect_pool(self, team_ids: list[str]) -> dict:
        if not isinstance(team_ids, list) or not team_ids or len(set(team_ids)) != len(team_ids):
            raise ValueError("A nonempty unique proposed opponent pool is required")
        rows = self.manifest["teams"]
        implemented = set(self.manifest["implemented_requirements"])
        selected = []
        for team_id in team_ids:
            binding = self.corpus.binding(team_id)
            row = rows.get(team_id)
            if not row or row["binding"] != binding:
                raise ValueError("Capability team binding missing/changed")
            missing = sorted(set(row["requirements"]) - implemented)
            selected.append({**binding, "missing_requirements": missing})
        pool_key = digest(sorted(team_ids))
        certification = self.manifest["approved_opponent_pools"].get(pool_key)
        blockers = []
        if self.build["transition_backend"] != "independent-native-doubles-v2":
            blockers.append("build_has_roster_initialization_only")
        if any(r["missing_requirements"] for r in selected):
            blockers.append("unimplemented_team_requirements")
        if certification is None:
            blockers.append("opponent_pool_not_certified")
        else:
            bounds = certification.get("checked_boundaries", 0)
            games = certification.get("full_games", 0)
            if (certification.get("team_ids") != sorted(team_ids) or bounds < 100000 or games < 1000
                    or certification.get("mismatches") != 0 or certification.get("unexplained_exits") != 0
                    or not certification.get("stochastic_checks_passed")
                    or not certification.get("interaction_witnesses_passed")
                    or not certification.get("canonical_and_actor_checks_passed")
                    or not certification.get("complete_game_benchmark_passed")):
                blockers.append("expanded_evidence_gates_not_passed")
        return {"admitted": not blockers, "blockers": blockers, "teams": selected,
                "pool_sha256": pool_key, "backend": self.build["transition_backend"]}

    def require_pool(self, team_ids: list[str]) -> dict:
        report = self.inspect_pool(team_ids)
        if not report["admitted"]:
            raise ValueError("Native training admission rejected: " + ", ".join(report["blockers"]))
        return report
