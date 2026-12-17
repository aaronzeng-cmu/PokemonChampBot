"""Pinned calculation inputs and controller deliveries, independent of Qt.

Nested data is canonical JSON inside frozen records, so no caller can mutate a
delivered calculation through a shared dict. Exports use a deliberate public
battle-data projection; source files, display names and provider authors never
belong to this format. Monotonic times are diagnostic, never restart freshness.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import re
from typing import Any, Mapping, TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from .contracts import BattleSnapshot

SCHEMA_VERSION = 1
MAX_RECEIPT_BYTES = 1024 * 1024
_PRIVATE = frozenset({"display_name", "label", "attacker_label", "target_label",
    "candidate_label", "source_label", "source", "source_url", "url", "path",
    "source_path", "raw_text", "notes", "evidence_id", "accepted_event_ids",
    "supporting_evidence", "contradicting_evidence", "native_identity_candidate",
    "showdown_dir", "author", "roster_name", "text", "detail", "message",
    "name", "nickname", "username", "trainer", "journal", "screenshot", "diagnostics"})
_LOCAL_PATH = re.compile(r"(?:[A-Za-z]:[\\/]|/(?:Users|home|tmp|var|etc)/)")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def data(value: Any) -> Any:
    """Public structured projection, excluding unbounded diagnostic/free text."""
    if type(value) is str:
        if (":" in value or "/" in value) and _LOCAL_PATH.search(value):
            return "[local reference omitted]"
        return value
    if value is None or type(value) in (bool, int, float):
        return value
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {f.name: public_field(f.name, getattr(value, f.name)) for f in fields(value)
                if f.name not in _PRIVATE}
    if isinstance(value, Mapping):
        return {str(k): public_field(k, v) for k, v in value.items() if k not in _PRIVATE}
    if isinstance(value, (list, tuple)):
        return [data(v) for v in value]
    if isinstance(value, str):
        if re.search(r"(?:[A-Za-z]:[\\/]|/(?:Users|home|tmp|var|etc)/)", value):
            return "[local reference omitted]"
        return value
    if value is None or isinstance(value, (bool, int, float)):
        return value
    raise TypeError(f"Unsupported calculation value: {type(value).__name__}")


def public_field(key, value):
    if key in ("unsupported", "blockers", "issues", "problems", "confounders") and isinstance(value, (list, tuple)):
        return [code(v) if isinstance(v, str) else data(v) for v in value]
    return data(value)


def canonical(value: Any) -> str:
    return _dump(data(value))


def _dump(value: Any) -> str:
    """Encode data that has already passed the public projection exactly once."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def fingerprint(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def private_identity(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest() if value else ""


def code(value: str) -> str:
    # Exceptions can contain absolute paths and source text. Persist the code,
    # never the attached exception. Actual supported inputs are stored separately.
    return str(value).split(":", 1)[0][:80]


def snapshot_data(snapshot: BattleSnapshot) -> dict:
    result = data(snapshot)
    result["session_id"] = private_identity(snapshot.session_id)
    result["battle_id"] = private_identity(snapshot.battle_id)
    result["actives"] = [{"side": side, "slot": slot, "entity_id": entity}
                         for (side, slot), entity in snapshot.actives.items()]
    # Only mechanical absence markers survive. No arbitrary snapshot/mon notes.
    for entity, mon in snapshot.mons.items():
        result["mons"][entity]["item_absent"] = "item_absent" in mon.notes
    return result


@dataclass(frozen=True)
class QueryCalculation:
    query_json: str
    response_json: str


@dataclass(frozen=True)
class ContextCalculation:
    bundle_id: str
    payload_json: str
    report_json: str
    facts_json: str


@dataclass(frozen=True)
class CalculationInputs:
    """Produced by the service from the contexts it actually calculated."""
    contexts: tuple[ContextCalculation, ...]
    content_json: str
    fingerprint: str
    complete: bool


@dataclass(frozen=True)
class CalculationReceipt:
    """A calculation and, separately, its delivery through the request gate."""
    receipt_id: str
    calculation: CalculationInputs
    observed_json: str
    delivery_json: str
    created_at_utc: str
    delivered_at_utc: str = ""

    def delivered(self) -> CalculationReceipt:
        return replace(self, delivered_at_utc=utc_now())

    @property
    def content_key(self) -> str:
        # Source sequence/revision and wall time are not calculation content.
        return self.calculation.fingerprint

    def document(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "receipt_id": self.receipt_id,
                "event": "presentation_delivered" if self.delivered_at_utc else "calculation_completed",
                "created_at_utc": self.created_at_utc, "delivered_at_utc": self.delivered_at_utc or None,
                "calculation_fingerprint": self.content_key,
                "reproducibility": "pinned_inputs" if self.calculation.complete else "incomplete",
                "observed_input": json.loads(self.observed_json),
                "delivery": json.loads(self.delivery_json),
                "calculation": json.loads(self.calculation.content_json),
                "contexts": [{"bundle_id": c.bundle_id, "engine_payload": json.loads(c.payload_json) if c.payload_json else None,
                              "engine_report": json.loads(c.report_json), "facts": json.loads(c.facts_json) if c.facts_json else None}
                             for c in self.calculation.contexts]}

    def export_bytes(self) -> bytes:
        # No truncated receipt is ever represented as reproducible.
        encoded = (json.dumps(self.document(), ensure_ascii=False, sort_keys=True, indent=2,
                              allow_nan=False) + "\n").encode("utf-8")
        if len(encoded) > MAX_RECEIPT_BYTES:
            raise ValueError("Calculation receipt exceeds the export size limit")
        return encoded


def make_receipt(inputs: CalculationInputs, observed: BattleSnapshot, *, revision: int,
                 source_generation: int, source_kind: str, mega_choices: Mapping,
                 switch_choices: Mapping, effective_fingerprint: str = "") -> CalculationReceipt:
    delivery = {"source_sequence": observed.sequence, "source_fingerprint": observed.context_fingerprint(),
                "source_generation": source_generation, "request_revision": revision,
                "effective_snapshot_fingerprint": effective_fingerprint,
                "source_kind": source_kind, "scenario_revision": revision if mega_choices or switch_choices else 0,
                "scenario_overrides": {"mega": dict(mega_choices), "switch": dict(switch_choices)},
                "monotonic_times_are_diagnostic_only": True}
    return CalculationReceipt(uuid4().hex, inputs, _dump(snapshot_data(observed)), canonical(delivery), utc_now())


def context_facts(snapshot, own_sets, candidates) -> str:
    """Capture provenance beside the resolved payload, before state can change."""
    from .engine.context import own_profile_for
    return _dump({entity: {"observed": data(mon), "item_absent": "item_absent" in mon.notes,
                               "own_set": data(own_profile_for(mon, own_sets)) if mon.is_ours else None,
                               "candidate": data(candidates.get(entity)),
                               "candidate_source_kind": data(candidates[entity].source.kind) if entity in candidates else None}
                      for entity, mon in snapshot.mons.items()})


def build_inputs(contexts, *, snapshot, own_sets, bundles, selected, outgoing, incoming,
                 assumptions, unsupported, engine, dex, providers) -> CalculationInputs:
    names = {"item": {}, "ability": {}}
    for c in contexts:
        for entity in c.handle.entities.values():
            for kind in names:
                value = entity.get(kind)
                entry = getattr(dex, kind)(value) if value else None
                if entry:
                    names[kind][value] = entry.get("name", value)
    pinned = tuple(ContextCalculation(c.bundle_id, c.handle.payload_json,
        canonical({"entities": c.handle.entities, "field": c.handle.field_report,
                   "unsupported": c.handle.unsupported, "display_names": names}),
        c.handle.facts_json or context_facts(snapshot, own_sets, c.bundle.assignment)) for c in contexts)
    results = (*outgoing, *(t.result for t in incoming))
    complete = bool(pinned and results) and all(c.payload_json and c.facts_json for c in pinned)
    complete = complete and all(candidate.calculation is not None
                               for result in results for candidate in result.candidates)
    complete = complete and not any(code(u) in {"engine_failed", "engine_unavailable", "missing_result", "query_failed"}
                                    for u in unsupported)
    replacements = {mon.display_name: str(mon.species.value or mon.base_species.value or mon.entity_id)
                    for mon in snapshot.mons.values() if mon.display_name}
    for bundle in bundles:
        replacements[bundle.label] = bundle.bundle_id
        for candidate in bundle.assignment.values():
            if candidate.source.name:
                replacements[candidate.source.name] = "candidate provider"
            for note in candidate.notes:
                replacements[note] = "metadata assumption"
                if "=" in note and len(note.split("=", 1)[1]) > 3:
                    replacements[note.split("=", 1)[1]] = "metadata assumption"
    def assumption_explanation(assumption):
        if assumption.scope == "opposing sets":
            return "Joint candidate definitions and weight basis are pinned in this receipt."
        text = assumption.text
        for source, replacement in sorted(replacements.items(), key=lambda pair: len(pair[0]), reverse=True):
            if source:
                text = text.replace(source, replacement)
        return data(text)
    content = {"format_id": snapshot.format_id, "effective_input": snapshot_data(snapshot),
        "own_sets": data(own_sets or {}), "bundles": data(bundles), "selected_bundle_id": selected,
        "engine": data(engine.version), "dex": data(dex.provenance), "providers": data(providers),
        "outgoing": data(outgoing), "incoming": data(incoming),
        "assumptions": [{"scope": a.scope, "provenance": a.provenance.value,
                         "entity_id": a.entity_id, "explanation": assumption_explanation(a),
                         "description_hash": private_identity(a.text)} for a in assumptions],
        "unsupported": list(dict.fromkeys(code(u) for u in unsupported)),
        "modifier_trace": "unavailable; configured inputs are not a mathematical modifier trace"}
    # Diagnostic/evidence times must not create duplicate calculations. Keep them
    # on observed_input, while deduplication follows mechanical content/assumptions.
    effective = content["effective_input"]
    for key in ("sequence", "capture_time_ns", "source_time_ns"):
        effective.pop(key, None)
    for mon in effective["mons"].values():
        for fact in mon.values():
            if isinstance(fact, dict):
                fact.pop("evidence_time_ns", None)
                fact.pop("valid_until_ns", None)
    encoded = _dump(content)
    digest = hashlib.sha256(encoded.encode("utf-8"))
    for context in pinned:
        digest.update(_dump([context.bundle_id, context.payload_json]).encode("utf-8"))
    key = digest.hexdigest()
    return CalculationInputs(pinned, encoded, key, bool(complete))


def replay_receipt(document: Mapping, engine) -> dict:
    """Recompute pinned contexts without any metadata provider or current dex.

    Returns selected distributions and envelopes from fresh engine responses.
    Historical KO scope/assumptions remain available in the document; no new
    population inference is performed. Unsupported mechanics remain labelled.
    """
    if document.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported calculation receipt schema")
    if document.get("reproducibility") != "pinned_inputs":
        raise ValueError("Calculation receipt has incomplete inputs")
    calculation = document["calculation"]
    identity = calculation["engine"]
    if any(identity.get(k) != getattr(engine.version, k) for k in ("engine", "protocol_version", "node_version", "format_id", "mod", "content_sha256")):
        raise ValueError("Calculation receipt engine is incompatible")
    raw_results = {}
    for context in document["contexts"]:
        bundle_id = context["bundle_id"]
        queries = {}
        for result in (*calculation["outgoing"], *(t["result"] for t in calculation["incoming"])):
            for candidate in result["candidates"]:
                if candidate["candidate_id"] == bundle_id and candidate["calculation"]:
                    query = json.loads(candidate["calculation"]["query_json"])
                    queries[query["query_id"]] = query
        handle = engine.create_context(context["engine_payload"])
        try:
            for response in engine.damage(handle["context_id"], list(queries.values())):
                raw_results[(bundle_id, response["query_id"])] = response
        finally:
            engine.release_context(handle["context_id"])
    rebuilt = []
    for result in (*calculation["outgoing"], *(t["result"] for t in calculation["incoming"])):
        candidates, ranges = [], []
        for old in result["candidates"]:
            query = json.loads(old["calculation"]["query_json"])
            response = raw_results[(old["candidate_id"], query["query_id"])]
            rolls, crit = response.get("rolls") or [], response.get("crit_rolls") or []
            maximum = response.get("target_max_hp") or (old.get("target_hp") or {}).get("max_hp")
            distribution = {"rolls": rolls, "max_hp": maximum} if rolls and maximum else None
            critical = {"rolls": crit, "max_hp": maximum} if crit and maximum else None
            if distribution:
                ranges.append((100 * min(rolls) / maximum, 100 * max(rolls) / maximum))
            candidates.append({"candidate_id": old["candidate_id"], "distribution": distribution,
                               "crit_distribution": critical, "target_hp": old["target_hp"],
                               "unsupported": [code(u.get("code", "unsupported")) for u in response.get("unsupported", [])]})
        chosen = next((c for c in candidates if c["candidate_id"] == result["selected"]["candidate_id"]), None) if result["selected"] else None
        rebuilt.append({"attacker_id": result["attacker_id"], "target_id": result["target_id"], "move_id": result["move_id"],
                        "selected": chosen, "candidates": candidates,
                        "envelope_percent": [min(r[0] for r in ranges), max(r[1] for r in ranges)] if ranges else None})
    return {"results": rebuilt, "unsupported": calculation["unsupported"]}


def explanation_lines(receipt: CalculationReceipt, attacker_id: str, target_id: str, move_id: str) -> tuple[str, ...]:
    """Progressive detail from the pinned context, never the controller board."""
    content = json.loads(receipt.calculation.content_json)
    context = next((c for c in receipt.calculation.contexts if c.bundle_id == content["selected_bundle_id"]), None)
    if context is None or not context.payload_json or not context.facts_json:
        return ("Calculation inputs unavailable",)
    report, facts, payload = json.loads(context.report_json), json.loads(context.facts_json), json.loads(context.payload_json)
    lines = ["Calculation inputs", f"Selected spread bundle: {context.bundle_id}"]
    provenance_names = {"observed": "Observed", "own_team_profile": "Team", "manual": "Manual",
                        "scenario": "What-if", "inferred": "Estimated",
                        "published_candidate": "Candidate", "meta_assumption": "Candidate"}
    for entity in (attacker_id, target_id):
        mon = report["entities"].get(entity, {})
        fact = facts.get(entity, {})
        observed, candidate, own = fact.get("observed", {}), fact.get("candidate") or {}, fact.get("own_set") or {}
        spread = candidate.get("spread") or own.get("spread") or observed.get("spread")
        origin = "Team" if own else "Candidate" if candidate else "Unknown"
        if candidate and fact.get("candidate_source_kind") == "manual":
            origin = "Manual"
        mega_fact = observed.get("mega_evolved") or {}
        scenario = mega_fact.get("provenance") == "scenario" and mega_fact.get("value") is True
        lines.append(f"{entity}: {mon.get('species', 'Unknown')}")
        if spread:
            values = spread.get("values") or spread.get("points") or {}
            points = " / ".join(f"{v} {k.upper()}" for k, v in values.items() if v) or "0"
            system = "Champions points" if spread.get("system") == "champions_points" else spread.get("system", "Unknown")
            lines.append(f"Spread ({origin}): {points} · {spread.get('nature') or 'Unknown'} · {system}")
        else:
            lines.append("Spread unknown; engine defaults are assumptions")
        for field in ("item", "ability"):
            evidence = observed.get(field) or {}
            source = (provenance_names.get(evidence.get("provenance"), "Unknown") if evidence.get("known")
                      else "Team" if own.get(field) is not None
                      else origin if candidate.get(field) is not None else "Unknown")
            if field == "ability" and scenario:
                source = "What-if"
            if field == "item" and fact.get("item_absent"):
                value, source = "None", "Observed"
            else:
                value = report.get("display_names", {}).get(field, {}).get(mon.get(field), mon.get(field)) or ("None" if evidence.get("known") else "Unknown")
            if source == "Unknown":
                value = f"Unknown (engine default: {value})" if mon.get(field) else "Unknown"
            lines.append(f"{field.title()} ({source}): {value}")
        stats = ", ".join(f"{k.upper()} {v}" for k, v in mon.get("stored_stats", {}).items())
        lines.append(f"Resolved stats: {stats}")
        boost_origin = provenance_names.get((observed.get("boosts") or {}).get("provenance"), "Unknown")
        boosts = ", ".join(f"{k.upper()} {v:+d}" for k, v in mon.get("boosts", {}).items() if v) or "0"
        lines.append(f"Boosts ({boost_origin}): {boosts}")
        lines.append(f"Types: {', '.join(mon.get('types', []))}")
        hp = observed.get("hp") or {}
        hp_value = hp.get("value") or {}
        hp_text = (f"{hp_value.get('current')} / {hp_value.get('maximum')}" if hp_value.get("current") is not None
                   else f"{hp_value.get('percent')}%" if hp_value.get("percent") is not None else "Unknown")
        lines.append(f"HP observation: {hp_text}")
    field = report.get("field", {})
    configured = payload.get("field", {})
    effect_labels = {"snowscape": "Snow", "snow": "Snow", "sunnyday": "Sun", "raindance": "Rain",
                     "sandstorm": "Sandstorm", "electricterrain": "Electric Terrain", "grassyterrain": "Grassy Terrain",
                     "mistyterrain": "Misty Terrain", "psychicterrain": "Psychic Terrain",
                     "tailwind": "Tailwind", "reflect": "Reflect", "lightscreen": "Light Screen",
                     "auroraveil": "Aurora Veil", "trickroom": "Trick Room"}
    def effect_label(value):
        return effect_labels.get(value, value) if value else "none reported"
    conditions = content["effective_input"]["field_conditions"]
    for key in ("weather", "terrain"):
        origin = provenance_names.get((conditions.get(key) or {}).get("provenance"), "Unknown")
        lines.append(f"{key.title()} ({origin}): {effect_label(configured.get(key))}")
    lines.append(f"Engine field: {effect_label(field.get('effective_weather'))} / {effect_label(field.get('terrain'))}")
    sides = [', '.join(effect_label(value) for value in side['side_conditions']) or 'none reported' for side in payload["sides"]]
    pseudo = ", ".join(effect_label(value) for value in configured.get("pseudo_weather", {})) or "none reported"
    lines.append(f"Side effects / room: Our side: {sides[0]} / Opponent: {sides[1]} / Room: {pseudo}")
    results = (*content["outgoing"], *(t["result"] for t in content["incoming"]))
    result = next((r for r in results if (r["attacker_id"], r["target_id"], r["move_id"]) == (attacker_id, target_id, move_id)), None)
    if result:
        chosen = result.get("selected") or {}
        calculation = chosen.get("calculation")
        raw = json.loads(calculation["response_json"]) if calculation else {}
        query = json.loads(calculation["query_json"]) if calculation else {}
        interval = chosen.get("target_hp") or {}
        hp_range = f"{interval.get('low')}–{interval.get('high')} / {interval.get('max_hp')}" if interval else "Unknown"
        if "multihit_single_hit_rolls" in raw.get("mechanic_notes", ()):
            lines.append("Multi-hit move: these rolls describe one hit; total move damage is not modeled.")
        scope = {"single": "Single target", "spread": "Spread move", "self": "Self", "ally": "Ally"}.get(result['target_scope'], "Unknown")
        lines.extend((f"Move power/type: {raw.get('base_power', raw.get('static_base_power', 'Unknown'))} / {raw.get('move_type', 'Unknown')}",
                      f"Target scope: {scope} · Spread hit: {'Yes' if raw.get('is_spread') else 'No'} · Helping Hand: {'Yes' if query.get('helping_hand') else 'No'}",
                      f"Candidate HP interval: {hp_range}",
                      "Why this number?",
                      "The engine calculated these pinned inputs. Damage and KO scope are conditional on connecting.",
                      "A mathematical modifier trace is unavailable; configured conditions may be suppressed by mechanics."))
    lines.append(f"Receipt: {receipt.receipt_id}")
    if not receipt.calculation.complete:
        lines.append("Incomplete receipt; reproducibility is unavailable")
    return tuple(lines)
