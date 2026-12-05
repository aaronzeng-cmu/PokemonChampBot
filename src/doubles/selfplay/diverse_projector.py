"""Per-pool immutable Dex lookup cache; actor projection is byte-equivalent.

The static projection body is retained from general_observation.project_actor.
Differential tests and the real cohort diagnostic compare every output array.
"""
import re
import numpy as np
from .admission import STATS
from .general_observation import GeneralActorView, GENDER, STATUS
from .provenance import canonical_bytes
from .training_adapter import immutable_actor

class Projector:
    def __init__(self, dex):
        self.ids = {k:{r['id']:r['numeric_id'] for r in dex[k]} for k in
            ('species','moves','items','abilities','natures')}

    def __call__(self, view: dict) -> GeneralActorView:
        """No trusted battle, opponent roster, RNG, corpus or pool argument exists."""
        o, r = view["observation"], view["request"]
        if o["schema"] != "observation-v1" or r["schema"] != "decision-request-v2" or "diagnostic_truth" in o:
            raise ValueError("Expected a detached CTS/OTS P2 actor view")
        if o["information_mode"] not in ("cts", "ots"):
            raise ValueError("Diagnostic truth mode cannot cross the actor boundary")
        ids = self.ids
        def code(kind, value):
            return ids[kind][re.sub(r"[^a-z0-9]", "", value.lower())] if value else 0
        def move_rows(moves):
            if len(moves) > 4:
                raise ValueError("General actor contract allows four current move slots")
            return [[code("moves", m["id"]), m["pp"], m["max_pp"]] for m in moves] + [[0, 0, 0]] * (4 - len(moves))
        own, stats, allocations, own_moves = [], [], [], []
        for p in o["own"]:
            s = p["set"]
            own.append([code("species", s["species"]), code("items", p["item"]), code("abilities", p["ability"]),
                code("natures", s["nature"]), GENDER[s["gender"]], s["level"], p["hp"]["hp"], p["hp"]["max_hp"],
                -1 if p["brought"] is None else int(p["brought"]), -1 if p["active_slot"] is None else p["active_slot"], STATUS[p["status"]]])
            stats.append([p["hp"]["max_hp"] if k == "hp" else p["stats"][k] for k in STATS])
            allocations.append([s["points"][k] for k in STATS] + [s["ivs"][k] for k in STATS])
            own_moves.append(move_rows(p["moves"]))
        public = o["public"]; foe, foe_moves = [], []
        foes = [(key, p) for key, p in public["creatures"].items() if p["side"] == "foe"]
        for key, p in sorted(foes, key=lambda entry: int(entry[1]["id"][4:])):
            seen = int(p["id"][4:]); hp = p["hp"]; interval = hp and hp["fraction_interval"]
            foe.append([seen, code("species", p["species"]) if p["species"] else -1,
                -1 if hp is None or hp["fraction"] is None else round(hp["fraction"] * 100),
                *([-1, -1] if not interval else [round(v * 100) for v in interval]),
                -1 if hp is None else int(hp["fainted"]), public["active"]["foe"].index(key) if key in public["active"]["foe"] else -1,
                code("items", p["item"]["value"]) if p["item"]["known"] else -1,
                code("abilities", p["ability"]["value"]) if p["ability"]["known"] else -1])
            foe_moves.extend([seen, code("moves", m)] for m in p["moves"])
        preview = []
        for p in public["preview"]["foe"]:
            tokens = p["details"].split(", "); level = next((int(t[1:]) for t in tokens[1:] if re.fullmatch(r"L\d+", t)), -1)
            gender = next((GENDER[t] for t in tokens[1:] if t in ("M", "F", "N")), 0)
            preview.append([code("species", p["species"]), level, gender])
        sheet, sheet_moves = [], []
        for s in o["open_team_sheet"] or []:
            sheet.append([code("species", s["species"]), code("items", s["item"]), code("abilities", s["ability"]),
                code("natures", s["nature"]), GENDER[s["gender"]], s["level"]])
            sheet_moves.append([code("moves", m) for m in s["moves"]] + [0] * (4 - len(s["moves"])))
        # Retain all public event annotations/corrections, durations and own-menu
        # details rather than dropping mechanics the native projector must match.
        context = {"public": public, "own_menu": o["own_menu"], "terminal": o["terminal"],
            "own_status_ranges": [p["status_remaining_range"] for p in o["own"]]}
        values = {"own": own, "stats": stats, "allocations": allocations, "own_moves": own_moves,
            "foe": foe, "foe_moves": foe_moves, "preview": preview, "sheet": sheet, "sheet_moves": sheet_moves,
            "field": [o["turn"], int(o["information_mode"] == "ots"),
                0 if not o["terminal"] else {"win": 1, "loss": -1, "tie": 0}[o["terminal"]["outcome"]]],
            "context": list(canonical_bytes(context))}
        arrays = {k: np.array(v, dtype=np.uint8 if k == "context" else np.int32) for k, v in values.items()}
        pairs = np.array(r.get("legal_pairs", []), dtype=np.int32)
        orders = np.array([[int(v[1:]) for v in row] for row in r.get("preview_orders", [])], dtype=np.int32)
        for array in [*arrays.values(), pairs, orders]:
            array.flags.writeable = False
        return immutable_actor(GeneralActorView(arrays, r["phase"], int(r["decision_id"]), pairs, orders))
