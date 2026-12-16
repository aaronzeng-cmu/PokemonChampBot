from types import SimpleNamespace

import numpy as np

from scripts.build_md_v3_datasets import packed_family_hash
from scripts.trace_doubles_encore import FirstEncore
from scripts.train_encore_pilot import training_roster
from src.doubles.selfplay.status_training import EncoreCurriculum


def test_matched_curriculum_excludes_benchmark_and_preserves_ordinary_lanes():
    data, excluded, _ = training_roster()
    teams = data["packed_teams"]
    assert len(excluded) == 10
    assert not set(excluded).intersection(map(packed_family_hash, teams))
    assert not set(excluded).intersection(row["family_id"] for row in data["team_metadata"])
    assert sorted(data["md_indices"] + data["carryover_indices"]) == list(range(len(teams)))
    curriculum = EncoreCurriculum([team.split("]") for team in teams], data["team_metadata"])
    sides = np.arange(500) % 2
    original = list(zip(teams[:500], teams[500:1000], strict=True))
    first, second = original.copy(), original.copy()
    specialists = curriculum.assign(first, sides, 0.10, 123)
    assert specialists == curriculum.assign(second, sides, 0.10, 123)
    assert first == second and len(specialists) == 100
    assert {seat for seat, _ in specialists.values()} == {0, 1}
    for lane, pair in enumerate(first):
        if lane not in specialists:
            assert pair == original[lane]
            continue
        side, tactic = specialists[lane]
        assert side != sides[lane] and tactic == "encore"
        assert "encore" in pair[side].split("|")[4].lower().split(",")
        assert all(packed_family_hash(team) not in excluded for team in pair)


def test_first_lock_keeps_pre_reveal_choice_and_switch_probability():
    audit = FirstEncore(0)
    foe = SimpleNamespace(moves={})
    ch = SimpleNamespace(view=SimpleNamespace(all_active_pokemons=[None, None, foe, None]),
                         mask=[True, True, False])
    request = {"phase": "move", "slots": [[{"kind": "move", "code": 1, "move_id": "protect"},
                                           {"kind": "switch", "code": 2}]],
               "legal_pairs": [[1], [2], [2]]}
    obs = {"turn": 1, "public": {"active": {"ally": ["ally:r3"]},
                                 "creatures": {"ally:r3": {"id": "r3", "species": "Raichu"}}}}
    views = [{"request": request, "observation": obs}]

    def move(tag, name):
        audit.decision(ch, request, [0, 1, 2], [0.99, 0.01, 0.0], 0)
        event = {"type": tag, "fields": ["ally0:r3", name]}
        audit.step(views, [{"codes": [1]}], {"accepted": True, "events": [[event]]})

    move("move", "Protect")
    foe.moves["encore"] = object()
    obs["turn"] = 2
    request["slots"][0][0]["move_id"] = "zapcannon"
    move("-start", "Encore")
    assert audit.first["setup"]["encore_visible"] is False
    assert audit.first["setup"]["executed"] == "protect"
    assert audit.first["response"]["encore_visible"] is True
    assert audit.first["response"]["selected"] == "zapcannon"
    assert audit.first["response"]["switch_probability"] == 0.01
