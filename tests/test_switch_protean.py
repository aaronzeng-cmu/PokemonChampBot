"""Dec 11 23:58 recording. Shadow Sneak changed Kecleon to Ghost until withdrawal."""

from src.cv_bridge.switch_damage_bridge import SwitchDamageBridge
from src.cv_bridge.switch_live_advisor import champions_vgc_columns
from src.switch_play.helper_view import build_helper_view
from test_switch_state_machine import _alt_team_sm, _obs, _opp, _own


def _board():
    entry, sm, advisor = _alt_team_sm()
    for t in (1.0, 2.0):
        sm.ingest(_obs(t, "TEAM_PREVIEW",
                       tp_enemy=["kecleon", "armarouge", "regice", "raichu", "torkoal", "golisopod"],
                       tp_own_sel=["registeel", "floetteeternal", "incineroar", "basculegion"]))
    for t in (10.0, 11.0):
        sm.ingest(_obs(t, "TURN_DECISION", own_a=_own(0, "registeel", 45, 187),
                       own_b=_own(1, "basculegion", 195, 195),
                       opp_a=_opp(0, "armarouge", 36.0), opp_b=_opp(1, "kecleon", 59.0)))
    sm.own_boosts["registeel"] = {"def": 2}
    return entry, sm, advisor


def test_protean_observed_type_reaches_model_and_damage_until_withdrawal():
    entry, sm, advisor = _board()
    sm.ingest(_obs(75.5, "ANIMATION", log_text="The opposing Kecleon used Shadow Sneakl"))
    sm.ingest(_obs(77, "ANIMATION", popups=[{"text": "Kecleon's Protean", "is_opponent": True}]))
    assert sm.opp_revealed_ability["kecleon"] == "Protean"
    assert not sm.opp_type_changes
    for t in (77.5, 78, 78.5, 79):
        sm.ingest(_obs(t, "ANIMATION", log_text="The opposing Kecleon transformed into the Ghost typel"))
    sm.ingest(_obs(136, "ANIMATION", log_text="The opposing Kecleon used Feintl"))
    assert sm.to_public_dict()["opp_actives"][1]["type_change"] == "ghost"

    # Preview row 0, physical opponent slot B. Check the observation consumed by the model.
    session = advisor._open_session(entry.packed_team)
    advisor._open_session = lambda packed: session
    assert advisor.recommend(sm, entry.packed_team, "TURN_DECISION")["ok"]
    features = dict(zip(champions_vgc_columns(), session.obs))
    assert features["foe0.type_ghost"] == 1 and features["foe0.type_normal"] == 0
    assert features["foe1.type_fire"] == 1

    bridge = SwitchDamageBridge(entry.path, entry.own_specs)
    try:
        def hit(move):
            return next(row for row in bridge.compute(sm)["outgoing"]
                        if row["target_id"] == "kecleon" and row["move_id"] == move)

        assert hit("bodypress")["immune"]
        assert hit("lastrespects")["effectiveness"] == 2
        view = build_helper_view(mem=sm, bridge=bridge, physical_screen="TURN_DECISION")
        assert view["battlers"]["opp_b"]["types"] == ["ghost"]
        sm.ingest(_obs(330, "ANIMATION", log_text="E7 withdrew Kecleonl"))
        assert not sm.opp_type_changes
        assert sm.opp_revealed_ability["kecleon"] == "Protean"
        # The same HP and slots must not reuse the Ghost damage cache.
        assert hit("bodypress")["effectiveness"] == 2
        assert hit("lastrespects")["immune"]
        view = build_helper_view(mem=sm, bridge=bridge, physical_screen="TURN_DECISION")
        assert [t.lower() for t in view["battlers"]["opp_b"]["types"]] == ["normal"]
    finally:
        bridge.close()


def test_type_change_is_sided_and_clears_on_faint_or_reset():
    _, sm, _ = _board()
    sm.ingest(_obs(20, "ANIMATION", log_text="The opposing Kecleon transformed into the Ghst type!"))
    assert not sm.opp_type_changes
    sm.ingest(_obs(22, "ANIMATION", log_text="Registeel transformed into the Ghost type!"))
    assert sm._own_is_ghost("registeel")
    sm.ingest(_obs(24, "ANIMATION", log_text="The opposing Kecleon transformed into the Dark type!"))
    assert sm.opp_type_changes == {"kecleon": "dark"}
    sm.ingest(_obs(26, "ANIMATION", log_text="The opposing Kecleon faintedl"))
    assert not sm.opp_type_changes
    assert sm.own_type_changes == {"registeel": "ghost"}
    sm.reset_battle()
    assert not sm.own_type_changes
