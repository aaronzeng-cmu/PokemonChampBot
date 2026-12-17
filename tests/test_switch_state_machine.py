"""Regression and contract tests for the single-owner Switch 1.3.0 battle state machine.

Covers the Dec 5 Switch vision roadmap requirements:
- Exact 2026-12-05 10:42 B2 T3 missing-A (64/99) & missing-B (1/51) slot dropouts
- Exact 2026-12-05 10:42 B1 T5 Froslass hp=None/None dropout after double-KO
- Opposite-slot missing, missing-then-restored crops, and unknown-initial pending gate
- Noisy single-frame HP rejection (15/151 vs green bar / same-turn spike)
- True faint & vacancy in Slot B (move ..., pass), Slot A (pass, move ...), and Opp A (target +2)
- Physical screen vs choice reason: voluntary party peek (B Back / alive actives) vs true FORCE_SWITCH & pivot
- Advice binding, expiry on ANIMATION/RESULTS/new battle, and dual checkpoint hashes
- Real Champions move PP tracking (dex-seeded + log-decremented + party-menu verified)
- Commander occupied-but-hidden slot (HIDDEN_COMMANDER)
"""
from __future__ import annotations

import json

from src.cv_bridge.switch_live_advisor import (
    DEFAULT_DEX_PATH,
    DEFAULT_TEAM_PATH,
    ROOT,
    SwitchPolicyAdvisor,
    load_own_team_from_export,
)
from src.cv_bridge.switch_state_machine import (
    FrameObservation,
    PartyRowObservation,
    SlotObservation,
    SwitchBattleStateMachine,
)


V2_CHECKPOINT = ROOT / "cluster_artifacts/md_tranche_v2_5m_85md_seed0/final.pt"


def _setup(checkpoint=None):
    specs, packed = load_own_team_from_export(DEFAULT_TEAM_PATH, DEFAULT_DEX_PATH)
    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))
    sm = SwitchBattleStateMachine(specs, dex)
    advisor = SwitchPolicyAdvisor(checkpoint) if checkpoint is not None else SwitchPolicyAdvisor()
    return specs, packed, dex, sm, advisor


def _obs(
    t_s: float,
    screen: str,
    *,
    own_a: SlotObservation | None = None,
    own_b: SlotObservation | None = None,
    opp_a: SlotObservation | None = None,
    opp_b: SlotObservation | None = None,
    tp_enemy: list[str] | None = None,
    tp_own_sel: list[str] | None = None,
    party_rows: list[PartyRowObservation] | None = None,
    party_has_back: bool = False,
    party_move_pp: dict[str, dict[str, tuple[int, int]]] | None = None,
    log_text: str | None = None,
    popups: list[dict] | None = None,
    field_banner: dict | None = None,
) -> FrameObservation:
    return FrameObservation(
        t_s=t_s,
        physical_screen=screen,
        state_confidence=1.0,
        template_match=f"test_{screen.lower()}",
        own_slots=(own_a, own_b),
        opp_slots=(opp_a, opp_b),
        tp_enemy_slots=tp_enemy,
        tp_own_selected=tp_own_sel,
        party_rows=party_rows or [],
        party_has_back_button=party_has_back,
        party_move_pp=party_move_pp or {},
        log_text=log_text,
        popups=popups or [],
        field_banner=field_banner,
    )


def _own(
    idx: int,
    sp: str = "unknown",
    hp: int | None = None,
    mx: int | None = None,
    *,
    raw_sp: str | None = None,
    name: str | None = None,
    conf: float = 1.0,
    bar_pct: float | None = None,
    card_present: bool = True,
) -> SlotObservation:
    return SlotObservation(
        slot_index=idx,
        side="own",
        species_id=sp,
        raw_species_id=raw_sp or sp,
        name=name if name is not None else (sp if sp != "unknown" else None),
        hp=hp,
        max_hp=mx,
        hp_percent=(100.0 * hp / mx) if (hp is not None and mx and mx > 0) else None,
        hp_bar_percent=bar_pct,
        hp_source="ally_fraction_ocr" if hp is not None else "unavailable",
        species_confidence=conf if sp != "unknown" else 0.0,
        species_confidence_kind="cnn_probability" if sp != "unknown" else "unavailable",
        card_present=card_present,
    )


def _opp(
    idx: int,
    sp: str = "unknown",
    pct: float | None = None,
    *,
    raw_sp: str | None = None,
    name: str | None = None,
    conf: float = 1.0,
    hp_source: str = "enemy_percent_ocr",
    card_present: bool = True,
    name_text: str | None = None,
) -> SlotObservation:
    return SlotObservation(
        slot_index=idx,
        side="opp",
        species_id=sp,
        raw_species_id=raw_sp or sp,
        name=name if name is not None else (sp if sp != "unknown" else None),
        hp=None,
        max_hp=None,
        hp_percent=pct,
        hp_bar_percent=pct,
        hp_source=hp_source if pct is not None else "unavailable",
        species_confidence=conf if sp != "unknown" else 0.0,
        species_confidence_kind="cnn_probability" if sp != "unknown" else "unavailable",
        card_present=card_present,
        name_text=name_text,
    )


def test_1042_b2_t3_missing_a_and_missing_b_and_noisy_hp_preserve_fixed_slots():
    """Exact Dec 5 10:42 Battle 2 Turn 3 audit regression:
    - Rillaboom 64/199 (Slot A) + Froslass 151/151 (Slot B) vs vacant Opp A + Meganium 100% (Opp B)
    - Slot B drops via OCR 1/51, then spikes noisy 15/151 against 100% bar
    - Slot A drops via OCR 64/99, then completely unknown crop
    - Both recover cleanly: physical indices [0,1] NEVER shift, ZERO fabricated pass,
      Meganium stays in physical Opp B (+2), and no duplicate/wrong recs are emitted.
    """
    _specs, packed, _dex, sm, advisor = _setup()

    # Team Preview + 3 opponent faints before Turn 3
    for t in (1.0, 2.0):
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=["meganium", "samurott", "houndstone", "emolga", "steelix", "hippowdon"], tp_own_sel=["rillaboom", "froslass", "sneasler", "regice"]))
    # Turn 1-2 setup + 3 opponent faints
    sm.ingest(_obs(10.0, "TURN_DECISION", own_a=_own(0, "rillaboom", 199, 199), own_b=_own(1, "froslass", 151, 151), opp_a=_opp(0, "houndstone", 100.0), opp_b=_opp(1, "emolga", 100.0)))
    sm.ingest(_obs(20.0, "ANIMATION", log_text="The opposing Houndstone fainted!"))
    sm.ingest(_obs(22.0, "ANIMATION", log_text="The opposing Emolga fainted!"))
    sm.ingest(_obs(24.0, "ANIMATION", log_text="The opposing Samurott fainted!"))
    sm.ingest(_obs(26.0, "ANIMATION", log_text="Froslass has Mega Evolved into Mega Froslass!"))

    # Turn 3 clean start: Rillaboom 64/199, Froslass 151/151 vs vacant Opp A, Meganium 100% in Opp B
    d0 = sm.ingest(_obs(
        700.0, "TURN_DECISION",
        own_a=_own(0, "rillaboom", 64, 199, bar_pct=32.0),
        own_b=_own(1, "froslass", 151, 151, raw_sp="froslassmega", bar_pct=100.0),
        opp_a=_opp(0, "unknown", None, card_present=False),
        opp_b=_opp(1, "meganium", 100.0),
    ))
    assert d0.advice_status == "ready"
    assert sm.own_slots[0].species_id == "rillaboom" and sm.own_slots[0].status == "OCCUPIED"
    assert sm.own_slots[1].species_id == "froslass" and sm.own_slots[1].status == "OCCUPIED"
    assert sm.opp_slots[0].status == "CONFIRMED_VACANT"
    assert sm.opp_slots[1].species_id == "meganium" and sm.opp_slots[1].status == "OCCUPIED"

    rec0 = advisor.recommend(sm, packed, "TURN_DECISION", top_k=3)
    assert rec0["ok"] is True
    assert "pass" not in rec0["top_command"]
    # Any targeted attack against sole right-hand Meganium MUST target +2 (never +1!)
    for cand in rec0["candidates"]:
        for part in cand["command"].split(","):
            toks = part.strip().split()
            if toks and toks[0] == "move" and len(toks) >= 3 and toks[2] in ("1", "+1"):
                raise AssertionError(f"Targeted vacant opp_a (+1) instead of opp_b (+2): {cand}")
    assert rec0["checkpoint_file_sha256"] and rec0["model_param_sha256"]

    # 1) Slot B OCR glitches to 1/51 (exact 10:42 v=699.75-703.25s failure!)
    sm.ingest(_obs(
        701.0, "TURN_DECISION",
        own_a=_own(0, "rillaboom", 64, 199, bar_pct=32.0),
        own_b=_own(1, "froslass", 1, 51, bar_pct=100.0),
        opp_a=_opp(0, "unknown", None, card_present=False),
        opp_b=_opp(1, "meganium", 100.0),
    ))
    assert sm.own_slots[0].species_id == "rillaboom"
    assert sm.own_slots[1].species_id == "froslass"
    assert sm.own_hp["froslass"] == (151, 151)

    # 2) Slot B noisy HP drop 15/151 against 100% green bar (exact 10:42 v=703.50/706.50s!)
    sm.ingest(_obs(
        703.5, "TURN_DECISION",
        own_a=_own(0, "rillaboom", 64, 199, bar_pct=32.0),
        own_b=_own(1, "froslass", 15, 151, bar_pct=100.0),
        opp_a=_opp(0, "unknown", None, card_present=False),
        opp_b=_opp(1, "meganium", 100.0),
    ))
    assert sm.own_hp["froslass"] == (151, 151)

    # 3) Slot A OCR glitches to 64/99 (exact 10:42 v=706.00s failure!)
    sm.ingest(_obs(
        706.0, "TURN_DECISION",
        own_a=_own(0, "rillaboom", 64, 99, bar_pct=32.0),
        own_b=_own(1, "froslass", 151, 151, bar_pct=100.0),
        opp_a=_opp(0, "unknown", None, card_present=False),
        opp_b=_opp(1, "meganium", 100.0),
    ))
    assert sm.own_slots[0].species_id == "rillaboom"
    assert sm.own_slots[1].species_id == "froslass"
    assert sm.own_hp["rillaboom"] == (64, 199)

    # 4) Complete transient Slot A occlusion (unknown crop!) -> MUST stay OCCLUDED at index 0, never collapse!
    sm.own_boosts["rillaboom"] = {"atk": -1}
    sm.ingest(_obs(
        706.4, "TURN_DECISION",
        own_a=_own(0, "unknown", None, None, card_present=False),
        own_b=_own(1, "froslass", 151, 151, bar_pct=100.0),
        opp_a=_opp(0, "unknown", None, card_present=False),
        opp_b=_opp(1, "meganium", 100.0),
    ))
    assert sm.own_slots[0].species_id == "rillaboom" and sm.own_slots[0].status == "OCCLUDED"
    assert sm.own_slots[1].species_id == "froslass" and sm.own_slots[1].status == "OCCUPIED"
    assert sm.own_boosts["rillaboom"] == {"atk": -1}
    rec_occ = advisor.recommend(sm, packed, "TURN_DECISION", top_k=3)
    assert rec_occ["ok"] is True and "pass" not in rec_occ["top_command"]

    # 5) Slot A recovers cleanly
    sm.ingest(_obs(
        706.8, "TURN_DECISION",
        own_a=_own(0, "rillaboom", 64, 199, bar_pct=32.0),
        own_b=_own(1, "froslass", 151, 151, bar_pct=100.0),
        opp_a=_opp(0, "unknown", None, card_present=False),
        opp_b=_opp(1, "meganium", 100.0),
    ))
    assert sm.own_slots[0].status == "OCCUPIED" and sm.own_slots[0].species_id == "rillaboom"
    assert sm.own_slots[1].status == "OCCUPIED" and sm.own_slots[1].species_id == "froslass"


def test_b1_t5_post_double_ko_hp_none_and_uninitialized_pending_gate():
    """Exact 10:42 Battle 1 Turn 5 regression:
    - After double KO of Primarina+Rillaboom, Froslass enters Slot A with CNN=1.00 + nameplate
      but hp=None/None -> MUST resolve immediately as [froslass, sneasler], never [sneasler]+pass!
    - If Slot A is genuinely unknown (CNN=0, name=None) with 2 allies still alive -> MUST gate
      as advice_status='pending' rather than fabricating a 1-slot pass command.
    """
    _specs, packed, _dex, sm, advisor = _setup()
    for t in (1.0, 2.0):
        d_tp = sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=["steelix", "tyranitar", "indeedeef", "hatterene", "heatran", "sneasler"], tp_own_sel=["sneasler", "froslass", "rillaboom", "primarina"]))
    assert d_tp.advice_status == "ready"
    # Battle-intro ANIMATION after TEAM_PREVIEW expires preview advice immediately
    d_intro = sm.ingest(_obs(5.0, "ANIMATION"))
    assert d_intro.advice_status == "expired" and d_intro.clear_advice is True
    sm.ingest(_obs(10.0, "TURN_DECISION", own_a=_own(0, "primarina", 87, 187), own_b=_own(1, "rillaboom", 152, 199), opp_a=_opp(0, "hatterene", 84.0), opp_b=_opp(1, "tyranitar", 100.0)))
    # Double KO -> forced switch party screen
    sm.ingest(_obs(
        20.0, "PARTY_SCREEN",
        party_rows=[
            PartyRowObservation(1, "primarina", 0, 187),
            PartyRowObservation(2, "rillaboom", 0, 199),
            PartyRowObservation(3, "froslass", 142, 151),
            PartyRowObservation(4, "sneasler", 176, 176),
        ],
        party_has_back=False,
    ))
    assert sm.choice_reason == "FORCE_SWITCH"

    # Case A: Slot A genuinely unreadable after double KO (both slots were fainted) -> PENDING, never pass!
    dec_pending = sm.ingest(_obs(
        35.0, "TURN_DECISION",
        own_a=_own(0, "unknown", None, None, card_present=True),
        own_b=_own(1, "sneasler", 176, 176),
        opp_a=_opp(0, "hatterene", 68.0),
        opp_b=_opp(1, "heatran", 100.0),
    ))
    assert dec_pending.advice_status == "pending"
    assert "ally" in (dec_pending.pending_reason or "")

    # Case B: Froslass reads CNN=1.00 + nameplate with hp=None/None -> resolves immediately preserving 142/151!
    dec_ok = sm.ingest(_obs(
        36.0, "TURN_DECISION",
        own_a=_own(0, "froslass", None, None, raw_sp="froslassmega", name="froslass", conf=1.0),
        own_b=_own(1, "sneasler", 176, 176),
        opp_a=_opp(0, "hatterene", 68.0),
        opp_b=_opp(1, "heatran", 100.0),
    ))
    assert dec_ok.advice_status == "ready"
    assert sm.own_slots[0].species_id == "froslass"
    assert sm.own_slots[1].species_id == "sneasler"
    assert sm.own_hp["froslass"] == (142, 151)
    rec = advisor.recommend(sm, packed, "TURN_DECISION", top_k=3)
    assert rec["ok"] is True and "pass" not in rec["top_command"]


def test_true_vacancies_in_slot_b_and_slot_a():
    """Confirm true 1v2 vacancies work cleanly in BOTH Slot B (move, pass) and Slot A (pass, move)."""
    _specs, packed, _dex, sm, advisor = _setup()
    for t in (1.0, 2.0):
        d_tp = sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=["steelix", "tyranitar", "indeedeef", "hatterene", "heatran", "sneasler"], tp_own_sel=["sneasler", "froslass", "rillaboom", "primarina"]))
    assert d_tp.advice_status == "ready"
    # Battle-intro ANIMATION after TEAM_PREVIEW expires preview advice immediately
    d_intro = sm.ingest(_obs(5.0, "ANIMATION"))
    assert d_intro.advice_status == "expired" and d_intro.clear_advice is True
    sm.own_fainted.update({"primarina", "rillaboom", "sneasler"})
    sm.own_hp["primarina"] = (0, 187)
    sm.own_hp["rillaboom"] = (0, 199)
    sm.own_hp["sneasler"] = (0, 176)

    # Slot B truly vacant (like 10:42 B1 T6): Froslass 26/151 in Slot A, dark empty floor in Slot B
    dec_b = sm.ingest(_obs(
        50.0, "TURN_DECISION",
        own_a=_own(0, "froslass", 26, 151, raw_sp="froslassmega"),
        own_b=_own(1, "unknown", None, None, card_present=False),
        opp_a=_opp(0, "heatran", 100.0),
        opp_b=_opp(1, "tyranitar", 100.0),
    ))
    assert dec_b.advice_status == "ready"
    assert sm.own_slots[0].status == "OCCUPIED" and sm.own_slots[0].species_id == "froslass"
    assert sm.own_slots[1].status == "CONFIRMED_VACANT"
    rec_b = advisor.recommend(sm, packed, "TURN_DECISION", top_k=3)
    assert rec_b["ok"] is True and rec_b["top_command"].endswith(", pass")

    # Slot A truly vacant, Slot B sole survivor: pass, move ...
    sm.reset_battle()
    for t in (100.0, 101.0):
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=["steelix", "tyranitar", "indeedeef", "hatterene", "heatran", "sneasler"], tp_own_sel=["sneasler", "froslass", "rillaboom", "primarina"]))
    sm.own_fainted.update({"primarina", "rillaboom", "sneasler"})
    sm.own_hp["primarina"] = (0, 187)
    sm.own_hp["rillaboom"] = (0, 199)
    sm.own_hp["sneasler"] = (0, 176)
    dec_a = sm.ingest(_obs(
        150.0, "TURN_DECISION",
        own_a=_own(0, "unknown", None, None, card_present=False),
        own_b=_own(1, "froslass", 26, 151, raw_sp="froslassmega"),
        opp_a=_opp(0, "heatran", 100.0),
        opp_b=_opp(1, "tyranitar", 100.0),
    ))
    assert dec_a.advice_status == "ready"
    assert sm.own_slots[0].status == "CONFIRMED_VACANT"
    assert sm.own_slots[1].status == "OCCUPIED" and sm.own_slots[1].species_id == "froslass"
    rec_a = advisor.recommend(sm, packed, "TURN_DECISION", top_k=3)
    assert rec_a["ok"] is True and rec_a["top_command"].startswith("pass, ")


def test_missing_hp_fallback_and_unchanged_play_refresh(monkeypatch):
    import numpy as np
    from src.cv_bridge import ocr_utils
    from src.cv_bridge.switch_state_machine import refresh_decision_evidence
    from types import SimpleNamespace

    _, _, _, sm, _ = _setup()
    frame = np.zeros((32, 200, 3), dtype=np.uint8)
    monkeypatch.setattr(ocr_utils, "_read_text", lambda *a, **kw: "2021202")
    assert ocr_utils.parse_hp_text(frame, None, scale=1, require_fraction=True) == (202, 202)
    monkeypatch.setattr(ocr_utils, "_read_text", lambda *a, **kw: "202")
    assert ocr_utils.parse_hp_text(frame, None, scale=1, require_fraction=True) is None
    obs = _obs(1, "TURN_DECISION", own_a=_own(0, "sneasler"), own_b=_own(1, "froslass", 151, 151),
               opp_a=_opp(0, "hatterene", 100), opp_b=_opp(1, "indeedeef", 100))
    assert sm.ingest(obs).pending_reason == "waiting_for_own_hp_read"
    assert sm.to_public_dict()["own_slots"][0]["hp_carried"]
    perc = SimpleNamespace(read_missing_ally_fraction=lambda img, i: (176, 176))
    snap = sm.ingest(refresh_decision_evidence(perc, frame, obs))
    assert snap.should_recommend and not sm.to_public_dict()["own_slots"][0]["hp_carried"]
    rec = dict(top_command="move 1 1, move 2 2", top_human="first play")
    assert sm.classify_publication(snap, rec) == snap
    same = rec.copy()
    assert sm.classify_publication(snap, same).revision_reason == "evidence_refresh"
    assert same["evidence_refresh"]
    changed = dict(rec, top_command="move 1 2, move 2 2")
    assert sm.classify_publication(snap, changed) == snap
    sm.turn += 1
    assert sm.classify_publication(snap, changed) == snap


def test_confirmation_expires_advice_but_navigation_keeps_it():
    from dataclasses import replace

    _, _, _, sm, _ = _setup()
    start = _obs(10, "TURN_DECISION", own_a=_own(0, "sneasler", 176, 176),
                 own_b=_own(1, "froslass", 151, 151), opp_a=_opp(0, "hatterene", 100),
                 opp_b=_opp(1, "indeedeef", 100))
    assert sm.ingest(start).should_recommend
    assert sm.ingest(_obs(10.3, "ANIMATION")).advice_status == "ready"
    assert not sm.ingest(_obs(10.5, "MOVE_SELECTION")).should_recommend
    confirmed = sm.ingest(replace(_obs(10.7, "ANIMATION"), communicating=True))
    assert confirmed.clear_advice and confirmed.advice_status == "expired"
    assert sm.ingest(_obs(10.9, "TARGET_SELECTION")).advice_status == "expired"
    assert sm.ingest(replace(start, t_s=15)).turn == 2


def test_voluntary_party_screen_vs_force_switch_and_advice_expiry_and_pp_tracking():
    """Verify physical screen vs choice_reason, advice expiry on ANIMATION/RESULTS, and real PP."""
    _specs, packed, _dex, sm, advisor = _setup()
    for t in (1.0, 2.0):
        d_tp = sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=["steelix", "tyranitar", "indeedeef", "hatterene", "heatran", "sneasler"], tp_own_sel=["sneasler", "froslass", "rillaboom", "primarina"]))
    assert d_tp.advice_status == "ready"
    # Battle-intro ANIMATION after TEAM_PREVIEW expires preview advice immediately
    d_intro = sm.ingest(_obs(5.0, "ANIMATION"))
    assert d_intro.advice_status == "expired" and d_intro.clear_advice is True

    # Turn 1 active
    d1 = sm.ingest(_obs(10.0, "TURN_DECISION", own_a=_own(0, "sneasler", 176, 176), own_b=_own(1, "froslass", 151, 151), opp_a=_opp(0, "hatterene", 100.0), opp_b=_opp(1, "indeedeef", 100.0)))
    assert d1.choice_reason == "TURN_DECISION" and d1.advice_status == "ready"
    rev1 = d1.decision_rev

    # Player opens voluntary PARTY_SCREEN (B Back visible, both actives alive) -> NOT FORCE_SWITCH!
    d_vol = sm.ingest(_obs(
        13.0, "PARTY_SCREEN",
        party_rows=[
            PartyRowObservation(1, "sneasler", 176, 176),
            PartyRowObservation(2, "froslass", 151, 151),
            PartyRowObservation(3, "rillaboom", 199, 199),
            PartyRowObservation(4, "primarina", 187, 187),
        ],
        party_has_back=True,
        party_move_pp={"sneasler": {"direclaw": (15, 16), "closecombat": (8, 8), "rockslide": (12, 12), "fakeout": (12, 12)}},
    ))
    assert d_vol.choice_reason == "VOLUNTARY_SWITCH_MENU"
    assert d_vol.decision_rev == rev1
    assert sm.own_move_pp["sneasler"]["direclaw"] == (15, 16)
    assert sm.own_move_pp_provenance["sneasler"]["direclaw"] == "menu_verified"

    # Canceling back to COMMAND_MENU after 4.0s stays on the SAME turn & decision_rev (no duplicate rec!)
    d_back = sm.ingest(_obs(17.0, "TURN_DECISION", own_a=_own(0, "sneasler", 176, 176), own_b=_own(1, "froslass", 151, 151), opp_a=_opp(0, "hatterene", 100.0), opp_b=_opp(1, "indeedeef", 100.0)))
    assert sm.turn == 1
    assert d_back.decision_rev == rev1

    # Turn executes (ANIMATION) -> advice EXPIRES! And Dire Claw PP decrements 15 -> 14 on log!
    d_anim = sm.ingest(_obs(20.0, "ANIMATION", log_text="Sneasler used Dire Clawl"))
    assert d_anim.advice_status == "expired"
    assert sm.own_move_pp["sneasler"]["direclaw"] == (14, 16)

    # Zero-PP move is disabled cleanly in policy request
    sm.own_move_pp["sneasler"]["closecombat"] = (0, 8)
    d2 = sm.ingest(_obs(30.0, "TURN_DECISION", own_a=_own(0, "sneasler", 176, 176), own_b=_own(1, "froslass", 151, 151), opp_a=_opp(0, "hatterene", 100.0), opp_b=_opp(1, "indeedeef", 57.0)))
    assert d2.decision_rev > rev1
    rec2 = advisor.recommend(sm, packed, "TURN_DECISION", top_k=10)
    assert rec2["ok"] is True
    for c in rec2["candidates"]:
        assert "Close Combat" not in c["human"].split("|")[0]

    # RESULTS clears advice and marks battle over; next TEAM_PREVIEW resets cleanly
    d_res = sm.ingest(_obs(60.0, "RESULTS"))
    assert d_res.advice_status == "expired" and sm.battle_over is True
    d_next = sm.ingest(_obs(90.0, "TEAM_PREVIEW", tp_enemy=["meganium", "samurott", "houndstone", "emolga", "steelix", "hippowdon"]))
    assert sm.battle_index == 2 and sm.battle_over is False and sm.own_mega_used is False


def test_commander_hidden_slot_status_preserved():
    """Verify Tatsugiri Commander marks opponent slot as HIDDEN_COMMANDER (occupied-but-hidden)."""
    _specs, _packed, _dex, sm, _advisor = _setup()
    for t in (1.0, 2.0):
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=["dondozo", "tatsugiri", "flamigo", "chi-yu", "incineroar", "rillaboom"], tp_own_sel=["sneasler", "froslass", "rillaboom", "primarina"]))
    sm.ingest(_obs(10.0, "TURN_DECISION", own_a=_own(0, "sneasler", 176, 176), own_b=_own(1, "froslass", 151, 151), opp_a=_opp(0, "dondozo", 100.0), opp_b=_opp(1, "tatsugiri", 100.0)))
    sm.ingest(_obs(12.0, "ANIMATION", log_text="The opposing Tatsugiri went inside the opposing Dondozo's mouth!", popups=[{"text": "Tatsugiri's Commander", "is_opponent": True, "key": "r:cmd"}]))
    assert sm.opp_slots[1].status == "HIDDEN_COMMANDER"
    assert sm.opp_slots[1].species_id == "tatsugiri"
    # Even when opp_slot_b card disappears on the next TURN_DECISION, it stays HIDDEN_COMMANDER (not CONFIRMED_VACANT!)
    sm.ingest(_obs(16.0, "TURN_DECISION", own_a=_own(0, "sneasler", 176, 176), own_b=_own(1, "froslass", 151, 151), opp_a=_opp(0, "dondozo", 100.0), opp_b=_opp(1, "unknown", None, card_present=False)))
    assert sm.opp_slots[1].status == "HIDDEN_COMMANDER"


def test_legacy_vs_state_machine_1042_missing_a_reproduction_and_pivot_force_switch():
    """Directly prove legacy SwitchBattleMemory reproduces the Dec 5 10:42 missing-A collapse
    to [froslass] -> 'move ..., pass', while SwitchBattleStateMachine stays fixed-slot, plus
    verify ally pivot move (U-turn) triggers FORCE_SWITCH even when all allies have >0 HP."""
    from src.cv_bridge.switch_live_advisor import SwitchBattleMemory

    specs, packed, dex, sm, advisor = _setup()
    legacy = SwitchBattleMemory(specs, dex)

    # Seed identical Turn 3 board on both legacy and candidate
    enemy = ["meganium", "samurott", "houndstone", "emolga", "steelix", "hippowdon"]
    for t in (1.0, 2.0):
        legacy.update_teampreview(t, enemy)
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=enemy, tp_own_sel=["rillaboom", "froslass", "sneasler", "regice"]))
    legacy.update_teampreview_own_selections(2.0, ["rillaboom", "froslass", "sneasler", "regice"])
    for fnt in ("samurott", "houndstone", "emolga"):
        legacy.opp_fainted.add(fnt)
        sm.opp_fainted.add(fnt)

    clean_ocr = {
        "player_slot_a": {"species_id": "rillaboom", "raw_species_id": "rillaboom", "hp": 64, "max_hp": 199, "name": "rillaboom"},
        "player_slot_b": {"species_id": "froslass", "raw_species_id": "froslassmega", "hp": 151, "max_hp": 151, "name": "froslass"},
        "opp_slot_a": {"species_id": "unknown", "hp_percent": None},
        "opp_slot_b": {"species_id": "meganium", "raw_species_id": "meganium", "hp_percent": 100.0},
    }
    legacy.update_active_slots(700.0, "TURN_DECISION", clean_ocr)
    sm.ingest(_obs(700.0, "TURN_DECISION", own_a=_own(0, "rillaboom", 64, 199), own_b=_own(1, "froslass", 151, 151, raw_sp="froslassmega"), opp_a=_opp(0, "unknown", None, card_present=False), opp_b=_opp(1, "meganium", 100.0)))

    # Missing-A OCR glitch (64/99) -> legacy collapses to ['froslass'] and fabricates ', pass'!
    missing_a_ocr = dict(clean_ocr, player_slot_a={"species_id": "rillaboom", "raw_species_id": "rillaboom", "hp": 64, "max_hp": 99, "name": "rillaboom"})
    legacy.update_active_slots(706.0, "TURN_DECISION", missing_a_ocr)
    assert legacy.own_actives == ["froslass"]
    leg_rec = advisor.recommend(legacy, packed, "TURN_DECISION", top_k=3)
    assert leg_rec["ok"] is True and leg_rec["top_command"].endswith(", pass")

    # Candidate stays fixed-slot [rillaboom, froslass] with ZERO fabricated pass!
    sm.ingest(_obs(706.0, "TURN_DECISION", own_a=_own(0, "rillaboom", 64, 99), own_b=_own(1, "froslass", 151, 151), opp_a=_opp(0, "unknown", None, card_present=False), opp_b=_opp(1, "meganium", 100.0)))
    assert [s.species_id for s in sm.own_slots] == ["rillaboom", "froslass"]
    sm_rec = advisor.recommend(sm, packed, "TURN_DECISION", top_k=3)
    assert sm_rec["ok"] is True and "pass" not in sm_rec["top_command"]

    # Synthetic pivot-move replacement (Flip Turn / U-turn) with alive allies & no B Back -> FORCE_SWITCH!
    sm._pending_pivot_species.add("rillaboom")
    d_piv = sm.ingest(_obs(
        720.0, "PARTY_SCREEN",
        party_rows=[
            PartyRowObservation(1, "rillaboom", 64, 199),
            PartyRowObservation(2, "froslass", 151, 151),
            PartyRowObservation(3, "sneasler", 176, 176),
            PartyRowObservation(4, "regice", 187, 187),
        ],
        party_has_back=False,
    ))
    assert d_piv.choice_reason == "FORCE_SWITCH" and d_piv.should_recommend is True
    piv_rec = advisor.recommend(sm, packed, "FORCE_SWITCH", top_k=3)
    assert piv_rec["ok"] is True and "Switch in:" in piv_rec["top_human"]


def test_dec6_wrong_bench_on_midturn_switch_force_switch():
    """Reproduce Dec 6 Turn 4 FORCE_SWITCH where Sneasler switched in mid-turn (row 4 white card)
    and Froslass moved to bench (row 2 purple card) while Heatran fainted (row 1 0/197)."""
    _specs, packed, _dex, sm, advisor = _setup()
    enemy = ["sneasler", "heatran", "rillaboom", "salamence", "raichu", "primarina"]
    for t in (1.0, 2.0):
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=enemy, tp_own_sel=["sneasler", "froslass", "rillaboom", "heatran"]))
    # Turn 4 prior to mid-turn switch: Heatran (Slot A) + Froslass (Slot B)
    sm.ingest(_obs(
        300.0, "TURN_DECISION",
        own_a=_own(0, "heatran", 13, 197),
        own_b=_own(1, "froslass", 151, 151, raw_sp="froslassmega"),
        opp_a=_opp(0, "sneasler", 49.0),
        opp_b=_opp(1, "heatran", 93.0),
    ))
    # FORCE_SWITCH opens: Row 1 Heatran 0/197 (fainted), Row 2 Froslass 151/151 (purple bench),
    # Row 3 Rillaboom 199/199 (purple bench), Row 4 Sneasler 51/176 (WHITE active card!)
    d_fs = sm.ingest(FrameObservation(
        t_s=340.0,
        physical_screen="PARTY_SCREEN",
        state_confidence=0.99,
        template_match="force_switch_switch",
        party_rows=[
            PartyRowObservation(1, "heatran", 0, 197, is_active_card=False),
            PartyRowObservation(2, "froslass", 151, 151, is_active_card=False),
            PartyRowObservation(3, "rillaboom", 199, 199, is_active_card=False),
            PartyRowObservation(4, "sneasler", 51, 176, is_active_card=True),
        ],
        party_has_back_button=False,
        party_opp_fainted_indices=[2, 3],  # Rillaboom 0%, Salamence 0%
    ))
    assert d_fs.choice_reason == "FORCE_SWITCH" and d_fs.should_recommend is True
    assert [s.species_id for s in sm.own_slots] == ["heatran", "sneasler"]
    assert "salamence" in sm.opp_fainted and "rillaboom" in sm.opp_fainted
    rec = advisor.recommend(sm, packed, "FORCE_SWITCH", top_k=3)
    assert rec["ok"] is True
    for c in rec["candidates"]:
        assert "Switch in: Sneasler" not in c["human"]
        assert ("Froslass" in c["human"]) or ("Rillaboom" in c["human"])


def test_dec6_aurora_veil_blocked_without_snow_and_snowscape_protocol():
    """Verify Aurora Veil is never recommended without Snow after Mega, Snowscape weather is
    encoded properly for pikapro 0.3.0, and Champions Protect max PP is 8."""
    from src.cv_bridge.switch_state_machine import champions_max_pp

    assert champions_max_pp(10, "protect") == 8
    assert champions_max_pp(10, "fakeout") == 12

    _specs, packed, _dex, sm, advisor = _setup()
    enemy = ["sneasler", "heatran", "rillaboom", "salamence", "raichu", "primarina"]
    for t in (1.0, 2.0):
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=enemy, tp_own_sel=["sneasler", "froslass", "rillaboom", "heatran"]))
    sm.own_mega_used = True
    sm.own_mega_species = "froslassmega"
    sm.own_fainted.update({"sneasler", "heatran"})
    sm.own_hp["sneasler"] = (0, 176)
    sm.own_hp["heatran"] = (0, 197)
    sm.opp_fainted.update({"sneasler", "rillaboom", "salamence"})
    sm.weather = None
    sm.terrain = "Grassy Terrain"
    sm.ingest(_obs(
        540.0, "TURN_DECISION",
        own_a=_own(0, "froslass", 151, 151, raw_sp="froslassmega"),
        own_b=_own(1, "rillaboom", 199, 199),
        opp_a=_opp(0, "unknown", None, card_present=False),
        opp_b=_opp(1, "heatran", 100.0),
    ))
    rec_no_snow = advisor.recommend(sm, packed, "TURN_DECISION", top_k=5)
    assert rec_no_snow["ok"] is True
    for c in rec_no_snow["candidates"]:
        assert "Aurora Veil" not in c["human"]

    # Manual override: toggle Snow ON -> Aurora Veil becomes legal again & Snowscape sets field.weather_snow!
    snap_snow = sm.apply_manual_override({"action": "set_field", "weather": "Snow"}, t_s=541.0)
    assert snap_snow.should_recommend is True and sm.weather == "Snow"
    rec_snow = advisor.recommend(sm, packed, "TURN_DECISION", top_k=5)
    assert rec_snow["ok"] is True
    assert any("Aurora Veil" in c["human"] for c in rec_snow["candidates"])


def test_dec6_nicknamed_opp_faint_menu_fade_and_hp_jitter_suppression():
    """Verify nicknamed opponent faint matching, sub-0.85s menu fade non-expiry, and opp HP jitter guard."""
    _specs, _packed, _dex, sm, _advisor = _setup()
    enemy = ["sneasler", "heatran", "rillaboom", "salamence", "raichu", "primarina"]
    for t in (1.0, 2.0):
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=enemy, tp_own_sel=["sneasler", "froslass", "rillaboom", "heatran"]))
    d1 = sm.ingest(_obs(
        100.0, "TURN_DECISION",
        own_a=_own(0, "sneasler", 176, 176),
        own_b=_own(1, "froslass", 151, 151),
        opp_a=_opp(0, "rillaboom", 100.0),
        opp_b=_opp(1, "salamence", 100.0),
    ))
    assert d1.advice_status == "ready"

    # Brief 0.33s menu fade ANIMATION (no battle log) when opening FIGHT -> must NOT expire advice!
    d_fade = sm.ingest(_obs(100.33, "ANIMATION"))
    assert d_fade.advice_status == "ready" and d_fade.clear_advice is False
    d_mv = sm.ingest(_obs(100.66, "MOVE_SELECTION"))
    assert d_mv.advice_status == "ready"

    # Real battle animation (>1.0s + battle log with nicknamed Salamence "Sally") -> expires & marks pending faint
    d_anim = sm.ingest(_obs(105.0, "ANIMATION", log_text="The opposing Sally fainted!"))
    assert d_anim.advice_status == "expired" and d_anim.clear_advice is True

    # Next turn: Heatran replaced Salamence -> Salamence confirmed fainted automatically!
    d2 = sm.ingest(_obs(
        120.0, "TURN_DECISION",
        own_a=_own(0, "sneasler", 176, 176),
        own_b=_own(1, "froslass", 151, 151, raw_sp="froslassmega"),
        opp_a=_opp(0, "rillaboom", 21.0),
        opp_b=_opp(1, "heatran", 96.0),
    ))
    assert "salamence" in sm.opp_fainted
    rev2 = d2.decision_rev

    # Same-turn Heatran HP jitter 96% -> 100% -> 96% must NOT spam new decision revisions!
    d2_jit1 = sm.ingest(_obs(
        120.4, "TURN_DECISION",
        own_a=_own(0, "sneasler", 176, 176),
        own_b=_own(1, "froslass", 151, 151, raw_sp="froslassmega"),
        opp_a=_opp(0, "rillaboom", 21.0),
        opp_b=_opp(1, "heatran", 100.0),
    ))
    assert d2_jit1.should_recommend is False and d2_jit1.decision_rev == rev2


def test_manual_overrides_sticky_and_http_api():
    """Verify sticky manual overrides survive CV polling, reset on new battle, and work over HTTP."""
    import json
    import urllib.request
    from scripts.run_switch_live_advisor import SharedAdvisorState, build_override_catalog, start_web_server

    specs, packed, dex, sm, advisor = _setup()
    enemy = ["sneasler", "heatran", "rillaboom", "salamence", "raichu", "primarina"]
    for t in (1.0, 2.0):
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=enemy, tp_own_sel=["sneasler", "froslass", "rillaboom", "heatran"]))
    sm.ingest(_obs(
        10.0, "TURN_DECISION",
        own_a=_own(0, "sneasler", 176, 176),
        own_b=_own(1, "froslass", 151, 151),
        opp_a=_opp(0, "rillaboom", 100.0),
        opp_b=_opp(1, "salamence", 100.0),
    ))

    # Override weather to Snow, Trick Room ON, Opp B boost SpA +2, Opp B item Weakness Policy
    sm.apply_manual_override({"action": "set_field", "weather": "Snow"}, t_s=11.0)
    sm.apply_manual_override({"action": "set_field", "trick_room": True}, t_s=11.1)
    sm.apply_manual_override({"action": "set_opp_boost", "species_id": "salamence", "stat": "spa", "delta": 2}, t_s=11.2)
    sm.apply_manual_override({"action": "set_opp_meta", "species_id": "salamence", "item": "Weakness Policy"}, t_s=11.3)

    # Subsequent CV frame with NO banner must NOT wipe pinned manual overrides!
    sm.ingest(_obs(
        12.0, "TURN_DECISION",
        own_a=_own(0, "sneasler", 176, 176),
        own_b=_own(1, "froslass", 151, 151),
        opp_a=_opp(0, "rillaboom", 100.0),
        opp_b=_opp(1, "salamence", 100.0),
    ))
    assert sm.weather == "Snow" and sm.trick_room is True
    assert sm.opp_boosts["salamence"]["spa"] == 2
    assert sm.opp_revealed_item["salamence"] == "Weakness Policy"

    # Clear single override and test HTTP /api/catalog + POST /api/override
    shared = SharedAdvisorState("test", "v2", None)
    shared.update(memory=sm.to_public_dict())

    def _handler(payload):
        snap = sm.apply_manual_override(payload, t_s=13.0)
        rec = advisor.recommend(sm, packed, snap.recommend_phase or "TURN_DECISION", top_k=3) if snap.should_recommend else None
        shared.update(recommendation=rec, memory=sm.to_public_dict(), decision_rev=snap.decision_rev)
        return {"ok": True, "state": json.loads(shared.get_json().decode("utf-8"))}

    cat_bytes = json.dumps(build_override_catalog(dex, specs)).encode("utf-8")
    srv = start_web_server(shared, "127.0.0.1", 0, catalog_bytes=cat_bytes, override_handler=_handler)
    try:
        port = srv.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/catalog", timeout=5) as resp:
            cat = json.loads(resp.read().decode("utf-8"))
        assert len(cat["species"]) >= 200 and len(cat["own_team"]) == 6

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/override",
            data=json.dumps({"action": "set_field", "terrain": "Psychic Terrain"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        assert body["ok"] is True
        assert body["state"]["memory"]["terrain"] == "Psychic Terrain"
        assert body["state"]["recommendation"]["ok"] is True
    finally:
        srv.shutdown()

    # Clear all & verify new battle reset clears manual_overrides
    sm.apply_manual_override({"action": "clear_override", "key": "all"}, t_s=14.0)
    assert sm.manual_overrides == {}


def test_dec6_0337_make_it_rain_harshly_fell_and_nicknamed_psychic_seed() -> None:
    """Regression for Dec 6 03:37 live battle:
    1. 'harshly felll' (Make It Rain, adverb before verb + EasyOCR trailing 'l') applies -2 SpA, not -1.
    2. Opponent nicknames ('dumb_cat' -> sneasler, 'deedee' -> indeedeef) auto-bind from send-out logs
       against active slots, parse '_' in popups ('dumb_cat's Psychic Seed'), trigger Terrain Seed SpD +1
       without double-counting when the matching battle log arrives, reveal nicknamed moves, and match faints.
    3. Single-frame upward opponent HP spikes (68% -> 100%) on the same turn are suppressed.
    """
    _specs, _packed, _dex, sm, _advisor = _setup()
    sm.update_teampreview(1.0, ["indeedee", "sneasler", "gholdengo", "gardevoir", "chandelure", "hydreigon"])
    sm.update_teampreview_own_selections(2.0, ["froslass", "regice", "ninetalesalola", "heatran"])

    # Turn 1 send-out log with nicknamed Sneasler ("dumb_cat") + un-nicknamed Gholdengo
    sm.ingest(_obs(10.0, "ANIMATION", log_text="XDDDOOZ sent out dumb_cat and Gholdengol"))
    sm.ingest(_obs(
        15.0,
        "TURN_DECISION",
        own_a=_own(0, "froslass", 145, 145),
        own_b=_own(1, "ninetalesalola", 159, 159),
        opp_a=_opp(0, "gholdengo", 100.0),
        opp_b=_opp(1, "sneasler", 100.0),
        field_banner={"kind": "weather", "name": "Snow"},
    ))
    assert sm.opp_nickname_map.get("dumbcat") == "sneasler"

    # Turn 1 animations: nicknamed Rock Tomb reveal + EasyOCR "telll" Speed drop + Make It Rain (-2 SpA)
    sm.ingest(_obs(20.0, "ANIMATION", log_text="The opposing dumb_cat used Rock Tombl"))
    assert "Rock Tomb" in sm.opp_revealed_moves.get("sneasler", [])
    sm.ingest(_obs(21.0, "ANIMATION", log_text="Froslass's Speed telll"))
    assert sm.own_boosts.get("froslass", {}).get("spe") == -1

    sm.ingest(_obs(22.0, "ANIMATION", log_text="The opposing Gholdengos Sp. Atk harshly felll"))
    assert sm.opp_boosts.get("gholdengo", {}).get("spa") == -2

    # Also verify sharply rose (+2), severely fell (-3), drastically rose (+3)
    sm.update_log_and_popups(23.0, "The opposing Gholdengo's Speed sharply rosel", [])
    assert sm.opp_boosts.get("gholdengo", {}).get("spe") == 2
    sm.update_log_and_popups(29.0, "The opposing Gholdengo's Defense severely fell!", [])
    assert sm.opp_boosts.get("gholdengo", {}).get("def") == -3

    # Turn 3 -> 4: Psychic Surge Indeedee ("deedee") switches in, triggering dumb_cat's Psychic Seed (+1 SpD)
    sm.ingest(_obs(40.0, "ANIMATION", log_text="XDDDOOZ sent out deedeel"))
    sm.ingest(_obs(
        41.0,
        "ANIMATION",
        log_text="The opposing dumb_cat's Sp. Def rosel",
        popups=[{"is_opponent": True, "text": "dumb_cat's Psychic Seed"}],
    ))
    assert sm.opp_revealed_item.get("sneasler") == "Psychic Seed"
    assert sm.opp_boosts.get("sneasler", {}).get("spd") == 1  # deduped between popup & log!

    # Turn 4 decision: Indeedee-F occupies Slot A while Sneasler stays Slot B (at 68% HP)
    sm.ingest(_obs(
        45.0,
        "TURN_DECISION",
        own_a=_own(0, "froslass", 145, 145),
        own_b=_own(1, "regice", 187, 187),
        opp_a=_opp(0, "indeedeef", 100.0),
        opp_b=_opp(1, "sneasler", 68.0),
        field_banner={"kind": "terrain", "name": "Psychic Terrain"},
    ))
    assert sm.opp_nickname_map.get("deedee") == "indeedeef"
    assert sm.opp_hp["sneasler"] == 68

    # Single-frame upward HP spike (68% -> 100%) on the same turn must be suppressed
    sm.ingest(_obs(
        46.0,
        "TURN_DECISION",
        own_a=_own(0, "froslass", 145, 145),
        own_b=_own(1, "regice", 187, 187),
        opp_a=_opp(0, "indeedeef", 100.0),
        opp_b=_opp(1, "sneasler", 100.0),
        field_banner={"kind": "terrain", "name": "Psychic Terrain"},
    ))
    assert sm.opp_hp["sneasler"] == 68

    # Turn 5: both nicknamed opponents faint -> both mapped species marked fainted
    sm.ingest(_obs(60.0, "ANIMATION", log_text="The opposing deedee faintedl"))
    sm.ingest(_obs(61.0, "ANIMATION", log_text="The opposing dumb_cat faintedl"))
    assert "indeedeef" in sm.opp_fainted
    assert "sneasler" in sm.opp_fainted


def test_switch_damage_bridge_and_override_recalc() -> None:
    """Verify Battle Helper Reg M-D damage bridge computes live damage, annotates Top-3 recs,
    and updates ranges cleanly when a Manual Override changes boosts or field conditions.
    """
    from src.cv_bridge.switch_damage_bridge import SwitchDamageBridge

    own_specs, packed, _dex, sm, advisor = _setup()
    bridge = SwitchDamageBridge(DEFAULT_TEAM_PATH, own_specs, enabled=True)
    assert bridge.available, f"BattleHelper engine unavailable: {bridge._init_error}"

    try:
        sm.update_teampreview(1.0, ["indeedee", "sneasler", "gholdengo", "gardevoir", "chandelure", "hydreigon"])
        sm.update_teampreview_own_selections(2.0, ["froslass", "regice", "ninetalesalola", "heatran"])
        sm.own_mega_used = True
        sm.own_mega_species = "froslassmega"
        sm.weather = "Snow"
        sm.ingest(_obs(
            10.0,
            "TURN_DECISION",
            own_a=_own(0, "regice", 187, 187),
            own_b=_own(1, "froslass", 145, 145),
            opp_a=_opp(0, "indeedeef", 100.0),
            opp_b=_opp(1, "sneasler", 68.0),
            field_banner={"kind": "terrain", "name": "Psychic Terrain"},
        ))
        rec = advisor.recommend(sm, packed, "TURN_DECISION", top_k=3)
        assert rec["ok"]

        dmg0 = bridge.compute(sm, rec=rec)
        assert dmg0["available"] and dmg0["ready"]
        assert len(dmg0["outgoing"]) >= 4
        assert len(dmg0["speed"]) == 4
        assert any(cand.get("damage_notes") for cand in rec["candidates"])

        blizz0 = next(
            r for r in dmg0["outgoing"]
            if r["attacker_id"] == "froslass" and r["move_id"] == "blizzard" and r["target_id"] == "sneasler"
        )

        # Apply Manual Override: Sneasler SpD +1 (Psychic Seed) -> Blizzard damage must strictly drop!
        sm.apply_manual_override(
            {"action": "set_opp_boost", "species_id": "sneasler", "stat": "spd", "value": 1},
            t_s=11.0,
        )
        dmg1 = bridge.compute(sm, rec=rec)
        blizz1 = next(
            r for r in dmg1["outgoing"]
            if r["attacker_id"] == "froslass" and r["move_id"] == "blizzard" and r["target_id"] == "sneasler"
        )
        assert blizz1["max_pct"] < blizz0["max_pct"]
        assert blizz1["min_pct"] < blizz0["min_pct"]
    finally:
        bridge.close()


def test_dec6_1024_fakeout_first_turn_white_herb_and_hp_dip() -> None:
    """Regression for Dec 6 10:24 live battle:
    1. 'Gol Sneasler and Froslass!' must not pre-increment own_turns_on_field to 1 on Turn 1
       (Fake Out stays legal on Turn 1 leads AND on the first turn after any mid-turn/forced switch-in).
    2. 'Sneasler returned its stats to normal using its White Herbl' clears lowered stats.
    3. Single-frame same-turn downward opponent HP OCR dip (100% -> 2%) is suppressed.
    4. EasyOCR "'$" popups ("Primarina'$ Leftovers") and rank titles ("Primarina the Rank Masterl") parse cleanly.
    """
    _specs, packed, _dex, sm, advisor = _setup()
    sm.update_teampreview(1.0, ["incineroar", "regieleki", "primarina", "rillaboom", "sneasler", "charizard"])
    sm.update_teampreview_own_selections(2.0, ["sneasler", "froslass", "rillaboom", "heatran"])

    # Turn 0 -> 1 lead send-outs, Intimidate, and White Herb restoration
    sm.ingest(_obs(50.0, "ANIMATION", log_text="Rtv sent out Incineroar and Sneaslerl"))
    sm.ingest(_obs(53.0, "ANIMATION", log_text="Gol Sneasler and Froslass!"))
    sm.ingest(_obs(57.7, "ANIMATION", log_text="Sneasler and Froslass's Attack felll"))
    assert sm.own_boosts.get("sneasler", {}).get("atk") == -1
    assert sm.own_boosts.get("froslass", {}).get("atk") == -1

    sm.ingest(_obs(62.1, "ANIMATION", log_text="Sneasler returned its stats to normal using its White Herbl"))
    assert "sneasler" not in sm.own_boosts
    assert sm.own_boosts.get("froslass", {}).get("atk") == -1

    # Turn 1 TURN_DECISION: own_turns_on_field MUST remain 0 -> Fake Out is legal!
    sm.ingest(_obs(
        65.5,
        "TURN_DECISION",
        own_a=_own(0, "sneasler", 176, 176),
        own_b=_own(1, "froslass", 151, 151),
        opp_a=_opp(0, "sneasler", 100.0),
        opp_b=_opp(1, "incineroar", 100.0),
    ))
    assert sm.own_turns_on_field.get("sneasler") == 0
    assert sm.own_turns_on_field.get("froslass") == 0
    rec_t1 = advisor.recommend(sm, packed, "TURN_DECISION", top_k=3)
    assert rec_t1["ok"]
    assert "Fake Out" in rec_t1["candidates"][0]["human"]

    # Same-turn single-frame downward opp HP OCR dip (100% -> 2%) must be suppressed
    sm.ingest(_obs(
        82.4,
        "TURN_DECISION",
        own_a=_own(0, "sneasler", 176, 176),
        own_b=_own(1, "froslass", 151, 151),
        opp_a=_opp(0, "sneasler", 2.0),
        opp_b=_opp(1, "incineroar", 100.0),
    ))
    assert sm.opp_hp["sneasler"] == 100

    # Mid-turn switch: Sneasler switches out for Rillaboom -> on Turn 2, Rillaboom has Fake Out (turns=0)
    # while Froslass stayed in (turns=1)
    sm.ingest(_obs(100.0, "ANIMATION", log_text="Sneasler, come back!"))
    sm.ingest(_obs(102.0, "ANIMATION", log_text="Gol Rillabooml"))
    sm.ingest(_obs(110.0, "ANIMATION", log_text="Rtv sent out Primarina the Rank Masterl"))
    sm.ingest(_obs(
        112.0,
        "ANIMATION",
        popups=[{"is_opponent": True, "text": "Primarina'$ Leftovers"}],
    ))
    assert sm.opp_revealed_item.get("primarina") == "Leftovers"
    assert "primarinatherankmasterl" not in sm.opp_nickname_map

    sm.ingest(_obs(
        126.0,
        "TURN_DECISION",
        own_a=_own(0, "rillaboom", 199, 199),
        own_b=_own(1, "froslass", 151, 151),
        opp_a=_opp(0, "sneasler", 100.0),
        opp_b=_opp(1, "primarina", 100.0),
    ))
    assert sm.own_turns_on_field.get("rillaboom") == 0
    assert sm.own_turns_on_field.get("froslass") == 1

    # Turn 3 staying in: Rillaboom turns_on_field increments to 1 -> Fake Out now disabled
    sm.ingest(_obs(150.0, "ANIMATION", log_text="The opposing Sneasler used Protectl"))
    sm.ingest(_obs(
        160.0,
        "TURN_DECISION",
        own_a=_own(0, "rillaboom", 199, 199),
        own_b=_own(1, "froslass", 151, 151),
        opp_a=_opp(0, "sneasler", 100.0),
        opp_b=_opp(1, "primarina", 100.0),
    ))
    assert sm.own_turns_on_field.get("rillaboom") == 1


def test_dec6_1024_party_screen_opp_hp_bars_and_t2_force_switch() -> None:
    """Regression for Dec 6 10:24 T2 FORCE_SWITCH:
    1. detect_party_opp_hp_percents() reads live opponent HP% bars from the right column of PARTY_SCREEN.
    2. Updating opp_hp (Incineroar 70%, Sneasler 48%) on FORCE_SWITCH fixes stale 100%/100% HP and
       flips the T2 forced replacement from Rillaboom (68.2% on stale HP) to Heatran (>70% on live HP).
    """
    import numpy as np
    from src.cv_bridge.switch_state_machine import PartyRowObservation, detect_party_opp_hp_percents

    # 1. Synthetic 1080p PARTY_SCREEN right-column opponent HP bars: row 0 = 70% green, row 4 = 48% yellow
    frame = np.full((1080, 1920, 3), 240, dtype=np.uint8)
    # Row 0 (y=228..342): bar y=322..336, x=1736..1846 (width 110px) -> 77px green + 33px dark trough
    frame[324:334, 1736:1846] = (45, 45, 45)
    frame[324:334, 1736 : 1736 + 77] = (40, 235, 80)  # BGR bright green
    # Row 4 (y=732..846): bar y=826..840, x=1736..1846 -> 53px yellow + 57px dark trough
    frame[828:838, 1736:1846] = (45, 45, 45)
    frame[828:838, 1736 : 1736 + 53] = (30, 220, 240)  # BGR bright yellow
    parsed = detect_party_opp_hp_percents(frame)
    assert set(parsed.keys()) == {0, 4}
    assert abs(parsed[0] - 70) <= 2
    assert abs(parsed[4] - 48) <= 2

    # 2. End-to-end state-machine ingest on T2 FORCE_SWITCH updates opp_hp BEFORE recommending.
    # The Rillaboom -> Heatran flip is v2's response to the live HP, so the policy is pinned to v2.
    # (Promoted v3 puts ~100% on Rillaboom with stale and live HP alike; the HP plumbing checks hold for any policy.)
    _specs, packed, _dex, sm, advisor = _setup(V2_CHECKPOINT)
    sm.update_teampreview(1.0, ["incineroar", "regieleki", "primarina", "rillaboom", "sneasler", "charizard"])
    sm.update_teampreview_own_selections(2.0, ["sneasler", "froslass", "rillaboom", "heatran"])
    sm.ingest(_obs(
        10.0, "TURN_DECISION",
        own_a=_own(0, "sneasler", 176, 176),
        own_b=_own(1, "froslass", 151, 151),
        opp_a=_opp(0, "sneasler", 100.0),
        opp_b=_opp(1, "incineroar", 100.0),
    ))
    sm.turn = 2
    sm.own_mega_used = True
    sm.own_mega_species = "froslassmega"
    sm.weather = "Snow"
    sm.terrain = "Grassy Terrain"
    sm.opp_boosts["sneasler"] = {"def": 1}
    sm.opp_revealed_item["sneasler"] = "Grassy Seed"
    sm.opp_revealed_moves["sneasler"] = ["protect", "direclaw"]
    sm.opp_revealed_moves["incineroar"] = ["partingshot", "flareblitz"]
    sm.ingest(_obs(20.0, "ANIMATION", log_text="Sneasler fainted!"))

    # Stale 100%/100% opp HP (without PARTY_SCREEN HP bars) caused the live Rillaboom recommendation
    fs_stale = FrameObservation(
        t_s=24.0,
        physical_screen="PARTY_SCREEN",
        state_confidence=0.95,
        template_match="party_battle_info_switch",
        party_rows=[
            PartyRowObservation(1, "rillaboom", 199, 199, is_active_card=False),
            PartyRowObservation(2, "froslass", 151, 151, is_active_card=True),
            PartyRowObservation(3, "sneasler", 0, 176, is_active_card=False),
            PartyRowObservation(4, "heatran", 197, 197, is_active_card=False),
        ],
        party_has_back_button=False,
    )
    snap_stale = sm.ingest(fs_stale)
    assert snap_stale.choice_reason == "FORCE_SWITCH"
    rec_stale = advisor.recommend(sm, packed, "FORCE_SWITCH", top_k=2)
    assert rec_stale["ok"]
    assert "Rillaboom" in rec_stale["candidates"][0]["human"]

    # PARTY_SCREEN arrives with live opp HP bars (row 0 Incineroar = 70%, row 4 Sneasler = 48%)
    fs_obs = FrameObservation(
        t_s=25.0,
        physical_screen="PARTY_SCREEN",
        state_confidence=0.95,
        template_match="party_battle_info_switch",
        party_rows=[
            PartyRowObservation(1, "rillaboom", 199, 199, is_active_card=False),
            PartyRowObservation(2, "froslass", 151, 151, is_active_card=True),
            PartyRowObservation(3, "sneasler", 0, 176, is_active_card=False),
            PartyRowObservation(4, "heatran", 197, 197, is_active_card=False),
        ],
        party_has_back_button=False,
        party_opp_hp_percents={0: 70, 4: 48},
    )
    snap = sm.ingest(fs_obs)
    assert snap.choice_reason == "FORCE_SWITCH"
    assert sm.opp_hp["incineroar"] == 70
    assert sm.opp_hp["sneasler"] == 48
    rec = advisor.recommend(sm, packed, "FORCE_SWITCH", top_k=2)
    assert rec["ok"]
    assert "Heatran" in rec["candidates"][0]["human"]
    assert rec["candidates"][0]["prob"] > 0.70


def test_switch_team_pool_and_double_mega_resolution() -> None:
    """Verify Switch roster pool loads both reg_md_team and #1 team (a1586526) with exact double-Mega handling."""
    from src.cv_bridge.switch_damage_bridge import SwitchDamageBridge
    from src.cv_bridge.switch_live_advisor import (
        DEFAULT_DEX_PATH,
        DEFAULT_TEAM_PATH,
        DEFAULT_TEAM_POOL_DIR,
        SwitchPolicyAdvisor,
        is_mega_form_of,
        load_switch_team_pool,
    )

    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))
    pool = load_switch_team_pool(DEFAULT_TEAM_PATH, DEFAULT_TEAM_POOL_DIR, DEFAULT_DEX_PATH)
    assert "reg_md_team" in pool.by_id
    assert "registeel_raichuy_floette_a1586526" in pool.by_id

    top1 = pool.by_id["registeel_raichuy_floette_a1586526"]
    by_sp = {m.species_id: m for m in top1.own_specs}
    assert set(by_sp.keys()) == {"registeel", "incineroar", "rillaboom", "raichu", "basculegion", "floetteeternal"}
    assert by_sp["raichu"].can_mega is True
    assert by_sp["raichu"].mega_species_id == "raichumegay"
    assert by_sp["floetteeternal"].can_mega is True
    assert by_sp["floetteeternal"].mega_species_id == "floettemega"
    assert is_mega_form_of("floettemega", "floetteeternal", dex)
    assert is_mega_form_of("raichumegay", "raichu", dex)
    assert not is_mega_form_of("raichumegay", "floetteeternal", dex)

    # Double-Mega disambiguation in battle log: Raichu in slot A + Floette-Eternal in slot B
    sm = SwitchBattleStateMachine(
        top1.own_specs,
        dex,
        active_team_id=top1.team_id,
        active_team_label=top1.label,
        active_team_path=str(top1.path),
    )
    sm.update_teampreview(1.0, ["incineroar", "rillaboom", "primarina", "heatran", "sneasler", "froslass"])
    sm.ingest(_obs(
        5.0,
        "TURN_DECISION",
        own_a=_own(0, "raichu", 167, 167),
        own_b=_own(1, "floetteeternal", 151, 151),
        opp_a=_opp(0, "incineroar", 100.0),
        opp_b=_opp(1, "primarina", 100.0),
    ))
    sm.ingest(_obs(8.0, "ANIMATION", log_text="Floette has Mega Evolved into Mega Floette!"))
    assert sm.own_mega_used is True
    assert sm.own_mega_species == "floettemega"

    # Promoted v2 policy and Showdown Battle Helper damage calculator both work on the #1 team
    advisor = SwitchPolicyAdvisor()
    rec = advisor.recommend(sm, top1.packed_team, "TURN_DECISION", top_k=3)
    assert rec["ok"]
    assert len(rec["candidates"]) >= 1

    dmg_bridge = SwitchDamageBridge(top1.path, top1.own_specs, enabled=True)
    try:
        if dmg_bridge.available:
            dmg = dmg_bridge.compute(sm, rec=rec)
            assert dmg["available"] is True
            assert dmg["ready"] is True
            assert len(dmg["outgoing"]) >= 1
    finally:
        dmg_bridge.close()


def test_teampreview_auto_team_detection_and_hot_swap() -> None:
    """Team Preview left-column ally capture auto-selects the matching pool team (even permuted) and hot-swaps cleanly."""
    from types import SimpleNamespace
    import numpy as np
    from scripts.run_switch_live_advisor import process_frame_state_machine
    from src.cv_bridge.switch_damage_bridge import SwitchDamageBridge
    from src.cv_bridge.switch_live_advisor import (
        DEFAULT_DEX_PATH,
        DEFAULT_TEAM_PATH,
        DEFAULT_TEAM_POOL_DIR,
        SwitchPolicyAdvisor,
        load_switch_team_pool,
    )

    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))
    pool = load_switch_team_pool(DEFAULT_TEAM_PATH, DEFAULT_TEAM_POOL_DIR, DEFAULT_DEX_PATH)
    assert pool.active_id == "reg_md_team"

    # Fail-closed on noisy/insufficient preview reads (only 2 valid species -> no switch)
    m_none, info_none = pool.match_from_preview(
        ["registeel", "incineroar", "unknown", "unknown", "unknown", "unknown"],
        vote_frames=1,
    )
    assert m_none is None
    assert info_none["reason"] == "insufficient_species"

    # Permuted 6/6 read of the #1 team resolves unambiguously on frame 1
    permuted_top1 = ["raichu", "registeel", "floetteeternal", "incineroar", "basculegion", "rillaboom"]
    m_hit, info_hit = pool.match_from_preview(permuted_top1, vote_frames=1)
    assert m_hit is not None
    assert m_hit.team_id == "registeel_raichuy_floette_a1586526"
    assert info_hit["best_exact"] == 6

    # End-to-end process_frame_state_machine hot-swap (starts on reg_md_team, sees #1 team on TEAM_PREVIEW)
    class _FakePerc:
        ocr_enabled = False

        def __init__(self, ally: list[str], enemy: list[str]):
            self.ally = ally
            self.enemy = enemy
            self.own_team_species: list[str] = []
            self.enemy_team_species: list[str] = []

        def set_own_team(self, sp: list[str]) -> None:
            self.own_team_species = list(sp)

        def set_enemy_team(self, sp: list[str]) -> None:
            self.enemy_team_species = list(sp)

        def perceive(self, _frame: np.ndarray) -> Any:
            return SimpleNamespace(state="TEAM_PREVIEW", state_confidence=0.99, template_match="tp_fake", ocr={})

        def parse_team_preview(self, _frame: np.ndarray) -> dict[str, list[str]]:
            return {"ally_team": list(self.ally), "enemy_team": list(self.enemy)}

    enemy_six = ["incineroar", "regieleki", "primarina", "rillaboom", "sneasler", "charizard"]
    perc = _FakePerc(permuted_top1, enemy_six)
    sm = SwitchBattleStateMachine(
        pool.active.own_specs,
        dex,
        active_team_id=pool.active.team_id,
        active_team_label=pool.active.label,
        active_team_path=str(pool.active.path),
    )
    advisor = SwitchPolicyAdvisor()
    dmg_bridge = SwitchDamageBridge(pool.active.path, pool.active.own_specs, enabled=False)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    # Frame 1: detects #1 team immediately and aligns own_specs + packed_team to exact shuffled Switch row order
    snap1, rec1, kf, _dt = process_frame_state_machine(
        frame, 1.0, perc, sm, advisor, pool.active.packed_team, None, "", damage_bridge=dmg_bridge, team_pool=pool
    )
    assert pool.active_id == "registeel_raichuy_floette_a1586526"
    assert sm.active_team_id == "registeel_raichuy_floette_a1586526"
    assert sm.team_auto_detected is True
    assert [m.species_id for m in sm.own_specs] == permuted_top1
    assert [m.slot_index for m in sm.own_specs] == [0, 1, 2, 3, 4, 5]
    assert [m.species_id for m in pool.active.own_specs] == permuted_top1
    assert pool.active.packed_team.startswith("Raichu|")
    assert set(perc.own_team_species) == {"registeel", "incineroar", "rillaboom", "raichu", "basculegion", "floetteeternal"}
    assert dmg_bridge.team_path == pool.active.path
    assert "registeel" in sm.own_move_pp and "regice" not in sm.own_move_pp
    assert rec1 is None  # waiting for 2nd opponent preview vote

    # Frame 2: emits TEAM_PREVIEW recommendation using the shuffled #1 team (slot digits match Switch rows 1..6!)
    snap2, rec2, kf, _dt = process_frame_state_machine(
        frame, 2.0, perc, sm, advisor, pool.active.packed_team, None, kf, damage_bridge=dmg_bridge, team_pool=pool
    )
    assert snap2.should_recommend is True
    assert rec2 is not None and rec2["ok"] is True
    top_human = rec2["candidates"][0]["human"]
    assert "Regice" not in top_human and "Froslass" not in top_human
    assert any(sp in top_human for sp in ("Registeel", "Incineroar", "Rillaboom", "Raichu", "Basculegion", "Floette"))

    # Battle #2 switch-back with SHUFFLED reg_md_team order: switches back & aligns to shuffled rows too
    sm.in_battle = True
    sm.battle_over = True
    shuffled_reg_md = ["froslass", "sneasler", "rillaboom", "heatran", "primarina", "regice"]
    perc.ally = shuffled_reg_md
    process_frame_state_machine(
        frame, 100.0, perc, sm, advisor, pool.active.packed_team, None, kf, damage_bridge=dmg_bridge, team_pool=pool
    )
    assert pool.active_id == "reg_md_team"
    assert sm.active_team_id == "reg_md_team"
    assert [m.species_id for m in sm.own_specs] == shuffled_reg_md
    assert pool.active.packed_team.startswith("Froslass|")
    assert set(perc.own_team_species) == {"regice", "rillaboom", "heatran", "sneasler", "primarina", "froslass"}

    # Battle #3: SAME team (reg_md_team) re-shuffled again -> still reorders own_specs & packed_team
    sm.in_battle = True
    sm.battle_over = True
    reshuffled_reg_md = ["heatran", "primarina", "regice", "froslass", "rillaboom", "sneasler"]
    perc.ally = reshuffled_reg_md
    process_frame_state_machine(
        frame, 200.0, perc, sm, advisor, pool.active.packed_team, None, kf, damage_bridge=dmg_bridge, team_pool=pool
    )
    assert pool.active_id == "reg_md_team"
    assert [m.species_id for m in sm.own_specs] == reshuffled_reg_md
    assert pool.active.packed_team.startswith("Heatran|")


def test_dec6_1711_party_registeel_left_ribbon_and_eviction_guard() -> None:
    """Dec 6 17:11 Battle 2 T5 regression: large grey Registeel sprite occluding party right backdrop
    must still detect as ACTIVE via the left diagonal white ribbon, and an all-False PARTY_SCREEN
    must never evict live active Registeel or wipe its +2 Def boosts into an illegal double switch.
    """
    import numpy as np

    from src.cv_bridge.switch_live_advisor import (
        DEFAULT_DEX_PATH,
        DEFAULT_TEAM_PATH,
        DEFAULT_TEAM_POOL_DIR,
        SwitchPolicyAdvisor,
        load_switch_team_pool,
    )
    from src.cv_bridge.switch_state_machine import (
        PartyRowObservation,
        detect_party_row_active,
    )

    # 1) Synthetic 1080p PARTY_SCREEN: Row 1 has bright white left diagonal ribbon (x=62..110)
    #    but dark-grey Registeel sprite covering x=425..555; Rows 2-4 are dark purple/navy bench.
    frame = np.full((1080, 1920, 3), (45, 22, 24), dtype=np.uint8)
    frame[232:308, 62:110] = (242, 240, 238)  # bright white left ribbon on row 1 (y=220..320)
    frame[232:308, 425:555] = (95, 92, 90)    # large grey Registeel body on right backdrop
    assert detect_party_row_active(frame, 1) is True
    assert detect_party_row_active(frame, 2) is False
    assert detect_party_row_active(frame, 3) is False
    assert detect_party_row_active(frame, 4) is False

    # 2) Eviction guard on PARTY_SCREEN FORCE_SWITCH when is_active_card is all-False:
    #    Registeel (148/187, +2 Def) stays in Slot A; fainted Rillaboom (0/207) in Slot B;
    #    Incineroar (202/202) & Floette (0/149) on bench -> single replacement switch only!
    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))
    pool = load_switch_team_pool(DEFAULT_TEAM_PATH, DEFAULT_TEAM_POOL_DIR, DEFAULT_DEX_PATH)
    entry = pool.set_active("registeel_raichuy_floette_a1586526")
    sm = SwitchBattleStateMachine(entry.own_specs, dex)
    sm.update_teampreview(1.0, ["swampert", "aegislash", "breloom", "delibird", "charizard", "incineroar"])
    sm.own_brought = ["registeel", "rillaboom", "incineroar", "floetteeternal"]
    sm.own_hp["registeel"] = (148, 187)
    sm.own_hp["rillaboom"] = (0, 207)
    sm.own_hp["incineroar"] = (202, 202)
    sm.own_hp["floetteeternal"] = (0, 149)
    sm.own_fainted = {"rillaboom", "floetteeternal"}
    sm.own_boosts["registeel"] = {"def": 2}
    sm.own_slots[0].status = "OCCUPIED"
    sm.own_slots[0].species_id = "registeel"
    sm.own_slots[1].status = "OCCUPIED"
    sm.own_slots[1].species_id = "rillaboom"
    sm.opp_slots[0].status = "OCCUPIED"
    sm.opp_slots[0].species_id = "swampert"
    sm.opp_slots[1].status = "OCCUPIED"
    sm.opp_slots[1].species_id = "aegislash"
    sm.in_battle = True
    sm.turn = 5

    party_obs = _obs(
        1140.5,
        "PARTY_SCREEN",
        party_has_back=False,
        party_rows=[
            PartyRowObservation(slot_index=1, species_id="registeel", hp=148, max_hp=187, is_active_card=False),
            PartyRowObservation(slot_index=2, species_id="rillaboom", hp=0, max_hp=207, is_active_card=False),
            PartyRowObservation(slot_index=3, species_id="incineroar", hp=202, max_hp=202, is_active_card=False),
            PartyRowObservation(slot_index=4, species_id="floetteeternal", hp=0, max_hp=149, is_active_card=False),
        ],
    )
    snap = sm.ingest(party_obs)
    assert snap.choice_reason == "FORCE_SWITCH"
    assert snap.advice_status == "ready"
    assert sm.own_slots[0].species_id == "registeel"
    assert sm.own_boosts.get("registeel") == {"def": 2}  # +2 Def MUST NOT be wiped!

    advisor = SwitchPolicyAdvisor()
    rec = advisor.recommend(sm, entry.packed_team, phase="FORCE_SWITCH")
    assert rec["ok"] is True
    top_cmd = rec["top_command"]
    assert "pass" in top_cmd and top_cmd.count("switch ") == 1  # single replacement, never double-switch!


def test_dec6_1711_sticky_vacant_protect_streak_and_status_screens() -> None:
    """Dec 6 17:11 Battle 2 T9-T14 regression:
    1) CONFIRMED_VACANT ally Slot B stays vacant when arena floor dots flicker card_present=True;
    2) Consecutive Protect streak tracks accurately across turns, ignores opponent 'But it failed!',
       resets on own 'But it failed!' or non-Protect move, expires after >1 missed turn, and surfaces
       amber protect_warnings + non_protect_alternative without hard-masking legal Protect;
    3) Major status (slp/frz + cure) and opponent side conditions (Aurora Veil) propagate cleanly.
    """
    from src.cv_bridge.switch_damage_bridge import _build_snapshot_from_memory
    from src.cv_bridge.switch_live_advisor import (
        DEFAULT_DEX_PATH,
        DEFAULT_TEAM_PATH,
        DEFAULT_TEAM_POOL_DIR,
        SwitchPolicyAdvisor,
        load_switch_team_pool,
    )

    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))
    pool = load_switch_team_pool(DEFAULT_TEAM_PATH, DEFAULT_TEAM_POOL_DIR, DEFAULT_DEX_PATH)
    entry = pool.set_active("registeel_raichuy_floette_a1586526")
    sm = SwitchBattleStateMachine(entry.own_specs, dex)
    sm.update_teampreview(1.0, ["swampert", "aegislash", "breloom", "delibird", "charizard", "incineroar"])
    sm.own_brought = ["registeel", "incineroar", "rillaboom", "floetteeternal"]
    sm.own_fainted = {"incineroar", "rillaboom", "floetteeternal"}
    sm.own_hp["registeel"] = (84, 187)
    sm.own_hp["incineroar"] = (0, 202)
    sm.own_hp["rillaboom"] = (0, 207)
    sm.own_hp["floetteeternal"] = (0, 149)
    sm.own_boosts["registeel"] = {"def": 4}
    sm.own_slots[0].status = "OCCUPIED"
    sm.own_slots[0].species_id = "registeel"
    sm.own_slots[1].status = "CONFIRMED_VACANT"
    sm.own_slots[1].species_id = None
    sm.opp_slots[0].status = "OCCUPIED"
    sm.opp_slots[0].species_id = "swampert"
    sm.opp_slots[1].status = "OCCUPIED"
    sm.opp_slots[1].species_id = "aegislash"
    sm.opp_hp["swampert"] = 70
    sm.opp_hp["aegislash"] = 100
    sm.in_battle = True
    sm.turn = 9
    sm.prev_state = "TURN_DECISION"
    sm._last_decision_t_s = 1320.0

    # 1) Flickering arena floor dot on empty Slot B (card_present=True, species_id=unknown) must NOT
    #    demote CONFIRMED_VACANT or trigger advice_pending!
    flicker_obs = _obs(
        1321.0,
        "TURN_DECISION",
        own_a=_own(0, "registeel", 84, 187, card_present=True),
        own_b=_own(1, "unknown", None, None, card_present=True),
        opp_a=_opp(0, "swampert", 70.0, card_present=True),
        opp_b=_opp(1, "aegislash", 100.0, card_present=True),
    )
    snap_flicker = sm.ingest(flicker_obs)
    assert sm.own_slots[1].status == "CONFIRMED_VACANT"
    assert snap_flicker.advice_status == "ready"
    assert snap_flicker.pending_reason is None

    # 2) Turn 9 animation: Registeel uses Protect -> succeeds -> opponent Sucker Punch fails
    #    -> streak MUST remain 1! Also test opponent Aurora Veil + sleep/wake status parsing.
    sm.ingest(_obs(1330.0, "ANIMATION", log_text="Registeel used Protect!"))
    sm.ingest(_obs(1331.0, "ANIMATION", log_text="Registeel protected itself!"))
    assert sm.own_protect_streak.get("registeel") == 1
    sm.ingest(_obs(1332.0, "ANIMATION", log_text="The opposing Swampert used Sucker Punch!"))
    sm.ingest(_obs(1333.0, "ANIMATION", log_text="But it failed!"))
    assert sm.own_protect_streak.get("registeel") == 1
    sm.ingest(_obs(1334.0, "ANIMATION", log_text="Aurora Veil made the opposing team stronger against physical and special moves!"))
    assert "Aurora Veil" in sm.opp_side_conditions
    sm.ingest(_obs(1335.0, "ANIMATION", log_text="The opposing Swampert fell asleep!"))
    assert sm.opp_status.get("swampert") == "slp"

    # Turn 10 decision: Protect is still legal (not hard-masked), but carries ~33% warning + non-Protect alternative!
    t10_obs = _obs(
        1340.0,
        "TURN_DECISION",
        own_a=_own(0, "registeel", 95, 187, card_present=True),
        own_b=_own(1, "unknown", None, None, card_present=False),
        opp_a=_opp(0, "swampert", 70.0, card_present=True),
        opp_b=_opp(1, "aegislash", 100.0, card_present=True),
    )
    snap10 = sm.ingest(t10_obs)
    assert sm.turn == 10
    assert sm.own_protect_streak.get("registeel") == 1
    assert snap10.advice_status == "ready"

    advisor = SwitchPolicyAdvisor()
    rec10 = advisor.recommend(sm, entry.packed_team, phase="TURN_DECISION")
    assert rec10["ok"] is True
    # Protect (move 4) remains legal, and if it appears in candidates it carries an amber warning
    prot_cands = [c for c in rec10["candidates"] if c["command"].startswith("move 4")]
    if prot_cands:
        w0 = prot_cands[0]["protect_warnings"][0]
        assert w0["attempt"] == 2
        assert abs(w0["success_pct"] - 33.3) < 0.2
    if rec10["candidates"][0].get("protect_warnings"):
        alt = rec10["non_protect_alternative"]
        assert alt is not None and not alt["command"].startswith("move 4")

    # Damage bridge snapshot carries opponent Aurora Veil and Swampert sleep status
    dmg_snap, _, _ = _build_snapshot_from_memory(sm, sequence=1)
    assert dmg_snap.field_conditions.side_effect("them", "auroraveil") is not None
    assert dmg_snap.mons["them:swampert"].status.value == "slp"
    pub = sm.to_public_dict()
    assert "Aurora Veil" in pub["opp_side_conditions"]
    assert pub["own_actives"][0]["protect_streak"] == 1

    # Turn 10 animation: own 2nd Protect fails -> resets streak to 0! Also Swampert wakes up.
    sm.ingest(_obs(1350.0, "ANIMATION", log_text="Registeel used Protect!"))
    sm.ingest(_obs(1351.0, "ANIMATION", log_text="But it failed!"))
    assert sm.own_protect_streak.get("registeel") == 0
    sm.ingest(_obs(1352.0, "ANIMATION", log_text="The opposing Swampert woke up!"))
    assert "swampert" not in sm.opp_status

    # Stale streak expiry if >1 turn advances with no Protect logs captured
    sm.own_protect_streak["registeel"] = 1
    sm._own_protect_last_turn["registeel"] = 10
    sm.turn = 11
    sm.prev_state = "ANIMATION"
    sm._last_decision_t_s = 1340.0
    sm.ingest(
        _obs(
            1380.0,
            "TURN_DECISION",
            own_a=_own(0, "registeel", 95, 187, card_present=True),
            own_b=_own(1, "unknown", None, None, card_present=False),
            opp_a=_opp(0, "swampert", 70.0, card_present=True),
            opp_b=_opp(1, "aegislash", 100.0, card_present=True),
        )
    )
    assert sm.turn == 12
    assert sm.own_protect_streak.get("registeel", 0) == 0


def test_dec6_1827_pivot_parting_shot_force_switch_preserved() -> None:
    """Dec 6 18:27 Game 2 T2 regression: Parting Shot / pivot FORCE_SWITCH shows the pivoting ally
    (Incineroar 174/202) as a purple bench card (is_active_card=False) on PARTY_SCREEN. The tracker
    must keep Incineroar anchored to its pivoting slot instead of evicting it to UNINITIALIZED and
    downgrading FORCE_SWITCH into a bogus TURN_DECISION (move 2 -2, pass).
    """
    from src.cv_bridge.switch_live_advisor import (
        DEFAULT_DEX_PATH,
        DEFAULT_TEAM_PATH,
        DEFAULT_TEAM_POOL_DIR,
        SwitchPolicyAdvisor,
        load_switch_team_pool,
    )

    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))
    pool = load_switch_team_pool(DEFAULT_TEAM_PATH, DEFAULT_TEAM_POOL_DIR, DEFAULT_DEX_PATH)
    entry = pool.set_active("registeel_raichuy_floette_a1586526")
    sm = SwitchBattleStateMachine(entry.own_specs, dex)
    sm.update_teampreview(1.0, ["spiritomb", "azumarill", "incineroar", "blastoise", "slowbrogalar", "rillaboom"])
    sm.own_brought = ["registeel", "floetteeternal", "incineroar", "rillaboom"]
    sm.own_hp["registeel"] = (157, 187)
    sm.own_hp["incineroar"] = (174, 202)
    sm.own_hp["floetteeternal"] = (151, 151)
    sm.own_hp["rillaboom"] = (207, 207)
    sm.own_boosts["registeel"] = {"def": 2}
    sm.own_boosts["incineroar"] = {"atk": -1}
    sm.own_slots[0].status = "OCCUPIED"
    sm.own_slots[0].species_id = "registeel"
    sm.own_slots[1].status = "OCCUPIED"
    sm.own_slots[1].species_id = "incineroar"
    sm.opp_slots[0].status = "OCCUPIED"
    sm.opp_slots[0].species_id = "slowbrogalar"
    sm.opp_slots[1].status = "OCCUPIED"
    sm.opp_slots[1].species_id = "rillaboom"
    sm.in_battle = True
    sm.turn = 2
    sm._sync_active_lists()

    # Parting Shot + recall logs (exact EasyOCR strings from 18:27 Game 2 T2)
    sm.ingest(_obs(550.4, "ANIMATION", log_text="Incineroar used Parting Shotl"))
    sm.ingest(_obs(555.4, "ANIMATION", log_text="Incineroar went back to CalmMindVGCl"))
    assert "incineroar" in sm._pending_pivot_species
    assert "incineroar" not in sm.own_boosts  # boosts cleared on pivot out
    assert sm.own_boosts.get("registeel") == {"def": 2}

    # PARTY_SCREEN arrives with Registeel active (white) and Incineroar on purple bench (is_active_card=False)
    party_obs = _obs(
        558.7,
        "PARTY_SCREEN",
        party_has_back=False,
        party_rows=[
            PartyRowObservation(slot_index=1, species_id="registeel", hp=157, max_hp=187, is_active_card=True),
            PartyRowObservation(slot_index=2, species_id="incineroar", hp=174, max_hp=202, is_active_card=False),
            PartyRowObservation(slot_index=3, species_id="floetteeternal", hp=151, max_hp=151, is_active_card=False),
            PartyRowObservation(slot_index=4, species_id="rillaboom", hp=207, max_hp=207, is_active_card=False),
        ],
    )
    snap = sm.ingest(party_obs)
    assert snap.choice_reason == "FORCE_SWITCH"
    assert snap.recommend_phase == "FORCE_SWITCH"
    assert sm.own_slots[0].species_id == "registeel"
    assert sm.own_slots[1].species_id == "incineroar"

    advisor = SwitchPolicyAdvisor()
    rec = advisor.recommend(sm, entry.packed_team, phase="FORCE_SWITCH")
    assert rec["ok"] is True
    assert rec["phase"] == "FORCE_SWITCH"  # NEVER downgraded to TURN_DECISION!
    for cand in rec["candidates"]:
        assert cand["command"].startswith("pass, switch ")
        assert "Incineroar" not in cand["human"]  # cannot switch pivoting mon right back in!
        assert any(sp in cand["human"] for sp in ("Rillaboom", "Floette"))


def test_dec6_1827_whirlpool_trap_party_banner_unfaint_and_opp_dedup() -> None:
    """Dec 6 18:27 Game 2 T3-T7 regression:
    1) Whirlpool trapping disables switching for trapped ally (pikapro trapped=True -> 0 illegal switches),
       respects Ghost-type immunity, and frees ally immediately when Slowbro-Galar faints or switches out;
    2) PARTY_SCREEN opponent faint detector rejects rows with a live HP bar (1..100%) even under the
       dark 'The Pokémon can't be switched out!' banner;
    3) Strong live HUD evidence self-heals a false opp_fainted entry, Species-Clause prevents duplicate
       [OCCUPIED incineroar, OCCLUDED incineroar], and EasyOCR 'tainted' matches opponent faints.
    """
    from src.cv_bridge.switch_live_advisor import (
        DEFAULT_DEX_PATH,
        DEFAULT_TEAM_PATH,
        DEFAULT_TEAM_POOL_DIR,
        SwitchPolicyAdvisor,
        load_switch_team_pool,
    )

    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))
    pool = load_switch_team_pool(DEFAULT_TEAM_PATH, DEFAULT_TEAM_POOL_DIR, DEFAULT_DEX_PATH)
    entry = pool.set_active("registeel_raichuy_floette_a1586526")
    sm = SwitchBattleStateMachine(entry.own_specs, dex)
    sm.update_teampreview(1.0, ["spiritomb", "azumarill", "incineroar", "blastoise", "slowbrogalar", "rillaboom"])
    sm.own_brought = ["registeel", "floetteeternal", "incineroar", "rillaboom"]
    sm.own_hp["registeel"] = (179, 187)
    sm.own_hp["rillaboom"] = (182, 207)
    sm.own_hp["incineroar"] = (174, 202)
    sm.own_hp["floetteeternal"] = (151, 151)
    sm.own_boosts["registeel"] = {"def": 4}
    sm.own_slots[0].status = "OCCUPIED"
    sm.own_slots[0].species_id = "registeel"
    sm.own_slots[1].status = "OCCUPIED"
    sm.own_slots[1].species_id = "rillaboom"
    sm.opp_slots[0].status = "OCCUPIED"
    sm.opp_slots[0].species_id = "slowbrogalar"
    sm.opp_slots[1].status = "OCCUPIED"
    sm.opp_slots[1].species_id = "incineroar"
    sm.opp_hp["slowbrogalar"] = 100
    sm.opp_hp["incineroar"] = 100
    sm.opp_boosts["incineroar"] = {"def": 2}
    sm.terrain = "Grassy Terrain"
    sm.in_battle = True
    sm.turn = 2
    sm._sync_active_lists()

    # 1) Slowbro uses Whirlpool -> Rillaboom trapped in vortex
    sm.ingest(_obs(585.9, "ANIMATION", log_text="The opposing Slowbro used Whirlpooll"))
    sm.ingest(_obs(594.1, "ANIMATION", log_text="Rillaboom became trapped in the vortexl"))
    assert "rillaboom" in sm.own_trapped
    assert sm.own_trapped["rillaboom"]["source"] == "slowbrogalar"

    # Turn 3 recommendation: Rillaboom CANNOT switch (0 switch actions legal for Slot B!)
    sm.turn = 3
    advisor = SwitchPolicyAdvisor()
    rec_t3 = advisor.recommend(sm, entry.packed_team, phase="TURN_DECISION")
    assert rec_t3["ok"] is True
    for cand in rec_t3["candidates"]:
        assert ", switch " not in cand["command"]

    # 2) Voluntary PARTY_SCREEN with dark toast banner: row 5 flagged fainted BUT has live 100% HP bar
    #    -> Opponent Rillaboom MUST NOT be marked fainted!
    banner_party = FrameObservation(
        t_s=634.7,
        physical_screen="PARTY_SCREEN",
        state_confidence=0.98,
        template_match="party_battle_info_switch",
        own_slots=(None, None),
        opp_slots=(None, None),
        party_rows=[
            PartyRowObservation(slot_index=1, species_id="registeel", hp=179, max_hp=187, is_active_card=True),
            PartyRowObservation(slot_index=2, species_id="rillaboom", hp=182, max_hp=207, is_active_card=True),
            PartyRowObservation(slot_index=3, species_id="floetteeternal", hp=151, max_hp=151, is_active_card=False),
            PartyRowObservation(slot_index=4, species_id="incineroar", hp=174, max_hp=202, is_active_card=False),
        ],
        party_has_back_button=True,
        party_opp_fainted_indices=[5],
        party_opp_hp_percents={2: 100, 4: 100, 5: 100},
    )
    sm.ingest(banner_party)
    assert "rillaboom" not in sm.opp_fainted

    # 3) Slowbro faints -> immediately frees Rillaboom from Whirlpool!
    sm.ingest(_obs(713.4, "ANIMATION", log_text="The opposing Slowbro faintedl"))
    assert "slowbrogalar" in sm.opp_fainted
    assert "rillaboom" not in sm.own_trapped

    # 4) Self-healing un-faint & Species-Clause dedup: even if opp rillaboom was falsely marked fainted,
    #    live HUD (Incineroar 100% in Slot A + Rillaboom 35% in Slot B) clears the false faint and
    #    never duplicates Incineroar across both slots!
    sm.opp_fainted.add("rillaboom")
    t5_obs = _obs(
        747.8,
        "TURN_DECISION",
        own_a=_own(0, "registeel", 187, 187, card_present=True),
        own_b=_own(1, "rillaboom", 113, 207, card_present=True),
        opp_a=_opp(0, "incineroar", 100.0, hp_source="enemy_percent_ocr", card_present=True),
        opp_b=_opp(1, "rillaboom", 35.0, hp_source="enemy_percent_ocr", card_present=True),
    )
    sm.ingest(t5_obs)
    assert "rillaboom" not in sm.opp_fainted
    assert sm.opp_slots[0].species_id == "incineroar"
    assert sm.opp_slots[1].species_id == "rillaboom"
    assert sm.opp_hp["rillaboom"] == 35

    # Species-Clause dedup when Slot B is occluded while Slot A switched to Slot B's old species
    sm.opp_slots[0].species_id = "slowbrogalar"
    sm.opp_slots[1].species_id = "incineroar"
    sm.opp_slots[1].status = "OCCUPIED"
    dup_obs = _obs(
        750.0,
        "TURN_DECISION",
        own_a=_own(0, "registeel", 187, 187, card_present=True),
        own_b=_own(1, "rillaboom", 113, 207, card_present=True),
        opp_a=_opp(0, "incineroar", 100.0, hp_source="enemy_percent_ocr", card_present=True),
        opp_b=_opp(1, "unknown", None, card_present=True),
    )
    sm.ingest(dup_obs)
    assert sm.opp_slots[0].species_id == "incineroar"
    assert sm.opp_slots[1].species_id != "incineroar"

    # EasyOCR "tainted" typo matches opponent faint cleanly
    sm.opp_slots[1].status = "OCCUPIED"
    sm.opp_slots[1].species_id = "rillaboom"
    sm._sync_active_lists()
    sm.ingest(_obs(934.9, "ANIMATION", log_text="The opposing Rillaboom taintedl"))
    assert "rillaboom" in sm.opp_fainted










def test_dec6_2005_same_decision_opp_hp_flip_flop_needs_three_frames() -> None:
    """Dec 6 20:05 acceptance T7/T8: Mega Salamence read 91% <-> 100% inside one menu re-issued the same advice.

    A 9-15 point opponent HP change inside one decision window (no animation since the menu opened)
    is held until it repeats on 3 consecutive frames; alternating misreads never revise the decision.
    """
    _specs, _packed, _dex, sm, _advisor = _setup()
    enemy = ["sneasler", "heatran", "rillaboom", "salamence", "raichu", "primarina"]
    for t in (1.0, 2.0):
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=enemy, tp_own_sel=["sneasler", "froslass", "rillaboom", "heatran"]))

    def _turn(t: float, salamence_pct: float):
        return sm.ingest(_obs(
            t, "TURN_DECISION",
            own_a=_own(0, "sneasler", 120, 176),
            own_b=_own(1, "froslass", 61, 151),
            opp_a=_opp(0, "rillaboom", 100.0),
            opp_b=_opp(1, "salamence", salamence_pct),
        ))

    first = _turn(100.0, 91.0)
    assert first.should_recommend and sm.opp_hp["salamence"] == 91
    rev = first.decision_rev
    for i, pct in enumerate((100.0, 91.0, 100.0, 91.0, 100.0, 91.0)):
        d = _turn(100.4 + 0.33 * i, pct)
        assert d.should_recommend is False and d.decision_rev == rev, (i, pct)
    assert sm.opp_hp["salamence"] == 91

    # A wrong first reading is corrected once the new value holds for 3 consecutive frames.
    sm2 = _setup()[3]
    for t in (1.0, 2.0):
        sm2.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=enemy, tp_own_sel=["sneasler", "froslass", "rillaboom", "heatran"]))
    obs = lambda t, pct: _obs(  # noqa: E731
        t, "TURN_DECISION",
        own_a=_own(0, "sneasler", 120, 176), own_b=_own(1, "froslass", 61, 151),
        opp_a=_opp(0, "rillaboom", 100.0), opp_b=_opp(1, "salamence", pct),
    )
    rev0 = sm2.ingest(obs(200.0, 100.0)).decision_rev
    revs = [sm2.ingest(obs(200.4 + 0.33 * i, 89.0)) for i in range(3)]
    assert [d.should_recommend for d in revs] == [False, False, True]
    assert sm2.opp_hp["salamence"] == 89 and revs[-1].decision_rev == rev0 + 1


def test_dec6_2005_menu_misread_as_animation_keeps_turn_and_advice() -> None:
    """Dec 6 20:05 acceptance T12: move-list frames read as ANIMATION for ~3 s advanced the turn.

    With no battle-log line, the return to the command menu is the same turn: the advice is hidden
    (expired) but not cleared, and comes back without a new decision revision. A logged turn still
    advances and clears.
    """
    _specs, _packed, _dex, sm, _advisor = _setup()
    enemy = ["sneasler", "heatran", "rillaboom", "salamence", "raichu", "primarina"]
    for t in (1.0, 2.0):
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=enemy, tp_own_sel=["sneasler", "froslass", "rillaboom", "heatran"]))

    def _menu(t: float, sal: float = 40.0):
        return sm.ingest(_obs(
            t, "TURN_DECISION",
            own_a=_own(0, "sneasler", 150, 176), own_b=_own(1, "froslass", 120, 151),
            opp_a=_opp(0, "rillaboom", 100.0), opp_b=_opp(1, "salamence", sal),
        ))

    first = _menu(100.0)
    assert first.should_recommend
    turn, rev = sm.turn, first.decision_rev
    a1 = sm.ingest(_obs(101.0, "ANIMATION"))
    a2 = sm.ingest(_obs(102.0, "ANIMATION"))
    assert a2.advice_status == "expired" and not a1.clear_advice and not a2.clear_advice
    back = _menu(103.0)
    assert sm.turn == turn and back.should_recommend is False and back.decision_rev == rev
    assert back.advice_status == "ready"

    # A real turn: battle log during the animation, then the next menu advances and re-advises.
    sm.ingest(_obs(110.0, "ANIMATION", log_text="Sneasler used Close Combat!"))
    cleared = sm.ingest(_obs(111.0, "ANIMATION"))
    assert cleared.clear_advice is True
    nxt = _menu(130.0, sal=10.0)
    assert sm.turn == turn + 1 and nxt.should_recommend and nxt.revision_reason == "new_turn_decision"


def test_field_events_normalize_real_switch_ocr_lines() -> None:
    """Log, popup and ticker readings from the Dec 5-6 recordings map to typed field events, OCR noise included."""
    from src.cv_bridge.field_events import normalize_banner, normalize_log, normalize_popup

    cases = {
        "It started to snowl": ("weather", "Snow", "start", "field"),
        "The snow stopped:": ("weather", "Snow", "end", "field"),
        "The battlefield weirdl got": ("terrain", "Psychic Terrain", "start", "field"),
        "to cover tlie battlefieldl grew Grass": ("terrain", "Grassy Terrain", "start", "field"),
        "The grass disappeared from the battlefield.": ("terrain", "Grassy Terrain", "end", "field"),
        "The opposing Hatterene twisted the dimensions!": ("pseudo_weather", "Trick Room", "start", "field"),
        "The twisted dimensions returned to normall": ("pseudo_weather", "Trick Room", "end", "field"),
        "Aurqra Veil made your side stronger against physicaland special movesl": (
            "side_condition", "Aurora Veil", "start", "own"),
        "Aurora Veil,made the opposing side stronger against physical and": (
            "side_condition", "Aurora Veil", "start", "opp"),
        "hdlora Veil wore offl": ("side_condition", "Aurora Veil", "end", "own"),
        "A tailwind started blowing on the opposing sidel": ("side_condition", "Tailwind", "start", "opp"),
        "The opposing side's tailwind petered outl": ("side_condition", "Tailwind", "end", "opp"),
        "Froslass is bulfeted by the sandstorml": ("weather", "Sandstorm", "continue", "field"),
    }
    for text, want in cases.items():
        ev = normalize_log(text, t_s=5.0, turn=3)
        assert ev is not None and (ev.kind, ev.name, ev.action, ev.side) == want, text
        assert (ev.source, ev.turn, ev.raw) == ("log", 3, text)
    for text in (
        "The opposing Salamence used Tailwindl",
        "The opposing Ninetales used Aurora Veill",
        "The opposing Gholdengos Sp. Atk harshly felll",
        "The opposing Rillaboom used Glidel Grassy",
    ):
        assert normalize_log(text) is None, text

    pop = normalize_popup("Froslass' s Snow Warning")
    assert pop is not None and (pop.kind, pop.name, pop.action, pop.source) == ("weather", "Snow", "start", "popup")
    seed = normalize_popup("dumb_cat's Psychic Seed", is_opponent=True)
    assert seed is not None and (seed.name, seed.action) == ("Psychic Terrain", "continue")
    assert normalize_popup("Battle Info/Into Blizzard 18") is None

    tick = normalize_banner({"kind": "weather", "name": "Snow", "turns_left": 4, "turns_total": 5, "raw": "Snow 4/5"}, turn=2)
    assert tick is not None and (tick.action, tick.source, tick.turns_left, tick.turns_total) == ("continue", "banner", 4, 5)
    # The ticker never shows side conditions (and has no side); a count above its total is a misread.
    assert normalize_banner({"kind": "side_condition", "name": "Tailwind", "turns_left": 3, "turns_total": 4}) is None
    bad = normalize_banner({"kind": "terrain", "name": "Grassy Terrain", "turns_left": 8, "turns_total": 5})
    assert bad is not None and bad.turns_left is None


def test_field_tracker_turn_counts_dedupe_and_ticker_anchor() -> None:
    """Counts follow the ticker: an effect set during turn N shows 4/5 at N+1; one set before turn 1 or
    after the end-of-turn countdown shows 5/5. Repeated readings never restart a count."""
    from src.cv_bridge.field_events import FieldTracker, normalize_banner, normalize_log, normalize_popup

    ft = FieldTracker()
    # Grassy Surge on the lead send-out (turn 0): 5/5 at turn 1, gone at turn 6. Popup + log = one start.
    assert ft.apply(normalize_popup("Rillaboom's Grassy Surge", turn=0)) is not None
    assert ft.apply(normalize_log("Grass grew to cover the battlefieldl", turn=0)) is None
    assert ft.effects["terrain"].turns_left_at(1) == 5
    # Snow Warning during turn 2: popup, log and an OCR variant are one start; 4/5 at turn 3.
    ch = ft.apply(normalize_popup("Froslass' s Snow Warning", turn=2))
    assert ch is not None and (ch.before, ch.after) == (None, "Snow")
    assert ft.apply(normalize_log("It started to snowl", turn=2)) is None
    assert ft.apply(normalize_log("It started to snow!", turn=2)) is None
    assert ft.effects["weather"].turns_left_at(3) == 4
    # Own Aurora Veil during turn 2 (no Light Clay): up through turn 6 without a wear-off line.
    ft.apply(normalize_log("Aurora Veil made your side stronger against physical and special movesl", turn=2))
    assert ft.side_conditions("own") == {"Aurora Veil"}
    # The ticker anchors the count; an ability re-trigger on an active effect does not reset it.
    ft.apply(normalize_banner({"kind": "weather", "name": "Snow", "turns_left": 4, "turns_total": 5}, turn=3))
    assert ft.effects["weather"].count_source == "ticker"
    assert ft.apply(normalize_popup("Froslass's Snow Warning", turn=4)) is None
    assert ft.effects["weather"].turns_left_at(4) == 3
    ended: dict[str, int] = {}
    for turn in range(3, 9):
        for c in ft.advance_turn(turn):
            ended[str(c.before)] = turn
    assert ended == {"Grassy Terrain": 6, "Snow": 7, "Aurora Veil": 7}
    assert ft.weather is None and ft.terrain is None and ft.side_conditions("own") == set()
    assert all(e.source == "turn_count" and e.action == "end" for e in ft.history[-3:])

    ft2 = FieldTracker()
    # Grassy Surge from an end-of-turn replacement skips that turn's countdown (Dec 6 20:05: 5/5 next menu).
    ft2.apply(normalize_log("Grass grew to cover the battlefieldl", turn=7), after_residual=True)
    assert ft2.effects["terrain"].turns_left_at(8) == 5
    # The ticker shows a different weather than tracked: the ticker wins (one weather at a time).
    ft2.apply(normalize_log("It started to snowl", turn=7))
    ch = ft2.apply(normalize_banner({"kind": "weather", "name": "Sandstorm", "turns_left": 4, "turns_total": 5}, turn=8))
    assert ch is not None and (ch.before, ch.after) == ("Snow", "Sandstorm") and ft2.weather == "Sandstorm"
    # An end line for an effect that is not tracked changes nothing; opponent Tailwind lasts 4 turns.
    assert ft2.apply(normalize_log("The rain stopped.", turn=8)) is None
    ft2.apply(normalize_log("A tailwind started blowing on the opposing sidel", turn=8))
    assert ft2.side_conditions("opp") == {"Tailwind"} and ft2.side_conditions("own") == set()
    assert ft2.advance_turn(11) == []
    assert {c.before for c in ft2.advance_turn(12)} == {"Sandstorm", "Tailwind"}
    # Opponent screens fall back to the longest legal duration (Light Clay) when no wear-off line is read.
    ft2.apply(normalize_log("Reflect made the opposing side stronger against physical moves!", turn=12))
    assert ft2.effects["opp:Reflect"].turns_left_at(13) == 7


def test_dec5_1042_typed_field_events_expire_veil_and_snow_without_end_lines() -> None:
    """Dec 5 10:42 B1 shape: Mega Froslass sets Snow and own Aurora Veil on turn 1 and no end line is read.

    The typed tracker expires both by turn count (anchored by the ticker's 4/5) instead of keeping them
    for the rest of the battle; repeated log/popup frames never restart a count. The legacy string
    tracker (typed_field_events=False) keeps both up.
    """
    _specs, _packed, _dex, sm, _advisor = _setup()
    legacy = SwitchBattleStateMachine(_specs, _dex)
    legacy.typed_field_events = False
    enemy = ["steelix", "tyranitar", "indeedeef", "hatterene", "heatran", "sneasler"]

    def _feed(o: FrameObservation):
        legacy.ingest(o)
        return sm.ingest(o)

    for t in (1.0, 2.0):
        _feed(_obs(t, "TEAM_PREVIEW", tp_enemy=enemy, tp_own_sel=["sneasler", "froslass", "rillaboom", "primarina"]))
    # Lead send-out (turn 0): Indeedee's Psychic Surge read by popup twice and by the log.
    surge = [{"text": "Indeedee's Psychic Surge", "is_opponent": True, "key": "right:Indeedee's Psychic Surge"}]
    _feed(_obs(10.0, "ANIMATION", log_text="The battlefield got weirdl", popups=surge))
    _feed(_obs(11.0, "ANIMATION", popups=surge))

    def _menu(t: float, banner: dict | None = None):
        return _feed(_obs(
            t, "TURN_DECISION",
            own_a=_own(0, "sneasler", 176, 176), own_b=_own(1, "froslass", 151, 151),
            opp_a=_opp(0, "hatterene", 100.0), opp_b=_opp(1, "indeedeef", 100.0),
            field_banner=banner,
        ))

    _menu(20.0, {"kind": "terrain", "name": "Psychic Terrain", "turns_left": 5, "turns_total": 5, "raw": "Psychic Terrain 5/5"})
    assert sm.turn == 1 and sm.terrain == "Psychic Terrain"
    # Turn 1: Mega Froslass Snow Warning + Aurora Veil, each read on several frames with OCR variants.
    _feed(_obs(30.0, "ANIMATION", popups=[{"text": "Froslass' s Snow Warning", "is_opponent": False, "key": "left:a"}]))
    _feed(_obs(31.0, "ANIMATION", log_text="It started to snowl"))
    _feed(_obs(32.0, "ANIMATION", log_text="It started to snow!"))
    _feed(_obs(33.0, "ANIMATION", log_text="Aurora Veil made your side stronger physical and special moves! against"))
    _feed(_obs(34.0, "ANIMATION", log_text="Aurora Veil made your side stronger against physical and special movesl"))
    _feed(_obs(35.0, "ANIMATION", log_text="The opposing Hatterene twisted the dimensions!"))
    _menu(60.0, {"kind": "weather", "name": "Snow", "turns_left": 4, "turns_total": 5, "raw": "Snow 4/5"})
    assert sm.turn == 2 and sm.weather == "Snow" and sm.trick_room is True
    assert sm.own_side_conditions == {"Aurora Veil"} and sm.opp_side_conditions == set()
    starts = [e for e in sm.field_tracker.history if e.action == "start"]
    assert [e.name for e in starts] == ["Psychic Terrain", "Snow", "Aurora Veil", "Trick Room"]
    effects = {e["name"]: e for e in sm.to_public_dict()["field_effects"]}
    assert effects["Snow"]["turns_left"] == 4 and effects["Snow"]["count_source"] == "ticker"
    assert effects["Psychic Terrain"]["turns_left"] == 4 and effects["Aurora Veil"]["turns_left"] == 4

    for i, turn in enumerate(range(3, 7)):
        _feed(_obs(70.0 + 40 * i, "ANIMATION", log_text="Sneasler used Close Combat!"))
        _menu(90.0 + 40 * i)
        assert sm.turn == turn
        if turn <= 5:
            assert sm.weather == "Snow" and "Aurora Veil" in sm.own_side_conditions and sm.trick_room is True
    # Turn 6: Snow, Aurora Veil, Trick Room (set turn 1) and Psychic Terrain (set turn 0) have all lapsed.
    assert sm.weather is None and sm.terrain is None and sm.trick_room is False
    assert sm.own_side_conditions == set()
    assert [e.source for e in sm.field_tracker.history[-4:]] == ["turn_count"] * 4
    assert any("[turn_count]" in ev["text"] for ev in sm.recent_events)
    # Legacy string tracker: nothing ever ends them.
    assert legacy.weather == "Snow" and "Aurora Veil" in legacy.own_side_conditions and legacy.trick_room is True


def test_aurora_veil_guard_switch_only_changes_the_mask() -> None:
    """The temporary no-Snow Aurora Veil mask is on by default and can be switched off for counterfactuals."""
    _specs, packed, _dex, sm, advisor = _setup()
    enemy = ["sneasler", "heatran", "rillaboom", "salamence", "raichu", "primarina"]
    for t in (1.0, 2.0):
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=enemy, tp_own_sel=["sneasler", "froslass", "rillaboom", "heatran"]))
    sm.own_mega_used = True
    sm.own_mega_species = "froslassmega"
    sm.ingest(_obs(
        100.0, "TURN_DECISION",
        own_a=_own(0, "froslass", 151, 151, raw_sp="froslassmega"),
        own_b=_own(1, "rillaboom", 199, 199),
        opp_a=_opp(0, "salamence", 100.0),
        opp_b=_opp(1, "heatran", 100.0),
    ))
    assert sm.weather is None and advisor.aurora_veil_guard is True

    def _av(rec: dict) -> list[dict]:
        return [c for c in rec["candidates"] if "Aurora Veil" in c["human"]]

    rec_on = advisor.recommend(sm, packed, "TURN_DECISION", top_k=100_000)
    assert rec_on["ok"] and not _av(rec_on)
    advisor.aurora_veil_guard = False
    rec_off = advisor.recommend(sm, packed, "TURN_DECISION", top_k=100_000)
    assert rec_off["ok"] and _av(rec_off)
    assert rec_off["legal_actions"] > rec_on["legal_actions"]


def test_aurora_veil_guard_allows_turn1_mega_veil_and_masks_failing_veil() -> None:
    """Dec 7 counterfactual: the guard's Mega exception compared "snow warning" with the dex id "snowwarning"
    and never fired, masking turn-1 Mega Froslass + Aurora Veil (10:42 B1 T1: 99.8% with the guard off).
    Before Mega, Aurora Veil stays legal (Mega Evolution sets Snow first); after Mega with no Snow it is masked
    (01:04 B1 T6: the guard-off policy put 97.5% on a failing Veil)."""
    _specs, packed, _dex, sm, advisor = _setup()
    enemy = ["steelix", "tyranitar", "indeedeef", "hatterene", "heatran", "sneasler"]
    for t in (1.0, 2.0):
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=enemy, tp_own_sel=["sneasler", "froslass", "rillaboom", "primarina"]))
    sm.ingest(_obs(
        20.0, "TURN_DECISION",
        own_a=_own(0, "sneasler", 176, 176), own_b=_own(1, "froslass", 151, 151),
        opp_a=_opp(0, "hatterene", 100.0), opp_b=_opp(1, "indeedeef", 100.0),
    ))
    assert sm.weather is None and sm.own_mega_used is False

    def _av(rec: dict) -> list[dict]:
        return [c for c in rec["candidates"] if "Aurora Veil" in c["human"]]

    pre_mega = advisor.recommend(sm, packed, "TURN_DECISION", top_k=100_000)
    assert pre_mega["ok"] and _av(pre_mega)
    sm.own_mega_used = True
    sm.own_mega_species = "froslassmega"
    post_mega = advisor.recommend(sm, packed, "TURN_DECISION", top_k=100_000)
    assert post_mega["ok"] and not _av(post_mega)


def _alt_team_sm():
    """State machine + advisor on the #1 Registeel / Incineroar / Rillaboom / Raichu / Basculegion / Floette team."""
    from src.cv_bridge.switch_live_advisor import DEFAULT_TEAM_POOL_DIR, load_switch_team_pool

    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))
    pool = load_switch_team_pool(DEFAULT_TEAM_PATH, DEFAULT_TEAM_POOL_DIR, DEFAULT_DEX_PATH)
    entry = pool.set_active("registeel_raichuy_floette_a1586526")
    return entry, SwitchBattleStateMachine(entry.own_specs, dex), SwitchPolicyAdvisor()


def test_reflect_reaches_both_doubles_readers_on_the_correct_side():
    from src.cv_bridge.switch_live_advisor import champions_vgc_columns

    entry, sm, advisor = _alt_team_sm()
    for t in (1, 2):
        sm.ingest(_obs(t, "TEAM_PREVIEW",
                       tp_enemy=["garchomp", "meowscarada", "heatran", "regieleki", "primarina", "golisopod"],
                       tp_own_sel=["registeel", "raichu", "incineroar", "basculegion"]))
    sm.ingest(_obs(10, "TURN_DECISION", own_a=_own(0, "registeel", 187, 187),
                   own_b=_own(1, "raichu", 167, 167), opp_a=_opp(0, "regieleki", 100),
                   opp_b=_opp(1, "primarina", 41)))
    sm.ingest(_obs(12, "ANIMATION", log_text="Reflect made the opposing side stronger against physical movesl"))
    sm.own_side_conditions.add("Light Screen")
    open_session = advisor._open_session
    for native in (True, False):
        advisor._use_native_pikapro = native
        session = open_session(entry.packed_team)
        advisor._open_session = lambda packed: session
        assert advisor.recommend(sm, entry.packed_team, "TURN_DECISION")["ok"]
        features = dict(zip(champions_vgc_columns(), session.obs))
        assert features["foe_side.reflect"] == 1 and features["own_side.reflect"] == 0
        assert features["own_side.light_screen"] == 1 and features["foe_side.light_screen"] == 0


def _spy_policy_lines(advisor) -> list[str]:
    """Record every protocol line and request the advisor feeds its policy session."""
    fed: list[str] = []
    orig_open = advisor._open_session

    def _open(packed_team):
        sess = orig_open(packed_team)
        many, one = sess.feed_many, sess.feed
        sess.feed_many = lambda lines: (fed.extend(lines), many(lines))[1]
        sess.feed = lambda line: (fed.append(line), one(line))[1]
        return sess

    advisor._open_session = _open
    return fed


def test_dec7_2100_b3_nicknamed_leads_mapped_from_plates_with_boosts_and_moves() -> None:
    """Dec 7 21:00 Battle 3 (live, vs Jisuk): leads sent out together as nicknames "Mothra" (Volcarona) and
    "Borat" (Raichu). The send-out line was read twice ("Mothra the-Rank Master", then "Mothra the Rank Master"),
    the pending-name list held 3 names for 2 new Pokemon and was dropped, so only "Kong" (sent out alone) was
    mapped and both Quiver Dances and Fiery Dance never reached the board. Turn 6 (1385.9 s) saw Volcarona with no
    boosts and no moves. The HP plates show the nickname over the species icon, so they map the names; lines with
    OCR noise ("felll", "rosel", "Dancel Fiery", "used Grassy Glidel Kong") still apply.
    """
    entry, sm, advisor = _alt_team_sm()
    enemy = ["milotic", "volcarona", "raichu", "rillaboom", "incineroar", "salamence"]
    for t in (1094.3, 1095.3):
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=enemy, tp_own_sel=["registeel", "floetteeternal", "incineroar", "basculegion"]))

    def _anim(t: float, log: str | None = None, popups: list[dict] | None = None):
        return sm.ingest(_obs(t, "ANIMATION", log_text=log, popups=popups))

    def _menu(t: float, own_a, own_b, opp_a, opp_b):
        return sm.ingest(_obs(t, "TURN_DECISION", own_a=own_a, own_b=own_b, opp_a=opp_a, opp_b=opp_b))

    _anim(1129.8, "Jisuk sent out Mothra the-Rank Master and Boratl")
    _anim(1130.3, "Jisuk sent out Mothra the Rank Master and Boratl")
    _anim(1133.9, "Gol Registeel and Floettel")
    t1 = _menu(
        1138.5,
        _own(0, "registeel", 187, 187), _own(1, "floetteeternal", 151, 151),
        _opp(0, "raichu", 100.0, name="", name_text="Borat"), _opp(1, "volcarona", 100.0, name="", name_text="Mothra"),
    )
    assert t1.should_recommend and sm.turn == 1
    assert sm._match_enemy_species("mothra") == "volcarona"
    assert sm._match_enemy_species("borat") == "raichu"
    assert sm._match_enemy_species("boratl") == "raichu"

    for t, line in (
        (1149.2, "Floette, come backl"),
        (1152.3, "Gol Incineroarl"),
        (1156.2, "The opposing Mothra and the opposing Borat's Attack felll"),
        (1158.5, "Registeel used Protectl"),
        (1164.0, "The opposing Borat used Fake Outl"),
        (1168.2, "The opposing Mothra used Quiver Dancel"),
        (1171.9, "The opposing Mothra's Sp. Atk, Sp. Def; and Speed rosel"),
    ):
        _anim(t, line)
    _menu(
        1174.9,
        _own(0, "registeel", 187, 187), _own(1, "incineroar", 202, 202),
        _opp(0, "raichu", 100.0, name="", name_text="Borat"), _opp(1, "volcarona", 100.0, name="", name_text="Mothra"),
    )
    assert sm.turn == 2
    assert sm.opp_boosts["volcarona"] == {"atk": -1, "spa": 1, "spd": 1, "spe": 1}
    assert sm.opp_boosts["raichu"] == {"atk": -1}
    assert sm.opp_revealed_moves["volcarona"] == ["Quiver Dance"]
    assert sm.opp_revealed_moves["raichu"] == ["Fake Out"]

    for t, line in (
        (1196.4, "Incineroar used Fake Outl"),
        (1200.0, "The opposing Mothra flinched and couldn't movel"),
        (1202.0, "The opposing Borat used Focus Blastl"),
        (1207.4, "It's super effective on Incineroarl"),
    ):
        _anim(t, line)
    _anim(1209.2, popups=[{"text": "Incineroar' s Sitrus Berry", "is_opponent": False, "key": "l1"}])
    _anim(1211.1, popups=[{"text": "=5 = = Incineroar' s Sitrus Berry_", "is_opponent": False, "key": "l2"}])
    _menu(
        1219.8,
        _own(0, "registeel", 187, 187), _own(1, "incineroar", 151, 202),
        _opp(0, "raichu", 100.0, name="", name_text="Borat"), _opp(1, "volcarona", 100.0, name="", name_text="Mothra"),
    )
    assert sm.turn == 3

    for t, line in (
        (1233.7, "Gol Basculegion the Peckishl"),
        (1237.5, "The opposing Mothra used Quiver Dancel"),
        (1240.9, "The opposing Mothra's Sp. Atk, Sp. Def; and Speed rosel"),
        (1242.6, "The opposing Borat used Focus Blastl"),
        (1251.1, "Registeel used Body Press!"),
        (1256.2, "The opposing Borat faintedl"),
        (1269.8, "Jisuk sent out Kongl"),
    ):
        _anim(t, line)
    _anim(1273.5, popups=[{"text": "Kong's Grassy Surge", "is_opponent": True, "key": "r1"}])
    _menu(
        1276.5,
        _own(0, "registeel", 120, 187), _own(1, "basculegion", 195, 195),
        _opp(0, "rillaboom", 100.0, name="", name_text="Kong"), _opp(1, "volcarona", 100.0, name="", name_text="Mothra"),
    )
    assert sm.turn == 4 and "raichu" in sm.opp_fainted
    assert sm._match_enemy_species("kong") == "rillaboom"

    for t, line in (
        (1295.2, "The opposing Mothra and the opposing Kong's Attack felll"),
        (1302.6, "The opposing Kong used Grassy Glidel"),
        (1303.8, "The opposing used Grassy Glidel Kong"),
        (1308.6, "The opposing Mothra used Dancel Fiery"),
        (1310.2, "ppusing Mothra used Dancel 7 _ Fiery"),
    ):
        _anim(t, line)
    _menu(
        1328.4,
        _own(0, "registeel", 132, 187), _own(1, "incineroar", 120, 202),
        _opp(0, "rillaboom", 100.0, name="", name_text="Kong"), _opp(1, "volcarona", 60.0, name="", name_text="Mothra"),
    )
    for t, line in (
        (1339.9, "Incineroar used Fake Outl"),
        (1345.4, "The opposing Kong High Horsepowerl used"),
        (1350.7, "Incineroar faintedl"),
        (1381.8, "Gol Basculegion the Peckishl"),
    ):
        _anim(t, line)
    t6 = _menu(
        1385.9,
        _own(0, "registeel", 132, 187), _own(1, "basculegion", 195, 195),
        _opp(0, "rillaboom", 100.0, name="", name_text="Kong"), _opp(1, "volcarona", 37.0, name="", name_text="Mothra"),
    )
    assert t6.should_recommend and sm.turn == 6
    # Two Quiver Dances (+2 SpA/SpD/Spe) and two Intimidates (-2 Atk) on Volcarona before the turn-6 decision.
    assert sm.opp_boosts["volcarona"] == {"atk": -2, "spa": 2, "spd": 2, "spe": 2}
    assert sm.opp_revealed_moves["volcarona"] == ["Quiver Dance", "Fiery Dance"]
    assert sm.opp_revealed_moves["rillaboom"] == ["Grassy Glide", "High Horsepower"]
    assert sm.opp_boosts["rillaboom"] == {"atk": -1}
    vol = next(o for o in sm.to_public_dict()["opp_actives"] if o["species_id"] == "volcarona")
    assert vol["boosts"] == {"atk": -2, "spa": 2, "spd": 2, "spe": 2} and "Quiver Dance" in vol["moves"]

    fed = _spy_policy_lines(advisor)
    rec = advisor.recommend(sm, entry.packed_team, "TURN_DECISION", top_k=3)
    assert rec["ok"] is True
    for stat in ("spa", "spd", "spe"):
        assert f"|-boost|p2b: Volcarona|{stat}|2" in fed
    assert "|move|p2b: Volcarona|Quiver Dance|p1a: Registeel" in fed


def test_dec7_2100_send_out_order_and_late_nickname_replays_earlier_lines() -> None:
    """Without plate text, two nicknames sent out together still map in send-out order: the first name takes
    opp slot B ("sent out Mothra and Borat" -> Mothra in slot B, Borat in slot A; Dec 7 21:00 battles 1-3).
    A line naming a nickname before it is mapped (our lead Intimidate before turn 1) is applied once it is."""
    _entry, sm, _advisor = _alt_team_sm()
    enemy = ["milotic", "volcarona", "raichu", "rillaboom", "incineroar", "salamence"]
    for t in (1.0, 2.0):
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=enemy, tp_own_sel=["incineroar", "registeel", "floetteeternal", "basculegion"]))
    sm.ingest(_obs(10.0, "ANIMATION", log_text="Jisuk sent out Mothra the Rank Master and Boratl"))
    sm.ingest(_obs(11.0, "ANIMATION", log_text="Gol Incineroar and Registeel!"))
    sm.ingest(_obs(12.0, "ANIMATION", popups=[{"text": "Incineroar's Intimidate", "is_opponent": False, "key": "l"}]))
    sm.ingest(_obs(13.0, "ANIMATION", log_text="The opposing Mothra and the opposing Borat's Attack felll"))
    assert not sm.opp_boosts  # names not known yet

    sm.ingest(_obs(
        20.0, "TURN_DECISION",
        own_a=_own(0, "incineroar", 202, 202), own_b=_own(1, "registeel", 187, 187),
        opp_a=_opp(0, "raichu", 100.0, name=""), opp_b=_opp(1, "volcarona", 100.0, name=""),
    ))
    assert sm._match_enemy_species("mothra") == "volcarona"
    assert sm._match_enemy_species("borat") == "raichu"
    assert sm.opp_boosts == {"volcarona": {"atk": -1}, "raichu": {"atk": -1}}
    assert not sm._unresolved_opp_logs

    # A later plate reading spelled differently from the log ("Firetox" plate, "Firefox" log) still matches.
    sm.ingest(_obs(30.0, "ANIMATION", log_text="The opposing Borat faintedl"))
    sm.ingest(_obs(31.0, "ANIMATION", log_text="Jisuk sent out Firefoxl"))
    sm.ingest(_obs(
        40.0, "TURN_DECISION",
        own_a=_own(0, "incineroar", 202, 202), own_b=_own(1, "registeel", 187, 187),
        opp_a=_opp(0, "incineroar", 100.0, name="", name_text="Firetox"), opp_b=_opp(1, "volcarona", 100.0, name=""),
    ))
    assert sm._match_enemy_species("firefox") == "incineroar"
    sm.ingest(_obs(45.0, "ANIMATION", log_text="The opposing Firefox used Parting Shotl"))
    assert sm.opp_revealed_moves["incineroar"] == ["Parting Shot"]


def test_dec7_2100_own_sitrus_berry_consumed_reaches_policy_and_damage_bridge() -> None:
    """Dec 7 21:00: "Incineroar's Sitrus Berry" popups (B1 381 s, B3 1209 s) left Incineroar "holding" Sitrus Berry
    at 30 and 12 HP. Our used-up or lost items are tracked from our (left) popups and logs; the opponent's
    identical popup, Frisk and non-consumable items (Leftovers) change nothing."""
    from src.cv_bridge.switch_damage_bridge import _build_snapshot_from_memory
    from src.cv_bridge.switch_live_advisor import own_request_item

    entry, sm, advisor = _alt_team_sm()
    enemy = ["sceptile", "jolteon", "indeedeef", "cinderace", "gardevoir", "sneasler"]
    for t in (1.0, 2.0):
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=enemy, tp_own_sel=["incineroar", "registeel", "rillaboom", "basculegion"]))

    def _menu(t: float, inc_hp: int):
        return sm.ingest(_obs(
            t, "TURN_DECISION",
            own_a=_own(0, "incineroar", inc_hp, 202), own_b=_own(1, "registeel", 187, 187),
            opp_a=_opp(0, "jolteon", 100.0), opp_b=_opp(1, "sneasler", 100.0),
        ))

    _menu(10.0, 202)
    sm.ingest(_obs(20.0, "ANIMATION", log_text="The opposing Sneasler frisked Incineroar and found its Sitrus Berry!"))
    sm.ingest(_obs(21.0, "ANIMATION", popups=[{"text": "Incineroar's Sitrus Berry", "is_opponent": True, "key": "r"}]))
    sm.ingest(_obs(22.0, "ANIMATION", popups=[{"text": "Registeel's Leftovers", "is_opponent": False, "key": "l0"}]))
    assert sm.own_consumed_items == {}
    sm.ingest(_obs(23.0, "ANIMATION", popups=[{"text": "Incineroar'$ Sitrus Berry", "is_opponent": False, "key": "l1"}]))
    assert sm.own_consumed_items == {"incineroar": "Sitrus Berry"}
    _menu(40.0, 81)

    inc = next(o for o in sm.to_public_dict()["own_actives"] if o["species_id"] == "incineroar")
    assert inc["item"] == "" and inc["item_consumed"] == "Sitrus Berry"
    assert own_request_item(sm, sm.own_by_id["incineroar"]) == ""
    assert own_request_item(sm, sm.own_by_id["registeel"]) == "leftovers"

    fed = _spy_policy_lines(advisor)
    rec = advisor.recommend(sm, entry.packed_team, "TURN_DECISION", top_k=3)
    assert rec["ok"] is True
    assert "|-enditem|p1a: Incineroar|Sitrus Berry|[eat]" in fed
    req = json.loads(next(line for line in fed if line.startswith("|request|"))[len("|request|"):])
    items = {p["ident"]: p["item"] for p in req["side"]["pokemon"]}
    assert items["p1: Incineroar"] == "" and items["p1: Registeel"] == "leftovers"

    snapshot, _own_slots, _opp_slots = _build_snapshot_from_memory(sm, sequence=1)
    inc_state = snapshot.mons["us:incineroar"] if hasattr(snapshot, "mons") else snapshot.pokemon["us:incineroar"]
    assert "item_absent" in inc_state.notes and inc_state.item.value == ""

    # Knock Off takes a non-consumable item too; a new battle restores everything.
    sm.ingest(_obs(50.0, "ANIMATION", log_text="The opposing Sneasler knocked off Registeel's Leftovers!"))
    assert sm.own_consumed_items == {"incineroar": "Sitrus Berry", "registeel": "Leftovers"}
    sm.ingest(_obs(60.0, "ANIMATION", log_text="Registeel knocked off the opposing Sneasler's White Herb!"))
    assert set(sm.own_consumed_items) == {"incineroar", "registeel"}
    sm.reset_battle()
    assert sm.own_consumed_items == {}


def test_dec7_2100_b1_t8_misread_max_hp_does_not_publish_last_turns_hp() -> None:
    """Dec 7 21:00 Battle 1 turn 8: the first menu frame read Rillaboom "72/72" (the max is 207), the HP was
    dropped and the first play (599.56 s) went out on last turn's 207/207; the next good read then hit the
    same-turn spike guard and needed another frame (fixed at 600.55 s). A turn's first decision now waits for
    each ally's HP to be read on this menu, and the first good read is taken at once."""
    _entry, sm, advisor = _alt_team_sm()
    enemy = ["sceptile", "jolteon", "indeedeef", "cinderace", "gardevoir", "sneasler"]
    for t in (95.0, 96.0):
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=enemy, tp_own_sel=["basculegion", "registeel", "rillaboom", "incineroar"]))

    def _menu(t: float, rilla_hp: int | None, rilla_mx: int | None, inc_hp: int = 12):
        return sm.ingest(_obs(
            t, "TURN_DECISION",
            own_a=_own(0, "incineroar", inc_hp, 202), own_b=_own(1, "rillaboom", rilla_hp, rilla_mx),
            opp_a=_opp(0, "sneasler", 81.0), opp_b=_opp(1, "cinderace", 18.0),
        ))

    t7 = _menu(561.9, 207, 207, inc_hp=30)
    assert t7.should_recommend and sm.own_hp["rillaboom"] == (207, 207)
    t8 = sm.turn + 1
    sm.ingest(_obs(570.0, "ANIMATION", log_text="The opposing Cinderace used Pyro Ball!"))
    sm.ingest(_obs(580.0, "ANIMATION", log_text="Rillaboom used Grassy Glide!"))

    first = _menu(599.56, 72, 72)  # misread max: HP not usable on this frame
    assert first.should_recommend is False and first.advice_status == "pending"
    assert first.pending_reason == "waiting_for_own_hp_read" and first.clear_advice is True
    assert sm.turn == t8
    good = _menu(599.9, 72, 207)
    assert good.should_recommend and good.revision_reason == "new_turn_decision"
    assert sm.own_hp["rillaboom"] == (72, 207) and sm.own_hp["incineroar"] == (12, 202)
    assert _menu(600.2, 72, 207).should_recommend is False  # no second revision

    # The same-turn spike guard still rejects a one-frame misread after the turn's first good read.
    assert _menu(600.5, 7, 207).should_recommend is False and sm.own_hp["rillaboom"] == (72, 207)

    # If every read stays unusable, the decision still goes out once the wait is over (never stuck)...
    sm.ingest(_obs(610.0, "ANIMATION", log_text="Rillaboom used Grassy Glide!"))
    held = _menu(640.0, 72, 72)
    assert held.should_recommend is False and sm.turn == t8 + 1
    late = _menu(640.0 + 1.6, 72, 72)
    assert late.should_recommend and late.revision_reason == "new_turn_decision"
    # ...and opening the move list before a good read publishes on the HP we have.
    sm.ingest(_obs(650.0, "ANIMATION", log_text="Rillaboom used Grassy Glide!"))
    assert _menu(670.0, None, None).should_recommend is False
    moved = sm.ingest(_obs(670.4, "MOVE_SELECTION"))
    assert moved.should_recommend and moved.recommend_phase == "TURN_DECISION" and sm.turn == t8 + 2
    assert advisor.recommend(sm, _entry.packed_team, "TURN_DECISION", top_k=3)["ok"] is True

    # Move-list frames read as UNKNOWN (Dec 6 18:27 replay B2 T5: one menu frame, then UNKNOWN): a brief
    # fade keeps waiting, a longer stretch without a battle-log line publishes.
    sm.ingest(_obs(680.0, "ANIMATION", log_text="Rillaboom used Wood Hammer!"))
    assert _menu(700.0, None, None).should_recommend is False
    assert sm.ingest(_obs(700.4, "UNKNOWN")).should_recommend is False
    released = sm.ingest(_obs(701.0, "UNKNOWN"))
    assert released.should_recommend and released.revision_reason == "new_turn_decision" and sm.turn == t8 + 3
    # A voluntary party peek publishes with the HP it just read.
    sm.ingest(_obs(710.0, "ANIMATION", log_text="Rillaboom used Wood Hammer!"))
    assert _menu(730.0, None, None).should_recommend is False
    peek = sm.ingest(_obs(
        730.5, "PARTY_SCREEN", party_has_back=True,
        party_rows=[
            PartyRowObservation(1, "incineroar", 12, 202, is_active_card=True),
            PartyRowObservation(2, "rillaboom", 40, 207, is_active_card=True),
        ],
    ))
    assert peek.should_recommend and peek.recommend_phase == "TURN_DECISION" and sm.own_hp["rillaboom"] == (40, 207)
    # When the turn resolves (a battle-log line) before any clean read, the stale decision is not published.
    sm.ingest(_obs(740.0, "ANIMATION", log_text="Rillaboom used Wood Hammer!"))
    assert _menu(760.0, None, None).should_recommend is False
    gone = sm.ingest(_obs(761.0, "ANIMATION", log_text="The opposing Sneasler used Close Combat!"))
    assert gone.should_recommend is False and gone.advice_status == "expired"
