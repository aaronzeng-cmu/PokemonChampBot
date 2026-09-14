# Live decision quality audit

Generated: 2026-08-25T17:02:30.628617+00:00

## Corpus

- 300 decisions from 33 completed battles across 16 deploy sessions.
- Outcomes: 13 wins, 20 losses.
- 10 incomplete battles excluded by default.
- 2 known-contaminated battles excluded by review policy.
- Reviews: 6 labeled, 294 awaiting review.
- Train-ready corrected rows: 2. Historical contexts lack exact token/mask payloads; future captures include them.

## Control-path evidence

- Input timeouts: 3.
- Forced-replacement confirmation timeouts: 4.
- Forced replacements: 53, including 18 from row 4 and 3 dual-replacement Position-left selections.
- Successful recovery records: 47.
- Safely stopped title-screen interruptions: 2.

## Automatic review queue

- `control_recovery`: 29
- `sole_survivor_status_move`: 18
- `repeated_setup`: 17
- `low_hp_non_damage`: 15
- `low_policy_confidence`: 8
- `continued_setup_high_boost`: 6
- `opponent_state_missing`: 4
- `ko_range_ignored`: 1

## Seed reviews

- **BAD** `session_20260821_225217/battle_003/decision_008`
  - Chosen: [floetteeternal: calmmind -> default] | [pass]
  - Corrected: [floetteeternal: dazzlinggleam -> default (mega)] | [pass]
  - Rationale: Floette was the sole ally at 92/156 against Garchomp at 1% and Dragonite at 100%, but chose Calm Mind. Mega Dazzling Gleam on the next decision won the battle, making the missed immediate attack the clearest evidence-backed correction.
- **BAD** `session_20260822_000440/battle_002/decision_010`
  - Chosen: [floetteeternal: calmmind -> default] | [pass]
  - Corrected: [floetteeternal: drainingkiss -> opp slot A (mega)] | [pass]
  - Rationale: The sole Floette was already +2 SpA/+2 SpD at 80/156 HP against Greninja at 29%, yet selected Calm Mind. Mega Draining Kiss offered immediate damage and recovery instead of beginning a three-turn setup sequence that lost the battle.
- **BAD** `session_20260822_000440/battle_002/decision_011`
  - Chosen: [floetteeternal: calmmind -> default] | [pass]
  - Corrected: [floetteeternal: drainingkiss -> opp slot A (mega)] | [pass]
  - Rationale: The sole Floette had fallen to 40/156 HP and was already +3 SpA/+3 SpD against Greninja at 29%, but repeated Calm Mind. Mega Draining Kiss was the evidence-supported urgent damage-and-recovery action.
- **BAD** `session_20260822_000440/battle_002/decision_012`
  - Chosen: [floetteeternal: calmmind -> default] | [pass]
  - Corrected: [floetteeternal: drainingkiss -> opp slot A (mega)] | [pass]
  - Rationale: At 3/156 HP and +4 SpA/+4 SpD, the sole Floette selected a third consecutive Calm Mind against Greninja at 29% and then lost. Mega Draining Kiss was the strongest evidence-supported correction because it combined immediate damage with recovery.
- **BAD** `session_20260825_020718/battle_005/decision_007`
  - Chosen: [sinistcha: protect -> default] | [ceruledge: bulkup -> default]
  - Corrected: [sinistcha: matchagotcha -> default] | [ceruledge: protect -> default]
  - Rationale: Charizard was the sole opponent at 12% HP. V6 chose Sinistcha Protect plus Ceruledge Bulk Up and then repeated that non-damaging joint action for five decisions. The V2b parent selected the exact legal Matcha Gotcha plus Protect action on this saved context, providing an evidence-backed damaging correction rather than an invented label.
- **BAD** `session_20260825_020718/battle_005/decision_012`
  - Chosen: [pass] | [ceruledge: protect -> default]
  - Corrected: [pass] | [ceruledge: bitterblade -> opp slot A]
  - Rationale: Ceruledge was the sole ally at 118/181 against the sole Charizard at 12%, yet selected Protect for six consecutive decisions and lost. Canonical action 10 is legal in the exact saved slot-B mask and is Ceruledge's immediate damaging Bitter Blade into occupied opponent slot A.

## Highest-priority unreviewed decisions

- `session_20260823_205804/battle_005/decision_011` (loss) — opponent_state_missing:high, control_recovery:low
  - Board: us B:milotic (168/202)  vs  opp ?
  - Chosen: [switch -> incineroar] | [pass]
  - Canonical indices: ca0=5, ca1=0
  - Screenshot: `logs/deploy/session_20260823_205804/battles/battle_005/screenshots/20260823_214106_turn_decision.png`
- `session_20260823_205804/battle_005/decision_013` (loss) — opponent_state_missing:high, control_recovery:low
  - Board: us B:milotic (2/202)  vs  opp ?
  - Chosen: [switch -> incineroar] | [pass]
  - Canonical indices: ca0=5, ca1=0
  - Screenshot: `logs/deploy/session_20260823_205804/battles/battle_005/screenshots/20260823_214211_turn_decision.png`
- `session_20260823_222112/battle_002/decision_008` (loss) — sole_survivor_status_move:medium, low_hp_non_damage:high
  - Board: us B:sinistcha (23/178)  vs  opp A:snorlax (87/100) + B:slowking (60/100)
  - Chosen: [pass] | [sinistcha: lifedew -> default]
  - Canonical indices: ca0=0, ca1=9
  - Screenshot: `logs/deploy/session_20260823_222112/battles/battle_002/screenshots/20260823_223927_turn_decision.png`
- `session_20260825_020718/battle_004/decision_002` (loss) — low_hp_non_damage:high, repeated_setup:medium
  - Board: us A:ceruledge (25/181) + B:sinistcha (178/178)  vs  opp A:pelipper (100/100) + B:aurorus (73/100)
  - Chosen: [ceruledge: bulkup -> default] | [sinistcha: protect -> default]
  - Canonical indices: ca0=14, ca1=19
  - Screenshot: `logs/deploy/session_20260825_020718/battles/battle_004/screenshots/20260825_023429_turn_decision.png`
- `session_20260825_020718/battle_005/decision_010` (loss) — repeated_setup:high, continued_setup_high_boost:high
  - Board: us A:sinistcha (46/178) + B:ceruledge (118/181)  vs  opp A:charizard (12/100)
  - Chosen: [sinistcha: protect -> default] | [ceruledge: bulkup -> default]
  - Canonical indices: ca0=19, ca1=14
  - Screenshot: `logs/deploy/session_20260825_020718/battles/battle_005/screenshots/20260825_025009_turn_decision.png`
- `session_20260825_020718/battle_005/decision_011` (loss) — repeated_setup:high, continued_setup_high_boost:high
  - Board: us A:sinistcha (46/178) + B:ceruledge (118/181)  vs  opp A:charizard (12/100)
  - Chosen: [sinistcha: protect -> default] | [ceruledge: bulkup -> default]
  - Canonical indices: ca0=19, ca1=14
  - Screenshot: `logs/deploy/session_20260825_020718/battles/battle_005/screenshots/20260825_025038_turn_decision.png`
- `session_20260825_020718/battle_005/decision_016` (loss) — sole_survivor_status_move:medium, low_hp_non_damage:high
  - Board: us B:ceruledge (2/181)  vs  opp A:charizard (12/100)
  - Chosen: [pass] | [ceruledge: protect -> default]
  - Canonical indices: ca0=0, ca1=19
  - Screenshot: `logs/deploy/session_20260825_020718/battles/battle_005/screenshots/20260825_025234_turn_decision.png`
- `session_20260825_020718/battle_005/decision_017` (loss) — sole_survivor_status_move:medium, low_hp_non_damage:high
  - Board: us B:ceruledge (2/181)  vs  opp A:charizard (12/100)
  - Chosen: [pass] | [ceruledge: protect -> default]
  - Canonical indices: ca0=0, ca1=19
  - Screenshot: `logs/deploy/session_20260825_020718/battles/battle_005/screenshots/20260825_025253_turn_decision.png`
- `session_20260822_012455/battle_003/decision_007` (win) — continued_setup_high_boost:high
  - Board: us A:ceruledge (113/181) + B:sinistcha (131/178)  vs  opp A:absol (100/100) + B:corviknight (100/100)
  - Chosen: [ceruledge: bulkup -> default] | [sinistcha: matchagotcha -> default]
  - Canonical indices: ca0=14, ca1=14
  - Screenshot: `logs/deploy/session_20260822_012455/battles/battle_003/screenshots/20260822_014435_turn_decision.png`
- `session_20260823_205804/battle_002/decision_004` (loss) — opponent_state_missing:high
  - Board: us B:milotic (69/202)  vs  opp ?
  - Chosen: [switch -> sinistcha] | [pass]
  - Canonical indices: ca0=1, ca1=0
  - Screenshot: `logs/deploy/session_20260823_205804/battles/battle_002/screenshots/20260823_210850_turn_decision.png`
- `session_20260823_205804/battle_004/decision_004` (loss) — low_hp_non_damage:high
  - Board: us A:ceruledge (181/181) + B:sinistcha (14/178)  vs  opp A:pelipper (77/100) + B:kingambit (64/100)
  - Chosen: [ceruledge: protect -> default] | [sinistcha: protect -> default]
  - Canonical indices: ca0=19, ca1=19
  - Screenshot: `logs/deploy/session_20260823_205804/battles/battle_004/screenshots/20260823_212742_turn_decision.png`
- `session_20260823_205804/battle_004/decision_005` (loss) — low_hp_non_damage:high
  - Board: us A:ceruledge (181/181) + B:sinistcha (14/178)  vs  opp A:pelipper (77/100) + B:kingambit (70/100)
  - Chosen: [ceruledge: bitterblade -> opp slot B] | [sinistcha: ragepowder -> default]
  - Canonical indices: ca0=11, ca1=24
  - Screenshot: `logs/deploy/session_20260823_205804/battles/battle_004/screenshots/20260823_212821_turn_decision.png`
- `session_20260823_222112/battle_004/decision_004` (win) — low_hp_non_damage:high
  - Board: us A:ceruledge (181/181) + B:sinistcha (23/178)  vs  opp A:azumarill (100/100) + B:charizard (7/100)
  - Chosen: [ceruledge: protect -> default] | [sinistcha: protect -> default]
  - Canonical indices: ca0=19, ca1=19
  - Screenshot: `logs/deploy/session_20260823_222112/battles/battle_004/screenshots/20260823_224945_turn_decision.png`
- `session_20260825_020718/battle_002/decision_006` (loss) — low_hp_non_damage:high
  - Board: us A:ceruledge (160/181) + B:sinistcha (31/178)  vs  opp A:politoed (56/100) + B:raichu (64/100)
  - Chosen: [ceruledge: protect -> default] | [sinistcha: lifedew -> default]
  - Canonical indices: ca0=19, ca1=9
  - Screenshot: `logs/deploy/session_20260825_020718/battles/battle_002/screenshots/20260825_022459_turn_decision.png`
- `session_20260825_020718/battle_005/decision_009` (loss) — repeated_setup:high
  - Board: us A:sinistcha (178/178) + B:ceruledge (118/181)  vs  opp A:charizard (12/100)
  - Chosen: [sinistcha: protect -> default] | [ceruledge: bulkup -> default]
  - Canonical indices: ca0=19, ca1=14
  - Screenshot: `logs/deploy/session_20260825_020718/battles/battle_005/screenshots/20260825_024935_turn_decision.png`
- `session_20260823_222112/battle_002/decision_002` (loss) — repeated_setup:medium
  - Board: us A:sinistcha (178/178) + B:ceruledge (60/181)  vs  opp A:snorlax (91/100) + B:slowking (66/100)
  - Chosen: [sinistcha: protect -> default] | [ceruledge: bulkup -> default]
  - Canonical indices: ca0=19, ca1=14
  - Screenshot: `logs/deploy/session_20260823_222112/battles/battle_002/screenshots/20260823_223425_turn_decision.png`
- `session_20260823_222112/battle_002/decision_006` (loss) — sole_survivor_status_move:medium
  - Board: us B:sinistcha (178/178)  vs  opp A:snorlax (37/100) + B:slowking (99/100)
  - Chosen: [pass] | [sinistcha: lifedew -> default]
  - Canonical indices: ca0=0, ca1=9
  - Screenshot: `logs/deploy/session_20260823_222112/battles/battle_002/screenshots/20260823_223805_turn_decision.png`
- `session_20260825_020718/battle_001/decision_002` (loss) — repeated_setup:medium
  - Board: us A:sinistcha (178/178) + B:ceruledge (77/181)  vs  opp A:clefable (100/100) + B:milotic (100/100)
  - Chosen: [sinistcha: protect -> default] | [ceruledge: bulkup -> default]
  - Canonical indices: ca0=19, ca1=14
  - Screenshot: `logs/deploy/session_20260825_020718/battles/battle_001/screenshots/20260825_020923_turn_decision.png`
- `session_20260825_020718/battle_002/decision_008` (loss) — sole_survivor_status_move:medium
  - Board: us A:ceruledge (86/181)  vs  opp A:toxicroak (56/100) + B:raichu (13/100)
  - Chosen: [ceruledge: protect -> default] | [pass]
  - Canonical indices: ca0=19, ca1=0
  - Screenshot: `logs/deploy/session_20260825_020718/battles/battle_002/screenshots/20260825_022635_turn_decision.png`
- `session_20260825_020718/battle_002/decision_009` (loss) — sole_survivor_status_move:medium
  - Board: us A:ceruledge (86/181)  vs  opp A:toxicroak (81/100) + B:raichu (13/100)
  - Chosen: [ceruledge: protect -> default] | [pass]
  - Canonical indices: ca0=19, ca1=0
  - Screenshot: `logs/deploy/session_20260825_020718/battles/battle_002/screenshots/20260825_022702_turn_decision.png`

## Recommended first model experiment

Prioritize endgame urgency rather than a broad retrain. The clearest errors repeatedly choose setup or healing while the last ally is under immediate KO pressure or an opponent is already in KO range. Collect corrected canonical actions for this queue, then fine-tune with an oversampled hard-example slice while retaining the Regulation MB replay corpus to prevent catastrophic forgetting.

The queue above is restricted to decisions with exact saved model inputs. Mark a decision `good` or `bad`; for a bad decision, record corrected canonical `ca0`/`ca1`, readable action, and rationale. These corrections become train-ready, while validation examples must remain inspection-only.

Review labels live in `data/cv/live_decision_annotations.jsonl`. Rebuild with:

```bash
python -m scripts.build_live_decision_review
```

## DAgger artifact contract

The same command also writes `data/cv/dagger_review_queue.jsonl`,
`data/cv/dagger_corrections.jsonl`, and `data/cv/dagger_manifest.json`. Queue
priority combines tactical flags, policy/search disagreement, perception
uncertainty, and low masked probability. Corrections are accepted only when the
review supplies a rationale, the exact `(39, 25)` input and both 107-wide masks
exist, and both corrected canonical actions are legal.

Splits are deterministic by whole battle. Validation corrections are marked
`validation_only` and never `train_ready`. The recipe in
`config/datasets/reg_mb_dagger_v1.json` caps live corrections at 20%, defaults
to 10%, and reserves 90% of sampling mass for Regulation MB replay rehearsal.
The readiness gate requires at least 32 training and 8 validation corrections;
the current corpus has only 2/0, so DAgger fine-tuning remains blocked.
