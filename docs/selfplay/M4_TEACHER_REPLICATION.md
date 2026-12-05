# Milestone 4: prospective replication of the heuristic teacher

November 25, 2026 · owner decision of the same day · [sizing](M4_TEACHER_REPLICATION_SIZING.md) · **funded by the owner on November 26, 2026; complete: every gate passed** · basis `tmp/selfplay-m4-replication-01/basis` (sha256 `b4c5e458…`)

This is the replication the owner asked for: more independently trained lineages and a wider range of team matchups, with P3BS kept as the incumbent. The design below is fully specified and every stage has been smoke-tested. Freezing (`prepare`) writes rows only, so no reserved family is played until launch.

## Design

- **Lineages.** 9 new lineages in 3 cohorts of 3, trained with the original recipe by [`selfplay_lineage.py`](../../scripts/selfplay_lineage.py). Seeds are P3BM 2026112601–09, P3BO 2026112701–09 and P3BS 2026112801–09.
  - Each lineage is independent from seeded initialization through P3BO.
  - Within a cohort, the P3BS stage shares one tactical-teacher dataset and the cohort's three P3BO finals as opponents, exactly as the original three P3BS ancestries did.
- **Arms per new P3BS parent.**
  - **Control.** Milestone 3's control PPO: 24 rounds of 64 games, 2 epochs, the historical 32 teams, and the opponent cycle of 40 self, 12 heuristic and 4 each against `prior-0..2`.
  - **Teacher.** An original-heuristic warm start, then the same PPO rows. The warm start is the teacher study's recipe (512 steps of 64 on a separate optimizer, PPO moments unchanged) on 4,096 states the parent itself visited in 512 games on the 128 milestone 3 pool families.
- **Evaluation.** The **26 reserved development families**, one team each, on the pinned reference.
  - Each lineage plays parent, control and teacher on common contexts: 384 against the original heuristic and 384 against the conservative variant.
  - **Rotation.** In context *c* of lineage *l*, let *q* = *c* div 26. The owner family is *c* mod 26 and the opposing family is offset by 1 + (7*q* + 3*l*) mod 25. Side is (*q* + *l*) mod 2 and sheet mode is (*q* div 2 + *l* div 2) mod 2.
  - Within every lineage, each owner family plays all four side and mode cells against 14–15 opposing families. Across lineages it meets all 25, and every family pair appears in at least two side and mode cells (3.85 on average). A first draft alternated side with *c* mod 2, which with 26 families would have fixed each owner's side. It was caught by a coverage check before freezing.
- **Interval.** A crossed bootstrap over lineage, owner family and opposing family, with the lineage as the resampling unit (9). A cohort-level version (3 units) is reported as a sensitivity check and is not gated.
- **Gates.** Teacher development reopens only if every gate passes:
  - **Primary, teacher − control against the heuristic.** At least +5 points with a lower 95% bound above 0.
  - **Secondary, teacher − control against the variant.** At least +2 points with a lower bound above −5.
  - **Consistency.** At least 6 of 9 lineages positive on each opponent.
  - **Floor.** No lineage below −5 on either opponent.
  - **Parent check.** Teacher above parent against the heuristic.
- **Power.** The heuristic gate passes about 95% of the time if its true effect is +8. Both gates together pass about 33% of the time if the true variant effect is +3.1 and about 54% if it is +5. The [sizing](M4_TEACHER_REPLICATION_SIZING.md) has the full tables.
- **No final family is used.**

## Commands

From the repo root in Git Bash, after funding:

```bash
bash scripts/selfplay_m4_replication_pipeline.sh tmp/selfplay-m4-replication-01
```

The [pipeline](../../scripts/selfplay_m4_replication_pipeline.sh) sources the sealed launch environment and runs the following, three processes at a time:

| Step | Estimate |
|---|---|
| `prepare` | — |
| For each cohort: 3 × P3BM, then 3 × P3BO into the cohort root, then seal, dataset and 3 × P3BS | about 2 h per cohort |
| 9 control and 9 teacher arms | about 2.2 h |
| 9 × `play` | about 36 min |
| `analyze` | — |

The total is about 8.8 h. The [driver](../../scripts/selfplay_m4_replication.py) also exposes each stage separately.

## Readiness evidence

- **The original stages still run exactly.** Round 0 of P3BM (seed 2026102701) and of P3BO (seed 2026102801) reproduces exactly on today's checkout under the sealed launch environment: identical game hashes and post-update parameters ([sizing, Calibration](M4_TEACHER_REPLICATION_SIZING.md)).
- **The lineage chain.** It ran end to end on throwaway `2099…` seeds, one round per stage (`tmp/selfplay-lineage-smoke-01`):
  - P3BM;
  - three P3BO runs into a sealed cohort;
  - 2,127 cohort teacher labels;
  - typed migration, then a 512-step warm start, then one PPO round.
- **The replication driver** (`tmp/selfplay-m4r-smoke-01`, `-02`). On spent development families:
  - It loaded the smoke P3BS final under its saved contract.
  - It ran the control arm (73 s, one PPO round).
  - It ran the teacher arm (99 s): own-state collection, heuristic warm start with a contract-bound warm receipt, then PPO.
  - It played all three policies against both opponents.
  - Analyze computed the gates. That last run used copied scores for two pseudo-lineages, as a code-path check only.
- **Smoke-only bypasses.** The full-length ancestry and AdamW step checks (4,096 games and 256 steps) were bypassed, because one-round parents cannot meet them. Full runs meet them.
- **Tests.** `tests/selfplay/test_lineage_manifests.py` covers the P3BO seed-slot substitution and that the new contexts are disjoint from the archived ones.

## Run

The owner funded the replication on November 26, 2026 ("You may do both one by one with my permission"), together with a later local Showdown server download for milestone 7. The pipeline was launched under `scripts/run_with_power_hold.py`, which holds off idle sleep until the run ends and records its exit in `tmp/selfplay-m4-replication-01/power.json`. Basis sha256 `b4c5e4586c1c2b427dd209b418462e4cc7043e6b2673bca3704f50fa822ab88f`.

Before launch, the full self-play suite ran under the sealed launch environment: 3,429 passed, 88 failed, 90 errors. The failures are in historical tests that import none of this study's files, such as the runtime source-binding checks, so they predate it. Every test that touches the changed or new files passes: `test_pikapro_env`, `test_helper_opponent` and `test_lineage_manifests`. In this shell's own environment, the capability-scope tests also reject the three extra inherited environment variables.

**Cohort 0 receipts.** P3BM took 46–51 min, three in parallel, each ending at 128 steps. P3BO took 51–52 min, each ending at exactly 4,096 games and 256 steps, the original P3BO ancestry cursor. The cohort teacher dataset has 4,096 labels (3,130 train / 966 validation; the original split was 3,185 / 911). An early check saw about 115 s per P3BO round and briefly projected 12.5 h, but that was warm-up; the stage averaged about 49 s per round. The total is back near the original forecast, about 9.2 h.

**All 9 lineages trained** in about 7.1 h. Each new P3BS parent ended at exactly 1,536 PPO games and 304 steps, the original P3BS cursor. Cohort 0's teacher warm starts reached 82–83% training and 76–77% validation agreement.

**Arm-wave restart.** In the first control wave, the arms for 2026112801 and 2026112802 completed normally, each at 3,072 games and 352 steps in 20.8 min. The arm for 2026112803 stopped at its first line, the fresh-output check, with `ValueError: Fresh workspace tmp output required`; its folder did not exist. All three processes started together while one was creating the shared `arms/` parent, which made the Windows path resolution race. The pipeline stopped as designed (`logs/failure-01-arms-race.txt`, power hold released, `power-01.json`). No outcome had been produced or seen.

[`scripts/selfplay_m4_replication_continue.sh`](../../scripts/selfplay_m4_replication_continue.sh) creates the `arms/` and `plays/` parents before any wave and staggers job starts by 2 s. It keeps arms that completed normally and runs the remaining arms, plays and analysis (`power-02.json`). The retried arm's log replaced the failed one; the error text above is the original.

## Result

**Every gate passed, so teacher development reopens.** On 9 independently trained lineages and the 26 reserved development families (3,456 rotated contexts per policy and opponent, pinned reference), the teacher beat its matched control against both opponents. The lower bounds are well above the gates, and all 9 lineages were positive on both opponents. [Report](../../tmp/selfplay-m4-replication-01/analysis/report.json) (sha256 `67bcef92…`)

| Contrast (points, 95% crossed lineage × family interval) | Original heuristic | Conservative variant |
|---|---|---|
| **Teacher − control** (gate) | **+6.9 (+1.7 to +12.1)** | **+7.4 (+2.7 to +12.0)** |
| Per lineage | +14.1, +7.8, +7.6, +2.6, +4.7, +7.3, +6.5, +6.5, +4.9 | +6.2, +9.6, +6.8, +9.6, +7.8, +5.7, +9.6, +6.5, +4.4 |
| Cohort as unit (sensitivity) | +6.9 (+1.4 to +12.2) | +7.4 (+3.0 to +11.6) |
| Teacher − parent | +7.7 (+2.2 to +13.2) | +9.1 (+3.7 to +14.3) |
| Control − parent | +0.8 (−3.0 to +4.6) | +1.7 (−2.1 to +5.7) |

All screens passed:
- **Heuristic gate.** +6.9 ≥ +5 with a lower bound above 0.
- **Variant gate.** +7.4 ≥ +2 with a lower bound above −5.
- **Consistency.** 9 of 9 lineages positive on each opponent.
- **Floor.** The lowest lineage was +2.6.
- **Parent check.** The teacher beat its parent.

| Absolute score (95% interval) | Original heuristic | Conservative variant |
|---|---|---|
| Parent (new P3BS-style lineages) | 40.1% (34.9 to 45.8) | 36.0% (31.3 to 40.6) |
| Control | 41.0% (36.0 to 46.1) | 37.7% (32.6 to 42.7) |
| **Teacher** | **47.9% (43.4 to 52.3)** | **45.1% (39.9 to 50.4)** |

**What changed from the original study.** It found +5.2 against the heuristic (−7.0 to +17.4) and +3.1 against the variant (−18.1 to +22.4). With independent lineages and rotated matchups, both effects are clearly positive. The variant gain, flat before, is now as large as the heuristic gain. So the teacher is not just imitating the opponent it is scored against. Unchanged PPO alone adds about 1–2 points over the parent, as in milestone 3.

**What this does not yet establish.** Milestone 4's exit requires an absolute lower bound above 50% against the original heuristic, plus the independent panel's non-regression floor. The teacher's absolute bound is 43.4%, so no candidate is exit-qualified yet. Teacher development continues from here.

**Families.** These were the last unused development families: all 98 are now spent. The next development decision needs a new development pool, which is the owner's call: for example, unexposed training-corpus families (649 remain) promoted to development use before any outcome is seen. The 55 final families remain sealed.

**Execution.** About 11.5 h of wall time against the 9.2 h forecast: 7.5 h for the first pipeline and 4.0 h for the continuation. Lineage training took about 7.1 h. The overrun came mostly from evaluation and arm contention and the restart. Power holds were released after each part (`power-01.json`, `power-02.json`). No final family was played.

