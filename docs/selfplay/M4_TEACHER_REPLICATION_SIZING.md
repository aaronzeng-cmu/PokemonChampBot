# Sizing a prospective replication of the heuristic teacher

November 25, 2026 · owner decision of the same day · reads archived games only

**Answer: no informative replication with independently trained parents fits the two-hour budget.** The smallest informative design trains 6 new P3BS-style lineages. It needs about 5.5 hours of wall time (about 16 hours of compute), plus a thin driver that chains the three original stages, all of which reproduce exactly today. The recommended design, 9 lineages, needs about 8 hours. Even with nine lineages, the replication clears both existing gates only about one-third to one-half of the time, unless the teacher's true advantage over the variant is larger than measured. The variant gate is the binding one. **The decision is whether to fund it.** The 26 unused development families stay in reserve, and the 55 final families stay sealed.

[Sizing script](../research/m4_replication_sizing.py) · components and first grid: `tmp/selfplay-m4-sizing-01/report.json` · power grid: `tmp/selfplay-m4-sizing-02/grid.json`

## What an independent parent costs

The three P3BS ancestries are independent only from **P3BM**, which trained from seeded initialization. P3BO and P3BS continue each P3BM run, so a new seed of any later stage alone would still share its P3BM/P3BO ancestor with an existing lineage. A fully independent parent reruns all three stages with a new seed:

| Stage | Primary games | Optimizer steps | Recorded campaign |
|---|---|---|---|
| P3BM, three-team learner from scratch | 4,096 | 128 | 7.81 h for 6 runs, including evaluation and parity |
| P3BO, diverse continuation | 4,096 | 128 | 5.08 h for 3 runs, including evaluation |
| P3BS, typed teacher-mixed | 1,536, plus a 512-step teacher fit on saved P3BO states | 48 | 7.98 h for 3 seeds × 5 arms |
| **Per new lineage** | **9,728** | **304, plus 512 teacher steps** | |

The archived per-seed training sums are 37–40 min for P3BM and 37–41 min for P3BO, each on its original engine. The P3BS stage takes about 23 min on Pikapro. One lineage is therefore about 1.7–2.2 h of compute. All three stages run on today's checkout and reproduce exactly (see Calibration below), so no port is needed.

**Arms per new parent.** A teacher warm start (4.7 min), the teacher's PPO (17.9 min) and the matched control's PPO (17.9 min), all measured in the teacher study.

**Evaluation per parent.** Parent, control and teacher on common contexts against both opponents, on the pinned reference at about 0.3 s per game.

| Design | New lineages | Contexts per lineage (heuristic / variant) | Wall time, 3 processes | Compute |
|---|---|---|---|---|
| Not independent: new P3BS-stage seeds from the existing P3BO parents | 3 | 384 / 384 | ~1.3 h | ~4 h |
| Smallest informative | 6 | 576 / 384 | ~5.5 h | ~16 h |
| **Recommended** | **9** | **384 / 384** | **~8 h** | **~23 h** |
| Large | 12 | 576 / 384 | ~10.5 h | ~31 h |

The first row fits in two hours, but it is not a replication by your criterion. Its parents share three P3BO ancestors, so the interval would still have three clusters.

## Calibration: the lineage recipe still runs exactly

Two single-round reproductions, with no families and no new training credit:
- **P3BM.** Round 0 of seed 2026102701 (latest arm) reproduced exactly on today's checkout with the original three-team native stack: the same 64 game hashes, 975 boundaries and 877 learner samples, and identical update metrics including the post-update parameter hash.
- **P3BO.** Round 0 of seed 2026102801, continuing from that P3BM final, reproduced exactly with the original diverse stack: the same hashes, 756 samples, step cursor 130 and post-update parameters.
- **P3BS.** Its stage already runs on Pikapro (milestones 1–3).

**The forecast's port is unnecessary.** A new lineage needs new seeds, fresh schedules and a thin driver that chains the three stages without their campaign evaluation suites. The sealed stacks bind the launch environment's inherited keys, so the reproduction ran under [`launch-env.sh`](../../tmp/selfplay-m4-lineage-calibration-01/launch-env.sh): base `CONDA_PREFIX` and the standard `PATHEXT`, with this shell's three `NODE`/`PYTHON` additions removed. Its digest matches the sealed fingerprint.

Measured round costs here: P3BM 33 s collection plus 6 s update; P3BO 56 s per round including its behavior audit. Archived per-seed sums are 37–40 min for P3BM's 64 rounds and 37–41 min for P3BO's. A lineage is therefore about 1.7–2.2 h of compute, and the design table above stands. The 9-lineage design needs about 8–9 h of wall time with three lineages at a time, plus about 1–2 h to build and smoke-test the chaining driver.

## Lineage driver: built and smoke-tested

[`scripts/selfplay_lineage.py`](../../scripts/selfplay_lineage.py) trains a new independent lineage with the original stage code, changing only seeds and schedules. Run every stage under the sealed launch environment.

| Command | What it does |
|---|---|
| `p3bm --seed S1 --out DIR` | 64 rounds of the three-team native learner from seeded initialization |
| `p3bo --seed S2 --parent DIR --cohort ROOT` | 64 diverse rounds into a shared cohort root |
| `cohort --cohort ROOT --seeds B1 B2 B3` | Seals the cohort's three P3BO runs and merges their schedules |
| `dataset --cohort ROOT --p3bs-seeds ...` | Builds the cohort's own 4,096 tactical-teacher labels from P3BO rounds 0, 31 and 63 |
| `p3bs --seed S3 ...` | Typed migration, the 512-step teacher warm start, then 24 typed-teacher-mixed PPO rounds on Pikapro |

The campaign evaluation suites, recovery replays and approval wrappers are left out.

**Two couplings are inherited from the original P3BS cohort.** They are kept so the new parents are faithful copies of P3BS:
- The cohort's three lineages share one pooled teacher dataset.
- Each lineage samples the cohort's three P3BO finals as `prior-0..2` opponents.

P3BM through P3BO are fully independent per lineage. So 9 lineages form 3 cohorts of 3, and the replication's interval should resample lineages; whether to cluster by cohort is a design choice to freeze. The P3BO stage puts the new seed in the first slot of the admitted three-seed design, because the pool admission binds that shape. `tests/selfplay/test_lineage_manifests.py` checks the substitution and that the new contexts are disjoint from the archived ones.

**Smoke run** (`tmp/selfplay-lineage-smoke-01`, seeds `2099…`, not for reuse): one P3BM round (104 s), three one-round P3BO runs into a sealed cohort (about 2 min each), and 2,127 teacher labels from their round 0. Then the P3BS stage: typed migration, a 512-step warm start (84% training and 78% validation agreement with the tactical teacher) and one PPO round (64 games, 30 s), 251 s in all. The only bypassed checks were the full-length ancestry checks (4,096 games and 256 steps). One-round parents cannot meet them, and full runs do.

**What a funded run still needs.** A launcher for 3 cohorts × 3 lineages. A loader that turns each new P3BS final into the teacher study's parent, with its PPO optimizer moments, for the matched teacher and control arms. The rotated 26-family evaluation panel. All three reuse existing code.

## Variance components from the archived games

Paired outcome differences per context from the teacher evaluation (576 + 192 contexts) and milestone 3's evaluation (576 contexts), by method of moments:

| Contrast | Mean | Lineage means | Context SD | Between-lineage SD | Within-lineage SE |
|---|---|---|---|---|---|
| Teacher − control, heuristic | +5.2 | +6.2, +13.0, −3.6 | 0.56 | **7.4** | 4.0 |
| Teacher − control, variant | +3.1 | −4.7, +1.6, +12.5 | 0.55 | 5.0 | 7.1 |
| Teacher − parent, heuristic | +9.7 | +11.5, +15.1, +2.6 | 0.54 | 5.1 | 3.9 |
| Control − parent, heuristic | +4.5 | +5.2, +2.1, +6.2 | 0.43 | 0.0 | 3.1 |
| M3 candidate − control | −0.4 | −1.0, −1.6, +1.6 | 0.46 | 0.0 | 3.4 |
| M3 control − parent | +2.4 | −1.6, +3.6, +5.2 | 0.44 | 1.5 | 3.2 |

All values except the context SD are in points. Pooled over the six contrasts, the between-lineage SD is **4.2 points**. Each estimate rests on three lineages (2 degrees of freedom), so the power grid uses both the pooled value and each contrast's own value. The family-pair component is small against the heuristic and about 13 points against the variant.

**Your review's point holds.** In the original panels each owner family met only two opposing families, always on the same side and sheet mode, so owner and opponent effects cannot be separated. The simulation assumes equal owner and opponent components. The replication design fixes the confound: across a lineage's 384 contexts, each of the 26 owner families meets about 15 of the 25 other families, on both sides and in both sheet modes.

## Power of the existing gates

The simulation applies the same crossed-family and ancestry bootstrap to synthetic replications on the 26 unused families with rotated matchups. With more than three lineages, the consistency screen becomes at least two-thirds of lineages positive. The per-lineage floor stays at −5. At the original design (3 lineages × 192 contexts), the simulated interval was ±10.5 against the observed ±12.2, so the model is roughly calibrated.

| Heuristic gate (+5, lower bound > 0) | True +5 | True +8 | True +10 | Half-width |
|---|---|---|---|---|
| 6 lineages × 576, pooled lineage SD | 38% | 90% | 97% | ±5.0 |
| 9 lineages × 384, pooled | 33% | 95% | 97% | ±4.9 |
| 9 lineages × 384, own SD (7.4) | 17% | 57% | 85% | ±5.7 |
| 12 lineages × 576, own SD | 23% | 50% | 72% | ±4.6 |

| Variant gate (+2, lower bound > −5) | True +2 | True +3.1 (measured) | True +5 | Half-width |
|---|---|---|---|---|
| 6 lineages × 384, pooled | 38% | 47% | 72% | ±8.1 |
| 9 lineages × 384, pooled | 33% | 35% | 57% | ±7.1 |
| 12 lineages × 384, pooled | 28% | 57% | 62% | ±6.9 |

**What limits the replication.**
- **The heuristic bar.** A true effect at the +5 bar passes about one time in three, because the point estimate itself must reach +5. Against the parent, the teacher measured +9.7 in its formal test and +4.7 in the [cross-play panel](M4_CROSSPLAY_PANEL.md), so the heuristic gate is very likely to pass at 9 lineages if that advantage is real.
- **The variant gate.** The measured +3.1 sits just above the +2 bar, and the variant's family-pair variance keeps the interval near ±7 points. More lineages help little.
- **The −5 floor.** It is checked separately for every lineage, so more lineages give more chances to fail. With the pessimistic lineage SD, the floor alone fails about 10–40% of 9–12-lineage replications that pass every other screen. The table's rates include it.

Combining both opponents as independent, the 9-lineage design clears both gates about **33% of the time if the true variant advantage is +3.1, and about 54% if it is +5**.

## Recommendation

1. **If you fund it, run 9 new lineages** with 384 + 384 rotated contexts each, on the 26 reserved development families. That is about 8–9 hours of wall time, after building and smoke-testing the stage-chaining driver (about 1–2 h). Freeze the design and gates, including the two-thirds consistency rule and the −5 floor, before training. Teacher development reopens only if both gates and the parent check pass.
2. **If not, keep the teacher line parked.** P3BS stays the incumbent, and the families stay reserved.
3. **Settle one point before freezing either way.** The variant gate decides this replication's outcome more than the heuristic gate does. If you want an informative test of the teacher's general strength, keep the variant gate as is. Revisiting it would be a change of standard, not a sizing choice.
