# Milestone 4 diagnostic: does P3BS's switching collapse cost games?

November 25, 2026 · roadmap [milestone 4, recovery rule](BUILD_PLAN.md#4-develop-a-policy-that-generalizes-across-opponents-and-teams) · diagnostic only, design frozen before the run

The [localization study](M4_POLICY_ERRORS.md) found that P3BS never switches voluntarily. Switching carries about 10⁻¹³ of its probability, against 6–8% for its pre-teacher self; the tactical-teacher distillation removed it. The roadmap's recovery rule allows resuming a parked line on a new discriminating observation. This study tests whether that collapse costs whole games before proposing any training change. It plays no development or final family and promotes nothing; the teacher replication remains a separate, unfunded decision.

## Design

- **Contexts.** The value diagnostic's 96 training families. 384 contexts per ancestry against the original heuristic, balanced by sheet mode and side, with all arms on the same contexts and seeds on Pikapro.
- **Arms.**
  - `p3bs`: unchanged.
  - `restored`: P3BS, except at move requests with a legal switch. There, with the pre-fit learner's own total switch probability, drawn from a per-decision digest, it plays a switch sampled from the pre-fit learner's switch distribution. Everything else stays the P3BS action.
  - `prefit`: the pre-fit learner itself, as a reference.

  The pre-fit learner is the same ancestry's P3BS stage after typed migration and before the teacher fit.
- **Report.** Absolute scores; restored − P3BS, prefit − P3BS and restored − prefit, with crossed-family and ancestry 95% intervals; and the realized switch rate.
- **Reading.** A restored − P3BS lower bound above 0 makes switch restoration the next single-change candidate, for example a switch-mass floor during the teacher fit. Its development test would need fresh families, which is the owner's call. A null or negative result closes switching as a cause.

[Driver](../../scripts/selfplay_m4_switching.py). The smoke run (24 contexts, one ancestry) switched on 2 of 64 eligible decisions.

## Result

**Switching is closed as a cause.** Restoring voluntary switches at the pre-teacher rate did not help and slightly hurt. On 1,152 paired contexts on training families, restored − P3BS was **−1.8 points (95% −5.4 to +1.2)**, negative in all three ancestries (−0.3, −3.4, −1.8). [Report](../../tmp/selfplay-m4-switching-01/analysis/report.json) (sha256 `dd031fa7…`)

| Arm against the original heuristic | Score | Switches made |
|---|---|---|
| P3BS | 40.6% | 0 |
| P3BS with pre-teacher switching restored | 38.8% | 194 of 3,066 eligible decisions (5.1–8.4%) |
| Pre-fit learner (pre-teacher reference) | 12.0% | — |

The pre-teacher policy is far weaker, 28.7 points below P3BS (−37.3 to −20.2). That matches P3BS's original +26.8-point gain over its parent. Its switches were not the part worth keeping: grafting them onto P3BS gives back about 2 points. The collapse looks like a harmless side effect of distillation, at least against this opponent. Restoring switching as a training change is not proposed.

**Execution.** 3,456 games in 5.3 min (three ancestries in parallel). Training families only. Nothing promoted.
