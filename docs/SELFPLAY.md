# VGC self-play policy: models, training and qualification

The deployed doubles policy is `NativeSlotPolicyV2` trained by PPO self-play on the
[`pikapro`](https://pypi.org/project/pikapro/) Champions simulator (PyPI `pikapro==0.3.0`) and
qualified on the pinned Pokémon Showdown engine (`fa76963`, Regulation M-D). The Switch advisor
and the exhibition both load it. Evidence for the current model lives in [evidence/](evidence/).

[Current deployment and priorities](#current-deployment-priority) · [Doubles experiments](#doubles-roadmap-for-encore-disable-and-perish-trap) · [Singles roadmap](#regulation-m-d-singles-model-roadmap) · [Switch validation](AGENT_HANDOFF.md#switch-vision-roadmap)

## Checkpoints

Checkpoints are local files under `cluster_artifacts/<run>/final.pt` (git-ignored `*.pt`; the
`summary.json` and `metrics.jsonl` next to them are tracked). Back them up outside the repo.

| Run | Role | Games | `model_sha256` |
|---|---|---|---|
| `md_tranche_v3_5m_spread_prio_seed0` | **Promoted default since Dec 8** (Switch advisor, Switch Play, exhibition, Showdown play; roster v3, parent v2) | 26.21M cumulative | `7eb69c3dde97…` |
| `md_tranche_v4_5m_r4_seed0` | Candidate, **failed the Dec 8 gate** (ties v3); roster v4, parent v3 | 31.46M cumulative | `27b68b14c2c4…` |
| `md_tranche_v2_5m_85md_seed0` | Previous default (Dec 5–8); parent of v3, pinned anchor in v4 | 20.97M cumulative | `dca7f21449dc…` |
| `md_tranche_5m_seed0` | Previous M-D model (v1); parent of the v2 bundle | 15.73M | `e53b3775ac36…` |
| `w256_10m_seed0` | Frozen M-C baseline, regression control | 10.49M | `66ee577b…` |

All five Doubles policies use `width=256`. v2 used an 85% M-D team sampling probability. Its 1,414-team roster contains 493 M-D entries and 921 carryovers. [Training roster](../data/reg_md/md_train_roster_v2.json)

## v2 qualification (Showdown `fa76963`, mirrored CTS+OTS, release sampling)

From [md-v2-qualification-final60.json](evidence/md-v2-qualification-final60.json):

| Arm | Score | 95% CI | Games |
|---|---|---|---|
| v2 vs v1, sealed 60-family panel (2 pairings) | **55.62%** (+39.3 Elo) | 51.25–60.00% | 480 |
| v2 vs `MDJointHeuristic`, dev24 | 82.29% | 73.96–89.58% | 96 |
| v2 vs `MDJointHeuristic`, sealed 60 | 75.42% | 69.58–81.67% | 240 |
| v2 vs w256 M-C baseline, sealed 60 | 52.50% | 46.25–58.75% | 240 |
| v2 vs v1 with the Switch Ranked team (`teams/reg_md_team.txt`), 30 opponents | 45.00% | 36.67–53.33% | 120 |
| Same, all 60 held-out panel teams × 4 seeds ([md-v2-switch-team-h2h.json](evidence/md-v2-switch-team-h2h.json)) | **52.92%** (+20.3 Elo) | 49.27–56.56% | 960 |

The wider run includes the Switch team in every matchup and alternates which policy pilots it. Its interval crosses 50%. To measure the effect for the actual user, have v1 and v2 each pilot the same Switch team against the same frozen opposing policy, roster and seeds. Report that paired difference separately. The 60-family panel is spent. Seal a fresh panel for the next candidate.

## v3 qualification (Dec 8, sealed `md_final_panel_v2.json`)

v3 = `cluster_artifacts/md_tranche_v3_5m_spread_prio_seed0/final.pt` (file `8461fdac…`, model `7eb69c3d…`), trained on
Engaging from bundle 03 (job 31975746, 11.9 h on one A100 at 440k games/h, 5,242,880 games on roster v3). Copied back
Dec 8; the hashes match the cluster file. Report: [md-v3-qualification-final60v2.json](evidence/md-v3-qualification-final60v2.json)
(its arm keys keep the v2 names: `v2` = candidate v3, `v1` = incumbent v2).

| Arm | v3 score | 95% CI | Games |
|---|---|---|---|
| v3 vs v2, sealed panel v2 (2 pairings) | **56.46%** (+45.1 Elo) | 52.29–60.42% | 480 |
| v3 vs w256 M-C baseline, sealed panel v2 | 66.25% | 60.83–72.08% | 240 |
| v3 / v2 vs `MDJointHeuristic`, sealed panel v2 | 74.17% / 79.58%, paired **−5.42 pp** | −11.25 to +0.42 pp | 240 each |
| v3 vs `MDJointHeuristic`, dev24 | 69.79% (v2 on Dec 5: 82.29%) | 60.42–79.17% | 96 |
| v3 vs v2, Switch team, 30 panel opponents (mirrored) | 58.33% | 51.67–65.00% | 120 |

v3 passes the head-to-head gate and beats the M-C baseline far more clearly than v2 did (52.5%), but it is somewhat
weaker against the scripted heuristic. Panel v2 is now spent.

**Paired own-team pilot test** (`qualify_md_checkpoint.py --pilot-teams`, new Dec 8): each policy pilots the same own
team against the same frozen `MDJointHeuristic`, opposing team (60 held-out panel-v1 teams), CTS/OTS, seat and
seeds (4 repeats; 1,920 games per team per comparison); interval = bootstrap over opposing teams.

| Own team | v2 − v1 | v3 − v2 |
|---|---|---|
| `teams/reg_md_team.txt` | **+5.10 pp** (+0.93 to +9.48; 86.35% vs 81.25%) | +1.98 pp (−2.19 to +6.15; 88.33% vs 86.35%) |
| `teams/reg_md_switch_roster/registeel_raichuy_floette_a1586526.txt` | −3.75 pp (−8.02 to +0.52) | +3.12 pp (−0.83 to +7.40; 89.17% vs 86.04%) |

[v2 − v1](evidence/md-pilot-v2-vs-v1-own-teams.json) · [v3 − v2](evidence/md-pilot-v3-vs-v2-own-teams.json). On both saved teams the v3 point estimate is higher, but each interval includes a loss. Keep both fixed-team comparisons alongside the panel-wide result.

## v3 deployment (Dec 8)

v3 is the default checkpoint for the Switch advisor and Switch Play (`switch_live_advisor.DEFAULT_CHECKPOINT`), the
exhibition (`md_tranche_v3_5m_spread_prio_seed0_policy` / `_search`), `play_showdown_v2.py`, and the qualifiers'
incumbent. v2 stays in `cluster_artifacts/` for A/B (`--checkpoint`). Checks: [md-v3-deployment-check.json](evidence/md-v3-deployment-check.json).

- **Switch advisor scorecards** (same code and cached frames, only the policy swapped): dev 19/19, 17:11 28/28,
  20:05 23/23 coverage; 0 wrong-slot / fabricated-pass / illegal-target either way; slot, HP and field scores and
  5/5 perturbations unchanged; policy p95 ~3.3 ms. Advice differs on 25 of 70 decisions (7/19, 12/28, 6/23), including
  every team preview but one. The one scorecard change: at the 17:11 B1 forced switch v3 re-sends "switch 3" three
  times where v2 alternated 5/3/5, counted as 2 more same-turn duplicates.
- **Aurora Veil guard:** still needed. With the guard off and Snow cleared, v3 puts a failing Veil top-1 in 2 of 40
  decisions (max 100%), like v2. v3 picks Veil more often when it works (top-1 9 vs 4 of 40 as tracked).
- **OTS search on v3** (`qualify_md_search.py --mode final_confirm --pairs 120`, panel v1, same pairings and seeds
  as the v2 confirmation; v2's greedy-vs-heuristic matchup reproduces exactly at 187/240):

  | Matchup (240 games) | v2 | v3 |
  |---|---|---|
  | search vs greedy | 57.08% (+49.6 Elo) | 54.17% (46.7–62.3%, +29.0) |
  | search vs sampled | 62.08% | 55.83% (46.2–65.0%) |
  | greedy vs `MDJointHeuristic` | 77.92% | 77.50% |
  | search vs `MDJointHeuristic` | 77.50% | 79.17% |

  0 timeouts and 0 rejections; search p50/p95 ~0.8/1.2 s with 8 games in parallel. Search still helps v3 against the
  heuristic, but its edge over v3's own greedy play is smaller and not significant.
- **Illusion fix** (found by the first search run, which crashed with `Disjoint legal commands in searcher`): Zoroark
  switched in disguised as its active ally; `ShowdownChannelSession` cleared the real ally's slot and `|replace|` never
  restored it, so the bot saw no target and had no legal move. A switch-in naming a living Pokémon already active in the
  other slot is now treated as Illusion. The searcher and the exhibition's policy path also rank Showdown's commands
  when the channel mask disagrees with all of them (search fallback reason `mask_mismatch`) instead of raising.
  Test: `test_illusion_disguised_as_active_ally_keeps_the_real_one_targetable`.
- `tests/test_switch_state_machine.py::test_dec6_1024_party_screen_opp_hp_bars_and_t2_force_switch` now pins v2: it
  asserts v2's Rillaboom → Heatran flip on live opponent HP; v3 picks Rillaboom at ~100% either way.
- Exhibition local proof PASS on v3 (CPU, cold start 41 ms, turn p95 217 ms); Switch Play smoke 12/12 PASS on v3.

## v4 qualification (Dec 8, sealed `md_final_panel_v3.json`): not promoted

v4 = `cluster_artifacts/md_tranche_v4_5m_r4_seed0/final.pt` (file `5c95e1f8…`, model `27b68b14c2c4…`): v3 continued
for 5.24M games on roster v4 (anchors v3/w256/v1/v2), Engaging job 32218390 (Dec 8 07:31–20:07 EST, one requeue at
the 12 h limit). All 23 copied files match the cluster's sha256 list.

Panel v3 ([md_final_panel_v3.json](../config/selfplay/md_final_panel_v3.json), sha `16c48507…`) was sealed before any
v4 result was read: `seal_md_final_panel.py` on a Dec 9 UTC corpus refresh (`--limitless-limit 300`; 2,231 teams,
1,251 families) picked 60 of the 99 families that appear in no training roster (v1–v4, carryover included), the dev
pool or panels v1/v2. All 60 are Limitless open-team-sheet lists with nature-inferred spreads (no published EVs);
89 species. Report: [md-v4-qualification-final60v3.json](evidence/md-v4-qualification-final60v3.json) (arm keys
keep the v2 names: `v2` = candidate v4, `v1` = incumbent v3).

| Arm | v4 score | 95% CI | Games |
|---|---|---|---|
| v4 vs v3, sealed panel v3 (2 pairings) | **49.79%** (−1.4 Elo) | 45.21–54.37% | 480 |
| v4 vs w256 M-C baseline, sealed panel v3 | 65.42% | 59.58–71.25% | 240 |
| v4 / v3 vs `MDJointHeuristic`, sealed panel v3 | 74.17% / 80.00%, paired **−5.83 pp** | −13.33 to +1.67 pp | 240 each |
| v4 vs `MDJointHeuristic`, dev24 | 78.12% | 70.83–85.42% | 96 |
| v4 vs v3, Switch team, 30 panel opponents (mirrored) | 49.17% | 39.17–59.17% | 120 |

Own-team pilot test (v4 − v3, [md-pilot-v4-vs-v3-own-teams.json](evidence/md-pilot-v4-vs-v3-own-teams.json)):
`reg_md_team.txt` −2.92 pp (−6.46 to +0.42; 85.42% vs 88.33%), Registeel team +1.46 pp (−1.35 to +4.38; 90.62% vs
89.17%). v4 ties v3 head-to-head and is no better on either own team, so v3 stays the default. Panel v3 is now spent.
A further low-LR continuation on more teams did not add strength; the next model needs a different lever.

## Best-team ranking, Dec 8 (v3 policy)

`evaluate_md_team_pool.py` with v3 piloting both sides on the refreshed corpus (published 4–6/6 spreads, one team per
family: 517 families incl. 227 exact 6/6; Stage 1 16 opponents, 33,088 games; Stage 2 round-robin of the top 20 plus
`teams/reg_md_team.txt`, 2 seeds, 1,680 games; 4 min on the RTX 4080 SUPER).
Report: [md-team-pool-published-v3.json](evidence/md-team-pool-published-v3.json). Stage 2 (round-robin among finalists):

| # | Team | WR (95% CI) | EVs | Paste |
|---|---|---|---|---|
| 1 | Registeel / Incineroar / Rillaboom / Raichu / Basculegion / Floette-Eternal | 68.8% (61.2–75.4) | 5/6 | `pokepast.es/a15865267f5f0a0c` |
| 2 | Regieleki / Sneasler / Froslass / Dragonite / Kingambit / Rillaboom | 63.1% (55.4–70.2) | 6/6 | `pokepast.es/36f247fdf420a05a` |
| 3 | Froslass / Heatran / Rillaboom / Basculegion / Staraptor / Kingambit | 60.0% (52.3–67.3) | 5/6 | `pokepast.es/9d6744f0b29964a9` |
| 4 | Froslass / Regice / Basculegion / Sneasler / Heatran / Pawmot | 58.8% (51.0–66.1) | 6/6 | `pokepast.es/b41f265c78ae55d1` |
| 5 | Staraptor / Tyranitar / Excadrill / Latios / Rillaboom / Heatran | 57.5% (49.8–64.9) | 4/6 | `pokepast.es/c50ceb4e2bf69f39` |

The Registeel team is #1 under both v2 (Dec 6, 67.5%) and v3. Own Switch team: #197/517 in Stage 1 (56.9%),
#18/21 in Stage 2 (38.8%). Stage 1 leaders regress in Stage 2 (Stage 1 #1, Froslass / Salamence / Heatran /
Kingambit / Sneasler / Rillaboom at 76.6%, finishes #17), so read Stage 2 for the top of the table.

## Search imitation and a wider model (Dec 8)

**Search imitation does not transfer.** `src/doubles/selfplay/fork_search.py` runs a one-turn matrix-game search on
copies of the true pikapro battle (`Battle.fork`), so it knows the opponent's exact HP and stat points. As a player it is
strong (pikapro, open sheets, mirrored: 85.8% ±6.2 vs sampled v3, 75.8% ±7.7 vs sampled v2), but v3 fine-tuned on 245k
of its decisions ties v3 (50.5% / 50.3% ±4.0 greedy, 600 games): students match ~37% of its choices on held-out
positions, against the search's own 75-83% self-agreement. Its edge comes from information the policy cannot see.
Evidence: [md-fork-search-imitation-dec8.json](evidence/md-fork-search-imitation-dec8.json).

**Wide model (width 512, 5.5M parameters).** `scripts/distill_wide_student.py` distils v3 into the wider network
(2.34M decisions, KL 0.29, 81% top-1 agreement); in pikapro it ties v3 greedy (50.3% ±4.0) and trails it slightly when
sampling (45.3% ±4.0). `scripts/selfplay_md_engaging_package_wide.py` packages fresh PPO from that student with v3, v2,
v1 and w256 as pinned anchors (the trainer sizes each anchor from its own weights). Training speed is
simulator-bound: 414k games/h at width 512 vs 422k at 256 locally. Bundle 06 was submitted on December 9 (gate 32392290, training 32392291). The December 10 checkout has the distilled student and local gate results. Cluster completion and qualification of the trained checkpoint are unverified.

| Tool | Command |
|---|---|
| Search targets | `python scripts/fork_search_datagen.py --games N --workers 12 --out build/search_targets/<run>` |
| Train a student on them | `python scripts/train_search_student.py --data <run> (--init <final.pt> \| --width 512) --out build/students/<name>` |
| Distil into a wider net | `python scripts/distill_wide_student.py --rounds 600 --out build/students/<name>` |
| Quick pikapro head-to-head | `python scripts/eval_pikapro_h2h.py --a <a.pt> --b <b.pt> --pairs 300 --play greedy` |
| Wide Engaging bundle | `python scripts/selfplay_md_engaging_package_wide.py --init <student final.pt> --out tmp/<bundle>` |

## OTS test-time search

[slot_v2_search.py](../src/doubles/selfplay/slot_v2_search.py) runs a simultaneous Bayesian
matrix-game search over actor-visible worlds sampled from a leak-free stat-point prior built from the
training roster (8,484 sets). Qualified config: `alpha=0.40, W=2, K=6, C=2, min_row_prob=0.02,
min_value_gain=0.01, deadline=4000 ms`, greedy fallback on CTS, preview, forced switch or deadline.

[960-game OTS confirmation](evidence/md-v2-search-final60-confirm.json): 57.08% vs v2 greedy
(CI 50.0–64.7%), 62.08% vs v2 sampled (52.7–70.9%), 77.50% vs `MDJointHeuristic` (greedy 77.92%),
0 rejections, 0% timeouts. [Latency](evidence/md-v2-search-latency.json): 255 ms p50 / 593 ms p95
single-user GPU. The exhibition exposes it as `<model>_search` (`--search`); since Dec 8 that is
`md_tranche_v3_5m_spread_prio_seed0_search` ([v3 numbers](#v3-deployment-dec-8)).

## Tools

All commands run from the repository root with the `PokemonChampBot` environment. Battle tools need
the pinned engine: `python scripts/setup_showdown_engine.py`.

| Task | Command |
|---|---|
| Train / continue a run | `python scripts/selfplay_slot_v2_train.py --config <cfg.json> --out <dir> [--transfer-from <final.pt>] [--resume-from <dir>/latest/...json]` |
| Build the cluster bundle (v3) | `python scripts/selfplay_md_engaging_package_v3.py --out tmp/md-engaging-bundle-03` |
| Refresh competitive M-D teams | `python scripts/fetch_md_competitive_teams.py` |
| Seal v3 final panel + spread-prioritized roster | `python scripts/build_md_v3_datasets.py` |
| Seal a fresh final panel from a refreshed corpus | `python scripts/seal_md_final_panel.py --corpus <md_competitive_teams.json> --out config/selfplay/md_final_panel_vN.json` (excludes dev pool, all panels and all training rosters) |
| Pool-wide best-team discovery | `python scripts/evaluate_md_team_pool.py --pool <corpus.json> --stage1-opponents 16 --top-k 20 --stage2-seeds 2 --out docs/evidence/md-team-pool-published-v3.json` |
| Gate a new Showdown pin / regulation | `python scripts/selfplay_md_release_gate.py --out tmp/<gate>` |
| Dev24 eval vs `MDJointHeuristic` | `python scripts/selfplay_md_zero_shot_eval.py --ckpt <final.pt> --out tmp/<eval>` |
| Promotion gate (candidate vs incumbent) | `python scripts/qualify_md_checkpoint.py --candidate <final.pt> --final-panel <panel.json> --out tmp/<q>/report.json` |
| Search qualification | `python scripts/qualify_md_search.py --mode final_confirm --pairs 120 --alpha 0.40 --min-row-prob 0.02 --min-value-gain 0.01 --final-panel <panel.json> --out tmp/<q>` |
| Switch-team comparison only | `python scripts/qualify_md_checkpoint.py --switch-team-only --candidate <new.pt> --incumbent <old.pt> --final-panel <panel.json> --out tmp/<q>/report.json` |
| Play on a Showdown server | `python scripts/play_showdown_v2.py --games 4` (local pinned server vs pikapro `simple_heuristics`; `--accept`/`--challenge USER`/`--server`) |
| Score a checkpoint on the live-mistake casebook | `python scripts/eval_policy_casebook.py --checkpoint <final.pt> --out tmp/<c>.json` (cases in `config/selfplay/md_policy_casebook_v1.json`: Body Press into Sableye, Fake Out into Annihilape, double-target leaving a 7% attacker, Protect into revealed Encore; lower `bad` is better) |
| Move-usage study (status moves, Encore) | `python scripts/study_policy_move_usage.py --checkpoint <final.pt> --games 1500 --out tmp/<u>.json` (add `--encore-side` for Encore use and Protect-under-Encore rates) |

`selfplay_md_engaging_package_v3.py` packages the spread-prioritized v3 tranche (parent `md_tranche_v2_5m_85md_seed0`, pinned historical anchors `w256`/`v1`/`v2`, low-LR/low-entropy schedule, and `evaluate_md_team_pool.py`).

## Current deployment priority

**December 13, 2026 · Hold both Switch defaults.** Use Doubles v3 (file `8461fdacd862…`, parameters `7eb69c3dde97…`) and [Singles tranche 4 seed 0](#regulation-m-d-singles-model-roadmap). Verify both hashes from each run. The December 6 replay receipts are for Doubles v2. Switch Play ranks the policy’s choices using the reconstructed request. Test [what the model received](AGENT_HANDOFF.md#project-roadmap) separately from how well it played with correct inputs. Preserve legal choices and learned rankings.

| Decision | Evidence and next step |
|---|---|
| Keep v3 | It scored 56.46% against v2 across 480 games. [V4](evidence/md-v4-qualification-final60v3.json) scored 49.79% against v3 (95% interval 45.21–54.37%). The status pilots also fell short. Switching after Fake Out lost ground in the attack control and on separate validation families. |
| Keep open-sheet search optional in the exhibition | Search scored 54.17% against greedy v3 (46.7–62.3%). Measure gains, latency and timeouts separately when changing search. It does not run in Switch Play. |
| Recover results before another large run | Check Engaging job `32392291` from bundle 06. The trained width-512 checkpoint is absent locally. Verify provenance and hashes, then compare with v3 on development teams if recovered. The [distilled initializer](#search-imitation-and-a-wider-model-dec-8) has its own results. |
| Reserve fresh opponents | Doubles final panels v1–v3 have all been used. The last selection took 60 of 99 eligible families, leaving at most 39 from that pool. Refresh the corpus, exclude training, development and previous final families, then [seal a fresh panel](../scripts/seal_md_final_panel.py) before the next promotion test. Keep the Singles final sealed. |

For a Doubles promotion, freeze the candidate, evaluation settings and tolerances before scoring. Require the paired head-to-head 95% lower bound above 50% against v3 on fresh teams. Check the independent heuristic and both own-team comparisons (`qualify_md_checkpoint.py --pilot-teams`). Publish uncertainty for each, including possible regressions. Repeat the [deployment checks](#v3-deployment-dec-8). The [release check](../scripts/selfplay_md_release_gate.py) reports current-format readiness independently of the optional archived engine. A simulator result cannot qualify the [live reader](AGENT_HANDOFF.md#switch-vision-roadmap).

## Doubles roadmap for Encore, Disable and Perish Trap

**December 10 baseline.** Keep v3 as the reference. In the six-case advisor replay, Registeel puts 98.25% on Protect with Encore revealed and 99.50% with the reveal removed from the same position. In 1,500 sampled v3 self-play games, v3 used Encore on 113 of 1,309 selectable opportunities, Disable on 0 of 70, and Perish Song on 14 of 199. In the separate 600-game Whimsicott study, it chose Encore after an opposing Protect on 18 of 220 turns (8.2%), compared with 86 of 975 other turns (8.8%). These are exposure and decision measurements. The December 11 panel below measures scripted specialists. A held-out evaluation against independent pilots remains open. [Casebook](../config/selfplay/md_policy_casebook_v1.json) · [Move-usage study and counting method](../scripts/study_policy_move_usage.py)

Counting each team once in the current-regulation portion of [training roster v3](../data/reg_md/md_train_roster_v3.json), 383 of 1,502 teams carry Encore, 20 carry Disable, 31 carry Perish Song, and five carry all three. The last count measures move co-occurrence. It omits other trap cores and says nothing about which four Pokémon are brought or how often the line is executed. Count actual locks, trapped turns and countdowns alongside team selection in future runs.

**Development work completed December 11–12.** The team built and replayed the specialist panel, verified public-history features across training, Showdown and recorded Switch positions, and ran the four matched training arms below. Keep the independent opponent test open. Defer deeper exhibition search until the cheaper policy experiment shows which decisions benefit from a longer horizon.

**December 13 casebook check.** With v3 the [six recorded positions](../config/selfplay/md_policy_casebook_v1.json) still expose errors outside the trap matchup. The policy assigns 97.79% to Body Press into Sableye and 99.28% to both allies targeting the same opponent while a low-HP threat survives. Track these cases with the Encore pair on every candidate. Compare alternative legal targets and partner actions in the simulator before using them for training. These are action probabilities on selected boards.

**December 11 development benchmark.** Frozen v3 (`7eb69c3dde97`) played both saved Switch rosters against eight opponent families, with six seeds, both seats, and both closed and open sheets. Each specialist landed its intended effect. All 384 games finished with zero engine rejections. The specialist teams come from training roster v3 and the two ordinary teams come from the development pool. [Panel](../config/selfplay/doubles_status_dev_v1.json) · [Scorecard](evidence/doubles-status-dev-v1.json)

| Opponent group | v3 wins | Closed sheets | Open sheets | Observed effect on v3 |
|---|---|---|---|---|
| Encore | 70/96 (72.9%) | 36/48 | 34/48 | 52 locks, 26 failed Encored moves, 4 Struggles |
| Disable | 89/96 (92.7%) | 43/48 | 46/48 | 93 locks from Disable, 29 blocked actions, 10 Struggles |
| Perish Trap | 92/96 (95.8%) | 44/48 | 48/48 | 108 Perish KOs across 450 active-slot turns with a countdown, including 160 with confirmed trapping |
| Ordinary | 94/96 (97.9%) | 46/48 | 48/48 | No Encore or Disable locks |

Of the 108 Perish KOs, 46 had a legal switch at count one, 38 had a living reserve and no switch in the request, and 24 had a switch marked uncertain by Showdown. Legal switch windows are per occupant and can share a reserve. The 46 KOs with a legal switch occurred in 30 games that v3 won. No loss met the forced-loss criterion, where every surviving ally reached count one with no legal replacement or revival and the opponent had a living reserve. A separate engine fixture verifies that the partner can remove Mega Gengar at count two and open a switch at count one. [Decision fixtures](../tests/selfplay/test_doubles_status_matchups.py)

```powershell
python scripts/eval_doubles_status_matchups.py --out build/doubles-status-dev-v1
```

**December 11 paired check.** Replayed the 288 specialist games and matched all original results and status counters. Ran each game again with the same team, leads, sheet, seat and seeds, assigning the specialist's signature move a score of −1000 in `StatusPilot.tactic` (Encore, Disable or Perish Song). All 576 games finished without rejections. The avoidance runs recorded zero corresponding locks or countdown turns. This tests how the scripted pilot allocates its turns on these six teams.

- V3 won 26/48 against Sableye + Charizard and 32/48 when the opponent avoided Encore. Against Whimsicott + Regidrago the result reversed, 44/48 vs 38/48. Pooling them gives 70/96 in both conditions.
- V3 won 89/96 vs 95/96 when the opponent avoided Disable. All six extra losses came from the primary Switch team facing Gengar + Whimsicott (18/24 vs 24/24).
- V3 won 92/96 vs 94/96 when the opponent avoided Perish Song. Keep the two opponent families separate in future comparisons. The Gengar + Sableye matchup went 44/48 vs 48/48, and Gengar + Incineroar went 48/48 vs 46/48.

**December 11 observation checks passed.** The 1,860-value v3 input was unchanged when only the countdown varied. With `status_version=1`, the [public history encoder](../src/doubles/selfplay/public_status.py) adds 53 values per roster row for a total of 2,496. Empty and inactive rows get zeros. The [vectorized trainer](../src/doubles/selfplay/status_training.py) replays accepted choices to recover public events consumed by `pikapro` during the step. The model sees public history, visible moves and its own request. The two new projections start at zero and reproduced v3 logits and value exactly on the [Switch fixture](../tests/test_switch_dec10_perish.py).

The [matched engine test](../tests/selfplay/test_doubles_status_matchups.py) compares both seats by active occupant across four decisions on pinned Showdown and vectorized training. Both Switch readers reproduce the new features from reconstructed screen messages through Perish 3 → 2 → 1 and overlapping Encore and Disable. A separate replay checks the unknown countdown. The [December 10 video review](AGENT_HANDOFF.md#status-move-tracking-on-switch) found no visible turn-four menu. Test automatic resolution without a prompt and evaluate the player’s earlier choices.

**December 12 decision. Keep v3 deployed.** All four [PPO pilots](../scripts/train_doubles_status_ablation.py) completed 1,048,576 new games each. [Bundle 07](../scripts/selfplay_md_engaging_package_status.py) continued the local runs from round 128 to 4,096 on Engaging. They shared the v3 parent, roster v3, seed 2026121110, terminal rewards and initial optimizer settings. C and D each faced 104,835 specialist opponents. Encore landed in 18,817 and 18,154 of 35,041 assigned games respectively.

[Matched results](../cluster_artifacts/status_results/comparison.json) cover 384 games per policy. Each opponent group contributed 96 games. The last two columns split the same games by the learner's team. V3 reproduced every previous development game. All 1,920 games finished with zero engine rejections.

| Policy | Encore | Disable | Perish Trap | Ordinary | Total | Primary | Registeel |
|---|---:|---:|---:|---:|---:|---:|---:|
| v3 | 70 | 89 | 92 | 94 | **345** | 167 | **178** |
| A control | 68 | 92 | 94 | 90 | 344 | 176 | 168 |
| B public history | 56 | 84 | 94 | 96 | 330 | 162 | 168 |
| C 10% specialists | 64 | 86 | 94 | 89 | 333 | 166 | 167 |
| D both changes | 53 | 90 | 96 | 86 | 325 | 162 | 163 |

A gained three specialist wins and lost four ordinary games relative to v3. D reduced Perish KOs from 108 to 60 and won all 96 Perish Trap games. It lost 104 turns to locks across the panel versus v3's 69. Every paired 95% interval for specialist score gain over v3 includes zero when resampling the six development families. These families appear in training. Keep the fresh qualification panel reserved.

**Encore regression.** Replaying all 288 specialist games per policy with `--avoid-signature` held the teams, leads, seats, sheets and seeds fixed. All 1,440 controls completed with zero rejections and zero corresponding signature effects. With the Registeel team against Sableye + Charizard, D won **1/24** when the pilot prioritized Encore and **24/24** when it avoided Encore. V3 won 14/24 and 18/24 respectively. Of 48 locks on D, 32 caught Protect and 10 caught Fake Out. With the primary team, D scored 14/24 vs 16/24.

**December 12 first-lock audit.** The [replay tool](../scripts/trace_doubles_encore.py) matched outcomes and status counters on both Encore opponents for v3, A-D and two short continuations (672 games). On the Registeel team against Sableye + Charizard, D's Raichu used Protect in 14 games and Fake Out in 10 on turn one. Encore was visible in all 12 open-sheet decisions and hidden in all 12 closed-sheet decisions. Raichu selected Zap Cannon on turn two in all 24 games. A legal switch existed each time, but the largest total probability for switching Raichu was below 0.000001%. Sableye locked Raichu into its previous move each time.

**Targeted training pilot.** Of 386 Encore users on current-regulation teams in roster v3, 327 were Whimsicott and four were Sableye. The four Sableye entries were all from the development families. The [new curriculum](../src/doubles/selfplay/status_training.py) uses 15 other Sableye families from the training carryover pool. It samples about half of the specialist opponents from these families and the remainder from Whimsicott and other Encore users. The learner draws extra teams with Raichu carrying Fake Out and Protect, or Registeel with Iron Defense and a Fake Out partner. Only the scripted opponent is constrained.

Both [short continuations](../scripts/train_encore_pilot.py) started from D and ran 4,096 more games on the same seed with all ten development families excluded from these updates. D itself had prior exposure. In the targeted run, 261 of 407 specialist games produced an Encore lock. In 79 of 211 Sableye games, the first Encore caught Protect or Fake Out on turn two. [Pilot scores and first-lock details](../cluster_artifacts/status_results/encore_pilot.json)

| Policy | Encore /96 | Disable /96 | Perish Trap /96 | Ordinary /96 | Total /384 | Registeel vs Sableye + Charizard /24 |
|---|---:|---:|---:|---:|---:|---:|
| v3 | 70 | 89 | 92 | 94 | 345 | 14 |
| A | 68 | 92 | 94 | 90 | 344 | 14 |
| D parent | 53 | 90 | 96 | 86 | 325 | 1 |
| D continuation control | 50 | 85 | 96 | 90 | 321 | 0 |
| D targeted | 60 | 88 | 96 | 88 | 332 | 2 |
| D uniform branch labels | 54 | 90 | 96 | 88 | 328 | 0 |
| D outcome branch labels | 52 | 90 | 96 | 88 | 326 | 0 |

**Dec 12 offline comparisons.** Keep v3 deployed. [Paired simulator games](../scripts/encore_branches.py) tested 144 openings and 133 viable turn-two responses. The 4,408 terminal games used identical random seeds and partner orders within each comparison. Both pilots attack on turn one. On turn two one pilot attempts Encore after Protect or Fake Out when possible, while the other attacks. D plays the remaining turns. The ten development families were excluded from the new data. These are scripted matchups with two draws per choice, so the counts below describe these situations only.

| Turn-two choice | After Fake Out vs Encore /128 | After Fake Out vs attack /128 | After Protect vs Encore /138 | After Protect vs attack /138 |
|---|---:|---:|---:|---:|
| D's preferred switch | 76 | 64 | 94 | 90 |
| D's preferred move | 55 | 64 | 90 | 96 |

Attacking on turn one won 182/288 against each pilot. D's opening won 179/288 against the Encore pilot and 194/288 against the attacking pilot. The strongest observed switch benefit came after Fake Out.

[Matched training](../scripts/train_encore_branches.py) updated only D's action-ranking weights on 182 informative decisions. One run used equal weights over tested choices and one used average terminal scores. We kept epoch 4 for both using a common 0.05 KL limit on 58 later positions from separate validation families. Neither run solved the regression. Both chose Zap Cannon into 24 turn-two locks with legal switches and won 24/24 when the opponent avoided Encore. The outcome model's highest switch probability at those locks was below 0.000004%. [Scorecard](../cluster_artifacts/status_results/branch_pilot.json) · [Rebuild from local artifacts](../scripts/compare_encore_branches.py)

**December 13 · Stop the proposed ranking update.** The [paired test](../scripts/encore_branches.py) with v3 used 144 starts, eight shared draws per position and fixed partner orders. It completed 17,344 games without discarding a comparison. Of 130 eligible turn-two positions, 59 followed Fake Out and 71 followed Protect. Counts below compare the highest-ranked switch with the highest-ranked stay. The simulated opponent used the specified turn-two reply and v3 chose both sides’ continuations.

| Opening and reply | Switch wins | Stay wins |
|---|---:|---:|
| Fake Out then Encore | 257/472 | 238/472 |
| Fake Out then attack | 231/472 | 288/472 |
| Protect then Encore | 375/568 | 342/568 |
| Protect then attack | 372/568 | 404/568 |

After Fake Out against Encore, switching gained on open sheets (130 vs 103 wins) but lost on closed sheets (127 vs 135). The separate validation families also favored staying (41 vs 52 in 88 paired draws). The advantage did not generalize. Keep v3 and test independent opposing policies and new families before considering another update. Repeated draws on one board share a matchup.

**D regression check.** The same protocol yielded 17,408 complete games for D. Switching after Fake Out won 243/472 against Encore versus 182/472 for staying, but lost on validation families (39 vs 41 wins) and against attacks overall (211 vs 255). In four comparisons the simulator initially listed a move as available and then rejected it. The evaluator now resubmits only the affected policy’s choice using the revised private request. Replaying those four comparisons completed all 272 games with 34 retries. Scripted orders remain fixed. No v3 game needed a retry. These are separate sets of eligible positions for each policy.

Reproduce with `python scripts/encore_branches.py --parent CHECKPOINT --starts 144 --draws 8 --out NEW_DIR` for each checkpoint. If a gain holds across new opponents, compare a small ranking update with unchanged v3 and a uniform-weight update. Keep training and evaluation families disjoint. Log switch ranking, locks, results by family and sheet, and ordinary-team results. Preserve legal actions and learned rankings in live play.

**Proposed scale criteria.** Freeze the test and budget first. On independent specialists require a positive lower bound for paired win-rate gain over v3, resampling opponent families at 95% confidence. Require an ordinary-play lower bound above −5 percentage points and zero rejected commands. Report each matchup and both own teams so the aggregate cannot hide another 1/24 regression. If inconclusive, add independent opponents before another full training run.

Rebuild the comparison from local `status_dev`, `status_avoid` and casebook outputs.

```powershell
python scripts/compare_doubles_status_runs.py --runs cluster_artifacts/status_results/runs --out cluster_artifacts/status_results/comparison.json
```

## Regulation M-D Singles model roadmap

**December 13 decision · Keep native tranche 4 seed 0.** The additive preview head picks a lead and two reserves. Both seeds trained for 8,388,608 games on roster v2. [Pooled development and human-team scores](evidence/singles-tranche4-scale-eval-v1.json) against tranche 2 were 61.7% and 58.6%. Seed 1 scored 49.3% against seed 0 (95% interval 42.4–55.5%). Keep `build/singles_tranche4_8m_seed0/final.pt` (file `47de1e558274…`, parameters `794fda24f408…`) as the baseline and seed 1 (`13ba03299b91…`) as a comparison. The final panel remains sealed.

### Singles priorities

1. **Public history · December 13.** Both seeds replayed all eleven [recorded decisions](../scripts/eval_singles_casebook.py). The [input comparison](../tests/test_singles_replacements.py) matches the complete observation and legal mask at both replacements. Restoring the screen lowered seed 0’s preference for Salamence from 92.94% to 70.82%. Retaining fainted Regieleki’s Reflect and both Energy Balls lowers it to 66.38%. Seed 1 prefers Gholdengo at 97.32%. Hidden reserve, build, exact HP and Light Clay variations leave the same visible inputs. Battle two includes Gengar’s Focus Blast, Meowscarada’s U-turn and Dragonite’s arrival. Seed 0 prefers Salamence at 98.64% and seed 1 prefers Primarina at 88.99%. The pivot fixture uses the journal’s 12% bench reading. Video showed 13%.
2. **Test replacement decisions across opponents.** The [paired experiment](../scripts/eval_singles_replacements.py) forks the same battle at the choice, then lets the two policies finish. Repeat on new teams and independent opponents. Compare both screen conditions, both seats and both seeds. Report separately by opposing pilot and family. Keep the actual later reveal out of the selection test.
3. **Isolate the next training change.** Compare [roster v3](../data/reg_md/md_singles_train_roster_v3.json) (728 families, 279 human and 449 synthetic) with v2 (220). Hold the additive head, games, seeds and evaluation schedule fixed. Keep the [14-family human panel v2](../config/selfplay/md_singles_human_panel_v2.json) evaluation-only. Before running, freeze the comparison and margins. Proposed criteria on both seeds are a pooled head-to-head 95% lower bound above 50% against tranche 4, a development lower bound above 45%, no technical failures and no material loss against independent opponents. Report the human teams separately. Freeze one candidate before any single-use final evaluation.

**Why the screen and the opponent both matter.** In the December 13 battle-one simulation, Primarina had 41% HP. For each of three assumed Assault Vest spreads, four possible reserves received equal weight. Neither its set nor the reserve was known when the player chose a replacement.

| Conditions | Paired choices | Gholdengo wins | Salamence wins | Difference |
|---|---:|---:|---:|---:|
| Reflect, five or eight turns | 6,144 | 88.7% | 77.9% | +10.8 points |
| No Reflect | 3,072 | 89.8% | 99.8% | −10.0 points |

Under Reflect, Gholdengo gained 23.5 points against opponent seed 0 and lost 1.9 against opponent seed 1. The same 32 random draws recur across conditions. The pooled 95% interval of +6.6 to +15.4 points covers only simulation randomness. It says little about different players, builds or teams. The separate Flamethrower Heatran run uses hindsight. Keep both replacements available.

Run in the project environment with both checkpoints present and fresh output directories. The last two commands simulate 30,720 games in total, including controls.

```powershell
python -m scripts.eval_singles_casebook
python -m scripts.eval_singles_casebook --checkpoint build/singles_tranche4_8m_seed1/final.pt
python -m scripts.eval_singles_replacements --draws 32 --out build/singles_replacements_preview
python -m scripts.eval_singles_replacements --draws 32 --observed-heatran --out build/singles_replacements_hindsight
```

<details>
<summary>Original Singles plan, baseline checks and training history, December 6–9</summary>


**Starting point, December 6.** On Showdown `fa76963`, 18/19 local Singles teams validated. Archaludon with Mirror Coat was rejected. All 12 smoke battles finished. The existing imitation player scored 0/4 against MaxDamage, the restored MaskablePPO player scored 1/4, and the newcomer fixture won 4/4 against the pool. The four-game arms establish compatibility only. The focused inference, mask, tensor and restore suite passed 12 tests with one skipped. Pikapro 0.3.0 opened the derived M-D Singles channel and reset one `championsbss` vector environment. Native/reference battle parity and native Singles PPO throughput remain to be measured. [Baseline verifier](../scripts/verify_singles_baselines.py) · [Dec 6 local receipt](../build/singles-md-roadmap-1b1b4094/report.json)

1. **Freeze a Singles corpus and a reference ladder of opponents.** Validate sourced M-D Battle Stadium Singles teams with `REGULATION.singles_format`. Record source, date, format, six normalized species/forms, full set hash and which spreads or moves are known. The existing fetcher defaults to a legacy BSS paste list. Treat admitted legacy sets as carryover and collect actual M-D Singles sets, including new archetypes. Keep synthetic fills in a separately labeled training cohort. Deduplicate reposts and set edits by family before dividing train, development and sealed final sets. Record family counts and exclusion reasons. Check historical training exposure for any transferred checkpoint and mark uncertain families; use newly sourced families for prospective confirmation. Reserve the owner’s chosen Singles team for its fixed-team test if known. With too few independent families, deliver a development pilot and defer the strength claim. [Team loader](../src/singles/teams/team_pool.py) · [Source importer](../scripts/fetch_singles_opponent_teams.py)
2. **Prove the decision contract before porting the learner.** Keep Showdown as the referee and compare the Pikapro Singles preset with identical legal teams, seeds and scripted orders. Verify lead and both brought reserves, bench identity after switches, legal move and Mega choices, depleted/disabled moves, trapping, pivot and forced replacement, last Pokémon, timeout/truncation and terminal reward. Compare actor-visible observations, semantic legal actions and outcomes at each decision. Perturb an unrevealed opposing set while holding the public history constant and verify model inputs stay identical until a reveal. In the canonical Singles codec, map actions by meaning rather than matching raw indices between libraries. Store the first divergent turn and fix it before collecting training trajectories. [Bring-three preview](../src/singles/teampreview.py) · [Singles action mapping](../src/singles/action_space_spec.py) · [Canonical inference](../src/singles/battle/canonical_inference.py)
3. **Build the smallest informative learner.** Keep the restored imitation, RL and MaxDamage players frozen. Pre-size and run their round robin on the development families to select the strongest reproducible incumbent. The existing `CleanSinglesEnv` uses MaxDamage as its opponent and a separate preview model. For the fast candidate build a Singles observation adapter, one-active masked actor, critic and a legal bring-three preview policy. Reuse the doubles sampling, historical-opponent league, PPO updates, atomic checkpoints and restart verification where their interfaces match. Give preview decisions credit for the terminal result. Start with the existing preview selector held constant so battle-policy gains can be isolated, then compare learned versus frozen preview with the same battle policy. Test compatible Singles imitation initialization against scratch under matched budgets. Cross-format encoder transfer is a later ablation and needs a semantics-preserving mapping. [Existing Singles environment](../src/singles/clean_singles_env.py) · [Preview selector](../src/singles/preview_orchestrator.py) · [Doubles training infrastructure](../scripts/selfplay_slot_v2_train.py)
4. **Run a bounded pilot and decide whether to scale.** After one full PPO update and a cold restart agree with the uninterrupted control, measure complete games/hour including optimization. A proposed first budget is 65,536 completed games per initialization, with the same training teams and opponent schedule. Draw opponents from self-play and frozen past policies, and monitor a simple heuristic to catch forgetting. Freeze evaluation seeds, family pairings, compute budget and margins before training. On the pinned reference, compare candidates to the selected incumbent with swapped sides and both policies piloting each roster. Separately compare both on the same fixed Singles team against the same opposing policy and seeds. Report wins/draws/losses, technical failures, preview selections, newcomer/carryover cohorts and intervals clustered by family, accounting for both teams in a pairing. Log mask fallbacks and capped games. Count technical failures explicitly in release scoring.
5. **Qualify and release.** Proposed development scale gate: lower 95% bound above 50% head-to-head against the frozen incumbent, and paired lower bound above −5 points versus MaxDamage and an independently implemented opponent on matched schedules. Pre-size from development variability. If promising but inconclusive, use one predeclared extra evaluation block; if it fails, diagnose preview, switch, or battle-policy errors first. On pass, replicate on a second training seed and size the next tranche from measured Singles throughput within the approved budget. Freeze the selected policy, preview head, data, format, pins and sampling mode before opening the Singles final once under the existing approval boundary. Require terminal, reject-free local protocol replays and the prespecified strength criteria on the final. The first release is a reproducible local Singles bot. Follow with a distinct Singles exhibition mode, team pool and scoreboard. Qualify the Switch Singles advisor separately on labeled one-active footage covering preview, bench order, targetless moves, replacements and HUD expiry. Keep public Showdown matches deferred.

**First implementation handoff — DELIVERED (December 6, 2026).** All five required handoff artifacts are built and verified locally on pinned Showdown `fa76963` + `pikapro==0.3.0`:
1. **Versioned legal-team/split manifest:** [`data/reg_md/md_singles_split_manifest_v1.json`](../data/reg_md/md_singles_split_manifest_v1.json) (`scripts/fetch_md_singles_teams.py`) — **189 unique dual-validated families** (`69` `carryover_legacy_bss` published Pokepastes + `120` separately labeled `cbd_m9_synthetic` Season M-9 in-game-spread/teammate fills), split strictly disjointly into `train` (`141` fams: `41` carryover + `100` CBD M-9), `dev` (`24` fams: `14` + `10`, **0 legacy exposure**), `sealed_final` (`24` untouched fams: `14` + `10`, **0 legacy exposure**), plus `teams/singles_bss_team.txt` reserved for fixed-team testing.
2. **Showdown baseline round-robin scorecard & checkpoint hashes:** [`docs/evidence/singles-baseline-round-robin-v1.json`](evidence/singles-baseline-round-robin-v1.json) (`scripts/eval_singles_baselines_round_robin.py`, 108 battles, 0 tech failures) — **`max_damage`** selected as strongest reproducible incumbent (**72.9%** overall: 18–6 [75.0%, cluster CI 62.5–87.5%] vs `bc_transformer`, 17–7 [70.8%, cluster CI 58.3–83.3%] vs `rl_ppo`, and 5/12 on owner's fixed team vs 0/12 for both legacy models).
3. **Matched Showdown/native parity & unrevealed-set invariance:** [`docs/evidence/singles-native-parity-v1.json`](evidence/singles-native-parity-v1.json) (`scripts/verify_singles_native_parity.py`) — **6/6 Showdown `fa76963` ↔ `pikapro.rl.ChannelSession` traces PASS** (86/86 decisions, 0 unknown lines, `first_div=None`, including `maybeTrapped` CTS privacy vs confirmed Magma Storm trapping, Assault Vest disable, U-turn pivot, Mega, Aegislash forme normalization, bring-3 & bench identity), **8/8 native `VecEnv` mechanics + truncation checks PASS**, and **exact `0.0` unrevealed-opponent-set invariance** across `SinglesSlotObservation` and `NativeSinglesPolicyV1`.
4. **One-update cold-restart & throughput receipt:** [`docs/evidence/singles-native-train-receipt-v1.json`](evidence/singles-native-train-receipt-v1.json) (`scripts/verify_singles_train_receipt.py`, `NativeSinglesPolicyV1` width=128 / 315,012 params) — **exact `model_sha256` & `cursor` match** across cold pause/resume (`cb5007c920c5…`), `fixed_top3` preview-isolation smoke PASS, and **`316,262 games/hour`** sustained incl. PPO on RTX 4080 SUPER (336 MB VRAM; **~12.4 min** per 65,536-game pilot!).
5. **Copyable 65,536-game pilot commands (ready to run):**
   - Frozen preview arm: `python -u scripts/selfplay_singles_train.py --rounds 256 --games-per-round 256 --critic-warmup-rounds 4 --width 128 --threads 8 --device cuda --preview-mode fixed_top3 --carryover-sample-prob 0.50 --seed 2026120610 --out build/singles_pilot_65k_fixed_preview_seed0`
   - Learned bring-3 preview arm: `python -u scripts/selfplay_singles_train.py --rounds 256 --games-per-round 256 --critic-warmup-rounds 4 --width 128 --threads 8 --device cuda --preview-mode learned --carryover-sample-prob 0.50 --seed 2026120620 --out build/singles_pilot_65k_learned_preview_seed0`

**65,536-game pilot — SCALE (December 7, 2026).** Both arms trained with the same seed (`2026120610`), so team pairings, league draws and seats matched and only the preview mask differed (fixed ~11 min, learned ~9 min, 355k–433k games/hour). The evaluation was frozen before any result in [`config/selfplay/md_singles_pilot_eval_protocol_v1.json`](../config/selfplay/md_singles_pilot_eval_protocol_v1.json): all 276 dev-family pairings × 2 legs (552 games per matchup) on pinned Showdown with matched team-order shuffles, family product-weight bootstrap intervals, and the owner's team for 96 games. [`scripts/eval_singles_native_pilot.py`](../scripts/eval_singles_native_pilot.py) runs it ([`native_singles_showdown.py`](../src/singles/selfplay/native_singles_showdown.py) plays a checkpoint over `pikapro.showdown`); summary in [singles-pilot-eval-v1.json](evidence/singles-pilot-eval-v1.json).

| Matchup (552 games unless noted) | Score of first player | Family 95% CI |
|---|---|---|
| learned preview vs MaxDamage | **77.9%** (430–122) | 71.6–84.1% |
| fixed preview vs MaxDamage | **67.0%** (370–182) | 59.1–75.0% |
| learned vs fixed preview | 56.9% | 48.9–64.9% |
| learned / fixed / MaxDamage vs `simple_heuristics` | 60.5% / 50.0% / 27.9% | paired gain over MaxDamage +32.6 / +22.1 pts (LB +23.5 / +14.2) |
| owner's team vs MaxDamage, 96 games | fixed 63.5%, learned 52.1%, MaxDamage 46.9% | descriptive |

Gates G1 (h2h lower bound > 50%), G2 (paired lower bound > −5 pts vs the independent opponent) and G4 (0 technical failures across 3,600 games: no invalid choices, fallbacks, unknown lines or unfinished games) pass for both arms. The learned-preview arm is carried forward. **Second-seed replication passes** ([protocol](../config/selfplay/md_singles_pilot_eval_protocol_v1_replication.json), seed `2026120620`, same schedule): **79.7%** vs MaxDamage (family CI 73.9–85.3%), +29.2 pts over MaxDamage vs `simple_heuristics` (LB +18.9), owner's team 51.0% (MaxDamage 44.8%), 0 technical failures. Open issue for the next tranche: on the owner's team the learned preview nearly always leads Cinderace (82/96) and brings Rillaboom (96/96), and scores below the fixed-order arm; it also scores 47% against fixed preview on carryover-vs-carryover pairings. (That owner's team is a legacy, non-M-D team and is no longer used in testing.)

**Tranche 1: 1,048,576 games, ADVANCE (December 7, 2026).** The learned-preview recipe at 16× the pilot budget, trained from scratch: `python -u scripts/selfplay_singles_train.py --config config/selfplay/md_singles_tranche1_1m.json --out build/singles_tranche1_1m_learned_seed0`. The run used seed `2026120730` and took 2.2 h at 478k games/hour; model `6ecbe9856b65…`. The trainer now logs per-round preview entropy and saves milestone weights every 256 rounds. [`config/selfplay/md_singles_tranche1_eval_protocol_v1.json`](../config/selfplay/md_singles_tranche1_eval_protocol_v1.json) was frozen at round ~210, before any result. It keeps G1/G2/G4 on the same 552-game dev schedule and adds G5: the tranche must beat the evaluated seed-0 pilot head-to-head with a family lower bound above 50%. It also adds a descriptive panel of 10 player-posted Season M-9 Singles teams ([`md_singles_human_panel_v1.json`](../config/selfplay/md_singles_human_panel_v1.json), from [`fetch_md_singles_human_panel.py`](../scripts/fetch_md_singles_human_panel.py)). That panel is evaluation only, because its source sets `ai-train=no`. Summary: [singles-tranche1-eval-v1.json](evidence/singles-tranche1-eval-v1.json).

| Matchup | Score of first player | Family 95% CI |
|---|---|---|
| tranche vs MaxDamage, 552 dev games (G1) | **84.8%** (468–84) | 79.7–89.4% |
| tranche vs the 65k pilot, 552 dev games (G5) | **69.9%** (386–166) | 63.4–75.8% |
| tranche / MaxDamage vs `simple_heuristics`, 552 dev games (G2) | 69.8% / 28.3% | paired gain +41.5 pts (LB +31.1) |
| human M-D panel, 360 games each: tranche / pilot vs MaxDamage | **86.7%** / 71.7% | 79.9–93.2% / 59.8–83.1% |
| human M-D panel: tranche vs pilot | 67.2% | 56.1–79.6% |

All gates pass, with 0 technical failures across 2,736 tranche games. Under [`monitor_singles_checkpoints.py`](../scripts/monitor_singles_checkpoints.py), native play against `simple_heuristics` rises steadily across the 16 milestones, from 0.56 to 0.70 on dev, so the run shows no forgetting. The pilot's preview collapse was mostly undertraining. On dev, the pilots' lead distribution barely moves with the opponent: mean total-variation 0.08 for seed 0 and 0.03 for seed 1. At the final tranche checkpoint it moves 0.37 on dev and 0.31 on the human panel, and the most likely lead's share falls to 0.56. The preview head still sees the opponent's six only through the board's mean-pooled embedding, so a matchup-aware head remains a candidate ablation. The Singles final panel stays sealed.

**Tranche 1 replication: second seed, ADVANCE (December 7, 2026).**
- **Run.** Same recipe, budget and roster as tranche 1, seed `2026120740`, config [`md_singles_tranche1_1m_seed1.json`](../config/selfplay/md_singles_tranche1_1m_seed1.json), output `build/singles_tranche1_1m_learned_seed1`, model `87506b11c5f9…`.
- **Protocol.** [`md_singles_tranche1_eval_protocol_v1_replication.json`](../config/selfplay/md_singles_tranche1_eval_protocol_v1_replication.json) was frozen before the run started. It keeps the same gates; the seed-1 tranche must reach ADVANCE on its own. A head-to-head against the seed-0 tranche and the human panel are descriptive.
- **Interruption.** The first attempt stopped at round 2559. One self-play game reached pikapro's 200-turn cap: a paralysed Rillaboom against a Mega Scizor under Grassy Terrain, both at full HP. The trainer used to raise on any truncation.
- **Fix.** The trainer now scores a turn-capped game as a draw for both sides, which is how the evaluators already score it. It still raises on engine errors, or when more than max(2, 2%) of a round's games hit the cap. Tests: [`test_singles_train_turn_cap.py`](../tests/test_singles_train_turn_cap.py).
- **Resume check.** Resuming from the round-2528 checkpoint reproduced rounds 2529–2558 bit-identically, then continued. Over the full run, 2 of 1,048,576 games hit the cap. Seed 0 never reached the cap, so the fix leaves it unchanged.
- **Summary file:** [singles-tranche1-eval-v1-replication.json](evidence/singles-tranche1-eval-v1-replication.json).

| Matchup | Seed 1 | Family 95% CI | Seed 0 (tranche 1) |
|---|---|---|---|
| vs MaxDamage, 552 dev games (G1) | **84.4%** (466–86) | 78.4–90.0% | 84.8% |
| vs the 65k pilot, 552 dev games (G5) | **66.3%** (366–186) | 58.8–72.9% | 69.9% |
| vs `simple_heuristics`, paired gain over MaxDamage (G2) | 69.4% vs 26.8%, +42.6 pts | LB +32.7 | +41.5 pts |
| human M-D panel vs MaxDamage, 360 games | 84.2% | 77.2–91.1% | 86.7% |
| human M-D panel vs the pilot | 68.1% | 59.1–78.1% | 67.2% |
| seed 1 vs seed 0, 552 dev games | 52.5% (290–262) | 46.6–59.0% | — |

**Replication result.**
- All gates pass, with 0 technical failures in 2,928 games. The tranche replicates.
- The two seeds are indistinguishable. Their G1 scores differ by 0.4 points, and the head-to-head interval spans 50%.
- The monitor gives the same picture as seed 0. Native play against `simple_heuristics` rises from 0.52 to 0.72 on dev with no forgetting. At the end, preview entropy is 0.36, the most likely lead's share is 0.55, and the lead distribution moves 0.37 on dev and 0.24 on the human panel.
- The seed-0 checkpoint stays the development candidate; seed 1 is an equivalent second.
- **Next:** the matchup-aware preview head at the same 1M budget, judged against both seeds. A wider training roster is also planned: v1 has no true M-D human teams, and 6 of the 60 human-panel slots are species it never trains on.

**Training roster v2 (December 7, 2026).** [`md_singles_train_roster_v2.json`](../data/reg_md/md_singles_train_roster_v2.json) has 220 families, against v1's 141.
- **What was added:**
  - 13 v1 candidates that had been rejected only because Mega Floette was pasted as `Floette-Mega`, a name the Champions dex doesn't know. [`build_md_singles_roster_v2.py`](../scripts/build_md_singles_roster_v2.py) rewrites it to `Floette-Eternal`.
  - 66 player teams from champions.gcxxblog.com, fetched by [`fetch_md_singles_gcxx_teams.py`](../scripts/fetch_md_singles_gcxx_teams.py): 8 current M-D builds and 58 older-regulation builds that still validate.
  - The site's robots.txt and terms allow this use. Sites whose terms forbid scraping or bulk collection were left out: op.gg, GameWith and pokedb. yakkun stays evaluation only.
- **Coverage:** distinct species rise from 80 to 120. On the held-out human M-D panel, 56 of 60 slots are species seen in training, against 54 for v1. Gliscor (×2), Sharpedo and Regice are still missing.
- **Held-out sets:** new teams are family-disjoint from the dev pool, the sealed final panel and the human panel. A new team that shares 5 or more species with a held-out team is also dropped; that removed one variant of a human-panel team, Gliscor's only team. The sealed panel's families and species come from the v1 split and corpus, so its file stays unopened.
- **Sampling:** the trainer is unchanged. All player teams share the "carryover" sampling pool, and the 100 synthetic teams keep theirs.
- **Details:** sources, exclusions and coverage are in [`md_singles_split_manifest_v2.json`](../data/reg_md/md_singles_split_manifest_v2.json).
- **Tranche 2 on roster v2: NON_INFERIOR (December 8, 2026).**
  - **Run:** [`md_singles_tranche2_roster_v2.json`](../config/selfplay/md_singles_tranche2_roster_v2.json), seed `2026120750`, the tranche-1 recipe; only the roster and seed differ. 2.1 h at 491k games/h, model `776dffecfacf…`. 7 of 1,048,576 games hit the turn cap and were scored as draws.
  - **Protocol:** [`md_singles_tranche2_roster_v2_eval_protocol_v1.json`](../config/selfplay/md_singles_tranche2_roster_v2_eval_protocol_v1.json) was frozen before the run. It pools the games against both tranche-1 seeds (both trained on v1). H1 needs a lower bound above 50% on the human panel; H2 needs a lower bound above 45% on dev.
  - **Summary file:** [singles-tranche2-roster-v2-eval-v1.json](evidence/singles-tranche2-roster-v2-eval-v1.json).

| Matchup | Roster v2 | Family 95% CI | Tranche 1 (v1 roster), seed 0 / seed 1 |
|---|---|---|---|
| vs MaxDamage, 552 dev games (G1) | **85.5%** (472–80) | 79.7–90.9% | 84.8% / 84.4% |
| vs `simple_heuristics`, paired gain over MaxDamage (G2) | 71.9% vs 29.0%, +42.9 pts | LB +34.2 | +41.5 / +42.6 pts |
| human M-D panel vs MaxDamage, 360 games | **88.6%** | 82.9–94.2% | 86.7% / 84.2% |
| H1: vs both v1 seeds, human panel, 720 games | 53.5% (seed 0: 54.4%, seed 1: 52.5%) | 45.9–61.6% | — |
| H2: vs both v1 seeds, dev, 1,104 games | 54.1% (seed 0: 53.3%, seed 1: 54.9%) | 48.7–59.3% | — |

**Roster v2 result.**
- G1, G2, G4 (0 technical failures in 3,288 games) and H2 pass. H1 does not: the human-panel interval spans 50% with only 10 families.
- Under the frozen rules, roster v2 becomes the training roster for its wider coverage. Every point estimate favours v2, but the gain is not yet measurable.
- The monitor shows no forgetting. Native play against `simple_heuristics` rises from 0.54 to 0.73 on dev and reaches 0.72 on the human panel. The lead distribution moves 0.34 with the opponent on dev and 0.29 on the human panel, in line with tranche 1.
- **Next:** the matchup-aware preview head at 1M on roster v2, judged against this run. Use a larger human M-D panel when one is available; this one is too small to detect gains of a few points.

**Tranche 3, matchup-aware preview head: REJECT (December 8, 2026).**
- **Head:** `NativeSinglesPolicyV1(preview_head="matchup")` scores each own member against each of the opponent's six with a pairwise MLP and feeds the mean and max over the six into the preview score, in place of the additive (member, board) score. 397,444 parameters against 315,012. The default additive head is bit-identical to before.
- **Run:** [`md_singles_tranche3_matchup_head.json`](../config/selfplay/md_singles_tranche3_matchup_head.json) is tranche 2 with only the head changed (roster v2, seed `2026120750`, 1M games). 2.3 h at 451k games/h, model `5246899aa4f5…`; 1 game hit the turn cap.
- **Protocol:** [`md_singles_tranche3_matchup_head_eval_protocol_v1.json`](../config/selfplay/md_singles_tranche3_matchup_head_eval_protocol_v1.json), frozen before the run. A1 needs a lower bound above 50% against tranche 2 on dev and the human panel pooled; A2 (non-inferiority) needs a lower bound above 45% against tranche 2 on dev.
- **Summary file:** [singles-tranche3-matchup-head-eval-v1.json](evidence/singles-tranche3-matchup-head-eval-v1.json).

| Matchup | Matchup head | Family 95% CI | Tranche 2 (additive) |
|---|---|---|---|
| vs MaxDamage, 552 dev games (G1) | **86.4%** (477–75) | 80.7–91.7% | 85.5% |
| vs `simple_heuristics`, paired gain over MaxDamage (G2) | 73.9% vs 29.2%, +44.8 pts | LB +33.2 | +42.9 pts |
| human M-D panel vs MaxDamage, 360 games | **88.6%** | 81.7–95.1% | 88.6% |
| A2: vs tranche 2, dev, 552 games | 48.7% (269–283) | 42.5–54.8% | — |
| vs tranche 2, human panel, 360 games | 55.0% (198–162) | 45.0–64.6% | — |
| A1: vs tranche 2, dev + human pooled, 912 games | 51.2% | 45.5–56.9% | — |

**Matchup-head result.**
- G1, G2 and G4 (0 technical failures in 2,928 games) pass. A2 fails, because the dev lower bound of 42.5% is below the 45% margin, and A1 fails too. Under the frozen rules the verdict is REJECT: the additive head stays the Singles default, and the matchup head needs a diagnosis before it is reused.
- The head is not shown to be worse. Every comparison with tranche 2 sits near 50%, and against MaxDamage the two heads score the same. The test fails because 24 dev families cannot rule out a loss of more than 5 points.
- The mechanism works but does not win games. Leads depend more on the opponent's six (lead total variation 0.42 on dev and 0.41 on the human panel, against tranche 2's 0.34 and 0.29), yet native monitor scores stay flat: 0.73 and 0.71 against `simple_heuristics`, against 0.73 and 0.72.
- Untested explanations: at preview the opponent's rows carry only types and base stats, and 1M games may be too few for the 82k extra parameters.
- **Next:** tranche 4 (8× budget) on the cluster with the additive head, as the bundle's rule says for a REJECT. Seed 0 is judged by the tranche-4 protocol below. Seed 1 is judged by [`md_singles_tranche4_scale_eval_protocol_v1_replication.json`](../config/selfplay/md_singles_tranche4_scale_eval_protocol_v1_replication.json), frozen before either seed trained. It uses the same gates and verdicts plus a descriptive seed-1 vs seed-0 matchup; when the two seeds' verdicts differ, the lower one governs.

**Tranche 4 outcome, December 9.** Both additive-head seeds passed the frozen scale protocol after 8,388,608 games each. Seed 0 scored 61.7% against tranche 2 across the pooled development and human panels and is the Singles reference. Roster v3 and human evaluation panel v2 are ready for the next roster comparison. [Two-seed qualification](evidence/singles-tranche4-scale-eval-v1.json)

</details>

## v3 Doubles package & pool-wide team discovery (December 6 archive)

1. **Doubles v3 spread-prioritized dataset & MIT Engaging bundle:**
   - Refreshed online sources (`scripts/fetch_md_competitive_teams.py` now crawls all 609 MetaVGC sitemap slugs + 23 Limitless M-D tournaments + 13 seeded Pokepastes): **1,719 valid real M-D teams across 919 unique families** (including **85** full 6/6 exact Pokepastes and **403** 4–5/6 published Pokepastes).
   - Sealed [`config/selfplay/md_final_panel_v2.json`](../config/selfplay/md_final_panel_v2.json) (`scripts/build_md_v3_datasets.py`, sha `147f6311…`): **60 strictly untouched real M-D families, 100% published spreads** (22 exact 6/6 + 38 5/6; zero overlap with `dev24`, `final_v1`, `v1`, `v2`, `carryover`).
   - Built [`data/reg_md/md_train_roster_v3.json`](../data/reg_md/md_train_roster_v3.json) (`2,423` validated teams: `921` carryover + `1,502` real M-D across `799` families / `192` species, incl. `391` published 4–6/6 spread teams).
   - Built & verified `tmp/md-engaging-bundle-03/slot_v2_md_engaging_v3.tar.gz` (`scripts/selfplay_md_engaging_package_v3.py`, 16.06 MB, 30 files): low-LR/low-entropy continuation (`ppo_lr 4e-5 → 5e-6`, `entropy 0.002 → 0.0005`), **3 permanently pinned historical anchors** (`v2` + `w256` + `v1`), spread-prioritized sampling (`70%` published 4–6/6 with `2×` boost on 6/6 exact, `20%` inferred OTS, `10%` carryover; plus 100% published-only config), and `verify_md_cluster_env.py` cold-restart determinism PASS (`inherited_games=20,971,520`, exact `model_sha256` match).
2. **Pool-wide best-team discovery (bot win-rate ranking):**
   - Implemented [`scripts/evaluate_md_team_pool.py`](../scripts/evaluate_md_team_pool.py) (also packaged in the v3 bundle with `slurm/eval_best_teams_md.sbatch`).
   - Executed a **26,448-game** mirrored CTS+OTS screening + 21-team full round-robin across all **387 published-spread (4–6/6 EV) Reg M-D families + `teams/reg_md_team.txt`** under promoted v2 (`dca7f21449dc`, 646k games/hr on local RTX 4080 SUPER) → [`docs/evidence/md-team-pool-published-v2.json`](evidence/md-team-pool-published-v2.json):
     - **#1:** `67.5%` WR `[59.9–74.3%]`, BT `1622.9` (`5/6` EVs): `Registeel / Incineroar / Rillaboom / Raichu / Basculegion / Floette-Eternal` (`pokepast.es/a15865267f5f0a0c`)
     - **#2:** `65.6%` WR `[58.0–72.5%]`, BT `1608.9` (`5/6` EVs): `Pelipper / Golisopod / Basculegion-F / Archaludon / Rillaboom / Raichu` (`pokepast.es/fb733c4b7cbd9cb6`)
     - **#3:** `60.6%` WR `[52.9–67.9%]`, BT `1572.8` (`5/6` EVs): `Raichu / Dragonite / Registeel / Incineroar / Rillaboom / Basculegion` (`pokepast.es/e3a36bc6be8cb488`)
     - **#5 (top 6/6 exact):** `55.6%` WR `[47.9–63.1%]`, BT `1538.2`: `Staraptor / Rillaboom / Gholdengo / Arcanine-Hisui / Raichu / Primarina` (`pokepast.es/221992a80aee0258`)
     - **Own Switch team (`teams/reg_md_team.txt`):** `#165/387` in Stage 1 (`51.6%`, BT `1520.2`), `#12/21` in Stage 2 finalists (`48.1%`, BT `1487.3`).

## Engaging launch set, Dec 8: Doubles v3 on roster v4 + Singles tranche 4

**Meta refresh (Dec 8).** `fetch_md_competitive_teams.py` now finds the new VGCPastes "Champions M-D" tab
(170 teams, all exact published spreads) and 5 more Limitless M-D tournaments (28 in total). The corpus
`data/reg_md/md_competitive_teams.json` grows from 1,719 to **2,050 teams** (919 → 1,145 families; exact
6/6 published spreads 85 → 255). No new Singles builds on champions.gcxxblog.com since the Dec 7 fetch, so
Singles roster v2 is unchanged. The exhibition pool is pinned to the 16 teams it served
(`data/reg_md/md_exhibition_pool_v1.json`), so corpus refreshes no longer rotate it.

**Doubles roster v4.** `python scripts/build_md_v3_datasets.py --keep-panel --roster-out data/reg_md/md_train_roster_v4.json --preserve-from data/reg_md/md_train_roster_v3.json`
(`--keep-panel` reads the sealed `md_final_panel_v2.json`, sha `147f6311…`, and never rewrites it; on the
Dec 6 inputs it reproduces roster v3 exactly). Roster v4: **2,751 teams** = 921 carryover + 1,830 real M-D
teams in 1,025 families / 202 species; **560 published 4–6/6 spread teams (226 exact 6/6)**, against v3's
391 (57); zero family overlap with dev24, final panel v1 and sealed final panel v2. Roster v3 was never
trained on.

**Correction (Dec 8): v3 had already been trained.** Bundle 03 ran on Engaging Dec 6–7 (see the v3 qualification above). Bundle 04 below (v2 → roster v4) is therefore superseded by bundle 05, a continuation from v3.

**Doubles bundle** `tmp/md-engaging-bundle-04/slot_v2_md_engaging_v3.tar.gz` (16.27 MB, 30 files, sha
`7124e805…`): `python scripts/selfplay_md_engaging_package_v3.py --out tmp/md-engaging-bundle-04 --roster data/reg_md/md_train_roster_v4.json`.
Same v3 recipe (transfer from v2, 20.97M → 26.21M games, pinned anchors v2/w256/v1, spread-prioritized
sampling). Clean-extraction gate passed: 30/30 checksums, 2,751 teams validated, 64/64 stress games,
cold-restart `model_sha256` match, 3 anchors, `inherited_games` 20,971,520. Bundle 03 is superseded.

**Singles bundle** `tmp/singles-engaging-bundle-01/singles_md_engaging_t4.tar.gz` (98 files, sha
`d9c630b3…`; builder `scripts/selfplay_md_singles_engaging_package.py`). Tranche 4 = tranche 2's recipe on
roster v2 at 8× budget (32,768 rounds × 256 = 8,388,608 games, from scratch; schedules stretch with the
rounds). Configs for both preview heads × seeds `2026120810`/`2026120820` (copies in
`config/selfplay/md_singles_tranche4/`); the sbatch requires `CONFIG`, chosen from the tranche-3 verdict
(ADOPT → matchup, else additive). Clean-extraction gate passed: 98/98 checksums, 220 teams validated, cold
restart exact for both heads. Throughput 305k games/h on the shared local GPU (≈27 h projected; ≈17 h at
the uncontended ~480k games/h), so expect one or two requeues. Protocol frozen before training:
[`md_singles_tranche4_scale_eval_protocol_v1.json`](../config/selfplay/md_singles_tranche4_scale_eval_protocol_v1.json)
(G1/G2/G4; S1 vs tranche 2 pooled dev+human LB > 0.50; S2 vs tranche 2 dev LB > 0.45; verdicts SCALE_GAIN /
NON_INFERIOR / DIAGNOSE; descriptive vs tranche 3).

**Slurm fix (both bundles).** `--signal=B:TERM@240` signals only the batch shell, so the old sbatch never
let the trainer checkpoint and never reached its `scontrol requeue` (Slurm does not requeue a job that hits
its time limit). The sbatch now runs the trainer in the background, forwards TERM, waits for the
checkpoint and requeues itself while `summary.json` says `signal_stopped`/`wall_stopped`.

**Doubles continuation ("v4") — submitted Dec 8.** `python scripts/selfplay_md_engaging_package_continue.py --out tmp/md-engaging-bundle-05`
builds `slot_v2_md_engaging_v4.tar.gz` (21.18 MB, 31 files, sha `f3cb8516…`): parent v3 (26,214,400 games) → 31,457,280,
roster v4, pinned anchors v3 (parent) + w256 + v1 + v2, run `md_tranche_v4_5m_r4_seed0`, seed `2026120830`, own folder
`slot_v2_md_engaging_v4/` so the finished v3 folder is untouched. Gate passed locally and on Engaging (A100 80GB, job
32218389): 31/31 checksums, 2,751 teams, 64/64 stress games, cold restart, 4 anchors. Training job `32218390` started Dec 8 on an A100 80GB at ~482k games/h (~11 h for 5.24M games).

**Singles tranche 4 — submitted Dec 8.** Tranche 3's verdict was REJECT, so both seeds use the additive head:
gate `32218517` passed on an A100 80GB. Seed 0 (`32218518`) and seed 1 (`32218519`) both [completed and passed](evidence/singles-tranche4-scale-eval-v1.json). The first gate (32216937) failed
correctly: the Singles code imports `poke_env`, which the shared venv lacked; `poke-env==0.15.0` was added to
`slot_v2_md_engaging_v3/.venv` (pure additions: no torch/numpy/pikapro change), which both Singles and Doubles use.

**Launch** (project `pokebot`: `/orcd/data/ldlewis/001/users/azeng/MLproject/Personal/PokeBot`): extract
each tarball, `bash scripts/setup_engaging_env.sh`, run the bundle's gate on a GPU node
(`verify_md_cluster_env.py` / `verify_singles_cluster_env.py`), then
`sbatch slurm/train_slot_v2_md_v3.sbatch` and
`CONFIG=configs/md_singles_tranche4_8m_<head>_seed0.json sbatch slurm/train_singles_md.sbatch`. Each bundle's
`CLUSTER_AGENT_README.md` has the full steps and the copy-back list. These launch instructions describe the December 8 bundles. For future runs follow the [current qualification plan](#current-deployment-priority).
