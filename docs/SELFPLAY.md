# VGC self-play policy: models, training and qualification

The deployed doubles policy is `NativeSlotPolicyV2` trained by PPO self-play on the
[`pikapro`](https://pypi.org/project/pikapro/) Champions simulator (PyPI `pikapro==0.3.0`) and
qualified on the pinned Pokémon Showdown engine (`fa76963`, Regulation M-D). The Switch advisor
and the exhibition both load it. Evidence for the current model lives in [evidence/](evidence/).

## Checkpoints

Checkpoints are local files under `cluster_artifacts/<run>/final.pt` (git-ignored `*.pt`; the
`summary.json` and `metrics.jsonl` next to them are tracked). Back them up outside the repo.

| Run | Role | Games | `model_sha256` |
|---|---|---|---|
| `md_tranche_v2_5m_85md_seed0` | **Promoted default** (Switch advisor, exhibition) | 20.97M cumulative | `dca7f21449dc…` |
| `md_tranche_5m_seed0` | Previous M-D model (v1); parent of the v2 bundle | 15.73M | `e53b3775ac36…` |
| `w256_10m_seed0` | Frozen M-C baseline, regression control | 10.49M | `66ee577b…` |

All three are `width=256`. v2 was trained on 85% real M-D teams from
[md_train_roster_v2.json](../data/reg_md/md_train_roster_v2.json) (1,414 teams).

## v2 qualification (Showdown `fa76963`, mirrored CTS+OTS, release sampling)

From [md-v2-qualification-final60.json](evidence/md-v2-qualification-final60.json):

| Arm | Score | 95% CI | Games |
|---|---|---|---|
| v2 vs v1, sealed 60-family panel (2 pairings) | **55.62%** (+39.3 Elo) | 51.25–60.00% | 480 |
| v2 vs `MDJointHeuristic`, dev24 | 82.29% | 73.96–89.58% | 96 |
| v2 vs `MDJointHeuristic`, sealed 60 | 75.42% | 69.58–81.67% | 240 |
| v2 vs w256 M-C baseline, sealed 60 | 52.50% | 46.25–58.75% | 240 |
| v2 vs v1 with the Switch Ranked team (`teams/reg_md_team.txt`) | **45.00%** | 36.67–53.33% | 120 |

The last row is inconclusive and does not show v2 beating v1 on the team actually played on
Switch. `config/selfplay/md_final_panel_v1.json` is spent; seal a new panel for the next candidate.

## OTS test-time search

[slot_v2_search.py](../src/doubles/selfplay/slot_v2_search.py) runs a simultaneous Bayesian
matrix-game search over actor-visible worlds sampled from a leak-free stat-point prior built from the
training roster (8,484 sets). Qualified config: `alpha=0.40, W=2, K=6, C=2, min_row_prob=0.02,
min_value_gain=0.01, deadline=4000 ms`, greedy fallback on CTS, preview, forced switch or deadline.

[960-game OTS confirmation](evidence/md-v2-search-final60-confirm.json): 57.08% vs v2 greedy
(CI 50.0–64.7%), 62.08% vs v2 sampled (52.7–70.9%), 77.50% vs `MDJointHeuristic` (greedy 77.92%),
0 rejections, 0% timeouts. [Latency](evidence/md-v2-search-latency.json): 255 ms p50 / 593 ms p95
single-user GPU. The exhibition exposes it as `md_tranche_v2_5m_85md_seed0_search` (`--search`).

## Tools

All commands run from the repository root with the `PokemonChampBot` environment. Battle tools need
the pinned engine: `python scripts/setup_showdown_engine.py`.

| Task | Command |
|---|---|
| Train / continue a run | `python scripts/selfplay_slot_v2_train.py --config <cfg.json> --out <dir> [--transfer-from <final.pt>] [--resume-from <dir>/latest/...json]` |
| Build the cluster bundle | `python scripts/selfplay_md_engaging_package_v2.py --out tmp/<bundle>` |
| Refresh competitive M-D teams | `python scripts/fetch_md_competitive_teams.py` |
| Seal a final panel + training roster | `python scripts/build_md_v2_datasets.py` |
| Gate a new Showdown pin / regulation | `python scripts/selfplay_md_release_gate.py --out tmp/<gate>` |
| Dev24 eval vs `MDJointHeuristic` | `python scripts/selfplay_md_zero_shot_eval.py --ckpt <final.pt> --out tmp/<eval>` |
| Promotion gate (candidate vs incumbent) | `python scripts/qualify_md_checkpoint.py --candidate <final.pt> --final-panel <panel.json> --out tmp/<q>/report.json` |
| Search qualification | `python scripts/qualify_md_search.py --mode final_confirm --alpha 0.40 --min-row-prob 0.02 --min-value-gain 0.01 --final-panel <panel.json> --out tmp/<q>` |

`selfplay_md_engaging_package_v2.py` packages the v2 tranche (parent `md_tranche_5m_seed0`). For
v3, change `PARENT_CKPT`, the run name and the schedule in that file before building.

## Deferred v3 plan

Hold until more M-D tournament teams exist. Then: refresh teams and seal
`config/selfplay/md_final_panel_v2.json`; warm-continue from v2 with a low-LR / low-entropy
schedule (`ppo_lr 4e-5 → 5e-6`, entropy `0.002 → 0.0005`) on 95–100% real M-D teams; pin 2–3
historical anchors (w256, v1, v2) in the league; qualify with `qualify_md_checkpoint.py`. A wider
`w384`/`w512` model distilled from v2 is the longer-term option. Weight the Switch-team arm in the
promotion decision, since that is the team actually played.
