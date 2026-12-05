# Milestone 2b: training throughput and restart

## Maintained training · November 27, 2026

Run [selfplay_train.py](../../scripts/selfplay_train.py) with a JSON config and a fresh output directory. An empty object selects four rounds of 64 spent-family games with six collection workers. Each round records its checkpoint, sample cursor and game index. To take a live checkpoint, pass `--pause-after-ticks 12`. Resume with the paused round's `resume.json` and a fresh output directory. A completed round's `resume.json` also supports continuing from that boundary. The source and schedule are checked before recovery.

The maintained trainer sustained **22,231 games/hour per learner** over rounds 1–3, including re-verification, PPO and checkpointing. It collected 203 actor decisions per second. Setup took 64 seconds. The largest recorded main-process GPU allocation was about 434 MiB, and the six workers' per-process peaks summed to about 1.32 GiB. The prototype rerun reached 22,178 games/hour. [Maintained run](../../tmp/m2b-goal-maintained-01/report.json) · [Prototype rerun](../../tmp/m2b-goal-reprofile-01/profile.json)

- A cold process resumed one pending and 63 completed games. It matched all 256 game receipts, four optimizer updates, policy and RNG states, and the evaluation of the final saved checkpoint. That evaluation completed 64 games across both sheet modes and both sides. [Restart audit](../../tmp/m2b-goal-restart-audit-01/report.json)
- The archived Imprison regression preserved one held command at the checkpoint. Cold recovery reproduced the complete 14-boundary game and passed behavior and correction replay. [Correction audit](../../tmp/m2b-goal-correction-cold-01/report.json)
- The optimized single process produced the same choices, actor views, rewards, RNG and sample counts over the same 256 games. The largest log-probability difference was 0.000015, against a 0.0005 audit tolerance. The largest parameter difference was 0.000372. [Single-process comparison](../../tmp/m2b-goal-single-audit-02/report.json)

### Native vector trial

A separate 564,490-parameter policy on `pikapro.rl.VecEnv` sustained **841,906 games/hour** and 20,870 actor decisions per second after its first round. It played the same spent team pairings and round sizes under a different observation, policy, opponent mix and simulator seed law. The timing includes complete trajectories, re-read, two PPO steps and checkpoint writes. The model and AdamW state reloaded exactly. It used four simulator threads and one GPU. [Native driver](../../scripts/selfplay_native_profile.py) · [Profile](../../tmp/m2b-goal-native-01/profile.json)

On 16 fixed games, a player-only `ChannelSession` reproduced all 458 native observations, masks and sampled command strings. The typed bridge offered additional commands at 136 move requests. At those requests the vector masks matched Pikapro's direct battle API. Both paths reached identical terminal outcomes when driven by common choices. A separate Imprison replay preserved the held player's observation and mask while removing the rejected choice. Changing opposing reserve stat points left the actor's native observation and mask equal for both sides on open and closed sheets. Cold replay also reproduced one native PPO round, including all 64 trajectories, optimizer and RNG. [Action and channel probe](../../tmp/m2b-goal-native-actions-05/report.json) · [Native cold replay](../../tmp/m2b-goal-native-cold-01/report.json)

The larger evaluation found a forced pivot where `ChannelSession` also offered a double pass. The evaluator now excludes that entry when the typed player request requires a switch. The original prefix and all 64 games in the repaired batch reproduced through the pivot. A separate lead-swap diagnostic found 41 identical observation and mask pairs where an index changed meaning. Its teacher replay confirmed eight cases with different required action labels. The flat native learner remains a throughput prototype pending a stronger representation. [Pivot replay](../../tmp/m4-goal-native-switch-replay-01/report.json) · [Slot collisions](../../tmp/m4-goal-native-slot-probe-01.json) · [Teacher replay](../../tmp/m4-goal-native-slot-label-probe-01.json)

## First throughput pass · November 26, 2026

November 26, 2026 · roadmap [milestone 2b](BUILD_PLAN.md#2b-make-training-throughput-fit-the-game-budget) · learner: teacher-512 continuing PPO on Pikapro (the long-PPO and large-batch loop)

**One learner now trains 24,542 games/hour, up from 5,773 (4.25×), when six collection worker processes feed it.** The single-process path reaches 12,556 (2.17×), and three such learners side by side reach about 30,800 in aggregate. Each change was timed on the same workload with its own equivalence check:

| Change | Games/hour, one learner | Equivalence |
|---|---|---|
| Archived design (pool width 6, inference cap 12) | 5,773 | reference |
| 64 concurrent games, inference cap 64 | 7,459 (1.29×) | identical choices, views and rewards; float rounding only |
| Storage and hashing fast path | 9,819 (1.70×) | byte-identical games and updates |
| Encoding reuse in re-verification | 10,699 (1.85×) | byte-identical games and updates |
| PPO and evaluation microbatch 64 (was 16) | 12,556 (2.17×) | identical choices and rewards; float rounding only |
| 4 collection workers, each re-verifying its share | 18,929 (3.28×) | identical choices, views and rewards; RNG receipts equal |
| 6 workers, each also writing its share's games | **24,542 (4.25×)** | as above; index and updates byte-identical to the main-writer variant |

That reaches about 59% of the roadmap's illustrative 41,700 games/hour (1M games in one compute day). The November 26 profiles used the prototype driver.

## How to use it

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=":4096:8"; python scripts/selfplay_m2b_profile.py --rounds 4 --games 64 --width 64 --batch 64 --fast --cache --microbatch 64 --out tmp/<fresh-dir>
```

- **Run settings.** `--width` and `--batch` set `design['pool_width']` and `design['maximum_inference_batch']`; the archived values are 6 and 12. `--microbatch` sets `learner['microbatch']` (16 archived). They change float rounding only.
- **Fast path.** `--fast` calls [`fast_path.enable()`](../../src/doubles/selfplay/fast_path.py), and `--cache` calls `fast_path.enable_encoding_cache()`. Any trainer can call both before building its pool. Their outputs are byte-identical.
- **Restart check.** `--check-restart` takes a live checkpoint two ticks into round 0, restores it into fresh models and compares the finished games.
- **Profiler.** It wraps every stage with inclusive timers and records bridge bytes, inference batch sizes and cache hits. [Profiler](../../scripts/selfplay_m2b_profile.py) · [Fast-path tests](../../tests/selfplay/test_fast_path.py) (8 pass, plus 7 Pikapro environment tests)

Sealed contracts bind the exact bytes of `rollout_storage`, `experiment_storage`, `provenance`, `pikapro_env`, `tactical_learning` and `tactical_model`. The fast path therefore swaps implementations at run time and edits none of those files. Earlier checkpoints still restore under their own source guards.

## Measurements

One learner, ancestry 2026103001, teacher-512 final, four rounds of 64 games on fresh rows of the historical 32 teams. That covers 128 closed-sheet and 128 open-sheet games, 128 on each side, under the standard opponent cycle. Hardware is one RTX 4080 SUPER (16 GB), 16 CPU threads and Windows 11, with nothing else running. Values are steady-state means of rounds 1–3 in seconds per round (inclusive; children are indented).

| Stage | Archived | Wide | + fast path | + encoding reuse | + microbatch 64 |
|---|---|---|---|---|---|
| **Round wall time** | **39.9** | **30.9** | **23.5** | **21.5** | **18.3** |
| Collection | 19.2 | 10.6 | 9.4 | 9.5 | 9.5 |
|   Policy selection, all roles | 13.2 | 5.7 | 5.3 | 5.5 | 5.3 |
|     Typed learner banks (mean batch) | 11.7 (4.1) | 4.8 (23.6) | 4.5 | 4.7 | 4.5 |
|   Game steps (engine, bridge, projection) | 5.4 | 4.9 | 4.0 | 4.0 | 4.1 |
|     Bridge view updates (42 MB in, 8 MB out) | 2.7 | 2.3 | 1.8 | 1.8 | 1.8 |
| Serialization | 4.5 | 4.2 | 1.3 | 1.6 | 1.3 |
| Re-read of stored games | 3.4 | 3.5 | 1.8 | 1.7 | 1.8 |
| Packing and behavior re-verification | 5.5 | 5.2 | 4.4 | 2.2 | 1.8 |
| PPO update (2 epochs, about 460 samples) | 4.5 | 4.4 | 3.9 | 3.8 | 1.8 |
| Update audit | 1.2 | 1.2 | 1.0 | 1.0 | 0.5 |
| Checkpoint | 0.3 | 0.3 | 0.3 | 0.3 | 0.4 |
| **Games/hour** | **5,773** | **7,459** | **9,819** | **10,699** | **12,556** |
| Decisions/second in collection | 48.5 | 87.7 | about 99 | 98.4 | 98.0 |

The archived design ran 6 games at a time, so each typed-policy call saw about 4 actors. Inference overhead per call dominated the round. With 64 concurrent games, each call sees about 24 actors. Peak GPU allocation is about 230 MB, or 452 MB with microbatch 64, against the 2 GiB per-process cap. Setup takes about 20 s per process.

**Three learners in parallel** (ancestries 2026103001–3, all changes, five rounds each) ran at 10,442, 10,194 and 10,199 games/hour, **30,835 in aggregate**. On the archived path, three parallel learners ran at about 5,300 each in the [large-batch run](M4_BIG_BATCH.md). Independent seeds add replication throughput, not one policy's rate.

[Profiles](../../tmp/) `selfplay-m2b-profile-`: `base-01` (sha256 `d7cdca9d…`), `wide-01` (`4b492389…`), `widefast-02` (`2a31b889…`), `cache-01` (`6ba7dcb5…`), `mb64-01` (`ba1502e4…`), `restart-01` (`19c795c5…`), `par3-2026103001/2/3` (`6b2b8b9b…`, `02ebf746…`, `704d17b5…`)

## Equivalence

- **Wide pool versus archived pool, same schedules, start and RNG streams.**
  - **Games:** all 256 had identical choices, actor views and rewards.
  - **Behavior:** log-probabilities differed by at most 1.4 × 10⁻⁵, against the established 5 × 10⁻⁴ reproduction tolerance. Values differed by at most 4 × 10⁻⁷.
  - **Why:** sampling uses per-stream generators, so batch composition changes only float rounding. That rounding reaches the update through the stored log-probabilities and moves parameters by up to 4.7 × 10⁻⁴ after four updates.
- **Fast path versus none, and encoding reuse versus none, both wide.** All 256 stored game files were byte-identical in each comparison. So were every update's parameter hash, the behavior reproduction errors and the update-audit receipts.
- **Fast-path replacements.** [Tests](../../tests/selfplay/test_fast_path.py) compare each one with the original it replaces:
  - context validation and packing: same output and the same errors for every invalid context;
  - stored-game decoding: identical values;
  - the canonical semantic digest: identical bytes on stored games and 3,000 randomized nested structures;
  - the float guard: it flags every float that orjson spells differently, across about 300,000 values at every magnitude.

  orjson and Python's JSON spell floats differently only below 1e-4. Those values go to the original encoder.
- **Encoding reuse.** The cache is keyed by the canonical digest of the actor as stored. A hit requires the stored actor to equal the encoded one byte for byte, and a miss recomputes. About 760 of every 860 re-verified actors hit. The misses are mostly the coordinate-model priors, which never pass through the typed bank. Re-verification still re-evaluates every behavior log-probability and value, re-expands GAE and replays every scripted decision.
- **Microbatch 64 versus 16.** Across four rounds, choices and rewards were identical. Stored log-probabilities differed by at most 1.5 × 10⁻⁵ and parameters by at most 1.4 × 10⁻⁴. Per-epoch approximate KL matched to five decimals. This is the same objective and step, with a different summation order.
- **Interrupt and resume** (wide pool with the fast path). A live checkpoint taken two ticks into a 64-game round, restored into fresh models and a fresh 64-wide pool, finished with 64 of 64 games byte-identical.
- **Not exercised.** No request correction occurred in these rounds, so the corrected-game replay path ran without a correction. The fast path does not touch the correction code. The reference engine was not profiled.

## Parallel collection (prototype)

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=":4096:8"; python scripts/selfplay_m2b_parallel.py --rounds 4 --workers 6 --width 11 --out tmp/<fresh-dir>
```

Each worker process has its own Pikapro engine, Node view bridge, typed policy copy and pool, with the fast path and encoding reuse enabled. Every round, the main process sends the current weights and a contiguous share of the rows. Each worker:

1. plays its share of the games;
2. writes each game file and receipt exactly as `GameWriter.append` would;
3. returns the receipts and its generator states.

The main process writes and checks the index in schedule order and rebuilds the player-RNG receipt from the workers' generator states. Each worker then re-reads its share from the stored files and re-verifies it with the same weights: behavior log-probabilities and values, GAE, scripted decisions and the correction replay audit. The main process concatenates the samples in schedule order and runs the unchanged PPO update, update audit and checkpoint. [Driver](../../scripts/selfplay_m2b_parallel.py)

| Seconds per round (steady state) | 4 workers | 6 workers | 8 workers | 6 workers, worker writes |
|---|---|---|---|---|
| Collection (slowest worker plus weight transfer) | 5.3 | 4.9 | 4.9 | 4.2 |
| Game writes (main) | 1.2 | 1.3 | 1.3 | 0.2 |
| Re-read and re-verification (workers) | 1.3 | 1.0 | 0.9 | 0.8 |
| PPO update (main) | 2.4 | 2.3 | 2.5 | 2.3 |
| Update audit (main) | 1.2 | 1.2 | 1.2 | 1.1 |
| **Round wall time** | **12.2** | **11.4** | **11.5** | **9.4** |
| **Games/hour, one learner** | **18,929** | **20,657** | **20,074** | **24,542** |

**Equivalence against the single-process path** on the same rows and microbatch, four rounds:
- **Games:** every game had identical choices, actor views and rewards, at 4 workers and at 6 with worker writes.
- **Behavior:** log-probabilities differed by at most 1.7 × 10⁻⁵, because each worker's inference batches hold only its own games.
- **Receipts:** the player-RNG and global-RNG receipts, sample counts and boundary counts were equal.
- **Parameters:** they drifted by at most 3.7 × 10⁻⁴ after four updates, the same float-rounding effect as a pool-width change.
- **Worker writes:** against the main-writer variant, the game index (with every file's SHA-256), every update, every receipt and the behavior errors were byte-identical.

**Limits.** Live mid-round checkpoints run only on the single-process path. No request correction occurred in these rounds. Setup takes about 50 s for six workers. The main process's PPO update and audit run about 30% slower than alone (2.3 s against 1.8 s), likely from sharing the GPU with six worker contexts.

[Runs](../../tmp/) `selfplay-m2b-parallel-`: `02` (4 workers, sha256 `b9bc52bd…`), `k6-01` (`7410b225…`), `k8-01` (`ce8155fa…`), `k6-02` (6 workers with writes, `3f268651…`)

## Decision at the intended scale

| Planned games per learner | Single process, 12,556/hour | Six workers, 24,542/hour |
|---|---|---|
| 100,000 | about 8.0 h | about 4.1 h |
| 1,000,000 | about 3.3 days | about 1.7 days |
| 330M (Shao's reference) | about 3.0 years | about 1.5 years |

The roadmap's illustrative targets are 41,700 games/hour (1M in one compute day) and 458,400 (330M in 30 days). One learner with six workers reaches 59% of the first. Under the roadmap's rule, the long run stays deferred. It is deferred on learning grounds anyway: [longer PPO](M4_LONG_PPO.md), an [opponent mix](M4_OPPONENT_MIX.md) and a [4× batch](M4_BIG_BATCH.md) all plateau near 50% against the heuristic, so more games of this recipe have not yet shown a benefit. A smaller informative run, such as 100,000 games per learner, now fits about 4 h locally.

**Limiting stages now (six workers, 9.4 s per round).** Collection takes 4.2 s. That is the slowest worker's longest games, each step of which must wait for the previous decision. The main process's PPO update and audit take 3.5 s, and re-verification 0.8 s. The next levers, largest first, each with its own equivalence check:

1. **Overlap the main process's update with the next round's setup.** This is weight transfer and worker resets. On-policy PPO still needs the new weights before the next games start.
2. **Keep the update and audit off a crowded GPU.** Pin worker inference to fewer contexts, or batch it in one inference server process.
3. **Larger rounds.** These amortize the longest-game critical path, but round size is a recipe setting with its own strength test. The [4× batch](M4_BIG_BATCH.md) was flat, not harmful.
4. **One inference call for the learner and its self-play copy, and leaner bridge views.** Each update returns about 40 KB of JSON per game step.
5. **Pikapro's native vector interface.** This is the roadmap's fallback if the bridge path cannot reach the target. It needs a semantic adapter for the learner's observation and joint-action mapping.

The maintained path above adds live checkpoints, correction replay and evaluation. The [cluster handoff](BUILD_PLAN.md#cluster-training-handoff) requires a fresh throughput measurement on each intended GPU type before sizing a job.
