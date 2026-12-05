# P3AQ explicit admission and from-scratch PPO smoke — 2026-10-20

**Completed:** explicit restricted admission, 128 complete learning games,
3,230 player decisions and four primary AdamW steps. The checkpoint replay and
live reference transfer checks pass. This is a functional pipeline result on
the exact two-team pool. Playing strength is **unmeasured**; broad P3/P4/P5 and
scaling acceptance are not claimed.

## Admission and source boundaries

Production admission is now **two teams**, issued through the unchanged reviewed
command and P3AP acceptance. Manifest:
`tmp/selfplay-p3aq-admission-01/run-manifest.json`, SHA256
`4b40f916be8d72acb64ec8fdeab14614a74f5ac5cf8ea04f6e3606688d0df440`.
It admits only the two existing exact semantic/runtime bindings, their reviewed
opponent pool, CTS/OTS and continuous Gen5. No other training or held-out team is
admitted. The old diagnostic DLL/build metadata, 189 runtime sources, corpus,
active validation basis and roster-only rejection guards remain unchanged.

The new learner has a separate **199-source** contract, digest
`d2158cd1233c2a9acde09d23e9bde4838c6ac7bce15956a61625ea26de2482ee`.
This includes the 189 unchanged runtime sources and ten new config/model/
learner/runner/test files. The pilot saves that source capsule, complete schedules,
configuration, admission/dex/runtime bindings, raw player-perspective rollouts,
behavior versions, update metrics and checkpoint contracts. No archived P3AO
trajectory is used as an environment transition. No pretrained or BC policy is
loaded.

## Model and learner

The smoke model has **507,425 trainable parameters**: width64, one noncausal
pre-normalized transformer block, four attention heads, FFN128, dropout0 and FP32.
These are deliberately smaller project smoke defaults, not disclosed author
settings or an architecture/strength replication. Static categorical IDs come
from the bound Dex; numeric tokens include own stats/allocations, revealed foe
information, roster/move/preview/sheet data and field data. A byte CNN encodes
all persistent public context without truncation, with an explicitly bounded
last-eight-public-events window. Exceeding declared capacity fails. No trusted
state, opponent-private sets, chance words or native snapshot enters the model.

Move/switch/pivot/replacement probabilities use the complete legal candidate set:
`pi0(first|I) * pi1(second|I,first)`. A learned pair interaction conditions the
second distribution; infeasible first actions and illegal pairs receive no mass.
Preview uses four learned autoregressive picks without replacement over all360
ordered parties. Preview log probability participates in PPO. The critic is a
player-perspective tanh signed-result value in[-1,1]. Both current-policy player
streams contribute; a complete battle still counts as one game.

Each round freezes one behavior-policy version. Intermediate rewards are zero;
true terminal rewards are+1/-1/0 and delivered once per player. GAE uses gamma1,
lambda0.95 per player's **own decision**, including preview/pivots; waits add no
artificial decision or alternating sign flip. The learner rejects incomplete
whole games, broken player/episode/next-state chains and mixed behavior versions.
The final run had **zero cutoffs**. Its prospective128-game target had to be met
before the run could report a passing pipeline; there was no sample extension.

AdamW uses learning rate0.0003, betas(0.9,0.999), epsilon1e-8, weight decay0.01,
clip0.2, value coefficient0.5, entropy coefficient0.01, gradient norm cap0.5 and
KL guard0.02. Two full-rollout epochs follow each64-game round. Microbatches of16
accumulate gradients with their exact fraction of the complete rollout loss;
there is **one optimizer step per epoch**, not one per microbatch. Advantages
normalize over all eligible player samples together. Opponent auxiliary loss,
league sampling, recurrence, search and reward shaping are absent.

Checkpoint writes use a fresh directory, fsync and atomic replacement. Readers
verify manifest/file hashes and exact feature/dex/action/source/runtime contracts
before weights-only loading. The scope is synchronous complete-episode
boundaries: there are no unfinished games, recurrent states or league records
to resume. This does not certify general asynchronous or mid-episode P5 resume.

## Validation and learning result

**163 targeted Python tests pass**, no failures/errors/skips or warnings in the
final run. They include analytic terminal GAE, censor rejection, a learnable
conditional coordination task, exact joint probabilities/entropy and sampling,
all360 preview parties, actor-only features, padding/candidate-order invariance,
CPU and CUDA finite updates and checkpoint loading, admission integration, and
the unchanged122-test runtime/admission/Gen5 package. No Rust implementation or
new Rust test result is claimed. Full roster/side equivariance, the complete P4
curated task set and broad-corpus learning remain open.

The primary run completed128/128 games across all four ordered pairings and
CTS/OTS, with16 games per pairing/mode cell. It produced **1,813 decision
boundaries / 3,230 learner decisions**, including256 preview decisions. Both
rounds completed two optimizer steps; gradients/losses/weights remained finite
and parameter hashes changed. The maximum no-update absolute log-probability
error was **9.54e-7**, under the prospective5e-4 tolerance. Value reproduction
error was at most2.39e-7. Neither update hit the KL stop.

- Round0:1,665 samples; approximate KL after two steps0.005784. Value MSE on
  that same batch decreased0.584669 to0.571500.
- Round1:1,565 samples; approximate KL after two steps0.004700. Value MSE on
  that same batch decreased0.601661 to0.594067.

These are finite-update and within-batch fitting checks, not evidence of better
battle strength. The seeded initial, intermediate and final parameter hashes are
stored in the result and checkpoint manifests.

A separate **64-game replay** resumed the first-round checkpoint and reproduced
the second round's complete trajectories, update metrics, final parameters,
optimizer state and Python/NumPy/Torch/CUDA RNG fingerprints exactly on this
software/device contract. Its64 battle executions and two optimizer steps are
replays, not additional unique training credit.

A fixed-seed evaluation against uniform and frozen-initial baselines used16
balanced contexts per baseline, with both learner orientations. Each ran through
native and reference backends: **64 executions / 900 boundaries**, with identical
complete trajectory hashes, actions, actor observations, policy probabilities,
values and outcomes. Reference outcomes were12 wins/4 losses against uniform and
9 wins/7 losses against the frozen initial model, no draws. These tiny paired
checks establish transfer and pipeline behavior; they do not estimate competitive
strength or justify a claimed learning improvement.

The artifact audit recomputed all256 complete game artifacts across primary
training, resume and evaluation, covering3,596 boundary executions. It independently
reconstructed same-player GAE in closed form, checked legal selected candidates,
terminal/censor rules, behavior versions, counts, source bindings, exact output
membership, optimizer checkpoints and RNG fingerprints. A separate fresh-process
replay of the first learner batch reproduced the first two update metrics and
model/optimizer checkpoint exactly; that replay executed no new battles and has
zero additional training credit.

## Device choice, timing and memory

CPU/CUDA comparison happened before launch. The representative calibration used
preview and late-game states from eight complete admitted games, context chunks7
through121. On the RTX4080 SUPER, single-actor forward/transfer was slower than
CPU (4.09ms vs2.41ms), but microbatch16 forward/backward was faster (30.61ms vs
146.00ms, about4.77x). The declared mixed model-cost projection favored CUDA;
it was not an end-to-end speed estimate. The pilot used CUDA and one CPU torch
thread, with deterministic math attention, TF32 disabled and no dropout.

Before launch the user was warned of a5–12 minute window and a900-second execution
guard. Resource checks found AC power,13.1GiB available RAM and195GiB free disk.
The run started about12:01 Eastern and finished earlier than that estimate:
**151.42s actual outer-command elapsed**. The in-run measurement was
135.09s elapsed / 130.56s parent CPU; the sampled process-tree
CPU total was147.73s. Descendant sampling can miss the last fraction of
CPU time. No unexplained elapsed interval appeared in these bounded commands;
the historical8h50m audit interval remains preserved and unresolved.

Primary training's measured components, excluding checkpoint/startup and separate
resume/evaluation work, total **68.78s**:

- Admitted collection including model encoding/inference, native actor export,
  legality, guarded resets and trajectory bookkeeping: **43.98s**,
  **2.91 complete games/s** (round rates2.75 and3.09).
- Learner sample encoding/GAE validation/packing: **3.44s**.
- Lossless rollout serialization: **8.08s**.
- Probability/value reproduction, PPO forward/backward, gradients, optimizer and
  update diagnostics: **13.28s**.

Collection itself includes7.20s model encoding/transfer and14.14s model
inference/sampling. These overlap the collection total and must not be added
again. Timed primary components correspond to about47.0 learner decisions/s,
including the four steps and lossless logging. The full151s command also includes
resume and live reference evaluation; it is not a pure training-rate denominator.
This workload differs from P3AP's uniform collector benchmark. No10x/650x/7k-games
performance replication or large-training feasibility claim is made.

Maximum **sampled aggregate process-tree RSS** for the full command was
2,336,874,496 bytes (2.18GiB), sampled every0.2s and including
Node descendants. It is not an exact physical-system high-water mark.
The full pilot did not capture its CUDA allocator high-water mark. A fresh-process
replay of the exact1,665-sample first learner batch measured
**314,240,000 bytes (299.7MiB) allocated** and
**746,586,112 bytes (712MiB) reserved**. That is a directly measured
representative learner replay, not a full-pilot GPU peak. The earlier chat's359MiB
allocated figure was corrected; these saved measurements are authoritative.

## Artifacts, commands and continuation

- Admission: `tmp/selfplay-p3aq-admission-01/run-manifest.json`.
- Final device preflight: `tmp/selfplay-p3aq-device-03/run-manifest.json`.
- Pilot: `tmp/selfplay-p3aq-pilot-01/run-manifest.json`; exact source capsule,
  contract, schedules, compressed actor rollouts and metrics live beside it.
- Checkpoints: `checkpoint-initial`, `checkpoint-1`, `checkpoint-2` within the
  pilot directory. Final parameters SHA256:
  `8f077c93e6a76dba450d43fb93c4e1c8a51c23264a594ead04b5d2e5a30ecad9`.
- Separate learner replay: `tmp/selfplay-p3aq-memory-01/run-manifest.json`.
- Exact arguments, PID records, stdout/stderr, durable actual exits, elapsed/CPU/
  sampled-memory receipts, pytest XML and audit: `tmp/selfplay-p3aq-start-01/`.
  Final relevant commands are admission-01, tests-04, device-03, pilot-01,
  memory-01 and audit-01. All exited0. Earlier probes and superseded development
  records remain preserved; only final preflight03 and pilot01 are final candidate
  evidence. No earlier samples are pooled into this pilot or the P3AO verdict.
- Final sealed release: `tmp/selfplay-p3aq-final-release-01/run-manifest.json`.

Executable entry points are `scripts/admit_selfplay_runtime.py`,
`scripts/benchmark_selfplay_smoke.py` and `scripts/train_selfplay_smoke.py`.
The exact primary run was:

```powershell
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe tmp/p3aq-command.py pilot-01 scripts/train_selfplay_smoke.py --out tmp/selfplay-p3aq-pilot-01 --device cuda --wall-seconds 900
```

That output is immutable and the command must not be rerun against it. A later
new experiment needs a new source/configuration contract and fresh output; a
changed checkpoint contract must not silently load. The checkpoint reader and
actual64-game resume check are the executable continuation proof.

Next: independently review the learner/information/probability/censor/checkpoint
contracts and this bounded result. Before larger training, profile batched
inference across independent environments and larger exact-gradient microbatches,
lossless serialization and full-run GPU telemetry. Preserve deterministic tests
and admission guards. Complete P4's missing curated/equivariance tests and P5's
broader resume requirements before claiming those phases complete. Use the
reviewed1,248-team/967-family worklist for the next exact mechanic/pool expansion;
Tailwind/High Horsepower and the first Salamence-family representative remain
concrete implementation candidates, not admitted support. Longer two-team
training would not resolve the diversity gap.

Only the exact two teams are admitted. No broad activation, long campaign,
paid compute, ladder, live deployment, emulator input, external messaging or
monitor change occurred. Unrelated dirty work and original handoff/continuation
bytes remain preserved. Playing strength remains unmeasured.
