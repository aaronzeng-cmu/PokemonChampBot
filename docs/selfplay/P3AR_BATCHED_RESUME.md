# P3AR batched PPO and unfinished-session recovery — 2026-10-20

Completed a larger bounded systems package: batched actor-only inference,
lossless trajectory storage, cross-process recovery with unfinished native games,
and a new from-scratch **256-game / 3,698-boundary** PPO pilot.
All **197 targeted tests** pass. The exact two-team admission is unchanged.
Playing strength remains **unmeasured**; P3/P4/P5 completion, architecture fidelity,
independent acceptance of this learner and broad-corpus support are not claimed.

## Source and admission boundaries

The learner contract binds **208 source files**, digest
`78c1039cfbb3f25332306b3283c5cc601ef3f5aadee630626d7f0b13dae00436`. All 189 accepted native/runtime sources and all 199 prior
P3AQ runtime/learner sources retain their exact bytes. Nine added config/module/
CLI/test files implement this package. The old P3AQ 199-source checkpoint contract
is not silently migrated. This run initializes a new 507,425-parameter model from
scratch under the new contract, using the same smoke architecture and PPO loss.
No author architecture or hyperparameters are inferred from this work.

The existing real admission remains
`tmp/selfplay-p3aq-admission-01/run-manifest.json`, SHA256
`4b40f916be8d72acb64ec8fdeab14614a74f5ac5cf8ea04f6e3606688d0df440`.
Only the original two exact teams, four ordered pairings, CTS/OTS and continuous
Gen5 are enabled. Runtime capability/DLL/Dex/corpus/active validation basis,
old diagnostic rejection guards and live/helper defaults remain unchanged.
Regulation resolves through the existing `config/regulation.py` binding.

## Collector and recovery contract

Eight native slots are stepped sequentially through the unchanged transactional
adapter. Only policy forwards are batched; a pool is not used concurrently.
Each game/player has a separate sampling RNG, so other games ending or waiting
do not consume its draws. The model sees only its `GeneralActorView`; keys,
submission tickets, reset seeds, journal receipts and checkpoint metadata do not
enter the network. Legal joint and ordered preview probabilities, masks,
same-player GAE and terminal-only rewards reuse the unchanged P3AQ learner.

A synchronous tick returns with every submitted choice resolved. A checkpoint
records actual active/completed slots, schedule cursor, committed choice journals,
both player RNGs for every scheduled game, model, nonempty AdamW state and global
Python/NumPy/Torch/CUDA RNGs. New atomic checkpoint files are hash-bound and
weights-only loaded with exact source/environment/contract checks.

Opaque native snapshots are process-local. Restart recovery constructs a fresh
admitted pool from the original reset inputs and replays each committed native
prefix, verifying both complete actor arrays and persistent public journals,
rewards, terminal/censor flags at every boundary. The current actor is reconstructed
before fresh submission tickets are used. Pending player decision chains are
rebuilt, retaining their original behavior probabilities and values. A pause
does not fabricate a terminal, censor, bootstrap, reset observation or draw.
This is committed-prefix replay, not serialization of a native snapshot handle.
It supports this synchronous, nonrecurrent, no-league collector only. Recovery
cost grows with saved prefix length; general asynchronous/P5 resume is open.

After the first64-game update, the second round pauses after five ticks with
**8 unfinished games**
and a nonempty optimizer. A real separate Python process reloads it, verifies
**40 prefix boundaries**, then completes the round
and its updates. All 64 resulting trajectory file hashes, update metrics, final
parameters, optimizer, global RNG and player RNG hashes match uninterrupted
execution exactly. These64 repeated games and 2 repeated
optimizer steps receive **zero new training credit**.

## Validation and learning evidence

The final suite has197 tests with zero failures/errors/skips/warnings. It includes
the unchanged163-test learner/runtime/admission package plus34 new tests for
batch probabilities/player-RNG independence, all eight pairing/mode native-prefix
comparisons, context byte round-trips, corruption/schema rejection, cutoff
discarding, identity/prefix drift rejection and CPU/CUDA unfinished-session
optimizer/RNG continuation. No Rust source changed or new Rust test result is
claimed. Earlier test discovery/temporary-directory errors are retained in the
command records; workspace-local pytest temporary directories resolved setup.

The new schedule prospectively fixes256 unique learning games:32 per ordered
pairing/mode cell. Four64-game rounds yield **6,617 eligible
player decisions**, including512 preview decisions, and **8
primary AdamW steps**. Zero games were cut off, replaced or added. Rewards remain
true terminal+1/-1/0; both current-policy player streams count toward samples,
while a battle still counts as one game. Gamma 1/lambda 0.95, two full-rollout epochs,
microbatch16 and all other loss/optimizer settings are unchanged project defaults.

Maximum no-update log-probability error is 9.53674316e-07, value error
2.38418579e-07, below the predeclared5e-4 bound. All updates/losses/gradients are
finite and weights change. Round details:

- Round 0:64 games/867 boundaries/1545 samples;2 steps; final within-batch approximate KL0.00447854; critic MSE0.990215→0.903466.

- Round 1:64 games/1004 boundaries/1809 samples;2 steps; final within-batch approximate KL0.00293562; critic MSE0.821149→0.727397.

- Round 2:64 games/897 boundaries/1606 samples;2 steps; final within-batch approximate KL0.00221882; critic MSE0.814802→0.708141.

- Round 3:64 games/930 boundaries/1657 samples;2 steps; final within-batch approximate KL0.00198754; critic MSE0.717514→0.626847.


These fitting diagnostics do not demonstrate stronger play. Paired live reference
evaluation makes 64 executions across 16 contexts/baseline, both learner sides,
all pairings/modes. Every native/reference complete trajectory hash matches.
Reference outcomes: {"frozen-initial": {"draws": 0, "losses": 4, "wins": 12}, "uniform": {"draws": 0, "losses": 4, "wins": 12}}.
The fixed small two-team sample is a transfer check, not a strength estimate.

The artifact audit reopens **448 complete
game artifacts / 6,662 boundary executions**:
256 learning, 64 repeated resume, 64 native/reference evaluation and 64 calibration
executions. It checks exact file membership/hashes, complete same-player actor
chains, legal candidates, rewards, independent closed-form GAE, behavior versions,
checkpoint tensor/optimizer/RNG hashes and every current/source-capsule binding.
Calibration consists of 16 unique contexts executed in four configurations;
resume-prefix replay work is separate from complete-game counts.

## Acceleration, timing and memory

The four-case preflight completed in
49.41 s. Same-device
width 1/8 runs produced identical actions, actors, journals and rewards, with
maximum log-probability differences9.54e-7. CPU and GPU are different sampling
implementations and their trajectories are not claimed identical.
Calibration uses validation resets and no optimizer steps; the primary pilot
uses explicit admitted training resets. Their rates are labeled separately.

CUDA width 8 measured **4.51 games/s**,
versus 3.46 at width1:
**1.30×** collection
speedup on the same 16 calibration contexts/device. This is a small systems
benchmark, not the author’s simulator throughput. Width1 already batches both
players when possible. The chosen 16-sample forward/backward measured
18.88 ms. Projection ranks
device/width only; it excludes storage/audit overhead.

New storage packs the complete actor context as base64 bytes inside a versioned
gzip JSON envelope; it restores every original context byte and DTO field.
For the selected case’s four measured full trajectories, legacy/compact sizes
were1,900,669/1,054,920
bytes, and encode/compress times 0.301/
0.378 s. This saves space but **does not speed
encoding**. Persistent knowledge/events and legal candidates are not shortened.

The prelaunch warning at 2026-10-20T12:31:17.573331-04:00 estimated 4–7 min; the single actual
pilot command completed in **244.02 s**. In-run wall time
226.19 s and parent CPU 161.67 s include
evaluation and the separate-process wait. Sampled process-tree CPU is
233.27 s. No earlier unexplained elapsed
interval is reclassified or included in these throughput numbers.

Primary timed components total 133.02 s: collection61.83 s,
serialization plus semantic hashing36.49 s, learner packing7.44 s,
updates27.27 s. Thus primary collection alone measured
**4.14 games/s**, and primary components together processed
49.74 eligible player decisions/s. Initialization,
checkpointing, resume verification, evaluation and audit are excluded from that
component rate and included where applicable in command wall time. Different
schedules/models/workload boundaries prevent claiming a clean P3AQ speed ratio.

Full parent CUDA allocator peaks, measured over training and evaluation, are
**331.8 MiB allocated /
1872.0 MiB reserved**.
Primary training peaks are 331.8/
1872.0 MiB. Separate child peaks
are 329.9/
1808.0 MiB. These are per-process PyTorch
allocator peaks, not combined GPU/system memory. Maximum sampled process-tree RSS
is 5.22 GiB at 0.2 s sampling; it is not
an exact OS peak. Resource checks verified AC power, sufficient RAM/disk before
launch. No paid compute, live deployment, ladder, emulator input or monitor used.

## Reproduction and continuation

All commands use `C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe` from
the repo root. Immutable outputs must not be reused:

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/train_selfplay_batch.py --mode benchmark --out tmp/NEW-batch-benchmark
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/train_selfplay_batch.py --mode run --out tmp/NEW-batch-pilot --benchmark tmp/NEW-batch-benchmark/run-manifest.json --wall-seconds 900
```

Each actual launch/PID/log/durable exit is under
`tmp/selfplay-p3ar-start-01/`; the nested resume has its own invocation/PID/exit
in the pilot directory. Failed development setup records are preserved.

- Benchmark: `tmp/selfplay-p3ar-benchmark-01/run-manifest.json`.
- Exact 208-source contract/schedules/capsule:`tmp/selfplay-p3ar-pilot-01/`.
- Live-session checkpoint: `checkpoint-live/run-manifest.json` in that output.
- Final checkpoint: `checkpoint-4/run-manifest.json` in that output.
- Fresh-process resume: `fresh-process-resume/run-manifest.json` in that output.
- Audit: `tmp/selfplay-p3ar-start-01/audit.json`.
- Final release: `tmp/selfplay-p3ar-final-release-01/run-manifest.json`.

Next review can assess P3AQ+P3AR together: learner law, systems batching,
unfinished-session restart and paired transfer. No independent P3AQ/P3AR learner
acceptance is invented here. Keep the admitted two-team scope until exact new
mechanics/pool evidence and review support an extension. Do not schedule long
two-team training to address corpus diversity. Full P4 curated tasks/roster and
side equivariance, asynchronous/recurrent/league resume, and broad strength
evaluation remain open. The ranked1248-team/967-new-family training-only worklist
still provides the next exact mechanic/pool expansion; its requirement counts
are estimates rather than admission evidence. Future work should combine a
substantive implementation+targeted validation+bounded resource/performance
measurement into one review milestone. Warn with measured runtime/resource
estimates before any longer execution.
