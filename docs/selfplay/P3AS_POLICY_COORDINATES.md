# P3AS policy coordinates, curated learning and integration — 2026-10-20


Completed a larger P4 policy package: reversible actor coordinate transforms,
canonical policy input and action pullback, a repaired autoregressive preview
head, five full-network learnability diagnostics, and a fresh **128-game /
1,978-boundary** admitted PPO integration pilot.
**253 targeted tests pass.** Training remains restricted to the original two
teams. Playing strength is **unmeasured**. Full P3/P4/P5 completion and independent
learner acceptance are not claimed.

## What changed and what stayed bound

Nine new config/module/CLI/test files form a separate **217-source** learner
contract, digest `ec09571300b91b91182645c043129abac5659e45392101c8d1c4309029d73e2f`. All **208 prior learner/runtime sources**,
including all **189 accepted native/runtime sources**, retain their exact bytes.
No native mechanics, engine/DLL/Dex/corpus, regulation basis, old rejection guard,
helper/live default or admission record was changed. The regulation continues to
resolve through `config/regulation.py` and the accepted runtime bindings.

Admission is still `tmp/selfplay-p3aq-admission-01/run-manifest.json`, SHA256
`4b40f916be8d72acb64ec8fdeab14614a74f5ac5cf8ea04f6e3606688d0df440`.
Only its exact two teams, four ordered pairings, CTS/OTS and continuous Gen5 are
used. No additional training or held-out family is admitted or read for learning.
P3AQ/P3AR have no newer independent learner review on disk; this package does not
invent that acceptance. The original P3AP restricted runtime acceptance remains
the authority for the unchanged two-team admission.

## Reversible coordinate contract

`actor_coordinates.py` changes own roster IDs/rows, both active-slot labels and
relative action targets together. It also changes opponent preview/sheet
presentation order. Own numeric fields, stats, allocations, moves, active indices,
public identity references (including nested evidence/history), own-menu order,
status ranges, preview parties and legal joint commands all follow the same
bijection. Public preview-announcement presentation follows its roster mapping;
the positions of those announcements and later event indices are retained.
Other public-event chronology and persistent knowledge are preserved. Canonical
JSON and immutable detached arrays are returned; native state is never edited.

Canonical input sorts unique own species and opponent preview species using the
bound Dex IDs, fixes active-slot coordinates using visible identities/history,
and sorts the transformed legal candidates. A reversible candidate map sends a
sample back to its original request-relative row before submission. Separate
per-game/player RNGs sample the canonical ordering, preserving the semantic draw
under relabeling. The network receives only the transformed `GeneralActorView`;
the inverse map, seeds, tickets, pool identities and trusted state stay outside.

The declared scope requires **six unique own and preview species**, matching the
admitted pool. Ambiguous duplicate-species rosters, malformed schemas and invalid
permutations fail. Preview has no observed active-slot coordinates, so arbitrary
preview slot swaps are rejected; its four ordered party picks remain meaningful.
This is a policy coordinate contract, not a proof that changing physical
simulator queue/PRNG order leaves a battle invariant. Player batch exchange is
tested with already player-relative actors. A forced negative-value relation
between two different private information sets is neither assumed nor claimed.

All 38 transform/unit cases plus complete-game tests check inverse round trips,
canonical equality, candidate maps, normalized probabilities, sampled action
pullback, both information modes, all four pairings and terminal states. CPU and
CUDA finite PPO/checkpoint continuation also pass. The final artifact audit
checks another **3,528 primary decision actors**
under nontrivial roster/preview/ally/foe transforms.

During implementation, transforming next-actor fields before checking raw player
chains could have normalized away an erroneous relabeling. The new preparation
path now invokes the unchanged complete-episode learner validation on the original
raw chains first, then re-encodes only decision features/action indices. A
regression supplies unequal raw next actors with identical canonical charts and
requires rejection. This defect was in the new preparation code before the
pilot; the frozen P3AQ/P3AR paths were not changed.

## Preview repair and learnability gates

The first complete five-task diagnostic is preserved at
`tmp/selfplay-p3as-tasks-01/run-manifest.json`. Four tasks passed. Ordered preview
failed the fixed 200-step gate: its four winning-party probabilities ended at
[0.046823, 0.000672, 0.983566, 0.998313]. CLI exit zero
meant diagnostic execution completed; its `passed=false` verdict was retained.

The repaired model adds a **shared 32→64→1 per-member score** from existing own
numeric features to each autoregressive preview pick before the without-
replacement mask. The learned state query and recurrent dependence on earlier
picks remain. All 360 ordered four-of-six parties still form one normalized
distribution with summed pick log probabilities. The conditional move policy,
typed transformer backbone and terminal PPO objective remain as in the smoke
model. The model now has **509,602 parameters**, 2,177 more than the earlier
507,425-parameter smoke model. Model version is `canonical-shared-preview-score-v2`; feature
version is `canonical-actor-coordinates-v1`. These are project defaults, not a recovered
author architecture or an 8.7M-parameter replication.

The second diagnostic, `tmp/selfplay-p3as-tasks-02/run-manifest.json`, passes all
five gates using **identical state files, seeds, objective, learning rate and
200-step budget**. There was no additional seed search or sample extension.
Each task trains a separate network from scratch on four visible toy contexts,
then checks held-out coordinate presentations of those same contexts. Gates
require all greedy choices correct, every winning-action probability at least
0.8, mean probability gain at least 0.2 and coordinate transfer error below
5e-5. The audit recomputes the explicit task oracles and final probabilities from
the saved diagnostic weights:

- coordinated-targeting: minimum winning probability 1.000000; all four greedy choices correct; mean initial probability 0.148334.

- protect-plus-attack: minimum winning probability 0.999997; all four greedy choices correct; mean initial probability 0.241030.

- switching-restrictions: minimum winning probability 0.999997; all four greedy choices correct; mean initial probability 0.178907.

- target-remapping: minimum winning probability 1.000000; all four greedy choices correct; mean initial probability 0.143932.

- ordered-preview: minimum winning probability 0.999560; all four greedy choices correct; mean initial probability 0.002080.


The tasks cover coordinated focus fire, Protect plus partner attack, switching
with active/unbrought/trapped restrictions, target remapping and ordered preview
selection/lead placement. These are **oracle-labelled NLL/value diagnostics** on
explicit synthetic one-step tasks. They do not establish battle-optimal choices,
damage accuracy, PPO sample efficiency, unseen-state generalization, held-out
team-family performance or strength. No toy weights/labels enter battle PPO.
The primary pilot initializes independently from scratch; its initial parameter
hash is reproduced from its seed and differs from all saved toy models. The
existing analytic PPO/conditional-bandit and terminal GAE tests remain passing.

## Fresh battle integration and restart

The prospectively fixed schedule has **128 unique learning games**, 16 in each
pairing/mode cell. Two frozen-behavior 64-game rounds produce
**3,528 eligible player decisions** including 256 preview
decisions and **4 primary AdamW steps**. Zero cutoffs were
replaced or treated as draws. Both current-policy player streams train; each
battle counts once. Intermediate reward remains zero and genuine terminal
reward +1/-1/0. gamma 1, lambda 0.95, two full-rollout epochs, microbatch 16 and the
other optimizer/loss settings are unchanged project defaults.

- Round 0: 64 games, 984 boundaries, 1753 samples, 2 steps; final within-batch approximate KL 0.0042706; critic MSE 0.705854→0.596702.

- Round 1: 64 games, 994 boundaries, 1775 samples, 2 steps; final within-batch approximate KL 0.00278181; critic MSE 0.620458→0.553979.


All losses/gradients/updates are finite and parameters change. In addition to the
pilot's probability reproduction checks, the final audit reloads both behavior
checkpoints and reevaluates **every 3,528 primary
decision**. Maximum absolute stored log-probability/value errors are
9.53674316e-07/
2.38418579e-07, below the fixed 5e-4 bound. Same-player
chains, legal candidates, terminal rewards and closed-form GAE are recomputed.

The second round pauses with **8 unfinished games** after
five ticks and a nonempty optimizer. A real separate process verifies
**40 committed native prefix boundaries**,
restores the coordinate bank and per-player/global RNGs, completes 64 games and
replays 2 updates. Complete file hashes, update
metrics, parameters, optimizer and RNG states match uninterrupted execution
exactly. Repeated games/updates receive zero new training credit. This preserves
the P3AR synchronous committed-prefix replay scope; it is not serialization of
opaque native handles or general asynchronous/recurrent/league recovery.

There are 64 paired native/reference evaluation executions: 16 contexts per
uniform/frozen-initial baseline, both learner sides and all pairing/mode cells.
All complete trajectory hashes match. Reference outcomes are
`{"frozen-initial": {"draws": 0, "losses": 9, "wins": 7}, "uniform": {"draws": 0, "losses": 8, "wins": 8}}`.
These small fixed-seed outcomes are transfer checks; playing strength remains
unmeasured. Evaluation and diagnostic data never update the primary model.

## Throughput, memory and exact evidence

The four-case benchmark makes 64 admitted-reset executions on 16 unique contexts,
with zero optimizer steps or training credit. Same-device width changes retain
identical actions, actors, journals and rewards within the predeclared numerical
bound. CUDA width 8 measures **3.00 collection
games/s**, versus 2.39 at width 1
(1.26×). CPU width 8 collection
alone measures 3.20 games/s. GPU is selected
for the measured mixed collection/learning projection, not because every
individual component is faster. The selected microbatch 16 forward/backward is
19.63 ms. Device projections
exclude packing, storage and audit; they are ranking measurements, not strength
or author-throughput claims.

The prelaunch warning at `2026-10-20T12:59:55.885805-04:00` gave a 4–7 min window and 15 min guard after
AC/RAM/disk/source checks. Actual pilot command wall time was **222.25 s**;
in-run wall/parent CPU were 205.43/134.48 s.
Primary components total 106.07 s: collection 48.66, serialization and
semantic hashing 21.19, packing 21.51, update 14.71.
Primary collection alone is **2.63 games/s**. Coordinate processing
inside collection takes 15.78 s;
its time is included in collection, not added to the total again. No clean P3AR
speed ratio is claimed across different schedules, policies and learned states.

Full parent PyTorch CUDA allocator peaks are
**321.3 MiB allocated /
1614.0 MiB reserved**; child peaks are
303.2/
1292.0 MiB. These are per-process allocator
peaks, not combined GPU/system memory. Sampled process-tree RSS peaks at
5.27 GiB, with 0.2 s sampling; this is
not an exact OS peak. Historical unexplained elapsed intervals remain separate.

The artifact audit verifies **320 complete
game files / 4,776 boundary executions**:
128 learning,64 repeated resume,64 native/reference evaluation and 64 calibration.
Prefix replay and five synthetic tasks are counted separately. It checks source
capsules and exact file membership, all manifests/actual exits, admission lineage,
checkpoint states, schedules, actors, candidate maps, rewards, GAE, behavior
probabilities and all five toy verdicts. Failed diagnostic01 remains unchanged.
No Rust implementation changed or new Rust-test result is claimed.

Actual commands, PIDs, logs, durable exits and JUnit are under
`tmp/selfplay-p3as-start-01/`. Core outputs:

- Passing tasks: `tmp/selfplay-p3as-tasks-02/run-manifest.json`.
- Preserved failed tasks: `tmp/selfplay-p3as-tasks-01/run-manifest.json`.
- Benchmark: `tmp/selfplay-p3as-benchmark-01/run-manifest.json`.
- Pilot/contract/source capsule/schedules: `tmp/selfplay-p3as-pilot-01/`.
- Live checkpoint: `checkpoint-live/run-manifest.json` inside the pilot.
- Final checkpoint: `checkpoint-2/run-manifest.json` inside the pilot.
- Nested resume invocation/PID/exit: `resume-*.json` inside the pilot.
- Audit: `tmp/selfplay-p3as-start-01/audit.json`.
- Final release: `tmp/selfplay-p3as-final-release-01/run-manifest.json`.

Reproduction uses the project Python from the repo root and fresh output paths:

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/train_selfplay_coordinates.py --mode tasks --device cuda --out tmp/NEW-coordinate-tasks
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/train_selfplay_coordinates.py --mode benchmark --out tmp/NEW-coordinate-benchmark
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/train_selfplay_coordinates.py --mode run --out tmp/NEW-coordinate-pilot --benchmark tmp/NEW-coordinate-benchmark/run-manifest.json --tasks tmp/NEW-coordinate-tasks/run-manifest.json --wall-seconds 900
```

## Continuation limits

P3AQ/P3AR/P3AS can now be reviewed together as one restricted learner/systems
package: terminal PPO, batching, unfinished-session recovery, reversible policy
coordinates, learnability and native/reference transfer. This does not supply a
new independent review. Full P4 architecture/static-Dex coverage and performance,
league/PFSP training, recurrent/asynchronous recovery and broad diversity remain
open. Do not scale long training on two teams to address diversity. The existing
training-only 1248-team/967-new-family ranking still identifies exact mechanics
work (including Tailwind/High Horsepower/Salamence) before a new pool certificate
and review can admit further teams. Preserve held-out assignments and require
new interaction/semantic/chance evidence for every expansion.

Next substantive work should prioritize that exact mechanics/pool expansion,
with implementation, targeted differential tests, bounded resource/throughput
measurement and one continuation record delivered together. Retain the current
runtime/pilots as immutable evidence. Announce measured start/finish windows
before longer execution. No paid compute, ladder, emulator input, deployment,
external message, live/helper change or monitor was used here.
