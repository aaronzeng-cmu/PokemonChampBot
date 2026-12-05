# P3AP restricted native runtime integration — 2026-10-20

The accepted two-team validation evidence now has a separately versioned
capability, a transactional native adapter, a player-perspective collector and
an explicit admission command. This integration is ready for independent review.
No production training admission has been issued. Training admission remains
zero; optimizer updates remain zero; playing strength remains unmeasured.

P3AO_REVIEW.md requires: **“After that restricted integration passes review,
explicitly admit those two teams and run the smallest end-to-end
collection/PPO/evaluation smoke pilot.”** This milestone implements and validates
the integration before that review. Unit tests use conspicuously labelled
synthetic reviews to exercise the positive admission path; these are not
production acceptance or admission records. No PPO or strength claim follows
from those tests or from uniform-policy collection.

## Executable integration

- `restricted_capability.py` prepares/verifies a new
  `restricted-native-runtime-capability-v1` certificate. It binds the accepted
  P3AO verdict, P3AN contract, original source/proof capsules, unchanged repaired
  native DLL/build, complete engine inventory, exact training corpus and two
  reviewed source/runtime team bindings. Its 189-source closure includes the
  admission/acceptance logic, adapter, collector, CLI harnesses and tests.
- `training_adapter.py` provides `RestrictedTrainingPool`: preview/reset,
  immutable actor observations and legal joint candidates, exact action decoding,
  step, one-shot terminal rewards, explicit administrative cutoffs, and owned
  snapshot/restore/release. `LearnerView.select` creates a side/revision/phase/
  episode-ticket-bound choice. Both choices are checked before native mutation.
  Failed post-step projection/transfer rolls the native state back; reset and
  restore prepare views in a private staging slot before replacing the target.
  The pool and collector use synchronous, single-thread orchestration. Width is
  environment storage, not a claim of parallel collection throughput.
- Policies receive `GeneralActorView` only. Tickets, trusted snapshots, native
  state, RNG and diagnostic exports stay outside policy input. Returned arrays
  are detached, backed by immutable bytes; the observation mapping is read-only.
  Reference simulation and archived trajectories are not native transitions.
- `restricted_collector.py` keeps independent player decision chains through
  waits, pivots and replacements. It stores legal candidate, behavior log
  probability/value/version and the next observation for the same player.
  Terminal reward goes exactly once to each player's last decision. Cutoffs are
  censored, never draws, and retain the current episode's observation. A future
  smoke trainer must require complete episodes rather than train on incomplete
  cutoff games; a waiting cutoff cannot supply a decision-state bootstrap.
- `restricted_admission.py` and `admit_selfplay_runtime.py` consume a separate
  exact-hash independent integration review, matched validation evidence and
  explicit two-team admission request. `RestrictedAdmission` enables the new
  adapter's `reset_training`, preserving the old immutable capability/build and
  corpus. Drift in admission, capability or review rejects further mutations.
  Without that separate admission, training reset rejects before mutation.
- `rank_selfplay_diversity.py` produces a training-only mechanics/family worklist.
  It cannot admit any team or change the supported pool.

Only the two semantic IDs in P3AO_REVIEW.md are selectable, in all four ordered
pairings, with full roster permutations and CTS/OTS. Exact set substitution,
unknown IDs, broader opponent pools, diagnostic truth modes and legacy chance
mode are refused. Even another team with overlapping requirements is outside
this certificate. The regulation still comes solely from config/regulation.py.

The runtime pins resolved Python/Node executable hashes and injection switches.
The full launch environment fingerprint is retained as provenance. PATH spelling
is not an equality condition: pytest's Qt plugin appends PySide6 while the exact
resolved binaries remain unchanged. Node injection switches remain rejected.
Accepted historical evidence is checked as an immutable contract/capsule, without
requesting another archival execution under its old process environment.

## Validation and measured collector throughput

Final candidate07 passes **122 targeted Python tests**. These include new adapter,
admission and diversity tests plus the unchanged training-admission and Gen5
suites. Coverage includes all ordered pairings and information modes; stale,
foreign, wrong-side and invalid choices; source/certificate/corpus drift;
transactional failures; independent resets; snapshot ownership and continuation;
terminal reward delivery; cutoffs; original guards; and reference-fallback
prohibition. The unchanged native DLL was used; no new Rust build or Rust-test
result is claimed.

The final bounded live comparison passed **64 complete games / 926 boundaries**,
**1,980 actor-side comparisons** and **156 owned snapshot restores**, with zero
mismatches. It includes 128 preview, 1,262 move, 219 wait, 223 replacement and 20
pivot side requests. These check complete actor observations, legal candidate
order, public context/journals, rewards, endings and restored continuation.
Full hidden-state/future-state and chance certification remain the already
accepted P3AO lineage, not a new claim made by this actor harness.

The matched complete-game collector used 64 balanced seeds, both information
modes, full permutations and independent uniformly sampled legal joint policies.
It ran in native/reference/reference/native order. Every trial completed all
64 games, 993 boundaries, 1,777 player decisions and 155 owned snapshots; all
four canonical trajectory hashes match exactly. The repeated trials are paired
measurements of the same workload, not 256 independent statistical samples.

- Native: 16.366s and 15.726s; **3.91–4.07 games/s**, 60.67–63.14 boundaries/s.
- Reference: 16.818s and 16.397s; **3.81–3.90 games/s**, 59.04–60.56 boundaries/s.
- Aggregate wall-time ratio: **1.035×**. This is near parity and does not establish
  a substantial speed advantage or sufficient throughput for large training.
- Native whole-game p50 about 0.210–0.213s; p95 0.374–0.387s; p99 0.461–0.520s.
  Native step p50 about 6.97–7.16ms; p95 13.97–15.64ms. Full distributions by
  operation, both reference trials and sampled memory are in benchmark.json.
- One collector lane, storage width2, Windows build26200, 8 physical/16 logical
  CPU cores and 33,411,727,360 bytes RAM. Maximum sampled native-trial **parent**
  RSS was 286,552,064 bytes; this excludes the reference Node child and is not
  total system peak memory.

Timing includes guarded corpus resets, native/reference observation encoding and
legal enumeration, Python transfer, uniform selection, action mapping, full
games, reward delivery, transition packing, owned snapshots and canonical hashes.
Certificate/build/process startup, neural inference, optimization and league
work are excluded. The entire final validation command, including initialization,
differential checks and four benchmark trials, finished in 102.05s. This is
collector validation throughput, not PPO training throughput.

The initial 16-game measurement was slower than reference. Profiling showed an
unnecessary recursive deepcopy in benchmark hash normalization and duplicate
native actor rendering for size queries. The new adapter reuses the unchanged
ABI's output capacity, with exact-length growth/retry and no truncation. Tests
compare it against the original complete export and exercise the retry path.
Hash normalization now copies only the orchestration-ID-bearing dictionaries;
all policy data and canonical hashes remain identical. These fixes improve the
harness without attributing a changed workload to engine acceleration.

GPU is unused: this path performs CPU native mechanics and JSON/array transfer,
with no neural inference. A small complete-game pipeline pilot is feasible at
the measured rate, but its model/inference/update cost must be profiled before
estimating larger training. Next performance work should measure a typed/batched
actor transport and collector/inference batching; do not omit public knowledge
or relax comparisons for speed. Any later long run needs resource checks and an
announced start/finish estimate before launch. No long campaign was launched.

## Diversity and continuation

The ranked worklist covers all **1,248 remaining training teams**, selecting
**967 new-family representatives** before further variants. Costs remain relative
to the accepted two-team requirement union; placing an effect earlier in the
list never makes it supported. Source spread statuses are retained per source.
The first representative is semantic ID
`60eea6afaf6c1c3895d816f55334a9caf2b86d4a10d9ca7c7dda02c50eb4a3a8`:
Salamence/Gholdengo/Primarina/Rillaboom/Raichu/Incineroar, with 13 additional
conservative requirements including Salamence/Mega/Aerilate, Salamencite,
High Horsepower, Tailwind and callback obligations. The second representative
adds Staraptor/Mega/Contrary and associated effects. These are implementation
candidates, not admitted teams. Tailwind appears in 694 remaining worklists;
Close Combat in 683 and Rock Slide in 654. Callback counts are conservative
obligations, not independent mechanic counts or proofs of unsupported behavior.
No held-out teams were parsed for ranking.

Independent review should bind the exact candidate07 and final validation07,
check the new admission path and learner isolation, reproduce the paired
throughput without claiming a large speed gain, and verify preservation. If
accepted, issue a separate `independent-restricted-runtime-review-v1` envelope
with `accepted=true`, `training_admission_allowed=true`, exact capability,
source_digest, team_ids, opponent_pool_sha256, information_modes, operations,
chance_mode, report and validation bindings. The command below then issues a
fresh restricted admission; it does not activate or edit historical metadata.

```powershell
$py = 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe'
$cap = Get-Content -Raw tmp/selfplay-p3ap-start-01/capability.json | ConvertFrom-Json
# Only after the separate integration acceptance exists, supply its exact path/hash:
& $py scripts/admit_selfplay_runtime.py --capability $cap.path --sha256 $cap.sha256 --review <accepted-review-path> --review-sha256 <accepted-review-sha256> --out <fresh-workspace-tmp-admission-directory>
```

Then load `RestrictedAdmission` into `RestrictedTrainingPool(admission=...)` and
run a small complete-episode collection/from-scratch PPO/evaluation smoke pilot.
The current selector is uniform and has no actor/critic model or optimizer.
Keep the P4/P5 model/probability, bootstrap, finite-update, checkpoint/resume and
reference evaluation checks explicit. Do not reuse BC-initialized training while
calling it this experiment. Pipeline metrics and playing strength must remain
separate. Larger corpus admission requires exact new pool and interaction evidence.

## Exact artifacts and preservation

The final integrity audit exited0 and passed, but its recorded elapsed interval
was 31,813.34s (2026-10-20T06:12:21Z to15:02:34Z). Active CPU time was not
captured, and the cause of the interval is unverified; a scoped Windows sleep-
event query was unavailable under current permissions. Keep this record rather
than interpreting it as audit compute throughput. It occurred after the bounded
102.05s validation measurement and is excluded from that collector comparison.


- Capability: `tmp/selfplay-p3ap-capability-07/run-manifest.json`, SHA256
  `240ba9a834bf55bdd3e5d2f387d4bf797dccf993419e78b8487102fb72fea0e9`.
  189-source digest:
  `67d46d1a9e3656ec2e15699d789e54649bc20a02b9c5df2faa0262d327c9733b`.
- Validation: `tmp/selfplay-p3ap-validation-07/run-manifest.json`, with schedule,
  exact actors/rewards/continuation counters, benchmark hashes and operation rates.
- Diversity: `tmp/selfplay-p3ap-diversity-07/run-manifest.json`, ranking.json,
  accepted-requirements.json and additional-requirement-frequency.json.
- Exact Python arguments, logs, durable exits, timings, pytest XML and initial
  profile: `tmp/selfplay-p3ap-start-01/`. Final relevant commands are
  prepare-07, tests-07, validation-07 and diversity-07; all exited0.
- Final sealed release: `tmp/selfplay-p3ap-final-release-01/run-manifest.json`.

Early capability candidates and failures remain preserved: tests-01 caught the
PATH fingerprint mismatch; tests-02 caught reuse of the archival execution's
environment guard for evidence consumption; profile-01 had a harness import-path
error. Later targeted checks resolve these. Candidates01–06 are superseded and
must not be admitted. The first 16-game validation is retained as development
evidence, not pooled into P3AO's accepted statistics.

The original 175 frozen runtime sources, native build, corpus, active validation
basis, old rejection tests and original failed P3AL evidence remain unchanged.
Prior handoff/continuation contents are preserved beneath this milestone's
prefix. No helper/live behavior, regulator switch, monitor, public ladder,
deployment, emulator input, paid compute or external messaging was changed.
