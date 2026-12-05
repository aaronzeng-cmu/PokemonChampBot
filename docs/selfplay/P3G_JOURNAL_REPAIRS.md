# P3g journal repairs and callback ordering

2026-10-12. The four findings in `P3CF_REVIEW.md` are repaired in a new private
native fork of sealed P3f. The unchanged review schedule and a prospectively
fixed fresh schedule now pass complete ordered journal comparison. Training
admission stays at **zero teams, zero families, zero admission games/boundaries**.
This is the requested milestone checkpoint before persistent public knowledge.

## Implementation and scope

- Spread move events retain `[spread] `, including its trailing space, when
  every target is blocked or missed. No-live-target handling remains distinct.
- Boost proposals emit the pinned primary zero-change events at either cap.
  Secondary, self-move, Intimidate and Competitive paths retain their different
  zero-event rules. Numeric mutation and success remain separate from messages.
- Self-defrost emits `[from] move: Flare Blitz` or `[from] move: Scald` before
  the move event, after applicable action checks. Flinch prevents self-defrost.
  Natural and incoming thaw retain `[msg]`; Scald uses the later secondary
  callback phase. A knocked-out target cannot be cured or produce thaw evidence.
- The fresh schedule exposed two more defects: a miss could precede a later
  target's Protect callback, and stable sorting could attribute tied Rillaboom
  entry terrain to the wrong entrant. TryHit/immunity/accuracy now run in
  phases over all targets. Later entry uses the pinned all-active selection
  sort and forward tie shuffle before selecting the entrants' callback order.
- Native callback consumption now tracks the existing diagnostic channel 10:
  BeforeTurn/Update, successful hit-loop callbacks (including Protect), terrain
  changes and equal-speed No Guard Accuracy handlers. Cached speeds follow
  Mega/faint/switch cleanup. Failed full-cap boosts and failed healing skip
  hit-loop Update callbacks; consecutive replacements skip the intermediate
  Update as the pinned dispatcher does. Snapshots own these counters/caches.

`scripts/build_selfplay_journal_repairs.py` verifies and copies P3f into a fresh
output, records exact bounded source transformations, and includes
`journal_repairs.rs` / `journal_order.rs`. The existing native journal wrapper,
P2 runtime, oracle, older backends, helpers and live code are unchanged. No
Python export filtering repairs the journal. The only new FFI export exposes a
trusted diagnostic callback counter; it does not expose an actor observation.

All schedules, named random channels, the selected two-team cohort, benchmark
settings and offline limits are **project defaults**. These repairs add no
author disclosure. The pinned simulator supplies the callback semantics;
`docs/SELF_PLAY_REPLICATION.md` remains the source dossier for disclosed author
details. Regulation continues through `config/regulation.py`. This work makes
no playing-strength or performance-replication claim.

## Evidence gates

- Original prospective regression: 64 complete games / 911 boundaries, plus
  the original entry-only cases (512 entry actor perspectives).
- Unchanged independent review schedule: 256 complete unpatched games /
  3,552 boundaries; all ten previously failing games now pass their journals.
- Fresh held-out schedule: 256 complete unpatched games / 3,720 boundaries.
  RNG seed 2026101301 fixed its gameplay seeds, independently varied four-word
  constructor seeds, roster/bring permutations and CTS/OTS pairings **before
  outcomes or source edits**. Its three initial failures were preserved and
  became legal regressions; this schedule is now a regression, not a new unseen
  validation set after the repairs it prompted.
- Original curated schedule: 50 complete diagnostic games / 688 boundaries.
  Thirty are unpatched (401 boundaries); twenty trusted patched games reject
  public journals, including 1,188 expected clone/export rejections.
- Total campaign executions: **626 complete diagnostic games / 8,871 projected
  boundaries**, zero errors. Full journals pass for **606 unpatched complete
  executions / 8,584 boundaries**, with 18,764 journal perspectives including
  entry-only cases. Own/menu/request/terminal components pass 19,378 side
  comparisons; 1,596 entry and 1,636 preview actor perspectives pass. Snapshot
  replay passes all 8,871 boundaries. Later full actors/views reject in 35,484
  checks. These are executions on reused regression schedules and one fresh
  schedule, not 626 independent new games.
- Separate callback checks match channel-10 boundary consumption totals and
  cloned counters at all **8,871 boundaries**, under the **unchanged** reference
  coupling. This does not compare every within-boundary random callback or
  certify complete canonical future state / stochastic distributions.
- Seven legal unpatched regression prefixes compare 52 boundaries / 104
  journal perspectives, including both snapshots. They cover the four review
  findings and all three initially failing fresh cases; they are not counted
  as complete admission games. Pytest also checks their callback counts.
- **441 Python tests pass**: 358 self-play and 83 adjacent, zero skips.
  **45 Rust test executions / 37 distinct tests** pass: 33 in the new build,
  ten unchanged dispatcher tests and two unchanged P3a tests (eight repeats).
  Fresh P3a regression remains 64 games / 1,906 boundaries with no mismatch or
  domain exit. The release audit replays P2: 240 transitions / 16 final states.

All final campaigns compare requests, projected state, terminal rewards,
complete event fields and order, with independently generated pinned JS
reference games. The frozen reference scripts and Python/JS actor adapters
retain their original hashes. The cohort contains the same two selected
source teams; no source set was substituted to pass a gate.

## Throughput and strength

The final sequential CPU benchmark runs after this turn's other validation
processes finish. It uses 64 complete diagnostic games / 911 boundaries per
repetition, one warmup and three measured repetitions: **3.4785793, 3.3111809, 3.2884718 seconds**.
The median is **19.3285 diagnostic games/s**
and **275.1284 boundaries/s**. All three repetitions
have sequence hash `aea108c65eddf9f7a8226f5a41291b426d1ebd4f86afecd6c8bed0c36d49b68f`.

Included: original set encoding, constructor RNG, native preview/entry,
both entry DTOs/actors, native transitions, trusted projection, both side
components, both complete journal prefixes, JSON/NumPy transfer, reference
equality, rewards and hashing. Excluded: build/load, reference generation,
file I/O, snapshots, later full knowledge/actors and policy inference. This
machine has 16 logical CPUs; the runner is sequential without affinity/GPU.
Other machine activity is uncontrolled. Earlier benchmark-01 overlapped
validation and is retained as development evidence; benchmark-02 is final.
No matched end-to-end actor throughput or author-level speedup is established.
**Strength is unmeasured: no training or strength match was run.**

## Exact final artifacts and commands

- `tmp/selfplay-p3g-repairs-build-final-04/build-manifest.json`
  - Envelope: `ea2b0e7dabe6c62e3cb406117b4ce14572c7fdf5ea6557db4a678db4068987d0`
  - File SHA-256: `1ea810e53cb52f1b459982071bf2522245687ee8b95b96437a4493413eb8d003`

- `tmp/selfplay-p3g-original-final-02/run-manifest.json`
  - Envelope: `9e7357f044d5f1192ca0c31c496a3d6de679efd52721a4c86bdfbed73d7533a5`
  - File SHA-256: `f93f5383826fc7e8b8bcf62a92817674a8502d481de880fa767385d32599b234`

- `tmp/selfplay-p3g-review-final-02/run-manifest.json`
  - Envelope: `e6e083e7d791915c36703e7fd94026d0427f7637c622a3cdcdd3fa0897f4304d`
  - File SHA-256: `28b0a67e7f8ac0fe49a2e27e601bbe23a58302cb33e877e474650175dc047184`

- `tmp/selfplay-p3g-heldout-final-02/run-manifest.json`
  - Envelope: `0995a8ed09623b57cb737948096b5800cdc2315eb4953c3dc88c0e0a694821b8`
  - File SHA-256: `14180b2e82317495a1553a102a330e0cd1b69640710882d575f9f37a72022d60`

- `tmp/selfplay-p3g-curated-final-02/run-manifest.json`
  - Envelope: `85d25658e48dedf2ac9e28cd5222dc4ec1ae5459a66a71fa207a245be7c0f035`
  - File SHA-256: `1df290a4c9b065dd1fe869a12fbeba452c6fc20b5b58f6c06aec54403cac5a3c`

- `tmp/selfplay-p3g-prefixes-final-02/run-manifest.json`
  - Envelope: `8b20ef772e5bdcf7cded80893fd55cceb72e9cd8db9a516fb82094e86ba9f421`
  - File SHA-256: `fb8cddd3d8a1e4f2d54499352322742764931978344535b3cb7a6a5b7e549ba6`

- `tmp/selfplay-p3g-benchmark-02/run-manifest.json`
  - Envelope: `dc0194cf7e6ec65de8b361b0720fc37c3eb4d61fa43bf7693e8181e8e6aaeebf`
  - File SHA-256: `e7b50a0536d81796adcae4d7f37ef3c1a0d234028d56be58235742373836e872`

Callback manifests: `tmp/selfplay-p3g-callbacks-{original,review,heldout,curated}-02/run-manifest.json`.
Release: `tmp/selfplay-p3g-release-01/run-manifest.json`, produced by
`scripts/audit_selfplay_journal_repairs.py`. It freezes the sources, artifact
hashes, schedules, original command outcomes, test XML, preservation audit,
regression results and these manifests. `start/final-invocations.json` records
the exact final argv, working directory, interpreter and self-play build
environment. Every final build/campaign/callback/prefix/benchmark command is
also recorded in `tmp/selfplay-p3g-start-01/` or its respective manifest.

From the repository root, using the PokemonChampBot interpreter:

```powershell
$py = 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe'
& $py -u scripts/build_selfplay_journal_repairs.py --out tmp/selfplay-p3g-repairs-build-final-04
& $py -u scripts/check_selfplay_journal_repairs.py --out tmp/selfplay-p3g-prefixes-final-02 --build tmp/selfplay-p3g-repairs-build-final-04/build-manifest.json
& $py -u scripts/check_selfplay_journal.py --out tmp/selfplay-p3g-heldout-final-02 --build tmp/selfplay-p3g-repairs-build-final-04/build-manifest.json --schedule tmp/selfplay-p3g-start-01/heldout-schedule.json
& $py -u scripts/check_selfplay_journal_callbacks.py --campaign tmp/selfplay-p3g-heldout-final-02/run-manifest.json --out tmp/selfplay-p3g-callbacks-heldout-02
& $py -u scripts/audit_selfplay_journal_repairs.py --out tmp/selfplay-p3g-release-01
```

These are the exact completed commands; outputs deliberately reject reuse.
For a new rerun choose fresh output directories and bind all downstream paths
explicitly. Do not overwrite frozen artifacts. The final invocations file
contains the original/review/curated schedules, benchmark, full pytest
environment, adjacent offline route and P3a commands as well.

## Preservation, development record and continuation

The release verifies all **2,838 unrelated starting source files** byte for
byte (2,840 starting files; only the two continuation documents are prefixed),
nine added files, 13 earlier release envelopes, both complete engine
inventories (1,322 and 1,741 files), and all 18 P2 runtime bindings. Prior
handoff/continuation text remains intact below the new checkpoint. Source
teams, corpus split seals, training-only donors, admission flags, regulation,
older extensions and helper/live behavior retain their starting bytes.

Development artifacts remain separate: final-01 had a wrong unit-fixture move
slot and was not released; final-02 supplied the four initial repairs;
final-03 passed whole journals but the new legal cap counter test found excess
Update draws. Final-04 and final-02 campaign directories listed above are
authoritative. Earlier source forks, failed review prefixes, pytest XML and
contended benchmark remain available for audit. No earlier release was edited.

This milestone is ready for the user's requested review/check-in. Next:

1. Derive persistent player knowledge from native relative public events and
   compare **complete** P2 DTOs plus independent Python and JS actor encodings
   at every CTS/OTS boundary, including pivots/replacements, terminal states,
   snapshots, invalid actions and hidden-information probes. Keep later full
   exports rejected until that work passes.
2. Finish canonical future-state/pending-queue and full chance contracts,
   including within-boundary entry/inert callback ordering and rare/distribution
   coverage. Current projected-state and boundary-counter equality are subsets.
3. Then run the unchanged 100k-boundary / 1k-complete-game admission gates and
   issue an exact-team/opponent-pool certificate before increasing admitted
   training-family diversity. No P4/training step is authorized by these results.

Keep training admission zero. Preserve the helper clean-build pause. No paid
compute budget, public ladder play, live deployment or emulator input was
inferred or started.
