# P3c native lifecycle milestone

2026-10-11. Implements the next lifecycle package from `P3B_REVIEW.md` and
`P3_TRAINING_ADMISSION_PLAN.md`. **P3 and training admission remain incomplete.**
The new native path finishes post-preview diagnostic games with the two
unchanged selected teams; it does not yet supply the complete public actor,
journal or canonical future-state certificate required for admission.

## Executable change

`tools/selfplay_general/battle_loop.rs` owns the pending action queue, switch
requests, replacement/pivot phases, chance counters, terminal outcome and reward
delivery. Its snapshots clone this state and numeric history together. A step
validates all four submissions before committing, and rolls back the entire
submission on error. Pending actions retain their Pokémon identity across
switches rather than following whichever Pokémon later occupies that slot.

`battle_core.rs` is a separate fork of the sealed diagnostic move executor,
compiled with frozen roster/prepared kernels. The old dispatcher, P3a, P2 and
admission implementation remain byte-for-byte unchanged. There is no reference
fallback in native execution.

Implemented lifecycle behavior includes:

- Ordinary switching, brought-roster swaps, entry/exit cleanup, faint
  replacements, short-handed replacement pairs, and continuation after a
  replacement at the end of a turn.
- Dynamic queue sorting, tied priorities/speeds and ties created after an
  earlier action. Native sorting follows the pinned selection sort and forward
  Fisher–Yates algorithm. Snapshots preserve pending targets and queue order.
- The selected Raichu-Mega-Y and Garchomp-Mega-Z stats/types/abilities and
  once-per-side Mega use. Pinned Dex export binds forms and abilities; No Guard
  and Levitate have combined legal-game witnesses.
- Parting Shot target drops, Good as Gold blocking, Competitive callbacks,
  pivot requests and queue resumption. Boost proposals are capped before
  `AfterEachBoost` callbacks, including the initially capped Special Attack
  edge. A successful drop can cause a pivot even when Competitive restores the
  final stage to its previous value.
- Exhausted/disabled move menus, Struggle, typeless damage and direct quarter-HP
  recoil, including Rock Head and Protect interactions. Struggle has no PP
  deduction and the pinned request suppresses Mega while locked into it.
- Faint cleanup and the pinned last-faint winner rule when both sides lose
  their last Pokémon in the same action; terminal rewards are delivered once
  and included in snapshots.

`src/doubles/selfplay/battle.py` provides strict ctypes bindings, trusted reset,
step/patch/snapshot/history access, and diagnostic semantic joint menus. Only
the two exact original teams, their mirrors and roster permutations are
accepted; fields, moves and held items cannot be substituted. `reset_training`
always rejects. Menus use own-side reserves/PP/Mega state and geometric targets.
They are not advertised as a full actor observation API.

All format resolution still comes from `config/regulation.py`. The original
two semantic team IDs, their sets, source assumptions, corpus hash, family split
seals and training-only spread donors remain unchanged.

## Chance coupling and comparison limits

The new **partitioned-chance-v3** protocol is a project diagnostic default,
not a disclosed mikumiku37 setting. It uses the existing named-chance hash with
sequential ordinals within each turn: channel 7 for gameplay draws, 8 for queue
ties and 9 for residual handler ties. Reference-only inert event sorting uses
channel 10. The oracle wraps the pinned random source/sorting calls without
replacing move, damage, switching or request mechanics.

Channel 10 is isolated from gameplay and is **not reproduced or compared as
complete native event state**. The selected callbacks' tied event order still
needs public journal comparison. Thus the protocol is not a complete semantic
chance or canonical-state certificate. Existing 100k-sample prepared ordering
and status gates remain historical evidence; this milestone does not rerun or
extend those distribution certificates to the whole lifecycle. The new Rust
sort test reaches all 24 four-way permutations over 1,000 seeds, which is an
implementation check rather than a distribution gate.

The native start receives an explicit ordered bring-four choice. The reference
validates the original six-member sets and executes its actual legal preview;
there is **no diagnostic entry replay** in this new oracle. Coupled draws begin
at the post-preview boundary. There is no native preview actor/request, and
initial tied entry-event journal order is not certified.

Compared trusted state includes all brought Pokémon's HP, stats/types, base and
current species/ability, item, PP, stages/status/countdown, Protect/stall/flinch,
active counters, last move, Mega flags, brought/active ordering, terrain,
pending actions/targets/speeds/priorities, request flags, outcome and the three
native draw counters. The two omitted original source sets remain in native
storage but are pruned by Showdown and are excluded from this comparison.
This is a declared projection, **not all future-relevant simulator state**.

## Evidence

Final build: `tmp/selfplay-p3c-build-12/build-manifest.json`.
Envelope `fb70d9b60789247e2a7311f972ceaa07dc5364371e6e4054a55a62fa5e23cf63`;
file SHA `93ec264b08a62296e0c84f5c989ea345c05a2a42ad1bd3b5d8c41330831d9c48`.

- **256 unrestricted post-preview games / 3,575 boundaries** in
  `tmp/selfplay-p3c-check-13/run-manifest.json`. Both cross-team orientations and
  both mirrors, each in CTS/OTS; original roster permutations and ordered
  bring-four choices are fixed before outcomes. The policy samples complete
  reference joint menus without deleting moves, switches or Mega choices.
  All 256 games finish within the prospectively fixed 200-boundary cap.
  Zero mismatches, corrections or native exits. 7,662 side-menu comparisons,
  894 boundary witnesses with queue tie draws, 84 pivot requests and 798
  replacement requests. Counts of turn-scoped tie draws can recur across
  interruption boundaries and are not unique tie-event counts.
- **50 curated post-preview games / 688 boundaries** in
  `tmp/selfplay-p3c-curated-13/run-manifest.json`, zero discrepancies/exits.
  Five prospective cases each have ten seeds: PP exhaustion/Struggle,
  Parting Shot/Competitive at both cap edges, Parting Shot/Good as Gold,
  Mega/Levitate and Mega/No Guard. HP/stage/PP patches are explicitly diagnostic
  inputs, never substituted source sets. The first choices are scripted legal
  joint actions, followed by the same unrestricted menu policy.
- Every boundary also executes from a detached snapshot in a second native
  environment and compares the entire native state, followed by rewards and
  duplicate-reward checks. All 27 original selected moves have PP-use witnesses
  in unrestricted games. This is not exhaustive mechanic/interaction coverage.
- **265 self-play + 83 adjacent pytest cases pass**, zero skips. The 33 new
  tests include 19 fresh independent reference games, same-action double
  knockouts, blocked Struggle, capped Competitive, a Static-induced speed tie,
  owned history/snapshots, strict integers, atomic invalid actions, failed
  output buffers and unchanged-set admission rejection. The adjacent suite
  uses the established offline outside-sandbox route.
- Rust verification executes 11 lifecycle/roster/prepared tests, the unchanged
  ten dispatcher/roster/prepared tests, and two unchanged P3a tests:
  **23 executions covering 15 distinct tests**; eight foundation cases repeat.
- P3a regression: **64 games / 1,906 boundaries**, zero mismatches/exits/prefixes.
  P2 release 08 replay: **240 transitions / 16 final states**, unchanged.

Main campaign envelope:
`0e628b54c7b53039a4871b98f0d314e23a699535f224c14a15eb56fa8a8a8582`.
Curated envelope:
`b6807a82714b3ab8374326735aab0a84115b644e1b87a2468481545803ba6978`.
Sequence hashes are recorded in the manifests and repeated in the benchmark.

Earlier development outputs are retained. They exposed queue refresh/residual
metadata, slot-zero queue cancellation, per-stat Competitive/cap ordering,
fainted status/speed handling, stored target locations and same-action winner
mistakes in the new implementation. A later integrity check also caught
numeric JSON counter keys making the old run envelopes unverifiable. Producer
keys are now strings; fresh runs 13 verify successfully. Development runs,
including invalid envelopes, are not release certificates and were not edited.

## Throughput and strength

`tmp/selfplay-p3c-benchmark-01/run-manifest.json` measures three serial repetitions
of the 256-game schedule. Times: **8.6347234, 8.7640632, 8.8433794 seconds**.
Median: **29.2102 complete diagnostic games/s; 407.9158 boundaries/s**.
All three state/history sequences equal the campaign sequence.

Included: reset, original-set encoding, Python trusted-state encoding, semantic
menus before/after boundaries, **two native executions per boundary**, detached
snapshot/restore/free, exact diagnostic comparison, reward checks and terminal
history hashing. Excluded: compilation/DLL load, reference generation, file I/O,
full public actor/journal encoding and policy inference. This is a verification
workload, not a pure Rust engine maximum or learner collection benchmark. There
is no matched general-actor speedup ratio or comparison with the author's
reported counters.

Execution uses the required Python 3.11.15 conda environment on Windows, 16
logical CPUs, sequential CPU calls and no affinity pinning or GPU inference.
Fresh CIM hardware queries were unavailable in the sandbox; the separately
labeled historical host profile is preserved, not presented as a fresh probe.

**Playing strength is unmeasured.** No policy training, evaluation tournament,
ladder play or deployment occurred. Neither this milestone nor the existing
search foundation is a performance replication.

## Seal, reproduction and continuation

Release: `tmp/selfplay-p3c-release-01/run-manifest.json`. The audit checks all
artifacts of nine prior releases, both simulator inventories, all 18 current
P2 runtime bindings and every starting nonignored source byte. It permits only
the two handoff/continuation updates and eleven new milestone files. The
starting tree has 2,799 files: **2,797 unrelated files remain byte-identical**.
Prior handoff documents are preserved as frozen copies. The release includes
exact invocation arrays, test XML, source/build/run evidence and host metadata.

Run from `C:\Projects\Fun\PokemonChampBot` with the required interpreter.
Output directories must be fresh; choose new suffixes when reproducing an
already existing run, and bind subsequent commands to those new paths.

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/build_selfplay_battle.py --out tmp/selfplay-p3c-build-12
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/check_selfplay_battle.py --out tmp/selfplay-p3c-check-13 --build tmp/selfplay-p3c-build-12/build-manifest.json --games 256
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/check_selfplay_battle.py --out tmp/selfplay-p3c-curated-13 --build tmp/selfplay-p3c-build-12/build-manifest.json --games 50 --curated
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/benchmark_selfplay_battle.py --run tmp/selfplay-p3c-check-13/run-manifest.json --out tmp/selfplay-p3c-benchmark-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/audit_selfplay_battle.py --out tmp/selfplay-p3c-release-01
```

**Admission remains 0 of 1,250 training teams and 0 of 969 families.** These
4,263 projected boundaries and 306 diagnostic games count as **zero admission
boundaries/games**. The full actor and canonical comparison gate is incomplete.
No capability certificate or admission flags changed.

Check back with the user for the requested milestone review. Next implement
native preview and the detached CTS/OTS public actor/journal, including identity
history and full independent `general-doubles-v2` adapter comparison. Replace
the projected-state limit with a documented complete future-state and semantic
chance contract, including tied entry/Update/residual public event order and
interrupted snapshots. Then run mechanic-specific/stochastic witnesses and the
unchanged **100k checked boundaries / 1k complete admission games** gate, issue
a versioned exact-team/opponent-pool capability certificate only if it passes,
and measure matched complete actor-game throughput before expanding families.
Keep the original cohort and corpus seals intact during this work.

No P4, training run, paid compute, public ladder, live deployment or emulator
input is authorized by this checkpoint. Preserve the helper clean-build pause.
