# P3b prepared native rule kernels

2026-10-11. Milestone ready for user review. **This advances work package 2;
it does not complete a general battle backend or admit training teams.**
The unchanged two-team implementation cohort, P1b sets/seals/donors, P2 oracle,
P3a engine and helper/live behavior are preserved. No learning or live play ran.

## Executable implementation

`tools/selfplay_general/mechanics.rs` and the typed Python
`src/doubles/selfplay/mechanics.py` API implement:

- Action comparison by order, priority, speed, sub-order and effect-order;
  selection-sort grouping followed by a Fisher–Yates shuffle of entire ties.
  Prepared negative speeds support Champions' Trick Room ordering convention.
- Four occupied active-slot target resolution for 14 categories, explicit
  ally/foe selection, fainted-foe retargeting, fainted-ally failure, tracked
  targets, ordered eligible redirection results and adjacent spread flags.
- Independent staged attack/defense calculations, critical stage bypass,
  Darkest Lariat's defensive-stage bypass, Low Kick weight tiers, native type
  immunity/effectiveness, STAB, critical damage, 16 damage rolls, spread and
  burn modifiers. Q12 rounding, 32-bit intermediate truncation and final 16-bit
  truncation follow the pinned Champions implementation.
- Accuracy/evasion stages, prepared accuracy hooks including explicit zero,
  critical ratios, primary/self stage changes, secondary effect proposals and
  capped recoil/healing arithmetic. Half-point modifier rounding differs from
  recoil/healing rounding and is tested separately.
- Named chance v2 keyed by seed, turn, source, target, purpose and occurrence.
  It is a project default, not an author-disclosed RNG or a reproduction of
  the simulator's sequential random-number stream.

The export contains primitive metadata for the cohort's 27 selected moves,
including 22 damaging moves. Presence in this table does **not** implement a
move's complete behavior. Hooks are explicit prepared inputs: a future native
dispatcher must produce the correct modifiers, priority/speed changes, immunity
decisions and ordered eligible redirects. The current library does not execute
item, ability, terrain or Mega callbacks. Secondary status/flinch outputs are
proposals; they do not implement status immunity, durations or lifecycle.

There is no reference fallback in the runtime API and no battle `step` method.
Unsupported inputs reject without modifying the output buffer. The roster
initializer and admission gate remain unchanged and still reject training.

## Independent verification

`scripts/selfplay_mechanics_oracle.js` invokes the pinned simulator's actual
sorting, target resolution, accuracy, damage, boost, secondary, recoil and
healing methods. The schedule freezes inputs before outcomes. It deliberately
mutates trusted fixture stats/types/HP and prepares hooks to isolate rules;
these fixtures are neither legal full games nor decision boundaries.

The final run checks **50,228 distinct rule fixtures with zero discrepancies**:
130 ordering, 5,288 targeting, 21,921 damage, 14,299 accuracy, 120 critical,
8,262 effect and 208 HP fixtures. Coverage includes every two/three/four-way tie
permutation, both sides and active positions, every alive mask with a living
source, all 16 damage rolls, stage extremes, ordinary type pairs, every Low Kick
weight threshold, rounding/overflow edges and tracked fainted targets.
Actual Follow Me/Lightning Rod, No Guard, Life Orb, Miracle Seed, sunlight and
Levitate reference callbacks also witness the prepared interface. This does
not certify native implementations of those callbacks.

Nineteen stochastic gates each use 100,000 samples: damage rolls, two/three/
four-way ties, retargeting, critical ratios, four accuracies, four secondary
rates, accuracy–critical joint outcomes and two-target damage-roll joint
outcomes. Maximum bin deviation is **3.4664 sigma**, below the prospective
six-sigma threshold. Another 2,048 vectors match an independent Python
implementation of the chance protocol. Full-game chance consumption is pending.

Development found targeting discrepancies: field/side enumeration includes
fainted foe objects, initial target selection can consume a draw before spread
expansion, and tracked fainted allies must not become a living foe. These are
fixed. The release includes three minimized witnesses showing the frozen old
native build fails and the fixed build matches the final oracle. Earlier failed
development outputs remain saved; they lack sealed oracle-source copies and are
not presented as independently replayable historical oracle releases.

Final verification: **180 self-play + 83 adjacent pytest tests, zero skips;
five new + three roster + two P3a Rust tests**. P3a rerun: **64 full games /
1,906 boundaries, zero mismatches, domain exits or unfinished prefixes**.
Current P2 replay: **240 transitions / 16 final states**. Those complete games
belong to the original restricted P3a domain, not this new prepared kernel.

## Measured throughput and strength

Three serial repetitions of the same 50,228-rule schedule take 0.5561031,
0.5644866 and 0.5632428 seconds. Median: **89,176.46 prepared-rule evaluations/s**.
All three output-sequence hashes agree:
`8bbc1db194dac6030792dc31dfdf84d8060987264c7f95a933546eb08acb9fb6`.

Timing includes Python validation/encoding, native FFI, decoding, exact comparison
and result accumulation. It excludes file serialization and contains no games,
actor observations, policy inference, resets or cloning. The 1.820768-second
Node oracle process includes a different scope; no speed ratio is claimed.
Host details from the previous hardware capture are preserved and explicitly
identified as historical. These figures do not replace P3a's matched complete-
game benchmark or measure real-team throughput.

**Strength is unmeasured. Zero real training teams/bases/families are admitted;
zero training steps ran. No playing-strength or performance replication claim.**

## Immutable bindings and exact commands

- Build: `tmp/selfplay-p3b-mechanics-build-05/build-manifest.json`, envelope
  `3303557d49aaf47beb313fad0da23e19d236ab0dbc7c099a5545a05aa42d263e`.
- Rules: `tmp/selfplay-p3b-mechanics-check-05/run-manifest.json`, envelope
  `2d5fac7d0af7e71f853625f780710cd9c07ef98a3d9e8958e0cb35c7dbd99f14`.
- Release/preservation: `tmp/selfplay-p3b-mechanics-release-01/run-manifest.json`.
  Its `invocations.json` records all executed commands, test environment and
  replay results. Build commands/compiler/linker hashes are also frozen.
- Starting inventory and prior active documents:
  `tmp/selfplay-p3b-mechanics-start-01/`. P3a rerun:
  `tmp/selfplay-p3b-mechanics-regression-01/permutations.json`.
- Current oracle remains P2 run 08, envelope
  `79e409be012eba17cecfa74320f1179387754d5a4a54fbef86907a2159e429fd`.
  Corpus SHA remains
  `cd138dbbe33aa82ef126ee980040a38cb587cd40b84a09007f0d354957676dc8`.

Executed using the PokemonChampBot Python environment:

```powershell
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u scripts/build_selfplay_mechanics.py --out tmp/selfplay-p3b-mechanics-build-05
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u scripts/check_selfplay_mechanics.py --build tmp/selfplay-p3b-mechanics-build-05/build-manifest.json --out tmp/selfplay-p3b-mechanics-check-05
$env:SELFPLAY_FAST_BUILD='tmp/selfplay-p3-build-12/build-manifest.json'
$env:SELFPLAY_GENERAL_BUILD='tmp/selfplay-p3b-build-07/build-manifest.json'
$env:SELFPLAY_MECHANICS_BUILD='tmp/selfplay-p3b-mechanics-build-05/build-manifest.json'
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u -m pytest tests/selfplay -q -p no:cacheprovider --basetemp tmp/selfplay-p3b-mechanics-start-01/pytest-selfplay-01 --junitxml tmp/selfplay-p3b-mechanics-start-01/selfplay-tests-01.xml
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u scripts/audit_selfplay_mechanics.py --out tmp/selfplay-p3b-mechanics-release-01
```

These output directories are immutable; reruns must use fresh directories.
`config/regulation.py` remains the only regulation switch. No disclosed author
detail was inferred from these project fixture choices or measurements.

## Continuation after milestone review

Work package 2 is **not integrated into battle transitions**. Next implement the
native event/turn dispatcher that consumes these kernels, while continuing the
review plan's lifecycle/field/items/abilities package. Build a canonical pending
queue and future-relevant counters; implement priority/speed/redirect and damage
hooks, PP consumption and hit/effect order. Begin combined Grassy Glide/terrain,
Fake Out, recoil/Rock Head, Sash, Life Orb, Leftovers, Competitive/Intimidate,
Good as Gold and No Guard witnesses. Keep actor projection and public event
journals independent of trusted state; compare all future state at real request
boundaries. Prepared numerical equality cannot replace those checks.

Then finish selected Mega activation/order/forms, real Parting Shot interruption
and Struggle without editing original sets or censoring legal choices. Admission
still requires unchanged-cohort mirrors/cross-pairs, CTS/OTS, permutations,
100k checked boundaries / 1k full games, zero unexplained discrepancies/exits,
interaction and stochastic evidence, and matched complete-game benchmarks.
Expand families only after that certificate; the two implementation families
are insufficient training diversity. No P4, training, paid compute, public
ladder, deployment or emulator input is authorized. Preserve the helper pause.
