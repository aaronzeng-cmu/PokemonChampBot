# P3v real-mechanic chance diagnostics and driver argument

Completed 2026-10-15, following the P3S–P3U review. **P3 remains incomplete;
training admission is zero and playing strength is unmeasured.** This package
adds executable real-mechanic observations, a prospective 40-test distribution
family and a source-bound PRNG/driver argument. It changes no native mechanics,
team, helper/live behavior, regulation switch or admission flag. The existing
search/simulator foundation is not a performance replication.

## What is implemented

`selfplay_stochastic_oracle.js` derives the sealed Gen5 oracle through four
exact, checked substitutions. It retains every existing comparison and guard.
`selfplay_stochastic_state.js` wraps the original PRNG randomChance, sample and
shuffle consumers, delegates to their original implementations and records their
actual returns, candidates/permutations and mechanic context. Original
PRNG.random, Gen5.next/nextFrame/multiplyAdd and simulator mechanics execute
unchanged. There are no forced words, state patches, substituted moves or sets.
The observer captures the target slot at the actual draw so replacements do not
redirect the retained single-target hit packet.

Observations join one-to-one to the independently compared original semantic
trace and complete continuous word history. Missing observations, repeated
prefixes, changed semantic labels, false sample returns, wrong two-element
shuffle applications and disagreement with applied single-target crit flags
reject. These fields remain trusted diagnostics; full own-perspective actors
still compare independently and do not receive them.

`check_selfplay_stochastic_mechanics.py` is a small exact adapter of the existing
full checker. Existing states, requests, raw logs/sentLogPos, journals, callback,
queue, future/retained exports, native/JS/Python actors, rewards and full native
Debug snapshots before/after every boundary remain checked. Every boundary also
executes the same continuation from an owned restored native snapshot.

All numeric/runtime choices in this package are project diagnostic defaults.
The public source dossier does not disclose this observer, its seed, sampling
design, thresholds or driver proof. This does not attribute private implementation
details to mikumiku37.

## Prospective stochastic design and results

Before P3v outcomes, `config/selfplay/mechanics_statistics.json` and all 1,024
cases were frozen using project RNG 2026101507. Schedule SHA-256:
`edc253d9f2097fc2d6fee986491d7d3138b38f14bd4e81a9a18db21fce7b3c83`. Independent explicit four-word uint16
constructor seeds and uint32 legal-menu choice seeds cover all four exact team
pairings, CTS/OTS, roster permutations and ordered bring-four choices. Four
256-game strata use uniform menus or prefer legal Ice Beam/Scald/Zap Cannon,
Protect, or Focus Blast/Head Smash/Draco Meteor actions. Selection always uses
the current complete legal joint menu. All cases have the same prospective
200-boundary cap and no patches. No outcomes or failures selected replacement
seeds, teams, cells or passed subsets.

The fixed family is 19 Bernoulli opportunity cells, 16 damage-roll bins and five
combined Focus Blast branches. It covers two-way queue/residual/dispatcher
ordering and targeting; accuracy 50/70/80/90/95; crit 1/24; paralysis 1/8; thaw
1/4; consecutive Protect 1/3 and 1/9; Static 3/10; secondary eligibility
10/20/30/100; and all sixteen original damage factors. The first eligible
opportunity per cell per seeded game is the sample. Multiple opportunities and
repeated trace prefixes do not inflate sample denominators.

Focus Blast's first eligible single-target 70-accuracy attack contributes to one
of miss, hit/crit/low-roll, hit/crit/high-roll, hit/normal/low-roll or
hit/normal/high-roll. Misses remain in the denominator; a hit missing its real
critical/damage draws rejects. Joint expectations use the fixed conditional
branches and exact integer-mapping probabilities.
Low/high refer to original roll indices 0–7/8–15; they do not label lower/higher
HP damage (the source damage factor is 100 minus that index).

All **1,024 complete games / 15,837 boundaries** passed with
**zero mismatches or unexplained exits**. All 15,837 restored
continuations passed. **175,787 unique post-entry mechanic
observations** match the native-checked source words one-to-one. The four
per-stratum boundary counts are 3424, 2975, 6330, 3108
(uniform, ice, protect, focus). All fourteen earlier semantic roles remain
compared. These diagnostics are not admission games.

**40 planned tests; 0 distribution
rejections.** The fixed two-sided exact-binomial rejection threshold is
0.01/40 = 0.00025. Simultaneous 95% Clopper–Pearson intervals use individual
confidence 1-0.05/40. The 32-bit integer mapping is accounted for exactly rather
than rounding probabilities to fractions such as 1/24. Eligible-game denominators
range from **47 to 1024**; the combined attack denominator is **223**.
Coverage below the predeclared minimum of 32 games: **none**.
Opportunity-family gate passed: **True**.
Per-cell counts, exact rational probabilities, p-values and simultaneous intervals
are in `tmp/selfplay-p3v-statistics-01/statistics.json`; first selections and all
opportunity counts are in `samples.json`.

These tests use an ideal independent uniform-word null. Independent project seed
samples are empirical diagnostics for a deterministic LCG, not a proof that
adaptively selected stream words are IID. The minimum denominator is a coverage
floor, not a power/precision guarantee. Rare combined-branch intervals can be
wide even when no test rejects. Damage bins concern conditional damage factors,
not unconditional HP loss. Secondary-roll eligibility is distinct from actual
status/boost application, which can be suppressed by immunity, caps or knockouts.
This finite family does not close all applied-effect interactions, Protect
counters, ordering arities or constructor/entry conditional distributions.
Those qualifications block a full stochastic gate
and remain explicit work for the next package.

## PRNG/driver future-state argument

`config/selfplay/chance_reachability.json` supplies seven connected arguments:
explicit constructor/entry and absent-team generator branches; runtime consumers;
retained cursor/starting seed; ordinary and interrupted continuations; reachable
source snapshot/error paths; excluded mutators/alternate drivers; and remaining
starting-seed readers. The validator binds the exact engine and all selected
callback bodies, inventories **103 locations** across ten core/tool files and
checks the **five selected RNG-consuming callbacks**. Unknown selected mutators,
new readers, extra row keys, invalid seeds, patches and alternate policies reject
the argument-bundle validator. The frozen 1,024 rows pass its closed-domain checks.

In particular, ReferenceBattle.step snapshots unconditionally: Battle.toJSON ->
State.serializeBattle -> PRNG.getSeed -> Gen5.getSeed is a reachable read-only
path. Reference restore/deserialization can occur on an exceptional/corrected
step; this driver aborts such a run, and changed battle/PRNG owners cannot pass
the installed guards. Successful source restore/resumption is excluded here;
owned native snapshots and their continuations remain supported. BattleStream
reseed/eval, arbitrary PRNG setters, restart, random-team/player tools, omitted
seeds and Sodium are outside this exact direct driver. They are not silently
declared globally unreachable simulator APIs.

The bundle makes a retained-equivalence argument for `prng` and `prngSeed`, not
an omission based on passing trajectories. It is a concrete source argument for
independent review; its structural validator does not prove its own semantic
claims. The historical native build's two unresolved-key decisions are
**preserved**, and no complete-contract or admission flag is changed. Before
certification, review this argument and enforce the closed row/operation contract
at the final admission entry point. The older legacy chance mode remains an
unchanged diagnostic path; it is not certified as an original sampling law.

## Validation, preservation and measured throughput

The final Python run passes **1,133 self-play tests**, including **35 new tests**;
the adjacent suite passes **83**, for **1,216 Python tests**. All **95 Rust test
executions / 87 distinct tests** pass using the unchanged sealed binaries
(83 Gen5, ten dispatcher, two original fast; eight overlap). Fresh P2 replay
checks **240 transitions / 16 final states**. Existing full-horizon and rejection/
restoration witness evidence is hash-verified through preservation; it is not
claimed freshly rerun with the new observer.

As an instrumentation crosscheck, the first eight cases from each stratum are
replayed through the original ReferenceBattle without static/logging/RNG/mechanic
instrumentation or cache prewarming: **32 complete games /
500 boundaries / 1128
view perspectives, zero errors**, including original choices, logs, current cursor,
rewards and terminal outcomes. This is a subset check, not additional native games.

After all other validation finishes, the unchanged diagnostic benchmark uses the
first 64 uniform-stratum games, one warm-up and three sequential timed repeats.
It measures native full diagnostics with JSON/NumPy transfer and hashing; it
excludes reference generation/instrumentation, statistical analysis, full raw
Debug snapshots, independent Python actor encoding, inference and training
collection. Median measured rates are **2.917005
diagnostic games/s** and **40.382290 boundaries/s**
over 886 boundaries per repetition.
Timed seconds: [21.940310999998474, 21.67724529998668, 22.18105509999441]. Exact scope, hardware and sequence
hashes are in `tmp/selfplay-p3v-benchmark-01/run-manifest.json`. This is diagnostic
throughput on this schedule, not a matched speedup, collection benchmark or
playing-strength measurement.

Development failures are retained. The first exact adapter failed on CRLF/LF
anchors before gameplay. More significantly, two new filenames collided with
existing prepared-mechanics utilities; broad pytest collection caught the missing
API imports. The scoped jobs were stopped, both helpers restored against their
starting SHA-256 hashes, and three new files renamed. Final02 regenerates every
reference and native game from the original frozen design. Interrupted attempts
do not contribute passed native counts. The target-slot observer fix preceded
final campaigns. A new independent ordering check received targeted tests and a
fresh final broad suite. An early crosscheck attempted Protect before its file
existed; its ENOENT output is retained separately from the final passing runs.

The release audit verifies **3,032 unaffected starting source files**, with only
the two handoff documents prepended while preserving all old suffix bytes.
Thirteen root files are added. It checks the prior P3u seal, prior recorded
milestone/campaign seals, both simulator inventories (1,322 pinned / 1,741
installed files) and all 18 P2 runtime sources. It binds this report, final code,
raw schedules, command/environment records, failed attempts, test XML and all
new manifests. Unrelated uncommitted work and existing helper/live behavior,
including the helper clean-build pause, are preserved. No paid compute, policy
training, public ladder, deployment or emulator input was started.

## Exact manifests and continuation

Unchanged build: `tmp/selfplay-p3u-build-final-02/build-manifest.json`, file
SHA-256 `d0f252113cea35426c230ac17fda8c45005f277df09b0d4734d1d3b1f87d4c42`.
Argument: `tmp/selfplay-p3v-argument-02/run-manifest.json`, file SHA-256
`9a05196ad61c2c1514d13b6eea8cb9f63dec38ce2944c1e0cff3df432da58813`.
Statistics: `tmp/selfplay-p3v-statistics-01/run-manifest.json`, file SHA-256
`7379dc3b775f0953bbe273e081141699ca74d0b894d1d7c0a853d1684df01393`.
Benchmark: `tmp/selfplay-p3v-benchmark-01/run-manifest.json`, file SHA-256
`4070934bd88a877bd20af35f11c89c129130d9120f93fd065eb74f00de1960e3`.
Final per-stratum manifests are `tmp/selfplay-p3v-<uniform|ice|protect|focus>-final-02/run-manifest.json`.
Release: `tmp/selfplay-p3v-release-01/run-manifest.json`; it binds this report
without a circular self-reference. Exact args, interpreter/environment, timings,
return codes and development distinctions are under `tmp/selfplay-p3v-start-01`.

Rerun from the repository root with PokemonChampBot Python and fresh outputs:

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/check_selfplay_stochastic_mechanics.py --build tmp/selfplay-p3u-build-final-02/build-manifest.json --schedule tmp/selfplay-p3v-start-01/uniform-schedule.json --out tmp/selfplay-p3v-uniform-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/check_selfplay_chance_reachability.py --build tmp/selfplay-p3u-build-final-02/build-manifest.json --schedule tmp/selfplay-p3v-start-01/schedule.json --out tmp/selfplay-p3v-argument-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/check_selfplay_mechanics_statistics.py --design config/selfplay/mechanics_statistics.json --schedule tmp/selfplay-p3v-start-01/schedule.json --runs tmp/selfplay-p3v-uniform-final-02/run-manifest.json tmp/selfplay-p3v-ice-final-02/run-manifest.json tmp/selfplay-p3v-protect-final-02/run-manifest.json tmp/selfplay-p3v-focus-final-02/run-manifest.json --out tmp/selfplay-p3v-statistics-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/audit_selfplay_stochastic.py --out tmp/selfplay-p3v-release-rerun-01
```

Next review the connected PRNG/driver argument, enforce its exact operation/input
domain for admission, and prospectively close actual applied-effect/combined
stochastic gates, including constructor/entry distributions, with explicit precision/power requirements and any missing
coverage. Preserve every earlier check and original regression. Then freeze the
complete supported contract and run the unchanged exact-team/opponent-pool/build/
reference admission campaign: **at least 1,000 full games and 100,000 boundaries**,
zero mismatches/unexplained exits, all required mechanic/stochastic coverage.
These 1,024 incomplete-contract diagnostics and earlier campaigns cannot be
summed into that certificate. Admit only exact certified teams, then expand
admitted diversity, measure collection throughput and proceed to P4. All current
admitted teams/families/games/boundaries remain **zero**. Check back after this
larger package before the next implementation.
