# P3b native diagnostic turns — 2026-10-11

Native code now executes committed turns for the unchanged two-team implementation
cohort, using the frozen roster initializer and prepared rule kernels. It owns
PP, HP, boosts, status countdowns, transient volatiles, action ordering, entry
effects, residual effects, chance counters and trusted numeric history. There is
no simulator fallback in the native runtime.

**This is a diagnostic turn milestone. Zero teams, bases or families are admitted
for training.** There is no native actor projector, complete choice enumeration,
canonical future-state certificate, replacement continuation or complete-game
benchmark for these teams. P3 work package 2 and training admission remain open.
Playing strength is unmeasured; this is not a performance replication of
mikumiku37, and the existing search remains a foundation.

## Executable implementation

`tools/selfplay_general/dispatch.rs` owns the diagnostic environment. The build
combines copies of the **sealed** prepared kernels and roster initializer in one
Rust module; their current source files and old builds are unchanged. The native
executor calls the kernels directly and resolves the selected automatic hooks
itself. A complete four-move submission validates before mutation; the entire
turn runs on a detached clone and commits only on success. Invalid choices,
stale revisions, unsupported actions and a speed tie created during an action
preserve state, revision, RNG counter and history. Snapshots own detached state
and history; the Python wrapper enforces snapshot ownership.

Implemented interactions include dynamic Grassy Glide priority; repeated target
selection during queue priority refresh; four-slot targeting and retargeting;
spread accuracy/damage; PP; Fake Out's active-move-action counter and flinch;
Protect's last-action failure, stall counter and duration; staged damage,
immunity, criticals and rolls; primary, secondary and self boosts; recoil and
recovery; Grassy Surge, Intimidate/Competitive, Static, Liquid Voice and Rock
Head; Focus Sash, Sitrus Berry, Miracle Seed, Life Orb and Leftovers; burn,
paralysis, freeze and residual ordering. Abilities and items are the original
ones from the cohort, with original slot and move order preserved.

The pinned Champions overrides matter: paralysis prevents movement at **1/8**;
freeze starts with three remaining attempts, tests **1/4** thaw while time
remains, and thaws without another draw on the final attempt. Defrost moves do
not cure freeze if flinch prevents the move. Faint cleanup clears boosts and
volatiles. Duration-only residual handlers still consume shuffle words even
when their expiry effects commute.

The native runtime deliberately rejects equal effective living active speeds,
including newly created ties, rather than claim it has integrated every event
tie. The previously sealed ordering kernel supports multiway ties; that does
not certify dispatcher tie coupling. Switching, Mega choices, Parting Shot,
Struggle and replacement continuation remain unsupported. No Guard, Levitate
and Good as Gold branches cannot gain evidence from unreachable base-form
fixtures; their reachable Mega/pivot interactions remain pending. Mega stones
remain on the original sets; diagnostic move choices do not activate them.

`src/doubles/selfplay/dispatch.py` exposes explicitly trusted diagnostic reset,
patch, turn, state, history and snapshot methods. It rejects lossy ctypes integer
wrapping and incomplete/unknown fields. Training reset always rejects. The
existing admission gate and its capabilities are unchanged.

## Evidence and measurement

Build: `tmp/selfplay-p3b-dispatch-build-07/build-manifest.json`, envelope
`ca33dfffd790daeff22d7b221f9e8a05ec851fa7e31ccd9616a60ad5fc48ffa5`.
Verification: `tmp/selfplay-p3b-dispatch-check-07/run-manifest.json`, envelope
`dbd1f0a274f497543b93f596921ac7db3d4cdd616009807d2ccc0b4e30489326`.
Release: `tmp/selfplay-p3b-dispatch-release-01/run-manifest.json`.
The release freezes sources, generated Dex data, DLL/test executable, schedules,
outputs, commands, reports, prior documents and preservation evidence. These
paths are immutable; reruns require a new output directory.

The prospective schedule fixes **3,180 fixtures / 3,884 planned turns** before
outcomes. **3,810 committed turns** match the pinned simulator with zero state
mismatches and zero unsupported-action exits. **187 replacement stops** are
recorded; **74 planned later turns** are unexecuted. They are not silently
replaced, counted as terminal games, or used for admission. All 26 non-pivot
cohort moves have successful effect witnesses, including damage, recovery,
boosts and Protect. The campaign observes 18 Sash consumptions, 109 Sitrus
consumptions, 93 blocked recoil effects and 151 Liquid Voice type changes.

Each reference fixture first validates the exact original teams and performs
legal preview. It then explicitly clears initial terrain/boosts and replays
actual pinned Start callbacks in speed order. Optional HP, PP, stages, status
and stall changes are **trusted diagnostic patches**, not legal battle
trajectories or edited source sets. Reference turns use actual simulator move
dispatch and requests. The comparison includes all twelve retained roster
objects' HP/stats/types/items/abilities/PP/boosts/status/countdowns/volatiles,
active identities, turn/replacement phase, move-action order and chance count.
This projection and native numeric history do not certify full public journals,
actor privacy or canonical pending queues and future state.

Four additional gates each check **100,000 paired status outcomes**: paralysis,
freeze with one, two and three attempts remaining. Native complete diagnostic
turns agree with actual pinned BeforeMove callbacks on all **400,000** four-byte
outcomes. Rillaboom moves in 87,413 paralysis samples, all 100,000 final-attempt
freeze samples, and 25,135 samples for each earlier freeze countdown. The
prospective six-sigma gates pass; maximum deviation is **0.986 sigma**. These
are condition probes, not 400,000 fully compared admission boundaries. Earlier
kernel stochastic evidence remains bound to its own immutable release.

Three native repetitions produce one identical full diagnostic state/history
sequence. Timing includes reset, diagnostic patches, Python/FFI transfer, state
projection, history extraction, comparisons and accumulation. File I/O and
artifact hashing occur outside the repetition timer. The first repetition also
collects coverage counts. The reference timing also
includes fresh legal-team validation, preview and stack/log collection, so no
speedup ratio is reported. The final exact rates and repetitions are in
`report.json`: repetitions 5.5938622 / 5.2644629 / 5.4477281 seconds; median
**699.37 diagnostic turns/s**. The sequence hash is
`65a28ad76a5a29db880165635a7cea9919eca5d5a1f0933f0301bb9bd2578f5d`.
This measures diagnostic committed turns, not complete games.
The CPU campaign uses the existing workspace Rust 1.90 toolchain and
PokemonChampBot Python environment; no GPU/training/paid compute was started.
Historical host inventory is preserved and labeled as historical evidence.

Final tests: **232 self-play + 83 adjacent pytest = 315 passed, zero skips**.
The 52 new cases include fresh independent oracle turns, stale/invalid/unsupported
submissions, no-PP/Fake Out rejection, a Static-induced speed tie after earlier
actions, byte-preserving failed reads, snapshots with history, strict ABI values
and training rejection. **12 Rust tests** pass: ten combined dispatcher/roster/
prepared tests plus two unchanged P3a tests. P3a again matches **64 complete
restricted-slice games / 1,906 boundaries**, without mismatches, exits or
prefixes. P2 run 08 replays **240 transitions / 16 final states**.

Development failures were retained separately: missing `any` target metadata,
queue target draws, duration shuffles, faint cleanup and Champions status
overrides were repaired. The extended fixture generator also accidentally
repeated a disabled Fake Out; that invalid schedule was corrected before the
final campaign. Early development oracle sources were not sealed, so those
failed outputs are diagnostic history rather than replay certificates. The
final campaign uses frozen source and did not discard failing fixtures.

## Exact run commands

Run from `C:\Projects\Fun\PokemonChampBot` with
`C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe`. Exact argument arrays,
environment variables and subprocess outputs are in the release's
`invocations.json`, build command records, oracle command record and test XML.

```powershell
C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe scripts/build_selfplay_dispatch.py --out tmp/selfplay-p3b-dispatch-build-07
C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe scripts/check_selfplay_dispatch.py --build tmp/selfplay-p3b-dispatch-build-07/build-manifest.json --out tmp/selfplay-p3b-dispatch-check-07 --scale 2
$env:SELFPLAY_FAST_BUILD='tmp/selfplay-p3-build-12/build-manifest.json'
$env:SELFPLAY_GENERAL_BUILD='tmp/selfplay-p3b-build-07/build-manifest.json'
$env:SELFPLAY_MECHANICS_BUILD='tmp/selfplay-p3b-mechanics-build-05/build-manifest.json'
$env:SELFPLAY_DISPATCH_BUILD='tmp/selfplay-p3b-dispatch-build-07/build-manifest.json'
C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u -m pytest tests/selfplay -q -p no:cacheprovider --basetemp tmp/selfplay-p3b-dispatch-start-01/pytest-selfplay-01 --junitxml tmp/selfplay-p3b-dispatch-start-01/selfplay-tests-01.xml
C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u -m pytest tests/test_team_corpus.py tests/test_team_scheduler.py tests/test_simultaneous_search.py tests/test_joint_action_scorer.py tests/test_joint_slot_mask.py tests/test_state_fork_collector.py -q -p no:cacheprovider --basetemp tmp/selfplay-p3b-dispatch-start-01/pytest-adjacent-01 --junitxml tmp/selfplay-p3b-dispatch-start-01/adjacent-tests-01.xml
C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u tmp/selfplay-p3b-dispatch-start-01/p3a-regression.py
C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u scripts/audit_selfplay_dispatch.py --out tmp/selfplay-p3b-dispatch-release-01
```

Adjacent suites use the previously established offline outside-sandbox route
because restricted socket initialization stalled poke-env imports. No test was
silently skipped. The audit verifies both simulator file inventories, all prior
releases, the unchanged P2 runtime, original corpus/admission/roster/prepared/P3a
code and every unrelated starting nonignored source byte. Only the active
handoff/continuation documents migrate; their prior bytes are frozen under
`tmp/selfplay-p3b-dispatch-start-01/prior-documents/`.

## Continuation after milestone review

Complete dispatcher event tie coupling, then native actor projection, legal
joint choices and canonical owned pending queues/counters/public journals.
Integrate ordinary switching and replacements, selected Mega order and stat/
ability changes, Parting Shot interruption/resume and Struggle. Exercise No
Guard/Levitate/Good as Gold through unchanged reachable source teams. Continue
the admission plan's gates with complete canonical/actor equality, 100k checked
boundaries / 1k full games, combined/stochastic witnesses and matched complete-
game benchmarks before admitting even the two selected families. Expand
training-family coverage only after that certificate passes.

All cohort selection, fixture schedules, named-chance coupling and measurement
defaults are project choices, not author-disclosed settings. The dossier remains
the source for disclosed author details. No P4, learning run, paid compute,
public ladder, live deployment or emulator input is authorized here. Preserve
the separate helper clean-build pause. Check back with the user for this
milestone review before expanding the next implementation package.
