# P3aa native flinch observations during normal games

2026-10-16. Continues P3z's remaining normal-driver transient-flinch observation task. **P3 remains incomplete; training teams/families and admission games/boundaries remain zero. Playing strength is unmeasured.** This foundation is not a performance replication. The schedule, seeds, diagnostic observer and thresholds are project defaults, not disclosed mikumiku37 settings. No paid compute, policy training, public ladder, deployment or emulator input.

## Implemented behavior

The separate native build adds an opt-in, owned `Dispatch.flinch_audit: Option<Vec<J>>` output field and two trusted ABI functions. It records the target just after the actual Fake Out secondary draw and immediately after application, the actual flinch action-block callback, and actual residual expiry. Fields include source/target identity, turn, full stream position/cursor, target HP/status/PP/action count, the native flinch bit and callback volatile presence. The accepted exact-team pool has only Fake Out as a flinch-producing move, with chance 100; the enabled native hook asserts that bound premise. Unknown flinch mechanics are excluded.

`scripts/build_selfplay_flinch_audit.py` copies the sealed P3w foundation, performs exact-once edits in generated copies of `battle_core.rs` and `battle_loop.rs`, and adds `tools/selfplay_general/flinch_audit.rs`. Root foundation files and old builds remain unchanged. The generated manifest records all edits. The retained inventory becomes **18 types /141 fields**; the new field is explicitly classified as diagnostic output, with owned raw native snapshots, rather than silently omitted. Public actor/core ABI layouts are unchanged. Four new Rust tests exercise disabled noninterference, RNG/state preservation, clone ownership and core-ABI isolation.

`scripts/selfplay_flinch_inspector.js` uses a local V8 inspector session at three unique, hash-bound original source locations: `BattleActions.secondaries`' secondary `moveHit` call for flinch, `conditions.flinch.onBeforeMove` after its cant line, and `Pokemon.removeVolatile` after deletion for flinch. Fixed evaluations use `throwOnSideEffect=true`; arbitrary caller code is not accepted. A single debugger step over the original secondary call supplies before/after observations. Identity, cursor and word position must stay stable across that step. The observer leaves original function identities, bodies, PRNG returns and battle data untouched. Breakpoint resolution/evaluation/unfinished-step errors reject the campaign. Debugging can affect optimization and timing; no original-engine throughput comparison is inferred.

`scripts/selfplay_flinch_state.js`, `selfplay_flinch_oracle.js`, `selfplay_flinch_driver.js` and `scripts/check_selfplay_flinch_audit.py` are checked adapters over the existing accepted coverage driver and complete comparison machinery. `src/doubles/selfplay/flinch_audit.py` exposes trusted output and verifies the deterministic application/block/expiry rules. The driver explicitly distinguishes fixed read-only debugger evaluations from forbidden external eval. No transient truth feeds a policy or actor. Training admission APIs still reject.

## Normal-game evidence

**512 complete fresh games /10062 boundaries /149597 unique actual post-entry words**, zero comparison errors. All prior comparisons remain active: requests, native/JS/Python actors, raw journals/rewards, state/control/queue/dependency/logging/retention/callback extensions, all ordered words/cursors and complete native raw snapshots/restored continuations. The new transient trace is independently matched at every normal and restored boundary, including empty traces. Initial traces are empty.

- `tmp/selfplay-p3aa-contact-01/run-manifest.json`: 256 complete games, 5173 boundaries, 65753 post-entry words; file SHA-256 `a7867ad938328c315066130d3c4b20646746c990854be739789ac1e384466b53`.
- `tmp/selfplay-p3aa-mixed-01/run-manifest.json`: 256 complete games, 4889 boundaries, 83844 post-entry words; file SHA-256 `c3302c77faa0b6a71e78cebd53c74f3f1a94bf59a75d40c020ebad2a9ce650b2`.

Prospective project seed **2026101662**; 256 contact-policy, 128 terrain-policy and 128 freeze-policy games; cap 200. Matchups rotate both unchanged teams, mirror/opposite pairings, full roster permutations, lead order/reserves and CTS/OTS. The entire 512-row schedule and build/design/source bindings were frozen before main outcomes; no replacements or resampling. Schedule SHA-256 `ab7c3c887c8aab3861c41379b57fe6aa85972dd8bd94e698642f39039d046b41`. This is a new diagnostic campaign, not a new statistical family or admission run. Prior statistical designs/families and verdicts are unchanged.

Reached and matched transient events: **907 application-boundary observations, 750 blocks, 825 expiries**. Application observations include knocked-out targets and preexisting flinch; they are not all newly created flinches. `scripts/check_selfplay_flinch_evidence.py` accounts for every eligible original Fake Out secondary draw exactly once by its global word ordinal, original target identity/HP/status, half-open range and 100% secondary declaration. Every original flinch cant line has a trace. Each block preserves the PP observed at its preceding application and increments the active-action count exactly once, including application history retained across atomic interruptions.

- `apply-ko`: 25.
- `apply-living`: 882.
- `apply-new-or-ko`: 887.
- `apply-preexisting`: 20.
- `block-status-`: 703.
- `block-status-brn`: 1.
- `block-status-par`: 46.

These counts describe reached cases; missing status/lifetime contexts are not silently declared covered. No frozen self-thawing flinch block was observed in this campaign. Such a move can reach the flinch callback before curing itself; the verifier explicitly permits the selected Flare Blitz/Scald cases and rejects frozen ordinary-move callbacks. This distinction was corrected before main execution, not through a simulator change. Its unit checks do not count as natural-game coverage.

Evidence manifest `tmp/selfplay-p3aa-evidence-01/run-manifest.json`, file SHA-256 `702b229d234a5fa7bf9bee53434c04467d321f2e38170156d5beb31051a8e7ac`.

## Noninterference and regressions

All **512 identical games were replayed with native audit disabled**, using the same sealed original transcripts and full comparison set. Per-game and aggregate native sequence hashes match the enabled runs. These are duplicate diagnostic executions, with zero new independent-sample or admission credit. The new trace is not part of those public/native sequence values; both executions independently match the original at every retained boundary. This supports noninterference in the tested trajectories, not a universal proof.

Original `ReferenceBattle` without the new instrumentation/breakpoints: first 16 scheduled games per shard, **32 games /596 boundaries**, zero errors. These are subsets, not additional fresh samples. Historical regression replay on the new build with audit disabled: **66 complete games plus seven prefixes /1460 boundaries**, zero errors, including the unchanged capped Parting Shot game, Intimidate cap and all seven journal regressions. Reference reuse is explicitly sealed. Fresh P2 replay: **240 transitions /16 final states**.

The output field defaults to None. It is enabled once at continuous-mode entry with valid journal/revision; invalid/duplicate enables reject. It is cleared only after successful submission validation, before executing that atomic step. Invalid submissions preserve existing trace bytes. Its only explicit readers are enable, record, clear and export; derived clone/Debug/PartialEq include it. Recording reads gameplay state and appends output without drawing RNG or writing gameplay fields. The field is not consumed by an actor or battle transition. At most four queued moves and four live flinch residual handlers can produce the selected apply/block/expiry events per turn; interrupted steps own their emitted prefix and subsequent steps reset their output. This is a source-bound output argument for independent review, not complete future-state certification.

## Validation and measured throughput

**1,455 Python tests**: 1,372 self-play, 83 adjacent; **35 new targeted tests**. Final suites pass with no failures/skips. The adjacent suite used the established offline outside-sandbox socket-initialization route. **102 Rust executions /94 distinct tests**: 90 current-plus-audit, ten dispatcher and two fast tests, eight overlapping foundation tests. The four-game final smoke has 91 boundaries and four application/block/expiry events each; its counts are separate from the main run.

New `scripts/benchmark_selfplay_flinch_audit.py` includes opt-in native recording, every transient export, equality against the original trace, and trace hashing in the established complete diagnostic path. First 64 contact games, one warm-up and three sequential measured repetitions after other validation finishes; **1234 boundaries/repetition**. Median **2.057491 diagnostic games/s**, **39.671004 boundaries/s**; all sequence hashes agree. Includes the actor/state/chance exports and equality/hashing documented in the manifest. Excludes reference/inspector generation, builds/loading/file I/O, source guards, snapshots, policy inference and full raw debug export. This is not training collection throughput, an engine-only speedup, cross-policy performance comparison or playing strength. Hardware/interpreter details and exact repetitions: `tmp/selfplay-p3aa-benchmark-01/run-manifest.json`.

## Preserved unsuccessful development attempts

- Initial build 01 failed compilation because the wrapper used a nonexistent move-ID formatter; build 02 uses the existing `pv_id`. Failed command and generated sources remain bound. No semantic repair was needed.
- Initial evidence extraction assumed secondary used `randomChance`; this original site uses `random(100)` and has a null chance-call record. Extraction now checks the actual half-open result/range and 100% declaration. The corrected four-game evidence passes. The battle outputs were unchanged.
- Initial targeted test required the first smoke boundary to contain flinch; that boundary's trace was empty. The test now deliberately replays a smoke trajectory to a genuinely nonempty observed trace before checking rejection/snapshot ownership. Initial XML retains 34 passes/one failure; fresh final targeted XML has 35 passes.
- The old standalone P3w Parting Shot reference was rejected by its source guard because it binds an earlier `closed_driver.json`. That failed preflight/output folder and exact command are retained. The later independent P3VX review campaign binds current sources and includes the same regression, so all 65 of its full games were rerun, followed by the unchanged legacy repairs. No source guard or old seal was weakened or rewritten.

The contract's read-only-evaluation wording and self-thaw guard were clarified after the first smoke and before the final smoke/main. `design-freeze.json` remains; `design-freeze-02.json` records the clarification with identical seeds/rows/design. Development evidence is never counted toward the 512 or admission.

## Reproduction, preservation and continuation

Use PokemonChampBot Python: `C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe`; single regulation switch `config/regulation.py`. Native build `tmp/selfplay-p3aa-build-02/build-manifest.json`, file SHA-256 `388044c3c07dd3f8fe823f2a52f5e174562210f41b8808bfd4232efa61c53358`. Foundation remains sealed P3w `62b74f04aaf6538019f7db7af52dee336dad266d33679a93401c14ac1b39f2ce`.

Exact arguments, cwd/environment, timeouts, exit codes, stdout/stderr and elapsed command times are recorded by `tmp/p3aa-run.py` and `tmp/p3aa-validation.py` under `tmp/selfplay-p3aa-start-01`. Stages include dev-02, main's two fixed shards, disabled full replays, cross, evidence, regressions, P2 replay, sequential benchmark and audit. These output paths are immutable; use fresh directories for reruns. Representative commands:

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/build_selfplay_flinch_audit.py --out tmp/NEW-flinch-build
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/check_selfplay_flinch_audit.py --build tmp/selfplay-p3aa-build-02/build-manifest.json --schedule tmp/selfplay-p3aa-start-01/contact-schedule.json --out tmp/NEW-flinch-contact
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/check_selfplay_flinch_evidence.py --schedule tmp/selfplay-p3aa-start-01/schedule.json --runs tmp/selfplay-p3aa-contact-01/run-manifest.json tmp/selfplay-p3aa-mixed-01/run-manifest.json --out tmp/NEW-flinch-evidence
```

The release auditor binds this report, all 15 additions, both handoff prefixes, complete command/design/build evidence and prior manifests. It verifies **3,110 unaffected files of the 3,112-file starting inventory**, exact old handoff suffixes, both original engine inventories and all 18 P2 runtime files. Helper/live behavior, team corpus, old seals and the clean-build pause are preserved. Release: `tmp/selfplay-p3aa-release-01/run-manifest.json`.

Remaining gates, in order:

1. Independently review source-point completeness and the flinch lifetime argument: accepted Fake Out branches before eligibility, reached applications/blocks, and removal through fainting/switching versus recorded residual expiry. The inspector records actual eligible applications and residual removals; it does not independently export every internal faint/switch-clear point. Reached cases and the P3z supplied-state matrix do not prove every reachable context.
2. Complete the connected constructor/entry/ordering conditional and PRNG/future-state argument, including the new diagnostic field. Exact stream equality and eight P3z empirical cells are distinct from conditional-IID or full reachability proofs.
3. Resolve supported-driver rare Protect 243/729 reachability or independently review a prospective replacement proof gate. P3y's bounded witnesses stop at 81; old incomplete statistical verdicts stay unchanged. `rare-protect-next-package.json` records an unimplemented continuation hypothesis: a legal public-view policy repeatedly protects one Raichu while the other active Pokemon prefer self boosts, with an explicitly bounded initial-seed constraint search followed by complete unpatched original/native witness games. Constructor/entry/intervening draws must be included. No seeds were searched or found here; such outcome-selected witnesses would count zero frequency/admission credit and cannot repair old families.
4. Freeze a complete accepted contract and unchanged team/opponent/build/reference set before a **new >=1,000-full-game/>=100,000-boundary admission campaign**, requiring all declared mechanic/stochastic gates and zero mismatches/unexplained exits. All partial-contract runs above count zero toward it.
5. Only after admission, measure the intended collection path, expand certified team diversity, and proceed to scoped training/strength evaluation. No current corpus team is admitted by this milestone.

Check back for review of this larger milestone before the next package.
