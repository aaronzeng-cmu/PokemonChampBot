# P3c–P3f independent review

Reviewed 2026-10-12 against `P3C_NATIVE_LIFECYCLE.md`, `P3D_NATIVE_PREVIEW.md`, `P3E_NATIVE_BOUNDARIES.md`, `P3F_NATIVE_JOURNAL.md`, current sources, frozen builds and the pinned simulator.

**Assessment:** the lifecycle, preview and side-local boundary work is substantial progress. I found four reproducible public-journal defects in P3f. Repair these before using its events to implement persistent player knowledge. The existing tests pass, but fresh legal trajectories do not all satisfy the advertised whole-journal contract. P3 and training admission remain incomplete; the reported zero admitted teams/families is appropriate.

No runtime implementation, prior report, source team or frozen release was edited during this review. New files are this report and review-only probes/evidence under `tmp/`.

## Findings

### [P2] Preserve the spread annotation when every target is blocked or missed

Location: `scripts/build_selfplay_journal.py:55`.

The generated executor adds `[spread] ...` only when `!hit.is_empty()`. The pinned simulator emits the spread annotation even when its final hit list is empty. Consequently, a legal Make It Rain into two Protects produces a three-field native `move` event and a four-field reference event ending in `[spread] `.

**One-turn reproduction:** use selected team 1 on both sides, original roster order, bring `[0,4,1,2]` on both sides. Lead Gholdengo/Primarina. Side 0 chooses Make It Rain/Calm Mind; side 1 chooses Protect/Protect. No patches or substituted sets are involved. Both battle states agree, but the first turn's public journal differs. The fresh random campaign also reproduced this with Hyper Voice and with one Protect plus one miss.

**Fix direction:** base annotation emission on the pinned spread-move event semantics, preserving an empty hit list where required. Retain the distinct no-target behavior. Test both Protects, Protect plus miss, all misses, one successful hit and no live targets, comparing complete fields including the trailing space.

### [P2] Emit the pinned zero-change boost events at stat caps

Location: `scripts/build_selfplay_journal.py:30`, interacting with `tools/selfplay_general/battle_core.rs:75`.

The journal hook sits inside the executor's `delta != 0` branch. It therefore cannot emit the primary-move `-boost`/`-unboost` event when a capped proposal changes nothing. The existing special case for capped Competitive does not cover primary moves.

**Four-turn reproduction:** with the same Gholdengo/Primarina mirror, choose Nasty Plot/Calm Mind on both sides four times. The fourth Nasty Plot occurs at +6 Special Attack. The reference emits `-boost <Gholdengo> spa 0`; native emits no boost event. The journal is two events short because both Gholdengo reach the cap. Eight independently seeded legal setup sequences reproduced the defect, and it also occurred twice in one fresh random game.

**Fix direction:** separate public event emission from nonzero numeric mutation. Match the pinned `Battle.boost` distinctions for primary moves, secondary effects, self effects and abilities; do not emit a zero-change event indiscriminately for every capped proposal. Add tests for Nasty Plot, partially/fully capped Calm Mind, Parting Shot caps and the existing Competitive cases.

### [P2] Preserve the move source when a frozen Pokémon thaws itself

Location: `scripts/build_selfplay_journal.py:32`.

The builder injects `-curestatus ... frz [msg]` into every call to `cure`. A frozen Pokémon using a move with the defrost flag follows a different pinned callback: it emits `[from] move: Flare Blitz` or `[from] move: Scald` before the move event. Native clears the status correctly but reports the wrong public cause.

**Legal reproduction:** fresh campaign case 29, boundary 10 / turn 7: a naturally frozen Incineroar uses Flare Blitz. Native event 113 ends with `[msg]`; reference ends with `[from] move: Flare Blitz`. Cases 54 and 229 repeat Flare Blitz (including Hisuian Arcanine in case 54), and case 82 reproduces Scald. All were unpatched games.

**Fix direction:** distinguish self-defrost, natural/countdown thaw and thaw caused by an incoming move. Preserve each callback's event source and position. Include the flinch-prevents-defrost case so adding the annotation does not move the cure before the applicable action checks.

### [P2] Do not cure or announce thaw on a target already knocked out

Location: `tools/selfplay_general/battle_core.rs:209`, inherited by the P3f generated executor.

After damage, the target-thaw branch checks frozen status and move type/flags but not whether the target still has HP. `cure` also lacks the pinned `Pokemon.cureStatus` guard that rejects a zero-HP target. P3f consequently emits a nonexistent `-curestatus` between lethal damage and `faint`.

**Legal reproduction:** fresh campaign case 218, boundary 10 / turn 7. A Fire hit knocks out an already frozen target. Native emits `-damage ... 0 fnt`, `-curestatus ... frz [msg]`, then `faint`; reference emits only the damage and faint events. This shifts the public event sequence and would feed a false observation to the planned knowledge reducer. The compared boundary state still agrees after subsequent faint processing.

**Fix direction:** preserve the living-target guard and callback ordering in the next source fork. Check surviving and lethal Fire/Scald hits, delayed faint messages, and terminal knockouts. Do not repair this by filtering events from the Python export: the native callback should not apply the unsupported cure.

## Evidence from this review

- **351 self-play tests passed**, zero skips, in 72.60 seconds using the reported builds.
- **83 adjacent tests passed**, zero skips, in 4.38 seconds using the established offline outside-sandbox route. Total: **434 Python tests**.
- **30 Rust test executions passed / 22 distinct tests**: 18 in P3f, ten in the earlier dispatcher and two in P3a, with eight repeated foundation tests.
- Verified all listed artifact hashes and envelopes for the four release manifests and four build manifests. Release artifact counts: 109/77/85/91; build artifact counts: 26/27/28/33. Of 119 source bindings checked, only the six expected historical handoff/continuation copies differ from their subsequently prefixed current documents. No other current-source mismatch was found. This is not a rerun of the historical whole-workspace preservation audits.
- A prospectively generated **256-game unpatched schedule** uses fresh 32-bit gameplay seeds, independently varied four-word constructor seeds, roster/bring orders, all four team pairings and CTS/OTS. Actions come from the complete reference joint menus; the cap is 200 boundaries.
- The normal journal checker stops comparison at the first error in each case: **246 games passed**, ten failed, and 3,483 prior boundaries passed its complete comparison. All 512 preview and 512 entry actor perspectives passed.
- A separate replay continued every game despite recording journal differences. **All 256 reached terminal; all 3,552 projected battle boundaries, side components and rewards matched.** Journal deltas differed at **11 boundaries in ten games**, in both perspectives. They fall into the four findings above. This continuation does not turn the failing journal games into passing full-contract games.
- Four fresh, compact, scripted reference reproductions confirm the findings using the unchanged original sets and no trusted patches: one boundary for blocked spread, four for the stat cap, and ten each for the two thaw cases. Their numeric projections agree.

The original release's reported schedules remain passing historical evidence. Most later milestone game checks reuse the earlier 64-game schedule; that is useful regression coverage, but does not provide independent new gameplay coverage each time. The fresh seeds and legal cap sequence were necessary to expose these omissions. The differences are not an artifact of diagnostic truth patching or unsupported teams.

No additional full P2 replay, P3a permutation campaign, stochastic distribution campaign or throughput benchmark was run during this review. Existing targeted regression tests and sealed artifacts were checked as stated above. Canonical future-state/chance equivalence and playing strength remain unverified.

## Progress and next work

P3c closes major mechanical gaps from the previous review: ordinary switches, replacements, selected Mega forms, Parting Shot continuation, Struggle, ties and terminal rewards. P3d supplies native preview; P3e supplies full entry actors and complete-game side-local requests. P3f supplies an owned journal, but its broader correctness still needs the four repairs above.

The reports appropriately keep later full actors rejected, separate projected state from a complete canonical contract, and report zero training admission. Maintain those boundaries. The current errors are repairable within the selected two-team scope; they do not justify rewriting source teams or expanding the cohort.

Recommended next package:

1. Add these legal reproductions as regressions; repair native event generation in a new build, preserving all prior releases. Rerun the original prospective/curated campaigns and the fresh 256-game review schedule, then add fresh held-out seeds and targeted capped/status interactions.
2. Implement persistent public knowledge from the corrected native events. Compare complete P2 DTOs and independent Python/JS actor encodings at every CTS/OTS boundary, including interrupted turns, snapshots, terminal states and public/private information checks.
3. Complete the canonical future-state and chance contracts, including the disclosed entry/inert-event consumption and rare interaction/distribution gaps. Keep those gaps separate from journal equality.
4. Only then run the unchanged 100k-boundary/1k-complete-game admission gates and issue an exact-team/opponent-pool certificate. Measure full actor-game throughput before expanding training-family diversity.

No native training team can yet be admitted on the evidence reviewed here. The corpus already contains sufficient teams for the first expansion; completing the contract is still the immediate blocker.

## Reproduction artifacts

- `tmp/review_p3cf_campaign.py`: fixes the fresh 256-case schedule before generating reference outcomes; it writes to `tmp/p3cf-independent-review/fresh-campaign/` and expects that campaign directory not to exist.
- `tmp/p3cf-independent-review/fresh-campaign/errors.json`: first failure for each of the ten affected cases; adjacent `journal-mismatch-*.json` files contain exact prefixes.
- `tmp/review_p3cf_replay.py`: continues the cached complete reference trajectories after recording journal differences. Outputs `continued-replay.json` and `journal-delta-errors.json`.
- `tmp/review_p3cf_caps.py`: eight legal setup sequences; each fails at the fourth-turn capped Nasty Plot.
- `tmp/p3cf-independent-review/regression-schedule.json` and `tmp/review_p3cf_regressions.py`: four compact unpatched prefixes, with fresh reference execution and explicit mismatch reporting. Outputs `regressions/report.json`.
- `tmp/p3cf-independent-review/selfplay-tests.xml`, `adjacent-tests.xml` and `integrity.json` contain verification evidence.

From the repository root:

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u tmp/review_p3cf_regressions.py
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u tmp/review_p3cf_replay.py
```

The first command exits nonzero while any reproduced mismatch remains. Both commands regenerate only their own review outputs, leaving frozen releases intact. To verify a repaired build, explicitly bind the probes to its new manifest instead of overwriting P3f final-02.
