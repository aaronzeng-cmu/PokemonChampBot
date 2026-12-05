# P3b independent review

Reviewed 2026-10-11 against `P3B_ADMISSION_FOUNDATION.md`, `P3B_PREPARED_RULES.md`, `P3B_NATIVE_TURNS.md`, their implementation, frozen builds and release evidence.

**Assessment: the three reports describe substantial, internally consistent progress. No new actionable correctness defect was reproduced in the supported diagnostic domain. Accept these as intermediate P3 milestones; broad P3 and native training admission remain incomplete. Native admission is still 0 of 1,250 training teams and 0 of 969 families.** The reports disclose this accurately.

This review adds evidence; it does not certify a general battle engine or playing strength. Runtime code, original teams, prior reports and immutable releases were not changed.

## Progress that is supported

- **Oracle repair:** the previous Illusion item/move attribution finding now has appearance-scoped evidence reassignment. The regression fixtures cover the original legal reveal and subsequent real teammate entry, both perspectives and information modes, prior observations, and snapshot restoration. Some extra item/ability edge fixtures inject public evidence explicitly; they are correctly distinguished from wholly legal trajectories. Current P2 run 08 replays successfully.
- **Admission foundation:** validated corpus projection preserves source slots, all four move slots and original set fields. Native roster initialization no longer depends on the old six fixed sets/two-move representation. The two implementation teams were frozen before outcome evaluation. The current gate rejects training rather than treating successful roster construction as battle support.
- **Prepared rules:** order, targeting, damage, accuracy, critical hits, effect proposals and HP changes have independent native kernels. Their prepared-input contracts are narrower than complete move execution; the reports make that distinction.
- **Native turns:** the dispatcher owns committed diagnostic turn state and rollback, and integrates PP, damage/effect ordering, status, terrain, selected abilities and items. Additional combined and longer-sequence comparisons below found no discrepancies within its declared domain.

## Independent verification

- **232 self-play pytest cases passed**, zero skips, using the reported frozen builds; 55.39 seconds.
- **83 adjacent pytest cases passed**, zero skips; 7.44 seconds. These used the established offline outside-sandbox route because restricted poke-env socket initialization stalls. Total: **315 pytest cases**.
- **12 Rust tests passed**: ten combined dispatcher/roster/prepared tests plus two unchanged P3a tests.
- **P2 run 08 replay:** 240 attempted transitions and 16 final states reproduced. Envelope `79e409be012eba17cecfa74320f1179387754d5a4a54fbef86907a2159e429fd`.
- **Release integrity:** verified the envelopes and every listed artifact for the foundation, prepared-rule and native-turn releases (117, 72 and 81 artifacts respectively), plus their three build manifests (20, 19 and 24 artifacts). Separately checked **39 current-source bindings**, including the P2 runtime, with no mismatch. This is an integrity/source check, not a rerun of the historical whole-workspace preservation audits.
- **Additional combined-turn probe:** 500 fixtures, each with one committed turn, varied original roster selections, moves, ally/enemy targets, HP thresholds, stages and burn/freeze countdowns. **500 compared turns, zero mismatches and zero domain exits.**
- **Additional longer-sequence probe:** 400 fixtures scheduled up to eight turns each, excluding repeated Fake Out and unsupported Parting Shot. Half used original entry state; half used explicit diagnostic offensive/defensive stage patches to keep combatants alive long enough to exercise duration transitions. **1,916 compared turns, zero mismatches and zero domain exits.** There were 158 complete eight-turn prefixes, 254 replacement stops and 187 prefixes that reached terrain expiry. Eight-turn completion and a replacement stop on turn eight can overlap; these counts are not disjoint.

The two new probes use the pinned reference and the existing diagnostic state projection. Initial tied-speed rosters are excluded before fixture construction, consistent with the advertised domain. No later mismatch or native exit is filtered out. Trusted patches and replacement stops remain diagnostic evidence, not full legal games. The compared projection includes HP/stats/types/items/abilities, PP, stages/status countdowns, active counters, selected volatiles, terrain, phase, action order and chance counts; it does not cover the missing complete actor/journal/pending-queue contract.

I did not rerun the entire 50,228-fixture prepared-rule campaign, its 19 distribution gates, the 400,000 status outcomes, or the original throughput benchmarks. Those claims remain historical evidence bound to the verified releases. The fresh tests and probes above are the independently rerun evidence.

## Remaining admission blockers

These are disclosed implementation gaps, not newly discovered regressions:

1. **A closed native battle loop is missing.** Ordinary switches, replacements, Mega activation, Parting Shot interruption/resume and Struggle are not supported. Equal effective active speeds also cause rejection, including ties created during a turn. These events can arise with the unchanged source teams; deleting moves or forbidding legal choices would not resolve their admission.
2. **The learner-facing native interface is missing.** Generalized reference actor adapters exist, but native actor projection, complete legal joint choices, public journals and complete canonical future state are not certified. Matching final HP/PP and a diagnostic chance counter cannot establish hidden-information safety or continuation equivalence.
3. **Whole-game evidence is missing.** The current 3,810 recorded committed turns and this review's 2,416 additional compared turns are not expanded-cohort admission boundaries. Replacement stops and missing choices prevent that interpretation. Prepared tie kernels do not certify tie handling in the dispatcher; status outcome gates do not certify entire stochastic turns.
4. **Diversity and strength remain separate gates.** The corpus already supplies 1,250 train teams across 969 families. The immediate bottleneck is native coverage, not a shortage of source teams. The selected two families are a sensible first integration target but are not sufficient evidence for broad training or performance replication. Diagnostic turns/s and prepared evaluations/s are not complete-game throughput or ladder strength.

## Recommended next implementation package

Continue the existing `P3_TRAINING_ADMISSION_PLAN.md` with a bounded end-to-end target: complete native games using the two unchanged selected teams.

1. Integrate dispatcher event ordering and tie chance coupling, including ties induced after earlier actions. Own pending actions, target refresh, counters and interruption state so snapshots resume the same future computation. Add combined witnesses alongside each change.
2. Complete native actor observations and legal joint choices against the independent reference adapters. Compare both perspectives in CTS/OTS and include public identity history, errors, rewards and all future-relevant canonical state. Keep diagnostic truth out of actor inputs.
3. Implement ordinary switching and replacements, then the selected Mega forms, Parting Shot and Struggle. Exercise entry/exit cleanup, once-per-side Mega use, changed speed/ability ordering, queue resumption, PP exhaustion and reachable No Guard/Levitate/Good as Gold interactions using unchanged sets.
4. Run the planned **100,000 checked boundaries and 1,000 complete differential games**, covering mirrors and cross-team opponents, both sides, roster/bring permutations and curated rare interactions. Require mechanic coverage, stochastic evidence and no known discrepancy or unexplained domain exit; raw counts alone are insufficient.
5. Issue a new versioned native capability certificate only after those gates pass. Bind exact teams, source/build/oracle hashes and opponent pool. Then measure matched complete-game throughput and expand by additional families, reporting semantic teams, base teams and families separately.

The first useful next milestone is a complete differential game with full native actor/canonical comparison. A larger collection of isolated move fixtures alone will not close the admission gap. No additional team scraping is needed to start this package; preserve the current source assumptions and family seals when expansion resumes.

## Review artifacts and reproduction

New review-only scripts and evidence:

- `tmp/review_p3b_dispatch.py` and `tmp/p3b-independent-review/`: combined-turn schedule, reference outputs, empty mismatch/exit files, adjacent test XML, integrity and source-binding results.
- `tmp/review_p3b_long_turns.py` and `tmp/p3b-long-turn-review/`: longer schedule, reference outputs, summary report and empty mismatch/exit files.

Run the added probes from the repository root with the required conda Python:

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u tmp/review_p3b_dispatch.py
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u tmp/review_p3b_long_turns.py
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/check_selfplay_reference.py --replay tmp/selfplay-p2-reference-08
```

The first two commands regenerate only their own review output directories. They do not modify the frozen builds or release evidence. The third replays the existing P2 release.
