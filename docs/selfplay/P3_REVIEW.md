# P2 fixes and P3 Rust slice: independent review

Reviewed 2026-10-11 against `P2_REVIEW_FIXES.md`, `P3_RUST_SLICE_REPORT.md`, current code, sealed release evidence and the pinned simulator. The user also requested investigation of training-team admission; the concrete follow-on plan is `P3_TRAINING_ADMISSION_PLAN.md`.

**Assessment:** retain P3a as a passing restricted baseline. I found no new Rust transition mismatch in the additional checked domain. The earlier four P2 reproductions are covered by passing regressions, but Illusion reconciliation still has a reproducible evidence-attribution defect described below. Fix that before treating the oracle as ready for expanded Illusion coverage. **Broad P3 is not complete: native training-team admission remains 0/1,250.** This limitation is accurately disclosed in the P3 report.

## Actionable finding

### [P2] Illusion reconciliation leaves item and move evidence on the real disguise

Location: `scripts/selfplay_knowledge.js:98–110` and `:127–132`.

The `replace` reducer copies HP/status/boosts/volatiles and appends the current appearance's moves to Zoroark. It does not move current-appearance item evidence to Zoroark, nor remove misattributed moves from the old creature's current knowledge. Marking the old record `reconciled-appearance` temporarily hides the problem, but a later real switch-in restores `public-appearance` and deletes `reconciled_to` while retaining the contaminated item and moves.

**Real legal reproduction, without truth mutation or fabricated log events:**

1. Use training team `e17d9a54faa72f578916ae6a9d08d10133c06847c7ac4d4b0a15e1706cdf3984`. Lead Zoroark-Hisui and Garchomp, with Milotic and Basculegion also selected. Zoroark appears as Basculegion.
2. Zoroark uses Nasty Plot while Garchomp Protects. A legal opposing Kingambit uses Kowtow Cleave; the ally Protects. Zoroark survives by consuming Focus Sash and Illusion breaks.
3. The engine publicly logs `|-enditem|p1a: r3|Focus Sash`, damage, then `|replace|p1a: r0|Zoroark-Hisui, L50, M`.
4. The active Zoroark's projected item is still `{known: false, value: null}`. The discarded Basculegion appearance retains `{known: true, value: "", revealed: "focussash"}`.
5. Legally switch Zoroark into the actual Basculegion while the other actors Protect. The real Basculegion is now projected as having consumed Focus Sash and knowing **Nasty Plot**. Its source set holds Choice Scarf and has Aqua Jet / Flip Turn / Last Respects / Wave Crash. The actor should not be told its hidden Choice Scarf, but it also must not receive the false consumed-Sash/Nasty-Plot evidence.

This can corrupt opponent-set inference and later action/value estimates even though HP preservation now works. Reading the raw public history could theoretically allow a downstream model to reconstruct the truth, but the structured fields explicitly contradict that history.

**Fix direction:** keep evidence scoped to appearances/entries, then reassign the current appearance's revelations when identity resolves. Preserve genuinely earlier observations of the real teammate. Rebuild current `moves`/item knowledge from attributed evidence rather than blindly copying or clearing all historical fields. Apply the same discipline to ability and other identity-specific revelations where applicable. Do not consult hidden opponent sets to repair the projection.

**Acceptance tests:** the exact sequence above; both orientations; CTS and OTS; snapshot/restore before and after reveal; a real teammate that had already revealed a different move/item before being impersonated; and a later switch-in that does not inherit the disguise's revelations. Preserve raw history and audit links without presenting reconciled evidence as a second independent brought Pokémon.

Reproduce with `node tmp/review_p2_illusion_item.js`. The probe currently asserts the buggy outcome. Exact observations and logs are saved in `tmp/p3-independent-review/illusion-item.json`.

## Independent verification completed

- **131 self-play pytest cases passed in 69.67 seconds**, including 99 existing cases and 32 native/binding/differential cases; zero skips.
- **83 adjacent pytest cases passed in 6.14 seconds**, using the documented offline outside-sandbox route that avoids the known sandbox import stall. Total independently rerun: **214 pytest cases**.
- The immutable build's **two Rust tests passed**, including unsupported-Struggle rollback.
- Corrected P2 run 04 replay verified **240 attempted transitions and 16 final states**. Envelope: `8a7c8b346b376a3636be84f97c81f15d98ddf1bfeca48662add8b0f173eafd41`.
- P3 release 02 integrity verification passed for **116 frozen artifacts**. Envelope: `eeb90c3dfb042f2ca43ac42153f26b7b3ae5afa9338bd80c10884041d7341399`. This command checks the frozen artifacts; it is not a new run of the original full preservation audit.
- Additional differential probe: **64 natural terminal games / 1,906 boundaries**, with shuffled rosters, both information modes and policies biased toward repeated Protect or switching before ordinary random play. No mismatch, Struggle exit or truncated prefix occurred. It compares both actor DTOs and canonical state using the current differential adapter.
- Independently reran the chance gate: **100,000 Rust/JavaScript named values matched**, and all **seven primitive distribution checks passed** against the unmodified reference PRNG/callback. The original joint-distribution limitations still apply.
- Four shortlisted real training teams completed **eight reference games / 94 accepted boundaries / 62 turns**, covering both orientations and CTS/OTS. This verifies these inputs execute on the reference backend; it does not certify their Rust mechanics, observation completeness, or strength.

I did not rerun the entire original 100k differential campaign or the performance benchmark. Their sealed artifacts passed integrity verification; the new differential campaign is additional bounded evidence. The reported 18.08×–28.63× timing results remain scoped to the original fixed-damage synthetic workload.

## Training admission assessment

Every training team violates four independent slice constraints: fixed species, exact two-move lists, no items and fixed allocations/nature/gender. **1,247 teams carry Mega items**. The three non-Mega teams still contain substantial unsupported mechanics. A validator-only expansion would silently change battle behavior.

The current compact DTO also hardcodes two move PP counters, fixed preview/sheet contents and fixed nature/gender. Supporting general damage in Rust alone is therefore insufficient: generalized native state, observations, reference projection and capability validation must advance together.

`P3_TRAINING_ADMISSION_PLAN.md` identifies exact candidate IDs and staged work. One shortlist seed requires six base species, 19 moves, six items, eight selected/base-or-Mega abilities and two Mega forms. Two seeds span two families and require eight species / 27 moves / seven items / ten abilities / two Mega forms. These are bounded implementation targets, not already-admitted teams or proven optimal engineering choices.

Continue P3's mechanic-family expansion toward an unchanged real-team cohort, preserving family seals and original allocations. Keep the reference route explicit for broad diagnostics. Do not count reference fallback, altered teams, disabled legal choices or a narrow cohort's speed as broad native training coverage. No training was started by this review.

## Reproduction artifacts and scope

New review artifacts:

- `tmp/review_p2_illusion_item.js` and `tmp/p3-independent-review/illusion-item.json`.
- `tmp/review_p3_permutations.py` and `tmp/p3-independent-review/permutations.json`.
- `tmp/p3-independent-chance-review-01/run-manifest.json` and its reference command evidence.
- `tmp/review_p3_admission.js` and `tmp/p3-independent-review/admission.json`.
- `tmp/review_p3_cohort_reference.js` and `tmp/p3-independent-review/cohort-reference.json`.

Commands for the principal new checks, from the repository root:

```powershell
$env:SELFPLAY_FAST_BUILD='tmp/selfplay-p3-build-12/build-manifest.json'
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u -m pytest tests/selfplay -q -p no:cacheprovider --basetemp tmp/pytest-p3-independent-review-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u tmp/review_p3_permutations.py
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/check_selfplay_fast_chance.py --build tmp/selfplay-p3-build-12/build-manifest.json --out tmp/p3-independent-chance-review-01
node tmp/review_p2_illusion_item.js
node tmp/review_p3_admission.js
node tmp/review_p3_cohort_reference.js
```

Use fresh temporary directories for another pytest/chance run. The diagnostic probes may rewrite only their own review output files. This pass changed no runtime source, corpus, existing milestone report or sealed release. It added the two review/handoff documents and temporary probes/evidence. Preserve ignored `tmp` artifacts when handing off to another checkout.
