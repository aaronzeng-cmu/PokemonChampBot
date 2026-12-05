# P1b and P2 independent review

Reviewed 2026-10-11 against `P1B_REPORT.md`, `P2_REPORT.md`, their release artifacts, current implementation, and the pinned reference simulator.

**Recommendation:** P1b's two earlier integrity fixes and published corpus pass the checks below. Hold P2 acceptance as the P3 observation oracle until the four reproducible findings are fixed. These affect the structured inputs available to actors; the underlying simulator can remain correct and deterministic while its projected observations are wrong. No policy training or strength evaluation was performed.

## Findings

### 1. [P1] Side-condition events create phantom Pokémon

Location: `scripts/selfplay_knowledge.js:24–33,57–63`.

`entity()` treats `p1: p1` as a Pokémon identifier because the active-slot letter is optional. Both the unconditional first-argument lookup and event-field rewriting call this function for side identities. A real `|-sidestart|p1: p1|move: Tailwind` therefore creates a creature with `species: null` and `brought_evidence: "public-appearance"`; the event becomes `foe:seen2` instead of a side reference.

Reproduction uses a legal training team, normal preview and a real Tailwind action. The opponent's public creature count increases from two to three without a switch or reveal. This corrupts roster evidence and consumes the next seen ID. Tailwind occurs on 694 training teams according to the release coverage report, so this is a common-path issue.

Fix side and Pokémon references according to event argument semantics, including annotations. Do not create creature records while normalizing side references. Do not simply reject every identifier without an active-slot letter: legitimate bench Pokémon references need their own handling.

Acceptance: Tailwind/screens/hazards and their expiration update side conditions without changing known-creature count or Pokémon aliases. Retained event fields identify the correct side. Include both player orientations and legitimate bench-target events.

### 2. [P2] Baton Pass discards publicly transferred boosts

Location: `scripts/selfplay_knowledge.js:75–84`.

All `switch` events reset the recipient's boosts and volatiles. The pinned simulator instead transfers applicable state before emitting a switch annotated `[from] Baton Pass`; it does not emit fresh boost messages for each transferred stage. See the pinned engine's `sim/battle-actions.ts:114` and `sim/pokemon.ts` `copyVolatileFrom`.

Reproduction: a legal Farigiraf uses Curse, then Baton Pass and a real pivot continuation into Scrafty. The reference recipient has attack +1, defense +1 and speed −1. The opponent's structured observation has `boosts: {}`. The outgoing boosts and transfer annotation were already public, so this is lost information rather than uncertainty about private state.

Acceptance: transfer the publicly known stages and eligible public volatile state using the pinned mechanics' transfer rules. Keep ordinary-switch resets. Test a real boost/pass sequence, one transferable volatile, and a non-transferable volatile; assert the recipient's projected state after the interruption as well as after snapshot restoration. Do not copy hidden simulator state into the actor view.

### 3. [P2] Illusion reveal erases the active Pokémon's known HP

Location: `scripts/selfplay_knowledge.js:76–84`.

`replace` represents an identity reveal, but shares the switch initialization path. The simulator emits `|replace|<ident>|<details>` without an HP token (pinned `data/abilities.ts:2081`). Calling `hp(p[4])` returns null; the reducer also clears boosts and volatiles. When the nickname changes, it points the active slot to a new appearance without carrying over known battle state.

Reproduction uses a legal Zoroark-Hisui team and a real opposing Icy Wind. Damage establishes a public HP interval of `[0.74, 0.75]`; Illusion then breaks. The new active Zoroark record has `hp: null`, while the preceding appearance retains the interval. The true HP is 97/131, recorded only as trusted diagnostic evidence. No simulator-state mutation is needed to reproduce this.

Acceptance: preserve the active appearance's public HP/status/boosts/volatile state through an identity reveal, with explicit reconciliation of appearance history. Preserve uncertainty where justified without discarding observations that are still valid. Test a nonlethal damaging reveal, including prior status/boost evidence, and ensure later damage updates the revealed active identity.

### 4. [P2] Champions OTS drops public nature information

Location: `scripts/selfplay_reference_env.js:8–10`; related contract at `docs/selfplay/REFERENCE_ENV_V1.md:42–45` and exact-field assertion at `scripts/selfplay_reference_checks.js:50`.

The wrapper's sheet contains only species, item, ability and moves. The pinned engine's `sim/battle.ts:3184–3201` explicitly publishes nature for Champions formats, along with gender and level. The reproduction calls the engine's own `showOpenTeamSheets()` at preview and unpacks its public output: all six entries have a nature, while all six wrapper entries omit it.

This trains/evaluates OTS under a different information contract and unnecessarily widens nature-dependent stat uncertainty. Withholding allocation points/IVs remains appropriate; withholding public nature does not match this reference format.

Acceptance: derive or validate the canonical sheet against the pinned engine's public OTS representation, retaining nature and other public fields while excluding private allocations, roster order and selected four. Update the written contract and exact-field test. Add separate-reset tests showing that a publicly changed OTS nature changes the view while hidden allocation changes do not. Mutating private truth after a sheet was published need not change that frozen sheet; the existing snapshot invariance test is not a substitute for checking which fields are published initially.

## Verification and scope

- Independently reran the self-play suite: **93 passed in 27.60 seconds**, no skips.
- Attempted the six-file adjacent suite reported by P1b/P2, then retried with unbuffered output and a fresh basetemp. Both attempts stalled without pytest output and were interrupted; **the reported 83 adjacent passes were not independently reconfirmed in this review**. No failing assertion or traceback was returned, and the cause was not established.
- Replayed `tmp/selfplay-p2-reference-03`: **240 transitions and 16 final states verified**. Its envelope remains `cdeaa058e16d12d7b761fec48fc68eb69b15abcf6f84450ace049e2b4d765c2c`.
- Verified P1b's release envelope and all **24 artifact hashes**; verified the clean engine's complete **1,322-file** inventory.
- Loaded and validated all four corpora through their consumer boundary. Confirmed **1,250 train / 154 development / 397 final / 8 smoke** teams, with 969 / 98 / 119 / 8 families respectively.
- Confirmed all **563 original P1 teams** retain semantic IDs, splits and historical family aliases. Prior and diagnostic seal assignments remain in the registry; active teams contain no retired keys; the cross-split leakage check passes.
- Confirmed the **446 donor sets** are exactly the original P1 training donors. No holdout gameplay, outcome-based selection or training occurred during this review.

The successful tests and replay establish the covered behavior and reproducibility. They do not establish completeness of the public-state reducer. The four new cases expose gaps outside those checks; the OTS exact-field test currently enforces the incorrect restriction.

P1b substantially addresses the earlier training-diversity shortage. More scraping is not the immediate blocker. Temporal coverage and rare-mechanic coverage remain limitations already disclosed in the report. Keep the seals and frozen training-donor anchor when extending the corpus.

## Reproduction and handoff

Review probes and machine-readable evidence are in:

- `tmp/review_p1b_p2_cases.js`
- `tmp/p1b-p2-independent-review/reference-cases.json`
- `tmp/review_p1b_integrity.py`
- `tmp/p1b-p2-independent-review/p1b-integrity.json`

Run from the repository root:

```powershell
node tmp/review_p1b_p2_cases.js
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' tmp/review_p1b_integrity.py
```

The JavaScript probe currently asserts the observed bugs and exits successfully when they are reproduced. Convert these cases into tests asserting corrected behavior; do not mistake the diagnostic exit code for acceptance. The three battle-event cases use legal training/smoke teams and actual actions, with no fabricated log lines or hidden-state mutation. The OTS case compares two public projections at preview.

Fix the reducer and OTS contract, run the self-play and adjacent suites, and generate a **new** P2 release directory with fresh runtime hashes, fixtures and replay evidence. Preserve the existing P1b/P2 releases as immutable diagnostic history. Recheck hidden-information invariance so the fixes recover public knowledge without reading opponent truth. Broaden public-observation checks over the expanded mechanics inventory before using this layer to certify P3.

This review changed no runtime implementation, existing report, corpus or release manifest. It added only this review and temporary diagnostic artifacts. Keep the ignored `tmp` probes/evidence with the handoff if the next agent runs in another checkout.
