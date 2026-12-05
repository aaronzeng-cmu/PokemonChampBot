# P3l: guarded history omission arguments

Checkpoint: 2026-10-13 (client America/New_York date). **P3 remains incomplete;
training admission remains zero.** This implements the first concrete future-read
package recommended by `P3GK_REVIEW.md` for the unchanged two source teams.
It resolves 19 conditional reference decisions in nine argument groups; the
P3k ledger overlay still contains **176 unresolved keys**. It also repairs a newly reproduced Intimidate journal defect in an isolated
native fork. P2 runtime, original teams, corpus seals, admission flags and the
regulation setting remain unchanged.

The executable result is a source-bound partial omission certificate, domain
guards, full differential checker, counterfactual continuation runner, targeted
tests, measured diagnostic benchmark and release auditor. A declaration or lexical
inventory is not a semantic proof. Source arguments, guarded assumptions,
independent value comparisons, clone equality and bounded witnesses provide
different evidence. This package is not a formal proof of all reachable states
and cannot support admission by itself.

## Implementation and scope

`config/selfplay/history_omissions.json` states the concrete read paths,
overwrite/unreachable arguments, excluded consumers and remaining gates.
`src/doubles/selfplay/omissions.py` locates those bound core methods and rejects
unreviewed direct/getter callback dependencies. `scripts/build_selfplay_omission_proofs.py`
binds the exact native build, full reference engine tree, original cohort,
regulation configuration and resolved callback closure. The closure contains
**78 functions**, including selected moves,
abilities, items, source species, their supported Mega species/abilities,
status/volatile/terrain effects, format/rules and the resolved Champions Scripts
overrides. Mega closure is derived from all twelve source sets, including omitted
preview Pokemon; bring-four choices do not change the closure.

`scripts/selfplay_omission_state.js` validates the domain at entry and every
unpatched boundary. It requires exact original set signatures and move-slot/base
identities, expected current/base abilities and species, original items or
supported consumed Sash/Sitrus items, the selected status/volatile domain and
guarded field/event context. Transform, Illusion, added types, Tera, move
replacement, ability/item transfer and additional side/slot/pseudo-weather
effects reject. `knownType` must be true. The format and generation are bound;
the source arguments requiring generation >=7 reject earlier generations.
Unsupported cases reject; legal choices within the supported cohort are retained.

The read-path locator is deliberately lexical and bounded. It does not infer
alias semantics or prove the text explanations. The full engine hash, resolved
closure, executable guards and reviewed read paths fix the concrete version on
which those explanations depend. Transport serializers can copy histories; they
are not new mechanics consumers or actor observations. Current public
observation/action modules do not read these histories. Complete constructor
state and omitted preview behavior remain later gates.

The concrete decisions are:

- **move_history** — `pokemon.lastMoveEncore`, `pokemon.lastMoveUsed`, `pokemon.lastMoveTargetLoc`, `pokemon.moveThisTurn`. lastMoveEncore is written only for generation 2 in moveUsed; the bound generation is >=7. lastMoveUsed and moveThisTurn are assigned/cleared without a supported consumer. lastMoveTargetLoc is read by Side.chooseMove only after LockMove/SemiLockMove returns a move; no supported effect has those handlers and the volatile guard excludes locks. Current lastMove is separately retained/compared and is not omitted. Read paths: `pokemon.js:moveUsed`, `side.js:chooseMove`, `pokemon.js:getLockedMove`, `pokemon.js:getSemiLockedMove`, `battle.js:endTurn`.

- **move_results** — `pokemon.moveThisTurnResult`, `pokemon.moveLastTurnResult`. BattleActions.useMove overwrites moveThisTurnResult with undefined before its local oldMoveResult comparison; early runMove failures overwrite it. endTurn copies it to moveLastTurnResult then clears it. The resolved selected callbacks contain no read of either history, including after Mega writes moveThisTurnResult. Stomping Tantrum and similar history consumers are absent from the exact move domain. Read paths: `battle-actions.js:useMove`, `battle-actions.js:runMove`, `battle.js:endTurn`, `pokemon.js:formeChange`, `champions: pokemon.formeChange`.

- **boost_history** — `pokemon.statsRaisedThisTurn`, `pokemon.statsLoweredThisTurn`. Battle.boost writes these flags; endTurn/switchIn reset them. Selected Competitive consumes the current AfterEachBoost relay, not these flags. No selected callback reads them. Lash Out and Alluring Voice/Burning Jealousy consumers cannot enter through the guarded exact move sets. Stages themselves remain independently compared. Read paths: `battle.js:boost`, `battle.js:endTurn`, `battle-actions.js:switchIn`, `ability competitive.onAfterEachBoost`.

- **damage_history** — `pokemon.hurtThisTurn`, `pokemon.lastDamage`, `battle.lastDamage`. lastDamage fields are writes/resets in the supported core. Active hitStepMoveHitLoop reads hurtThisTurn only to decide whether to dispatch EmergencyExit. The bound effects have no on*EmergencyExit handler; events must remain null, side/slot/pseudo-weather handlers absent. Empty runEvent returns the same relay without randomness or persistent effects, so either branch is equivalent. Actual recoil uses move.totalDamage and current damage results, not these retained histories; those values remain checked by transitions/journals. Read paths: `battle-actions.js:runMove`, `battle-actions.js:hitStepMoveHitLoop`, `champions: actions.hitStepMoveHitLoop`, `battle.js:spreadDamage`, `battle.js:directDamage`, `battle.js:runEvent`.

- **attacked_history** — `pokemon.attackedBy`, `pokemon.timesAttacked`. gotAttacked and hitStepMoveHitLoop append/increment. endTurn gets the last attack only to set knownType true and ages/prunes records; the guard requires knownType already true and forbids Transform/Illusion/type changes. getLastDamagedBy has no core caller and no selected effect calls either attacked-history getter. timesAttacked is read by Transform copy (guarded out) and unselected Rage Fist, not a selected callback. HP, current types, active identity, damage and faint order remain retained/compared. Read paths: `pokemon.js:gotAttacked`, `pokemon.js:getLastAttackedBy`, `pokemon.js:getLastDamagedBy`, `pokemon.js:transformInto`, `battle.js:endTurn`, `champions: actions.hitStepMoveHitLoop`.

- **item_history** — `pokemon.lastItem`, `pokemon.usedItemThisTurn`. eatItem/useItem write these histories after eligibility checks based on the current item. Their ordinary/core consumers are reset/copy operations, with lastItem copying restricted to gen<=4 (excluded). Pickup/Harvest/Recycle/Belch consumers are absent from the exact effects. Current/original item and ateBerry stay independently compared; the omission does not remove consumed-item public knowledge. Item replacement/theft is guarded out. Read paths: `pokemon.js:eatItem`, `pokemon.js:useItem`, `battle-actions.js:switchIn`, `battle.js:endTurn`.

- **move_slot_used** — `move_slot.used`. deductPP writes used and switchIn resets it. getMoves/Side.chooseMove use PP/disabled and do not read used. Last Resort is the move-slot used consumer and is not in either exact team or callable by a selected effect. PP/maxPP/base-slot identity remain compared. Read paths: `pokemon.js:deductPP`, `battle-actions.js:switchIn`, `pokemon.js:getMoves`, `side.js:chooseMove`.

- **disable_cache** — `move_slot.disabled`, `move_slot.disabledSource`. Active ordinary-request disable caches are future-relevant and are not freely omitted: the guard requires the exact Fake Out normal form (activeMoveActions>0); native full requests/actors independently compare those legal choices. Only Fake Out has a resolved DisableMove handler. Non-Fake-Out caches must be false/empty. Bench Fake Out caches may retain either supported representation. switchIn can leave those caches stale, but interrupted requests contain only switches/passes, and already-queued actions were chosen earlier. Before any new ordinary move choice, Battle.endTurn clears all active caches and reruns DisableMove from retained activeMoveActions. Terminal has no continuation. This proof is limited to bench cache omission, not arbitrary active cache mutation. canZMove reads are excluded by the exact non-Z items and Mega-only legal mechanic; Dynamax cache branches are excluded by the volatile/format domain. Read paths: `battle.js:endTurn`, `battle-actions.js:switchIn`, `pokemon.js:getMoves`, `side.js:chooseMove`, `side.js:updateDisabledRequest`, `move fakeout.onDisableMove`.

- **known_type** — `pokemon.knownType`. Constructor/setSpecies set true. The supported permanent Mega forme path sets true; no selected effect changes type or uses Transform/Illusion. Guard requires knownType true. It is a guarded constant enabling the attackedBy proof, not a freely mutable history field. Read paths: `pokemon.js:constructor`, `pokemon.js:setSpecies`, `pokemon.js:transformInto`, `pokemon.js:setType`, `champions: pokemon.formeChange`, `battle.js:endTurn`.

In particular, the simulator method clearing/recomputing turn caches is
**`Battle.endTurn`**. Active Fake Out disable flags remain future-relevant:
ordinary active move requests require the exact `activeMoveActions > 0` form
and native requests/actors compare the resulting choices. Only the bench cache
is freely perturbed by the disable witness. `knownType` is a guarded constant,
not a freely mutable history. Current `lastMove`, HP, boosts, PP, item knowledge,
damage outcomes, faint order and the prior retained fields stay compared.

## Newly reproduced Intimidate cap defect and repair

The first complete fresh-schedule run with sealed P3k found one mismatch in
`p3l-fresh-111`: at turn 11, Intimidate hit one opponent with Attack already at
the lower cap. The reference emitted `-unboost ... atk 0`; native execution
omitted it. The old campaign recorded 255 complete games, 3,524 accepted boundaries
and this single journal mismatch. Its failed manifest and journal
reproduction remain at `tmp/selfplay-p3l-fresh-final-02/`; it is excluded from
passing totals. The case uses unchanged legal teams, original seeds/orders and
cap 200, with no trusted patch. It is now a permanent complete-game fixture in
`tests/fixtures/selfplay_journal/intimidate_cap.json`.

`scripts/build_selfplay_history.py` forks the immutable P3k build. Its only
runtime edit extends the existing primary/self-ability zero-change journal rule
to primary ability boosts, the category used by Intimidate. Actual stage changes,
numeric history, callback state, random draws and Competitive activation remain
unchanged; a zero decrease does not trigger Competitive. Secondary and self-move
cap messages remain silent. The old Rust fixture wrongly included Ability among
those silent categories; the new fork corrects it without editing the sealed
artifact. `tools/selfplay_general/history_repairs.rs` adds tests for a capped
Competitive target with no numeric/callback/random effect, and mixed capped/
uncapped targets retaining event order. The full legal reproduction compares
both journals, actors, retained state, chance and restored continuations.

The release auditor reconstructs every native Rust file from the sealed P3k
foundation using the two declared journal/test substitutions and one test-module
include, and checks the new regression module verbatim. All other native source
bytes/state declarations are preserved. The declaration closure stays 17 types /
131 struct fields. Every final campaign and witness runs against the repaired
fork; no failed case is removed or replaced. Earlier builds/releases stay intact.

## Differential and counterfactual evidence

`scripts/check_selfplay_omissions.py` and `scripts/selfplay_omission_oracle.js`
extend the sealed P3k checker/oracle. The release auditor reconstructs the oracle
from the unchanged P3k source and the five bounded omission hook insertions.
Reference mechanics and the existing coupling order are preserved. Every
inherited comparison remains: trusted projected state, side components, public
journals, full P2 DTOs, independent native/JS/Python actors, callbacks, retention,
partial future extension, globally ordered post-entry words, rewards, complete
raw native snapshot equality and restored continuations. Patched diagnostic
states keep the previous rejection behavior and receive no omission certificate.

Four final campaigns rerun **626 complete
diagnostic games / 8,617 boundaries**, zero errors.
They include 192 additional entry-only permutations from the original schedule.
Of these, 20 curated patched games / 287 boundaries retain narrower comparison
scope; the original full-export and metadata rejection checks remain. The other
unpatched games have 798 guarded entries and
8,330 guarded later boundaries, with
16,660 later full actor perspectives and matching restored
actors. All 8,617 boundaries compare projected state,
future/chance exports and snapshots. Original, curated and independent-review
numeric regression sequences match their sealed predecessors.

- `tmp/selfplay-p3l-original-final-03/run-manifest.json`: 64 complete diagnostic games / 911 boundaries; 256 guarded entries / 911 guarded boundaries; envelope `d69dd7b6fbdcb42036eb66ae3b2f29ed6df7a2beadd5479e91a5a65a544c4c37`; file SHA-256 `98aa556b9a5838ca166f1ac295d652e6c5ec7511b09cf171008ad1d3f1e9cf51`; numeric sequence `451572edb2dafadec3f21e13b05544506640ceb037885886f248beaa28e0899f`.

- `tmp/selfplay-p3l-curated-final-03/run-manifest.json`: 50 complete diagnostic games / 688 boundaries; 30 guarded entries / 401 guarded boundaries; envelope `569cb261344b226fdba128addcf34d3be5eb27dd47d068be7b57b9dba25d8a47`; file SHA-256 `88eefd32df561c53eace4f7f81059a18690bf400b5b5c4af9abf428b1d7ab816`; numeric sequence `1e33637fa20451524c99a1144787f4428dadeda832d86a01747dcc28e5513bef`.

- `tmp/selfplay-p3l-reviewgk-final-03/run-manifest.json`: 256 complete diagnostic games / 3,486 boundaries; 256 guarded entries / 3,486 guarded boundaries; envelope `d9e52cad0ac66cd77031b28ed28369fdc5d7fb6e9507952792b7d3969c9af76b`; file SHA-256 `5142d0bf53eddf3fcd4fc43541d7174cf759f25911e5ee942bdb16c28fe138db`; numeric sequence `adc57713a5d53834736df81fefa0304fff272017c17e7fbfd1da4665958cc140`.

- `tmp/selfplay-p3l-fresh-final-03/run-manifest.json`: 256 complete diagnostic games / 3,532 boundaries; 256 guarded entries / 3,532 guarded boundaries; envelope `f913ac34cbc157d368244124199cb6e0c97c70c3d3180274b60ff97cfafbacc2`; file SHA-256 `a762c8a744b240bc3d4212be87d572c3d83f3b4c304e0b4f8dd49c7ea41445b6`; numeric sequence `36dfeb26275201a8a4a4eceb5bedb64ea3daf7b570d2fa80dfe99dc77d4a4fdc`.

The new prospective schedule was fixed before implementation/outcomes in
`tmp/selfplay-p3l-start-01/fresh-schedule.json`: project RNG `2026101801`, 256 cases,
independent four-word 16-bit constructor seeds, 32-bit gameplay seeds, all four
team pairings, CTS/OTS, roster permutations, ordered bring-four and cap 200.
Schedule SHA-256:
`4b17c6aebef17f24e02dcc9d4303dfc83106df67ef1284da6c342da0d14c4307`.
All 256 fresh games complete / 3,532 boundaries.
These seed values and schedules are project defaults, not author disclosures or
date encodings. Four-campaign unique post-entry words: **96,618**;
prefix comparisons: 130,916. Repeated prefixes are not new
independent draws. This is coupled parity, not a distribution certificate.

`scripts/check_selfplay_omission_witnesses.py` runs eight fresh full games and
seven existing legal journal-repair prefixes as a basis, then repeats them with
each of eight history groups and the combined profile. This gives **80 complete
diagnostic executions plus 70 legal prefixes / 1,590 boundaries**,
with **49,454 counterfactual assignments**,
zero errors and identical corresponding reference semantics/native sequences.
Mutations occur at entry and every boundary before continuation. They include
alternating move/result/damage/item histories, attacker records with actual
Pokemon references, stat flags, move-slot usage and supported bench Fake Out
caches. No patch, substituted team or unsupported effect is admitted. The
seven-prefix suite covers the earlier four journal findings; prefixes are
explicitly labelled and are never counted as complete games.

- `moves`: 5,084 counterfactual assignments; reference and native continuation sequences equal.
- `results`: 2,579 counterfactual assignments; reference and native continuation sequences equal.
- `boosts`: 2,784 counterfactual assignments; reference and native continuation sequences equal.
- `damage`: 2,538 counterfactual assignments; reference and native continuation sequences equal.
- `attacked`: 2,755 counterfactual assignments; reference and native continuation sequences equal.
- `items`: 2,783 counterfactual assignments; reference and native continuation sequences equal.
- `slot_used`: 5,568 counterfactual assignments; reference and native continuation sequences equal.
- `bench_disable`: 636 counterfactual assignments; reference and native continuation sequences equal.
- `combined`: 24,727 counterfactual assignments; reference and native continuation sequences equal.

Reference witness comparison removes only case IDs, explicit witness metadata,
diagnostic random-trace stacks and exact numeric wall-clock log lines matching
`\|t:\|\d+`. Battle messages, journals, actor data, HP, move identity, reward,
state and random words are unchanged and compared. A targeted regression checks
that HP/move/word changes still fail equality. This logging timestamp exclusion
does not filter public events. Combined counterfactuals are bounded supporting
evidence; they do not prove arbitrary values or exhaustive reachability.

Witness manifest `tmp/selfplay-p3l-witnesses-final-03/run-manifest.json`: envelope
`f37fe6ae454b116e145d6be9131ee3466f6952b09076719e108bedfea30bd7dd`; file SHA-256 `9b2c19c6cc787c525c6ab5c95ef66b18b525f4a742801e4ea31ef838b949bfd5`.

## Tests and integrity

**579 Python tests pass, zero skips: 496 self-play + 83 adjacent.** The 34 new
tests check source arguments/dependency drift, new unsupported readers/handlers,
domain rejection, nonvacuous current-view invariance for the nine witness
profiles, certificate tampering, narrow timestamp normalization, the bounded native delta
and the newly discovered complete legal Intimidate reproduction. The adjacent
suite uses its established authorized offline outside-sandbox route for native
imports. **62 Rust executions / 54 distinct tests** are checked by
the final auditor: 50 repaired P3l, ten dispatcher and two P3a, with eight overlapping
foundation tests. P2 replay checks **240 transitions / 16 final states**.
The historical P3a 64-game / 1,906-boundary campaign is preserved as sealed
evidence and is not rerun in this checkpoint. The new isolated native build is bound to its unchanged sealed P3k foundation;
compiler, linker and native test commands are recorded in its manifest artifacts.

The release auditor verifies eighteen prior release envelopes/artifact lists,
all eight sealed P3k campaign artifact sets, both pinned engine inventories
(1,322 and 1,741 files), eighteen P2 runtime files and the exact unchanged P3k
foundation and bounded new native edit. Four diagnostic campaigns and the focused witnesses are newly executed;
the other historical executions are artifact-verified. Whole-workspace
preservation checks bind 2,892 starting source files: **2,890 unaffected files**,
fourteen additions and two documentation prefixes retaining their complete prior
contents byte-for-byte as suffixes. Corpus splits/donors, original teams,
`config/regulation.py`, helper/live behavior and unrelated dirty work remain
unchanged. No commit was made.

The interrupted first final-run attempt has no valid final campaign evidence;
its incomplete/invalid outputs are preserved and excluded. Recovered validation
uses fresh `final-03` campaigns/witnesses and XMLs after the reproduced repair.
The `final-02` runs and earlier certificate are preserved as preliminary/failing
evidence. The prospective schedule and original source teams are unchanged; the
new native build and certificate are explicitly rebound. Development, preliminary
and interrupted attempts do not increase the reported final passing counts.

## Measured diagnostic throughput and strength

After all final campaign groups and Python tests finish, one warmup and three
timed sequential CPU repetitions execute the original 64 complete games / 911
boundaries. Timed seconds: 19.605465299999196, 20.548694900000555, 22.33944479999991.
Median **3.114553 diagnostic games/s**,
**44.333716 boundaries/s**. All three timing
sequence hashes equal `815a4f254590227a03d13106296a4d3c98c5d80042be647f6b3396ec3298e26d`.
Hardware/interpreter information and exact run scope are bound in the benchmark
manifest; external host activity and affinity are not controlled. Final Rust/P2
integrity replay follows timing.

Included: original set encoding and constructor RNG, native preview/entry,
complete native DTOs/actors for both sides at entry and every later boundary,
native retention checks, callback/future/ordered post-entry chance exports,
trusted projection, side components, full journal prefixes, JSON/NumPy transfer,
reference equality, rewards and sequence hashing. Excluded: source certification
and reference omission guards, build/load/reference generation/file I/O, full
raw Debug state, snapshots, independent Python encoder and policy inference.
This measures the diagnostic export/check workload. Intended training throughput,
matched speedup and playing strength remain **unmeasured**. No policy is trained
or evaluated. Existing search foundations are not performance replication.

## Exact manifests and reproduction

Use the `PokemonChampBot` Python 3.11 environment from the repository root.
`tmp/selfplay-p3l-start-01/validation-invocations.json` stores exact argument
arrays, environments, execution groups and the interrupted-attempt exclusion.
`run-validation.py` records each command's exit/stdout/stderr; `campaigns.py`
runs the declared original/curated/review group sequentially, alongside the
fresh and witness groups. Tests overlap diagnostic groups; timing starts only
after they finish. Individual manifests bind exact oracle commands and sources.
The release auditor freezes this report, both continuation prefixes and all new
code/tests, with evidence paths/hashes and the report-generation script.

Unchanged foundation `tmp/selfplay-p3k-build-final-01/build-manifest.json`:
envelope `df41e1a179d7ad0f4d70aba1bad0cb157f63f8e62552f5046a1c09e92de527a8`;
file SHA-256 `6e692aec4f089e904fe87398adc06853c1f243561c3ae1b6558e4211e8d0f700`.
Repaired native build `tmp/selfplay-p3l-build-final-01/build-manifest.json`:
envelope `71f914f46d74659d8164b082733a2b81899e701adc882905f22631fc3c95de3a`; file SHA-256 `a45d930b47316a4c680da225a57a6234e4410622736d7b6d888d2603b8f3f0d2`.
Partial certificate `tmp/selfplay-p3l-proof-final-02/run-manifest.json`:
envelope `d7961cc9bf9fc22dedc87e1f3c5ce370f25fd15d0b07c8a4215b10ef44ebc717`; file SHA-256 `c88b81d7026e00ca55c2cfa909e958a9276c6c680094bead2358360876acc317`.
Benchmark `tmp/selfplay-p3l-benchmark-01/run-manifest.json`:
envelope `d09cfafc6241a17752048cb93b503cbeaf6da9e42d64775752f3fefc939891bc`; file SHA-256 `7dd8456998d5856f6a6576f155fc1dee0368556482d3483018bf23647edadfeb`.
Final release: `tmp/selfplay-p3l-release-01/run-manifest.json`, sealed by
`scripts/audit_selfplay_omissions.py`. The release manifest carries its own
envelope hash and binds this report, avoiding a self-referential report hash.

Always choose fresh output directories. For example:

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/build_selfplay_history.py --out tmp/selfplay-p3l-build-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/build_selfplay_omission_proofs.py --out tmp/selfplay-p3l-proof-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/check_selfplay_omissions.py --build tmp/selfplay-p3l-build-final-01/build-manifest.json --certificate tmp/selfplay-p3l-proof-final-02/run-manifest.json --schedule tmp/selfplay-p3l-start-01/fresh-schedule.json --out tmp/selfplay-p3l-check-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/check_selfplay_omission_witnesses.py --out tmp/selfplay-p3l-witness-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/benchmark_selfplay_omissions.py --run tmp/selfplay-p3l-original-final-03/run-manifest.json --out tmp/selfplay-p3l-benchmark-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/audit_selfplay_omissions.py --out tmp/selfplay-p3l-release-rerun-01
```

## Continuation and milestone review

This completes the bounded history package, with **176 reference keys still
unresolved**. Next close switch/request/control flags and Battle event/action
context, including current last-move control state. Trace each supported future
reader and transitive callback; independently retain/compare values where safe
omission fails. Cover constructor and omitted preview state without narrowing
legal team/order choices. Preserve this certificate, guards and witness suite.

Then complete constructor/entry chance consumption, semantic draw roles and
bounds, and predeclared distribution/interaction checks for order, accuracy,
critical hits, damage, secondary effects, statuses and Protect. Repeated
prefixes cannot be treated as independent samples. Freeze the complete supported
contract, then run the unchanged **at least 1,000 complete games and 100,000
checked boundaries**, zero mismatches/unexplained exits, with mechanic coverage,
stochastic gates and an exact-team/opponent-pool/build/reference certificate.
These 706
complete diagnostic executions plus 70 prefixes are not
admission games; **admitted teams, families, games and boundaries are all zero**.
Do not lower thresholds or remove legal moves, items, Mega, switching or
Struggle. Only after admission expand training-family diversity and start P4.

All omission arguments, guard/state layout, coupling schedules and diagnostic
choices here are project defaults, separate from disclosed mikumiku37 details
in `docs/SELF_PLAY_REPLICATION.md`. That dossier does not disclose this
implementation. No paid compute budget, training, public ladder play, deployment
or emulator input is authorized or started. Keep the helper clean-build pause,
offline scope and regulation single switch. **Requested milestone review stop.**
