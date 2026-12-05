# P3m: independent switch/request control and conditional arguments

Checkpoint: 2026-10-13 (client America/New_York date). **P3 is incomplete and
training admission remains zero.** The unchanged two source teams now have
independent native control exports, value comparisons, guarded boundary constants
and focused reset/overwrite/history witnesses. Forty additional reference-key
decisions are recorded; **136 keys remain unresolved** in the new overlay.
The nineteen P3l decisions and all earlier releases remain preserved.

The forty decisions comprise **15 independently compared values, 15 guarded
boundary constants and ten conditional omission/reset/overwrite decisions**.
They are not forty freely omitted values. Source arguments, exact version/closure
bindings, value comparisons, snapshot equality, guards and counterfactual
continuations provide different evidence. This is a partial exact-cohort contract,
not a formal or exhaustive proof of all future behavior, a chance certificate or
training admission. No new correctness defect reproduced in the final tested domain.

## Executable implementation

`tools/selfplay_general/control.rs` implements a trusted read-only control
projection. `src/doubles/selfplay/control.py` exposes it through
`NativeControlPool.control_trusted`; the new extension is required explicitly.
It is separate from learner DTOs/actors and never feeds a policy. The native
fork is built by `scripts/build_selfplay_control.py` from immutable P3l. The only
existing native edits extend the trusted JSON dispatch from kinds 0–4 to 0–5;
the new module reads retained state and constructs an owned JSON value.
Existing battle execution, RNG, actor exports and snapshots are unchanged.
The persistent declaration closure remains **17 types / 131 struct fields**.
The final auditor reconstructs every Rust file from that bounded transformation
and verifies unchanged native/static metadata bytes and the new module verbatim.

`config/selfplay/control_contract.json` records seven concrete argument groups.
`src/doubles/selfplay/control_contract.py` checks their source bindings and drift
sites. The old P3l history certificate still binds its original P3l foundation;
the new fork explicitly references both. The resulting `reference-decisions.json`
overlay records 40 new decisions and 136 unresolved keys without rewriting old
ledgers or certificates. Lexical occurrence locations are drift evidence only;
the read/write reasoning appears below and in the source contract.

The selected resolved closure still contains **78
functions**. An additional **18 species-ability probe
definitions** are bound, including alternate abilities not currently held.
The pinned endTurn code probes such abilities for FoeMaybeTrapPokemon; all have
no such callback. This closes that specific alternate-ability dependency for
these source species and their supported Mega forms. Unsupported callbacks,
trapping, temporary form changes, source replacement and event/choice contexts
reject. It supplies no support for arbitrary future teams or abilities.

Important control distinctions:

- Active `switchFlag` and `skipBeforeSwitchOutEventFlag` are independently
  compared. The latter also controls an Update pass, which can affect callback
  execution and random draws. They are never freely perturbed for active Pokemon.
- A fainted reserve can retain stale switch flags after replacement. Both
  projections explicitly use null for those two values under the exact no-revival
  argument. Active faint flags stay compared; living reserves must have false
  flags. Revival, Baton Pass and callable replacement moves remain unsupported.
- `speedOrder` is relevant during SwitchIn. runSwitch computes and overwrites it
  before SwitchIn handlers; earlier BeforeSwitchIn handlers are absent and
  explicitly rejected. Only the retained boundary permutation is perturbed.
- Side.choose reads `cantUndo` before clearChoice. That flag stays false and
  unchanged. Required-side actions/counts/sets/mechanic flags are reset before
  command use; waiting-side actions would be committed directly and must stay
  empty. The proof applies to the accepted atomic ReferenceBattle facade, with
  unchanged raw requests, not partial submissions or undo/cancel transports.
- Constructor cancellation support starts false, but the bound Cancel Mod
  onBegin sets it true before entry. The post-entry guard requires true. Event
  and active-move context must be back at their exact defaults after synchronous
  accepted execution unwinds. Their values inside callbacks remain meaningful.

The detailed arguments are:

- **retained_control / independent_control_value_with_source_normal_form**: `battle.requestState`, `battle.turn`, `battle.midTurn`, `battle.started`, `battle.ended`, `battle.winner`, `pokemon.switchFlag`, `pokemon.skipBeforeSwitchOutEventFlag`, `pokemon.faintQueued`, `pokemon.isActive`, `pokemon.isStarted`, `pokemon.fainted`, `pokemon.activeTurns`, `pokemon.activeMoveActions`, `pokemon.lastMove`. These future-read values are retained or derived from native retained state and independently compared, not freely omitted. Native phase maps ordinary, pivot/replacement and terminal to raw Battle requestState; turn, winner and midTurn match the reference. Pokemon activity/started/faint flags, activeTurns and activeMoveActions match retained roster/callback/history state. Current Pokemon.lastMove ID is compared; core selected reads use ID, whole-Move consumers (Instruct/Copycat/etc), gen4 switch copying and replacement moves are excluded by the exact source closure. Active switchFlag is compared as false/true/partingshot; only Parting Shot can create a living pivot in this cohort, so its sourceEffect is determined, while faint replacement uses true. skipBeforeSwitchOutEventFlag controls both BeforeSwitchOut and an Update pass (including callback draws), so living active values must match the native forced living pivot. Living reserves must have both flags false. Fainted reserve flags can remain stale after replacement: they are explicitly null in both diagnostic projections and may only be omitted because no Revival Blessing, healing-wish revival or callable replacement move can re-enter them. Active faint flags are never normalized. faintQueued equals processed native public_fainted at a quiescent boundary because pending faintQueue is empty and revival is absent. Read paths: `battle.js:makeRequest/clearRequest/turnLoop/runAction/faintMessages/checkFainted/win`, `battle-actions.js:switchIn/runSwitch/runMove`, `pokemon.js:faint/moveUsed/clearVolatile`, `side.js:chooseSwitch/choosePass/commitChoices`, `native: control.rs and retained lifecycle state`.

- **event_context / source_bound_guarded_boundary_constant**: `battle.effect`, `battle.effectState`, `battle.event`, `battle.events`, `battle.activeMove`, `battle.activePokemon`, `battle.activeTarget`, `battle.supportCancel`. These are guarded boundary constants, not arbitrary mutable context. Constructor initializes empty effect/event, effectState id empty/effectOrder zero, null active move/Pokemon/target, null registered events and supportCancel false; the bound Cancel Mod onBegin then sets supportCancel true before the entry boundary (the required guarded value). singleEvent/runEvent save and restore parent effect/effectState/event on accepted synchronous execution. runAction clears active move context before faint/switch decisions; residual clears it before callbacks. New runMove sets its own context. The accepted ReferenceBattle atomic step returns only after those calls unwind; corrections restore a trusted snapshot and are not successful continuations. Explicit guards require all defaults plus eventDepth zero/faintQueue empty. Unsupported injected listeners, active context, undo/partial-choice transport or exceptions cannot enter the certified boundary domain. These fields remain essential inside callbacks; their mid-action values are not claimed irrelevant. Read paths: `battle.js:constructor/singleEvent/runEvent/setActiveMove/clearActiveMove/runAction/turnLoop; rules.cancelmod.onBegin`, `side.js:choose/clearChoice`, `ReferenceBattle.step accepted atomic facade`.

- **pokemon_constants / source_bound_guarded_boundary_constant**: `pokemon.trapped`, `pokemon.maybeTrapped`, `pokemon.maybeDisabled`, `pokemon.subFainted`, `pokemon.formeRegression`, `pokemon.illusion`, `pokemon.transformed`. All seven values are explicitly guarded at their constructor defaults (false, except null subFainted and illusion). No supported effect traps, hides Disable, creates Substitute, Illusion or Transform. endTurn resets trapping and maybeDisabled before querying the exact effect closure. Its alternative-ability FoeMaybeTrapPokemon probes are separately bound for every base/Mega species ability, including abilities not currently held; all have no such callback. Only Fake Out has DisableMove and it sets a move-slot cache, not maybeDisabled. subFainted's core true write is the excluded gen1 Substitute/recoil path; Revival Blessing is excluded. The Champions permanent Mega path always has an Item source and cannot set formeRegression; source-free/temporary form changes and ability/move replacements are excluded by the original-set/species guards. These are conditional constants, not support for arbitrary teams. Read paths: `pokemon.js:constructor/tryTrap/getMoveRequestData/transformInto/formeChange`, `battle.js:endTurn/directDamage/faintMessages`, `champions: pokemon.formeChange`, `bound alternate-species ability onFoeMaybeTrapPokemon definitions`.

- **switch_history / source_bound_control_omission**: `pokemon.draggedIn`, `pokemon.newlySwitched`, `pokemon.previouslySwitchedIn`. previouslySwitchedIn is incremented by switchIn but has no core reader or selected callback consumer. draggedIn is written only by a gen2 drag and cleared by runSwitch; gen>=7 and the no-drag exact move closure exclude old-generation consumers. newlySwitched is written by clearVolatile and reset by endTurn; selected callbacks contain no reader. Pursuit/Instruct/After You/Quash and other queue-history consumers are absent. Stale fainted-reserve switch flags are perturbed in this witness too, under the separately stated no-revival argument; active or living-reserve control flags are not mutated. Read paths: `battle-actions.js:switchIn/runSwitch`, `pokemon.js:constructor/clearVolatile`, `champions: pokemon.clearVolatile`, `battle.js:endTurn`.

- **global_history / source_bound_control_omission**: `battle.lastMove`, `battle.lastSuccessfulMoveThisTurn`, `battle.quickClawRoll`, `side.lastMove`, `side.lastEnemyMove`. Global Battle.lastMove is written by clearActiveMove, with no supported core read; do not confuse it with independently compared Pokemon.lastMove. Side.lastMove is written by gen1 commitChoices, and lastEnemyMove only by old-gen scripts; this bound generation excludes those consumers. lastSuccessfulMoveThisTurn is written after runMove and reset at endTurn; Fusion Bolt/Flare consumers are absent from selected/callable moves. quickClawRoll is written/read in old-generation Quick Claw paths only; the exact items and gen>=7 exclude them. The bound selected closure has no reader of these histories. Counterfactual Move objects use real Dex definitions, and booleans/IDs retain their types. Read paths: `battle.js:constructor/clearActiveMove/endTurn`, `battle-actions.js:runMove`, `side.js:constructor/commitChoices`, `resolved selected callback closure`.

- **entry_order / source_bound_overwrite_before_read**: `battle.speedOrder`. speedOrder is future-relevant inside SwitchIn callback priority resolution. BattleActions.runSwitch obtains and speed-sorts all four active positions, then overwrites speedOrder before fieldEvent SwitchIn; native entry ordering and post-entry random draws are independently checked. BeforeSwitchIn occurs earlier in switchIn and could read the old order, but no resolved selected effect has an on*BeforeSwitchIn handler (explicitly rejected). The sole core reader is resolvePriority for callback names ending SwitchIn. Therefore the retained boundary permutation may differ until that overwrite, without changing continuation. This is not permission to alter the newly computed order or skip tie draws. Read paths: `battle-actions.js:runSwitch/switchIn`, `battle.js:resolvePriority/findEventHandlers/fieldEvent`.

- **choice_reset / source_bound_atomic_choice_reset**: `side.choice`. The accepted atomic ReferenceBattle facade validates complete joint choices from unchanged actor DTOs, then calls Side.choose on every required side before allChoicesDone/commitChoices. Side.choose reads requestState and cantUndo BEFORE clearChoice; cantUndo therefore must be false and is never perturbed. clearChoice overwrites actions, errors, forced counts, switchIns and mechanic flags before command interpretation. Non-required waiting sides are not chosen and their actions would be committed directly, so their actions/switchIns/forced counts must remain empty/zero and are never perturbed. makeRequest clears all choices and Side.isChoiceDone may prefill legal passes; this does not alter the reset argument. Terminal has no continuation. Raw activeRequest is unchanged and remains unresolved; this argument does not admit partial client submissions, cancel/undo or corrected choices. Read paths: `side.js:choose/clearChoice/isChoiceDone/commitChoices`, `battle.js:makeRequest/clearRequest/allChoicesDone/commitChoices`, `scripts/selfplay_reference_env.js:ReferenceBattle.step`, `scripts/selfplay_actions.js:request/command`.

## Final correctness evidence

`scripts/check_selfplay_control.py` and `scripts/selfplay_control_oracle.js`
extend the sealed P3l diagnostic paths with five oracle insertions and fourteen
recorded checker substitutions. The final auditor reconstructs those complete
files from `diagnostic-fork-edits.json`; the authoring script and exact edit
record are bound by the release. Existing reference mechanics and random
coupling code are preserved. New guards/optional counterfactuals are explicit.
Every inherited comparison remains: trusted numeric projection, side components,
public journals, complete P2 DTOs, independent native/JS/Python actors, retention,
callback/effect/queue metadata, partial future extension, ordered post-entry
words, rewards, complete raw native snapshot equality and restored continuations.
Control values are compared again on the restored native continuation.

Four final campaigns pass **626 complete
diagnostic games / 8,513 boundaries**, zero errors,
plus 192 entry-only cases from the original schedule. Twenty curated patched
games / 287 boundaries retain narrower scope: their control, retention, journal
and full actor exports reject as declared. There are 798
unpatched control entries, 8,226 later control
boundaries and 16,452 full later actor perspectives,
with matching restored actors. All 8,513 boundaries
compare the inherited projected state, future/chance and snapshots.
Original, curated and prior-fresh numeric sequences match immutable P3l results.

Control coverage counts are checked-state instances, not independent games or
stochastic samples: 136 living pivot states,
1,919 replacement states,
1,900 nonterminal waiting-side instances,
6,622 states with fainted reserves, and
606 unpatched terminal states.

- `tmp/selfplay-p3m-original-final-01/run-manifest.json`: 64 complete diagnostic games / 911 boundaries; 256 control entries / 911 later control boundaries; envelope `862b8e19b58e59a6d6f77c99635ea70351249094e06d35d52f54b5f7d761ae7c`; file SHA-256 `bdd6b2805cc366874dea92dabec86d4b6898c3c741a2adf9231ff6fa62ee6d25`; numeric sequence `451572edb2dafadec3f21e13b05544506640ceb037885886f248beaa28e0899f`.

- `tmp/selfplay-p3m-curated-final-01/run-manifest.json`: 50 complete diagnostic games / 688 boundaries; 30 control entries / 401 later control boundaries; envelope `7a1a0316375ef3f03304c6d7feddde98bdade27c76f2f338bc5d8e21c164ea79`; file SHA-256 `c4f69e1bc516f8774222320f1e55bc14c4d16a39b0a516a5c6874425ee4f7515`; numeric sequence `1e33637fa20451524c99a1144787f4428dadeda832d86a01747dcc28e5513bef`.

- `tmp/selfplay-p3m-priorfresh-final-01/run-manifest.json`: 256 complete diagnostic games / 3,532 boundaries; 256 control entries / 3,532 later control boundaries; envelope `6e8c5ed1693967762780e91815b1ea0d4ad7fea05f63aa70f4d55a8af65394a6`; file SHA-256 `a71e543d8cbcc777b8cd13260d0e0c1134e41cb50498f648da7c07b2c909d3fa`; numeric sequence `36dfeb26275201a8a4a4eceb5bedb64ea3daf7b570d2fa80dfe99dc77d4a4fdc`.

- `tmp/selfplay-p3m-fresh-final-01/run-manifest.json`: 256 complete diagnostic games / 3,382 boundaries; 256 control entries / 3,382 later control boundaries; envelope `3b282fc23e5b1b9cb8023e9feddeea2ae27f007b0b66927367a23b717b7b31df`; file SHA-256 `d3431bf1c51765d220281791bc42d5bab5cbba442e5718974c7feacebf095539`; numeric sequence `deeae07fc4e9f3329ea62a139957f0ab3902fc45483f50cb3699559fd796e4b6`.

The fresh schedule was fixed before edits/outcomes in
`tmp/selfplay-p3m-start-01/fresh-schedule.json`: project RNG `2026101901`, 256
cases, independent four-word 16-bit constructor seeds, 32-bit gameplay seeds,
all four team pairings, CTS/OTS, roster permutations and ordered bring-four,
cap 200. SHA-256:
`c177e9833dc9f79cf2dfc456bb672c132d3f1c93e96488a63f0cf851bf362c45`.
All 256 new games complete / 3,382 boundaries.
This RNG value is a project default, not a date or author setting. Four-campaign
unique post-entry words: 95,980; prefix comparisons:
130,219. Repeated prefixes are not independent samples.
Constructor/entry consumption, semantic draw roles/bounds and probability
distributions are still unverified admission gates.

`scripts/check_selfplay_control_witnesses.py` uses the first eight prospective
games, one unchanged full pivot game selected from the first pivot in the sealed
P3l original schedule (case 0, selected before P3m witness outcomes), and seven
legal journal-repair prefixes. It repeats this basis with four individual
profiles and their combination. **54 complete diagnostic executions plus 42
legal prefixes / 1,032 boundaries** pass, with **17,012 counterfactual
assignments**, identical corresponding full reference semantics/native sequences
and no errors. Mutations occur at entry and every boundary before continuation.
The living-pivot basis requirement is executable; no prospective game is removed,
substituted or relabelled complete after truncation.

- `switch_history`: 5,155 counterfactual assignments; reference semantics and native continuation sequences equal.
- `global_history`: 1,249 counterfactual assignments; reference semantics and native continuation sequences equal.
- `entry_order`: 188 counterfactual assignments; reference semantics and native continuation sequences equal.
- `choice_reset`: 1,914 counterfactual assignments; reference semantics and native continuation sequences equal.
- `combined`: 8,506 counterfactual assignments; reference semantics and native continuation sequences equal.

Only case IDs, explicit omission/control witness metadata, diagnostic trace
stacks and exact numeric wall-clock log stamps are removed by witness semantic
comparison. Actual control values, messages, journals, moves, HP, actors,
rewards and random words stay compared. A new regression verifies that changing
an actual control value changes equality. These finite witnesses support the
source arguments; they do not certify arbitrary values or exhaustive reachability.
Witness manifest `tmp/selfplay-p3m-witnesses-final-01/run-manifest.json`: envelope
`72890e5376250f948f1aa8e3165663bc24a53979f9992c74d746539cf64f6917`; file SHA-256 `4319ea487e0e03d581c1133d705dbf771bd0ddf2cdd8baa4de946f12759f746a`.

## Tests and preservation

**624 Python tests pass, zero skips: 541 self-play + 83 adjacent.** The 45 new
tests cover the partial ledger and native source delta, eight dependency/argument
drift cases, eighteen rejected contexts, nine independently observable control
mutations, five nonvacuous current-view witness profiles and baseline equality,
semantic normalization and rejection of the old API without the new extension.
Adjacent tests use the established authorized offline outside-sandbox route for
native imports. The final audit checks **65 Rust executions / 57 distinct
tests**: 53 in the new combined build, ten dispatcher and two P3a, with eight
overlapping foundation tests. New Rust tests verify read-only exports, invalid
history/pending-faint rejection, clone ownership and explicit absent reserve flags.
P2 replay checks **240 transitions / 16 final states**. The historical P3a
64-game / 1,906-boundary campaign is artifact-preserved, not rerun this checkpoint.

The release verifies nineteen prior release artifact/envelope sets, twelve old
P3k/P3l campaign artifact sets, both pinned engine inventories (1,322 and 1,741
files), eighteen P2 runtime files, exact foundations, source bindings, the fixed
schedule, tests, regression sequences and benchmark. Four main campaigns and
the focused witnesses are newly executed; other historical executions are
artifact-verified. Source preservation binds 2,906 starting files: **2,904
unaffected files**, fourteen additions and two documentation prefixes retaining
their entire prior bytes as suffixes. Teams, corpus splits/training-only donors,
regulation, helper/live code and unrelated uncommitted work remain unchanged.
Development artifacts do not increase final passing totals. No commit was made.

## Measured diagnostic throughput and strength

After all final campaign groups and Python tests finish, one warmup and three
timed sequential CPU repetitions execute the original 64 games / 911 boundaries.
Timed seconds: 19.76311270000042, 18.998911200000293, 19.360658699999476.
Median **3.305673 diagnostic games/s**,
**47.054184 boundaries/s**. Each timing sequence
equals `6d48b5b85312687579534873bc0a983fcc8fb79b31bd2aa9a399b96b343b7666`. Its hashing includes the new
control values. Hardware/interpreter details and exact scope are in the manifest;
external host activity and affinity are not controlled. Final P2/Rust integrity
verification follows timing.

Included: original set encoding and constructor RNG, native preview/entry,
complete native DTOs/actors for both sides at entry and later boundaries, control
export/equality/hashing, retention checks, callback/future/ordered post-entry
chance, trusted projection, side components, full public journal prefixes,
JSON/NumPy transfer, reference equality, rewards and hashing. Excluded: source
certification and reference-side control/omission guards, build/load/reference
generation/file I/O, complete raw Debug state, snapshots, independent Python
encoder and policy inference. Intended training-system throughput, matched
engine speedup and playing strength remain **unmeasured**. No policy was trained
or evaluated. Existing search foundations are not performance replication.

## Exact manifests and reproduction

Use `C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe` from the repository
root. `tmp/selfplay-p3m-start-01/validation-invocations.json` records exact argument
arrays, environments and execution grouping. `run-validation.py` records command
results; `campaigns.py` runs original/curated/prior-fresh sequentially alongside
fresh and witnesses. Tests overlap diagnostic groups. Timing starts after all
groups finish. Compiler/linker/test/domain/oracle commands are bound in the
individual manifests; `config-authoring.py`, `author-forks.py` and their exact
edit record are also bound by the release.

New build `tmp/selfplay-p3m-build-final-01/build-manifest.json`: envelope
`fabbf936dd267dae40f69a07a61207dc872de63965f9a787698d8695ffab3350`; file SHA-256 `5e281124cbc930958373076989aa39111aafb5d007d3033a4e9d687bdbb93f52`.
Unchanged P3l foundation: `tmp/selfplay-p3l-build-final-01/build-manifest.json`,
file SHA-256 `a45d930b47316a4c680da225a57a6234e4410622736d7b6d888d2603b8f3f0d2`.
Unchanged history certificate: `tmp/selfplay-p3l-proof-final-02/run-manifest.json`,
file SHA-256 `c88b81d7026e00ca55c2cfa909e958a9276c6c680094bead2358360876acc317`.
Benchmark `tmp/selfplay-p3m-benchmark-01/run-manifest.json`: envelope
`915e4017e0898aae263d98423b29c65f7298bec2adc4594e9d30234d52ac9efc`; file SHA-256 `087a806b7f4492604925816ef48ee48dede5a2c62f60c430be69d69697073e14`.
Release: `tmp/selfplay-p3m-release-01/run-manifest.json`, sealed by
`scripts/audit_selfplay_control.py`. The release binds this report and its own
envelope avoids a self-referential report hash.

Choose fresh directories for every rerun:

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/build_selfplay_control.py --out tmp/selfplay-p3m-build-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/check_selfplay_control.py --build tmp/selfplay-p3m-build-final-01/build-manifest.json --schedule tmp/selfplay-p3m-start-01/fresh-schedule.json --out tmp/selfplay-p3m-check-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/check_selfplay_control_witnesses.py --out tmp/selfplay-p3m-witnesses-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/benchmark_selfplay_control.py --run tmp/selfplay-p3m-original-final-01/run-manifest.json --out tmp/selfplay-p3m-benchmark-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/audit_selfplay_control.py --out tmp/selfplay-p3m-release-rerun-01
```

## Continuation and milestone review

This completes the bounded switch/request control package; **136 reference keys
remain unresolved**. Next close raw activeRequest/remaining input transport and
logging context (including lastMoveLine), constructor/static identities and
omitted preview state. Trace supported readers and transitive dependencies;
retain independently compared values where omission fails. Preserve the current
source arguments, critical active control checks, null-only fainted-reserve
normalization, closure/trapping probes and all continuation witnesses.

Then complete constructor/entry chance consumption, semantic role/bound traces
and predeclared distribution/combined-interaction checks for order, accuracy,
critical hits, damage rolls, secondary effects, status and Protect. Freeze the
complete supported contract and run unchanged admission thresholds: at least
1,000 complete games and 100,000 checked boundaries, zero mismatches or
unexplained exits, mechanic coverage, stochastic gates and an exact-team/opponent-
pool/build/reference certificate. The 680
complete diagnostic executions and 42 prefixes here are not admission games.
**Admitted teams, families, games and boundaries all remain zero.** Keep legal
choices, moves, items, Mega, switching and Struggle; do not lower thresholds.
Only after admission expand training-family diversity and start P4.

These source arguments, state/protocol choices, schedules, guards and diagnostics
are project defaults, separate from disclosed author details in
`docs/SELF_PLAY_REPLICATION.md`. That dossier does not disclose this state layout
or implementation. No paid budget, training, public ladder play, deployment or
emulator input is authorized or started. Preserve the regulation single switch,
helper clean-build pause and offline scope. **Requested milestone review stop.**
