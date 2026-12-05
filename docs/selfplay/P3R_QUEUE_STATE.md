# P3r complete pending queue and Move payload milestone

**2026-10-13. Bounded implementation package complete; P3 incomplete.**
**Admitted teams, families, games and boundaries: 0. Playing strength: unmeasured.**

## Executable implementation and conditional argument

The immutable P3q build now has a read-only `native-queue-v1` extension (kind 10)
and Python `NativeQueuePool.queue_trusted`. It independently reconstructs the
complete pending action payload, original Pokemon/Side references and full
queued Move objects. Every original preview, entry, later accepted boundary and
restored native continuation compares these values. Native retained state remains
**17 types / 131 fields**. No prior native gameplay, actor, knowledge, helper/live
or random implementation changed. Only two generated future-export dispatch
expressions and the combined module include change in the inherited Rust sources.

One conditional source argument resolves the whole **`battle.queue`** decision,
preserving every previous classification and leaving **seven unresolved battle
keys**. The 36 lexical locations locate reviewed core paths and detect drift;
they are not semantic read proofs. `config/selfplay/queue_contract.json` records
the reader/constructor paths, source argument, dependencies and exclusions.
The representation and evidence apply to the exact selected closure and accepted
boundaries. Full Dex/format/rule and constructor/chance certificates remain open.

The queue owner, Battle link, prototype chain, descriptor shapes and effective
callables, including constructor and Symbol.iterator, retain captured identities.
Move and Array prototypes/methods receive the same checks. Source bodies first
match the pinned build domain; subsequent checks compare actual function identity.
Equal source text cannot substitute a different closure. Queue.list may change
through normal clear, but must remain an owned dense array. Action, Move and nested
mutable data reject aliases with each other, captured templates, cached definitions,
the other Battle graph or facade rosters. Original references must point to the
actual retained roster members or Side owners. Foreign and pruned references reject.

The ownership walk examines own property descriptors, including symbol keys,
without invoking accessors. It stops at Dex and the queue, which have separate
ownership boundaries. Old requesting `choice.actions` entries are excluded from
this walk under the sealed P3m read-before-clear proof: clearChoice overwrites
them before future read. Their arrays still cannot alias queue data. Waiting
choices remain guarded empty. No old choice value is newly declared irrelevant.

All action own keys and every queued Move own key are retained in collision-free
typed tokens, including nested data. Missing properties differ from explicit
undefined and null. Strings, booleans, finite numeric strings (including negative
zero), arrays, Object/DataMove tags and original references remain distinct.
Functions carry source hashes **and** must match captured template-path identities.
Unknown extra keys are retained and therefore differ from native output; there is
no whitelist projection that silently discards them. Hidden or symbol data keys,
accessors, sparse arrays, extra array properties, wrong descriptors, nonfinite
numbers and unsupported value/prototype types reject. Transparent proxies reject
explicitly; current equality cannot hide later traps.

Full Move templates come directly from pinned `Dex.getActiveMove`, separately
from native state reconstruction. The closure has **28 Move
templates**, including Struggle and callbacks. Native Move IDs, ordinary slot and
Mega flags, target location, original target, action speed and action priority
come from retained Pending/roster/callback state. The only supported pre-boundary
Move mutation is priority, written by gen9 getActionSpeed and decoded from actual
retained priority. Ordinary moves retain false megax/megay and explicit undefined
zmove/maxMove/terastallize. No-PP Struggle omits ordinary slot/mechanic fields,
matching Side.chooseMove. This is the pinned gen9 branch; gen7's Mega `done`
convention is excluded. Generating these templates does not close the full Dex
decision or implement Z/Max mechanics.

Preview retains the actual start action (order 2, speed 1). In this selected
closure, later accepted boundaries can retain Move and residual actions only.
Switches, Mega, runSwitch and beforeTurn execute internally, with no selected
entry/BeforeTurn damage or interruption handler. Living Parting Shot interrupts
after its action has been removed, leaving later Moves/residual. Legal internal
switching, replacements, Mega and Struggle remain enabled. Unsupported boundary
kinds reject explicitly. Terminal queue suffixes also compare. Residual order is
300 and its speed decodes to source getActionSpeed(no Pokemon) = 1. Pursuit,
delayed/linked actions and unbound entry/BeforeTurn interruptions remain outside
this exact closure; none is silently omitted.

All previous independent forward/dispatcher, payload, constructor, transport,
control/raw-request, actor/DTO, journal, callback, retention, future-state,
reward, snapshot and ordered post-entry comparisons stay enabled. Regulation
still comes only from `config/regulation.py`.

## Final validation

**1,006 Python tests passed:** 923 self-play (97 new) and
83 adjacent, no failures or skips. Adjacent tests used the established
authorized offline outside-sandbox route. **80 final-audit Rust executions /
72 distinct tests passed:** 68 combined, ten unchanged dispatcher and two
unchanged P3a, with eight overlaps. The four new Rust tests cover read-only
preview, typed undefined/null and patched rejection, complete callback metadata
and unknown IDs, and structurally constructed Struggle field presence. That last
test does not claim legal reference-game reachability. Fresh P2 replay verified
240 transitions / 16 final states. Earlier full-game permutation/positive omission
artifacts are preserved and verified, not claimed as freshly rerun here.

- **original:** 64 complete diagnostic games / 911 boundaries; queue checks at 256 previews, 256 entries and 911 later boundaries. Numeric sequence `451572edb2dafadec3f21e13b05544506640ceb037885886f248beaa28e0899f`. Manifest `tmp/selfplay-p3r-original-final-01/run-manifest.json`.
- **curated:** 50 complete diagnostic games / 688 boundaries; queue checks at 30 previews, 30 entries and 401 later boundaries. Numeric sequence `1e33637fa20451524c99a1144787f4428dadeda832d86a01747dcc28e5513bef`. Manifest `tmp/selfplay-p3r-curated-final-01/run-manifest.json`.
- **priorfresh:** 256 complete diagnostic games / 3631 boundaries; queue checks at 256 previews, 256 entries and 3631 later boundaries. Numeric sequence `f773b5d96be8a94b49f5f740b6f1d46ba879900e295411413b68c33ff1c2017c`. Manifest `tmp/selfplay-p3r-priorfresh-final-01/run-manifest.json`.
- **fresh:** 256 complete diagnostic games / 3752 boundaries; queue checks at 256 previews, 256 entries and 3752 later boundaries. Numeric sequence `dc437519ec7e06b953b2e98957e3f7969179bce16ed9bda53eb8c36c5df9231b`. Manifest `tmp/selfplay-p3r-fresh-final-01/run-manifest.json`.

Main total: **626 complete diagnostic games /
8,982 checked boundaries**, zero mismatches or
unexplained exits. Original/curated/prior-fresh numeric sequences and boundaries
match their sealed P3q counterparts. Original also contains 192 entry-only cases.
Curated retains 20 patched games / 287 narrow-scope boundaries and 30 unpatched
games / 401 full-scope boundaries. Patched complete queue and all earlier full
forward/payload/constructor/transport/control/retention/callback exports each
reject 594 times; full DTOs/actors reject 2,296 times and journals 1,188 times.
Those are expected scope rejections, not admission of arbitrary patched mechanics.

Unpatched queue checks: **798 previews,
798 entries, 8,695 later boundaries**,
plus restored queue exports at every later boundary. Complete queued actions:
2063 = 798 start +
478 Move + 787 residual.
Queued Mega choices: 2; modified Move priorities:
1; queued Struggle actions:
**4**. These counters measure pending actions
actually exposed at accepted boundaries, not all executed actions. No broader
Struggle, callback or probability coverage follows from template existence.

Earlier full forward checks remain 798 previews,
798 entries and 8695 later
boundaries, with 380767 complete action-table values.
Independent actor perspectives: 17390, plus restored
perspectives. Unique consumed post-entry words: 102584;
prefix word comparisons: 137958. These are repeated diagnostic
comparisons, not independent samples or constructor/distribution certificates.

The fresh 256-game schedule was frozen before edits/outcomes using project RNG
2026102401, independent uint16 constructor words and uint32 gameplay coupling
seeds, four original-team pairings, CTS/OTS, roster permutations, ordered bring-four
and cap 200. SHA-256:
`968962dbc4230abce75a8d90f83349b6552bbe41ad82fe0ac7e055d6283ea786`.

Both selected source teams and the diagnostic opponent pool remain unchanged.
Cohort file SHA-256:
`45c0536db093b281675da539a5aefdfa4318b332046d005159e6b82124e92d86`.
Exact semantic/base/family IDs, runtime/source hashes and train split assignments
are bound in the copied cohort manifest. A train split assignment is not native
training admission.

## Rejection and restoration continuations

The first eight prospective games, one unchanged sealed living-pivot game and
seven unchanged journal-repair prefixes form the basis. Baseline plus five
profiles execute **54 complete diagnostic games + 42 legal prefixes /
966 continuation boundaries**:

- `root`: 354 rejected/restored assignments, 161 continuation boundaries; complete reference semantics and native sequences equal.
- `methods`: 354 rejected/restored assignments, 161 continuation boundaries; complete reference semantics and native sequences equal.
- `actions`: 10 rejected/restored assignments, 161 continuation boundaries; complete reference semantics and native sequences equal.
- `moves`: 11 rejected/restored assignments, 161 continuation boundaries; complete reference semantics and native sequences equal.
- `combined`: 729 rejected/restored assignments, 161 continuation boundaries; complete reference semantics and native sequences equal.

Total rejected/restored assignments: 1458.
Each mutation must reject before another accepted step. Exact descriptors and
references are restored, then full reference semantics and native sequences
must agree. Actual queue/Move fields, public annotations, actors, requests,
journals, rewards and chance data are not masked. Only witness metadata and
previously documented stack/wall-clock differences leave semantic comparison.
These are rejection/restore witnesses, not arbitrary safe-omission proofs.

Development evidence is separate from final totals: eight full games / 101
boundaries, 54 full diagnostic executions + 42 prefixes / 966 witness boundaries,
and 94 initially passing targeted tests. Internal source review reproduced three
accepted transparent proxy replacements (queue list, action and Move) in the
development guard. Explicit proxy rejection and three regression tests were then
added before final build 02. Development builds 01/02 and unused final build 01,
the reproduction and their results are preserved. No gameplay/journal discrepancy
was reproduced in this package.

## Measured throughput, commands and preservation

After all validation jobs finished, one warm-up and three sequential timed
repetitions of original 64 games / 911 boundaries measured median
**2.924477 diagnostic games/s** and
**41.628099 boundaries/s**. Timed seconds:
22.070018499998696, 21.88425669999924, 21.842480700001033.
All timed sequence hashes agree: `2f3adc17c4911995575865ba775bc0ca2fee3f41aab67a1e91ce887597ed6990`.
Includes: source-set encoding, constructor RNG/native preview/entry, complete
typed queue/Move and all prior projection equality/hashing, both DTOs/actors,
complete journal prefixes, ordered chance, components/rewards and JSON/NumPy
transfer. Excludes: reference generation/guards, source certification, build/load/
file I/O, raw Debug state, snapshots, independent Python encoder and policy
inference. **This is diagnostic throughput, not training throughput, a matched
simulator speedup or playing strength.**

`tmp/selfplay-p3r-build-final-02/build-manifest.json`: envelope `7305e33f32f7304a171858c68334bcd0b8696360d107413a76f9a190f587eb44`; file SHA-256 `0855ad9a86c2f50296774aace1daf0e71c95eadbc10e5e59b7149cd1b00d8de8`.
`tmp/selfplay-p3r-witnesses-final-01/run-manifest.json`: envelope `e208557fd2f3e1533fe974917023a74b1a01bbc195e985ad1947f1351dd926aa`; file SHA-256 `3cc2596ee3180ee741d9e86dbb463c3341c1368f750f9d0172e6fa7793a59574`.
`tmp/selfplay-p3r-benchmark-01/run-manifest.json`: envelope `ab877606c2fafefa27c84af6b8bfa79f4053acfb0756fbce99d9f87d95370771`; file SHA-256 `19d592667bf934869be832c98c5a43afeab9d01ad6109d7928f31c10c50eb3a5`.

Release: `tmp/selfplay-p3r-release-01/run-manifest.json`, sealed by
`scripts/audit_selfplay_queue.py`. It binds this report without a self-reference.
The audit verifies **2,970 unaffected starting sources**, 24 prior releases,
32 prior main campaign artifact sets, preserved P3p first-pass evidence, both
complete engine inventories (1,322 and 1,741 files) and all 18 P2 runtime files.
Thirteen root files are added. The only preexisting edits prepend continuation
records while preserving the complete earlier documents as byte-for-byte suffixes.
Unrelated dirty work and helper/live behavior remain preserved.

Exact arrays/environments/command grouping:
`tmp/selfplay-p3r-start-01/validation-invocations.json`. Command results record
actual arguments and exit codes. Build/domain/oracle/compiler/linker/Rust commands,
actual source copies and additive diagnostic-fork edits are bound in manifests.
Authoring helpers are development recipes; final source snapshots are authoritative.
Use PokemonChampBot Python from repository root and fresh output paths:

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/build_selfplay_queue.py --out tmp/selfplay-p3r-build-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/check_selfplay_queue.py --build tmp/selfplay-p3r-build-final-02/build-manifest.json --schedule tmp/selfplay-p3r-start-01/fresh-schedule.json --out tmp/selfplay-p3r-check-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/check_selfplay_queue_witnesses.py --out tmp/selfplay-p3r-witnesses-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/benchmark_selfplay_queue.py --run tmp/selfplay-p3r-original-final-01/run-manifest.json --out tmp/selfplay-p3r-benchmark-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/audit_selfplay_queue.py --out tmp/selfplay-p3r-release-rerun-01
```

## Continuation and review stop

Remaining keys (all battle): **log, format, dex, ruleTable, prng, prngSeed, sentLogPos**. Next resolve Dex/format/rule data
through concrete readers, independent values, static/cache/identity arguments and
guarded dependencies. Preserve the complete queue contract and all prior
comparisons and witnesses. Finish raw log mapping and a real sentLogPos backlog
bound; the maximum observed here is 520,
which is not a bound.

Then complete constructor/entry and omitted-preview chance consumption, semantic
chance roles/bounds and predeclared stochastic/combined-interaction checks for
order, accuracy, critical hits, damage, secondary effects, status and Protect.
Freeze the complete supported contract before the unchanged admission minimums:
1,000 full differential games / 100,000 checked boundaries, zero mismatches or
unexplained exits, mechanic/stochastic coverage and the exact original team/
opponent-pool/build/reference certificate. Only then expand admitted diversity
and start P4. Keep legal moves/items/Mega/switching/replacements/Struggle enabled.

These representations, source/identity arguments, schedules and diagnostic
coupling are project defaults, separate from author disclosures in
`docs/SELF_PLAY_REPLICATION.md`. The existing search foundation and partial native
simulator do not establish performance replication. No paid budget, training,
public ladder play, deployment or emulator input was inferred or started.
Preserve regulation's single switch, helper clean-build pause and unrelated work.
**Requested milestone review stop.**
