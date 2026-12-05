# P3j native callback and pending-action metadata

2026-10-12. The separate P3j fork retains callback origins, creation order,
startup state and pending-action metadata for the unchanged two-team diagnostic
cohort. **P3 remains incomplete. Training admission remains zero teams, families,
games and boundaries.** This milestone does not certify the full future-state
or chance contract and does not measure playing strength.

## Implementation and scope

`tools/selfplay_general/callbacks.rs` adds snapshot-owned callback metadata to
the sealed P3i lifecycle. It retains global effect order; each brought Pokemon's
started flag, ability/item/status/species effect identities, targets and creation
orders; status source and freeze startup/remaining time; Protect, stall and flinch
origins, source slots/effects, counters and duration; and terrain origin/duration.
Effect creation follows native entry, switching, Mega, status, consumption,
volatile restart/expiry and faint cleanup. A source slot is retained at creation
even when its Pokemon subsequently moves or leaves the field. Restarting stall
retains its original creation order. Mega changes ability state while species
effect identity retains the constructor species, matching the pinned simulator.

Natural thaw and self-defrost run with the move target as callback event source;
incoming-hit thaw uses the attacker. This metadata differs from a public journal
message's attribution. The curated natural-thaw witness exposed and corrected
the initial acting-Pokemon assumption. No old runtime or sealed build was edited.

Pending actions retain original target identities across interrupted requests,
move slots, Mega flags, side and actor identities, target location, switch target,
priority/speed, order and supported default secondary ordering/source fields.
Struggle has no move-slot property in the pinned queue. Reference inspection
rejects unsupported queue fields/mechanics and callback fields/volatiles rather
than silently deleting them. The existing numeric queue projection remains an
additional independent comparison.

`NativeCallbackPool.callbacks_trusted(index)` exports detached diagnostic truth
through `pfs_json` kind 3. Kinds 0–2 retain P3i extension, complete native Debug
state and ordered post-entry chance traces. Metadata is native-owned; it is not
copied from reference objects and does not feed actors or learner observations.
Trusted state patches invalidate complete callback history and reject this
export, just as they reject full public exports. The training entry point rejects.

`selfplay_callback_state.js` independently inspects the pinned simulator. The
oracle differs from P3i only by metadata inspection and residual-completion
instrumentation; mechanics, choice policy, seeds and random coupling remain
unchanged. `mid_turn` compares the real engine flag. The residual completion
flag is audit instrumentation around the engine's unchanged `runAction`, reset
at ordinary move requests; it is not a newly discovered simulator state field.
The release auditor checks the exact oracle and generated-source transforms.

## Terrain holder normalization and limits

The reference terrain state sometimes retains `target` after callbacks, including
after terrain expires. P3j accepts only absence or the exact current Field object
for this property, and gives these the same canonical form. Every Pokemon or
other holder rejects. Sources and source slots remain exact comparisons.

The pinned `dist/sim/battle.js` field dispatcher (lines 310–385) reads this
property before residual callbacks: an absent holder passes; the current Field
passes its terrain-state identity check. A Pokemon follows a different guard and
can skip handlers, so a broad type-only exclusion would be unsafe. `runEvent`
(line 686) binds the handler holder; field handlers (lines 952–993) use the Field
for the supported terrain event path. The Grassy Terrain condition in
`dist/data/moves.js` (lines 7721 onward) uses callback arguments for damage,
recovery and start/end effects. Both accepted forms reach the same supported
callbacks and state location. This is a bounded supported-domain normalization,
not a general proof that retained targets are ephemeral. Guard regressions reject
a Pokemon holder and an unrelated object, and compare the two accepted forms.

`config/selfplay/callback_contract.json` inventories twelve native structs and
rejects unclassified added fields. The inherited coarse categories deliberately
remain partial: raw snapshot coverage is not independent simulator equivalence.
The retained native event context is snapshot-checked; complete native/engine
future-read classification and callback/transitive-effect coverage remain open.

## Evidence and exact artifacts

Seven final campaigns pass with zero errors:

- original: 64 complete games / 911 boundaries; 256 accepted callback entry comparisons / 911 callback boundary comparisons.
- review: 256 complete games / 3,552 boundaries; 256 accepted callback entry comparisons / 3,552 callback boundary comparisons.
- heldout: 256 complete games / 3,720 boundaries; 256 accepted callback entry comparisons / 3,720 callback boundary comparisons.
- curated: 50 complete games / 688 boundaries; 30 accepted callback entry comparisons / 401 callback boundary comparisons.
- priorfresh: 256 complete games / 3,470 boundaries; 256 accepted callback entry comparisons / 3,470 callback boundary comparisons.
- priori: 256 complete games / 3,612 boundaries; 256 accepted callback entry comparisons / 3,612 callback boundary comparisons.
- fresh: 256 complete games / 3,714 boundaries; 256 accepted callback entry comparisons / 3,714 callback boundary comparisons.

Total: **1,394 complete diagnostic executions / 19,667 boundaries**, plus 192 entry-only cases. Accepted callback metadata passes 1,566 entries and 19,380 boundaries, with both original and restored executions checked after each boundary. All 1,586 entries and 19,667 boundaries pass the inherited partial extension; all boundaries pass complete raw native snapshot equality and ordered post-entry chance. There are 226,093 unique consumed post-entry words and 303,425 compared prefix words, including repeated interruption prefixes.

Full DTOs and independent JS/Python/native actors pass 1,374 unpatched complete executions / 19,380 boundaries: 38,760 later perspectives and the same number of cloned perspectives, 3,132 entry and 3,172 preview perspectives. Twenty patched executions / 287 boundaries reject 594 callback exports, 2,296 full public exports and 1,188 journal exports. Requests, components, journals, rewards, duplicate reward checks and prior callback random totals continue to pass.

All six reused schedules preserve their exact P3i numeric sequence hashes and counts. `priorfresh` retains the P3h fresh schedule; `priori` retains P3i fresh. The new 256-game schedule was fixed before edits/outcomes using project RNG 2026101601, independent four-word constructor/gameplay seeds, roster permutations, ordered bring-four, all four team pairings and CTS/OTS. Its file SHA-256 is `b63e1f35f858a807f7261ff78822529f083ed70f654b673dff0b38b5317184e6`. Reused executions are regressions, not independent new admission games. These are coupled diagnostics, not statistical strength trials.

**514 Python tests pass: 431 self-play + 83 adjacent, zero skips.** Twenty-four new tests cover eight complete differential games, invalid export kinds, detached/preview state, field inventory, patched-history rejection, unknown reference fields/order/mechanics, both terrain holder guards and normalization, and the complete curated natural-thaw source witness. Four new Rust tests cover origin-slot retention, stall restart order, callback snapshot ownership and natural-thaw source targeting. Combined validation has **56 Rust executions / 48 distinct tests**: 44 combined, ten unchanged dispatcher and two unchanged P3a, with eight foundation duplicates. Fresh P3a remains 64 games / 1,906 boundaries; P2 replay verifies 240 transitions / 16 final states.

Development attempts remain separate and are not clean final evidence. Inspector guards first rejected terrain target and the queue's undefined `zmove` key. Dev comparisons exposed an empty Mega-name lookup and the constructor species-effect identity; dev-05 subsequently passed 32 games / 482 boundaries. The first curated final attempt found natural thaw source attribution (case 14, boundary 7), repaired in final build 03 with focused regressions. During the stricter terrain guard change, original/fresh final-01 attempts rejected source drift at sealing; the old fresh attempt also recorded nine callback-source discrepancies. Those attempts are excluded. Final builds 01/02, development artifacts and failed comparisons were retained; only final build 03 and campaign version 03 count below. The fresh schedule was not edited or filtered after outcomes.

## Measured throughput and strength limits

Sequential CPU benchmark: 64 games / 911 boundaries per repetition, one warm-up and three timed repetitions. Timed seconds: 19.35880260000704, 18.655217199993785, 19.452564100007294. Median **3.305990 diagnostic games/s / 47.058696 boundaries/s**. All timed sequence hashes equal `2203c0278f1b9bb6b3b5a18feec550e2a39f5d9bb9904070c108da5d38916b7c`.

Includes original set encoding/constructor RNG, ordered preview selection/entry, entry metadata, both complete DTOs/native actors, callback/effect/queue metadata, partial future extension, ordered post-entry chance, trusted projection, full journal prefixes, side components, rewards, JSON/NumPy transfer, equality and hashing, with one native execution per boundary. Excludes build/load/reference generation/file I/O, complete raw Debug dumps, snapshot replay, independent Python actor encoding and policy inference. All validation campaigns finished before timing; external host activity was uncontrolled. Windows, interpreter and logical CPU count are recorded. This is diagnostic throughput; no matched complete-policy speedup or training throughput is claimed. **Playing strength remains unmeasured.**

## Reproduction, integrity and preservation

Use `C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe` (Python 3.11) from the repository root. `tmp/selfplay-p3j-start-01/validation-invocations.json` records exact arguments, test environments and offline execution routes. Command logs/XML, the invocation runner, P3a driver and report writer are adjacent. Build command JSON binds the exact Rust compiler/linker/test arguments; each campaign binds its Node command and reference JSONL. Choose fresh output directories for reruns. Representative commands:

```powershell
C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u scripts/build_selfplay_callbacks.py --out tmp/selfplay-p3j-build-rerun-01
C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u scripts/check_selfplay_callbacks.py --out tmp/selfplay-p3j-check-rerun-01 --build tmp/selfplay-p3j-build-final-03/build-manifest.json --schedule tmp/selfplay-p3j-start-01/fresh-schedule.json
C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u scripts/benchmark_selfplay_callbacks.py --run tmp/selfplay-p3j-original-final-03/run-manifest.json --out tmp/selfplay-p3j-benchmark-rerun-01
C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u scripts/audit_selfplay_callbacks.py --out tmp/selfplay-p3j-release-rerun-01
```

Final build envelope `1312f17fc6b3a72851baad985ea30397266a1fc401da8bcac8faadad1d112d30`; file SHA-256 `c6654688f15ca2cf7f641904bc932c9af396203dcd0b999c3d7a3a18b687b613`. Final campaign bindings:

- `tmp/selfplay-p3j-original-final-03/run-manifest.json`: envelope `77645cf83cbadbd38b72bd3f67ee9898ba9d90b5c1ce0d5d811e7063fc83dc6b`; file `8a3bf7bf24c9655e9fe7e54c801c2e9f74376d711a699b735e5aa193778954f3`; numeric sequence `451572edb2dafadec3f21e13b05544506640ceb037885886f248beaa28e0899f`.
- `tmp/selfplay-p3j-review-final-03/run-manifest.json`: envelope `6942cfe8b7cba752dfe60849924ae45aacb18e616e44d8cdd0fb33d5c3134918`; file `60ca513df587e0b8ad16c6d10ff4eefbf25e5ce298875cb575b727197699ec38`; numeric sequence `8b45df136bec3e27b41bd219e3da6149e8563bc434a5b1caab4bcc0194fb7b59`.
- `tmp/selfplay-p3j-heldout-final-03/run-manifest.json`: envelope `b02e1bc57e416c6b68b63107cb8a73eb3fa840a3eb2af777c2719c118ab11b5a`; file `3a405653024b6f2dcf3759ee61056f0f1253ca5748113c1457f54d98892b7448`; numeric sequence `77e9a355723fa195ed2f5cbe7addb44e3e8a3a5718b4a6fb989a867bf1a31628`.
- `tmp/selfplay-p3j-curated-final-03/run-manifest.json`: envelope `fa807339064d598740610efe053051009072d1793778915e2a667291cbdd721d`; file `1018a3051ea3cceadce91480f7ded7eb73f60da6ff2d2460508681d496d48c17`; numeric sequence `1e33637fa20451524c99a1144787f4428dadeda832d86a01747dcc28e5513bef`.
- `tmp/selfplay-p3j-priorfresh-final-03/run-manifest.json`: envelope `2ebe6759c2d4f85438f4602ab03647b56a0dc166b9e5e5632cab875b12f089fb`; file `8d34ac017a81ecdb83babb79aa6df6253095d6e6468e691643ddb9618e9d35bc`; numeric sequence `9ae59dcbc8bd75e5f47bfbc5656bddbe94672e6dad0cf1438e224241886caa96`.
- `tmp/selfplay-p3j-priori-final-03/run-manifest.json`: envelope `f8c9ac3dbe6e153adebdaa6dd5dd29c112b66efad836c21140630272cd283b5d`; file `09216d6594803cad11f6a671201ffac2f1d6a71edbee7daf8b7f38b03bf45b06`; numeric sequence `fe8b5b122d2808f8b9b674e957ec8fae48c7fe215415603a8a891ace573b3f7c`.
- `tmp/selfplay-p3j-fresh-final-03/run-manifest.json`: envelope `7f3254fd2c824580d3a5868d21600d5ec69352c75c3163b9237d882241a2d3b6`; file `99a44bec699e1c76f3cb5903d543595c751b80a0a6ce120f707ff5141d6bc474`; numeric sequence `0fef93df5aa5edf032ad50d5e153d31324457819071294e4408115b3206bf134`.

Benchmark envelope `b85fb72cbe04f60b84b795c46994bdf1183c996c20cbbd6e25d9941c6782522d`; file `ee6b184708baf54577c028306fddf3d6a10a9caf35fdb4533ce17826d462352f`. Release: `tmp/selfplay-p3j-release-01/run-manifest.json`, produced by executable `scripts/audit_selfplay_callbacks.py`.

The release auditor verifies all 2,867 unaffected files from the 2,869-file starting inventory, eleven additions and two documentation prefixes preserving their entire earlier files byte-for-byte as suffixes. It rechecks sixteen prior releases, exact foundation/oracle transforms and current source bindings, both engine trees (1,322 and 1,741 files), eighteen P2 runtime files, replay, Rust/Python results, benchmark and the fixed prospective schedule. Corpus, team sets/Mega items, split/donor seals, admission code, regulation and unrelated helper/live changes retain their bytes. No commit was made.

## Remaining gates and continuation

Continue with native/engine future-read field classification, including every
currently raw-only field, omitted/ephemeral-state evidence and transitive
callback dependencies for these exact teams. Then compare constructor and entry
chance consumption, add semantic role/bound traces and predeclared distribution
tests, and complete the unchanged exact-team admission evidence/certificate.
Post-entry ordered-word parity and diagnostic game counts do not close those
gates. Keep the minimum 1,000 complete games / 100,000 checked boundaries and
zero mismatches or unexplained exits; do not reduce thresholds or remove legal
sets, moves, items, Mega choices, switches or Struggle to manufacture admission.

Only after admission should diversity expand and P4 training begin. Preserve
P3a and every sealed earlier release, full P2 privacy and journal behavior,
source-team move orders, corpus/split/donor seals and the regulation switch.
Keep helper clean-build pause and offline scope. No paid compute, public ladder,
live deployment or emulator input is authorized. These diagnostics and their
random schedules are project defaults, not disclosed mikumiku37 parameters.
Strength remains unmeasured; the search foundation and this native slice are
not a performance replication. This is the requested milestone review stop.
