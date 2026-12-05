# P3k: native retention inventory and partial reference checks

Date: 2026-10-12. **P3 remains incomplete; training admission remains zero.**
This milestone adds executable retention diagnostics over the sealed P3j build.
The two selected teams, all their sets/move orders/Mega items, corpus/split/donor
seals, reference mechanics, actor encoding and existing helper/live behavior
retain their earlier bytes. No training, paid compute, ladder, deployment or
emulator input was started. Strength is unmeasured; this is not a performance
replication of mikumiku37.

## Implemented behavior

`tools/selfplay_general/retention.rs` adds trusted JSON kind 4 to the existing
ABI through two bounded edits in frozen `future.rs`. Kinds 0–3 and all transition
sources remain unchanged. `NativeRetentionPool.retention_trusted()` exposes a
detached diagnostic value; it never feeds an actor or policy, and training reset
still rejects. Preview has no fabricated battle retention. Histories altered
by diagnostic patches reject the new export.

The native and independently inspected pinned simulator compare, for every
brought Pokemon at entry and each accepted boundary:

- Current roster position; original base types; base stored stats and maximum HP.
- Base PP and maximum PP. Reference base/current slots must share object identity;
  no transformed or divergent slot state is accepted.
- Available Mega forme derived natively from current species/item and side use.
  Simulator `false` and `null` both normalize to numeric zero; a forme maps to
  its pinned species ID. This normalization is explicit in the contract.
- Persistent berry consumption. In these exact teams only Sitrus Berry can be
  eaten, and item replacement/theft is unsupported. Native consumption derives
  from original Sitrus Berry plus the consumed current item; reference reads
  its own `ateBerry`. This is not a general item model for arbitrary teams.
- Both sides' remaining Pokemon and total fainted counts.

Native consistency guards separately check the legacy zero fields, startup
marker bounds, immutable legacy roster order, turn/progress relation, action
prefix/count/sentinel bounds, complete journal consumption and each knowledge
cursor. These guards are internal consistency checks, not independent simulator
state equivalence.

`config/selfplay/retention_contract.json` binds the reachable persistent closure
rooted at `PreviewEnv`: **17 types (15 structs and two enums), 131 struct fields**.
The closure now includes `SetInput`, `DispatchEvent`, `JournalEvent`, `JournalArg`
and the recursive JSON type. An executable auditor follows the compilation
include graph, rejects duplicate/missing declarations, type/field/declaration
drift or missing evidence, and emits frozen lexical member occurrences. Enum
bodies are bound exactly; variants are not counted as struct fields. This is a
bounded declaration grammar for the frozen source, not a Rust semantic parser.
Lexical occurrences are drift evidence, not a read/write or omission proof.

The reference own-property ledger covers **213 keys** across Battle,
Side, Pokemon, Field and move slots. New keys reject. It guards pending event
and faint context and selected unsupported flags. It allows the pinned
Champions Fake Out disable warning; active legal requests remain independently
compared. Retained bench disable flags and the move-slot `used` flag are still
unresolved. **195 reference key classifications explicitly retain an
unresolved label** (including broad per-slot labels). Key inventory coverage
must not be mistaken for future-read closure. Existing callback export guards
continue to handle effect/volatile/queue members separately.

A bound executable triage script also records 130,516 token occurrences for
186 unresolved property spellings across all 395 pinned `dist` JavaScript files
in `tmp/selfplay-p3k-start-01/reference-read-sites.json`. Names can belong to
other types or data. This provides source locations for continuation; it does
not classify transitive reads or establish any safe omission.

## Validation

- **545 Python tests passed, zero skips:** 462 self-play (31 new) and 83 adjacent.
  New tests cover full games and clone continuation, detached exports,
  patched-history rejection, nested inventory drift and reference mutation
  rejection. The adjacent suite used its established offline outside-sandbox
  route. No adjacent result remains stalled or unverified in this milestone.
- **60 Rust test executions passed, 52 distinct:** 48 combined native tests,
  ten unchanged dispatcher tests and two unchanged P3a tests (eight overlap).
  Four new Rust tests deliberately corrupt cursors, zero fields, action suffix
  and roster order, and verify read-only export and patch rejection.
- Unchanged P3a differential regression: **64 games / 1,906 boundaries**, zero
  mismatches, exits or prefixes. P2 replay: **240 transitions / 16 final states**.
- Eight final campaigns: **1,650 complete
  diagnostic games / 23,095 boundaries**, zero errors,
  plus 192 entry-only cases. Seven regression campaign numeric sequence hashes
  match sealed P3j exactly. Twenty curated games are patched diagnostics; their
  287 boundaries retain the earlier public/callback rejection domain.
- New retention comparisons cover **1,822 accepted
  entries / 22,808 unpatched boundaries**, including
  both original and restored native instances at later boundaries. Patched
  histories produced **594 expected rejections**.
  Full DTO/native/independent JS/Python actors, callback metadata, future
  extension, complete native snapshots, public journals, requests, trusted state
  projection, rewards and ordered post-entry chance retain their existing checks.
  Later actor perspectives: **45,616** original plus the
  same number on restored instances.
- Ordered post-entry words: **264,431 uniquely
  consumed**, **356,005 prefix comparisons** (interruption
  prefixes repeat). This does not establish constructor/entry or semantic chance
  correctness.

Fresh campaign: 256 complete games, 3,428
boundaries. Its schedule was fixed before edits/outcomes: project RNG
`2026101701`, independent four-word 16-bit constructor seeds and 32-bit gameplay
seeds, four team pairings, CTS/OTS, team permutations and bring-four orders,
cap 200. The RNG number is a project default, not a claimed run date or a
mikumiku37 setting. Schedule SHA-256:
`ce3904f1f1f4a8eaa8ecaef34663154c99c524871b1ac48cc024afc45f4f836a`.

## Measured throughput and strength

One warmup and three timed sequential CPU repetitions of the original complete
64 games / 911 boundaries, after the campaign groups and Python/P3a checks finished. Timed
seconds: 20.93141900000046, 19.904948999988846, 21.696158400009153.
Median **3.057604 diagnostic games/s**,
**43.523088 boundaries/s**. The exact invocation,
interpreter, host information, timings and identical sequence hashes are in the
benchmark manifest. External host activity was not controlled.

This includes native preview/entry, original set encoding and constructor RNG,
full DTO/native actors at entry and later boundaries, the new retention export
and native guards, callback/future/chance exports, trusted projection, side
components, full journal prefixes, JSON/NumPy transfer, reference equality,
rewards and hashing. It excludes build/load/reference generation/file I/O,
complete raw debug state, snapshots, the independent Python actor encoder and
policy inference. Validation groups overlapped; benchmark repetitions ran only
after those groups and tests finished. This is not training throughput, a matched
speedup or playing-strength evidence. No policy was trained or evaluated in this milestone.
Training teams, families, admitted games and admitted boundaries: **zero**.

## Exact reproduction and integrity

Use `C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe` from the repo root.
`tmp/selfplay-p3k-start-01/validation-invocations.json` records exact argument
arrays, test environments and execution routes; `run-validation.py` writes
command results, and `campaigns.py` records the validation grouping. Compiler,
linker, native-test and oracle arguments are also bound by their manifests.
Choose fresh output directories for reruns, for example:

```powershell
C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u scripts/build_selfplay_retention.py --out tmp/selfplay-p3k-build-rerun-01
C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u scripts/check_selfplay_retention.py --out tmp/selfplay-p3k-check-rerun-01 --build tmp/selfplay-p3k-build-final-01/build-manifest.json --schedule tmp/selfplay-p3k-start-01/fresh-schedule.json
C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u scripts/benchmark_selfplay_retention.py --run tmp/selfplay-p3k-original-final-01/run-manifest.json --out tmp/selfplay-p3k-benchmark-rerun-01
C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u scripts/audit_selfplay_retention.py --out tmp/selfplay-p3k-release-rerun-01
```

Final build `tmp/selfplay-p3k-build-final-01/build-manifest.json`:
envelope `df41e1a179d7ad0f4d70aba1bad0cb157f63f8e62552f5046a1c09e92de527a8`; file SHA-256 `6e692aec4f089e904fe87398adc06853c1f243561c3ae1b6558e4211e8d0f700`.
Final campaign bindings:

- `tmp/selfplay-p3k-original-final-01/run-manifest.json`: envelope `a33f1d1c6fefb471c283e4b7c1899865be6e49ecaf417493a575c4d45bb8e47f`; file `d4896f36c150d469698f09ab8a25473f9c66f2bb1d599e6ad155a5387a1ce2d9`; numeric sequence `451572edb2dafadec3f21e13b05544506640ceb037885886f248beaa28e0899f`.

- `tmp/selfplay-p3k-review-final-01/run-manifest.json`: envelope `6c19b674caf3043795527e1e4718a67ba04ec13a0c4b67be48bb1893e05b7b0e`; file `16a1b175ab3893dde9f6e28965c6c6da76c11d492a9901ab70b397d416c8abda`; numeric sequence `8b45df136bec3e27b41bd219e3da6149e8563bc434a5b1caab4bcc0194fb7b59`.

- `tmp/selfplay-p3k-heldout-final-01/run-manifest.json`: envelope `85144ddb035c84244941d692fabf3ca9d08dce00d718243899c98ac74fbecdd8`; file `2b63edd050b0a7a3656cb92d301f7c790f9dd72b6dc3ace3d0231225f786152f`; numeric sequence `77e9a355723fa195ed2f5cbe7addb44e3e8a3a5718b4a6fb989a867bf1a31628`.

- `tmp/selfplay-p3k-curated-final-01/run-manifest.json`: envelope `3a2a9b69fd0f2cb1ea85278ac069f30d4ed1c9513020f2f01d57ecc1431d8aad`; file `00f7a8245b9658b29043c8df601bedcabb83709b1fd345753ec14c0948994e1b`; numeric sequence `1e33637fa20451524c99a1144787f4428dadeda832d86a01747dcc28e5513bef`.

- `tmp/selfplay-p3k-priorfresh-final-01/run-manifest.json`: envelope `921adc2182e2626e8ba682b3692d7f749ade28be149fee3eefd1f4b6545018c2`; file `0c1eae77bdf5fc45c62f35a71b29b9709ba68e3398e2845713b9db7f38840e07`; numeric sequence `9ae59dcbc8bd75e5f47bfbc5656bddbe94672e6dad0cf1438e224241886caa96`.

- `tmp/selfplay-p3k-priori-final-01/run-manifest.json`: envelope `1346640ca59aa2f1bffdaa68fb5bfa303b94153fb2f833acd3429842c70f82c8`; file `fa61875da785a774b4d89f53c58cbdea6a3019b0ec74d35f2739e4d8ec0632be`; numeric sequence `fe8b5b122d2808f8b9b674e957ec8fae48c7fe215415603a8a891ace573b3f7c`.

- `tmp/selfplay-p3k-priorj-final-01/run-manifest.json`: envelope `ae726f6941cc58b78a18a304d76c710162c104cb57f30c33f4414474f2ce30ea`; file `aeddf21a0b9d4a296c02b78163abb28a2d09034388a2aae5c04cb7f44677c78d`; numeric sequence `0fef93df5aa5edf032ad50d5e153d31324457819071294e4408115b3206bf134`.

- `tmp/selfplay-p3k-fresh-final-01/run-manifest.json`: envelope `57e30bdba909b9824dde59b24a584e5b7d16961c2eaf4b81e025ee626a1c8e7e`; file `45fd41c90dc17f1c7a7ea94d7c4063342cdbea7ae52278dc05d9e351e979d426`; numeric sequence `22b7afd38f9ac0bf743f294a26e5223114bdb1efd82f381ca948d9913122233d`.

Benchmark `tmp/selfplay-p3k-benchmark-01/run-manifest.json`: envelope
`405aaf690515118de967def8c9831c2c5f1b11026a9b015aa0836c9f3e78170e`; file `b46ff14ce038dbd682df9b6645e444174fce803632b3cea44a3727c98091f5bf`.
Release: `tmp/selfplay-p3k-release-01/run-manifest.json`, sealed by executable
`scripts/audit_selfplay_retention.py`.

The release auditor checks all **2,878 unaffected files** from the 2,880-file
starting inventory, eleven additions and two documentation prefixes retaining
their entire earlier contents byte-for-byte as suffixes. It rechecks seventeen
prior releases, exact foundation/oracle transformations and current source
bindings, generated inventory equality, both pinned engine trees (1,322 and
1,741 files), eighteen P2 runtime files, replay, tests, regression sequences,
benchmark and the preimplementation schedule hash. No commit was made.

## Continuation and review gate

This completes the bounded P3k retention diagnostic package, not the complete
future-state classification gate. Next classify the unresolved reference keys
and transitive callbacks/read paths for these unchanged exact teams, especially
last-move/damage/attacked-by histories, move-slot usage/disable retention,
request/control and switch lifecycle flags, and Battle event/action context.
Prove each omission or normalization safe; add independent retained state when
necessary. The native history is not merely output: terminal tie handling reads
its last faint. Constructor state and omitted preview Pokemon also still need
independent future/chance evidence. Preserve this inventory and drift guards.

Then compare constructor/entry chance consumption, add semantic role/bound
traces and predeclared distribution tests, and complete unchanged exact-team
admission evidence/certification. Require at least 1,000 complete games and
100,000 checked boundaries, zero mismatches or unexplained exits. Do not count
partial-contract diagnostics as admission games or lower thresholds/remove
legal choices, moves, items, Mega, switching or Struggle. Only after admission
expand diversity and start P4. Keep the regulation switch, sealed releases,
P2 privacy/journals and helper clean-build pause. All schedules, diagnostics,
normalizations and implementation choices here are project defaults; the source
dossier does not disclose this state layout. **Milestone review stop.**
