# P3af lossless diagnostic trace archives

2026-10-17. Continues [P3AE_RESUMABLE_EXECUTION.md](P3AE_RESUMABLE_EXECUTION.md). The user confirmed that independent P3ac/P3ad review is **not complete** and authorized continued preparation. This package adds executable compressed storage, statistical replay and native replay of the eight already validated P3ae games. No new game, seed search, reference-engine observation or training run was generated.

**83,657,579 original trace bytes become 9,668,844 compressed payload bytes, an 88.4424% reduction.** Decoding is byte-identical; statistical samples, first-opportunity receipts and verdicts are identical; native replay sequence hashes match the original benchmark. All original traces, manifests and earlier source capsules remain intact. Current workspace disk usage increases because this milestone retains both originals and archives; it does not claim disk reclamation.

**P3 remains incomplete. Training/admission teams, families, games and boundaries remain zero; playing strength is unmeasured.** Storage integrity and historical replay cannot accept the pending connected-source/R3 arguments, rare Protect replacement or ordinary-family interpretation. The executable admission preflight rejects. Codec limits and consumer behavior are project defaults, not disclosed author details or a performance replication.

## Executable storage and consumers

`src/doubles/selfplay/trace_archive.py` and `scripts/archive_selfplay_campaign.py` accept only a deeply verified, clean, complete diagnostic session. Each original shard becomes a separate deterministic GZIP file: level 6, zero timestamp, no filename. The archive copies each original run manifest and schedule byte-for-byte, the exact completed-session status, and its five implementation/configuration sources. Its manifest binds compressed and original SHA-256 hashes, lengths, shard identities, schedules and diagnostic totals. The original sources are retained.

Verification checks the complete archive-owned inventory, including added files, metadata envelopes and hashes, exact completed-shard identities, build agreement and diagnostic-only flags. The verifier resolves only safe relative archive keys, rejects traversal/absolute/drive paths and resolved escapes, and ignores copied historical absolute location aliases. It checks compressed bytes, bounded decompression, original lengths and original-byte SHA-256. Limits are 10,000 shards, 16 GiB uncompressed per shard, 512 MiB per JSON game and 1 MiB streaming chunks. These are fixed project defaults, not an unlimited-memory guarantee.

`games()` verifies every member byte stream before yielding its first record, then streams one JSON game at a time with order, completeness, boundary, word and byte checks. Consumers must exhaust the iterator for final record accounting; the supplied consumers do. Byte verification alone does not certify record consistency, simulator semantics or source arguments. The native benchmark deliberately retains a bounded 8–64 games in memory. These trusted diagnostic traces contain complete private state and are not actor inputs or a newly admitted training dataset.

The relocated archive has an identical manifest hash and decodes all eight games while a read guard denies original trace, session, engine and build paths. Only the current archive policy file is allowed outside the relocated archive during this check; normal module imports still require the project environment and regulation. Portability here covers archive byte verification and decoding. Native execution separately requires the approved build and current pinned runtime sources; it is not a portable simulator package.

`scripts/check_selfplay_archive_statistics.py` exhausts the archive through the unchanged P3ad sampler/evaluator. Optional baseline comparison requires the exact original run hashes/order and identical samples, receipts and statistics JSON. The eight historical games still leave the 22-cell ordinary family false for insufficient coverage/precision, with no distribution rejection. P3x remains 21/25. Earlier families, rare selected witnesses and these replays are not pooled or credited again.

`scripts/benchmark_selfplay_trace_archive.py` pins the exact approved P3aa build hash **before opening a build path**, verifies its actual bytes and manifest before library loading, and requires all known Gen5/campaign source bindings. It reads only the code-defined required source list; extra copied source keys do not become arbitrary file reads. Its guarded adapter changes the input schema/reference reader and retains the original minimum-eight guard and native timing body. Archive verification/JSON decoding occurs outside that timed body. The specialized input seal preserves explicit external archive and current-source bindings.

## Validation and measured scope

- **1,687 Python tests pass:** 1,600 self-play tests in the full invocation, four later supplemental native-archive tests and 83 adjacent tests. The full invocation included the first 44 new archive tests; the four later tests give **48 new tests total**. These are not a single 1,604-test invocation, and repeated targeted runs are not added again. No pytest failure/skip occurred in these final runs. Adjacent tests used the established approved local-socket route.
- Tests cover deterministic byte preservation, original-source drift, exclusive writes, compressed/plain hash mismatch, truncation/CRC failure, bounded expansion/line reads, relocation, safe keys, complete owned inventory, copied metadata/source changes, changed diagnostic flags, exact completed-shard identities, byte-valid but invalid record streams, upfront tail checks, admission rejection, approved native build selection, restricted source reads and preservation of external input bindings.
- **102 unchanged Rust test executions pass:** 90 P3aa, ten legacy dispatcher, two legacy fast; 94 distinct declared source tests under the established overlap count. No Rust/runtime mechanic changed.
- **P2 replay passes 240 transitions/16 final states**, envelope `79e409be012eba17cecfa74320f1179387754d5a4a54fbef86907a2159e429fd`.
- The exact **eight historical games /229 boundaries /4142 actual post-entry words** are decoded/replayed. Native sequence hash in every timed repetition is `0a588a2fe2262699ddf2029b3b6d79e099d64756476d099d517c2c3255686b0b`, identical to P3ae. These repeated trajectories provide zero fresh comparison, post-review or admission credit. P3ae's original uninstrumented-reference result is inherited unchanged, not rerun or counted as fresh here.
- Cache-warm archive verification plus GZIP decode/plain SHA-256: one warmup, three timed repetitions, **435.514 decoded MiB/s median** (428.593, 435.514, 443.633). This includes owned inventory and file-hash verification; excludes JSON parsing, cold-disk measurement, simulator execution, collection and policy inference.
- Compressed-input native benchmark: one warmup plus three repetitions of those same eight games/229 boundaries, **0.791926 diagnostic games/s and 22.668878 boundaries/s median**. P3ae's earlier same-sequence median was 0.862724 games/s; different run timing on eight games does not establish a speedup or slowdown attributable to compression. Includes native reset/entry, complete DTO/native actors, flinch exports, semantic/full-word comparisons, Python transfer and hashing. Excludes archive decode, source-argument guards, reference generation, restored snapshots, controller overhead and inference. The manifest gives the full scope.

The whole final archive is **9,789,633 bytes**, including 120,789 bytes of metadata/source capsule overhead. The payload ratio excludes that overhead. PokemonChampBot Python 3.11.15 and zlib 1.3.1 were recorded freshly for the codec/measurement. Native replay uses the same pinned build/runtime as P3ae (Node 24.13.1, cached Rust 1.90.0); no new Node/Rust version probe is claimed. Windows, 16 logical CPUs, sequential CPU, no GPU or affinity pinning. Runtime format still comes only from `config/regulation.py`.

## Retained development attempts

Archive revisions 01–04 retain identical compressed trace-body hashes. Revisions 02 and 03 added the approved-build and restricted-source consumer checks. Revision 04 corrects the specialized benchmark input seal. Each revision retains its own source capsule and relocation proof; earlier seals were not rewritten.

The first native archive attempt (`tmp/selfplay-p3af-native-01`) exited 1 before native pool creation or game replay: the generic directory sealer replaced the explicit artifact map and omitted `reference_archive.json`. Its command/error and partial input remain sealed evidence. The specialized input writer and fourth supplemental regression fix this; `native-02` passes. No engine outcome, diagnostic trajectory, original trace or statistical result was discarded or repaired. Earlier successful decoder/statistics/measurement outputs also remain visible, and only final source-bound outputs are used for this release.

## Exact artifacts and commands

Final artifact file SHA-256 values:

- `tmp/selfplay-p3af-archive-04/run-manifest.json`: `d774444cdc477893705fe4873f1fd003777dabadc867de08d42d4bf73f2fed81`.
- `tmp/selfplay-p3af-statistics-04/run-manifest.json`: `f82edf8c96b5e32e60bf86d99b1a384804297f279aea4d3a2f99a17ae14feacf`.
- `tmp/selfplay-p3af-measurement-02/run-manifest.json`: `0477b65db3e494b764c485ff7b6413379167e20148f99dc3ed82afe2fb817efc`.
- `tmp/selfplay-p3af-native-02/run-manifest.json`: `356cd4e311ff2106e60e25d6230929d1b1714a18b2d69064fece2fefd5f35ec4`.

Unchanged native build: `tmp/selfplay-p3aa-build-02/build-manifest.json`, file SHA `388044c3c07dd3f8fe823f2a52f5e174562210f41b8808bfd4232efa61c53358`. Original session: `tmp/selfplay-p3ae-session-01/run-manifest.json`. Relocated final archive: `tmp/selfplay-p3af-relocated-04`; guarded-read evidence: `tmp/selfplay-p3af-start-01/relocation-proof-04.json`.

Release: `tmp/selfplay-p3af-release-01/run-manifest.json`, produced by `scripts/audit_selfplay_trace_archive.py`. The audit checks historical manifests, both complete engine inventories and 18 P2 runtime files. Of 3192 starting files, 3190 must remain byte-identical, with only two handoff prefixes and exactly eight new package files allowed. The prior handoff/continuation bytes remain exact suffixes. Corpus split/admission flags, unrelated dirty work, helper/live behavior and the clean-build pause are preserved.

Exact command records, cwd, environment overrides, limits, exits and stdout/stderr for wrapped runs are in `tmp/selfplay-p3af-start-01/*-command.json`, indexed by `command-index.json`. XML records include the direct targeted/supplemental invocations; their reconstructed arguments and explicitly limited recording scope are in `direct-pytest-records.json`. `development-notes.json` records revisions, the failed attempt and zero evidence credit. The final audit invocation is recorded separately before sealing. Reproduction helpers are retained under `tmp/p3af-*.py`.

From the repo root, use fresh output paths; never overwrite the sealed paths above:

```powershell
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe scripts/archive_selfplay_campaign.py create --session tmp/selfplay-p3ae-session-01/run-manifest.json --out tmp/NEW-ARCHIVE
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe scripts/archive_selfplay_campaign.py verify --archive tmp/NEW-ARCHIVE/run-manifest.json
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe scripts/check_selfplay_archive_statistics.py --archive tmp/NEW-ARCHIVE/run-manifest.json --reference-statistics tmp/selfplay-p3ae-statistics-01/run-manifest.json --out tmp/NEW-STATISTICS
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe scripts/archive_selfplay_campaign.py measure --archive tmp/NEW-ARCHIVE/run-manifest.json --out tmp/NEW-IO-MEASUREMENT
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe scripts/benchmark_selfplay_trace_archive.py --archive tmp/NEW-ARCHIVE/run-manifest.json --reference-benchmark tmp/selfplay-p3ae-benchmark-02/run-manifest.json --out tmp/NEW-NATIVE-MEASUREMENT
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe scripts/archive_selfplay_campaign.py admission-preflight --archive tmp/NEW-ARCHIVE/run-manifest.json
```

The last command must reject with exit 1. Historical replay creates no independent sample credit. Archive creation/replay is preparation, not a replacement for the original complete comparisons.

## Continuation

Independent review of the P3ac connected PRNG/future-state/source/R3 argument, prospective rare Protect replacement and P3ad ordinary-null/eligibility interpretation remains required before admission. The user's latest response explicitly authorized preparation while that review is pending; it did not accept the proposals. Do not ask again merely to repeat that known status.

After independent acceptance, record a separate reviewed contract and freeze genuinely new schedules for at least 1000 complete games and 100000 boundaries, all required mechanic/stochastic/actor/journal/retained/restored gates, zero mismatches and zero unexplained exits. Historical diagnostics, selected witnesses, repeated native trajectories and archived samples earn zero admission credit. Preserve controller attempts/failures in that assessment. Current producers still write original JSONL; direct compressed producer/runner integration and any original-file retirement need a separate explicit contract and validation. Collection throughput, certified diversity expansion, training and measured strength follow admission. No paid compute, public ladder, live deployment or emulator input is authorized.
