# P3d native preview milestone

2026-10-11. Implements the native preview seam identified in the P3c
continuation, using the same two unchanged selected teams and pinned simulator.
**P3 and training admission remain incomplete.** The complete preview actor is
now native; the public actor/journal after preview is still unavailable.

## Executable behavior

`tools/selfplay_general/preview.rs` adds an owned phase-zero environment before
the sealed P3c lifecycle. It stores original sets, construction seed and RNG
state, sampled public genders, information mode, revision and eventual ordered
bring-four selections. No entry effects run at reset. Both sides receive the
complete 360 ordered bring-four choices. One atomic submission validates both
orders and revision before executing the unchanged native lifecycle initializer.
The first battle request has revision one. Subsequent diagnostic steps use the
same native move/lifecycle implementation, without a reference fallback.

The native side-scoped export supplies both the complete detached P2 preview
DTO and an independently encoded `general-doubles-v2` actor. Rust constructs
own stats, allocations, all four ordered move slots/PP, public previews, OTS
sheets and lossless canonical public context bytes. Python only decodes and
transfers these exports into detached, read-only NumPy arrays; it does not call
either reference actor encoder. The public preview journal retains all twelve
perspective-relative `poke` events in simulator order. OTS publishes natures,
sampled public gender and sorted move names, without allocations or opposing
roster IDs. Own source-set gender remains distinct from sampled public gender.

Pinned constructor gender sampling is reproduced by a native 64-bit Gen5 LCG
from four explicit 16-bit seed words. Unspecified gender draws occur in original
roster/side order; species with fixed gender use the pinned static Dex rule.
The actual reference constructor's final RNG state and public genders are
checked, rather than assuming how many draws it consumed. Construction chance
is separate from the inherited **project** partitioned-chance-v3 gameplay
protocol. Neither the seed schedule nor this diagnostic protocol is a disclosed
mikumiku37 detail. This is not a full battle RNG certificate.

Snapshots clone the entire preview environment and optional native battle,
including pending actions, history and one-time reward state. Restoring a
preview snapshot into another slot reproduces the same selected entry state;
restoring a battle snapshot reproduces its subsequent diagnostic continuation.
Stale/duplicate/out-of-range selections, unsupported reset sets and malformed
FFI inputs reject atomically. Undersized actor buffers return no partial data.

`src/doubles/selfplay/preview.py` exposes this separate diagnostic pool. Preview
actor/view calls explicitly reject after preview; they never substitute trusted
truth or a reference actor. Training resets always reject. Only the same two
exact original teams, their mirrors and roster permutations are accepted.

All regulation resolution still comes from `config/regulation.py`. The new
builder copies frozen P3c kernels unchanged and appends the preview extension.
The small metadata exporter reads static selected-effect names/fixed genders
from the pinned Dex; it exports no battle or actor outcomes. Existing Dex
reference fixtures remain diagnostic build data and are not runtime actor input.

## Verification

Final build: `tmp/selfplay-p3d-build-02/build-manifest.json`.
Envelope `27c65a631079ea0a51a76d23f6d7bafe9e12767fcd1104e5defe8dea5e98bc0b`;
file SHA `9e98ff92a570587ccd8c5608a25002bb212cbeb4fe3c739afdbe855cbf0df48b`.
Its 27 artifacts freeze the extension, generated metadata, unchanged lifecycle
kernels, compiler invocations, native tests, Python bindings and regulation.

Campaign: `tmp/selfplay-p3d-check-02/run-manifest.json`.
Envelope `90277b48ca69d54a6f6444d7b8c75928d2748e162579068c72805bf88bf3abb9`;
file SHA `e47586c90b5687065b99d1342a7bf92f20bb138209fdd298326e9eb727381c63`.

- **72 reference constructors / 144 actor perspectives** match exactly. Every
  complete preview DTO matches P2, and each native tensor/context matches both
  the independent Python and JavaScript `general-doubles-v2` adapters. Each
  comparison includes the entire ordered 360-choice preview menu.
- **2,944 preview selections** match the reference's brought/active order,
  entry stages/terrain, request revision and zero preview rewards. Eight
  exhaustive cases cover both cross orientations and both mirrors in CTS/OTS.
  Each side exercises all 360 legal ordered choices; the fixed coprime pairing
  does **not** claim the 129,600-order Cartesian product. Another 64 selections
  are the prospective starts of the complete diagnostic games below.
- **64 complete diagnostic games / 911 projected battle boundaries**, with
  1,950 side-menu comparisons, pass through the native preview-to-battle path.
  Uniform play uses complete reference joint menus, without deleting moves,
  switches or Mega choices. There are **zero errors, corrections, unexplained
  native exits or incomplete games**. The cap of 200 boundaries and all source
  teams, modes, seeds, roster permutations and bring-four choices were saved
  before outcome generation. No trusted gameplay patches are used here.
- **3,855 detached snapshot comparisons** cover each preview selection and
  each battle boundary. Both native continuations match complete native state,
  owned metadata/history and rewards. Battle trusted comparison retains the
  P3c projection, rather than claiming a complete canonical simulator state.
- **299 self-play + 83 adjacent Python tests pass**, zero skips. The 34 new
  cases include fresh independent previews, extreme construction seeds, all
  four team pairings/modes, detached/read-only actors, strict indices/integers,
  two-side atomic rejection, output canaries, snapshot ownership, phase gates
  and training rejection. A runtime test forbids subprocess/reference adapter
  calls during actor export. The established offline outside-sandbox adjacent
  route passes separately. Self-play: 62.70 s; adjacent: 4.44 s.
- **14 preview/lifecycle/foundation Rust tests**, ten unchanged dispatcher
  tests and two unchanged P3a tests pass: 26 executions / **18 distinct cases**.
  New native tests cover all 360 legal orders, transactional snapshot ownership
  and metamorphic hidden-information safety. Changing opponent allocations/IVs
  changes neither CTS nor OTS actors; changing private moves, items, ability and
  nature cannot change CTS actor output.
- P3a freshly reruns **64 games / 1,906 boundaries**, zero discrepancies,
  exits or unfinished prefixes. P2 release 08 replay verifies **240 transitions
  and 16 final states**. Older prepared/status distribution certificates are
  preserved historical evidence; this preview milestone does not extend them
  into a complete stochastic battle certificate.

Native campaign sequence:
`3f08331afc82128e207256f4bf6915105cd9c363f9166e6bd24f16cfea01ebbc`.
Build/check 01 is retained as a successful smaller development run; build 02
adds the native privacy test. No earlier evidence was rewritten.

## Throughput and strength

`tmp/selfplay-p3d-benchmark-01/run-manifest.json` measures 72 preview resets,
both complete actor encodings and one legal selection/entry per reset, after
one warmup and across three serial repetitions. Times: **0.3510690,
0.3748206 and 0.3919650 seconds**. Median: **192.09 previews/s, or 384.18
side preview decisions/s**. All three output sequence hashes match the fresh
reference preview/actor/entry evidence. Benchmark envelope:
`d24f31d05499340d1d2570c231a5bca300b0ff1043f991843aa86aa584442fa5`.

Included: original set encoding, native constructor RNG/reset, full P2 DTO and
native general actor for both sides, JSON/NumPy/list transfer, complete preview
menus, atomic choice/entry, trusted entry projection/comparison and sequence
hashing. Excluded: build/DLL load, reference generation, file I/O, snapshots,
policy inference, post-preview play and complete battle actors/journals. This
is **preview verification throughput**, not games/s, learner throughput, a
matched general-game speedup or a comparison with author-reported counters.

Measurement used the required PokemonChampBot Python 3.11.15 interpreter on
Windows build 26200, 16 logical CPUs, sequential CPU calls, no affinity pinning
and no GPU inference. Detailed hardware was not freshly queried. Benchmark
metadata records these limits. The prior P3c game rate remains bound to its
own historical workload and is not relabeled as a full actor-game measurement.

**Playing strength remains unmeasured.** No policy training, evaluation
tournament, paid compute, ladder play, live deployment or emulator input ran.
The search foundation and these native diagnostics are not performance
replications.

## Reproduction and continuation

Release: `tmp/selfplay-p3d-release-01/run-manifest.json`. The audit verifies
all artifacts of ten previous releases, both complete simulator inventories,
18 current P2 runtime bindings, current build/campaign source bindings and
every starting nonignored source byte. Of 2,810 starting files, **2,808
unrelated files remain byte-identical**. Only the handoff/continuation documents
are modified, with all their prior content retained below the new checkpoint.
The release freezes ten new milestone files, exact invocations, test XML,
regression, build/run/benchmark evidence and prior document bindings.

Run from the workspace root using the required interpreter. Output directories
must be fresh; when reproducing, select new suffixes and bind subsequent
commands to those paths.

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/build_selfplay_preview.py --out tmp/selfplay-p3d-build-02
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/check_selfplay_preview.py --out tmp/selfplay-p3d-check-02 --build tmp/selfplay-p3d-build-02/build-manifest.json --games 64
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/benchmark_selfplay_preview.py --run tmp/selfplay-p3d-check-02/run-manifest.json --out tmp/selfplay-p3d-benchmark-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/audit_selfplay_preview.py --out tmp/selfplay-p3d-release-01
```

The immutable release's `invocations.json` records exact test arguments and all
six build-selection environment variables. No admission or capability flags
changed: **0 of 1,250 training teams / 969 families are admitted**. These are
zero admission games and zero admission boundaries. Full preview parity alone
does not close a whole-game actor/canonical gate.

Check back with the user for the requested milestone review. Next extend the
owned public journal and native side actor through actual switch/entry, move,
Update, residual, pivot/replacement and terminal boundaries. Match complete
P2 DTOs and both independent actor adapters, including identity, HP intervals,
source annotations, OTS, own request details, errors and rewards. Preview's
static prefix is a verified start, not a substitute for those battle events.

Then finish the complete future-state/chance contract, including tied entry
and event ordering, pending queues and interrupted snapshots; add combined
rare-mechanic and applicable stochastic witnesses. Only afterward run the
unchanged **100k checked boundaries / 1k complete admission games** gate, issue
an exact-team/opponent-pool certificate if it passes, measure matched complete
actor-game throughput and expand families. Preserve the original source sets,
spread assumptions, sealed splits/donors and helper clean-build pause.

No P4, training run, paid compute, public ladder, deployment or emulator input
is authorized by this checkpoint.
