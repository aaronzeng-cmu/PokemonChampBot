# Lean battle helper performance

## Current developer startup baseline (2026-10-01)

The initial class scan now searches once per distinct high-five-byte prefix of
the reviewed metadata namespace pointers. For each candidate, it verifies the
full namespace pointer, exact reviewed name pointer, class self-pointer, and
name/namespace text. It still traverses the entire eligible memory range and
rejects ambiguous class addresses; later object and optional class rediscovery
scans are unchanged.

On the current development process all 24 target classes use seven namespace
pointers with one shared five-byte prefix. A live one-prefix run scanned 2.248 GB
in 3.42 s; first text-ready was 5.45 s after the reader script started, or
6.61 s after the host recorded its attach request. A second live run reached
text-ready in 5.90 s after script start. In those runs the initial class scan
took 3.42–3.89 s and the following validated text-object scan took about
1.95 s. Both found the same 24 initial classes as the earlier seven-pattern
run. The first run had zero scan failures, reader
errors, and host errors, and finished ready=true/failed=false. These short runs
were made with the game open but no battle; they do not establish battle-snapshot
equivalence or a clean-PC timing guarantee.

Two other candidates were rejected locally. Frida's range coalescing changed
the anonymous memory coverage on this process by about 6 MB. Four-megabyte
scan chunks reduced script-to-text-ready by less than a second and caused 35
scan read failures versus zero at one megabyte. The production scan keeps
uncoalesced anonymous ranges and one-megabyte chunks.

Two sequential helper-only live recordings on this development PC provide an
A/B check. The original scan tested 24 patterns over 2.247 GB and took 42.38 s;
text-ready arrived 44.38 s after script start. The grouped scan tested seven patterns
over 2.246 GB and took 13.03 s; text-ready arrived 14.92 s after script start. Both
reported the same 24 initial validated classes, no optional classes missing,
and no reader or host errors. The game was open but no battle was played in
either short recording, so battle snapshot equivalence is not established by
this comparison. Focused reader, preview, policy, ingress, live-session, and
runtime-profile tests passed (175), including after the one-prefix change.
These were single runs and are kept as comparison points for the later
one-prefix scan, not cross-PC guarantees.

The source development recording `logs/direct_reader/20260930_223718_bbd7adf3`
finished normally with native preview identities enabled. Measured from its
ordered journal, attach request to first metadata took 4.88 s; the initial
24-pattern scan covered 1,997,500,240 eligible bytes and 2,772 chunks in 36.82 s;
first text-ready arrived 43.47 s after the host attach request. Later one-pattern rediscovery
scans took 1.77–9.32 s (17 runs, 5.86 s mean). These are in-game scan timings,
not total helper launch or first-advice timings. The 120 s scan deadline was not
approached in this run.

Both source entry points use the same reader and helper implementation. The
standard entry records diagnostic sidecars; the lean entry uses the compact
helper-only journal. Neither profile changes the native preview mapping, saved
team selection, replay bookmarks, or calculations. The focused shared-launch,
live-session, saved-team, direct-ingress, and native-preview checks passed 94
tests in the `PokemonChampBot` environment; both CLI entry points produced the
same recorded-board advice. A clean-PC startup and whole-session resource sample
remains useful before claiming the same improvement on the other machine.

Updated 2026-09-22. This is a performance update to the existing passive helper;
it does not promote direct observations to input authority.

The [standalone release plan](BATTLE_HELPER_RELEASE_PLAN.md) contains the latest
recording audit and a new benchmark using that session. Browser exploration below
is historical; the current direction is a standalone desktop package.

## Regular use

Use the separate lean launcher, `scripts/start_battle_helper_lean.cmd`.
The equivalent command is:

```powershell
conda activate PokemonChampBot
python scripts/run_battle_helper_lean.py --live
```

The new reader keeps the compact, ordered `events.jsonl`, build/hash validation,
integrity checks, storage bounds, session manifest, and stop-file lifecycle.
It skips the battle archive/transcript, native-ID inventory, and duplicate
policy-canary tracker/tensor calculations. Screenshots were already off.
Damage, speed inference, candidate counts, and uncertainty reporting retain their
existing defaults. The helper still cannot send game input.

The original `scripts/start_battle_helper.cmd` / `run_battle_helper.py` retain
the standard diagnostic-reader profile. Both launchers reuse a running reader
only when its profile matches. A mismatch produces an explanation, without
stopping the other reader or starting a second attachment. Finish an owned
session through its `stop.request` file before switching profiles, or explicitly
use `--ui --follow-direct-journal <path>` to share its feed as-is.

For diagnostic recording, keep using the recording scripts, or ask the helper
launcher to start a diagnostic reader:

```powershell
python scripts/run_battle_helper.py --live
```

For a smaller optional data workload:

```powershell
python scripts/run_battle_helper_lean.py --live --no-teams
```

This skips public-team indexing/matching but keeps in-game spread estimates.
Adding `--no-meta` also removes metagame fallback candidates; this reduces advice
coverage and is not the default. These switches now work in both CLI and Qt.
Previously `--no-teams` passed `None`, which made the service build the index
again, and the UI ignored both switches.

`requirements-helper.txt` lists the smaller Python runtime subset. It excludes
training, OCR, plotting, and test packages. Nothing is uninstalled from the
existing environment. A standalone distribution would still need Node, the
pinned simulator and dex, cached team/usage data, icons, and the separately
provisioned live-reader assets. A clean installation from this subset has not
been tested in this update.

## Independence without a code fork

The two entry scripts delegate to **one** `src/battle_helper/cli.py` with small,
immutable profiles in `runtime.py`. Calculator, state tracking, data providers,
regulation selection, protocol contracts, Node worker, and UI code are shared.
There is no copied "lean calculator" to patch separately. The lean profile
cannot enable diagnostic sidecars; use the standard entry point for them.
Its window is labelled "Battle helper - Lean", and window/anchor preferences
use a separate `BattleHelperLean` namespace.

The standard passive helper and the existing OCR/control bridge are distinct
entry paths. This separation does not add OCR to the standard passive helper
or modify the OCR/shadow-loop commands. The lean helper never falls back to OCR.
Fixes in shared code reach both profiles; OCR-specific fixes naturally only
affect the OCR path.

Common Python dependency constraints now live in `requirements-helper-core.txt`
and `requirements-ui-runtime.txt`, referenced by the full and lean requirement
files. One checkout uses one code/data revision. Separate installed copies would
still need to be released/updated together; these entry points are not two
independently versioned distributions. Current launchers use the established
`PokemonChampBot` environment; no packages have been removed or installed.

Regression coverage checks that both launchers invoke the same implementation,
produce identical speed advice, keep settings separate, refuse incompatible
reader reuse, and can analyze a board with OCR/training imports blocked.
The 2026-09-22 focused profile/CLI/session/performance/widget run passed **61 tests**.

## Performance changes and evidence

- CV bridge exports load lazily. The shared `BattleFormat` type no longer forces
  the passive tracker to import the tap executor and its policy dependencies.
- Fresh passive-reader/helper imports no longer load PyTorch, OpenCV, or the
  action executor. `--help` and invalid CLI options no longer load analysis data
  or start a reader.
- Background journal polling uses 100 ms instead of 20 ms: ten scheduled idle
  wakeups per second instead of fifty. All ordered rows remain consumed; the
  visible UI timer remains 400 ms. A background observation can wait up to
  roughly 80 ms longer for the next polling tick.
- Worker initialization is idempotent and closes a newly created Node worker
  if service setup fails.
- Helper state reads skip bot tensor encoding and legal-action masks. The
  policy/canary path still requests them explicitly through the default API;
  the passive helper preserves active-memory updates without loading PyTorch.

On this Windows machine in the existing Python 3.11 environment, the instrumented
fresh import of `src.battle_helper.direct_ingress` fell from **4.03 s to 0.37 s**.
A separate three-process run after the changes measured a median **0.35 s**;
the recorder module took **0.044 s**. Import measurements exclude interpreter
launch, emulator/Frida attachment, Node startup, journal catch-up, and UI paint.
They are not an end-to-end startup promise.

For the first 9,000 events of recorded session `20260920_201500_e6740439`, three
alternating recorder runs measured median Python CPU **76.39 s with diagnostics
versus 0.297 s in lean mode** (wall time 89.14 s versus 0.303 s). The diagnostic
path applied 836 canary updates; both modes produced the same journal-event hash.
This isolates avoidable recorder work; the helper still has its own required
tracker, journal, and calculation costs.

A separate fixed-batch helper replay over those 9,000 rows produced the same
107 helper packets before and after skipping policy tensors, with SHA-256
`733449f7ee1c40afad2163ebffc114fb676e001ca592d9ea4fec51c19d7c530c`.
Single-run Python CPU was 15.41 s before and 12.48 s after, including first-use
runtime loading. PyTorch was loaded before and absent after. This is an offline
comparison, not a steady-state live CPU measurement.

The offline benchmark compares identical recorded rows with/without sidecars
and verifies their journal sequence/kind/payload hashes agree. It preserves the
recorded monotonic clock. Its Python CPU metric excludes the emulator, injected
Frida agent, GUI, and Node. Compact recordings also exclude the cost of converting
raw Frida graphs into observations. Do not interpret recorder-only savings as a
percentage reduction in total machine CPU.

```powershell
python scripts/benchmark_battle_helper.py --repeats 3
python scripts/benchmark_battle_helper.py --journal logs/direct_reader/SESSION/events.jsonl --max-rows 9000
python scripts/benchmark_battle_helper.py --journal logs/direct_reader/SESSION/events.jsonl --max-rows 9000 --ingest-only --repeats 1
```

No live game session was started or interrupted for validation. Live attach time
and full-system CPU still need measurement during ordinary play.

Validation: **706 passed, 1 failed** across helper/direct-reader tests; **74
passed, 5 failed** across executor and tracker-log tests. The failures are the
existing Mega-ability expectation (`None` versus `Drought`) and five choice-team
fixture expectations. All six also fail with the original CV package, executor,
and tracker imports restored in an isolated test process. The performance
regressions cover lean/full journal parity, no eager optional runtimes, no helper
policy encoding, disabled data loaders, launcher modes, and UI flag propagation.

## Historical browser exploration (no longer planned)

The desired experience is: open an HTTPS website, select the LDPlayer window,
and receive advice computed on the same PC. A host would serve application/data
files; it would not need to receive game frames or perform calculations.

**Feasible through screen capture and browser OCR, subject to a prototype.**
The browser's `getDisplayMedia()` can capture a user-selected application window.
The user must explicitly start sharing and choose the window each session;
the permission cannot be silently retained. See
[MDN screen capture](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getDisplayMedia).
Browser OCR is technically available via WebAssembly, for example
[Tesseract.js](https://github.com/naptha/tesseract.js). This establishes feasibility
of the components, not accuracy or performance on Champions.

The prospective flow is LDPlayer window → permitted video capture → cropped,
change-triggered OCR → tracked battle snapshot → local calculator → browser UI.
OCR and calculations should run in workers so they do not block interaction.
JavaScript/WASM/model files download and can be cached by the browser; there is
no separate Python, Node, extension, or helper installer. This is still local
computation and local resource use.

**It cannot preserve the existing direct-memory route with literally no native
component.** Our reader uses Frida and LDPlayer's ADB connection, not a web API.
The browser ADB library's own documentation says server transport on the web
needs a native TCP-to-WebSocket bridge ([Tango ADB](https://tangoadb.dev/)).
WebUSB handles exposed USB devices, not LDPlayer's local emulator transport.
Chrome's [Direct Sockets](https://developer.chrome.com/docs/iwa/direct-sockets)
targets Isolated Web Apps, not a normal visit-any-website workflow. A PWA alone
does not grant native process/memory access.

The no-install capture route therefore restores the OCR tradeoff: it can only
read information actually displayed, may miss transient text, and needs unknown
state/manual corrections when evidence is absent. Its CPU use may exceed the
lean memory reader; faster operation is not established. Capturing minimized
LDPlayer, DPI scaling, background-tab throttling, and full-battle recognition
need testing on the target browsers.

The current Python orchestration and subprocess-based Node worker cannot simply
be served as a website. The analysis needs a browser-compatible packaging/port
and the simulator needs browser bundling. To avoid divergent fixes, a future
web version should share the simulator/data and snapshot contracts, with golden
replays comparing desktop/browser outputs; duplicated mechanics implementations
would defeat the shared-code goal.

Recommendation for the stated no-install priority: first prototype LDPlayer
window capture plus cropped OCR entirely in the browser and measure accuracy,
missed events, and CPU during a match. If direct-memory fidelity is required,
accept a small local bridge (a portable executable could avoid an installer,
but would still need to be downloaded and run). All calculation can stay local
in either design. No browser app or prototype has been built in this update.
