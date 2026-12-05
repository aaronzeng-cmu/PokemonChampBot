# Standalone helper release plan

Bench preview addition (2026-10-01): shared source UI can compare saved bench
Pokémon during confirmed forced-switch menus, including pivots and two distinct
choices in doubles. The overlay leaves live observations intact, labels the
preview, and clears on real send-out. Empty startup slots and voluntary switches
leave it hidden. Local engine, UI and recorded KO/pivot checks passed.
Current-field comparison omits entry effects and can use assumed bench
HP/status; a short source live check remains before the paused clean-build step.

Development checklist update (2026-10-01): the user exercised source live steps
1–3, and local replay review completed step 4 for both battles in session
`20261001_102701_7e9ff214` (285 compact steps, 235 KiB compressed journal).
Connected team import, concede-dialog parsing, and the reviewed female Indeedee
tuple were fixed from feedback. A short source live recheck of those fixes
remains. See `HELPER_PRIVATE_ALPHA_VALIDATION.md`; the clean-build pause remains
in effect, and this does not replace final packaged clean-PC validation.

Pre-build feature review (2026-10-01): the requested saved-team, common native
preview form, startup-scan, compact replay, and optional parsed-log sharing
changes are implemented in the shared source helper, including one team-paste
action with shared history and party-driven matching for both formats.
The helper suite passed 520 tests and the local Worker passed its nine tests plus a synthetic upload/
retry smoke check. No private recording was sent. The latest source changes
have not been tested as a clean-PC build. The user-requested stop before a clean
build remains in place; the recovery/performance matrix below, operator terms,
redistribution review, and production service remain separate release gates.

Status update (2026-09-30): the current private `compact-replay` ZIP passed one
clean-PC live Doubles battle and journal replay. The 13.9-minute session ended
cleanly; all 169 replay steps from the preferred start were usable and its
finished folder was 163 KiB. See [the validation checklist](HELPER_PRIVATE_ALPHA_VALIDATION.md).
Consecutive battles, reconnect/device loss, second launch, update/rollback,
and whole-session CPU/memory measurements remain. The user requested a stop
before preparing a clean build to review desired features. No public download
or battle-log upload has been enabled.

Status update (2026-09-26): the informational website and bug-report service are
deployed to Cloudflare staging. A broad-upload prototype exceeded Worker CPU
limits and was replaced by bounded paired parsed text and protocol lines.
The compact service passed staging tests but remains disabled publicly.
The earlier portable ZIP passed an isolated same-machine
offline check after extraction. No public helper download has been published.
See [portable usage](HELPER_PORTABLE.md), [the hosted-service contract](HELPER_HOSTED_API.md),
and [the staging service](../server/helper-api/README.md). The original
2026-09-22 implementation audit and acceptance criteria continue below.

Implemented: shared Python package/entry points; lean portable Windows bundle;
portable resources/user paths; bundled Python/Qt/Node/simulator/Frida components;
reader subprocess dispatch, profile/build checks and owned-child shutdown;
explicit log retention cleanup; local startup/analysis timing; hosted metadata
refresh with validated offline cache; and consent-bound, manually selected log
uploads. The initial ZIP contains the lean profile. Standard/OCR remains available
from the same source; its heavy diagnostic dependencies are not in this ZIP.

Validation: 526 helper/reader tests passed after updating the stale Mega-ability
test to expect the already-implemented Drought resolution. The frozen executable
passed offline analysis and Qt-window checks from a different working directory
with Python/Node absent from PATH: 16 damage results, four speed profiles, no
torch/OpenCV/tap-executor imports. Tests use local/fake hosted transports; the
real server was not configured at that point. A clean Windows/LDPlayer live test,
whole-session CPU/memory measurements, and redistribution review remain release
gates. Earlier audit and proposed acceptance criteria follow for context.

## Latest recording audit

The newest saved reader session is `20260921_233109_73fdea04`, spanning
September 21, 23:31:09 to September 22, 00:23:32 EDT (52 minutes 23 seconds).
This is a recording session with four world-root acquisitions, not a verified
one-match boundary. Its last root acquisition was at 00:06:07 EDT.

Evidence:

- `logs/direct_reader/20260921_233109_73fdea04/manifest.json` records
  `helper_only=true`, `battle_log=false`, `a6_canary=false`, `native_ids=false`,
  `record_screens=false`, and `compact_journal=true`.
- The directory contains only the captured agent, manifest, summary, and
  `events.jsonl`. No archive, transcript, canary, native-ID, or screenshot
  sidecars were produced. The lean recorder configuration was effective.
- All 43,974 JSON journal rows parsed, with consecutive sequence numbers.
  This proves journal continuity, not complete observation coverage or correct
  advice for every game event.
- The current `start_battle_helper_lean.cmd` file was created at 00:25:50 EDT,
  after this session ended. The journal does not identify the launcher or host
  code revision. It supports use of the earlier lean configuration, but does
  not establish use of the subsequently created, separately named launcher.
- First text-ready was 35.14 seconds after the recorded attach request; the
  agent itself reported 27.551 seconds of initialization. Battle-UI readiness
  arrived at 73.47 seconds and the first owned world root at 84.13 seconds.
  These are reader milestones, influenced by the current game screen. They
  exclude observer preparation before attach and do not measure UI startup.
- The last event sequence reports `detached: device-lost`, with `crash=null`,
  followed by `cleanup_error: script is destroyed` and exit code 1. This is
  an interrupted reader session, not a clean shutdown. The log cannot establish
  whether LDPlayer was deliberately closed or connectivity failed.
- The journal occupies 245,559,422 bytes (234.18 MiB). Diagnostics were removed,
  but the required observation journal still needs a retention policy for
  repeated everyday use.

There is no historical process CPU, memory, UI-ready timestamp, or rendered
advice-latency telemetry. Consequently, the saved battle cannot prove a total
CPU percentage reduction or identify which host-side import/tensor optimizations
were loaded in that process. Earlier offline comparisons are documented in
[the performance notes](battle_helper_performance.md).

### Offline validation using this session

Ran the existing benchmark against the first 9,000 events of this session,
once per mode, using the current checkout in the `PokemonChampBot` environment:

```powershell
python scripts/benchmark_battle_helper.py --journal logs/direct_reader/20260921_233109_73fdea04/events.jsonl --max-rows 9000 --repeats 1
```

- Diagnostic recorder: **68.640625 CPU seconds**, 79.971601 wall seconds;
  1,533 canary updates applied.
- Lean recorder: **0.531250 CPU seconds**, 0.530807 wall seconds.
- Both wrote identical sequence/kind/payload content, SHA-256
  `6784a79d5b690c51d3365edde001de428ff9c91597c31549e03d8fae7ebfb7c9`.
- Fresh-process imports took 0.371 seconds for helper ingress and 0.073 seconds
  for the reader; neither loaded torch, cv2, or the tap executor.

Raw output is saved locally at `tmp/helper_latest_session_performance.json`.
This is a single offline comparison on a prefix of the session, not a replay of
only its last battle, an end-to-end advice comparison, or captured live telemetry.
It verifies that skipping the diagnostic writers avoids substantial work while
preserving the compact journal. It excludes helper analysis, Qt, Node, LDPlayer,
injected-agent work, and conversion of raw native graphs into compact rows.
The code used for the replay is today's checkout, not a reconstructed historical
host build. No live attachment was started or interrupted for this audit.

## Recommended deliverable

A Windows x64 portable ZIP containing a native helper executable and its runtime
files. The user extracts it, imports their team, selects their LDPlayer instance,
and launches the helper. Python, conda, Node installation, a source checkout,
and an adjacent Showdown development checkout should not be user prerequisites.
LDPlayer, the installed supported game build, and the reader's existing root/ADB
requirements remain prerequisites.

Start with a PyInstaller **one-folder** build. It can include Python and Qt;
bundle the tested Node runtime and required compiled simulator files as explicit
resources. One-file executables unpack their dependencies on startup, so they
are a poor first target for this startup-sensitive app. This recommendation is
based on [PyInstaller's packaging modes](https://pyinstaller.org/en/stable/operating-mode.html),
not a measured packaged-build result.

## 1. Establish one shared, installable codebase

Keep development in this repository. Add `pyproject.toml`, an explicit package
inventory, version metadata, and entry points. Define minimal dependency groups
for analysis, desktop UI, live reader, and optional diagnostic/OCR/training
features. Use a resolved Windows/Python dependency lock for releases; the current
open-ended core requirements are not a reproducible lock. See the
[Python packaging guide](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/).

Retain one implementation of contracts, state tracking, analysis, mechanics,
providers, UI, and reader. Standard and lean remain profiles, as they are in
`src/battle_helper/runtime.py`; neither gets a copied calculator. Package the
shared code once and build both entry points from that exact version. Existing
OCR/control entry points continue to consume the same shared modules.

Audit the transitive dependency closure starting at `src/battle_helper/cli.py`,
`direct_ingress.py`, and `src/cv_bridge/direct_reader.py`. Move shared modules
only when necessary to remove unwanted dependencies; preserve compatibility
imports for existing callers. Exclude OCR, training models, tensor libraries,
and tap executors from the lean release. Dynamic imports require explicit build
hooks, so import laziness alone is not proof of a small frozen bundle.

Acceptance: both profiles pass the same reference-board and replay checks; a
minimal installation works outside the repository with OCR/training libraries
absent. An installed artifact must not silently import source from this checkout.

## 2. Make paths and data independent of the checkout

Separate read-only application resources from writable user state. Replace
repo-root assumptions in `config/settings.py`, `live_session.py`,
`direct_observer_host.py`, and `observation_adapter.py` with a shared runtime
path service. Store user teams, settings, caches, recordings, and logs beneath
`%LOCALAPPDATA%/PokemonChampHelper`; keep lean/standard settings distinct.
Resolve bundled files using supported
[frozen-runtime paths](https://pyinstaller.org/en/stable/runtime-information.html).

The explicit resource inventory must include:

- The Node worker and supporting JavaScript, tested Node executable, pinned
  compiled Showdown runtime and its actual runtime dependencies.
- The regulation-selected dex, approved usage/public-team datasets, and
  a labeled example board. Preserve `CURRENT_REGULATION` as the single switch.
- The passive reader's JavaScript, native preview probe, and reviewed lookup tables. Currently
  `direct_mdid.py` and `direct_field_review.py` load production data from
  `tests/fixtures/direct_reader`; move those tables to package resources and
  point tests at the same source. Missing tables must produce an explicit
  health failure instead of silently reducing advice coverage.
- The version/hash-matched observer binary, currently expected under
  `tmp/direct_reader`, subject to its redistribution requirements. Installed
  game metadata should be obtained from the user's own installation and cached
  by validated build identity; do not bundle a developer's metadata dump.

Use an allowlist for release contents. Exclude personal teams, `.env`, recordings,
training checkpoints, development caches, and unrelated test assets. Verify
redistribution permissions and include the required notices for bundled code,
Qt/Node/Frida, simulator data, icons, and third-party datasets. Inventory first;
no licensing conclusion is implied by this plan.

Acceptance: extract into a directory with spaces, run from a different working
directory, and start with no `tmp/`, `tests/`, sibling checkout, or developer
configuration available. Required data must load; optional data must show its
availability explicitly. Writing settings must not require installation-folder
write access.

## 3. Support packaged reader startup and everyday operation

Replace the hardcoded conda launch commands and default LDPlayer path with
executable entry points and discoverable/configurable ADB location and serial.
Provide a short setup flow for device selection, prerequisite checks, and team
import. Never default to the developer's live team.

`live_session.py` currently launches `pythonw -m src.cv_bridge.direct_reader`.
A frozen app cannot assume its executable is a Python interpreter. Introduce
an explicit internal reader subcommand or a separate reader executable, backed
by the same reader module. Dispatch that mode before UI imports to avoid
recursive UI startup. Adapt process discovery and PID ownership to packaged
executables; preserve the one-reader/profile-matching checks.

Define reader ownership and shutdown: close an owned child cleanly when requested,
leave deliberately shared sessions alone, and show device loss accurately.
Reconnect must reset stale state and reacquire validated observations before
showing advice. Fix misleading failure text that says snapshots never arrived
when a reader actually disconnected after a long session.

Add bounded retention across sessions, not just the current per-session limits.
Rotation must preserve ordered consumption and replay continuity; never delete
an active segment. Retain short, opt-in diagnostic exports for troubleshooting.

Acceptance: packaged start/stop, second-launch detection, device disconnect,
reconnect, game update rejection, missing resources, and unavailable calculation
worker are exercised. No stale advice or orphan owned worker survives a failure.
The helper stays passive and cannot send game input.

## 4. Measure and address the remaining performance costs

Add lightweight local measurements for launcher/profile/build identity; UI shown;
observer prepared; attach requested; text/world ready; first advice rendered;
journal backlog; and analysis latency. Sample CPU time and memory separately for
UI, reader, and Node at a low frequency. Measure emulator impact separately;
reader-process CPU does not include injected agent work inside LDPlayer.

Run cold and warm launches and a complete representative match on the same
machine/build. Compare matched runs and report variability, rather than assigning
all differences between unrelated battles to the optimization. Include idle,
active turn, reconnect, and long-session journal catch-up.

Prioritize the reader's initialization and discovery work, whose delay is visible
in the latest journal. Profile validated metadata caching, repeated scans, and
unchanged observations before changing polling. Preserve freshness, ordering,
identity checks, and uncertainty handling; skipping diagnostics must not become
skipping correctness checks. Investigate UI/service work only where the new
measurements show meaningful cost.

Acceptance: reproducible startup and resource measurements, preserved reference
outputs, bounded journal growth, and measured analysis latency against the
existing provisional 250 ms analysis budget. Set whole-app CPU/startup targets
after collecting a live baseline; no such target is proven today.

## 5. Build, test, and distribute one coherent release

Build on Windows from a clean revision and locked dependencies. Produce a manifest
covering application version/commit, profile, Python and Node versions, dependency
lock hash, simulator revision, dex/data hashes, protocol versions, agent hash,
observer version/hash, and supported game build identity.

Validate that the lean bundle excludes heavy optional runtimes. Run the shared
reference and replay suites against both installed profiles, then smoke-test the
frozen executable on a clean Windows account/machine without Python or Node on
PATH. Test setup, multiple LDPlayer instances, full match, consecutive matches,
failure recovery, long-session disk growth, and update/rollback with user data
preserved. Triage existing documented test failures before declaring a green
release baseline; do not waive them merely because they predate packaging.

Publish lean and standard artifacts from the same tag/version. A bug fix in shared
code triggers both builds and their shared tests. Include version compatibility
checks when reusing an existing reader, beyond the current profile-only check.
Update the complete app/runtime/data bundle together; leave user data outside it.
Previously downloaded copies cannot receive a bug fix until updated, so display
the build identity and provide a clear replacement/rollback procedure. Begin
with manual ZIP updates and a private alpha; an updater/installer can follow.

Acceptance: one reproducible private-alpha ZIP that works away from this checkout,
has a reviewed resource inventory and notices, and passes the clean-machine/live
matrix. Public release follows that evidence, not the existence of an executable.

## Suggested implementation order

First package the shared library and prove an offline example runs from a clean
installation. Next make resources/paths portable and add the packaged reader
entry point. Then build the portable ZIP, collect live performance measurements,
and fix the concrete startup/lifecycle findings before private-alpha validation.
This keeps packaging failures distinguishable from live-reader failures and
preserves the existing helper while the release artifact is developed.
