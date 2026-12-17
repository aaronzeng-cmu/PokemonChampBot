# Building the portable helper

Use the `PokemonChampBot` Python 3.11 environment on Windows. Build inputs are the
pinned simulator in `vendor/showdown-engine/` (`python scripts/setup_showdown_engine.py`, or
pass `--showdown`), the dex bundles for `CURRENT_REGULATION`
(`python scripts/refresh_battle_helper_data.py --dex` and `--format singles --dex`) and the pinned
observer binary in `vendor/direct_reader/` (`scripts/setup_direct_reader.ps1`). The build
workspace is `build/helper-release/`; the ZIP lands in `dist/`. End users need neither
checkout nor Python.

```powershell
conda activate PokemonChampBot
python -m pip install --target build/helper-build-tools -r packaging/requirements-build.txt -r requirements-reader-runtime.txt
python scripts/build_helper_release.py
```

The builder checks the resolved runtime dependency versions against
`packaging/requirements-helper-windows.lock`. If updating dependencies deliberately,
review the environment first, then use `--refresh-lock` and commit the reviewed
lock with both source launcher changes. A clean Windows build environment should
install that runtime lock and `packaging/requirements-build.txt` before building.
The temporary build-tools directory keeps packaging dependencies out of the
current training environment.

`--showdown PATH` and `--node PATH` select explicit build inputs. `--stage-only`
prepares/validates resources without freezing. Normal builds produce
`dist/PokemonChampHelper/PokemonChampHelper.exe` and a versioned Windows ZIP.
The ZIP contains the lean runtime; full standard/OCR entry points remain source
entry points using the same shared modules and version.

`packaging/helper.spec` includes the reviewed native preview probe and certifi TLS
certificate bundle, and excludes text
OCR/training/tap runtimes and unrelated optional rendering/server packages.
The staging inventory copies required simulator/data, reviewed reader tables,
a self-contained example and the reviewed preview identity table and probe,
Node, and the hash-checked Frida observer. It omits third-party
Champions Battle Data and Pikalytics usage snapshots, public team pastes, and
opponent CSVs from the portable stage by default. The builder rejects a staged
usage snapshot and records this policy in the manifest. Mechanics/dex inputs
remain bundled for offline analysis. Source-development fixtures and user files
are unaffected. It never copies personal live
teams, `.env`, game metadata dumps, battle recordings, or the whole repository.
The bundled optional upload-server configuration defaults to an empty URL;
direct metadata fetching uses the upstream HTTPS API without that configuration.

The release manifest records source/resource hashes, dependency versions, code
and simulator commits/dirty status, build-tool versions, Python/Node versions,
format identity, and a content-derived build ID. Dirty working trees are explicitly
marked; the current artifact is a local private alpha, not a reproducible public
release from a clean tag. Node, simulator, observer and data content hashes pin
the actual build inputs even when their source trees contain local changes.

To build the shared Python library wheel (not the self-contained end-user app):

```powershell
$env:PYTHONPATH = "$PWD/build/helper-build-tools"
python -m build --wheel --no-isolation
```

The wheel is useful for shared-code development and existing project consumers;
external simulator/runtime data remain explicit inputs. The portable ZIP bundles
those inputs for end users.

## Verification

The executable provides offline checks:

```powershell
PokemonChampHelper.exe --self-check C:/writable/check.json
PokemonChampHelper.exe --self-check C:/writable/replay-check.json C:/recording/events.jsonl
PokemonChampHelper.exe --self-check-ui C:/writable/helper.png
```

Without freezing, run the same check on a `--stage-only` bundle from source (Frida comes from the
build-tools folder):

```powershell
$env:BATTLE_HELPER_RESOURCES = "$PWD/build/helper-release/stage"; $env:PYTHONPATH = "$PWD/build/helper-build-tools"
python scripts/run_portable_helper.py --self-check
```

On 2026-12-05 the staged M-D bundle passed it: `showdown_commit` `fa76963`, format
`gen9championsvgc2026regmd`, 16 damage results, four speed profiles, no heavy runtimes loaded.

The first verifies resources, observer hash, Frida import, simulator startup, and
four-profile/16-result example analysis. The optional journal exercises guarded
ingress until three helper packets are produced. The UI check renders the example
and closes; use `QT_QPA_PLATFORM=offscreen` for headless tests. These checks do not
attach to LDPlayer, fetch metadata, or upload logs. A clean install starts with
no usage priors; live desktop use progressively fills its per-user Singles and
Doubles cache. Use `--offline` or the persisted menu setting to suppress direct
requests during live use.

On 2026-09-26, the ZIP rebuilt with the compact paired-log exporter matched its
SHA-256 checksum file. The previous private-alpha ZIP was retained under
`tmp/helper-release/pre-compact-build` (historical location) for rollback.
After extraction into a path with spaces and launch from a separate working
directory with Python/Node absent from PATH, `--self-check` exited 0 with 16
damage results, four speed profiles, 392 indexed icons, and no optional runtime
imports. `--self-check-ui` exited 0 and produced an offscreen screenshot. These
checks were on the development machine; a separate clean Windows/LDPlayer live
test is still required.

On 2026-09-27, the ZIP was rebuilt after the paste importer, first-run setup,
saved-team auto-connect, and terrain-detail changes. The prior ZIP and checksum
were retained under `tmp/helper-release/pre-20260927-setup-build` (historical location). The new ZIP's
SHA-256 matched its checksum file and contained no usage snapshot. After fresh
extraction into a path with spaces, with Python/Node absent from `PATH`, the
frozen `--self-check`, three-packet journal `--self-check`, and offscreen
`--self-check-ui` all exited 0. The report contained 16 damage results, four
speed profiles, 392 indexed icons, and no heavy optional imports. These were
offline checks on the development machine; a separate clean Windows/LDPlayer
live test is still required.

The 2026-09-27 first-run follow-up ZIP was rebuilt after making setup appear
even when an older helper has already saved a team, adding an optional setup
sharing checkbox, and keeping LDPlayer connection state visible. The previous
ZIP and checksum are under `tmp/helper-release/pre-20260927-first-run-build` (historical location).
The new ZIP matched its SHA-256 checksum, its manifest matched the edited UI
sources, and it contained no usage snapshot. From a fresh extraction in a path
with spaces and with Python/Node absent from `PATH`, frozen `--self-check` and
offscreen `--self-check-ui` both exited 0. The helper test suite passed 481
tests with 2 skips. A live LDPlayer connection was not attempted in this check.

Tests for direct upstream validation, bounded cache/refresh, battle pinning,
offline UI, upload de-identification/consent, runtime portability, launch
ownership, matching builds, cleanup, and the original helper are under
`tests/test_battle_helper*`.
Use a unique workspace-local pytest `--basetemp` and a workspace-local
`BATTLE_HELPER_HOME` when running under the sandbox. Avoid changing real user
settings or existing recordings for tests.

Public release still requires a clean tag/build environment, the remaining
clean-machine recovery/performance matrix, reviewed redistribution terms/notices for every bundled
component and dataset, a recheck of upstream API rules, and an upload-service
retention/authentication policy before enabling log collection. Existing
collected Python/simulator notices are included;
their presence does not complete the remaining redistribution review.
