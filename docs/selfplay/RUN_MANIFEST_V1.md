# Offline self-play run manifest v1

`src/doubles/selfplay/provenance.py::run_manifest` is the authoritative writer.
`scripts/audit_selfplay_p0.py` is the first executable producer. This schema is a
project choice; the authors did not disclose their run-manifest implementation.

The JSON envelope contains `schema_version`, `resolved_config`, its
`config_sha256`, `code`, `engine`, `machine`, `baselines`,
`baseline_schedule_sha256`, `artifacts`, `completion_labels`, and
`manifest_sha256`. SHA-256 hashes canonical UTF-8 JSON with sorted keys, compact
separators, literal Unicode, and no NaN/Infinity. The envelope hash excludes its
own `manifest_sha256` field. File hashes cover literal bytes. Tree hashes cover
the sorted list of relative path, byte length, and file SHA-256; absolute roots
are recorded but excluded from tree identity.

Resolved configuration includes the actual regulation and format from
`config/regulation.py`, absolute input/output paths, recipe hash, invocation,
team hashes, all RNG seeds, workload/policy/information mode, limits, contracts,
optimizer status, and attached test evidence. Unknown feature/action/reward/
corpus/split contracts remain explicitly pending until their phases implement
them. No training optimizer settings or compute budget are invented for P0.

Code provenance records HEAD, dirty state, Git status, HEAD/index binary patch
hashes and a source-file manifest, including untracked source. Ignored data,
models, logs, `tmp`, credential/tool state, `.env*`, and team backups are
excluded. Separately referenced teams, checkpoints, registry files, and
simulator inputs are hashed explicitly. Patch bodies are never persisted.

Engine provenance records the original pin and discrepancies, actual HEAD,
package/entry-file versions, dirty source/lockfile state, full simulator tree,
observed module closure and dependency package trees (including the esbuild
native compiler), resolved rules/dex counts, and isolated rebuild comparisons.
All `sim`, `data`, `lib`, `config`, and `dist` files are hashed, including source
maps. JS/data-JSON correspondence follows the inspected upstream build recipe.
This covers more than the entry-file pin; it does not certify a server runtime.

Baseline objects are copied into `<run>/objects/<sha256>/<original-name>` and
verified after copying. Registries and declared team bindings remain distinct;
missing files, mismatched hashes, scheduler-bound entries, and unverified latest
aliases are explicit. Replacing an original alias does not alter its frozen
copy. Historical rules are labels, not automatic current-format validation.

Artifact entries contain absolute paths and file hashes. Raw timing samples,
per-game counters, normalized sets, original probe inputs, test reports and
baseline schedule accompany the envelope. The schedule mirrors BC/PPO roles
and bound teams within common-seed blocks. It is an unexecuted development
screen; P1 team validation and P2 reference policy adapters remain prerequisites.

Diagnostic boundary counts, actionable player decisions, completed turns and
completed games are separate. Preview counts as a decision boundary. A turn
finishing at terminal outcome counts as completed. Caps are censoring, never
draws. Timings describe scripted engine auto-choices with simulator truth;
they include no model inference, Python IPC, observation encoding, or learning.
Repeated fixed-seed blocks are timing repetitions, not independent strength
samples. All three reproduction completion labels remain false.
