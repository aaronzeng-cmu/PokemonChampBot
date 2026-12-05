# Direct upstream metadata and local caching: implementation handoff

Status: implemented 2026-09-26. The implementation follows the six parts below.
Subsequent user direction changed optional manual uploads to opt-in automatic
sharing of newly completed recordings, with reviewed-field redaction and parsed
battle messages retained. The later Bug Report tab sends only user-entered text
after an explicit Send action. These directions supersede the older manual-upload
scope below.
Validation: 469 helper tests passed, 2 skipped; portable stage and frozen ZIP
built; offline frozen self-check and offscreen UI check passed. A limited live API
check fetched the index and one Pikachu record in each format, then validated
and cached both responses in an isolated workspace cache. Clean-machine live
desktop/TLS behavior, emulator use, public redistribution review, and any
upload service remain outside this implementation.

## Objective and scope

Implement direct Champions Battle Data fetching in the desktop helper with persistent, bounded local caching for **both Singles and Doubles**. The helper must start and analyze from available local data without waiting for the network. Our website is for downloads, documentation, release information, and attribution; it must not mirror, proxy, archive, or distribute upstream metadata.

Pipeline: upstream API -> dedicated background fetcher -> validated local cache -> immutable per-battle provider -> existing local analysis.

Implement the desktop pipeline first. Website implementation/deployment, release hosting, accounts, telemetry, server-side battle-log collection, and community-derived statistics are separate milestones. The later opt-in client upload change is recorded in the status above; uploads never go to the upstream data API.

Read AGENTS.md, docs/AGENT_HANDOFF.md, README.md, docs/architecture_map.md, and .cursor/rules/python-environment.mdc first. Use the PokemonChampBot conda environment (Python 3.11). Preserve unrelated worktree changes. All new regulation identifiers and paths must derive from config/regulation.py; do not introduce a second format/regulation switch. Do not attach to the emulator or run live capture for this work.

## Existing implementation to reuse

- scripts/fetch_champions_battle_data.py: HTTP fetching, row normalization, index/form mapping, Singles/Doubles selection, and cache generation.
- src/battle_helper/providers/champions_battle_data.py: provider schema and interpretation of frequencies, spreads, and coverage. Its default loader currently checks HostedServices.cached_meta().
- src/battle_helper/hosted.py: hosted metadata refresh and manual log upload currently share this module. Metadata validation/cache naming currently support Doubles only.
- src/battle_helper/ui/worker.py: AnalysisWorker.initialize() currently calls hosted refresh before constructing the analysis service. Do not replace that call with a longer sequence of upstream requests on the same worker.
- src/battle_helper/service.py: Singles and Doubles currently load data through different branches. Unify their cache selection while retaining explicit provider injection.
- src/battle_helper/ui/controller.py: existing session/battle/lifecycle identities and format transitions.
- src/battle_helper/ui/desktop_services.py: data/sharing status, team imports, and upload controls.
- config/helper_paths.py: user_root() and BATTLE_HELPER_HOME isolation.
- packaging/helper.spec, scripts/build_helper_release.py, and tests/test_battle_helper_hosted.py: packaging and existing compatibility tests.

## 1. Extract a reusable upstream client

Move reusable transport and parsing out of the CLI script into small runtime modules under src/battle_helper/. Keep the script as a thin caller so there is one normalization implementation. Suggested modules: upstream_data.py, meta_cache.py, and meta_refresh.py; follow existing conventions where appropriate.

Use the documented index and per-species battle endpoints for Singles/Doubles. Retain reviewed form aliases and validate returned species identity as well as format. Do not invent a bulk endpoint or follow arbitrary URLs supplied by upstream records. Keep imports free of network activity and training/OCR dependencies.

Inject transport and clocks for tests. Require HTTPS, bounded response sizes, socket/read deadlines, finite JSON numbers, and nested shape validation. Use sequential requests, a conservative configurable delay, limited retries with jitter/backoff, and Retry-After handling. Do not retry permanent client errors repeatedly. Cancellation must interrupt waits; network calls must terminate within their deadlines.

Upstream reference: https://championsbattledata.com/api_guide

## 2. Implement a bounded local cache

Store runtime data beneath user_root()/cache, never in the installed application directory. Partition records by upstream identity, schema version, regulation, battle format, and species; cache the index separately. Use canonical species IDs and safe derived filenames.

Record retrieval time, source timestamp when available, source/version/season provenance, explicit regulation mapping status, and last use. Retrieval time is not evidence that the underlying data is current. Never infer regulation from list ordering or the text "Current" alone; preserve unknown mappings and enforce existing provider eligibility rules.

Use a configurable **24-hour freshness interval** as an application default, not as an upstream guarantee. Fresh records require no network request. Stale valid records can support offline analysis within the retention policy. Missing/invalid records remain explicitly unavailable. Cache negative results briefly to avoid repeatedly requesting unsupported forms.

Validate before atomic replacement and revalidate on load. A partial fetch failure must preserve each failed species' previous valid entry without relabeling its retrieval/source date. Preserve partial coverage honestly. Reject nonfinite values and malformed spreads; do not require move percentages to sum to 100 or normalize away unpublished spread coverage.

Implement a configurable total byte cap and eviction by last use, plus removal of obsolete schema/regulation entries and bounded stale retention. Document concrete defaults before shipping. Keep only the current record for a key; do not accumulate dated archives. Protect active in-memory battle snapshots from eviction effects. Coordinate concurrent helper instances so writes cannot corrupt the cache and routine requests are not duplicated.

## 3. Add refresh scheduling independent of analysis

Create a dedicated I/O worker/coordinator. Both GUI and analysis must become ready from local data immediately. Initialize no network work for imports, offline self-checks, replay, or ordinary offline CLI calculations. Live desktop use may refresh automatically, with an explicit offline setting.

Cache and refresh the upstream index. Prioritize imported-team species and opponents observed in the selected format; remember relevant species between launches. Permit bounded background coverage expansion while idle. Do not automatically fetch all species in both formats at every startup, and do not invent an alphabetic popularity ranking for Singles.

Deduplicate pending work by format/species. Persist freshness and retry cooldowns so reopening the app does not create a request storm. A format change schedules work for that format independently. Missing species discovered during a battle may be queued/fetched asynchronously, but they must not alter that battle's analysis dataset.

Shut down cleanly with cancellation and bounded joins. Report data status through queued/thread-safe messages. Keep network code out of provider loading and calculation methods.

## 4. Pin a provider snapshot for each battle

Use the existing validated session/battle/lifecycle identity plus format to select an immutable provider snapshot. Inspect lifecycle semantics before choosing the exact boundary: a reader reconnect or UI refresh must not accidentally change priors for an ongoing battle.

Only the analysis worker installs providers or mutates BattleHelperService. New cache results become eligible at a safe new-battle boundary, or before a battle starts. Exercise two consecutive battles in the same format as well as Singles/Doubles transitions; replacing providers only on format changes is insufficient.

Preserve explicit --battle-data/file overrides and injected providers as deterministic inputs. Keep replay/offline execution deterministic and network-free. Show missing-data limitations for a cold-cache species; first-encounter coverage can legitimately be incomplete. Never substitute another format's priors.

## 5. Migrate hosted metadata and update the UI

Remove hosted-meta refresh from normal startup and the hosted cache's implicit precedence in the provider loader. Keep upload consent recipient-bound. The later user-directed automatic-sharing change supersedes manual confirmation.

Do not silently migrate old hosted data as if directly fetched. If migration is useful, validate format/provenance and retain its original age/source; otherwise ignore it. Preserve local explicit-file workflows.

Update Data and sharing status to distinguish the upstream metadata source from the optional upload destination. Show Singles/Doubles cache coverage, data age, offline/stale/missing state, refresh progress/failure, and whether new data is pending the next battle. Include upstream attribution and explain direct network access. Do not call data anonymous or imply upstream freshness from a recent fetch.

## 6. Packaging and documentation

Ensure the frozen build includes the extracted client/parser and TLS dependencies without pulling in training, Torch, or OCR. Offline self-checks must remain offline even though metadata no longer depends on helper-server.json.

Inventory bundled third-party snapshots and establish an explicit release policy. For the public direct-fetch distribution, default to omitting these snapshots unless redistribution permission is documented. Keep needed mechanics/dex resources separate from usage metadata. Clean-install behavior must work with no usage cache. Preserve source-development fixtures and user files.

Update docs/HELPER_HOSTED_API.md, docs/HELPER_PORTABLE.md, docs/HELPER_BUILD.md, and docs/AGENT_HANDOFF.md. State that metadata delivery requires no first-party server. Leave website deployment and upstream terms changes outside this implementation.

Source rules: https://championsbattledata.com/api-rules/ (reviewed 2026-09-26). They permit reasonable caching, require attribution, and restrict permanent mirrors/archives and standalone redistribution. Recheck before release; this design is not a claim of blanket permission for bundled datasets.

## Acceptance tests and completion gate

Use fake transport, clocks, and temporary BATTLE_HELPER_HOME for automated tests. Cover:

1. Cold startup without cache reaches a usable UI without waiting for requests; missing priors are explicit.
2. Warm startup makes no upstream requests for fresh required data, including after restart.
3. Expired data refreshes asynchronously; outages and partial failures preserve valid cached records and their true ages.
4. Rate limits, Retry-After, bounded retries, negative caching, cancellation, and persisted cooldowns prevent request storms.
5. Singles/Doubles records remain separate across imports, fetches, restarts, and live format changes.
6. Wrong species/format/regulation, invalid JSON, nonfinite values, malformed spreads, oversized bodies, corrupt files, and interrupted writes cannot poison valid cache entries.
7. Background updates do not change current-battle results; the next battle in the same format receives eligible new data. Reconnects do not repin an ongoing battle accidentally.
8. Concurrent instances and eviction cannot corrupt caches or invalidate active snapshots.
9. Explicit data overrides, replay, self-checks, and offline mode issue zero network requests.
10. Hosted-server configuration no longer controls metadata fetching. Automatic sharing uses fresh recipient-bound consent and does not backfill older recordings.
11. Portable startup, TLS fetching, persistence, later offline analysis, and clean shutdown work for both formats. Use a small deliberate upstream smoke check only after deterministic tests pass; do not download the entire dataset for validation.

Run focused existing provider, hosted/sharing, Singles, worker/UI, and portable tests plus new behavioral tests. Report commands/results and any unverified clean-machine behavior honestly. Do not claim live acceptance from mocked tests.

Deliver implementation, tests, updated documentation, and a concise report of cache/retention defaults and validation results. Do not deploy a site, create external services, configure an upload destination, or change game-reader behavior as part of this task.
