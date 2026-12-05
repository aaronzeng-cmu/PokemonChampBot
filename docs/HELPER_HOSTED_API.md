# Helper network and optional upload contract

## Direct metadata

The live desktop helper fetches ranked usage and spread data directly from
[Pokémon Champions Battle Data](https://championsbattledata.com/api_guide).
There is no first-party metadata endpoint or metadata service to deploy.
The helper requests `/api/index` and selected
`/api/battle/{Singles|Doubles}/{showdownId}` records over HTTPS. It attributes
the source in Data and sharing status. Its format identity comes from
`config/regulation.py`. The upstream [API rules](https://championsbattledata.com/api-rules/)
allow reasonable caching, require attribution, and limit permanent mirrors and
standalone redistribution; recheck them before a release.

Only live desktop sessions schedule background requests. The window and local
analysis start from existing data immediately. Imported and observed species
have priority; the helper does not download the full index's species in either
format. The user can select **Helper → Use metadata offline**, or launch with
`--offline`. Offline calculations, replay, imports, and self-checks make no
metadata requests. Results fetched during a battle become eligible when the
next battle starts; the current battle keeps its pinned provider snapshot.

Validated Singles and Doubles records live separately under the per-user
`cache/championsbattledata.com` directory. Successful records are fresh for 24 hours and usable
offline for up to 14 days. Missing records are cached for six hours. The cache
has a 32 MiB cap and discards obsolete schema/regulation entries. Failed fetches
keep previous valid records and their original dates. A cold or expired cache
can leave species without usage priors; the UI reports coverage and age.
No old hosted snapshot is silently imported as direct-source data.

## Explicit battle-log uploads

The staging Worker is deployed at
`https://pokemonchamp-helper-staging.aaronzengsd.workers.dev` with a private D1
database and R2 bucket; see [server/helper-api](../server/helper-api/README.md).
The battle-log route was tested with synthetic data but is currently disabled
in the deployed Worker. The bundled
`packaging/helper-server.json` has an empty `base_url`, so uploads are unavailable
until an HTTPS destination is deliberately configured. For development,
`BATTLE_HELPER_SERVER_URL` can set the destination. This configuration has no
effect on metadata fetching. Never put privileged credentials in the public
client configuration. Redirects are rejected.

The sharing confirmation text is: “Agree to share your battle data to help
improve helper”. The menu action says **Automatically share parsed battle logs**.
The setup and menu prompts explain the paired readable/machine-readable text,
8 KiB cap, recipient URL, redaction limits, and that screenshots and raw
observations stay local. Consent remains off until the user accepts.

Automatic sharing defaults off. Consent is stored locally and bound to the
destination URL; changing recipients requires new consent. Old manual-sharing
consent does not enable automatic sharing. Enabling sharing records an opt-in
time and does not backfill older finished recordings. New compact recordings
are eligible after the recorder closes them; the desktop checks in the
background and again on the next app start. The app does not wait for an upload
during shutdown. A local receipt ledger prevents repeat sends after server
acknowledgment. Failed attempts wait at least five minutes before retrying.
Only four recordings are attempted per scan. The user can turn sharing off at
any time; an in-flight request cannot be recalled.

POST `{base_url}/v1/battle-logs` with `Content-Type: application/json`,
`Content-Encoding: gzip`, and `Idempotency-Key: <SHA-256 of compressed body>`.
The uncompressed object has `schema_version: 2`, `helper_version`, `format_id`
(null for legacy/unknown formats), `failed`, `truncated`,
`redaction: "battle-text-redacted-v1"`,
`representation: "paired-parsed-text-v1"`, and a `messages` array. Each entry
contains one redacted `human` subtitle and a `machine` candidate protocol line
derived from the redacted subtitle; `machine` is null when that interpretation
cannot be rendered. The line is parser output, not an authoritative game-state
record. Only subtitles recognized by the existing battle-log parser are
eligible. A subtitle wrapped across visual lines is normalized into one line
before parsing and redaction. The complete machine PCB archive and human transcript remain local,
as do unparsed captions, structural observations, scripts, screenshots, the
device manifest, raw memory graphs, diagnostics, device IDs, timestamps, and
sequence numbers. Known player names and common contact/path identifiers are
redacted before either representation is produced. A name not recognized by
the redactor can remain in a message; species and team choices can also
identify a match. The export is not anonymous.

Only completed compact recordings are eligible. The source scan is bounded at
512 MiB, 500,000 rows, and 1 MiB per row. The excerpt has at most 256 pairs,
512 UTF-8 bytes per text/line, 64 KiB expanded, and **8 KiB compressed**;
the `truncated` flag marks omitted entries. It leaves recordings unchanged and
skips recordings with no parseable battle messages without sending a request.
Turning sharing off is checked again after export. The bound is per completed
recording, which can contain more than one battle.

On accepted or already-stored content, return HTTP 200 with
`{"schema_version": 1, "receipt_id": "<stable server receipt>"}`. The client
caps responses at 64 KiB. A timeout leaves delivery uncertain; automatic retry
uses the same idempotency key. The staged service validates schema v2,
deduplicates by the compressed-body digest, and enforces size and rate limits.
It stores only a canonical allowlisted JSON copy in private R2; submitted gzip
bytes are not retained. The private staging R2 bucket expires objects after
seven days, and the daily D1 job removes receipts after seven days. The older,
broad schema v1 is rejected. Production storage,
access, retention, and deletion terms must be published before inviting uploads.

Local readiness check (2026-10-01): eight finished compact development
recordings exported to 774–2,007 compressed bytes each after wrapped-text
normalization. Seven were complete without truncation; one reached the
256-message cap. One 1,349-byte export contained 122 paired messages and passed
the Worker's schema-v2 validator locally, with no network request. The background
queue skips a folder that vanishes while eligibility is checked. A malformed
boolean opt-in timestamp is rejected so it cannot backfill old recordings.
The complete helper Python suite passed (520), Worker tests passed (9), and a
local Worker accepted a synthetic gzip upload and returned the same receipt on
retry. Clean-PC and deployed-service upload checks are deferred; the
Worker configuration keeps `ENABLE_BATTLE_LOGS=false` and the bundled
destination remains blank. Live deployment state was not rechecked.

## Explicit bug reports

The **Bug Report** tab has a text field and **Send bug report** button. It makes
no request until the user presses Send. It attaches no recording, device
diagnostics, account information, screenshot, or metadata cache. The helper
requires 10–4000 characters and sends only the entered message, a random
`report_id`, `schema_version: 1`, and `helper_version` as JSON to
`POST {base_url}/v1/bug-reports`. The request has `Content-Type:
application/json` and a SHA-256 `Idempotency-Key`. A valid reply is HTTP 200
with `{"schema_version": 1, "receipt_id": "<server receipt>"}`. The form retains
text on failure and clears it only after acknowledgment. The Send button is
disabled when no server is configured. This endpoint is available on the
staging Worker above. The release build still has no server URL.
