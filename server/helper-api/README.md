# Helper API staging service

Cloudflare Worker for the desktop helper's user-submitted bug reports and staged
battle-log ingestion. Staging URL:
`https://pokemonchamp-helper-staging.aaronzengsd.workers.dev`.

This is a staging service. The helper's bundled `packaging/helper-server.json` stays blank. Metadata is fetched directly from Pokémon Champions Battle Data; this Worker does not proxy or store it. Battle-log uploads are **disabled** in the deployed Worker (`ENABLE_BATTLE_LOGS=false`) while the public release is under review. The staging bucket is private, and its `battle-logs/` objects expire after seven days.

## Run and test locally

From `server/helper-api`:

```powershell
npm ci
npm test
npm run migrate:local
npm run dev
```

In another terminal, run `node test/smoke-local.mjs`. The smoke test sends a synthetic report and retries it, expecting the same receipt. To test battle logs against the local R2 emulator, run `npx wrangler dev --var ENABLE_BATTLE_LOGS:true` and then `node test/smoke-log.mjs`. A local D1 database and R2 emulator live under `.wrangler/` and are ignored by Git.

## Deploy staging

Wrangler login uses Cloudflare's browser sign-in; do not commit or share its credentials.

```powershell
npx wrangler login
npm run migrate:remote
npm run deploy
```

The staging D1 binding ID is in `wrangler.jsonc`. Apply migrations before deploying a version that uses them. The deployment should report `pokemonchamp-helper-staging.aaronzengsd.workers.dev`. Run the remote smoke check with:

```powershell
$env:HELPER_API_BASE_URL = "https://pokemonchamp-helper-staging.aaronzengsd.workers.dev"
node test/smoke-local.mjs
Remove-Item Env:HELPER_API_BASE_URL
```

Inspect reports in the Cloudflare D1 dashboard, or use a read-only CLI query:

```powershell
npx wrangler d1 execute pokemonchamp-helper-staging --remote --command 'SELECT received_at, receipt_id, helper_version, message FROM bug_reports ORDER BY received_at DESC LIMIT 20'
```

Reports contain only the text the user typed, a random report ID, and helper version. The endpoint limits bodies to 24 KiB, validates a SHA-256 idempotency key, and returns a stable receipt for retries. A rate-limit binding allows up to ten valid reports per source IP per minute; it is an abuse brake, not an identity guarantee. The Worker deletes reports older than 30 days daily at 08:00 UTC. Do not put report text in application logs or expose D1 publicly.

The current battle-log route accepts only the client's gzip JSON **schema v2**: paired redacted human-readable battle messages and machine-readable protocol lines derived from the same parsed subtitles. Full PCB archives, transcripts, raw captions, structural observations, and diagnostics stay on the PC. The route validates an 8 KiB compressed / 64 KiB expanded maximum and at most 256 pairs, then stores a canonical JSON copy in private R2. D1 holds a receipt, format, pair count (in the legacy `event_count` column), sizes, and storage key. Retries use the same SHA-256 receipt. Four uploads per source IP per minute are allowed when enabled. A daily task deletes receipt rows after seven days; an R2 lifecycle rule expires `battle-logs/` objects after seven days. A malformed upload receives no receipt.

The former broad schema v1 failed staging CPU checks on dense 28.3 MB and 42.5 MB expanded uploads and is no longer accepted. The compact v2 route passed staging upload/retry checks with one and 256 paired entries; the latter was 4.6 KB compressed. Three recent local recordings exported to 787–1,385 bytes each after redaction. No actual recording was sent to staging. The deployed route remains `ENABLE_BATTLE_LOGS=false` pending public terms and release validation.

Before pointing a public helper build at this URL, test the newly built portable client on a clean Windows machine, review redistribution terms, and publish service operator/privacy/retention/deletion terms. Use a separate production database, R2 bucket, and Worker when public release is ready.
