# Temporal capture, state reconciliation, and raw-frame replay

Enable the capture foundation with `--record-frames NEW_DIRECTORY`, and the
four-part candidate with `--temporal-control` on the existing shadow command. One worker owns
ADB screen capture; perception, debug screenshots, and action verification share
its frames. Capture continues while OCR or action handling is busy. ADB PNG is
still the default. `--capture-backend adb-raw` removes device PNG compression;
`--capture-backend adb-gzip` uses fast lossless gzip compression of raw pixels.
All three preserve the existing image resolution, BGR output, and tap mapping.
Raw modes require the modern 16-byte Android screencap header and supported
8-bit/RGB565 sRGB or unspecified-color pixels. Unsupported formats, truncation,
and corrupt gzip data fail explicitly; there is no silent backend fallback.
Use `adb-png` if the device does not support the raw format or `gzip -1`.

With temporal control enabled, the loop processes retained frames in order,
coalescing only consecutive identical images. Historical frames contribute events
and manual-preview evidence but cannot decide or navigate. Only the newest fresh
frame may produce a command. Without this flag, the loop retains latest-frame
consumption.

## Operator capture

For the next no-tap canary, run this from the repository in **Command Prompt**:

```cmd
scripts\capture_no_tap.cmd
```

The launcher creates a fresh recording name, auto-detects the saved team, uses
`--capture-backend adb-gzip --capture-interval 0.5 --poll 0`, and stops after one
battle. It never supplies `--live`. The initial 2 fps cap is deliberate: the
09:37 battle needed about 0.39 seconds to process an animation frame. Unrestricted
capture near 3.7 fps can outpace that consumer. Review observed frame age and
evidence loss before raising the rate; increasing the buffer only delays overflow.
The original manual command below still works with the default PNG backend.

Use the current v1 command in [live_marginal_shadow.md](live_marginal_shadow.md),
with these additional arguments (leave `--live` absent):

```powershell
  --record-frames logs/cv_bridge/raw_frames/current_v1_canary_01 `
  --temporal-control `
  --capture-interval 0.15 `
  --frame-buffer-size 32
```

Choose a new recording directory for each run; existing directories are rejected.
Keep the first run to the existing one-battle canary. Only the human operator
starts Champions sessions, per [AGENT_HANDOFF.md](AGENT_HANDOFF.md).

The capture interval is a target between capture starts, not a promised frame
rate. ADB latency, decoding, and machine load can reduce the achieved rate. PNG
compression and image writes use a separate bounded queue. Queue overflow emits
`archive_drop`; it never silently presents an incomplete archive as lossless.
The in-memory recent-frame buffer and writer queue each hold at most the configured
number of frames. Raw PNGs on disk are retained until the operator removes them;
debug screenshot pruning never deletes them. Prefer bounded battle sessions.
The main loop rejects cached frames older than `--max-frame-age` seconds since
capture start (default 2.0), recording an `observation_wait` when no fresh frame
arrives. This prevents a stalled capture worker from supplying an old command HUD.
Temporal control also checks freshness after perception and before live execution
after policy computation. The default age limit may need measurement against
actual OCR latency; increasing it trades freshness for availability.

## Reconciliation and acknowledged actions

`board_reconciliation.py` separates raw readings from accepted tracker updates.
A missed identity transition can recover after two distinct strong HUD readings
within five seconds, constrained by the known roster, brought team, HP evidence,
and faint history. Rejected identity readings cannot overwrite the old occupant's
HP. Empty HUDs need corroboration; duplicate identities, unknown or invalid HP,
and unresolved fields block model input. Reports retain per-slot provenance and
the reason for each wait. Existing team/preview contract failures remain blocked.

Missing buffered frames or capture intervals longer than the configured age limit
mark event history incomplete. HUDs cannot reconstruct missed boosts, weather,
or items, so this condition blocks further battle decisions until a new battle.
This conservative behavior can miss command windows; acceptance labels count
those misses as failures.

`action_acknowledgement.py` records requested, sent, and visibly acknowledged
transactions. Live doubles moves, targets, switches, and supported navigation
plans verify their starting screen and require a new post-input frame showing
the expected transition. A reversible menu opener may retry once while the same
screen and command slot remain visible. Confirmations and targets never retry.
An unacknowledged action blocks further battle commands until reset while event
observation continues. Move/switch commitments follow acknowledgement; shadow
recommendations do not become observed moves.

This is an opt-in candidate, not a validated autonomous controller. Screen
transitions are evidence of acceptance, not proof of every game mechanic or OCR
identity. The operator can exercise capture/reconciliation in no-tap shadow mode;
transaction behavior has offline tests but still needs hardware validation.

## Recording contents

- `recording.json`: schema, settings, coordinates, code fingerprints, policy
  identity when available, selected team contract, encoding environment, and
  recognizer status.
- `frames/000000001.png`, etc.: unmodified BGR capture pixels encoded as PNG,
  identified by monotonically increasing capture-attempt IDs.
- `frames.jsonl`: capture start/end times, successful image/checksum records,
  failures, writer overflow, processing starts/results/errors, verification reads,
  and shutdown status. Writer completion order can differ from capture order;
  replay sorts by frame ID.
- Copies of the manifest-bound team profile/export/manifest and, when enabled,
  the typed vocabulary. Replay verifies their hashes and uses these copies.
- With `--auto-team`, `team_pool/<index>/` snapshots every registered candidate.
  Replay restores the pool and repeats preview detection; `team_detection` control
  evidence records the chosen fingerprint and ambiguous/incomplete reads.

Host monotonic capture start/end bound the screen's unknown acquisition time.
`frame_age_s` measures time since capture completion; `frame_age_upper_bound_s`
includes capture latency. Processing records and battle/model-context logs share
the originating frame ID. A verification read waits for a new capture attempt,
including when Windows returns identical consecutive clock values.

## Offline replay

Use the repository's `PokemonChampBot` environment. These commands construct a
sealed replay bridge; they neither connect to ADB nor send input.

```powershell
conda run --no-capture-output -n PokemonChampBot python -m scripts.replay_raw_frames `
  logs/cv_bridge/raw_frames/current_v1_canary_01 `
  --output logs/cv_bridge/analysis/current_v1_all `
  --mode all

conda run --no-capture-output -n PokemonChampBot python -m scripts.replay_raw_frames `
  logs/cv_bridge/raw_frames/current_v1_canary_01 `
  --output logs/cv_bridge/analysis/current_v1_observed `
  --mode observed

conda run --no-capture-output -n PokemonChampBot python -m scripts.replay_raw_frames `
  logs/cv_bridge/raw_frames/current_v1_canary_01 `
  --output logs/cv_bridge/analysis/current_v1_delayed `
  --mode buffered --processing-delay 1.5 --drop-every 10
```

`all` processes every archived frame in order. This is an offline evidence-coverage
comparison, not proof that live OCR can sustain that rate. `observed` selects the
exact original main-loop frame IDs at their recorded observation times; it rejects
an archive missing any of those images. `latest` simulates capture time with a
constant processing delay plus the recorded polling interval, selecting only
frames available at each virtual poll. `--drop-every N` omits every Nth archived
frame before selection. `latest` also honors the recorded frame-age limit.
`buffered` uses the same virtual polls but feeds retained intervening frames into
the ordered consumer, enforcing buffer limits, history gaps, and historical-frame
restrictions. It enables temporal control. Use `--temporal-control` explicitly to
apply the candidate to older recordings in other modes. `observed` restores
recorded historical-frame flags and evidence-gap boundaries as well as frame IDs.
Virtual time controls scheduling without wall-clock sleeps
or global clock patches; current OCR runtime does not affect selected frame IDs.

All modes use the actual `PerceptionModule` and `ShadowLoop.process_packet` →
`process_frame`, event pipeline, and tracker. Replay preserves the recorded
manual-preview and shadow-observation gates. An inert policy preserves decision
indexing when the original had a policy; learned actions, search recommendations,
tap execution, and live control recovery are not reproduced. Observed-frame mode
therefore means identical main-loop **input frames**, not identical execution of
an autonomous controller. Local event-model fallbacks are not replayed.

`--inspect-only` reports capture diagnostics without running perception.
`--no-ocr` is a state-only diagnostic. Output directories must be new. Team-less
or legacy `--team` recordings do not restore a manifest-bound own team; use the
manifest workflow for battle-state validation.

## Reading results and acceptance labels

`observations.jsonl` contains current perception/state output for every replayed
frame. `report.json` reports capture gaps (over twice the target interval),
capture failures, unsaved frames, saved-but-unprocessed frames, frame age,
decision opportunities, code changes, recognizer fallback status, and the first
difference from recorded state on a common processed frame. Those differences
locate investigation points; human labels determine which interpretation is right.

Supply `--labels PATH.json` containing a list of reviewed frame windows, for example:

```json
[
  {"start_frame_id": 20, "end_frame_id": 24,
   "state": "TEAM_PREVIEW", "preview_slots": [1, 3, 2, 4]},
  {"start_frame_id": 100, "end_frame_id": 105,
   "decided": true, "actives": {"us_a": "staraptor", "opp_a": "sinistcha"}},
  {"start_frame_id": 106, "end_frame_id": 110, "decided": false}
]
```

These are illustrative IDs/values, not labels for an actual recording.
`preview_slots` means the numbered on-screen roster rows, not fixed manifest
positions. Active keys are `us_a`, `us_b`, `opp_a`, and `opp_b`; `null` means no
living occupant. A positive window needs at least one matching frame. A
`decided: false` window forbids any decision opportunity in that window. Every
wrong-identity decision inside an identity-labeled window fails the report even
if a later frame recovers. A missed positive decision window also fails, so
pausing throughout a battle cannot pass coverage checks.

Failed labels produce exit code 1. Unlabeled output explicitly says `unlabeled`;
successful execution alone is not a reliability acceptance result. OCR and sprite
recognition use the installed runtime/assets, which can differ across machines;
review `perception_runtime`, especially `cnn_failed`, before comparing results.
Replay does not infer ground truth from the original bot's logs.

## Offline verification

### Capture throughput benchmark

The dedicated benchmark only requests screenshots; its bridge refuses taps and
swipes. It does not start ShadowLoop, navigate, or validate battle state. With
the emulator already running and other capture processes stopped:

```cmd
conda run --no-capture-output -n PokemonChampBot python -m src.cv_bridge.capture_benchmark --seconds 15 --interval 0.2 --output logs/cv_bridge/capture_benchmarks/compare_01
```

It compares all three backends sequentially with the real bounded frame buffer
and PNG archive writer. Use a new output directory each time. Add
`--backends adb-gzip --interval 0.5 --with-perception --ocr-gpu on` to measure
current-screen perception concurrently. This optional mode omits event tracking,
model inference, and action handling, so its timings are not a full battle budget.
The output contains replayable frames, per-backend `benchmark.json`, and
`summary.json`. No policy decisions or taps are generated.

Capture records include backend, success/error, ADB elapsed time, bytes received,
decompression, decode/color conversion, rotation, and frame-copy durations.
ADB elapsed time includes remote capture/compression, transfer, and process
overhead; it does not isolate those remote stages. Frame records additionally
include archive queue wait, PNG encoding, and file-write timing. Queue wait and
frame age use the existing host monotonic clock, which can be coarse on Windows;
local stage durations use the high-resolution performance counter. Replay
diagnostics summarize median/p95 timings, capture rate, observed frame age,
archive drops, and missing temporal evidence. Old journals remain readable;
missing stage measurements are reported as unavailable, not zero.

In the September 8 results-screen benchmark (12 seconds per backend), PNG
achieved 1.23 fps, raw 3.46 fps, and gzip raw 3.68 fps, with no capture failures,
archive drops, or buffered evidence loss. A separate gzip/perception probe at a
0.5-second interval reached about 2 fps with no stale processing or evidence
loss. Results-screen perception took only about 0.03 seconds; the previous battle
needed about 0.39 seconds per animation frame. Neither probe establishes that
full battle processing can sustain the backend's maximum rate, and the initial
5 fps target has not been reached.

Raw header/row layout follows the
[Android screencap implementation](https://android.googlesource.com/platform/frameworks/base/+/refs/heads/main/cmds/screencap/screencap.cpp).

### Regression coverage

The new tests cover single capture ownership, capture during slow processing,
fresh verification reads, bounded buffers, writer overflow/failure, shutdown,
PNG integrity, virtual timing/drop schedules, missed command windows,
wrong-identity decisions, copied team contracts, and a real-perception pixel smoke.
Additional tests cover buffered faint events, missed-sendout recovery, invalid HP,
deadlines, historical navigation suppression, and action acknowledgement without
repeated confirms. A separate three-image retained-battle probe ran with real CPU
OCR. The candidate blocked its duplicate Basculegion opponent reading; the earlier
unguarded replay reached a decision. That probe used pHash fallback because CNN
loading was unavailable. It is sparse historical integration evidence, not a
full-battle state-accuracy or throughput gate. No live session was run.
