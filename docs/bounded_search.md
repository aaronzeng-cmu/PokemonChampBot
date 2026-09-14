# Bounded search experiment

This is the first measured step after league self-play. It is deliberately a
small **one-ply top-K reranker**, not MCTS: the deterministic V6 PPO policy
proposes legal joint actions, then immediate damage/progress evaluation may
rerank them only when the policy is uncertain, an opponent is low, or the bot
has selected two consecutive all-status/pass turns.

Production behavior is unchanged. Simulator search is disabled unless
`--lookahead` is passed. The CV bridge exposes the promoted V4 recipe only as
`--shadow-lookahead`, which is rejected if `--live` is also present. Forced
replacements bypass search, and reports record activations, action changes,
mean/max decision latency, and the existing no-progress gate.
Direct evaluation also forfeits after 20 decision requests in one Showdown turn;
this bounds invalid-command resubmission loops that a turn-number ceiling cannot
catch.

## Fixed comparison

Start the local Regulation MC Showdown server in its own terminal as described
in `setup_showdown.md`. Then run the no-search control and the one-ply candidate
from the bot repo. These are local simulator battles, not Champions live runs.

```powershell
conda activate PokemonChampBot

python scripts/evaluate_league.py `
  models/league/promoted/reg_mb_v2b_league_06_live_canary.zip `
  --manifest config/league/reg_mb_league.json `
  --payoffs models/league/search_eval/v6_no_search_payoffs.json `
  --candidate-id v6_no_search_control `
  --preview-mode coverage --side-balanced --battles-per-member 20

python scripts/evaluate_league.py `
  models/league/promoted/reg_mb_v2b_league_06_live_canary.zip `
  --manifest config/league/reg_mb_league.json `
  --payoffs models/league/search_eval/v6_lookahead_v1_payoffs.json `
  --candidate-id v6_lookahead_v1 `
  --preview-mode coverage --side-balanced --battles-per-member 20 `
  --lookahead --lookahead-top-k 6 `
  --lookahead-damage-weight 0.75 `
  --lookahead-max-policy-margin 0.35 `
  --lookahead-after-no-progress 2
```

Do not advance depth until the one-ply candidate improves the same side-balanced
gauntlet without worse guardrail score, turn-limit failures, no-progress
violations, or unacceptable latency. Depths 2-3 need an explicit opponent model
and state-transition/leaf-value contract; the current code rejects `depth != 1`
rather than pretending a heuristic reranker is deeper search.

## Preview selector canary

Keep opponents on their normal preview behavior and override only the candidate:

```powershell
python scripts/evaluate_league.py `
  models/league/promoted/reg_mb_v2b_league_06_live_canary.zip `
  --manifest config/league/reg_mb_league.json `
  --payoffs models/league/search_eval/v6_preview_mb_v1_payoffs.json `
  --candidate-id v6_preview_mb_v1 `
  --preview-mode model --side-balanced --battles-per-member 20 `
  --candidate-preview-model models/experiments/preview_reg_mb_v1.pt
```

Only replace `models/preview_model.pt` after this canary beats the legacy
preview control. Champions shadow/live sessions remain operator-started.

## First canary result (2026-08-25)

After correcting promoted-checkpoint metadata resolution, the parent-only
coverage-preview control scored 11-9 and one-ply V1 scored 14-6. Search activated
154/263 times, changed 80 actions, averaged 7.6 ms (18.3 ms max), and had a
worst two-turn no-progress run. This is encouraging but not a promotion result;
run the full four-member gauntlet next.

The MB preview candidate scored 9-11 versus 7-13 for a small legacy-preview
control, but both missed the 55% parent gate and the MB candidate had a seven-turn
no-progress run. Keep the candidate unpromoted despite its stronger imitation
metrics; preview quality must ultimately be optimized against battle outcome.

The first full V1 search gauntlet cleared the raw matchup thresholds (11-9
parent, 10-10 pool exploiter, 13-7 max-damage, 19-1 random), with 574 activations
and 269 action changes over 940 decisions at 7.1 ms mean / 16.3 ms max. It still
failed promotion: one sole-survivor Milotic sequence reached 11 no-progress
turns and three battles hit the same-turn request limit. V2 therefore keeps
top-6 normally but expands to the top 64 policy actions after the two-turn
no-progress trigger. V2 has not completed a clean gauntlet yet; restart the local
server before evaluating it, and keep all search disabled in production.

A clean fresh-server V2 gauntlet has now completed. Raw results improved to
12-8 against the parent, 14-6 against the pool exploiter, 10-10 against
max-damage, and 17-3 against random. Across 886 decisions, V2 activated 545
times and changed 247 actions at 7.7 ms mean / 45.1 ms max. Promotion still
failed: the expanded escape reduced worst no-progress from 11 to 7 rather than
eliminating it, and four battles hit the same-turn cap (three candidate-side,
one learned-opponent-side). The result is recorded in
`models/league/search_eval/v6_lookahead_v2_full_evaluation.json`.

Do not tune search weights or start Champions validation from this result. The
next experiment must first retain the repeated turn's request/protocol evidence
and distinguish an invalid submitted order from a duplicated server request.
The remaining sole-survivor status/pass sequence also needs an explicit legal
damaging-escape assertion; simply widening policy top-K was insufficient.

V3 added exact protocol evidence and an explicit damaging escape. It scored
14-6 parent, 12-8 pool exploiter, 13-7 max-damage, and 18-2 random; worst
no-progress fell to two turns. All four remaining failures were then explained
by captured server errors: Showdown had replaced one slot's request with sole
`Struggle`, but canonical translation could not match the policy's normal move
ID and silently submitted `pass`. The server repeatedly returned `Can't pass:
Your <Pokémon> must make a move (or switch)`.

`canonical_index_to_single_order` now submits a sole requested Struggle directly
and constructs exactly one `SingleBattleOrder`. This is a simulator execution
correction, not a learned decision; Champions already handles automatic Struggle
separately. The first exhaustive escape
implementation was discarded because repeated damage calculations made it
CPU-unbounded. The active implementation keeps the top-64 policy shortlist and
appends one cheaply identified highest-base-power legal pair, then requires a
damaging choice after the stall trigger.

Legal long endgames exposed that turn and request counters do not bound a battle
that stops advancing. Direct evaluation now defaults to a 60-second per-battle
wall timeout, sends a candidate forfeit on timeout, retains protocol evidence,
and makes any timeout a promotion failure. It stops the member after a timeout
instead of reusing a dirty client, marks a shortened run incomplete, and uses
system-entropy guest names so a new process cannot reattach an old unfinished
room after deterministic seeding.

A four-battle lifecycle canary completed normally at 2-2 and returned to the
shell. A deliberate one-second timeout probe returned after one attempt, saved
its report, and failed both the wall-time and incomplete-evaluation gates. The
same canary also exposed and fixed doubles `available_switches` normalization in
the state tokenizer (one nested list per active slot).

## V4 promotion result (2026-08-25)

The clean post-fix 80-battle gauntlet passed: 11-9 parent, 15-5 pool exploiter,
15-5 max-damage, and 18-2 random, for 73.75% overall. Search activated on
563/927 decisions and changed 268 actions. Mean reranker time was 11.1 ms with a
96.3 ms maximum; worst no-progress was two turns and the maximum requests in one
turn was three. There were no no-progress, same-turn, wall-time, turn-limit, or
incomplete-evaluation violations. Full report:
`models/league/search_eval/v6_lookahead_v4_full_evaluation.json`.

This clears the offline promotion gate for one-ply search. It does **not** enable
Champions production behavior.

## Champions shadow adapter

`src/cv_bridge/live_shadow_lookahead.py` adapts the tracker's first-person state
to the shared reranking core. It uses the exact staged PPO joint-action ranking
and V4 trigger/weight settings, but its tactical estimate is intentionally
lighter than Showdown's: visible opponent HP plus Regulation M-C move base power,
standard species type effectiveness/immunity, explicit target side/count,
per-target overkill caps, switching as board progress, and status/pass
classification.
Each trace identifies this approximation as
`reg_mc_base_power_type_visible_hp_belief_v3`; it marginalizes a bounded set of
visual species hypotheses but is not represented as a full damage
simulation because it still omits stats, abilities, items, and opponent response.
The live canary refuses to arm without the authoritative
`teams/meta/dex_reg_mc.json` cache and fails back to V6 when the baseline target's
type cannot be resolved.

The adapter is fail-closed and shadow-only:

- `--shadow-lookahead --live` is a CLI error and the loop constructor also
  rejects a tap-enabled adapter;
- forced replacements retain the baseline action and reset the progress streak;
- if the policy baseline differs from the ranking's first action, search returns
  the baseline with `baseline_ranking_mismatch`;
- adapter exceptions return the baseline with `adapter_error`;
- dry-run suggestions are not recorded as moves actually committed by the human.

The human operator starts and plays the one-battle comparison. From the repo:

```powershell
python -m src.cv_bridge.shadow_loop `
  --format doubles `
  --team teams/champions_live_team.json `
  --model-path models/league/promoted/reg_mb_v2b_league_06_live_canary.zip `
  --preview-model-path models/preview_model.pt `
  --shadow-lookahead `
  --stability-frames 1 `
  --deploy `
  --poll 0.15 `
  --screenshot-interval 1.0 `
  --screenshot-keep 0
```

Do **not** add `--live`. At each command screen, wait until the terminal prints
the corresponding `[LOOKAHEAD]` line before selecting your actions. Play one
battle manually, wait for `[RESULTS]`, then press Ctrl+C. Summarize the newest
session with:

```powershell
python scripts/summarize_live_search_shadow.py
```

The shadow gate requires complete decision capture using a conservative lower
bound from applied allied move events, no segment with more than two allied move
events before the next decision, no re-decision before a real resolution event,
no adapter errors or ranking mismatches, only the named estimator, mean latency
at most 50 ms, maximum latency at most 150 ms, and a maximum suggestion
no-progress streak of two. The summarizer suppresses a partial compound-move OCR
duplicate such as `Rage Powder` followed by `Powder`, but preserves repeated
identical moves as evidence of separate missed turns.
Review every human-readable changed decision against the screen and battle
context before considering any bounded live-tap experiment. Do not increase
search depth yet.

In shadow mode a freshly re-armed `MOVE_SELECTION` frame can provide a comparison
when the operator entered Fight before the main command HUD was sampled. A move
list from the same unresolved turn remains ignored. Forced-replacement screens
are observational only in shadow mode: they cannot consume retries, record an
input timeout, or commit the suggested replacement to tracker state.

## Champions shadow result (2026-08-26)

The final operator run, `session_20260826_181803`, passed all search-shadow gates
over 10 decisions. Search activated seven times, changed no actions, and reached
28.6 ms mean / 38.3 ms maximum latency with a worst no-progress streak of two.
The required-damage escape path activated once and retained the already-damaging
PPO baseline. Three decisions were successfully recovered from MOVE_SELECTION;
shadow replacement observation produced no retries or timeout notices.

Screenshot review exposed an independent low-HP perception error at decision 7:
the old opponent crops omitted the left edge of an 8% bar and temporarily removed
Lycanroc from the target mask. The expanded regions replay the exact 8%/54% frame
and the prior 1%/empty frame correctly. This correction is covered in
`tests/test_hp_ocr.py`; the repository result is 510 passed, 10 skipped.

The Champions shadow milestone is therefore complete. Search remains disabled
for taps. The next implementation milestone is an explicitly bounded,
operator-started live-tap canary with an immediate no-search fallback; agents
must not start that run themselves.

The next operator session, `session_20260826_190603`, was still a normal
no-search V6 live-control run (`shadow_lookahead` is null on all 57 decisions).
It exposed an unrelated unbrought-switch control bug: a transient Incineroar ->
Milotic icon error expanded the selected four and led to taps on grey party row
6. The tracker and executor are now guarded independently, but this correction
must pass one operator-started, one-battle no-search V6 control before the
live-tap search canary itself is implemented. Do not interpret the session's 1-4
record as search evidence.

The one-battle control rerun, `session_20260826_202904`, passed: one win, seven
decisions, one successful row-3 voluntary switch, stable brought-four state,
zero recoveries, and zero timeout notices. The live-tap canary is therefore now
available behind the separate `--live-lookahead-canary` flag. It is hard-bound
to the exact staged V6 checkpoint, live team, legacy preview checkpoint, deploy
logging, and `--max-battles 1`; the constructor independently enforces logged
one-battle live execution.

The controller allows at most 20 search evaluations and two changed actions,
rejects latency above 150 ms or a non-legal selected pair, and latches baseline
V6 after any adapter/ranking/estimator fault or control recovery/timeout. The
final two-override action may execute; every later turn is baseline-only. Run
`python scripts/summarize_live_search_canary.py` after the operator-started
command in `docs/live_battle_capture.md`. A behavior pass requires at least one
actual search override, so a clean battle with zero action changes remains an
unexercised canary rather than promotion evidence.

The first operator live-tap canary, `session_20260826_234609`, was operationally
clean but unexercised: one completed loss, 10 decisions, five search activations,
zero overrides, 13.3 ms mean / 27.1 ms maximum search latency, and no timeout,
recovery, ranking mismatch, or fallback. The candidate audit showed genuine
agreement with V6. In particular, raising the raw-damage weight would have
redirected a move away from a 9%-HP opponent, so the measured V4 weights remain
unchanged. Repeat the same one-battle canary until one or two meaningful search
overrides execute; do not broaden the battle or override budgets yet.

This run also exposed an independent state-integrity issue: a switch-in ability
popup could be attached before the initial opponent pair was reordered from log
order to HUD order, causing that ability to remain on both slot objects. Lead
order correction now resets/restores identity-bound state for both occupants, so
Incineroar's Intimidate follows Incineroar instead of leaking onto its partner.
The run's `fanted` and `protected itsem` OCR forms are normalized as well.

The second operator canary, `session_20260827_000928`, mechanically passed every
gate over eight decisions and executed one override at 32.3 ms: Protect + Bulk Up
became Matcha Gotcha + Shadow Sneak into slot B. Human review rejected that
override because slot B was Snorlax; the next subtitle confirmed Shadow Sneak had
no effect. This was a real defect in the V1 base-power-only estimator, so the
mechanical pass is not promotion evidence. The estimator is now type-aware V2,
uses Regulation M-C move metadata, scores the Snorlax Shadow Sneak contribution
as zero, and would retain Bulk Up beside Matcha Gotcha in the captured candidate
set. Canary metadata/audit now require V2 and the exact Regulation M-C dex format.
Repeat one bounded battle before expanding either budget.

The V2 rerun, `session_20260827_002747`, passed both audits: one win, 17
decisions, three activations, two executed overrides, 4.3 ms mean / 19.7 ms max
latency, and no timeout, recovery, or hard fallback. Human review found both
changes tactically coherent: the first damaged and burned Lucario while
protecting Ceruledge from Brick Break; the second KOed Sylveon, left Lucario at
11%, and healed Ceruledge. The expected two-override budget then kept ordinary
V6 for the rest of the battle.

The next gate is the separate three-battle `--live-lookahead-validation` mode.
It resets the two-override/20-decision/150-ms limits per battle, but preserves
any hard failure as baseline-only for the rest of the session. Its aggregate
audit requires three clean completions, overrides in at least two battles, and
two to six total overrides; outcome is recorded but not used as a three-game
performance threshold. The exact operator command and audit command are in
`docs/live_battle_capture.md`. Agents must not start the run.

The first three-battle validation, `session_20260827_005609`, completed normally
at 1-2 with 24 decisions, 13 activations, two overrides, 18.8 ms mean / 28.1 ms
maximum latency, and zero timeouts, recoveries, hard fallbacks, or action
mismatches. It did not pass the aggregate evidence gate because both overrides
occurred in battle 3; the requirement is overrides in at least two battles.
Both changes passed semantic review. One redirected Bitter Blade from a
Fire-resistant 100%-HP Garchomp to 67%-HP Archaludon and reduced Archaludon to
37%. The other replaced Sinistcha's second consecutive Protect with Matcha
Gotcha while Ceruledge protected; Sinistcha was outsped and fainted before it
could act, but the choice avoided relying on another likely-failing Protect.

Battle 1 also exposed a tracker invariant defect: preview stored the canonical
`floette` roster key, then the live `floetteeternal` form was added as a fifth
brought identity. All live reveal paths now store `roster_species_key`, and an
exact regression preserves four canonical identities. Parser replay also fixes
the session's King's Shield possessive-name corruption, reordered Focus Sash,
`Got ...` send-out, noisy Ninetales faint, and busted-Disguise recognition.
Seven of nine recorded parser issues now resolve; the remaining two are
corrupted duplicates of already-applied subtitles. Repeat the same guarded
three-battle validation after offline tests pass; do not broaden its budgets.

The repeat validation, `session_20260827_013552`, exercised search sufficiently
but failed the reliability gate. It completed 2-1 with 38 decisions, 15 search
activations, and five overrides distributed across all three battles. Search
latency remained bounded at 10.6 ms mean / 30.0 ms maximum, with no input-timeout,
adapter, ranking, checkpoint, team, or brought-lineup failure. Human review found
all five overrides tactically coherent: the repeated target swaps paired Bitter
Blade damage with Parting Shot on the surviving threat, the first battle's other
change dealt damage while moving Ninetales in, and battle 2 replaced Roar and
Calm Mind with Icy Wind and Mega Dazzling Gleam.

The result is **not** promotion evidence because battles 1 and 3 recorded five
turn recoveries. Retained frames show that slot A had already been committed and
Champions was waiting on the lime-highlighted slot B; the old recovery replayed
the entire joint plan from slot A, changing intended commands (Protect became
Shadow Sneak in battle 3). Recovery now reads the lime ally-HUD outline and
resumes only from the currently commanded slot across command, move, and target
menus. The same run exposed Fake Out remaining in the reconstructed mask after
Incineroar's first active turn; first-turn-only moves are now excluded using
active-turn plus committed-move state. Finally, `Ile opposing Snorlax used Resty`
is normalized to the opponent side, allowing semantic de-duplication with the
cleaner Rest OCR line instead of producing a false third allied move.

The first-turn-only move rule is also enforced in the shared poke-env-to-canonical
mask using poke-env's `Pokemon.first_turn` state. This keeps log/BC training,
Showdown self-play and evaluation, direct inference, and Champions deployment
aligned instead of repairing only the live bridge.

Offline verification is 547 passed, 10 skipped. Before repeating three-battle
search validation, run the one-battle staged-V6 **no-search** control command in
`docs/live_battle_capture.md`. It must complete with no recovery or timeout and
must not select Fake Out for a Pokemon that has remained active beyond its entry
turn. Do not broaden search or override budgets.

## Step 5 milestone close (2026-08-27)

The required no-search control rerun, `session_20260827_143854`, passed: one
win, eight executed decisions, first-attempt confirmed row-3 and row-4 forced
replacements, and zero recoveries, control notices, timeouts, empty masks, or
post-entry Fake Out exposure. Every context used the exact staged-V6 checkpoint
and one stable brought-four lineup. The recovery fix did not need to activate;
the run establishes that it introduced no ordinary-control regression.

The initial Step 5 objective is therefore complete as a **validated opt-in
prototype**. Search V4 passed its offline gate, live shadow passed, bounded tap
canaries exercised coherent overrides within latency, and the multi-battle run
demonstrated behavior changes across all three battles. Do not spend the next
iteration tuning individual proxy overrides or expand the live budgets. Search
remains disabled by default because the live scorer is still a one-ply proxy
without an opponent/transition/value model. Re-evaluate production enablement
only after the next base-policy capacity milestone reaches a measured plateau.
