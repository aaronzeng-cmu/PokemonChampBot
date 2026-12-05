# Milestone 7, step 1: the frozen player over the actual Showdown protocol on a local server

November 26, 2026 · roadmap [milestone 7](BUILD_PLAN.md#7-demonstrate-competitive-play-against-independent-opposition) · owner-approved server download · P3BS stands in for the eventual frozen release

The roadmap's first milestone 7 deliverable is to run the frozen player from preview to result over the actual Showdown protocol on a local or private server, exercising timeouts, reconnects, forced switches and forfeits. It plays no development or final family and makes no strength claim.

## Server

- **Source.** `smogon/pokemon-showdown` at commit `aa6d5f0856d24679be8f5df167d1b528c2dcbd71`, our pinned engine's commit. Fetched shallow from GitHub on the owner's approval (52 MB) into `tmp/showdown-server-aa6d5f0/`. The locked npm dependencies came from `npm ci --ignore-scripts` (356 packages, 99 MB).
- **Same rules as the pinned engine.** The `sim/`, `data/` and `lib/` source trees are byte-identical to it. The only `config/` differences are files the server generates at run time.
- **Local only.** `config/config.js` binds `127.0.0.1:8123`. Start it with `node pokemon-showdown start --no-security 8123` from that folder. `--no-security` is the server's own development switch: guests log in without the login server, with no throttling or IP checks.

## Client

[`src/doubles/selfplay/showdown_agent.py`](../../src/doubles/selfplay/showdown_agent.py) (`PolicyHandler`) is a `pikapro.showdown` battle handler. It feeds each room's battle lines and `|request|` JSON through the project's own knowledge journal and request codec, using the [view bridge](../../scripts/pikapro_view_bridge.js), so views pass through the same `Projector` as in training.
- **Own state.** Own members come from the request, as a real client sees them, with bench PP tracked from the player's own `|move|` lines.
- **The opponent.** The opponent side gets no request and no records, and its bridge roster is a placeholder: views never read it, which the milestone 1 privacy parity confirmed.
- **Moves.** The policy samples a joint code as in training, and the codec turns it into `/choose` text.
- **Rejections.** `[Invalid choice]` and `[Unavailable choice]` are counted, and the re-sent request is answered.

[Series driver](../../scripts/selfplay_showdown_local.py) · [Robustness scenarios](../../scripts/selfplay_showdown_robustness.py)

Two protocol facts mattered:
- **Request order.** On this server each `|request|` arrives after the log lines it answers: at team preview, at turn starts and at forced switches. Waiting for later lines, as older clients do, deadlocks team preview.
- **A prefix trap.** `|tier|` starts with `|tie`, so end-of-battle detection must match `|win|` and `|tie` exactly. An early draft marked every battle terminal at the format line.

## Results

| Series (P3BS final, ancestry 2026103001) | Games | Completed | Invalid | Unavailable | Fallbacks | P3BS wins |
|---|---|---|---|---|---|---|
| Against the project's original heuristic | 10 | 10 | 0 | 0 | 0 | 5 |
| Against Pikapro's `simple_heuristics` (independent) | 10 | 10 | 0 | 0 | 0 | 7 |

The games covered team preview, targeted moves on both slots, Mega Evolution, single and double forced replacements (`pass, switch 4`; `switch 4, switch 3`), wins and losses. Each game took about 4.5 s, including connection and login. Win counts on 10 games carry no strength claim.

### Robustness (`tmp/selfplay-m7-local-01/robustness-01`, `-02`)

| Scenario | Games | Outcome |
|---|---|---|
| Timer on (both clients send `/timer on`) | 2 | Both finished normally; 0 invalid, 0 fallbacks |
| Reconnect: P3BS's live websocket closed after its 2nd decision | 2 | Client reconnected and rejoined (`open` called twice per room); the handler rebuilt its view from the replayed log and finished both games; 0 invalid, 0 fallbacks |
| P3BS forfeits after its 3rd decision | 2 | Loss recorded; the opponent's client saw the win |
| Opponent forfeits after its 3rd decision | 2 | Win recorded |
| Timeout: timer on, P3BS withholds one decision for 150 s | 1 | The format's VGC timer (55 s per turn, Timeout Auto Choose, 7 min Your Time) auto-chose for P3BS. The client discarded P3BS's late answer to the superseded request, and the game finished with 0 invalid |

The first reconnect attempt (`robustness-01`) never dropped the connection: the delayed close found the socket handle empty. `robustness-02` closes the live socket directly inside `choose`.

## Status and next

**Step 1 is done, with P3BS standing in for the frozen release.** Every game completed with zero invalid, unavailable or fallback submissions, across preview, targeting, Mega Evolution, forced replacements, the timer, a reconnect, forfeits both ways and a timeout.

**The rest of milestone 7 needs the owner.** It is an authorized private series against independently developed bots or consenting strong players, chosen and documented before play. It should run with the internally confirmed release from milestone 6, which needs a milestone 4 exit-qualified candidate first. The local server stays available: restart it with the command above.

