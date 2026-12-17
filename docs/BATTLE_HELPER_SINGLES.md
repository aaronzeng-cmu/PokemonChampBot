# Singles battle helper status

Updated 2026-09-23. The helper analyzes Singles specs, replays, and passive
direct-reader packets with the same speed, damage, threat, and set-candidate
machinery used for Doubles. Reviewed native BattleRule fields select the pinned
Singles or Doubles dex when a battle starts, and the helper can change format
within a reader session. A mixed format spec replay or mismatched `--format`
is rejected. The private tracker remains Doubles-only; Singles display data
comes from the native world position and opponent subtitle stream.

## Public data found

- [Pokémon Champions Battle Data API](https://championsbattledata.com/api_guide)
  documents `/api/battle/Singles/{showdownId}`, current and daily snapshots,
  stat-point spreads, moves, items, abilities, natures, and teammates. Its
  [usage rules](https://championsbattledata.com/api-rules/) allow reasonable
  caching with attribution. The helper already has a parser for these rows.
- The official [Regulation M-C notice](https://champions-news.pokemon-home.com/en/page/816.html)
  confirms the legal roster, Mega rules, items, and timers. The current
  [season M-6 schedule](https://www.serebii.net/pokemonchampions/rankedbattle/seasonm-6.shtml)
  identifies M-6 as M-C and states the Singles team size is three to six.
- The restricted agent shell returned `WinError 10051`. The same fetcher worked
  with direct HTTPS access on 2026-09-22. The local M-6 Singles cache now has
  **262 species, all with spreads**, no fetch problems, and 0/262 displayed
  base-stat mismatches against the pinned Singles dex. The API index included
  a historical Maushold entry without current Singles data; the fetcher now
  filters for current-format sources, while Maushold-Four is present.

## Offline support added

- Separate Singles dex and usage-cache paths. The dex is generated from the
  pinned Showdown commit using `REGULATION.singles_format`. Engine and dex
  format IDs must agree; Singles receives no Doubles Pikalytics prior or VGC
  team index. The simulator context limits each side to three brought Pokémon.
- The CLI recognizes a Singles `format_id` in spec/replay files. A source
  without a format ID can use `--format singles`. The Qt worker switches its
  engine and data when a newly opened spec/replay declares another format.
- The fetcher writes Singles and Doubles to separate caches. Without a Singles
  usage ranking, Singles fetches require `--all` or `--species`, preventing a
  misleading alphabetical top-N cache.
- Native `BattleRule` candidates from both owners must agree, and the metadata
  fingerprint must match the reviewed build. Unknown or conflicting rules block
  analysis. A format change clears the previous board before new observations
  are shown.
- The Singles board uses one local active from world array position `0` and
  one opponent active from subtitle text. The separate Singles team paste is
  loaded only when observed party species fit it. The desktop menu imports
  Singles and Doubles team pastes separately.

```powershell
conda run -n PokemonChampBot python scripts/refresh_battle_helper_data.py --format singles --dex
conda run -n PokemonChampBot python scripts/fetch_champions_battle_data.py --format Singles --all   # add --regulation-confirmed MD once verified
conda run -n PokemonChampBot python scripts/run_battle_helper.py --spec path/to/singles_board.json
```

The generated dex and fetched usage cache are local ignored files. Portable
builds include the Singles dex and include the Singles usage cache when present.
No Singles public-team corpus is bundled; the current fallback is the in-game
usage data, then observed values only.
The repository's existing `teams/singles_opponents` pastes are from Season M-1
and Regulation M-A, so they are not used as current-regulation opponent hypotheses.
Under M-D the Singles dex is `champions_dex_singles_reg_md.json` (`gen9championsbssregmd`,
engine `fa76963`); the M-6 (M-C) numbers above are historical.

## Paired capture validation

### First Singles recording: 2026-09-23

Session `logs/direct_reader/20260923_024718_d2374c2b` (Champions 1.2.1,
build 3796) stopped cleanly. It contains 519 reference frames and 470 complete
native world snapshots, with no journal integrity failure. Visible text confirms
ranked **Single Battle**, "Select 3 Pokémon", the initial send-out, a voluntary
Hippowdon → Metagross switch, later faints, and the loss screen. The archive
transcript calls the battle partial because its semantic start/end detector did
not recognize these boundaries; the underlying capture includes both the
prebattle and result screens.

All 470 world snapshots gave `(BattleType, user BattleRule, world BattleRule) =
(2, 2, 2)`. Both sides had three position objects, but only array position `0`
was occupied; positions `1` and `2` remained empty. The local side was index
`1`, with a six-member roster and three entered members. The matching Doubles
capture below establishes the BattleRule distinction.

The original A.3 private-tracker replay produced 586 packets but zero complete
active-slot mappings because that tracker expects Doubles positions. The
passive helper now maps Singles position `0` to its sole local active. Replaying
the full journal through the helper produced 3,875 Singles packets, with one
world active on 2,742 and one opponent text active on 3,103. Observed boards
include the Hippowdon → Metagross → Hippowdon switches and the opponent's
Dragapult → Garchomp replacement. A selected board produced four outgoing
and four incoming Singles calculations with the pinned Singles engine. Team
preview verified Rillaboom's Terrain Extender item, corrected in the team files.

### Matching Doubles recording: 2026-09-23

Session `logs/direct_reader/20260923_030521_07ddec74` used the same Champions
1.2.1 build 3796, recorder 0.14.0, and agent SHA as the Singles session. Its
visible text confirms "Double Battle" and "Select 4 Pokémon". The first match
reached its result screen and a second match began. Recording then hit the
configured 4 GiB storage limit at 03:31 local time, before the operator stop
request, so the journal's terminal integrity status is **failed**. Keep this
boundary as a fail-closed replay event; do not use later rows as live state.

All 1,457 native world snapshots before that boundary agreed on `(BattleType,
user BattleRule, world BattleRule) = (2, 5, 5)`. Both sides again exposed three
position objects, but Doubles occupied array positions `1` and `2`; position
`0` remained empty. The stable, matching user/world BattleRule values
distinguish these recorded formats (`2` Singles, `5` Doubles). BattleType `2`
does not distinguish them. This pairing validates a passive format signal for
build 3796 only; a different game build must be mapped again or left unknown.

A single visible active is not a format signal because Doubles can temporarily
have one.

The full Doubles journal replay produced 15,634 helper packets; 11,442 had two
world actives and 12,224 had two opponent text actives. One accepted packet
contained two actives per side. The storage-limit integrity boundary remains
fail-closed. The paired replays and offline tests validate format detection,
position mapping, opponent join, and a sample Singles calculation. The private
Doubles clone is unchanged and never supplies Singles actives.

## Live check completed

The operator confirmed the helper looked correct through a Singles battle and
a Doubles battle. The lean helper session `20260923_200110_002b03d5` on the
reviewed build had a continuous journal sequence during inspection, 471 native
world samples with Singles rule `(2,2)` followed by Doubles `(5,5)` samples.
The reader also recorded opponent Blastoise Mega, our Lucario Mega Z, opponent
Charizard Mega Y, and our Golisopod Mega. Their forms reached accepted helper
snapshots. The reader was still running during inspection, so this is not a
finished-session integrity verdict. A new Champions build or unreviewed rule
code remains blocked until mapped. The direct reader remains passive.

## Live check procedure

From the repository root, with the `PokemonChampBot` conda environment
available, launch the lean helper:

```powershell
.\scripts\start_battle_helper_lean.cmd
```

The lean launcher starts or attaches to the reader and opens the live feed;
the menu's Connect action is for opening the UI without `--live`. A reader
started by the helper stops when its helper closes; an unexpected exit starts
a replacement session while the helper remains open. A reader that was already
running before launch remains with its original owner. The initialized
Singles team paste is already at `teams/singles_bss_team.txt`. If using a
portable build instead, import it through Helper → Import my Singles team and
then choose Connect to LDPlayer.

The source-based live helper takes one read-only ADB screenshot during team
preview and saves it under the session's `preview_frames/`. Its optional icon
matcher resolves a regional form such as Hisuian Goodra only when every icon
in that form pair is available and the match is clear. The hint lasts for the
current battle; a later observed ability, move, or complete type reading takes
priority. Text OCR alone cannot separate forms with the same public name.
The lean portable build excludes image-matching dependencies, so it saves the
frame but does not promote a form from it. A live preview frame is still needed
to validate the on-screen crop and thresholds.

Enter ranked Singles, check the header and one-active board, then make one
voluntary switch. If convenient, enter a Doubles match without restarting the
reader and check that the helper changes to two actives per side. Report any
missing or incorrect values and the reader session path.
