# Preview identity capture

This development-only diagnostic probe records the public opponent preview
identities with reference screenshots for validation. It does not rebuild or
modify the current alpha ZIP. The source helper now uses reviewed native
identities directly; the previously distributed ZIP retains its older icon
fallback until a new build is prepared.

Close the running alpha helper before this recording so that only one reader
attaches to the game. Leave LDPlayer and Champions open. Run in PowerShell:

```powershell
& 'C:\Projects\Fun\PokemonChampBot\scripts\record_direct_battle.ps1' -PreviewIdentities -RecordScreens -ScreenInterval 2 -Seconds 300
```

Start this before team preview, let discovery finish, then play through preview
and the first battle turn normally. Leave preview visible for at least 10 seconds
if the timer allows it. Prioritize visually distinct forms encountered in the
current ranked format; Alolan Raichu, Hisuian Goodra, and gender-dependent
Indeedee or Meowstic are useful examples. These are capture targets, not
approved mappings or claims about usage. A second match in
the same recording helps check cache reset. No need to open an opponent summary.
The probe does not press buttons or start matchmaking. Ctrl+C stops it early.

The recorder prints its session directory under `logs/direct_reader`. Keep that
directory, including `manifest.json`, `events.jsonl`, and reference screenshots.
Screenshots and full graphs are intentionally enabled only for this validation
recording, so it is larger than the eventual preview-only runtime output.

Optional summary (replace the session path with the printed directory):

```powershell
& 'C:\Users\Aaron\miniconda3\envs\PokemonChampBot\python.exe' 'C:\Projects\Fun\PokemonChampBot\scripts\summarize_preview_identity.py' 'C:\Projects\Fun\PokemonChampBot\logs\direct_reader\SESSION'
```

The summary also accepts a finished session containing only `events.jsonl.xz`.
It lists exact numeric tuples and flags which ones are already reviewed for
the captured build. An unreviewed tuple still needs a matching screenshot and
manual species/form review before adding it to the review table. The summary
never promotes a tuple automatically.

If no candidates are recorded, keep the recording anyway: the summary reports
the exact field/type/visibility check that blocked capture. Do not loosen a
check or guess a numeric form mapping to get a result.

## Reader boundary

The raw reader enables this probe with `--preview-identities` in memory-battle
mode; the source helper now passes that flag automatically. It follows
BattleUIHub → BattleSelectionManager → SelectionEnemy → SelectionEnemyItems →
EnemyItemBase._pokemonData. Opponent rows have no Name or _manager field;
collection membership and the row pointer are rechecked before identity reads.
Active preview controller, settled animation, public selection prompt, collection ownership,
exact runtime types, field types, and a six-row bound are checked. Before each
identity field read and after the roster read it rechecks the preview gate.
Only inline PokemonData.UIViewData PersonalId/FormNo/Gender
are captured. It does not expand opponent PokemonData through the graph walker,
follow API records, inspect selection order, or read moves/items/abilities/stats.
Two identical samples settle a roster; it emits once until changed or reopened.

ViewData is a value type in the installed metadata, not a reference. Runtime
FieldInfo and exact Il2CppType identity must agree before its fields are read.
Unknown layouts stop capture. Native numeric identities remain candidates.

## Promotion and packaging

`src/cv_bridge/resources/preview_identity_review_v1.json` contains twelve exact
tuples from the reviewed recordings below. Promotion requires build fingerprint, exact numeric tuple, canonical
species/base, screenshot evidence or explicit user visual confirmation linked to a recorded preview, and a visually distinguishable
form. Hidden cosmetic differences must remain unresolved. Duplicate identities,
unknown codes, wrong builds, partial rosters, or transport gaps never promote.

The reviewed cache feeds the existing preview_forms contract in live follow and
replay. It survives preview closure/first send-out and clears at match end, new
preview, another battle, or integrity loss. Later public battle form evidence
still has precedence in the observation adapter.

The source helper now enables the native reader for normal launches and omits
the screenshot fallback and image-matching dependencies from its future build
inputs. No ZIP has been rebuilt, so no package-size reduction is claimed yet.

## Female Indeedee review (2026-10-01)

The user reported female Indeedee unresolved in the two-battle development
session `20261001_102701_7e9ff214`. Both settled public previews have the same
exact `(876, 1, 1)` tuple in slot 1, at sequences 1709 and 8947. That tuple now
maps `indeedee` to `indeedeef` for the matching metadata build. This lean
recording has no screenshots; the evidence entry explicitly records user
visual confirmation rather than claiming a captured reference frame. Other
unreviewed tuple variants remain unresolved. A minimal public-preview fixture
checks the mapping, preservation after preview close, and clearing on a gap.

## First recording review (2026-09-29)

Session `20260929_111554_e3aa77c7` finished cleanly (exit 0) and includes
150 reference frames. Frame `000043.png` shows the opponent preview clearly,
including male Indeedee. No numeric identity samples were captured. At sequence
956 the probe rejected an incorrect assumption that SelectionEnemyItem inherits
SelectionItem. Installed metadata instead proves EnemyItemBase, with _pokemonData
and no Name/_manager fields. The probe now follows that path and records only
allowlisted FieldInfo layout diagnostics to expose any remaining layout mismatch.
The regression fixture is derived from installed metadata, not the previous mock.
At that point mappings remained empty: the recording contained no raw identity
values to reprocess. The second recording below resolved the capture blocker. The existing command
works with the updated source; 180 seconds is enough if preview occurs in that
window. No alpha build or archive is modified.

## Successful recording review (2026-09-29, 17:44 session)

Session `20260929_174436_963af71e` completed with exit 0. Candidate sequence
1592 matches frame `000031.png` (also unchanged in frame `000063.png`) for
Staraptor, Garchomp, Gengar, Meowscarada, Primarina, and regular Raichu. The first,
second, fourth, fifth, and sixth rows show male icons/code 0; Gengar is female/code
1. Every captured form code is 0. Only these six exact tuples are reviewed.

Preview closed at sequence 2381. No later identity sample was emitted. Full
journal replay retained the six reviewed hints through 555 battle-stage packets,
then cleared on detach. The capture records no regional-form code and cannot
validate Alolan Raichu, Hisuian Goodra, or gender-dependent alternate species.
The later capture below extends the mapping; it still does not validate every
other form or gender tuple.

Runtime FieldInfo confirms UIViewData is inline at PokemonData offset 160, with
signed Int32 PersonalId/FormNo/Gender at unboxed offsets 12/16/20. The reader
continues to discover and verify offsets; it does not hardcode these numbers.
The unrelated PokemonGender enum class is no longer scanned. A recovery bug
which emitted two opened events after a layout error is fixed and regression-tested.
At that point the screenshot matcher remained the normal helper fallback.

## Multi-form recording review (2026-09-30, 22:37 session)

Session `20260930_223718_bbd7adf3` completed ready=true, failed=false,
exit_code=0. It has one settled, six-slot native candidate at sequence 2690;
the build fingerprint matches the previous review table. Frame `000031.png`
(SHA-256 `672a912a39ec00b36a415aa6f41ff03473edf304843e72211150d29abe8323f0`)
precedes the candidate by 0.875 seconds. Frame `000032.png` follows by 1.157
seconds and shows the same opponent roster. The six icons match, in order:
male Indeedee, regular Raichu, Heat Rotom, Hisuian Goodra, male Basculegion,
and Alolan Ninetales. The existing regular-Raichu tuple was corroborated;
the other five exact `(PersonalId, FormNo, Gender)` tuples were promoted.

The native cache resolves all six forms at preview and retains them after the
preview closes. Local packet reconstruction yielded 935 preview/battle packets
with `preview_forms_source=native_preview_reviewed`, from sequence 2690 through
4008. A local live-follow simulation also retained all six forms at sequence
4008. This was a private Doubles battle whose reader did not verify a ranked
format or expose opponent active slots, so the journal cannot demonstrate a
complete helper UI battle snapshot. A synthetic verified-format adapter test
checks that each reviewed hint reaches the board. Unknown tuple variants still
produce no form hint. The source helper now
launches this guarded probe in its normal reader, and its future package inputs
exclude screenshot-matching assets and image dependencies. This is local source
validation; no new portable ZIP has been built or tested on the other PC.
