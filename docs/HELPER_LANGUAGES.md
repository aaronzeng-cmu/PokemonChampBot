# Helper languages

The shared source helper supports all ten languages listed by
[Nintendo for Pokémon Champions](https://www.nintendo.com/us/store/products/pokemon-champions-switch/):
**English**, **Simplified Chinese**, **Traditional Chinese**, **Japanese**, **French**,
**German**, **Italian**, **European Spanish**, **Korean**, and **Latin American Spanish**.
Choose **Helper → Language / 语言** and select **English / 简体中文 / 繁體中文 / 日本語 /
Français / Deutsch / Italiano / Español (España) / 한국어 / Español (Latinoamérica)**.
This one preference controls the companion, compact overlay, dialogs, public names,
and interpretation of visible game text. Choose the language used by your game.
The choice is saved in `desktop.json` and shared by the standard and lean
launchers. It is a source feature; the existing private-alpha ZIP has not been
rebuilt with it.

For an explicit launch override:

```powershell
conda activate PokemonChampBot
python scripts/run_battle_helper.py --live --language zh-Hans
python scripts/run_battle_helper.py --live --language zh-Hant
python scripts/run_battle_helper.py --live --language ja
python scripts/run_battle_helper.py --live --language fr
python scripts/run_battle_helper.py --live --language de
python scripts/run_battle_helper.py --live --language it
python scripts/run_battle_helper.py --live --language es
python scripts/run_battle_helper.py --live --language ko
python scripts/run_battle_helper.py --live --language es-419
python scripts/run_battle_helper_lean.py --ui --language en
```

The override does not overwrite the saved choice until you select a language
in the menu. Recorded direct journals use the selected language too. Changing
language replaces the journal interpreter and starts a new helper source
generation, so previous calculations cannot be applied to the new interpretation.
The existing recorder keeps running. Switching back to English restores the
original display strings.

Localized public species, move, item, ability and type names come from separate
offline catalogs of [PokeAPI CSV data](https://github.com/PokeAPI/pokeapi/tree/master/data/v2/csv).
Each Chinese locale is joined to English by numeric ID; Traditional names are
not inferred by converting Simplified characters. Each includes 1,025 species,
901 moves, 310 abilities, 2,100 items and 21 types at the pinned revision.
For example, Cofagrigus is `迭失棺` / `死神棺`, Mimikyu is `谜拟丘` / `謎擬Ｑ`,
and Kowtow Cleave is `仆刀` / `仆斬`. Kingambit remains `仆刀將軍` in Traditional,
with `仆` rather than `僕`.

Japanese uses the upstream Japanese table (language 11) for display, with exact
kana-table spellings (language 1) retained as detection aliases where different
and unambiguous. It includes 1,025 species, 901 moves, 310 abilities, 2,102 items
and 21 types. Names such as `ポリゴン２` and `１０まんボルト` keep their official
characters; readings, nicknames and unqualified sex/regional forms are not guessed.

French, German, Italian, European Spanish, Korean, and Latin American Spanish
use separate upstream tables (language IDs 5, 6, 8, 7, 3, and 14). All include
1,025 species and 310 abilities. French/German/Italian and both Spanish regions
include 919 moves; Korean includes 901. Item counts are 2,148 French, 2,146
German/Italian/European Spanish, 2,101 Korean, and 1,592 Latin American Spanish.
Both Spanish catalogs have 20 types; the others have 21. Missing upstream names
fall back to English for display and stay unresolved for localized detection.
In particular, the two Spanish regions never borrow each other's move names:
Thunderbolt is `Rayo` in Spain and `Atactrueno` in Latin America. The latter uses
PokeAPI's `es-mx` table for Champions' Latin American Spanish option.

The upstream revision `bc92d3b6029ef1abe9e7ad424c400b338f3c11fe`, input hashes and BSD license are included beside the
catalogs. `scripts/update_helper_localized_names.py` regenerates all nine; use
`--revision <commit>` to reproduce a pinned version. Runtime
language switching requires no downloads or extra Python dependencies.
The Windows UI prefers installed Microsoft YaHei for Simplified, Microsoft
JhengHei for Traditional, Yu Gothic or Meiryo for Japanese, and Malgun Gothic for
Korean, with CJK fallbacks. Latin interfaces use Segoe UI.

The Chinese parser covers common send-out, move, withdrawal, faint, stat,
status, popup, weather, terrain, Trick Room, Tailwind, screen, Mega-evolution,
and completed-result messages. It normalizes supported visible text into the
existing canonical event contract. It supports both raw UI graph text and
compact observation names; stored raw journals are preserved. Unsupported
wording and unknown nicknames remain unresolved. Unqualified names do not
identify a regional or sex form. Reviewed native identity tuples and numeric
format evidence retain their existing validation rules.

Japanese has a separate sentence grammar in `cv_bridge/japanese_game_language.py`.
It handles common kanji/kana variants, ownership (`相手の` / `あいての`), visual
spaces and line wrapping, exact move/name pairs, send-outs, withdrawals, faints,
stat/status changes, popups, field effects, explicit Mega forms, and completed
results. Questions about surrender do not end the battle. Messages without an
existing canonical event interpretation remain unresolved; HP and form evidence
continue to use the existing numeric/native contracts.

The remaining languages use `cv_bridge/international_game_language.py` with
authored `game_fr/de/it/es/ko/es_419.json` resources. Exact catalog membership
also handles names that are identical to English without treating them as
unknown. Grammars cover common move/send-out/withdraw/faint announcements,
stat/status changes, two-line ability/item popups, weather/terrain, Trick Room,
Tailwind/screens, explicit Mega forms, and completed results. Local articles,
German opponent markers, Korean particles and Spanish regional tense variants
are handled in explicit slots. Unicode NFC and apostrophe normalization do not
guess accents or names. Questions, third send-outs, unspecified Mega forms and
unrecognized attacks retain their original text.

Engine IDs, calculation values, combo item data and editable team/report
contents stay canonical. Untranslated descriptions or uncommon diagnostic
messages fall back to their English source. Optional paired-log export can
parse all ten languages from a recording independently of the current
preference, and removes recognized trainer prefixes before producing machine text.
Excerpts with conflicting locale interpretations remain unresolved.

All nine localized UI catalogs cover the same 411 source messages and preserve
every format placeholder. Each added language passed focused event, exact-name,
menu/persistence, replay and redacted-export checks. The six new locales' main
windows and compact overlays were visually inspected with the recorded snow-board
fixture. **290** checks for the six new locales and the full **1,428-test**
helper/parser/direct regression group passed. Live-follower switching tests cover
all nine non-English selections without attaching to an emulator.
Localized message fixtures are synthetic: a real recording in each added
language is still needed to verify Champions' exact wording,
initial field detection, one switch, popups, and match completion. No new ZIP
or live localized capture was prepared.
