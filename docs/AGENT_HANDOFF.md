# PokemonChampBot handoff

Current state after the December 5, 2026 cleanup. Layout and module ownership:
[architecture_map.md](architecture_map.md). Policy, evidence and training tools: [SELFPLAY.md](SELFPLAY.md).
Agent-only notes: `.agent-docs/CONTEXT.md` (git-ignored). History before the cleanup is in git at
commit `2226ef2` ("Snapshot M-D stack before repository cleanup").

## Environment

- Conda env `PokemonChampBot` (Python 3.11): `C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe`.
  Run scripts and pytest from the repository root.
- Node.js ≥ 22.18. Pinned Showdown engine: `python scripts/setup_showdown_engine.py` →
  `vendor/showdown-engine/node_modules/pokemon-showdown` (`fa76963`, Regulation M-D).
- `CURRENT_REGULATION = "MD"` in `config/regulation.py` is the only regulation switch. Do not hardcode
  format IDs or `reg_md` paths in new code.
- Nothing reads from `tmp/`. Runtime state lives in `cluster_artifacts/` (checkpoints),
  `src/cv_bridge/assets/species_cls.pt`, `data/exhibition/` (scoreboard), `vendor/` (engine, reader
  tooling) and `logs/` (session logs). All are git-ignored binaries; back them up.

## Deployed pipelines

| Pipeline | Entry point | Verify |
|---|---|---|
| Switch 1.3.0 live advisor (read-only) | `scripts\start_switch_advisor.bat` (OBS Virtual Camera, HUD :8788) | `python scripts/run_switch_live_advisor.py --video "logs/switch_captures/<rec>.mkv" --video-fps 1.0 --no-web` |
| Web exhibition | `scripts\start_exhibition.bat`, `--search` for OTS search | `python scripts/verify_exhibition_local.py --device cpu` |
| v3 self-play training / qualification | `scripts/selfplay_slot_v2_train.py`, `qualify_md_checkpoint.py`, `qualify_md_search.py` | [SELFPLAY.md](SELFPLAY.md) |
| Battle Helper | `scripts\start_battle_helper_lean.cmd`; portable build per [HELPER_BUILD.md](HELPER_BUILD.md) | `python -m pytest tests -q -k "battle_helper or direct"` |
| Singles | `scripts/verify_singles_baselines.py`, `train_bc.py`/`train_rl.py --format singles` | `python -m pytest tests -q -k singles` |

Promoted policy: `cluster_artifacts/md_tranche_v2_5m_85md_seed0/final.pt` (`NativeSlotPolicyV2`, width
256, `dca7f21449dc…`, 20.97M games). Species CNN: 420-class `species_cls.pt` (98.17% val top-1).

## Cleanup decisions (Dec 5, 2026)

- Kept: Switch advisor, exhibition, v3 training and M-D eval tools, Battle Helper (with the passive
  direct reader it needs), Singles. Removed: emulator OCR tap bridge (`shadow_loop`, `emulator_bridge`,
  `deploy_session`, frame replay), doubles replay-BC/PPO experiments, all self-play research
  milestones (P0–P3CD, M2–M8 studies), their configs, tests and docs.
- Deployed self-play code imports only `src/doubles/selfplay/{common,provenance,native_slot_policy*,
  md_channel_session,slot_v2_search,pikapro_env,replay_html,slot_v2_showdown_handler,validation_sources}`.
- The two current M-D eval runners moved from `tmp/` into `scripts/qualify_md_checkpoint.py` and
  `scripts/qualify_md_search.py`. The optional M-C control replay (`--mc-control-manifest`,
  `--mc-engine`) needs a frozen `aa6d5f0` engine that is no longer kept locally.
- Vendored inputs: `data/reg_mc/mc_train_roster_921.json` (M-C roster), `data/reg_md/official/*.html`
  (Nintendo allowlists), `docs/evidence/*.json` (reports behind the current model and search).

## Known gaps

1. **Battle Helper has not been moved to Regulation M-D.** `data/battle_helper/` holds only `reg_mc`
   dex bundles, so under `CURRENT_REGULATION = "MD"` the helper raises `DexUnavailable` and
   `run_portable_helper.py --self-check` fails. In source mode `config/settings.SHOWDOWN_DIR` points at
   the sibling `../pokemon-showdown` (git HEAD `aa6d5f0`), whose `dist/sim` and `data/` differ from the
   vendored `fa76963` engine; only `dist/sim/index.js` matches, which is all the pin hash checks.
   Fix together: repoint `SHOWDOWN_DIR` at the pinned engine, run
   `python scripts/refresh_battle_helper_data.py --dex`, regenerate reference fixtures. Until then
   `tests/test_battle_helper_meta_ui.py::test_single_paste_menu_saves_shared_team_without_asking_for_format`
   hangs (the stubbed dialog loops on an un-stubbed warning); deselect it.
   LDPlayer is not installed on this machine (`find_ldplayer_adb()` finds nothing), so the helper's
   live mode cannot run here. Helper UI tests that leave an auto-connect timer running can later
   open a modal "adb.exe was not found" warning and hang the suite; run helper tests per file with
   a timeout and `QT_QPA_PLATFORM=offscreen`.
2. **v2 on the Switch team is unproven.** v2 vs v1 with `teams/reg_md_team.txt` scored 45.0%
   (CI 36.7–53.3%, n=120).
3. `slot_v2_showdown_handler.py` has no lean runner for playing on a Showdown server; the M7 runner
   was a research script and was removed.
4. Newest Switch recording `logs/switch_captures/2026-12-05 10-42-06.mkv` (session
   `logs/switch_live/20261205_104134`) has not been audited.

## Next work

1. Continue Switch Ranked trials on v2; audit the Dec 5 morning session.
2. Exhibition: add a `policy`/`search` selector to `web/exhibition/index.html`; choose a host
   (Fly.io 2 GB + volume vs Cloudflare Tunnel).
3. v3 when more M-D teams exist (plan in [SELFPLAY.md](SELFPLAY.md#deferred-v3-plan)).
4. Singles M-D: reserve fresh families, then train/evaluate (`src/singles/`).
5. Battle Helper: Showdex plan phases 3–5 ([SHOWDEX_INSPIRED_IMPLEMENTATION_PLAN.md](SHOWDEX_INSPIRED_IMPLEMENTATION_PLAN.md)).
