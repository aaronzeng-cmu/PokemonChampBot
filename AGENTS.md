# AGENTS.md

For Cursor / coding agents working in this repo:

1. Use conda env **`PokemonChampBot`** (Python 3.11) — see `.cursor/rules/python-environment.mdc`.
2. Read **[docs/AGENT_HANDOFF.md](docs/AGENT_HANDOFF.md)** for current status, live run commands, key CV modules, and known gaps.
3. Skim [README.md](README.md) and [docs/architecture_map.md](docs/architecture_map.md) for layout.
4. Ranked regulation is a single switch: `CURRENT_REGULATION` in [config/regulation.py](config/regulation.py). Do not hardcode format IDs, `MC`/`MB`, or `reg_mc` paths in new code.

Do not commit `.env`, large `logs/` dumps, or `*.bak` team backups unless the user asks.
