# Local Pokémon Showdown Server (Champions mod)

Training requires a **local** Showdown instance with the Champions mod (VGC 2026 Regulation M-C).

## Prerequisites

- Node.js 18+ (10+ minimum per upstream docs)
- Git

## Install

This repo clones Showdown to `c:\Projects\Fun\pokemon-showdown` (sibling of PokemonChampBot).

```bash
cd c:\Projects\Fun
git clone https://github.com/smogon/pokemon-showdown.git
cd pokemon-showdown
git pull
npm install
cp config/config-example.js config/config.js
```

Ensure your checkout includes the Champions mod (merged via [Implement Champions #11910](https://github.com/smogon/pokemon-showdown/commit/b555f4d8ce7250e72939fe0c12cc5b303741d203)).

## Update and verify Regulation M-C

The bot requests `gen9championsvgc2026regmc`. Update an existing checkout before
starting it, then verify that its format list contains the M-C entry:

```powershell
cd C:\Projects\Fun\pokemon-showdown
git pull --ff-only
npm install
npm run build
Select-String -Path config\formats.ts -Pattern "VGC 2026 Reg M-C"
```

Do not start league training if that last command returns no match. An older
checkout may contain only the legacy M-B format, which is not compatible with
the bot's authoritative M-C format ID.

## Run (development / training)

```powershell
cd C:\Projects\Fun\pokemon-showdown
node pokemon-showdown start --no-security
```

Default WebSocket: `ws://localhost:8000/showdown/websocket`

`--no-security` disables rate limits and auth — **only use on a trusted local machine**.

## Verify format

Keep the server terminal open. In a second PowerShell terminal, run:

```powershell
cd C:\Projects\Fun\PokemonChampBot
conda activate PokemonChampBot
python scripts\smoke_connect.py
```

A successful check prints the M-C format ID and one completed battle. poke-env
connects to `ws://localhost:8000/showdown/websocket` by default.

## Windows notes

- Allow Node through the firewall if connections fail.
- Run the server in a dedicated terminal while training.
- For `SubprocVecEnv`, each worker opens its own connection; the server must handle multiple concurrent battles.

## poke-env default

`ChampionsVGCRLEnv` uses `LocalhostServerConfiguration` (localhost:8000) by default.

## Champions team paste

Regulation M-C uses **Stat Points** (still pasted as `EVs:` in Showdown). Values are SP (max 66 total, 32 per stat), not traditional 508 EVs. See [teams/reg_mc_team.txt](teams/reg_mc_team.txt).
