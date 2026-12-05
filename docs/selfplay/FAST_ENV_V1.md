# Restricted Rust environment v1

P3a implements the plan's first legal vertical slice. It is an independent Rust
transition kernel with a Python batch adapter and the corrected P2 backend as
its reference. It does not admit the P1b training corpus. Read
`P3_RUST_SLICE_REPORT.md` before using its throughput numbers.

The preferred public entry point is `FastBatchPool` in
`src/doubles/selfplay/fast_batch.py`. The lower-level `FastPool` is used by the
sealed differential/benchmark harness. Native steps never call Python or
Showdown; one FFI call advances a batch. Reset validation and observation
projection run in Python and are included in the measurements. Batch reset is
a convenience loop over native resets, with independent results per environment.

## Admitted inputs and explicit exits

Each team contains exactly one each of Annihilape/Inner Focus, Banette/Insomnia,
Chandelure/Flash Fire, Cofagrigus/Mummy, Gardevoir/Synchronize and Sableye/Keen Eye.
Roster permutations and ordered bring-four selections are allowed. Sets are
level 50, male, Hardy, no item, zero Champions points, 31 IVs and exactly
`[nightshade, protect]` in that order. These are project diagnostic defaults.
The abilities cannot activate from these two moves in this domain. Night Shade
deals fixed level damage; no admitted target is Normal. General damage formulas,
criticals, spread damage, other abilities and held items are not implemented.

The fixed dex is exported and validated against the pinned simulator at build
time. The format is resolved from `config/regulation.py`; changed formats must
be rebuilt and revalidated. The build rejects a recipe that expands the domain
without extending the kernel. Public resets reject unknown set fields or
unsupported sets; they never silently approximate them.

A living active with both moves exhausted would require Struggle. A step into
that state returns error 3 and restores the entire prior core/history. This is
an explicit domain exit, not a fallback move or a passing differential boundary.
No such exit occurred in the sealed 100k campaign. Unbounded games consisting
of repeated switches can also exceed a caller's decision cap. The campaign
records those separately; it had none. Neither limitation establishes support
for arbitrary legal games.

## Actor contract: `compact-doubles-v1`

The detached DTO contains `phase`, a monotonic `revision`, legal joint `pairs`
and contiguous `int32` tensors. Arrays are read-only by default; changing a
detached array cannot mutate the environment. The reference adapter derives
actor data from P2 ActorViews, with trusted state exported separately.

- `own[6,8]`: species ID, exact HP, maximum HP, Night Shade PP, Protect PP,
  brought flag (-1 before preview), active slot (-1 if inactive), speed.
- `foe[6,7]`: species ID, displayed HP percent, interval lower percent, interval
  upper percent, fainted flag, known-move bits (1 Night Shade, 2 Protect),
  public active slot. Entries are first-appearance IDs, never private roster IDs.
  Unseen cells are -1. Public HP follows the pinned simulator's percentage
  boundaries, including its exact 20/50 percent distinctions.
- `preview[6]`: canonical species IDs for the public six-species multiset.
- `sheet[6,5]`: public species, ability, nature, gender and level IDs/values.
  CTS cells are -1. The only admitted nature/gender IDs are 0=Hardy and 0=male;
  ability IDs follow the fixed species rows. OTS publishes no points or IVs.
- `field[3]`: turn, information mode (0 CTS/1 OTS), terminal outcome
  (-1 loss/0 ongoing/1 win).
- `events[N,7]`: complete numeric public history, never truncated. Columns are
  event kind, actor relative side, actor ID, target relative side, target ID,
  argument 0, argument 1. Relative side 0 is ally, 1 foe, -1 absent.

Event kinds are 1 switch, 2 move, 3 damage, 4 faint, 5 Protect success,
6 failure, 7 Protect block, 8 turn, 9 upkeep, 10 win, 11 no target,
12 switch-health. Switch-health expands the original public switch line; it is
not an extra simulator event. Move argument 0 is 0 Night Shade/1 Protect.
Damage/health arguments are HP and denominator (own exact, foe percentage,
faint 0/0). Switch arguments are slot and species ID. Turn argument is the turn.
Win argument is canonical winner side 0=p1/1=p2; `field` holds relative outcome.
No seed, pending opposing choice, private opponent HP/PP, truth hash or snapshot
handle enters an ActorView. Fixed opponent sets make this diagnostic domain
strategically much simpler than the training domain.

Preview has 360 ordered bring-four choices. Subsequent `pairs` use the existing
`request-slot-v2` codec: 0 pass, 1..6 original own roster switches, 7..11 the
first move's geometric target codes, 14 the second move's self target.
No other codes are admitted. Choices contain `decision_id` as a decimal string
and either four `r0`..`r5` roster IDs in `order`, or two integer `codes`.
Waiting sides supply `None`. Both sides validate before mutation. Stale,
illegal and terminal steps return structured per-environment errors; one failed
environment does not block another valid environment in the batch.

`step_batch` returns rewards, completed-turn counts and terminal reason
`all_brought_fainted`. Rewards are terminal-only and emitted once. Further
terminal actions fail with zero reward. `advance_until_decision` returns the
current boundary and never chooses an action.

## Trusted state and chance contract

The native fixed core is 876 bytes, plus both complete event vectors. Snapshots
copy core and history, and use pool-owned opaque handles. Restore preserves all
knowledge, masks, ordering, PP, counters and named chance behavior. Handles are
trusted control-plane objects and cannot be passed to actors.

`named-u32-v1` hashes a private u32 seed, turn, original actor UID and semantic
tag (1 tie rank, 2 Protect, 3 retarget). The same named outcomes are installed
in the reference fixture. Protect succeeds when `floor(draw * denominator /
2**32) == 0`; its chain denominators are 3, 9, 27, 81, 243 and 729. Current
retargeting has at most one living alternative. No alignment of native
Showdown PRNG draw counts is claimed. Separate tests exercise the unmodified
reference PRNG/callback frequencies.

Canonical comparisons include HP, PP, speed, brought state, active/bench order,
first-appearance aliases, all public HP/move knowledge, Protect flags, stall
counters/eligible turns, revisions and accounting. Preview's pending start is
represented explicitly; admitted nonterminal requests otherwise have empty
queues. Unexpected pending work fails comparison. Terminal queues are saved in
oracle evidence but cannot execute and are excluded from future-state equality.
Native Showdown RNG internals are excluded because named chance replaces their
future semantic draws. Full P2 observations remain a separate schema; this
restricted compact DTO is not a replacement for general P2 observation support.

## Local use

Use the `PokemonChampBot` Python environment. Bootstrap the workspace-only
toolchain if absent, then build into a fresh `tmp` directory:

```powershell
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe scripts/setup_selfplay_rust.py
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe scripts/build_selfplay_fast.py --out tmp/selfplay-p3-new-build
```

The setup downloads SHA-checked official Rust 1.90.0 GNU components into
workspace `tmp`; it does not install globally or change PATH. The standalone
installation approach follows the [Rust documentation](https://forge.rust-lang.org/infra/other-installation-methods.html).
Build output includes the exact compiler/linker commands, static dex, DLL,
native tests and a hashed manifest. The DLL and snapshots are trusted local
control-plane artifacts.

```python
from pathlib import Path
from src.doubles.selfplay.fast_batch import FastBatchPool

with FastBatchPool(Path("tmp/selfplay-p3-build-12/build-manifest.json"), width=32) as pool:
    team = [row["set"] for row in pool.dex["species"]]
    results = pool.reset_batch([
        {"index": 0, "teams": [team, team], "seed": 37, "information_mode": "cts"}
    ])
    assert results[0]["ok"]
    views = results[0]["views"]
    choices = [
        {"decision_id": str(v.revision), "order": ["r0", "r1", "r2", "r3"]}
        for v in views
    ]
    result = pool.step_batch([(0, choices)])[0]
    assert result["ok"]
```
