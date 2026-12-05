# P2 reference environment milestone

Implemented 2026-10-10 local time. P2 is ready for the requested milestone review.
The authoritative run is `tmp/selfplay-p2-reference-03/run-manifest.json`.
P0–P2 now has an executable, bounded reference-environment gate. P3, policy
training and strength evaluation remain pending. The existing search foundation
is not a performance replication. No paid compute, public ladder, deployment
or emulator input occurred.

## Implementation and acceptance

`src/doubles/selfplay/reference_env.py` and the isolated Node bridge provide
batched local operations, per-actor observations/requests, atomic simultaneous
choice, exact trusted snapshots, real interruptions and explicit complete-turn
continuation policies. Existing helper/live, collector and matrix search code
was not changed. Read `REFERENCE_ENV_V1.md` for the complete contract.

- **176 targeted pytest tests passed**, zero failures/errors/skips: 93 self-play
  tests in 27.46 s and 83 adjacent corpus/scheduler/search/action/collector tests
  in 3.96 s. The JUnit reports are frozen under the run's `tests/`. Fourteen new
  Python tests include a real-engine suite with 14 named checks and 21 recorded
  fixtures; those checks are included within the pytest totals.
- Fixtures cover CTS/OTS preview, moves, single replacement in either slot,
  double replacement, an actual spread double KO, one-bench shortage,
  Struggle/recharge with no bench, a pivot before remaining queued moves,
  one-sided waits, explicit complete-turn continuation, private hidden-trap
  correction and a terminal Perish Song residual with one-time reward.
- Snapshot round trips, deterministic siblings, invalid/stale actions and
  continuation-policy errors restore truth, exact requests, PRNG, knowledge and
  counters. Direct reference and wrapped public logs agree. Native request
  regeneration is bypassed because it can mutate locked/trapping flags and lose
  private corrections.
- Exhaustive fixture joint choices agree with reference `side.choose`; every
  enabled first code admits a second code. Duplicate switches/mechanics are
  excluded, with no fabricated pass. Codec tests cover all 147 codes in both
  slots, and target/roster remappings are checked against real engine choices.
- Perturbing unrevealed opposing allocations, nature, sets, ability/type, PP,
  active/bench HP, private bench order, PRNG and pending choice preserves the
  other actor's observation/request when its information and actual request are
  unchanged. Input-sensitive deterministic test logits also match. Subsequent
  real move reveals change knowledge and logits. A future neural tensorizer
  still needs its own leakage checks.
- **16/16 full games terminated**, zero truncations: eight smoke and eight
  expanded-training games, 16 distinct teams/families, paired side orientations,
  eight CTS and eight OTS games. Both actor views are hashed at every transition.
  No development/final outcomes were exposed.
- Exact replay verified **240 attempted transitions**, including one legitimate
  private menu correction, and **all 16 final truth/knowledge states**. Events,
  rewards, completions, acceptance and actor input hashes matched.

The sandboxed adjacent test attempt hung at the known poke-env socket import.
Only that named process was stopped; the same offline group passed outside the
sandbox. The self-play group needed no workaround. Runs 01 and 02 are retained
as diagnostic history; 03 includes final contract checks, corrected event turn
stamps and strict action-slot encoding.

## Measured throughput and strength limits

Run 03 used one Node v24.13.1 process, Python 3.11.15 in PokemonChampBot, Windows
AMD64 with 16 logical CPUs, and batches of four. Uniform actors sampled complete
legal joint pairs. The **1.38854 s** game loop includes Python selection, JSON
transport, persistent public history, projection and trace hashing. It excludes
inventory/startup, reset validation and final-state transfer.

- 239 accepted boundaries, 420 successful player decisions, 164 completed turns.
- 32 preview decisions, 60 interruption decisions and one private rejection.
- **302.48 player decisions/s**, **118.11 completed turns/s**, **11.52 games/s**.
- 65 gameplay batches: median 16.38 ms, p95 21.41 ms.
- Inventory/startup 9.1843 s; reset/team validation 0.3515 s.
- Eight post-game transport samples: median snapshot 2.448 ms; restore plus
  actor projection 4.137 ms. These are not native copy timings.
- Node RSS after gameplay: 194,232,320 bytes (185.23 MiB), not peak memory.
  Sixteen environments and their complete public histories were retained.

Short seeded games do not establish sustained training throughput, exhaustive
mechanic certification, GPU inference performance or long-history memory use.
Full histories favor auditability; tensorization/batching needs a fresh budget.

**Strength: not measured.** Uniform actors provide no useful strength estimate
or author comparison. No BC/PPO/search baseline was evaluated and no checkpoint
was trained. All three replication labels remain false. Contract schemas, the
147-entry request-slot codec, seeds, actor and bounds are project defaults,
not disclosed mikumiku37 settings.

## Exact bindings and reproduction

Run envelope:
`cdeaa058e16d12d7b761fec48fc68eb69b15abcf6f84450ace049e2b4d765c2c`.
Manifest file SHA-256:
`0b3eada4acc680a1a457ad965362350fb847a2b2df6da4aefdaa178656ece0dc`.
Other exact file hashes:

- Report: `73a187da5816419f960af099b5b45b56103bb38efcf9c394a3ba6ace75e3e877`.
- Fixtures: `03360b6a2470fb0a89c9c780cc914717650a6c62c4e1d074f4035fdd596753d3`.
- Trace: `26307c69a19c87a76e02c050989d65783c1d1d61acc932ac8107eb27ded1bb0e`.
- Schedule: `2ee55c72c3520a25d9bb9482f801fff4fcaa5f5c15de5122989823f51c4e38f0`.

`config/selfplay/p2.json` binds the clean 1,322-file engine tree
`055e819524091385b92da0cf82c8a64906fc51b3febabe042cb9df9804947361`,
P1b smoke/train hashes and bounded sampling. The manifest records the resolved
format/regulation, complete dirty-source inventory, machine, argv/config,
schedule, tests and every artifact hash. `source/` freezes 16 runtime/config
files; `runtime-files.json` rejects replay against changed runtime bytes.
`final-states/` contains trusted private evidence, never actor inputs. Preserve
ignored tmp corpora, originals, registries, engine, run and review evidence when
copying experiments; they are not committed files.

Run from the repository root. For a new measurement use fresh output/test-temp
directories. Exact completed commands:

```powershell
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -m pytest tests/selfplay -q -p no:cacheprovider --basetemp tmp/pytest-selfplay-p2-release3 --junitxml tmp/selfplay-p2-tests-release3.xml
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -m pytest tests/test_team_corpus.py tests/test_team_scheduler.py tests/test_simultaneous_search.py tests/test_joint_action_scorer.py tests/test_joint_slot_mask.py tests/test_state_fork_collector.py -q -p no:cacheprovider --basetemp tmp/pytest-selfplay-p2-adjacent-final --junitxml tmp/selfplay-p2-adjacent-tests-final.xml
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe scripts/check_selfplay_reference.py --out tmp/selfplay-p2-reference-03 --test-report tmp/selfplay-p2-tests-release3.xml --test-report tmp/selfplay-p2-adjacent-tests-final.xml
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe scripts/check_selfplay_reference.py --replay tmp/selfplay-p2-reference-03
```

`tmp/selfplay-p2-review-01/` holds the preservation/replay audit. Before editing
the active handoff and continuation, every P1b review binding was verified and
their old bytes frozen under `prior-documents/`. The old review manifest is
unchanged; `document-migration.json` explicitly maps its two historical paths
to preserved bytes. P0/P1/P1b artifacts and original/clean engine inventories
are checked again. Only the two authorized active self-play handoff documents
may differ from the starting source inventory; unrelated work is preserved.

## Continuation after review

The P2 gate is complete for this bounded reference contract. Review the contract,
fixtures, trace and preservation audit before P3. P3 must consume the P1b
mechanics inventory/delta and implement a differential-tested fast backend with
the same actor boundary. Its equivalence, throughput and support gates remain
open. Neural tensorization, trained policies, belief labels or search integration
require fresh privacy/action checks. Do not attach an old 107-entry policy ABI
to request-slot-v2 without a versioned adapter.

No P3 implementation, training, paid budget, deployment, ladder or emulator
authorization is inferred from this P2 milestone. The separate helper clean-build
pause remains unchanged.
