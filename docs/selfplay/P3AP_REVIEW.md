# P3AP independent integration review — 2026-10-20

**Accepted for explicit admission of the exact two-team runtime. No blocking
finding.** The restricted certificate, native adapter, collector and admission
command satisfy the integration review required by P3AO. A separate acceptance
record now permits the explicit admission command. This review does not issue
production admission or run PPO: admitted teams remain zero, optimizer updates
remain zero, and strength remains unmeasured.

The reviewed capability is candidate07:
`tmp/selfplay-p3ap-capability-07/run-manifest.json`, SHA256
`240ba9a834bf55bdd3e5d2f387d4bf797dccf993419e78b8487102fb72fea0e9`.
Its 189-source digest is
`67d46d1a9e3656ec2e15699d789e54649bc20a02b9c5df2faa0262d327c9733b`.
Candidates01–06 and synthetic pytest review/admission fixtures are not accepted
production inputs.

## Independent checks

- Read the certificate/evidence verification, native adapter, collector,
  admission reader/issuer, validation harness, diversity ranking and associated
  tests. Checked their integration with the unchanged native wrappers and actor
  encoding.
- Re-ran the 122 targeted Python tests: **122 passed in 35.85 seconds**, with no
  failures, errors or skips. These include the unchanged training rejection and
  Gen5 suites. No Rust implementation changed or Rust-test rerun is claimed.
- Verified the final release, capability, validation and diversity envelopes,
  their listed artifacts and exact output membership; the bound command receipts
  and logs; accepted proof lineage, source capsules, build, engine and corpus.
  All 189 current source hashes agree, including the original 175 frozen sources.
  The active validation basis remains unchanged.
- Reproduced the original schedule's **64 complete differential games / 926
  boundaries / 1,980 actor-side comparisons / 156 owned restores** exactly, with
  zero mismatches.
- Added **16 fresh-seed games / 265 boundaries / 562 actor-side comparisons /
  44 owned restores**, with fresh roster permutations and policy seeds. All four
  ordered pairings and CTS/OTS were represented; zero mismatches. Across these
  two checks: **80 complete games / 1,191 boundaries / 2,542 actor comparisons /
  200 restores**. These are bounded integration checks, not additions to P3AO's
  statistical campaign.
- Reproduced four matched collector trials, each **64 complete games / 993
  boundaries / 1,777 player decisions / 155 snapshots**. All four hashes match
  each other and the original result:
  `b74555a5338a5071e990bf5d22f1b792edae25c0a8520d0cd9cb9a7535e21787`.
- Recomputed the diversity ranking, accepted requirement baseline and frequency
  counts exactly: **1,248 remaining training teams / 967 new-family
  representatives**, with source spread provenance retained.

The focused integrity/ranking checks took 10.79 seconds. The full 64-game
validation and four benchmark trials then took 102.46 seconds; the fresh-seed
check took another 11.21 seconds. The audit recorded elapsed and parent-process
CPU time separately: 124.46 seconds elapsed through the final differential
stage, 107.66 seconds parent CPU. Node child CPU is not included in that CPU
measurement.

## Runtime and admission assessment

The certificate consumes the accepted historical verdict as evidence without
pretending to rerun that archival job under its old environment. Exact executable
bindings and injection switches remain checked. Excluding PATH spelling from
equality is reasonable here because the resolved executable identities remain
bound; the test still rejects Node injection.

The adapter selects only the two exact corpus teams, certified modes and
continuous Gen5 operation. Native transitions do not call the reference
simulator. Policy input contains detached actor observations and legal candidates,
with immutable array data and a read-only observation mapping. Trusted state,
RNG, snapshot handles and submission tickets do not enter the policy input.

Choice validation precedes mutation; staging protects the target during reset
and restore, and step failures restore the native snapshot. Episode tickets and
revisions reject stale submissions. Snapshot continuation, independent slots,
terminal handling and output-buffer growth/retry are covered by tests and live
comparison. Width is storage for synchronous orchestration, not concurrent
collector lanes.

The collector maintains a separate decision chain for each player through wait
boundaries. Rewards reach each player's final decision once, without alternating
sign changes. Administrative cutoffs remain incomplete episodes, with no
reset-state bootstrap or draw conversion. A future trainer must explicitly
discard incomplete games for the proposed complete-episode pilot; the collector
returns them with flags and does not implement a learner-side filter itself.

The admission command requires a separate exact-hash integration acceptance,
matching capability/source/pool/mode/operation/chance bindings and matched
validation evidence. P3AO acceptance alone cannot enable it. Positive unit tests
use labelled synthetic approvals; those demonstrate the mechanism, not authority
to train. The new independent acceptance is verified through the production
review reader without issuing an admission.

## Throughput and remaining limits

The independent native trials measured **3.94 and 3.89 games/s**; reference
trials measured **3.77 and 3.90 games/s**. The aggregate ratio is **1.021x**.
This corroborates near parity, not a material speed advantage. The workload
includes full actor export, legal candidates, action mapping, guarded resets,
trajectory packing, snapshots and canonical hashing. It excludes initialization,
neural inference, optimization and league work. It also uses the validation
reset path; the pilot must measure the admitted training path.

The unexplained historical **8h50m** audit interval remains unresolved. Its
durable success/exit and sealed artifacts verify, and the bounded performance
measurement is separate. The independent bounded reproduction completed in
about two minutes and does not show that delay. This neither identifies nor
disproves the historical cause. Keep the interval out of throughput claims and
retain staged elapsed/CPU timing for future commands.

This review did not repeat the 54.9 GB archival reference scan, the 6,144-game
statistical reassessment or a whole-repository inventory scan. It reused the
accepted P3AO lineage and checked the restricted integration and its bindings.
Two-team validation, uniform collection and a passing pipeline do not establish
playing strength or broad corpus support.

## Next implementation package

1. Run `scripts/admit_selfplay_runtime.py` with candidate07 and the exact path/hash
   from `tmp/p3ap-independent-review-01/acceptance/run-manifest.json`, writing to a
   fresh output. Load the resulting `RestrictedAdmission` and collect with
   `training=True`. Preserve old build/corpus metadata and rejection guards.
2. Implement a small **from-scratch** actor/value/PPO smoke pilot. A reasonable
   initial bounded target is 128–256 complete games and 2–4 optimizer updates,
   balanced across the four pairings and CTS/OTS. Discard and count cutoffs.
   Freeze behavior versions during collection; verify legal joint-candidate
   probabilities, same-player returns/advantages, terminal bootstrap masking,
   finite gradients/updates and actual parameter changes. Make the discount
   convention across waits/pivots explicit. Reset any recurrent policy state
   with its episode.
3. Check checkpoint/resume and run a small fixed-seed reference-backend transfer
   evaluation against uniform/frozen baselines. Report pipeline metrics and
   outcomes with their small-sample limitations. No ladder or strength claim
   follows from this smoke test.
4. Measure admitted collection, model encoding/inference, update time, packing
   and peak memory separately before choosing a larger run. Batching inference
   and reducing repeated serialization are plausible next targets, but profile
   the actual model first. Preserve complete public knowledge and legal-action
   semantics; any changes to bound integration sources need a new capability
   and corresponding review.
5. Use the ranked training-only worklist to implement the next exact pool
   expansion. Requirement counts estimate work; they do not certify mechanics
   or interactions. The first representative's 13 extra obligations and
   high-frequency mechanics such as Tailwind are useful planning inputs. Keep
   held-out teams protected and require new pool/interaction evidence before
   admitting additional teams.

The independent acceptance has `training_admission_allowed=true` for only the
existing two-team scope and `training_admitted=false`. It binds both original
validation07 and this review's reproduced validation. Evidence, test XML, audit
script and fresh schedule are under `tmp/p3ap-independent-review-01/`.
No production admission, PPO, long campaign, basis activation or monitor change
was performed during this review.
