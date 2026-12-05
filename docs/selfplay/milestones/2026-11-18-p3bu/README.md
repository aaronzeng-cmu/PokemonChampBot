# Self-play milestone handoff — P3BU

Prepared 2026-11-18 (America/New_York). Latest completed development milestone: P3BU, delivered 2026-11-03. This is a documentation and file-organization milestone, not a new technical acceptance or experiment.

## Read in this order

1. This summary.
2. [Next-agent brief and consolidated next milestone](C:/Projects/Fun/PokemonChampBot/docs/selfplay/milestones/2026-11-18-p3bu/NEXT_AGENT.md).
3. [P3BU reviewed repair and archival assessment](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BU_SHUTDOWN_REPAIR_AND_ARCHIVAL_ASSESSMENT.md).
4. [P3BS independently accepted learning result](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BS_OUTCOME_REVIEW.md).
5. [Code, evidence and historical report index](C:/Projects/Fun/PokemonChampBot/docs/selfplay/milestones/2026-11-18-p3bu/FILE_MAP.md) as needed.

## Where the project stands

The objective remains an independent VGC bot with accurate simulation, an own-perspective actor/value model, PPO self-play and latency-bounded search that approaches the authors' reported performance. Restricted engineering and learning progress is demonstrated. Strong internal reproduction, external competitive strength and author-performance replication remain unestablished.

- **Runtime and diversity:** three native teams and 32 reference-backend training teams are admitted. These are distinct scopes; 32 reference teams do not imply native support. Broader mechanics/corpus work is preserved.
- **Working learning system:** complete trajectories, typed public features, supervised initialization, PPO, fixed/population opponents, paired evaluation, checkpoint/optimizer/RNG recovery, request corrections and artifact audits have run. Imprison held-choice and replay fixes are in the accepted lineage.
- **Latest accepted useful improvement — P3BS:** 47,424 nominal executions plus 34 verification replays; main runtime 7.98 hours. Original-heuristic score 44.66%, versus matched parent 17.84%; paired gain 26.82 percentage points, 95% interval [16.48, 36.60]. All three ancestries improved. Absolute score interval [35.77, 54.24]% does not establish the prespecified 50% competence target. This is a combined typed-learning intervention, not isolated evidence of PPO's contribution.
- **P3BT — failed operation:** worker and automatic audit passed, but descendant PID 35004 survived shutdown and required termination. The campaign remains failed; its one-use claim is consumed and original finalization did not run. Historical process identity/leak cause and complete orphan CPU/RAM assurance remain unresolved.
- **P3BU — completed repair:** a separate reviewer agent accepted the versioned Windows Job Object host package. Current v3 starts suspended, assigns ownership before interpreter execution, tracks known births through reparenting, rejects unknown required inspections, confirms cleanup and checks terminal storage including receipts. Thirty targeted tests passed. Two bounded CUDA/recovery revisions totaled 384 diagnostic/replay games, eight producer and four cold-replayed PPO steps, with zero campaign credit. The final storage-only delta was covered by separate regressions after lifecycle-02. Existing campaign entry points were not migrated automatically.
- **P3BU archival result — provisional:** all 42,026 result files, 40,512 root games plus 384 preparation games, 19,968 raw evaluation rewards, frozen statistics, 288 saved learning/audit lineages, three teacher-replay lineages and six recoveries were checked. This did not replay all intermediate gradients. Candidate heuristic score 48.57%, 95% interval [36.79, 61.21]%; candidate versus warm-only gain 2.86 points, interval [-6.97, 12.50]. Both are inconclusive. Scientific acceptance was not issued because historical resource assurance remains unresolved. Do not describe the cross-campaign point estimates as a new paired gain.

## Current stop point

P3BU technical review is finished; do not repeat the shutdown-repair milestone. P3BT operational failure and provisional scientific status remain explicit. The delivered handoff records no active milestone automation and no new campaign authorization. This documentation task did not inspect live OS processes or automation state. No new launch, admission, checkpoint promotion or deployment is granted by this handoff.

Next recommended substantial delivery: integrate the reviewed v3 host into a **new** experiment path, diagnose the weak marginal learning gain on training/development data, and deliver one bounded end-to-end competence package with a measured budget and fresh evaluation scope. See NEXT_AGENT.md for concrete completion criteria. Avoid another unchanged long campaign merely to obtain a clean exit.

## Organization and preservation

Reports, source files, configurations, checkpoints and sealed evidence remain at their original paths. This matters because manifests contain path/hash bindings and some Python modules bind historical proposals directly. The 134 pre-existing self-play Markdown documents are indexed by stage in FILE_MAP.md. The former long CONTINUATION.md is preserved byte-for-byte in this milestone's archive and replaced by a short entry point. Previous shared handoff and roadmap copies are also archived; their histories remain in their original files below the new navigation notices.

`evidence-index.json` records exact manifest-file SHA256 pins, source checks and the limits of this organization pass. `handoff-manifest.json` hashes this documentation package; it is a navigation snapshot, not a campaign acceptance certificate. Large raw evidence has not been copied or re-audited. Keep `tmp/` evidence and its dependencies: temporary-looking names do not make these disposable.

The workspace contains extensive unrelated uncommitted helper/perception/UI work. Preserve it. The prior handoff records AGENTS.md as revoked; historical instructions to read it do not reinstate it. The project Python is `C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe`; use explicit project cwd. Historical native-runtime certificate drift is unresolved separately from reference learning; do not weaken or silently regenerate its guard.
