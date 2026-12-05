# File map and preservation guide

Start with the milestone README and NEXT_AGENT. Historical phase reports describe their original scope and may contain superseded next actions; they are not current launch instructions. Files stay in place to preserve imports, path/hash bindings and external links.

## Working areas

### Original public-author research

- [SELF_PLAY_REPLICATION.md](C:/Projects/Fun/PokemonChampBot/docs/SELF_PLAY_REPLICATION.md)
- [SELF_PLAY_REPLICATION_IMPLEMENTATION_PLAN.md](C:/Projects/Fun/PokemonChampBot/docs/SELF_PLAY_REPLICATION_IMPLEMENTATION_PLAN.md)
- [vgc_bot_sources_2026-10-10.json](C:/Projects/Fun/PokemonChampBot/docs/research/vgc_bot_sources_2026-10-10.json)

### Current host and process ownership

- [owned_host_v3.py](C:/Projects/Fun/PokemonChampBot/src/doubles/selfplay/owned_host_v3.py)
- [windows_job_v3.py](C:/Projects/Fun/PokemonChampBot/src/doubles/selfplay/windows_job_v3.py)
- [process_ownership_v2.py](C:/Projects/Fun/PokemonChampBot/src/doubles/selfplay/process_ownership_v2.py)
- [owned_child_bootstrap_v2.py](C:/Projects/Fun/PokemonChampBot/scripts/owned_child_bootstrap_v2.py)
- [validate_shutdown_repair_v3.py](C:/Projects/Fun/PokemonChampBot/scripts/validate_shutdown_repair_v3.py)

### Current host regression coverage

- [test_owned_host_v3.py](C:/Projects/Fun/PokemonChampBot/tests/selfplay/test_owned_host_v3.py)
- [test_shutdown_orphan_windows_v3.py](C:/Projects/Fun/PokemonChampBot/tests/selfplay/test_shutdown_orphan_windows_v3.py)
- [test_shutdown_storage_v3.py](C:/Projects/Fun/PokemonChampBot/tests/selfplay/test_shutdown_storage_v3.py)

### Historical competence controller (version rather than mutate)

- [competence_protocol.py](C:/Projects/Fun/PokemonChampBot/src/doubles/selfplay/competence_protocol.py)
- [competence_host.py](C:/Projects/Fun/PokemonChampBot/src/doubles/selfplay/competence_host.py)
- [competence_campaign.py](C:/Projects/Fun/PokemonChampBot/src/doubles/selfplay/competence_campaign.py)
- [competence_learning.py](C:/Projects/Fun/PokemonChampBot/src/doubles/selfplay/competence_learning.py)
- [competence_statistics.py](C:/Projects/Fun/PokemonChampBot/src/doubles/selfplay/competence_statistics.py)
- [competence_learning.json](C:/Projects/Fun/PokemonChampBot/config/selfplay/competence_learning.json)

### Learning representation, corrections and reference runtime

- [tactical_model.py](C:/Projects/Fun/PokemonChampBot/src/doubles/selfplay/tactical_model.py)
- [tactical_features.py](C:/Projects/Fun/PokemonChampBot/src/doubles/selfplay/tactical_features.py)
- [tactical_learning.py](C:/Projects/Fun/PokemonChampBot/src/doubles/selfplay/tactical_learning.py)
- [tactical_supervision.py](C:/Projects/Fun/PokemonChampBot/src/doubles/selfplay/tactical_supervision.py)
- [tactical_teacher.py](C:/Projects/Fun/PokemonChampBot/src/doubles/selfplay/tactical_teacher.py)
- [tactical_corrections.py](C:/Projects/Fun/PokemonChampBot/src/doubles/selfplay/tactical_corrections.py)
- [reference_env.py](C:/Projects/Fun/PokemonChampBot/src/doubles/selfplay/reference_env.py)

### Separate archival policy and reader

- [p3bu_archival_policy.json](C:/Projects/Fun/PokemonChampBot/config/selfplay/p3bu_archival_policy.json)
- [p3bt_archive_v1.py](C:/Projects/Fun/PokemonChampBot/src/doubles/selfplay/p3bt_archive_v1.py)
- [assess_p3bt_archive.py](C:/Projects/Fun/PokemonChampBot/scripts/assess_p3bt_archive.py)

### Exact exposure and checkpoint lineage

- [run-manifest.json](C:/Projects/Fun/PokemonChampBot/tmp/selfplay-p3bt-proposal-01/run-manifest.json)
- [competence_assets.py](C:/Projects/Fun/PokemonChampBot/src/doubles/selfplay/competence_assets.py)
- [tactical_protocol.py](C:/Projects/Fun/PokemonChampBot/src/doubles/selfplay/tactical_protocol.py)

## Key sealed evidence

Exact manifest-file hashes are in evidence-index.json; internal `manifest_sha256` values are a separate digest convention. This index does not issue acceptance.

- source_package: [selfplay-p3bu-review-package-02](C:/Projects/Fun/PokemonChampBot/tmp/selfplay-p3bu-review-package-02/run-manifest.json)
- reviewer_agent_acceptance: [acceptance](C:/Projects/Fun/PokemonChampBot/tmp/p3bu-bugbot-review-01/acceptance/run-manifest.json)
- ready_evidence: [selfplay-p3bu-results-ready-01](C:/Projects/Fun/PokemonChampBot/tmp/selfplay-p3bu-results-ready-01/run-manifest.json)
- archival_result: [selfplay-p3bu-archival-01-result](C:/Projects/Fun/PokemonChampBot/tmp/selfplay-p3bu-archival-01-result/run-manifest.json)
- reviewed_report: [selfplay](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BU_SHUTDOWN_REPAIR_AND_ARCHIVAL_ASSESSMENT.md)
- original_claim_preserved: [selfplay-competence-runs](C:/Projects/Fun/PokemonChampBot/tmp/selfplay-competence-runs/ecad41a969954b18950750e34cb4fd4f.claim.json)
- p3bu_delivery: [selfplay-p3bu-delivery-01](C:/Projects/Fun/PokemonChampBot/tmp/selfplay-p3bu-delivery-01/run-manifest.json)
- p3bt_proposal: [selfplay-p3bt-proposal-01](C:/Projects/Fun/PokemonChampBot/tmp/selfplay-p3bt-proposal-01/run-manifest.json)
- p3bt_failure: [selfplay-p3bt-failure-01](C:/Projects/Fun/PokemonChampBot/tmp/selfplay-p3bt-failure-01/run-manifest.json)
- p3bt_shutdown_review: [review](C:/Projects/Fun/PokemonChampBot/tmp/p3bt-shutdown-review-01/review/run-manifest.json)
- p3bs_final: [selfplay-p3bs-long-final-release-01](C:/Projects/Fun/PokemonChampBot/tmp/selfplay-p3bs-long-final-release-01/run-manifest.json)
- p3bs_outcome_review: [review](C:/Projects/Fun/PokemonChampBot/tmp/p3bs-outcome-review-01/review/run-manifest.json)

## Storage and cleanup

Do not move or delete sealed proposal/result/review/failure roots, source snapshots, claims, raw games, checkpoints, teacher data, recovery records, runtime dependencies or corpus bindings. A small manifest is not a backup of its referenced files. No large evidence archive was duplicated here. Use the exact proposal `parent_checkpoints`, `pool` and referenced manifests for checkpoint/corpus discovery; do not select checkpoints by modification time. Keep failed attempts as historical evidence. A future cleanup requires a verified transitive dependency inventory and a separately reviewed retention plan.

## Historical reports by stage

### Current result, repair and failure evidence

- [P3BS_OUTCOME_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BS_OUTCOME_REVIEW.md)
- [P3BS_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BS_REVIEW.md)
- [P3BS_TACTICAL_CAMPAIGN.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BS_TACTICAL_CAMPAIGN.md)
- [P3BT_BUGBOT_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BT_BUGBOT_REVIEW.md)
- [P3BT_COMPETENCE_PLAN.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BT_COMPETENCE_PLAN.md)
- [P3BT_IMPLEMENTATION.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BT_IMPLEMENTATION.md)
- [P3BT_SHUTDOWN_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BT_SHUTDOWN_REVIEW.md)
- [P3BU_SHUTDOWN_REPAIR_AND_ARCHIVAL_ASSESSMENT.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BU_SHUTDOWN_REPAIR_AND_ARCHIVAL_ASSESSMENT.md)

### Diverse learning and tactical development

- [P3BM_FRESH_LEARNING_RUN.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BM_FRESH_LEARNING_RUN.md)
- [P3BM_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BM_REVIEW.md)
- [P3BN_DIVERSE_LEARNER_INTEGRATION.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BN_DIVERSE_LEARNER_INTEGRATION.md)
- [P3BN_DIVERSITY_AND_STRENGTH_PLAN.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BN_DIVERSITY_AND_STRENGTH_PLAN.md)
- [P3BO_DIVERSE_CAMPAIGN.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BO_DIVERSE_CAMPAIGN.md)
- [P3BO_OUTCOME_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BO_OUTCOME_REVIEW.md)
- [P3BO_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BO_REVIEW.md)
- [P3BP_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BP_REVIEW.md)
- [P3BP_RUN_MANIFESTS.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BP_RUN_MANIFESTS.md)
- [P3BP_TACTICAL_LEARNING.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BP_TACTICAL_LEARNING.md)
- [P3BP_TACTICAL_LEARNING_PLAN.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BP_TACTICAL_LEARNING_PLAN.md)
- [P3BQ_TACTICAL_CAMPAIGN.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BQ_TACTICAL_CAMPAIGN.md)
- [P3BR_INDEPENDENT_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BR_INDEPENDENT_REVIEW.md)
- [P3BR_REQUEST_CORRECTION_REPAIR.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BR_REQUEST_CORRECTION_REPAIR.md)

### Runtime admission and learner integration

- [P3AP_RESTRICTED_RUNTIME.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AP_RESTRICTED_RUNTIME.md)
- [P3AP_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AP_REVIEW.md)
- [P3AQ_PPO_SMOKE.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AQ_PPO_SMOKE.md)
- [P3AR_BATCHED_RESUME.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AR_BATCHED_RESUME.md)
- [P3AS_POLICY_COORDINATES.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AS_POLICY_COORDINATES.md)
- [P3AT_NATIVE_DIVERSITY.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AT_NATIVE_DIVERSITY.md)
- [P3AU_CERTIFICATION_DIAGNOSTICS.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AU_CERTIFICATION_DIAGNOSTICS.md)
- [P3AV_CONNECTED_DIVERSITY.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AV_CONNECTED_DIVERSITY.md)
- [P3AW_ACTUAL_MECHANIC_COLLECTION.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AW_ACTUAL_MECHANIC_COLLECTION.md)
- [P3AX_INTEGRATED_PRODUCTION_DIAGNOSTICS.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AX_INTEGRATED_PRODUCTION_DIAGNOSTICS.md)
- [P3AX_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AX_REVIEW.md)
- [P3AY_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AY_REVIEW.md)
- [P3AY_SPARSE_COVERAGE_AND_GATE_PREPARATION.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AY_SPARSE_COVERAGE_AND_GATE_PREPARATION.md)
- [P3AZ_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AZ_REVIEW.md)
- [P3AZ_TIMING_SCOPE_REPAIR.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AZ_TIMING_SCOPE_REPAIR.md)
- [P3BA_FOUR_LANE_BENCHMARK.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BA_FOUR_LANE_BENCHMARK.md)
- [P3BB_REPRESENTATIVE_PREPARATION.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BB_REPRESENTATIVE_PREPARATION.md)
- [P3BB_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BB_REVIEW.md)
- [P3BB_SCOPE_SUPPLEMENT.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BB_SCOPE_SUPPLEMENT.md)
- [P3BC_PAIRED_BENCHMARK.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BC_PAIRED_BENCHMARK.md)
- [P3BD_LONG_CONTROLLER.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BD_LONG_CONTROLLER.md)
- [P3BD_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BD_REVIEW.md)
- [P3BE_LAUNCH_BINDING.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BE_LAUNCH_BINDING.md)
- [P3BE_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BE_REVIEW.md)
- [P3BF_FINALIZATION_BLOCKER.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BF_FINALIZATION_BLOCKER.md)
- [P3BF_FRESH_CAMPAIGN.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BF_FRESH_CAMPAIGN.md)
- [P3BF_LAUNCH_REQUEST.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BF_LAUNCH_REQUEST.md)
- [P3BF_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BF_REVIEW.md)
- [P3BG_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BG_REVIEW.md)
- [P3BG_THREE_TEAM_RUNTIME.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BG_THREE_TEAM_RUNTIME.md)
- [P3BH_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BH_REVIEW.md)
- [P3BH_THREE_TEAM_LEARNER.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BH_THREE_TEAM_LEARNER.md)
- [P3BI_EXECUTED_LEARNER.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BI_EXECUTED_LEARNER.md)
- [P3BJ_MULTI_SEED_AND_COHORT.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BJ_MULTI_SEED_AND_COHORT.md)
- [P3BJ_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BJ_REVIEW.md)
- [P3BK_REPAIRS_AND_LONG_RUN.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BK_REPAIRS_AND_LONG_RUN.md)
- [P3BL_MEMORY_REPAIR.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3BL_MEMORY_REPAIR.md)

### Earlier simulator, mechanics and campaign validation

- [P0_P1_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P0_P1_REVIEW.md)
- [P0_REPORT.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P0_REPORT.md)
- [P1_DIVERSITY_EXPANSION.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P1_DIVERSITY_EXPANSION.md)
- [P1_REPORT.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P1_REPORT.md)
- [P1B_P2_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P1B_P2_REVIEW.md)
- [P1B_REPORT.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P1B_REPORT.md)
- [P2_REPORT.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P2_REPORT.md)
- [P2_REVIEW_FIXES.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P2_REVIEW_FIXES.md)
- [P3_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3_REVIEW.md)
- [P3_RUST_SLICE_REPORT.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3_RUST_SLICE_REPORT.md)
- [P3_TRAINING_ADMISSION_PLAN.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3_TRAINING_ADMISSION_PLAN.md)
- [P3AA_NATIVE_FLINCH_BOUNDARIES.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AA_NATIVE_FLINCH_BOUNDARIES.md)
- [P3AB_PROTECT_REACHABILITY_FLINCH_LIFETIME.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AB_PROTECT_REACHABILITY_FLINCH_LIFETIME.md)
- [P3AC_CONNECTED_SOURCE_CONTRACT.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AC_CONNECTED_SOURCE_CONTRACT.md)
- [P3ACAF_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3ACAF_REVIEW.md)
- [P3AD_CAMPAIGN_PREPARATION.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AD_CAMPAIGN_PREPARATION.md)
- [P3AE_RESUMABLE_EXECUTION.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AE_RESUMABLE_EXECUTION.md)
- [P3AF_LOSSLESS_TRACE_ARCHIVE.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AF_LOSSLESS_TRACE_ARCHIVE.md)
- [P3AF_REVIEW_FIXES.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AF_REVIEW_FIXES.md)
- [P3AG_FROZEN_ADMISSION_CAMPAIGN.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AG_FROZEN_ADMISSION_CAMPAIGN.md)
- [P3AGAI_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AGAI_REVIEW.md)
- [P3AH_FRESH_CAMPAIGN.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AH_FRESH_CAMPAIGN.md)
- [P3AI_REPAIRS_AND_RUNTIME.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AI_REPAIRS_AND_RUNTIME.md)
- [P3AJ_PRODUCTION_INTEGRATION.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AJ_PRODUCTION_INTEGRATION.md)
- [P3AJ_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AJ_REVIEW.md)
- [P3AK_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AK_REVIEW.md)
- [P3AK_SOURCE_BINDINGS_AND_OVERHEAD.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AK_SOURCE_BINDINGS_AND_OVERHEAD.md)
- [P3AL_FRESH_CAMPAIGN.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AL_FRESH_CAMPAIGN.md)
- [P3AM_APPLICATION_ATTRIBUTION_REPAIR.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AM_APPLICATION_ATTRIBUTION_REPAIR.md)
- [P3AM_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AM_REVIEW.md)
- [P3AN_ARCHIVAL_REASSESSMENT.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AN_ARCHIVAL_REASSESSMENT.md)
- [P3AN_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AN_REVIEW.md)
- [P3AO_ARCHIVAL_REASSESSMENT.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AO_ARCHIVAL_REASSESSMENT.md)
- [P3AO_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3AO_REVIEW.md)
- [P3B_ADMISSION_FOUNDATION.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3B_ADMISSION_FOUNDATION.md)
- [P3B_NATIVE_TURNS.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3B_NATIVE_TURNS.md)
- [P3B_PREPARED_RULES.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3B_PREPARED_RULES.md)
- [P3B_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3B_REVIEW.md)
- [P3C_NATIVE_LIFECYCLE.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3C_NATIVE_LIFECYCLE.md)
- [P3CF_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3CF_REVIEW.md)
- [P3D_NATIVE_PREVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3D_NATIVE_PREVIEW.md)
- [P3E_NATIVE_BOUNDARIES.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3E_NATIVE_BOUNDARIES.md)
- [P3F_NATIVE_JOURNAL.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3F_NATIVE_JOURNAL.md)
- [P3G_JOURNAL_REPAIRS.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3G_JOURNAL_REPAIRS.md)
- [P3GK_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3GK_REVIEW.md)
- [P3H_NATIVE_KNOWLEDGE.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3H_NATIVE_KNOWLEDGE.md)
- [P3I_FUTURE_STATE.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3I_FUTURE_STATE.md)
- [P3IR_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3IR_REVIEW.md)
- [P3J_CALLBACK_STATE.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3J_CALLBACK_STATE.md)
- [P3K_RETENTION_STATE.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3K_RETENTION_STATE.md)
- [P3L_HISTORY_OMISSIONS.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3L_HISTORY_OMISSIONS.md)
- [P3M_CONTROL_STATE.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3M_CONTROL_STATE.md)
- [P3N_TRANSPORT_STATE.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3N_TRANSPORT_STATE.md)
- [P3O_CONSTRUCTOR_STATE.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3O_CONSTRUCTOR_STATE.md)
- [P3P_PAYLOAD_STATE.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3P_PAYLOAD_STATE.md)
- [P3Q_FORWARD_STATE.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3Q_FORWARD_STATE.md)
- [P3R_QUEUE_STATE.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3R_QUEUE_STATE.md)
- [P3S_DEPENDENCIES_LOGGING.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3S_DEPENDENCIES_LOGGING.md)
- [P3SU_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3SU_REVIEW.md)
- [P3T_CHANCE_LIFECYCLE.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3T_CHANCE_LIFECYCLE.md)
- [P3U_CONTINUOUS_GEN5.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3U_CONTINUOUS_GEN5.md)
- [P3V_MECHANIC_CHANCE_GATES.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3V_MECHANIC_CHANCE_GATES.md)
- [P3VX_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3VX_REVIEW.md)
- [P3W_CLOSED_DRIVER_APPLIED_EFFECTS.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3W_CLOSED_DRIVER_APPLIED_EFFECTS.md)
- [P3X_TARGETED_CHANCE_COVERAGE.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3X_TARGETED_CHANCE_COVERAGE.md)
- [P3Y_MOONBLAST_PROTECT_TRANSITIONS.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3Y_MOONBLAST_PROTECT_TRANSITIONS.md)
- [P3YAB_REVIEW.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3YAB_REVIEW.md)
- [P3Z_FLINCH_CONDITIONAL_STARTUP.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/P3Z_FLINCH_CONDITIONAL_STARTUP.md)

### Cross-cutting plans and historical navigation

- [CONTINUATION.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/CONTINUATION.md)
- [CORPUS_V1.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/CORPUS_V1.md)
- [CORPUS_V2.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/CORPUS_V2.md)
- [EXECUTION_ROADMAP.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/EXECUTION_ROADMAP.md)
- [FAST_ENV_V1.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/FAST_ENV_V1.md)
- [REFERENCE_ENV_V1.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/REFERENCE_ENV_V1.md)
- [RUN_MANIFEST_V1.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/RUN_MANIFEST_V1.md)
