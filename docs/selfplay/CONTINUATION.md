# Historical continuation through P3CC

Current work starts with the [November build plan](BUILD_PLAN.md). The
[P3CD result](P3CD_ACTOR_VISIBLE_SEARCH.md) closes the subsequent search study.

P3CC tested the exact training-label law, one override at a scheduled move request, with the best zero-game-selected head (the ten-input ridge). Across 864 fresh pairs it scored +0.12 points (95% −7.85 to +7.34). Held-out root gains of +5 to +12 points did not reproduce at any ordinal. Root-label reranking of the frozen P3BS policy (P3BZ through P3CC) is closed. P3BS remains the latest accepted learning gain. The next milestone should change what the policy learns, such as the training signal, opponent diversity or search using actor-visible information. It should not add another reranking head over the same fork labels. [P3CC result](P3CC_SCHEDULED_SINGLE_OVERRIDE.md)

P3CB reused the sealed P3CA scorer with at most one override per battle, inside the learner's first three move requests. It scored +4.34 points over the P3BS parent (95% −4.17 to +12.62) across 576 fresh pairs, positive in every ancestry, and missed the +5 and lower-bound gates. First overrides on the second move request gained +9.6 points post hoc, matching the training-root ordering. The next bounded step should keep the single-deviation law and parent fallback and strengthen the per-root signal. Options are a preregistered second-request test, more fitted roots per ordinal, or a larger confirmation. [P3CB result](P3CB_SINGLE_WINDOW_OVERRIDE.md)

P3CA fitted a 48-feature joint-action value head on 144 training roots and 2,288 terminal branch games, then played 288 fresh paired development contexts. The head scored 42.01% versus 49.31% for the P3BS parent, a −7.29-point change (95% interval −19.05 to +5.38), and lost in every ancestry. It overrode 58% of moves with estimated gains about three times its held-out root gain. The decision is no-go. Root-level reranking headroom remains real: +12.8 points opposite-stream, interval +2.4 to +25.7. [P3CA result](P3CA_JOINT_ACTION_VALUE_RESULT.md)

The next milestone should keep the ordinary parent as the fallback and make overrides rare and calibrated. Options are to limit live overrides to the trained request window (first three move requests), require estimated gains to clear a held-out-fitted margin, or gate on agreement between the full head and the ten-input ridge. Use fresh source games and a new frozen design before any development play. The standing boundary is two logical hours per experiment. [Next comparison](P3CA_JOINT_ACTION_VALUE_RESULT.md#decision-and-next-comparison)

P3BZ completed 972 terminal targeting branches and 288 fresh paired development contexts across the three accepted ancestries. The rule scored 47.57% versus 44.79% for the parent, a +2.78-point gain with a 95% interval of −6.58 to +13.04. It changed 165 battles at 0.496 ms p95. The whole-battle score gates failed. The 55 unexposed final families remain sealed. [P3BZ report and audit](P3BZ_JOINT_TARGETING_RESULT.md)

The next milestone should test a small joint-action value head over diverse legal attacks, switches and support decisions. Train on paired terminal gains using actor-visible typed features, check held-out family calibration and score one frozen reranking rule against the ordinary P3BS parent. Calibrate the full branch, fit, play and audit path before launch. [Candidate scope](P3BZ_JOINT_TARGETING_RESULT.md#next-bounded-comparison)

P3BY completed the team-preview comparison with all three accepted P3BS turn policies frozen. The selector changed 68 of 96 development previews and scored +0.52 points versus the sampled parent (95% interval −15.00 to +13.89). Legal alternatives changed at least one stream result in 74 of 96 contexts. The selector missed the paired strength gate and the fixed lead and unrestricted coverage choices lost points in every ancestry. The decision is no-go for this selector. [P3BY result and audit](P3BY_TEAM_PREVIEW_RESULT.md)

P3BX completed command averaging, matched supervised fits and fixed-preview games across all three accepted P3BS ancestries. Averaging reduced the label error estimate by 59%, with a paired interval crossing zero. Conditional choice stayed below the advancement gate and behind the public-feature ridge. Eligible Protect choices rose from 1/45 to 6/45. The fixed-preview score gain was +1.04 points, with a 95% interval of −16.67 to +26.19. The decision is no-go for Protect PPO and confirmation. [P3BX result](P3BX_OPPONENT_COMMAND_RESULT.md)

P3BW ended at the conditional fitting gate. It verified 216 terminal attack/Protect comparisons and showed that the actor can learn Protect mass. The matched rank fit improved held-out ranking across all three ancestries and reached 50.00–54.55% balanced accuracy on the exact pairs. [P3BW report](P3BW_TACTICAL_POLICY_RESULT.md)

P3BV completed the v3 launch and recovery path and returned a developmental no-go. All 55 eligible unexposed final families remain sealed. The proposed P3BW assignment covers diagnosis, training, paired battle evaluation, recovery and one decision. [P3BV result](P3BV_DEFENSIVE_PPO_PILOT.md) · [Next-agent brief](P3BW_TACTICAL_POLICY_DEVELOPMENT_BRIEF.md)

## Historical P3BU handoff

Updated 2026-11-18. Start with [the milestone handoff](C:/Projects/Fun/PokemonChampBot/docs/selfplay/milestones/2026-11-18-p3bu/README.md) and [the next-agent brief](C:/Projects/Fun/PokemonChampBot/docs/selfplay/milestones/2026-11-18-p3bu/NEXT_AGENT.md).

P3BU repair and separate archival assessment are complete and reviewed. P3BT remains operationally failed and scientifically provisional. P3BS remains the latest independently accepted useful-learning result. Admission remains three native / 32 reference teams; competitive strength is unmeasured. No new campaign launch is authorized.

The prior continuation log is preserved byte-for-byte at [the historical continuation archive](C:/Projects/Fun/PokemonChampBot/docs/selfplay/milestones/2026-11-18-p3bu/archive/docs/selfplay/CONTINUATION.md). Its old running/launch instructions are historical, not current authority. The complete report and code index is [FILE_MAP.md](C:/Projects/Fun/PokemonChampBot/docs/selfplay/milestones/2026-11-18-p3bu/FILE_MAP.md).
