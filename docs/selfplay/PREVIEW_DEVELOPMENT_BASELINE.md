# Team preview in 96 matched development games

This review asks whether a change in team selection could explain some of the historical warm-only versus post-PPO differences. If the current Protect work reaches a no-go, team preview is a candidate for a separate development experiment. The measurements below describe P3BT's provisional checkpoints against the original heuristic. They do not measure the advantage of a different lead or roster.

## Where the policies diverged

For each of the three ancestries, I matched the 32 development contexts by ID, team pair, learner side, family pair and battle mode. Both policies received the same learner observation at preview. I decoded each sampled action to its ordered bring-four and compared the terminal learner reward. A change in the four chosen Pokémon takes precedence over a change in leads. [Historical result](../../tmp/selfplay-competence-runs/ecad41a969954b18950750e34cb4fd4f/run-manifest.json)

- **43 games changed the four Pokémon brought.** The post-PPO endpoint improved 10 outcomes, worsened 8 and tied 25.
- **3 kept the four and changed the lead pair.** One improved and two tied.
- **50 kept exactly the same ordered four.** Seven improved, six worsened and 37 tied.

Thus **19 of the 32 changed outcomes** began with a different preview choice. The endpoints also used different policies during battle. An experiment that fixes the battle policy is needed to attribute any score difference to preview.

## How much the distributions changed

The P3BV diagnostic already exported both endpoints' probabilities on identical actor observations. I took the archived parent-policy trajectories for all 96 contexts. For each preview, I summed the probabilities of all orders with the same unordered roster. All 15 legal rosters had support. Averaged over contexts, the most likely roster received **28.31% probability after fitting** and **33.28% after PPO**. Mean total variation distance between the two roster distributions was **0.360**. This is half the sum of the absolute probability changes across the 15 rosters. [Fixed-state exports and hash bindings](../../tmp/selfplay-p3bv-diagnosis-01/run-manifest.json)

On the full 360 ordered choices, the modal action probability averaged 3.52% and 4.24% at the two endpoints. As a comparison, on the 427 parent-trajectory move decisions with more than one legal option, the most likely joint action averaged 65.67% and 68.30%. The number of legal choices and the meaning of a choice differ between phases. Neither concentration nor a change of mode establishes stronger play.

## An experiment that can resolve attribution

Use training families for diagnosis and fresh context IDs on development families for evaluation. Cross the two frozen preview policies with the two frozen battle policies. Match constructors, opponent policy and side, and give preview and battle separate deterministic random streams. Report the preview effect at each fixed battle policy, the battle effect at each fixed preview policy, and uncertainty across ancestry and both team families. A useful control replays identical ordered leads and reserves with both sides' preview fixed. Measure the score effect of changes in the bring-four separately from order where the design supports it. Estimate the end-to-end cost before launching.

The 43 changed rosters establish that the intervention changes decisions often enough to test. The historical 10 improved and 8 worsened outcomes among them leave the strategic direction open.

## Reproducing the counts

Use the `warm-only-development` and `candidate/development-evaluation` directories for each of the three P3BT seeds. Filter each `outcomes.json` to `heuristic`, pair matching contexts, and read `heuristic/game-{index}.json.gz`. Check the file hashes against the result manifest and confirm the learner reward against its outcome row. The first learner decision contains the preview actor, the legal orders and the sampled index. For probabilities, read the three `*-actors.json.gz` exports bound by the P3BV diagnosis manifest. Select records with `source_policy == "parent"` and resolve their actor keys to the saved legal log probabilities. The review ran zero battles or optimizer updates and used only development games.
