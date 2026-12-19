# v2.3 adaptive collision reward design

## Existing evidence

The selected v2.2 checkpoint already uses terminal raw penalties of `-12` for a red collision and `-14` for target contact. In its saved 16-episode L7 screen, 6 episodes captured, 2 ended in red collision, 7 in target contact and 1 timed out. Existing penalty is therefore material; v2.3 adds only a bounded increment and does not claim a formal safety guarantee.

The frozen episode trajectories show progress reward and terminal outcomes, but the small screen is diagnostic evidence, not a causal proof that reward caused the collisions. The adaptive term is a paired ablation to test that hypothesis.

## Definition

For each PPO rollout, lambda is constant. At the first terminal outcome in `{red_collision, target_contact}` in an episode:

`reward_v23 = reward_original - lambda_collision`

No extra cost is charged on non-collision transitions or repeated terminal flags. Lambda is updated only from completed online training L7 episodes, never from development or holdout results:

`lambda_next = clip(lambda + 0.20 * (collision_rate_L7_recent - 0.05), 0, 1.50)`

The recent window is the latest 64 completed L7 episodes; updates require at least 32 in the window and 8 new completed L7 episodes since the previous update. The new value is applied at the next rollout boundary.

The starting value is `0.25`, about 1.8% of the existing `-14` target-contact penalty. The maximum addition is `1.50`, about 10.7% of that penalty. These values keep the new term small relative to the original terminal costs. The original reward is unchanged in group A and is exactly recovered by the wrapper when lambda is zero.

## Fairness and limits

Both groups start from the same PPO, optimizer, VecNormalize and RNG checkpoint, use the same four worker roles and development seed schedule, and retain `norm_reward=true`. The per-branch VecNormalize return statistics evolve with the branch reward distribution and are logged. Thus A/B have a matched normalization procedure and starting state, not forcibly identical post-treatment return RMS.

This scalar terminal reward experiment can still encourage parking or timeouts. Selection therefore uses capture, red collision/target contact, timeout, stop fraction, mean speed, target-loss and capture-hold metrics together. No model is called improved from collision rate alone.

## Not included

No cost critic, shield, action filter, hand-written tracking/avoidance policy, actor privileged state, blue-car PPO, hardware parameter change, or capture-rule change is added.

