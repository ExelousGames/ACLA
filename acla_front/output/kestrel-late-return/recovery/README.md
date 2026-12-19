# Synthetic test of a costly reverse maneuver

**A learner can accept an early cost to avoid larger later penalties in this toy setting.** On 321 held-out starts where the direct plan hit the obstacle, the learner trained on the full discounted return cleared 316. It gave up 1.11 reward in the first 0.7 s and gained 8.88 in the last 2 s on average, compared with a learner trained on the first 0.7 s. Across the full 5.1 s the mean raw return improved by 14.02. The early learner drove forward every time.

This tests whether a simple learned selector can choose a complete maneuver using the project's reward. It uses simulated transitions, handcrafted plan candidates and a separate learner. It does not assess the saved Kestrel policy, its vision encoder, its ability to generate those maneuvers or real ACC performance.

## Matched comparison

All four learners see the same current observations and candidate plans. Only the training return changes. Early reward covers steps 1–7, late reward covers 32–51 and total reward covers 1–51. The reward and penalty columns below are raw sums averaged over the 321 starts where going directly forward led to contact. The last two columns show the tradeoff on easy starts and the overall return.

| Training signal | Cleared / 321 | Early reward | Late reward | Late penalty magnitude | Total reward | Needless reverse / 479 | Discounted return, all 800 |
|---|---:|---:|---:|---:|---:|---:|---:|
| First 0.7 s | 0 | −0.68 | −8.83 | 8.83 | −19.29 | 0 | −6.730 |
| Whole 5.1 s | 316 | −1.79 | +0.05 | 1.92 | −5.27 | 33 | −2.154 |
| Whole with double weight on last 2 s | 319 | −1.79 | +0.13 | 1.87 | −5.22 | 38 | −2.160 |
| Last 2 s alone | 320 | −1.79 | +0.12 | 1.88 | −5.29 | 57 | −2.265 |

Adding late weight helped three more hard starts but led to five more unnecessary reversals on easier starts. The overall return difference between the full and double-weight variants was tiny. These results come from one split and offer no compelling reason to change the default discount. Late penalties sum the magnitudes of the negative reward components before netting against positive components.

## What the learner observed

Each start is stationary. The only features are a synthetic noisy estimate of front clearance, a synthetic noisy estimate of how far to the right the car needs to move to clear the edge, and current target speed. The first two are stand-ins for perception. No actual vision, car position coordinates, future speeds, future rewards or success flags enter the selector. True geometry determines simulator dynamics. The evaluator identifies the two groups after selecting plans. The hard group contains starts where reverse is necessary **among the six tested candidates**. Untried forward maneuvers could also work.

Independent random streams generate 1,600 training starts and 800 test starts from the same distribution. Gap is uniform from 1.15 to 5.8 m, edge clearance from 0.65 to 1.55 m and target from 30 to 55 km/h. Uniform observation errors are ±0.20 and ±0.12 m. For each of six complete plans, the learner estimates expected return by averaging the 24 nearest training observations and picks the highest estimate. Distances scale features by 0.5 m, 0.25 m and 20 km/h. The early and late controls still select and execute **all 51 steps**. A full-information oracle uses simulated outcomes only to bound performance.

The main training set measures each plan for every start. As a sensitivity check, the logged variant supplies just one uniformly random plan per training start, with six neighbors per plan to limit the change in neighborhood radius. The full-return learner then cleared **311 of 321** hard starts, with **33 of 479** unnecessary reversals. Its mean late reward was −0.10 on hard starts compared with −8.83 for the early learner. Randomized selection gives better coverage than may exist in driving logs.

## Dynamics and scoring

The six plans reverse straight for 0, 5, 9, 13, 17 or 21 slots, brake for six slots if reversing and follow a fixed right turn with countersteering. A simple point bicycle with a 2.6 m wheelbase advances every 100 ms. Reverse and forward acceleration are 2.5 and 3 m/s², capped at 3 and 10 m/s. Brake deceleration is 5 m/s². A collision stops the vehicle for the rest of the plan. This simplifying assumption increases the cost of hitting the wall. The track has no other obstacles, rear hazards or off-track boundaries. The reference speed is constant within each rollout. Longitudinal progress divided by a nominal 5,800 m lap supplies reward bookkeeping only.

Node loads the checkout's TypeScript implementations of `drivingReward`, `DrivingControlChanges`, `DrivingBlockedMotionMonitor` and `recordedForecastTimes`. The supplied IQL checkpoint contributes configuration only. The reward includes the existing impact heuristic and blockage costs. No bonus is added for clearance. Each plan ends at 5.1 s with no bootstrap. Each training objective discounts by 0.99 per 0.2 s from the origin, counting the first interval at weight one. The whole-plan variant therefore uses the finite recorded return, without IQL's learned continuation or step advantages. The first 0.7 s were chosen to end before any contact.

## Reproduce from the checkout

```powershell
node output/kestrel-late-return/recovery/recovery.cjs
node output/kestrel-late-return/recovery/recovery.cjs --logged-only
```

Pass another checkpoint path as an optional positional argument. The run used checkpoint SHA-256 `f0f82847fb139ed8571d1979e44daedaf4494376d610c4c2a92685ffa919a057`. The script writes only to this folder. The main files are [group means](summary.csv), [51-step profiles](steps.csv) and [per-start choices](decisions.csv). Files prefixed with `logged-` contain the sensitivity test. Rates in summary tables are fractions. Regret is the discounted shortfall against the best candidate for that exact start. A costly win requires a worse early reward, better late reward and higher discounted return than the direct plan. A costly win alone does not guarantee clearance.
