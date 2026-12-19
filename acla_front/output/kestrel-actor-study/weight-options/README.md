# How much should the whole plan affect a single recorded action?

The clearest candidate for keeping both signals is **Protect step sign**. The critic's step advantage decides whether a recorded action gets more or less than ordinary imitation weight. The plan advantage can adjust the strength of that decision. It cannot erase or reverse it. If the whole-plan term can be dropped from the control loss, **Bounded step only** is simpler and gave slightly lower imitation loss.

This is an offline comparison using the supplied checkpoint and prepared samples. The experiment left Kestrel's application, training settings, model file and archive unchanged. It used the existing observations without car XYZ position inputs. None of these rules changes the 51-step output, favors a particular step number, or specifies a driving maneuver.

## Monza recovery, clip 618, origin row 1211

![All 51 step advantages and seven weighting rules](weights-51.png)

[Download the 51 rows](clip-618-weights.csv) · [Original Q and V values](../clip-618-row-1211.csv) · [Means by third](example-summary.csv)

The plan starts at 60.509531 s and ends at 65.695607 s. Recorded net reward per second improved from −9.506 to −7.020 to −3.019 over the three 17-step segments. The critic's whole-plan advantage was −6.962. The critic rated steps 1–25 below their baselines and steps 26–51 above them. At step 26 the reward rate was still −9.84 per second. At 27 it improved to −3.86. A positive advantage can precede relief from a penalty.

A multiplier of 1 gives ordinary imitation strength. All weights here are positive. A small weight weakens the gradient toward the recorded controls. It never instructs the actor to do the opposite. The actual parameter update also depends on prediction error, the other samples, gradient clipping and the optimizer.

| Rule | Step 1 | Step 25 | Step 26 | Step 27 | Step 51 | Positive steps weighted below 1 |
|---|---:|---:|---:|---:|---:|---:|
| Critic step advantage | −2.681 | −0.539 | +0.146 | +0.614 | +2.588 | — |
| Current IQL | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 26 of 26 |
| 10% plan term | 0.010 | 0.157 | 0.438 | 0.884 | 17.071 | 11 of 26 |
| Step only | 0.018 | 0.445 | 1.245 | 2.513 | 48.508 | 0 of 26 |
| Bounded step only | 0.570 | 0.726 | 1.140 | 1.410 | 1.748 | 0 of 26 |
| Separate factors | 0.314 | 0.400 | 0.629 | 0.778 | 0.964 | 26 of 26 |
| Fixed plan mean | 0.298 | 0.379 | 0.596 | 0.736 | 0.913 | 26 of 26 |
| **Protect step sign** | **0.448** | **0.632** | **1.078** | **1.217** | **1.375** | **0 of 26** |

The protected rule gives mean weights of 0.516, 0.935 and 1.233. The last third gets 2.39 times the mean weight of the first third. The negative plan score still reduces the step 51 weight from 1.748 to 1.375.

## What each rule changes

The [current shader](../../../src/views/ai-driving-training/driving-iql-shaders.ts#L113) uses the smaller of two target Q estimates minus the value estimate. The whole-plan advantage P scores the full measured plan from the observation. For the step advantage S, Q sees the controls through the current step and V sees the preceding controls. These are checkpoint estimates for the recorded actions.

Let E(x) = exp(clip(1.5 x, −ln 100, ln 100)). The current multiplier is E(P + S). Before clipping, the common plan factor cancels in the ratio of any two weights within a plan. Clipping can turn distinct advantages into ties. Even without clipping the plan can put all the weights below 1 or all above 1.

The bounded rules use p = P / (|P| + 1.151489) and u = S / (|S| + 0.625644). Both scales are median absolute advantages from the 14,121 complete training plans. The 10% coefficient and 50% cap are experimental choices.

| Rule | Weight | Effect |
|---|---|---|
| Current IQL | E(P + S) | Large plan scores can force every weight to 0.01 or 100. |
| 10% plan term | E(0.1 P + S) | Reduces that risk. Small step advantages can still be overwhelmed. |
| Step only | E(S) | Drops P from the actor weight. Extreme S can still clip. |
| Bounded step only | 2^u | Drops P and compresses the weight smoothly into 0.5–2. |
| Separate factors | 2^p × 2^u | Keeps the relative step weights. P can move them all across 1. |
| Fixed plan mean | 2^p × 2^u / mean(2^u) | Sets each plan's mean weight using P. The mean uses its measured steps. |
| **Protect step sign** | **2^(u + 0.5 p abs(u))** | Lets P adjust the magnitude of the step's log weight by up to 50%. |
| Uniform imitation | 1 | Comparison with all advantage weighting removed. |

For positive u the protected exponent is u × (1 + 0.5 p). For negative u it is u × (1 − 0.5 p). Both factors stay between 0.5 and 1.5. The weight increases strictly with S for a fixed P, equals 1 at S = 0 and stays between approximately 0.354 and 2.828. A cost of this protection is that a strong plan score has less influence on the average weight of the plan. Its rank correlation with mean weight dropped from 0.907 to 0.591 across validation plans.

## Validation across recorded plans

![Flat weights and conflicts with step advantage](validation.png)

There were 1,051 complete validation plans with 53,601 steps, from 41 clips in one held-out recording. Of these plans, 486 had higher but still negative net reward per second in the last 17 steps than in the first 17. Each segment's rate uses summed rewards divided by elapsed time. Plans overlap.

Flat means the maximum minus minimum multiplier is at most 0.000001. A conflict means a positive S gets less than 1 or a negative S gets more than 1. The last column counts improving plans in which the last 17 steps received a higher average weight than the first 17, using the same tolerance.

| Rule | Flat out of 1,051 | Flat out of 486 improving | Conflicts across 53,601 steps | Later mean higher out of 486 |
|---|---:|---:|---:|---:|
| Current IQL | 530 | 279 | 30.6% | 137 |
| 10% plan term | 39 | 28 | 10.3% | 265 |
| Step only | 11 | 10 | 0% | 273 |
| Bounded step only | 0 | 0 | 0% | 235 |
| Separate factors | 0 | 0 | 26.2% | 235 |
| Fixed plan mean | 0 | 0 | 27.8% | 235 |
| **Protect step sign** | **0** | **0** | **0%** | **239** |

Of the original 279, 201 were at the lower limit and 78 at the upper limit. Preserving the step advantage leaves the critic responsible for judging each action. With the protected rule, 239 improving plans had higher late weights and 247 had lower late weights. A smaller observed penalty does not guarantee a higher advantage relative to the critic's changing baseline. These counts cannot identify which action caused a later improvement.

## Isolated training test

Each of 48 runs started with a copy of the same checkpoint's control head. Only the pedal, steering and two direction outputs for **all 51 steps** were updated. The encoder, critics, and motion outputs were fixed. There were eight rules, two samplers and three matched training orders with seeds 27, 41 and 93. Each run used three epochs of 14,910 draws from ten training sources, batches of 32, fresh Adam state, learning rate 0.0003, control gradient norm limit 1 and weight limit 5. Partial plans contributed measured controls only with the full horizon denominator. Balanced draws had equal numbers of successful and failed samples. The other sampler shuffled each training origin once per epoch.

The metric is unweighted imitation loss over all complete validation plans. It adds mean standardized Huber loss for pedal and steering to direction cross-entropy. Lower is better. Scores are means across the three orders. The last column isolates the final third of the same validation plans.

| Rule | All 51 balanced | All 51 shuffled once | Last 17 balanced |
|---|---:|---:|---:|
| Before updates | 1.13642 | 1.13642 | 1.14736 |
| Current IQL | 1.15729 | 1.15855 | 1.16393 |
| 10% plan term | 1.15138 | 1.14920 | 1.14559 |
| Step only | 1.14704 | 1.14400 | 1.14142 |
| Bounded step only | 1.12882 | 1.12565 | 1.13763 |
| Separate factors | 1.13591 | 1.13264 | 1.14508 |
| Fixed plan mean | 1.13492 | 1.13040 | 1.14660 |
| **Protect step sign** | **1.13091** | **1.12766** | **1.13990** |
| Uniform imitation | 1.12766 | 1.12254 | 1.13769 |

The protected rule lowered balanced full-plan loss by 0.02638 versus current weighting. The 95% paired bootstrap interval for the difference was −0.04630 to −0.01079, resampling the 41 clips 5,000 times after averaging orders. This describes variation within one recording. On clip 618 itself, steering mean absolute error fell from 0.1107 to 0.1008 and pedal error rose from 0.4599 to 0.4633.

Uniform imitation produced the lowest overall imitation loss. It gives every action the same weight and cannot prioritize better actions. These frozen-critic tests compare the ability to reproduce recorded controls. Establishing higher future rewards requires executing the learned plans under comparable conditions. No simulator rollouts were run.

## Evidence and reproduction

- [Weight diagnostics by split and group](weight-summary.csv) and [archive checks, model hash and scales](verification.json)
- [Training averages](training-summary.csv), [individual runs](training-runs.csv) and [paired differences](paired-deltas.csv)
- [All 51 predictions on this example](example-predictions.csv), [validation by step](validation-steps.csv) and [validation by clip](validation-clips.csv)
- [Weight computation](measure.py), [training probe](probe.py) and [plot script](plots.py)

Run from the repository root with the original prepared sample directory, checkpoint, the existing study's archive reader and feature cache in `.tmp/iql-delay-1217`, and its three balanced sample orders. The scripts use Node, the local TypeScript dependencies, NumPy, Pandas, SciPy, CPU PyTorch and Matplotlib.

```powershell
python -B output/kestrel-actor-study/weight-options/probe.py
python -B output/kestrel-actor-study/weight-options/plots.py
```

The feature cache came from an earlier checkpoint. The measurement script checks the archive generation, all non-image observations, recorded targets and rewards, and 92 native camera frames including the example. Maximum sampled projection error was zero. Recomputed hidden states across all origins differed by at most 0.00000152 from the cache. Both critic advantages and the starting control head come from the supplied IQL checkpoint with SHA-256 `289109bde74d1208c41320be75813439bc05c8d3a17dc4930c0eb48f7bf4063a`.
