# Can Kestrel learn a plan that pays off later?

**Keep the 51-step actor and the current reward for now.** The existing IQL trainer already gives a reward five seconds away about 78% of its immediate weight. The strongest next experiment is to train a second score for the measured return over the entire plan, using multiple attempts from the same start. Train and evaluate with the same replanning schedule the driver uses. The tests found a real tradeoff between completing a proposed plan and replacing it every 100 ms.

No application, training setting, prepared recording or checkpoint was changed. The fitted scorers and networks were isolated experiments. No car XYZ position coordinates were used as model inputs.

![Recorded ranking and reward gain across the full simulated plan](comparison.png)

## What the recordings establish

I checked 773,772 recorded reward intervals against the supplied archive and the current reward implementation. All matched. The original split had 14,121 complete training windows from ten recordings and 1,051 complete validation windows from one Monza recording. Every complete validation return was negative. A better result here means a smaller overall penalty.

For 5,709 pairs of overlapping windows in 35 clips, the window ahead after 10 intervals fell behind by interval 51. The saved IQL critic picked the better final outcome **47.5%** of the time. A separate model predicting the measured full return from current information, a static speed preview and all 51 proposed controls scored **59.0%**. The selected recorded outcomes improved by 0.586 reward units on average. These are equal-clip averages. The paired 95% bootstrap range for the accuracy gain was +0.4 to +23.0 percentage points within this recording. Weighting every pair equally reduced the gain to 2.2 points.

There are three important limits.

- The recorded windows began at different times. They provide evidence of ranking ability only. The saved critic can also include value after step 51, whereas the test scores the finite plan.
- Holding the tenth command for the remainder of the scorer’s input already gave 58.1%. The added value of seeing the full sequence in this recorded test is uncertain. The new scorer also had an explicit reference-speed preview.
- In grouped tests on other recordings, the best new scorer identified the smaller delayed penalty in 60.3% of difficult cases. For rising positive rewards it reached only 51.4%, falling to 49.3% with each recording weighted equally. Reliable prediction of rising positive rewards from the logs alone remains unproven.

[All recorded comparisons and definitions](recorded/README.md) · [Per-clip results](recorded/by-clip.csv)

## What happened when different choices started at the same state

I simulated 27 complete pedal sequences per start, using 10,278 training starts and 3,645 validation starts from different recordings. Every plan chose a pedal level for steps 1–10, 11–30 and 31–51. The comparison policy chose the first second for its early reward and then used the same full-plan scorer for the remaining 41 commands. Both policies received a static speed-reference preview. The simulator used the project’s reward with simplified longitudinal motion, constant steering and forward gear. No ACC driving occurred.

At **48 starts in six clips**, giving up some early reward was necessary to get the best available 51-step result. Compared with the early choice, the full-return selector was 0.238 behind by step 10, pulled ahead at step 29 and finished 0.492 ahead. It won 39 starts and tied nine after averaging the three training runs. The gain fell to **0.006** over all 3,645 starts. Full throttle was already the best of the 27 templates at 86.4% of starts.

| Training or scoring option | First 10 on difficult starts | Last 20 on difficult starts | All 51 on difficult starts | All 51 on all starts |
|---|---:|---:|---:|---:|
| Early choice with learned continuation | −1.142 | +0.415 | −0.762 | −14.415 |
| Full return relative to other plans at that start | −1.379 | +0.817 | −0.270 | −14.409 |
| Full return without centering | −1.320 | +0.684 | −0.317 | −14.441 |
| Equal weights during training | −1.422 | +0.996 | −0.252 | −14.407 |
| Double the last 20 during training | −1.417 | +1.088 | −0.260 | −14.409 |
| Only the last 20 during training | −1.710 | +1.199 | −1.344 | −14.538 |
| Full return without the speed preview | −1.230 | −1.576 | −3.612 | −15.835 |
| Full return with only the saved hidden state | −1.493 | −1.119 | −4.203 | −16.198 |
| Shuffle the training outcomes among plans | −1.583 | −2.176 | −5.318 | −22.523 |

These are mean discounted contributions from the plan origin. The total includes the middle 21 intervals. All methods are evaluated with the original discount. Giving only the last 20 steps credit made those steps look good but reduced the complete return. Eliminating the discount made a small gain in this simulator. The preview, matched examples and execution schedule mattered much more. The preview is based on the same reference the reward measures, which favors this approach in a simple simulation.

The original checkpoint’s lower target Q ranked the same artificial templates at −3.644 on the 48 difficult starts and −22.859 across all starts. Applying only the original actor’s pedal predictions gave −4.361 and −18.097. These are diagnostic comparisons. The checkpoint did not get the simulated training alternatives or the explicit future speed profile, and the artificial templates may be unfamiliar to it. The pedal simulator cannot measure the quality of its steering or gear choices.

**Sensitivity.** For the same 48 starts, changing acceleration to 80% or 120% of calibration left gains of +0.300 and +0.584 for the full-return selector. The nominal paired clip bootstrap interval was +0.324 to +0.788, from just six clips. Separately, all six additional training-source holdouts with delayed tradeoffs favored the full-return selector. Those sources contributed to pooled simulator calibration.

## Two examples of the learned choices

![Pedal commands and cumulative returns in two simulated starts](example-plans.png)

- At clip 663, row 11,765, the full-plan selector braked sooner. It was behind after ten commands, −0.190 versus +0.415, but earned +1.411 versus +0.625 over the last 20. The complete return rose from +2.088 to +2.547.
- At clip 680, row 15,795, only the **first ten commands** differed. The selector used 35% throttle instead of 100%. The later 41 commands were identical. Its first ten earned −3.615 versus −3.254. Its last 20 earned +0.415 versus −1.321. It finished with a smaller total penalty, −4.804 versus −5.121.

These illustrative cases were chosen after evaluation. The [full traces for every difficult start](difficult-starts.csv) include all 51 commands and rewards, with all three seeds.

## Can a network generate the plan itself?

Yes, in the limited pedal simulation. I trained a neural network to output all 51 continuous commands from the observation and static preview, imitating the highest-return training plan. It used no candidate search during evaluation. Compared with an identical network trained to imitate the best continuation after an early-optimal choice, the mean total on the 48 starts rose from −0.244 to +0.057. Most of this improvement came in the middle of the plan. The last 20 alone were slightly worse. Across all starts the gain was +0.004, with a clip bootstrap range of −0.011 to +0.019.

A second network learned through a differentiable approximation of the vehicle dynamics. On fixed plans, Kestrel’s discount beat strong early emphasis by +0.013 over all starts, with higher returns in all three training runs. Its last 20 steps improved by +0.016. Both conditions optimized all 51 commands. The actual evaluation always used the original TypeScript reward.

![Positive and negative cases, generated plans and synthetic obstacle recovery](payoff.png)

In a [separate synthetic reverse test](recovery/README.md), a learner trained on the complete return cleared 316 of 321 obstacles that the forward template hit. Training on only the first seven rewards cleared none. Late penalty magnitude fell from 8.83 to 1.92. The full learner also reversed unnecessarily at 33 of 479 easy starts. Doubling late reward cleared three more obstacles and added five needless reversals. The test uses simulated perception, six handcrafted templates and a collision that stalls the vehicle. It does not show that Kestrel can perform a live recovery.

## Why I would hold off on a change

![The full-plan advantage changes sign when the simulated driver replans](replanning.png)

When the simulator issued a fresh 51-step plan every 100 ms, the full-return selector fell 0.156 behind the early-choice policy after 51 executed steps. The network that imitated the best complete plan fell 0.145 behind its early counterpart. Both were one-seed checks. In the model-based experiment, the three-seed average also reversed, with a loss of 0.027 after 51 executed steps and 0.053 after 100. These numbers compare each training method with its own early-emphasis control.

A plan scored assuming completion can depend on a later action that the next replan replaces. The tests show the effect of changing execution frequency. They do not isolate every reason for the gap. Before changing Kestrel, I would compare same-start maneuvers in the driving simulator, using the actual replan cadence during training and evaluation. Keep the complete 51-step prediction, measure each realized reward once and check how often the revised plan still performs the needed follow-up. Require improvement on independent drives, including positive rewards, recovery, steering and shifts.

[Methods and reproduction instructions](methods.md) · [Scores by seed and source](simulated.csv) · [51-step averages](simulated-steps.csv) · [Sensitivity tests](sensitivity.csv) · [Rolling decisions](rolling.csv) · [Neural dynamics tests](dynamics.csv)
