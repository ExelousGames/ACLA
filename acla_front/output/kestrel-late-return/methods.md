# Reproducing the delayed-return study

## Data and checks

This study used Kestrel v0.4.4.0 IQL and the current prepared archive identified in [verified.json](verified.json). The checkpoint, input archive and application files were read only. The 714 clips were already split by media and telemetry source into 612 training clips from ten recordings and 102 validation clips from one other recording. Only complete plans were eligible for the recorded comparison. Every evaluation includes all 51 future controls. No model used the car’s XYZ position coordinates. The speed preview uses normalized lap progress and a static reference speed curve.

The workspace already held camera projections, hidden states and telemetry extracts for this checkpoint under `.tmp/iql-delay-1217`. The experiment checked the checkpoint SHA-256, archive generation and source separation, recomputed the recorded rewards and control values from original telemetry, and re-encoded all 13,923 pedal-test states from current features and cached camera projections. The maximum hidden-state difference was 0.00000114. The reward, pedal and steering differences over 773,772 complete-plan intervals were zero. The original historical map and reference versions are unconfirmed. The exact local versions and split are shared across comparisons.

## What the existing trainer learns

- [Recorded target construction](../../src/views/ai-driving-training/driving-prepare-recorded-training.ts#L122) discounts each measured reward by 0.99 raised to elapsed seconds divided by 0.2, then sums to the end of the plan. Nominal outputs 0 through 5 s carry a 100 ms recording lead, giving [target times](../../src/views/ai-driving-training/driving-model-config.ts#L114) of 0.1 through 5.1 s. The start of the final nominal interval has weight 0.778. The working target also includes discounted endpoint value when the plan has a valid continuation.
- [The critic](../../src/views/ai-driving-training/driving-iql-shaders.ts#L55) has one whole-plan estimate and 51 step estimates. Whole-plan Q receives every candidate control. Each step Q sees the controls through that step, while the corresponding V sees earlier controls. [The loss](../../src/views/ai-driving-training/driving-iql-shaders.ts#L87) uses one-step backups for the individual steps and a complete discounted backup for the plan. Control imitation receives a multiplier equal to exp(1.5 × (plan advantage + step advantage)), bounded to [0.01, 100]. Each advantage subtracts V from the smaller target Q. The motion loss has no such multiplier.
- Replaying that multiplier on complete training examples put 24.0% of step weights at either limit. All steps hit one limit together on 1,132 of 14,121 plans. The corresponding counts on the held-out drive were 76.9% and 530 of 1,051. Validation weights are diagnostic, never used to update the checkpoint. Saturation can suppress distinctions between actions. These data cannot identify the cause of a poor choice by themselves.
- [The reward](../../src/views/ai-driving-training/driving-observation.ts#L275) combines progress, speed tracking, track status, impacts, blockage and control changes. A smaller penalty naturally wins when both totals are negative. Rewarding the slope alone could favor a bad start followed by ordinary recovery. All options were judged by the unmodified total.

## Two kinds of evidence

[Recorded evaluation](recorded/README.md) compares measured sequences from different times in a clip. It uses the trainer’s alignment through each command timestamp. The competing scorers rank finite 51-interval outcomes, so the saved critic’s continuation value can disadvantage it on this test. The checkpoint’s entire training history is unknown. The recordings cannot reveal the outcome of changing a command at a specific start.

The matched simulation instead runs every candidate from an identical state. The longitudinal model uses the local static speed reference and a point mass on the track. All starts have confirmed on-track progress, forward gear, positive forward velocity and at least 10 km/h. Each run holds the current control for a common unscored 100 ms, then applies 51 commands for 100 ms each. Each interval is scored **after** applying its command. This makes the last command observable. There is no terminal value or added reward. The real TypeScript reward, pedal-change and blockage code runs inside Node. Dynamics interpolate between training medians of −13.27 m/s² under heavy braking, −1.98 while coasting, and +3.79 at high throttle. There is no tire model, cornering, collision physics, gear change or new camera frame. The same static profile supplies reward targets and previews. This is a favorable setting for preview-based approaches.

## Simulated alternatives

The test has 10,278 training starts from seven recordings and 3,645 validation starts from 87 clips on the separate Monza drive. No recording or telemetry source crosses that split. Validation contains many starts below target speed. Full throttle wins in 86.4% of the 27-plan comparisons. The 48 difficult starts were defined using simulator outcomes, before comparing learners. At each of these starts every plan tied for best through step 10 loses to some other plan over all 51. These are correlated starts from six clips. They answer a narrow question about giving up an early advantage.

| Result key | How the plan was produced |
|---|---|
| IQL_Q | Use the lower of the supplied target critics to rank 27 complete proposals. These artificial plans may be far outside the saved critic’s training data. |
| IQL_pedal | Execute the saved actor’s 51 signed pedal values. The proxy holds steering and direction fixed for everyone. |
| Near_then_full | Predict the best of three first-second commands from ten rewards. Choose its remaining 41 commands with the same full-return scorer as Full. |
| Full | Predict all 27 discounted returns after subtracting the mean for that start. Execute the entire winning sequence. |
| No_discount, Late2x, Late_only | Train with equal interval weights, double the last 20 discounted rewards, or use only those final 20. Evaluate each by the same original discounted return. |
| Raw_return | Predict uncentered 51-step returns. |
| Full_no_preview, Full_hidden | Use only current speed, target, gap and pedals, or only the checkpoint’s frozen hidden representation. |
| Shuffle | Randomly permute the 27 labels within each training start to break the link between plan and reward. |
| Constant_1 | Always use full throttle, a strong control on this validation drive. |
| Oracle, Oracle_near | Use the best measured library plan, or the best among all early winners. Neither is a learned policy. |
| Direct_full, Direct_near | A neural network outputs 51 continuous commands together. The targets are commands from the best training library plan or from the early winner with the best possible continuation. |

The library contains all combinations of +1.00, +0.35 and −0.45 pedal held for intervals 1–10, 11–30 and 31–51. Plan scores come from Extra Trees with 88 trees, minimum leaf size 3 and 80% feature sampling. Features include current speed, target, gap, pedals and static target speeds along the track extrapolated at constant current speed. No realized future state enters the learner. A plan ID specifies a fixed 51-command template. The direct networks have two 96-unit SiLU layers and 51 tanh outputs, fitted for 34 epochs by mean squared command error over all 51 steps. They can interpolate between templates, so they can exceed the best of the finite library.

Means are per start over seeds 151, 240 and 792 unless specified. The 95% intervals in [sensitivity.csv](sensitivity.csv) are from 10,000 paired resamples of clips, averaging seeds first. They capture variation within this drive. Changing all acceleration magnitudes by 20% in either direction preserves the nominal subsets and fitted plans. [simulated.csv](simulated.csv) also holds out each of the seven training sources in turn using seed 151 and 56 trees. These seven sources contributed to pooled simulator calibration. Six had difficult starts. Full improved over Near_then_full on all six.

## Replanning and model-based training

The separate [rolling test](rolling.py) uses seed 151 and updates predictions every 100 ms. The newly issued plan still contains 51 controls. The simulator executes one command, updates current information, then requests another 51. Only realized rewards count, once per tick. Results cover 51 and 100 realized intervals. Full open-loop execution is assessed separately. These trials cannot rerun the original vision policy without fresh camera observations.

[Model-based training](dynamics.py) uses the same preview, point-mass calibration and 51-output network shape. A differentiable approximation integrates speed and distance through all 51 commands, interpolates the reference curve and minimizes a smoothed speed error plus a pedal-change cost minus progress. It omits several reward terms during learning. Reporting always uses the original TypeScript reward. The early-emphasis variant discounts by 0.93 per step. The full variant uses the supplied 0.99 per 0.2 s. A third variant doubles the last 20 weights. All variants use 36 epochs, 256 observations per batch and three seeds. The simulator supplies a strong prior here. It does not describe the full game.

[The obstacle experiment](recovery/README.md) is an independent synthetic exercise. It has noisy simulated observations, six reverse and forward templates, and a simplified collision model. Its terrain, perception and dynamics are separate from the recorded Monza drive.

## Run locally

Use PowerShell in the checkout with Node, the checkout’s TypeScript dependency, Python, NumPy, pandas, scikit-learn, CPU PyTorch and matplotlib. The scripts expect the user’s original training folder, existing workspace extracts, local map cache and reference. The existing extracts include prepared.npz, audit.npz, seq-roll.npz, bench-data.npz and choice-profiles.npz. The rolling runs also use bench-replan.py and bench-replan.cjs there. The training archive is opened read-only. Generated results remain separate from application code and the supplied model.

```powershell
Set-Location output/kestrel-late-return
python -B verify.py
python -B recorded/recorded.py
python -B recorded/recorded.py --cv
node recovery/recovery.cjs
node recovery/recovery.cjs --logged-only
python -B experiment.py
python -B fit.py
python -B sensitivity.py
python -B rolling.py
python -B dynamics.py
python -B figures.py
```

[Verified inputs](verified.json) · [Simulated results by seed](simulated.csv) · [All steps](simulated-steps.csv) · [Control and reward traces](difficult-starts.csv) · [Physics tests](sensitivity.csv) · [Rolling results](rolling.csv) · [Model-based results](dynamics.csv)
