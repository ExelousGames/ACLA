# What was trained and how it was tested

[Findings](README.md) · [Archive and checkpoint verification](checks/README.md) · [Obstacle experiment](recovery/README.md)

## Data and separation

The source files are the supplied v0.4.4.0 IQL checkpoint and prepared sample generation `9dda858f-0bf0-43d3-bb40-f5b7068594c7`. The [verification output](checks/checks.json) records the artifact and code hashes. I reused workspace extracts after comparing the source telemetry, rewards, computed inputs and encoder with the current archive and checkpoint. The verification sampled 96 native camera frames. Neither the full camera collection nor every byte of the archive was reread. No model used car XYZ coordinates. Lap phase is an existing cyclic feature. Only the simulator uses integrated forward movement to compute progress. The speed preview uses static track data indexed by phase and current speed.

Two questions use different populations.

* **What did the driver actually do?** The complete recorded windows number 14,121 train and 1,051 validation. The [recorded target builder](../../src/views/ai-driving-training/driving-prepare-recorded-training.ts#L122) integrates through the measured control timestamp. The [IQL loss](../../src/views/ai-driving-training/driving-iql-shaders.ts#L87) uses a discounted whole-plan backup and prefix-based step backups, optionally with continuation value. For the actor it multiplies measured-control errors by exp(1.5 × (plan advantage + step advantage)), bounded to 0.01–100. The [inference path](../../src/views/ai-driving-training/driving-policy.ts#L350) emits all 51 controls. Recording weights describe a frozen checkpoint. These diagnostics cannot assign the recorded reward to a different action.
* **What would a generated pedal plan cause?** Each simulation needs an initial observation only. I selected forward-moving, forward-gear, on-track Monza starts at or above 10 km/h from the prepared training origins and scheduled validation views. I held out the first two of seven eligible training recordings in sorted source-hash order, in addition to the original validation drive. The remaining five recordings supplied 5,371 fitting starts and all acceleration calibration data. Evaluation included 4,907 starts in 129 clips from the extra recordings and 3,645 starts in 87 clips from the validation drive. No media or telemetry sources crossed these groups. Extra recordings were in the original training partition. Treat every comparison involving the saved encoder as potentially exposed to its historical training data. The separately initialized speed actors use no checkpoint weights.

## Training conditions

The speed experiments used three seeds, 71, 139 and 311. Each matched pair shared initialization, random order, number of updates and inputs. All 51 output positions participate in training. No action templates, trajectory search, success classifier, control override or manual maneuver target participate in inference. All outputs are continuous signed pedals with tanh. The nominal 51 command times run from 0 to 5 s, with a [forecast lead](../../src/views/ai-driving-training/driving-model-config.ts#L114) of 100 ms. Every issued sequence is tested as a whole.

| Method in the result files | How the actor learned |
|---|---|
| saved | The archived 128-dimensional hidden state and the checkpoint's original 51 pedal rows, verified against the encoder. |
| copy, weighted | Fine-tune only those rows on all 51 logged commands from 5,128 eligible complete windows. Use ordinary squared error or weight the entire window by exp(4 × (within-drive discounted-return percentile − 0.5)), normalized to average one. Both use 400 batches of 192 and AdamW at 0.001. This is an offline reweighting experiment, distinct from a full IQL rerun. |
| head_early, head_full | Start from the same saved rows and freeze the encoder. Optimize the outcome produced by the 51 generated commands, with no new actor inputs. The initial learning rate is 0.002. |
| residual_early, residual_full | Keep the checkpoint's original pedal logits. Add 51 learned corrections before tanh. A network with two 64-unit SiLU layers sees the frozen hidden state, current speed, last pedal and target-speed gaps at 21 points. These are sampled at the distance the current speed would cover every 250 ms through 5 s. This preview is additional information, also available to the matched early control. The final layer starts at zero. |
| early, moderate, full, double, equal | Separate 23→64→64→51 SiLU actors using speed, last pedal and the same static preview. No camera or hidden state. The only change is the weighting of the 51 consequences. |
| blind, init | Replace every preview gap with the current gap, or evaluate the untrained preview actor as a diagnostic. |
| joint_early, joint_full | Same preview networks. For the final 300 of 1,200 updates, average the fixed-plan loss with loss over 51 executed commands from successively regenerated plans. Gradients propagate through the resulting changes of speed, progress and subsequent decisions. |
| shuffled_residual | Randomly reassign the full correction actor's output plans among starts of the same recording. Tests whether its decisions depend on the right observation. No network is trained on the reassigned test plans. |

For zero-based step index *t*, strong early emphasis uses 0.80 raised to *t*, moderate emphasis uses 0.93 raised to *t*, the checkpoint uses 0.99 raised to *t*/2, equal weighting uses 1 and double weighting doubles the checkpoint weight at steps 32–51. Weights are normalized to mean one during fitting. The strong early control is deliberately extreme. It gives the final reward only 0.0014% of its initial weight. The moderate control gives it 2.66%, versus 77.78% for Kestrel. Neither control describes today's IQL configuration. The obstacle experiment compares moderate emphasis with the checkpoint and doubled late weights.

For generated pedals, optimization used 1,200 batches of 192 training starts sampled with replacement, AdamW, gradient norm limit 3, initial learning rate 0.003 unless specified, halved at updates 701, 901 and 1111. A differentiable proxy integrates the commands through longitudinal speed and forward travel. The loss sums smoothed target-speed error and 0.006 times squared pedal changes, less distance reward. The absolute error is smoothed as the square root of squared speed error plus 0.25. This approximation omits the constant on-track credit while moving and simplifies the stopped and pedal-reversal terms. Backpropagation lets later consequences change earlier commands. No loss rewards a rising slope, which could encourage the actor to start worse.

## Independent scoring

[The scorer](score.cjs) reads each start's lap phase and reference from the prepared archive and local map, and checks the profile against the observation. The vehicle has one common unscored 100 ms lead under existing controls. The following 51 intervals apply the actor's commands for 100 ms each. The simulation linearly interpolates between the medians for heavy braking, coasting and high throttle, −13.42, −1.97 and +3.40 m/s². The medians use consecutive training observations at consistent pedal settings, on track, above 40 km/h at the second observation, moving forward with limited steering. Speed has a floor at zero. Travel uses trapezoidal integration. The steering command and forward gear stay fixed. No cornering limit, gear dynamics, off-track excursion, collision risk, camera change or tire grip is simulated. The fixed speed reference also supplies the scoring target, favoring actors given that preview.

The original TypeScript [drivingReward](../../src/views/ai-driving-training/driving-observation.ts#L280), control-change monitor and blockage monitor score every resulting transition. Evaluation uses 0.99 per 0.2 s from the first scored transition, with no value after step 51. Penalty is the absolute sum of negative components. Positive components minus penalty reproduce net reward. Early and late windows use raw sums over steps 1–10 and 42–51 to keep elapsed time equal. The complete discounted total includes all intervening rewards. These measures require no monotonic change at every step.

Under rolling evaluation a fresh 51-command plan is produced every 100 ms from simulated feedback, and 51 actual transitions are scored once each. This controlled cadence approximates replanning. Live inference can refresh at other times. Every rolling actor also undergoes fixed 51-step evaluation. Only observation features that can be updated without generating new camera images are used in these rolling tests. The independently implemented feedback simulation agrees with the TypeScript evaluator within 0.0001 km/h for speed and 0.01 km/h for reference targets at every tested step.

For the [continuation diagnostic](continuations.csv), I exchanged the two trained actors' continuations only after evaluating their intact plans. Each pair uses identical first ten commands and identical first ten rewards. Both remaining sequences were generated at the original observation. The exchange isolates the contribution of later commands. It can introduce a command discontinuity or give the continuation an unfamiliar starting speed.

## Reading the results

[Mean results](summary.csv) and [individual runs](runs.csv) use an equal weight per start. Scale is acceleration as a percentage of training calibration. [Paired differences](contrasts.csv) subtract the named control from the actor. Intervals resample full clips within each drive 3,000 times after averaging paired seed differences. The recording mix is fixed by the clips sampled in each drive. Overlapping starts are correlated. These intervals describe these drives and exclude uncertainty from finding new drives, choosing the simulator or selecting a method. They are exploratory, with no multiple-comparison adjustment.

A delayed win requires a loss greater than 0.01 in the first ten rewards, a gain greater than 0.01 in the final ten, and a gain greater than 0.01 in the full discounted return. A rising case also requires positive first-ten and complete rewards and a higher last-ten sum than first-ten sum. An easing case instead requires both windows and total to be negative, with a better last-ten sum than first-ten sum, and a smaller late penalty than both its own early penalty and the control's late penalty. The [filtered cases](delayed-wins.csv) contain the two stricter patterns for three fixed-plan comparisons. The [illustrative sequences](examples.csv) use median total gain among starts meeting the relevant test in all three seeds, selected after evaluation. Unfiltered aggregate results should take priority.

## Reproduction

Run in this checkout on the same local files. Dependencies are Node and the project's TypeScript installation, Python with CPU PyTorch, NumPy, pandas, Matplotlib and Numba. Inputs include `scripts/kestrel_forward.py`, cached ACLA maps, `.tmp/kestrel-0441-reference.json` and the earlier `.tmp/iql-delay-1217` extracts `prepared.npz`, `seq-roll.npz`, `components.ndjson`, `choice-profiles.npz` and `audit.npz`. The checks and scorer validate source provenance and measurements. This is a local experiment with dependencies on that cache. It does not provide a standalone raw video extractor.

```powershell
Set-Location output/kestrel-actor-study
python -B checks/verify.py
python -B train.py
python -B evaluate.py
python -B evaluate.py sensitivity
python -B discount.py
python -B kestrel.py
python -B continuation.py
python -B analyze.py
python -B recovery/train.py
python -B recovery/evaluate.py
python -B recovery/ablate.py
python -B verify_results.py
python -B figures.py
```

The speed experiments leave about 1.1 GB of [local weights and trajectory arrays](../../.tmp/kestrel-actor-study) for checking individual starts. In each trace array the dimensions are start, step and field. Fields in order are pedal, net reward, penalty, speed and target speed. The `ids` array indexes the observations in `study.py`. The recovery actors are saved only in the study folder as experimental NumPy files. The application does not load these files. The supplied checkpoint, original prepared files, training settings and source code remain unchanged.
