# Can a scorer recognize a delayed payoff in recorded Kestrel plans?

**The direct return predictor identified the smaller full-plan penalty in 59.0% of difficult comparisons.** The saved IQL critic did so in 47.5%. Every complete window in the held-out Monza recording had a negative discounted return. The check for rising positive rewards therefore uses separate cross-validation on the training recordings and produced weaker evidence.

## Recorded validation

The original split yielded 14,121 complete training plans from ten recordings and 1,051 complete validation plans from one other recording. Each comparison considers two windows in the same clip, with distinct start times no more than one plan apart. A reversal means the better plan after 51 measured intervals was behind after 10. There were 5,709 such comparisons across 35 clips. These windows overlap heavily. Metrics average within each clip and give each clip equal weight. A tied prediction receives half credit. The missed return is the gap between the better outcome and the selected outcome. Smaller values are better.

| Scorer | Correct across 21,667 pairs in 40 clips | Correct on reversals | Missed return on reversals |
|---|---:|---:|---:|
| Saved IQL | 60.2% | 47.5% | 1.481 |
| State only | 64.3% | 47.4% | 1.657 |
| First 10 controls held from step 10 onward | 61.3% | 58.1% | 0.930 |
| Direct 51-control return | 66.7% | 59.0% | 0.895 |
| Three 17-step blocks | 67.7% | 54.9% | 1.065 |
| Double weight on the last block | 67.2% | 56.4% | 1.014 |

The direct scorer selected windows averaging −7.937 after 10 intervals versus −7.847 for saved IQL. At 51 the figures were −37.563 and −38.149, respectively. The gain was 0.586, with a 95% paired clip bootstrap interval of 0.047 to 1.408. The ranking difference was 11.50 percentage points, with an interval from 0.38 to 23.04. The advantage over the shorter control input was 0.96 points with an interval from −7.59 to 9.56. Giving all pairs equal weight instead of all clips reduced the direct scorer’s ranking advantage over saved IQL to 2.22 points. Uncertainty is within one recording and excludes variation across independent drives.

## Rising rewards and easing penalties

Five grouped folds held out each of the ten training recordings once. Every new scorer was refit on the other folds, excluding all validation data. The saved model may have trained on these recordings, so its scores in the cross-validation files only provide context.

Both slices require a reversal and a winner whose last ten intervals have a higher reward per second than its own first ten and than the alternative's last ten. Rates use raw reward divided by measured time. Winning still depends on the discounted sum of all 51 intervals. A rising reward also requires positive full returns for both options and a positive starting rate for the winner. An easing penalty requires both totals to be negative and the winner's ending rate to remain negative. These are comparisons of periods, with no requirement for every single step to improve.

| Scorer | Rising rewards, 31,514 pairs in 156 clips from 6 drives | Easing penalties, 19,538 pairs in 127 clips from 10 drives |
|---|---:|---:|
| State only | 39.6% | 54.0% |
| First 10 controls | 45.6% | 55.7% |
| Direct 51-control return | 46.6% | 59.0% |
| Three blocks | 49.1% | 58.1% |
| Double weight on the last block | 51.4% | 60.3% |

The rising-reward result drops to 49.3% for the last-block emphasis when each recording has equal weight. Easing penalties appear more learnable. None of the comparisons establish the effect of switching controls at an identical starting state. They compare logged outcomes at distinct moments. A scorer can benefit from recognizing a state where improvement is likely. It may still choose poorly among alternative actions at that state.

## Model and reproducibility

The target uses the existing recorded alignment, with each reward measured through the corresponding control timestamp. Discounting is 0.99 per 200 ms of actual elapsed time. These finite returns omit the continuation value that saved IQL may predict beyond the 51st interval. Saved scores are the lower of the two target whole-plan Q outputs. Recomputing them from the supplied checkpoint and cached hidden states agreed with the audit to within 0.000114.

The diagnostic Extra Trees regressors share current telemetry, cyclic lap phase, current speed targets and a static speed-reference preview extrapolated at the starting speed. Plan models add candidate pedal, steering and direction at all 51 steps plus summary statistics. The short-input control repeats command 10 through the end and predicts the same full return. The block model learns three discounted subtotals jointly. Doubling the final block changes only the ranking rule. The evaluation target stays unchanged. The models receive no future measured vehicle state, car XYZ coordinates, clip identifiers or outcome labels as features.

From this folder, run `python -B recorded.py` and `python -B recorded.py --cv` using NumPy, pandas and scikit-learn. The first run averages results for seeds 151, 240 and 792, with 20,000 paired bootstrap resamples of clips. The grouped run uses seed 151. Both use the workspace's existing `.tmp/iql-delay-1217/{prepared,audit,choice-profiles}.npz` extracts. The scripts verify the checkpoint hash, archive generation, split separation, interval rewards, discounts, full returns, saved critic outputs and static profile targets. The exact reference data used in the original training run are unconfirmed.

The validation outputs are [summary](summary.csv), [clip details](by-clip.csv) and [cumulative return at each interval](return-curves.csv). The cross-validation outputs are [summary](cv-summary.csv) and [recording details](cv-by-source.csv).
