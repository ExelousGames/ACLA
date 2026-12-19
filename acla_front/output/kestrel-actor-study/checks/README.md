# Kestrel checkpoint and recording checks

[Verification results](checks.json) · [Python checks](verify.py) · [Archive reader](archive.cjs)

The supplied IQL checkpoint and current prepared archive matched the cached checkpoint SHA-256 and archive generation. I read the manifest and telemetry from all 714 clips and reconstructed 53,086 scheduled observations with the current project code. All 818,501 measured intervals, including 773,772 in complete plans, matched the cached rewards and control, direction and motion targets exactly at their stored precision. Recomputing finite discounted sums from the timestamps changed no return by more than 6 × 10⁻¹⁴. Overlapping windows count the same interval more than once.

| Logged 51-step windows | Training split | Validation split |
|---|---:|---:|
| Complete windows | 14,121 | 1,051 |
| Positive total | 7,742 | 0 |
| Negative total | 6,379 | 1,051 |
| Actor weights at either limit | 24.0% | 76.9% |
| All 51 weights at 0.01 | 1,006 | 443 |
| All 51 weights at 100 | 126 | 87 |

I reconstructed both target Q networks and the value network for every full window, including all 51 prefix estimates. The [IQL loss](../../../src/views/ai-driving-training/driving-iql-shaders.ts#L87) weights each recorded control by the exponential of 1.5 times the sum of its plan and step advantages, clamped to 0.01–100. Validation weights show how this frozen checkpoint would weight the recordings. They were never applied to update a model. In 486 validation windows the last 17 intervals lost less net reward per second than the first 17, with both rates negative. In 279 of those windows all weights hit the same bound. The multiplier then gives no preference between steps, although their imitation gradients can differ.

The finite sums exclude endpoint value. The trainer can bootstrap beyond the measured window. Each recorded interval ends at the time of the measured command, so some effects of that command can arrive in later intervals. The recordings show only the actions taken. They cannot establish the return of a different generated sequence at the same start.

## Inputs to the actor study

I regenerated all 366 non-image features from the archive and ran the checkpoint GRU with cached camera projections for the 16,320 prepared origins and 9,215 scheduled validation observations. These collections overlap. All features matched exactly and the largest hidden-state difference was below 0.000002. Reprojecting four archived camera frames at each of 24 sampled origins reproduced all 96 projections exactly. This is a sample of camera data. The full 124 GB archive was not hashed. No car XYZ position coordinates entered the model.

The independently reconstructed forward, on-track Monza selection matched the cached selection. The original training split supplied 10,278 starts. Of these, 5,371 from five recordings were used to fit the new actors and calibrate acceleration. Another 4,907 from the first two sorted recording IDs were reserved for evaluation. The separate validation recording supplied 3,645 starts. Neither recording IDs nor telemetry sources overlap between the three groups. The supplied checkpoint's earlier training history is unknown. Observations from nearby times remain correlated.

The fitting clips gave median acceleration of −13.42, −1.97 and +3.40 m/s² under sustained heavy braking, coasting and high throttle. The local map and speed-reference hashes identify the versions used for these checks. Their versions at the time of the original training remain unconfirmed.

Run `python -B output/kestrel-actor-study/checks/verify.py` from this checkout with Node, TypeScript, Python, NumPy and CPU PyTorch. It uses the original training directory, cached maps, `.tmp/kestrel-0441-reference.json` and the earlier extracts `prepared.npz`, `seq-roll.npz`, `components.ndjson` and `audit.npz` under `.tmp/iql-delay-1217`. Only the local checks JSON is written.
