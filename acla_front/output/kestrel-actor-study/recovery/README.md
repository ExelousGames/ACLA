# Can an actor learn to reverse, steer and clear an obstacle?

The network learned to do this in a small synthetic environment. It emits all 51 signed pedals, steering commands and direction decisions in one forward pass. Every test trajectory executes the whole plan. There are no maneuver templates, expert commands, action overrides, return labels at inference or candidate search. The checkpoint supplies the scoring configuration only. This experiment evaluates an independently trained policy in a toy environment. It provides no estimates of driving performance in ACC.

## Held-out results

All policies saw the same 1,024 starts. Results average three training seeds. Windows below sum raw rewards and the magnitudes of negative terms. The last column discounts all 51 rewards with Kestrel's settings, including the middle 21.

| Training emphasis | Cleared | Contact | Never reached | Reward 1–10 | Reward 32–51 | Penalty 32–51 | Return 1–51 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Strong early emphasis | 63.96% | 12.21% | 23.83% | −0.348 | −0.392 | 1.860 | −1.378 |
| Kestrel's discount | 98.89% | 1.11% | 0% | −0.914 | +1.329 | 0.658 | +0.606 |
| Double the last 20 | 99.54% | 0.46% | 0% | −0.959 | +1.372 | 0.629 | +0.561 |
| Kestrel's discount, observations randomly reassigned at test | 36.72% | 63.28% | 0% | −1.025 | −4.509 | 5.252 | −8.357 |

Kestrel's discount overtook early emphasis at step 24 on mean cumulative return. The last 20 increased positive components from 1.469 to 1.987 while decreasing negative components by 1.202. The average complete gain was +1.984, with a paired 95% bootstrap interval of +1.791 to +2.171. Gains ranged from +1.881 to +2.055 across seeds. On 44.56% of start and seed combinations this policy earned less in the first ten, earned more in the last 20 and finished ahead overall. Doubling the last 20 improved clearance while lowering mean full return by 0.046. The latter difference varied in sign across seeds.

On the 174 starts within 2 m of the obstacle, the full learner reversed and cleared the obstacle every time, while early emphasis cleared none. On this subset, the full learner spent more up front (−2.096 versus −0.430) and pulled ahead at step 26. Its last 20 earned +1.286 versus −3.127. The entire plan remained negative, at −1.697 versus −6.490. On the other 850 starts, the full learner still reversed 28.2% of the time. The test does not establish which of these reversals were necessary.

The [first close start](example.csv) was index 6. With seed 151 the full network requested reverse for five commands, then forward. Momentum carried the point car backward until about step 10. It backed up 0.91 m and cleared the opening on step 23. It ended at −1.753 versus −7.041 for the early learner, which made contact.

## Design and limits

- **Inputs.** Each start is stationary. The learner observes an estimated front gap, a signed estimate of lateral clearance to the open left or right edge, and the desired speed. True gap is uniform over 1.3–5.6 m. Clearance magnitude is uniform over 0.65–1.4 m and the side is equiprobable. Independent uniform errors are bounded by 0.15 m and 0.08 m. Target speed is 25–40 km/h. These synthetic measurements stand in for perception. No camera, car XYZ, future state, failure label or obstacle outcome is an input.
- **Learning.** Each 3→64→64→153 SiLU network starts from random weights. Pedal and steering use tanh, direction uses the sign of a learned logit. Each of 850 AdamW updates draws 24 fresh starts. For each start, 48 pairs of opposite Gaussian perturbations explore all 153 outputs. Noise is correlated over time with a six-slot Gaussian kernel. Training computes the full trajectory reward of each perturbation, standardizes returns within each start and takes a softmax-weighted update toward better perturbations. All 96 draws contribute. The actor has no manual maneuver sequence or clearance bonus. Seeds 151, 240 and 792 use paired initialization, starts, noise and optimizer schedules. Test starts use an independent seed, 238423.
- **Training weights.** At zero-based index *t*, early emphasis uses 0.93 raised to *t*, the full method uses 0.99 raised to *t*/2, and the third doubles that latter weight on steps 32–51. All variants count every step. Training approximates speed gap, forward progress, on-track motion, control motion, impact and blocked-motion costs. It uses simplified per-tick control costs and stationary costs after contact. Training never inspects the clearance flag as a target.
- **Testing.** Node runs the checkout's unchanged TypeScript `drivingReward`, `DrivingControlChanges`, and `DrivingBlockedMotionMonitor` on all 51 post-action transitions, 100 ms each. Positive and negative components reconstruct each reward. Separate Python and JavaScript implementations agree on every collision, clearance and incomplete outcome. Confidence intervals resample 1,024 starts in matched pairs 2,000 times after averaging seeds. They reflect sampling variation in this task only.
- **Physics.** A point bicycle has a 2.6 m wheelbase, ±0.55 rad steering, 3.75 m/s² drive, 6.25 m/s² braking and signed speed limits −3 to +10 m/s. A requested change of direction can apply opposite torque while still rolling. There is no clutch, gear delay, tire slip, vehicle width, rear obstruction or track boundary. First contact stalls the vehicle through the remaining steps. First successful crossing counts as clearance. Forward displacement along the initial heading supplies progress on a nominal 5,800 m lap. The driver does not replan. This favorable setting isolates delayed-return learning.

## Sensitivity and reproduction

At 80% of nominal drive and brake acceleration, the full learner still beat early emphasis by +1.487 in total return. Its close-start clearance fell to 90.04%. At 120%, the gain was +2.132 and close clearance was 100%. See [physics sensitivity](sensitivity.csv).

To check whether an explicit collision cost was essential, I trained six more actors across all three seeds without the impact and blockage terms. Contact still stopped the vehicle, so it incurred the ordinary speed and progress costs of standing still. The unchanged TypeScript evaluator scored their plans on the same 1,024 starts. The full learner cleared 96.00% versus 63.80% for early emphasis. Their late rewards were +1.062 and −1.495, respectively. Discounted returns were +0.267 and −2.561. On close starts, the full learner reversed in every case and cleared 98.28%. Early emphasis cleared none. See [mean results](ablation.csv), [individual seeds](ablation-runs.csv) and [separate weights](ablation-actors.npz).

Run from this folder with Python, CPU PyTorch, NumPy, Numba, pandas, Node and the checkout's TypeScript dependency. The original local checkpoint is read only. SHA-256 was `f0f82847fb139ed8571d1979e44daedaf4494376d610c4c2a92685ffa919a057`.

```powershell
python -B train.py
python -B evaluate.py
python -B ablate.py
```

[Actor weights](actors.npz) · [Mean results](summary.csv) · [Runs by seed](runs.csv) · [Paired differences](paired.csv) · [All 51 steps](steps.csv) · [Example trajectories](example.csv)
