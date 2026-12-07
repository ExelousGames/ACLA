# Kestrel Motorsport Analyst Frontend & Desktop Companion

This package contains the React UI and the Electron desktop shell that executes all Python automation located in `src/py-scripts/`.

## Prerequisites

- Node.js 18+
- npm 9+
- Python 3.10 or 3.11 (system interpreter used to create virtual environments;
  the pinned desktop NumPy packages require Python below 3.12)

## ACC per-car track positions

ACC recording supplements shared memory with the local UDP Broadcasting API.
`Graphics_normalized_positions` contains native car IDs mapped to lap fractions
from 0 to 1, for example `{"7":0.25,"1052":0.8}`. iRacing emits the same field
from `CarIdxLapDistPct`; the existing player-only `Graphics_normalized_car_position`
is unchanged. Missing or stale car positions are omitted.

Enable broadcasting in `Documents\Assetto Corsa Competizione\Config\broadcasting.json`
with a nonzero `updListenerPort` (ACC's spelling), for example:

```json
{
  "updListenerPort": 9000,
  "connectionPassword": "your-password",
  "commandPassword": ""
}
```

Preserve any existing settings and restart ACC after changing its configuration.
The extractor reads the port and connection password from that file automatically,
including redirected Documents folders. Set `ACLA_ACC_BROADCAST_CONFIG` to use a
different config file. It only connects to `127.0.0.1` and never sends driving,
camera, or replay controls. No additional Python dependencies are required.
If broadcasting is disabled or unavailable, shared-memory recording continues
and the new field is omitted. UDP samples are requested every 100 ms; individual
car positions expire after two seconds without an update.

## AI Self-Driving Training (Windows desktop)

In **AI Self-Driving Training**, select **Live Session** as the observation input
source to train or run the local SAC policy and MPC in the running simulator. The
**Training exploration** settings let you choose **Random** or **MPC** before a run.
The **Model predictive control (MPC)** panel in the **AI driver** card shows warmup
progress and offers **Train dynamics only**. Start live telemetry, add **Live Map**
with a matching reference lap, and add **Track Vision** with screen capture enabled.
The training page reports missing inputs. Self-driving does not require a position
model. Live Session stays mounted when switching tabs.

Track Vision supports temporal GRU position exports: it reads the model's saved
window length and keeps aligned image, reference-lap and telemetry history automatically.
Single-frame position models remain supported. See the
[position model usage](src/views/live-session/track-vision/README.md#position-model)
for the ONNX input contract and history reset behavior.

### Steering wheel output (ACC and iRacing)

AI driving uses **Steering wheel (vJoy)** output with standard DirectInput axes
independently of the physical wheel brand (MOZA, Fanatec, Logitech, Thrustmaster,
etc.). It does not intercept a physical wheel or automatically
replace that wheel's bindings. The simulator must be bound to the virtual device
for AI driving and controller takeover during training. Restore your normal controls
when driving outside the training page.

1. The Windows x64 app installer includes the signed Windows 10/11
   [vJoy driver](https://github.com/BrunnerInnovation/vJoy/releases/tag/v2.2.2.0)
   and installs it automatically with administrator approval. Restart Windows if
   prompted. For development, run `npm run setup:all` to install vJoy. In **Configure vJoy**,
   enable a free device with **X**, **Y**, and **Z** axes and at least **2 buttons**,
   then select its device number in the app.
2. Connect before launching the simulator (or restart it if the device is missing).
   Map **X → steering**, **Y → throttle**, **Z → brake**, **button 1 → shift up**,
   and **button 2 → shift down**. Steering uses the full signed
   range; each pedal has its own independent axis. Check that neutral shows zero
   throttle/brake and centered steering; invert a pedal in the simulator if needed.
3. **ACC:** save your existing controls preset, then select **Install ACC preset**
   in AI Self-Driving Training. In **Options → Controls → Wheel**, load the displayed
   **ACLA AI Training - vJoy N** preset. Restart ACC if the new preset is not listed.
   The app reads ACC's saved device GUID, binds X/Y/Z to steering/throttle/brake
   and buttons 1/2 to shift up/down,
   and saves the training preset under your Windows Documents folder in
   `Assetto Corsa Competizione/Customs/Controls`. It leaves active controls and
   existing presets intact; conflicting driving axes and shift bindings on other
   devices are removed only in the new preset. If ACC has not recorded the selected vJoy device yet, enable it, restart
   ACC, save your controls, and retry. Keep this preset loaded for controller takeover.
4. **iRacing:** use **Configure Controls**, or **Settings → Driving → Input Calibration**,
   and calibrate the vJoy steering and pedal axes. Follow the
   [iRacing calibration guide](https://support.iracing.com/support/solutions/articles/31000133335).
   Keep your manual controller configuration available for switching back.

The **Test … in 5 seconds** buttons allow time to switch to the simulator's controls
screen. They hold the chosen axis for 10 seconds, or press a shift button once for
0.3 seconds, and then release it, even while the simulator has focus. Pedals test
full travel. For steering calibration, use **Full
left**, **Full right**, then **Center**; for iRacing's 90° left measurement, use
**20% left** to calibrate a 900° total range. Accept the measurement while the timed
input is active. **Stop**, Escape in the app, disconnect, or leaving the training
page cancels a pending/active test. The hold buttons release when the app loses focus.
If ACC steering and pedals work but shifts do not, check that both shift bindings
use the same vJoy device as the axes. Install and load a fresh training preset to
replace old or duplicate shift bindings, then use the timed shift tests with ACC focused.
Shift controls are available for manual testing, simulator binding, and selecting
reverse or forward. Enable automatic gears so the simulator manages shifts while driving forward.

**Connected** confirms only that the output device accepted initialization. Check
the simulator's input meters before training. Controller takeover can relay physical
wheel input; force feedback is not relayed. Both simulators use the same output backend; their
bindings and calibration are configured separately.

No extra Python package is needed for vJoy: the bridge loads the installed SDK DLL
matching the Python architecture from `Program Files\vJoy\x64` (or `x86`). For a
custom installation, set `ACLA_VJOY_DLL` to the absolute `vJoyInterface.dll` path
before launching the app. Missing drivers/axes, busy devices, and rejected writes
are reported as errors. Disconnect and bridge failures reset pedals to zero and
steering to center, and release both shift buttons before relinquishing the device.

### Shared human / AI control

The control panel has two input sources, **Human takeover** and **AI driver**, feeding
one shared vJoy output. The control owner indicator shows which source currently
owns steering, pedals and shifts. Both sources use the same simulator bindings.

Use **Human takeover → Wheelbase & pedals → Detect devices** to find connected
controllers and inspect their live axes, even before connecting vJoy. The device list
refreshes automatically when hardware is connected or removed. Map physical steering,
throttle and brake axes from a physical gamepad, wheel, joystick or separate pedals.
USB and Bluetooth controllers recognized by SDL are supported without a brand-specific
mapping preset. Center the wheel or stick and release pedals, triggers and buttons,
click **Detect** beside a control, then follow its prompt: steer right, press a pedal
or trigger, or press and hold a button until
detected. The device, axis/button and axis direction are filled in automatically.
Detection ignores small axis jitter and already-held buttons, and can be cancelled
or retried after its 15-second timeout. Manual selections remain available.
For MOZA wheelbases and pedals, first confirm their inputs in Pit House and Windows
game controller settings. Pedals connected through the wheelbase may share its device
entry; separately connected USB pedals appear as another device. Detect steering,
throttle and brake individually instead of assuming fixed axis numbers. The live-axis
meters work before any bindings are saved.
Map shift paddles and one **Take over / Return to AI** button to switch while the simulator
has focus. Each press switches control once; release before pressing again. The UI offers
one button that changes between **Take over** and **Return to AI**. Existing mappings use
the previous Take over binding, or the Return to AI binding if no Take over binding was saved.
Check the live axis values,
invert pedals if they read 1 at rest, and calibrate ranges in Windows controller
settings. Connect the shared vJoy output, enable controller takeover, then choose **Start human driving** to drive
without a model, telemetry or screen capture. You can also enable takeover before
starting AI training or evaluation. Mappings save
locally; enabling takeover is explicit each time the page opens.

Steering passes through linearly with no dead zone. Each fresh paddle pull produces
a separate shift press with no cooldown, including rapid repeated or alternating shifts.

During live AI training, requesting takeover ends exploration. If learning is pending,
vJoy holds neutral while the model finishes its current update and trains on the
buffered rewards, including the last partially observed window. Human controls
become active when that work finishes. Pressing **Stop** during a handoff keeps
the wheel neutral, finishes the pending training, and saves the model.
Takeover is latched and owns steering, both pedals and shifts until an explicit
return to AI. Starting training or evaluation while you are driving arms the AI
and keeps human ownership; use **Return to AI** when ready. A return requires an
active AI session with matching, valid observations. A blocked return press is consumed;
release and press again when AI is ready. Recovery of missing observations never
transfers ownership automatically.
An input-only native bridge discovers physical controllers without opening vJoy.
It polls SDL joystick input (HID, DirectInput and XInput) while the
simulator has focus, and excludes vJoy input devices to prevent feedback. It exposes
all reported axes and buttons, plus hat/D-pad directions as extra buttons (up, right,
down, left). Connecting or disconnecting devices refreshes detection automatically.
SDL and its Python bindings are installed by `npm run setup:python` and bundled in
the desktop build. After upgrading from the old WinMM reader, detect your bindings
again because device and axis identifiers have changed.
Controllers must expose independent pedal axes; combined-trigger configurations
need a suitable Windows driver configuration. Force feedback is not forwarded.

The design uses a **single-writer arbiter with revocable ownership leases**:

```text
Physical controller → Human input adapter ─┐
                                          ├→ Control selector → Output lease → vJoy → Simulator
Live observations → AI driving policy ─────┘                          ↑
Calibration tests (only while stopped) ───────────────────────────────┘
```

`DrivingControlSelector` handles latched ownership and physical button edges.
`DrivingControlOutput` serializes every write, including calibration and Stop.
Each handoff revokes the old lease, drops its queued commands, and releases the
outgoing controls before writing the new driver's action. Stop revokes ownership
immediately and queues neutral after any in-flight write, so a late acknowledgement
cannot restart driving. The Electron/Python bridge releases controls on disconnect or failure.
`DrivingTrainingLoop` schedules the active source and keeps learning separate from
output ownership. Human control updates on the control clock even between camera
frames. Live actor–critic training learns from AI-controlled driving. Learning
pauses during human control. Returning to AI starts a fresh segment and waits for
a fresh observation before resuming AI output, keeping reward attribution within
each AI-controlled segment. Evaluation also uses fixed weights.

Disconnecting any mapped device while takeover is enabled stops the session,
even if AI currently owns the controls. Telemetry/capture loss while AI is driving
neutralizes vJoy controls and retries automatically without ending the session or
resetting model progress. Fresh, matching observations resume AI driving. During human control, missing or
mismatched AI observations still allow physical input to drive vJoy. Returning to AI
requires valid observations and an explicit handoff. Stop, Escape in the app and
disconnect release both sources. Calibration tests are exclusive and cannot run
during either human or AI driving.

### Training

Once the simulator responds to the virtual wheel, start a
practice session with automatic gears enabled and both shift buttons bound,
position the car on track, and share the game window in Live Session. Add the **Track Vision**
visualization and enable segmentation and depth. Choose **New model** to select a save
location (or **Open model** to resume a compatible model). Then select **Start training**. The policy
outputs one continuous throttle/brake value from −1 (full brake), through 0 (both
pedals released), to 1 (full throttle), plus steering and a driving direction.
The direction is reverse (−1) or forward (1). Neutral (0) is a measured gearbox state.
Positive pedal values apply throttle and negative values apply
brake, so AI output never presses both pedals together. Recorded demonstrations
encode an applied brake as negative brake input, use throttle when brake is released,
and label all engaged forward gears as forward (1) and reverse as −1.
Repositioning and restarting laps are not automated.
**Run trained model** uses deterministic inference without updating weights.

In both Random and MPC training modes, the AI executes its timed plan on the control timer.
By default, 51 samples span
0 through 5 seconds at 100 ms spacing after the first control acknowledgement.
Between samples, steering and signed throttle/brake are linearly interpolated
every 20 ms (or faster if the configured control interval is shorter). Pedal
transitions pass through zero. The controller uses the direction from the current
plan step. Each step has two continuous controls and two direction logits, one for
reverse and one for forward.
The current plan continues while learning or inference runs. In **Run trained model**,
**Plan difference tolerance** is saved with the model and applies to SAC plans during
MPC warmup. It defaults to `0`, so each
valid new plan replaces the current plan. With a positive tolerance, the current
plan can continue for up to four seconds if the pending direction changes agree in order
and the average absolute differences for steering and signed pedal are each below
the tolerance. The control comparison aligns the plans by elapsed time. Set the
tolerance to `0.4` to restore the previous threshold. A late control tick skips
expired steps. After the final step, the AI keeps its pedals, steering and direction
until the next plan or input interruption.

SAC supplies the action plan. After 64 accepted dynamics training samples, model
predictive control (MPC) starts at the latest observation and carries the predicted
state forward through the plan. It scores bounded pedal and steering changes while
following the policy's direction. Pedal and steering
changes must also preserve or improve each predicted interval's reward. Live MPC
training predicts the interpolated controls through the final hold and plays the
timed plan until a replacement takes over. In
**Run trained model**, ready MPC applies the first command and replans from fresh
telemetry.
The dynamics model fits the ordered controls the controller acknowledged between
two real observations, using the measured next state and the total observed
reward. It learns from both the requested direction and the measured gear as the
simulator responds.
This includes commands from the outgoing plan while its replacement is computing.
The car's XYZ coordinates are excluded from the model inputs.

The selected **Exploration mode** is saved with the model. **Random** varies pedal
and steering around SAC's preferred controls and samples directions from learned
probabilities while its **Random exploration** toggle is on. Each control has its
own exploration duration. **MPC** uses SAC's plan during warmup and evaluates
alternatives once the dynamics model is ready. **New plan interval (s)** sets the
earliest time a new plan can replace an acknowledged plan in either mode
(default: 2 seconds). **Reverse exploration** can request a new plan early in either
mode. It looks for a speed that rounds to 0.0 km/h in the last 500 ms while measured
speed stays below 5 km/h and throttle stays above 5%. The current gear must be forward
and brake must be at or below 5%. **Run trained model** uses MPC when ready.

**Start training** updates SAC and the dynamics model. **Train dynamics only**
collects live transitions while freezing the SAC actor, critics and shared encoder.
**Train dynamics from recordings** fits only the dynamics model on consecutive
observations and human controls from the selected footage. The SAC checkpoint
includes the dynamics weights and training sample count. New live training or
recordings can continue fitting the dynamics of the automatic gearbox.
For each contributing future step, the two SAC critics score that step's choices
at the observed state where it took effect. The lower estimate of reward after
penalties guides the step's preferred controls, exploration spread and direction
probabilities. Observed reward is shared among
the steps that actually controlled the car, weighted by their acknowledged execution time
and contribution to each interpolated command. Direction credit follows the active
step independently of the analog blend.
This includes the outgoing plan's actions while a replacement was computing;
steps that neither execute nor contribute to a blend receive no actor gradient.

By default, the SAC critics use up to **5 seconds** of observed rewards after each
acknowledged action. To change this window for an existing model, set
`configuration.learning.sequenceSeconds` in its JSON file. The five-second
observation history supplies past context independently of this training window.
Collection retains observation inputs and acknowledged actions,
rewards, and capture/execution timestamps. Rewards are
calculated backward: `G[t] = r[t] + discount^(dt / discountIntervalSeconds) * G[t+1]`.
The final value bootstraps from the batch's last valid observation under the weights
used for that update; reaching the collection duration is not an episode terminal.
Immediate reward still follows acknowledged execution duration, and later rewards propagate
to earlier executed decisions. Plan slots that never contribute controls receive
no actor gradient.
Training takes completed windows while collection fills the next window, including
consequences of outgoing plans that keep driving during GPU work. Each batch replays
saved inputs against one fixed set of current weights, retaining the actions actually
executed; accumulated updates commit together. The retained sequence stores compact
visual features rather than raw pixels or each decision's GPU workspace.
The backlog retains up to two completed windows plus the window being collected;
if training falls behind, the oldest complete window is dropped without shortening
the requested batch duration. Evaluation continues collection and reward reporting
without updating weights. **Stop** releases the wheel immediately and saves the
model after the queued updates and final partial window finish. Escape, invalid
inputs and long telemetry gaps discard queued and incomplete sequences.
Taking over flushes the outgoing AI's partial window before human control begins.
Sequence gradients are summed, then globally clipped once per update.

Direction choices learn from the same driving reward as the continuous controls.
Any engaged forward gear satisfies a forward command. To select reverse, the
controller waits for the automatic transmission to reach first or neutral, then
uses the shift-down binding. It uses the shift-up binding to select forward from
reverse or neutral. Fresh telemetry confirms engagement before further pulses.
The controller waits before retrying missed shifts and during brief neutral readings
from automatic forward shifts.
Each pulse releases automatically, including between camera frames.

The observation includes car-local velocity XYZ (m/s), speed (km/h), game/car/map
category encodings,
yaw rate (rad/s, normalized by π and clamped to ±1), g-force XYZ
(in g, divided by `gForceScale`, default 5, and clamped to ±1), current
steering/pedals, current gear, engine RPM, map centerline offsets, aggression, and
segmentation and relative depth from the same Track Vision capture.
The centerline input uses 50 samples behind and 50 ahead of the capture-time lap
progress. Points are spaced one map-resolution step apart and encoded as offsets
from the map centerline at that lap progress.
G-force retains the telemetry adapter's axis order, signs and gravity contribution,
and is included in both the current observation and the five-second history.
The visual input is a **12 × 6 grid** in capture coordinates. Each cell contains
mask coverage for track, curb, runoff, traffic, barrier, cockpit and other objects,
plus mean relative depth (unitless). The encoder excludes the models' letterbox
padding before pooling each channel. A learned linear projection maps the resulting
576 values to 256 visual features by default. There is no RGB CNN in the policy;
the segmentation and depth networks run separately and are not updated by driving
training. Live driving waits for fresh outputs from both models, and does not use
reconstructed scenes, Track Vision's position model or the car's XYZ coordinates.
A 128-unit GRU carries hidden state across predictions in an episode. Each prediction
processes the current observation and any history bins captured after the last saved
state. An episode starts with zero hidden state. The GRU sits between the combined
features and the action head, following the recurrent actor in
[Sony AI's vision-based GT7 research](https://arxiv.org/html/2504.09021#S3.SS4).
During training, the GRU warms up on the stored observation window, seeded by the most
recent saved state before that window. If a seed has aged out of the bounded GPU
buffer, the warm-up starts from zero. The existing history bins supply the burn-in,
following the study's use of stored state with recurrent warm-up.
[GT7 training and ablation](https://arxiv.org/html/2504.09021#S4.SS2)
Live actor–critic and recorded action-plan training both backpropagate
through the sequence, updating the learned visual projection as well as GRU input
weights, recurrent weights and gate biases. Visual gradients accumulate across
the timesteps that use the shared projection.
Policy/GRU inference, learning-gradient calculations, backpropagation and weight
updates run on a hardware WebGPU device. The CPU sends recorded plan targets or
reward, elapsed time and the sampled actions with per-slot execution weights. The GPU calculates target transforms,
masked gear probabilities, the TD advantage and clipped gradients without intermediate
readbacks. Weights, activations and training predictions stay on the GPU. Control
decisions read the small action/value output.
Repeated perception frames share the projected activations within a decision.
Sequence training replays stored feature grids using that batch's projection weights.
Saving the model reads the current trained weights back after the entire training tick.
SAC training and inference require WebGPU and report an error if it is unavailable.
Human driving and recorded dynamics-only training are available without WebGPU.
Run `npx electron scripts/check-driving-gpu.cjs` for real-GPU
gradient checks using finite differences, readback checks and a full training-tick
benchmark, without connecting to simulator controls.

One model can train and run across multiple games, cars and maps. Game/car/map values
are observation features; the checkpoint's `model.context` records where the model was
created and does not restrict reuse. Existing compatible model files keep their learned
weights. Stop the current episode after switching combinations, prepare fresh telemetry,
Track Vision outputs and a matching Live Map reference lap, then restart training or evaluation
with the same model file. Input layout and encoding must still match the saved configuration.

New models receive up to five seconds of observations, including game/car/map, telemetry,
controls and visual feature grids, in 17 elapsed-time bins
of 300 ms (the oldest bin spans the final 200 ms), using the newest observation in each
bin, followed by the current observation. Each history slot has presence and
age inputs; missing bins are skipped when assembling the GRU sequence. The same
visual encoding and learned projection are used for current and historical frames.
Saved configurations declare
the history features.
History and recurrent state reset on start/stop, human/AI handover, invalid inputs, session/reference/context
changes, backwards timestamps and gaps over 1.5 seconds. Select **New model** and
retrain from scratch; older RGB/CNN model files are not compatible.
Heading, pitch and roll angles are not required for training or used as policy features.
Telemetry is paired with the image before inference;
stale or mismatched sessions are rejected. New policies have a 128-unit GRU,
a two-dimensional Gaussian actor and a categorical head for reverse or forward.
**Driving aggression** shapes the reference lap's speed goals:
AI training owns its speed-profile calculation independently of Live Phrases.
0–50 matches the braking-speed calculation and tagged corner boundaries used by Live Phrases,
with `liveBrakingAdjustment = 100 - 2 × trainingAggression`. Training 0 corresponds to
Live Phrases 100%, 25 to 50%, and 50 to the unchanged reference at 0%.
Without tagged corners, both use the unchanged reference speed profile.
Above 50, every reference speed is multiplied by `1 + (trainingAggression - 50) / 100`:
75 targets 25% higher speed, and 100 targets 50% higher speed. Targets are interpolated
between the original samples, including across start/finish. Lap and corner snapshots
are retained for pending actions; changing the selected lap or map requires a fresh episode.
The selected lap must contain raw XYZ coordinates, `expert_optimal_speed` (km/h),
`expert_optimal_throttle` and `expert_optimal_brake` (both between 0 and 1).
Aggression is a policy input. Reference and target speeds are used for reward scoring.
The acceleration/deceleration term charges for the size of the speed gap and how long
it lasts. At each end of a transition it compares signed speed with the target at
that lap position, using the aggression that produced the action. Reverse gear or
negative longitudinal velocity makes the scored speed negative. The reward
integrates the absolute gap over elapsed telemetry time, assuming the gap changes
linearly between samples. If speed crosses the target, both sides contribute to the
cost. With forward lap progress, reaching the target sooner reduces accumulated
cost, and following the target profile gives this term a score of zero. When
normalized lap position stays flat or moves backward, the scored gap is at least
the gap from standing still over the same interval. Larger speed errors still add
cost. Forward progress is corrected for start/finish crossings.

The speed term is `−timingWeight × integratedGap / speedTolerance`. With the defaults
of 1 and 20 km/h, a scored 20 km/h gap held for one second costs 1 point. The scored
speed gap is reported under **Reward signal** in (km/h)·s.

**Steering-change penalty** and **Throttle-change penalty** are zero while a control
moves continuously in either direction or holds steady. Steering through center counts
as one movement. Reversing direction, or moving again after a pause, scores the preceding
movement once. Steering uses the squared distance the wheel moved. Throttle sums the
squared position changes during that movement, each scaled by `100 ms / elapsedMs`.

**Brake-change penalty** applies that time-scaled squared change to every brake movement.
All three weights default to 0.05. AI training scores acknowledged commands across plan
steps and replacements.
The three penalties appear under **Reward signal**.

Compatible SAC checkpoints from the previous reward scheme load with the new pedal
weights. Loading divides the old timing weight by 100 to match the new scale and
drops the obsolete acceleration tolerance.

The normalized-position progress reward uses the signed lap-position change, corrected
for start/finish crossings, divided by elapsed telemetry seconds. Progress is capped
at 0.02 per observation for this reward. With
`rate = abs(positionChange / telemetrySeconds)`, it adds
`0.25 × progressWeight × cappedSignedProgress × rate / (rate + 0.01)`.
Faster forward progress earns more and negative progress incurs a penalty. Whenever
speed is below 1 km/h, a low-speed penalty replaces the signed-progress reward,
regardless of normalized-position changes:
`-0.25 × progressWeight × 0.01 × telemetrySeconds`,
or -0.25 reward per second with default weights. This low-speed penalty scales with
elapsed telemetry time so its accumulated value is independent of sampling frequency.
Positive progress rewards require forward motion of at least 1 km/h in a
non-reverse gear. At 1 km/h or faster in reverse, the progress term uses the larger
of the stationary and distance-based penalties. At 0.01 lap/second
the rate factor is one half; it approaches 1 as the rate increases, keeping the
bonus below `0.25 × progressWeight × cappedForwardProgress`.
Distance weighting keeps accumulated reward independent of sampling frequency
at a constant rate below the existing progress cap. Camera processing delays do
not affect the measured rate. The reward appears separately under **Reward signal**
and contributes to the total used for learning.

**Forward/backward blocking penalty** can start after a speed that rounds to 0.0 km/h
in the last 500 ms while measured speed stays below 5 km/h and throttle stays above 5%.
Once active, it can continue through rebounds above 5 km/h. Recovery
requires 500 ms of continuous longitudinal movement in the direction of the measured
gear. Steady or decreasing speed qualifies while the car is moving in that direction.
Releasing the throttle ends the penalty. Scoring pauses if gear telemetry is unavailable.
A measured shift between forward and reverse gives the car 500 ms of grace before the
penalty can start again.

**Impact penalty** monitors live horizontal local velocity independently of camera
and GPU processing. A bounded history checks telemetry intervals 20–500 ms apart
inside each training transition, so a brief bounce can be detected even when AI
images are more than 500 ms apart or the car is already sliding by the next image.
Only telemetry up to the image's paired timestamp is used. The strongest detected
impact in the interval contributes one penalty; later intervals do not reuse it.
A shared elliptical allowance combines ordinary
acceleration/braking up to 2.5 g with steering-related sideslip. The full horizontal
velocity change is scored against that allowance, with velocity noise removed once,
so diagonal jolts do not disappear into separate speed and direction allowances.
Smaller excess impulses now reach the
50% confidence threshold sooner; confidence is heuristic, not a collision probability.
At every speed, speed loss with the brake below 5% uses a 3 m/s² coasting allowance
and a more sensitive impulse score. With steering also below 5%, this score combines
speed loss and sideways deflection to detect glancing impacts. Acceleration adds no
extra evidence to that score. Brake and steering inputs anywhere inside an interval
are retained, so a pedal press or steering correction between images is respected.
Missing telemetry, session changes and pauses do not create synthetic impacts.
Detected impacts subtract `5 × confidence × severity`, with severity reaching 1 at
10 m/s of excess velocity change. Vertical bumps and car damage telemetry are excluded;
spins and extreme braking can still resemble impacts.
**Off-track penalty** subtracts `5 × telemetrySeconds` when the current image's paired
telemetry is off track. iRacing uses `Graphics_player_track_surface === 0` (`irsdk_OffTrack`);
pit states are not off track, and missing/invalid or not-in-world values are unavailable.
ACC checks all four tyre contact points against the matching Live Map's left and right
boundaries in adapter X/Y coordinates. The penalty applies only when all four tyres
are outside; touching a boundary counts as on track. Missing tyre coordinates, missing
or mismatched maps, and unusable boundary sections leave this penalty unavailable.
Boundary interpolation handles start/finish wrapping but does not bridge gaps larger
than 2% of a lap. Detection and its penalty appear separately under **Reward signal**.
The penalty scales with elapsed telemetry time, including while stationary, and does
not add policy inputs or change the saved model format.
**On-track reward** adds `1 × telemetrySeconds` when the same detection confirms the
car is on track, moving forward in a non-reverse gear, and making forward lap-position
progress. It appears separately under **Reward signal** and
scales with telemetry time so additional samples do not earn extra credit.

The total reward combines acceleration/deceleration timing, normalized-position progress,
on-track reward, and the off-track, impact, blocking, steering, throttle and brake penalties.
The configured total limit caps the result at ±10 by default. Yaw rate
remains a policy input but does not incur an instability penalty. The removed reward
settings `yawWindowMs`, `yawDeadband` and `yawPenalty` are no longer accepted in model
JSON. New policies are untrained;
successful driving is an empirical training outcome, not a built-in capability.

Only observations captured after a controller acknowledgement can train that
action, and each image is learned from at most once. Session changes, telemetry
older than 500 ms, images older than 1.5 s, invalid inputs and large position jumps
pause learning and discard the pending transition while the loop waits and retries.
AI controls stay neutral until fresh inputs match the model, original session and
reference. Recovery starts a new learning transition without using the interrupted sample.
Pauses between training commands keep the virtual controller connected with its
last applied inputs. **Stop** and Escape in the app release
controls; Escape is not a global simulator hotkey. Select **New model** to choose a
model file with the desktop save dialog, or **Open model** to resume an existing file.
The complete model saves back to that file every 50 learning steps by default and
at stop. **Save model** saves immediately. The selected path is shown on the page. A model
must match the current game, car, map and observation configuration.
All three local velocity and g-force components and yaw rate must be present in telemetry. Gear and RPM do not gate observation validity, so stalled-engine readings can still be used. Missing or non-finite gear/RPM readings use neutral gear and zero RPM as policy inputs. Pitch and roll rates are not used or required.

### Recorded annotation training

In **Recorded session**, select saved annotations and choose **Train from annotations**
to teach the policy to imitate the recorded driver. Each epoch makes one shuffled
pass through the eligible training clips. Each clip contains the observation history
for one forecast origin within a saved range. **Recorded batch size** caps the number
of those clips sent to the GPU in one optimizer update. The final batch can be smaller.
**Recorded epochs** sets the number of passes. New models default to 8 clips per batch
and 10 epochs. Each labeled action uses separate
imitation loss terms for throttle, brake, left steering, and right steering.
The opposing terms update the existing signed pedal and steering outputs, so
this change does not require a new model file. Gear still uses its own categorical loss.

Recorded training collects video frames and their timestamp-matched telemetry in one
pass. It runs segmentation and depth on each matched frame and uses the resulting
observations to build the training and validation sets. For each input frame, the
policy forecasts controls and direction starting one replay interval later
(100 ms by default). With default settings the forecast steps span +0.1 s through
+5.1 s relative to the input frame, independently of the live execution clock.
Training and held-out validation use the same future targets. Recorded neutral
frames supply pedal and steering labels, and the next engaged gear can teach a
shift from neutral into forward or reverse. Current controls and measured gear are context.
Unlabeled forecast steps are skipped; plans with no future targets are not used.
The recorded models use a 0.5 segmentation confidence threshold and 518-pixel
depth input, matching the Live Session defaults. Keep those settings when evaluating a policy trained on
recordings. Telemetry-only MPC dynamics training uses the matched telemetry alone.

Live Session recordings save a telemetry row for each video frame at that frame's
presentation timestamp. Keep the video and its telemetry JSONL together when creating
an annotation. Preview, training, and evaluation read the recorded pair directly.

Under **Recorded training settings**, **Sampling weights** guide how labels are
mixed across batches for **Train from annotations** and **Train with SAC**. Set the
percentages to a total of 100% and choose **Save sampling weights**. A weight of zero
excludes that label from these training batches. Each eligible imitation clip appears
once per epoch. Imitation validation uses all eligible clips in the holdout regardless
of label weights.

Training aims to hold out about 20% of the aligned examples for validation. It
prefers whole recordings that don't share video or telemetry with the training set.
If that isn't possible, it uses a chronological split and resets history and plan
targets at the split. Both sets need consecutive aligned samples. The same holdout
is scored after every epoch, without updating the model. The app shows mean absolute
errors for throttle, brake, left, and right separately, plus direction accuracy when
an engaged gear is available. Held-out plan diagnostics report full-plan agreement and
per-step errors and agreement across the forecast horizon.
It saves the checkpoint with the lowest combined normalized error. When resuming,
the starting checkpoint is scored on that same holdout and retained if no epoch
improves it. Stopping never saves an incomplete or worse epoch. This score measures
agreement with recorded controls, not how well the model drives in the simulator.

Use **Count training clips** to count the saved ranges in the selected annotations.
An annotation set to use the full recording counts as one clip.
The label list comes from [`recorded-training-labels.json`](src/data/recorded-training-labels.json).
Labels removed from that list are treated as **Unlabeled** without dropping their clips.
The progress bar switches from recording progress to epoch and batch progress once
updates begin. Checkpoints saved with a batches-per-epoch setting load with their
saved batch size and epoch count and use full passes on the next training run.
Checkpoints from before recorded epochs require a new model.

### Train with SAC from a recorded session

In **Recorded session**, select saved annotations, choose **SAC reinforcement learning**,
then choose **Train with SAC**. Kestrel scores aligned transitions using the model's
reward settings and uses the recorded controls to train the policy's immediate action
and both SAC critics offline.

Each epoch uses every scored transition with a positive **Sampling weight** once.
The weights guide the mix of labels across batches, and **Unlabeled** applies to
transitions from ranges without a recognized label. **Recorded batch size** caps the
number of transitions per update. **Recorded epochs** controls the number of passes.

### Pretrain SAC critics from a recorded session

Create or open a model file, select the saved annotations to replay, then choose
**Pretrain SAC critics**. Kestrel uses the model's reward settings to score transitions
between aligned observations and fits both SAC value estimates to the human driver's
recorded controls. The value targets follow the next recorded human action, never
crossing a clip boundary or a telemetry gap. Car XYZ position is not a model input.

Each epoch of critic pretraining or MPC dynamics training covers the scored
transitions in batches. These modes use **Recorded batch size** and **Recorded epochs**.
Critic pretraining does not use annotation sampling weights or imitation validation.
It leaves the driving policy and its learning-step count unchanged, so a fresh
critic-only checkpoint still needs policy training before it can drive. On completion
the app saves the checkpoint and reports the number of scored transitions, plus the
total and average human reward. **Stop replay** before saving leaves the prior
checkpoint intact. Use the saved checkpoint when starting live SAC training.

### Self-contained model JSON

The settings above are defaults for a new model, defined in
[`driving-model-defaults.json`](src/views/ai-driving-training/driving-model-defaults.json).
Each model file contains `format`, `algorithm`, `configuration`, and `model`.
The desktop dialogs label these files **Kestrel self driving model** and default to
`kestrel-self-driving-model.json`. The `format` is `kestrel-self-driving-model`.
`configuration` owns the ordered input features and their normalization/encodings,
the segmentation/depth feature encoding and projection size,
history feature selection and timing, GRU size and layer normalization,
action plan times, shift timing, exploration and learning parameters, reward
parameters, input freshness limits, checkpoint frequency, and aggression.
`model` owns the game/car/track, per-timestep input count, learning step count,
linear projection weights (`cameraProjectionWeights`: output rows, channel-major
visual feature columns and a final bias),
GRU weights (`gruWeights` with update, reset and candidate row blocks, each with
input, previous hidden state and bias columns), optional GRU normalization scales and
offsets (`gruNormWeights`), the actor output matrix (`outputWeights`),
and the SAC parameters (`sac`), including the online and target critic weights.
If present, `criticPretrainingSteps` counts the recorded samples used to fit the
critics, separately from the policy's learning steps.
An untrained document has `model: null`.
The format and algorithm names identify supported operations; there is no numeric model version.

Training and evaluation reload and validate JSON from the selected file every time
they start. Choose a file before starting training. Observations, memory,
inference, learning and the UI use the saved configuration. Files preserve configuration and weights together;
configuration-only files can also be opened and saved before training. Writes are
serialized and replace the file only after the complete new contents have been written.
The app remembers the selected path while it is running; after restarting, use
**Open model** to select it again. Model files require the desktop app.
Validation checks supported encodings, finite values, resource limits, timing,
feature names/order and the matrix dimensions derived from the configuration.
If your checkpoint predicted individual gears, choose **New model** and retrain.
Checkpoints with speed-dependent centerline sampling require a new model file
because their weights were trained on the old sampling geometry.
Model files must specify `learning.sequenceSeconds`. Training uses the saved duration.

Models are never saved in browser local storage. The old `acla.self-driving.model`,
numbered checkpoints and separate aggression setting are deleted when the training
page loads, without migration or backup. Select **New model** to choose a file and
start again with the default configuration and fresh weights.

## Python environments for desktop scripts

All Electron-only Python entry points live under `src/py-scripts/`. We manage their dependencies with
virtual environments so that development and production builds are reproducible.

| Mode | Virtual environment location | How it is created |
| --- | --- | --- |
| Development | `acla_front/.venv/py-scripts` | `npm run start:electron` (via pre script) or `npm run setup:python -- --mode=dev` |
| Production (packaged app) | `acla_front/.venv/py-scripts-prod` (bundled as `resources/python-env`) | `npm run build:electron` (via pre script) or `npm run setup:python -- --mode=prod` |

The managed environments install everything from `src/py-scripts/requirements.txt`, including
scikit-learn and pandas. Steering wheel output uses the vJoy driver bundled with the Windows installer
and does not require an additional Python package.

### One-command setup

With Node.js, npm and Python installed, run from `acla_front`:

```bash
npm run setup:all
```

This installs Node dependencies (including development/build tools), the desktop
Python packages in `.venv/py-scripts`, and the vision packages from
`scripts/vision-requirements.txt` in a separate `.venv/track-vision` environment.
It also prepares the local vision runtime and downloads/exports the bundled depth
models using that vision environment. The first run requires internet access and
can take several minutes; subsequent runs reuse existing environments and models.

On Windows x64, it downloads and verifies the pinned vJoy installer, then installs
the driver with a Windows administrator prompt. Existing driver/SDK installations
are preserved. Setup waits for installation to finish, reports failures, and tells
you if a restart is needed without restarting Windows automatically. Enable the
device's X/Y/Z axes in **Configure vJoy** and configure simulator bindings as above.
Other operating systems skip the vJoy driver; macOS also skips desktop Python setup.

`setup:all` prepares the development environment. `build:electron` still prepares
the separate production Python environment when packaging the app.

### Individual setup commands

```bash
# Install Node dependencies
npm install

# Prepare the development Python environment (optional – start:electron runs it automatically)
npm run setup:python -- --mode=dev

# Prepare the isolated vision Python environment and depth models
npm run setup:python -- --mode=vision
npm run setup:vision-models
```

> **Tip:** Set `PYTHON=/path/to/python3` if your system Python command is named differently.

### Run the desktop app in development

```bash
npm run start:electron
```

The pre-script will:

1. Create/refresh `.venv/py-scripts`
2. Install every package in `src/py-scripts/requirements.txt`
3. Launch the React dev server and Electron shell

### Build the production bundle

```bash
npm run build:electron
```

This command:

1. Creates/refreshes the production env in `.venv/py-scripts-prod`
2. Installs requirements inside that env
3. Builds the React bundle and packages Electron via `electron-builder`
4. Downloads and verifies the pinned vJoy 2.2.2.0 installer in the Windows
   `beforePack` hook, then includes it and its MIT license in `resources/vjoy`

The Windows installer targets x64, installs for all users, and requests administrator
access to install the driver. End users do not need an internet connection for vJoy
setup. Existing installations with both the driver service and SDK in the standard
location are preserved. Driver failures stop setup with an error and a log at
`%TEMP%\Kestrel-vJoy-setup.log`; restart requests appear on the finish page without
forcing a reboot (silent setup returns 3010). Uninstalling Kestrel leaves the shared
vJoy driver installed. Simulator axis bindings still need to be configured as above.

Use `npm run setup:vjoy` to cache the driver before an offline build. The binary is
git-ignored; every Windows packaging run checks its SHA-256 and fails if it differs
from the pinned release. Direct `electron-builder` invocations use the same hook.

The packaged app ships with the Python runtime under `resources/python-env`. The Electron
main process automatically selects that interpreter; override it with the environment variable
`ACLA_PYTHON_PATH=/absolute/path/to/python` if needed.

### Additional scripts

- `npm run setup:python` — Run the Python environment bootstrap in on-demand mode.
- `npm run electron` — Launch Electron pointing at the compiled build output.

### Live telemetry dataset

[`src/data/live-telemetry-dataset.js`](src/data/live-telemetry-dataset.js) is the
authoritative table of application telemetry fields and value types. `Physics_*`,
`Graphics_*`, and `Static_*` are shared application field groups used across
simulators. Every simulator reader maps its native data to this contract and
must produce rows accepted by the table. Register new fields before emitting them and
document their units and meanings in [`tmp/telemetry-fields.md`](tmp/telemetry-fields.md).
Readers must omit values their simulator cannot supply.

The writer, live view, recorded-file reader, preload bridge, and renderer all
validate against this dataset. Renderer field types also derive from the table.
Rows retain their flat field names and values through recording and upload;
transport metadata stays outside the row. Unknown fields, wrong types, raw SDK
objects, and legacy aliases are rejected. There is no legacy catalog or fallback.

### iRacing live recording

Uploading an iRacing live recording creates one session containing the app's saved
live samples, with `game_recorded_from` set to `iracing_live` and the original session
name. Live-session uploads do not search for, convert, or upload native `.ibt` files.
The app recording is deleted after the upload completes; a failed upload keeps the
local draft available for retry. Existing `iracing` sessions remain supported.

Native `.ibt` files can be opened separately for local recorded-session analysis.
Enable iRacing disk telemetry while driving and exit the car before opening a file
so it is finalized. Conversion runs in a worker, streams bounded
batches through the dedicated
[`IRacingIBTAdapter`](electron/recording/readers/iracing/iracing-ibt-adapter.js), and
preserves the native files. This adapter has its own channel allowlist and coverage
table, reuses the common iRacing mappings, and adds 36 mappings for brake-line
pressure, tire surface temperatures, wheel speed, suspension velocity, ride height,
oil measurements, fuel/manifold pressure, ABS force reduction, and player coordinates/identity. Thirty new shared
Physics fields preserve measurements with different meanings from existing fields;
surface temperatures are separate from core temperatures, and wheel speed is in
m/s rather than rad/s. Additional mappings require matching SDK units in the file.
Player `Lat`/`Lon`/`Alt` are converted through WGS84 Earth-centered coordinates to
track-referenced XYZ in meters: **X east, Y up, Z north**. The origin is the session's
`TrackLatitude`/`TrackLongitude`/`TrackAltitude`, shared across laps and stints.
Only the player's coordinate slot is populated; missing geographic channels or
reference metadata leave position absent. This geographic position frame differs
from the simulator-local frame used by the existing heading and world-velocity fields.
See [recorded-file field units and availability](tmp/telemetry-fields.md#iracing-recorded-file-fields).

On Windows, launch an iRacing session and start recording from the live-session view.
The recorder waits for the simulator while disconnected and resumes when telemetry
returns. It uses the existing managed Python runtime and requires no extra Python
packages or native compilation. The `electron/**/*` and `py-scripts` packaging rules
include the reader, adapter, and capture script in desktop builds.

The capture process follows the [iRacing SDK](https://forums.iracing.com/discussion/62/iracing-sdk)
shared-memory protocol. It opens the map read-only, waits on the SDK event, copies
the newest row, and checks the tick again before accepting the snapshot. Reference
implementation: iRacing-authored [structure definitions](https://github.com/vipoo/irsdk/blob/master/irsdk_defines.h)
and [capture algorithm](https://github.com/vipoo/irsdk/blob/master/irsdk_utils.cpp)
in a public mirror of the official SDK; the official forum requires member access.

Processing runs in four OS processes: SDK capture, reader/adapter, writer, and live
view. `IRacingAdapter.adapt()` in
[`iracing-adapter.js`](electron/recording/readers/iracing/iracing-adapter.js) converts
the data **before** either consumer receives it. Raw SDK names and YAML never enter
saved rows or uploads. `IRACING_FIELD_COVERAGE` accounts for all 270 registered fields;
100 have mappings, conditional on the car/session exposing the required source.
Other fields remain absent under the [standard contract](tmp/telemetry-fields.md).

Conversions include m/s to km/h, kPa to psi, lap seconds to integer milliseconds,
gear indexing (reverse/neutral/first become 0/1/2), normalized steering input,
front brake bias as a fraction, and standard session/flag enums. Session YAML is
parsed only when its SDK update counter changes. Metadata resets on reconnect.
Physics is omitted outside the cockpit and during replay to avoid recording stale
or spectator data as driver input. Cold pit tire measurements are not live tire
pressure/core temperature; SDK repair time is not body damage. Live world positions
and other channels without equivalent standard semantics remain absent.

The additional mappings cover body acceleration, local and world velocity, angular velocity,
orientation, fitted tire compound, fuel consumption and remaining laps, completed
sector times, on-track relative gaps, and distance traveled. Motion units, axis/sign
conventions, and calculation/reset rules are in
[`tmp/telemetry-fields.md`](tmp/telemetry-fields.md#motion-and-calculated-fields).
Sector and gap values are interpolated estimates. Fuel averages require a complete
observed non-pit lap and confirmed non-electric metadata. Stint distance and used
fuel require an observed stationary pit start or refuel; joining mid-stint leaves
these totals absent. Missing data, towing, replay, session/driver changes, and gaps
over one second invalidate history. Relative history is bounded to 180 seconds.
The motion basis is covered by synthetic conversion tests; controlled ACC/iRacing
captures are still needed to validate physical signs and gravity behavior across
simulators. Mapping counts do not establish per-car live availability.

There is one outstanding capture request and at most 120 unacknowledged frames per
consumer. The writer acknowledges after disk commit; the view acknowledges after
delivery. Capture pauses when either consumer falls behind and reports an error if
it remains stalled for five seconds. IRSDK exposes the latest few ticks, not a durable
history: slow consumers can therefore cause missed SDK ticks. This bounds recorder
memory rather than promising lossless capture under arbitrary load. Game FPS impact
still needs measurement with iRacing running on the target machine.

Recorder checks:

```bash
python -m unittest discover -s src/py-scripts/tests -p test_iracing_sdk.py -v
node node_modules/react-scripts/bin/react-scripts.js test --watchAll=false --runInBand --runTestsByPath src/common/__tests__/iracing-mappings.test.js src/common/__tests__/iracing-recording.test.js src/common/__tests__/live-telemetry-dataset.test.js src/common/__tests__/recording-architecture.test.js
```

### Troubleshooting

- Delete `acla_front/.venv/` and re-run `npm run setup:python -- --mode=dev` if packages become inconsistent.
