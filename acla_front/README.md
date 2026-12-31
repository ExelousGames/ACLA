# Kestrel Motorsport Analyst and web frontend

Run `npm run start:electron` from `acla_front` to launch Analyst on port 3000.
The desktop tabs are Live Session, AI Self-Driving, Analysis and User Summary.
The web app keeps Analysis, User Summary and Circuit Maps.

[Kestrel Motorsport Pit House](../acla_pit_house/README.md) is a separate project
for recording, AI Self-Driving Training and Circuit Maps. Both apps use the same
accounts and backend. Each keeps its own sign-in, local drafts and model cache.

### Record, train and run a model

1. In either desktop app, share the game screen in **Live Session** before
   **Start Recording**. Stop recording and choose **Show local video**. Copy
   the MP4 and matching JSONL to your training folder **before uploading or
   discarding the session**. Both actions remove the local originals.
2. In Pit House, save the matching map in **Circuit Maps**. Open **AI Self-Driving
   Training**, select the working folder, [label and train on the clips](#train-full-plans-from-a-recorded-session)
   and save the model JSON.
3. After training finishes, use **AI Self-Driving → Open model** in Analyst to
   select that JSON. Avoid saving changes to the same file from both apps at once.
   **Run trained model** and **Run with random exploration** both keep the
   weights fixed. **New model** also supports exploration before training.

## Prerequisites

- Node.js 18+
- npm 9+
- Python 3.10 or 3.11 (system interpreter used to create virtual environments;
  the pinned desktop NumPy packages require Python below 3.12)

## Assetto Corsa live recording

On Windows, enter a driving session in the original **Assetto Corsa**. In the
desktop app, open **Live Session**, choose **Start New Session**, then **Start
Recording**. Share the game screen before recording if you want a paired video.
Choose **Stop Recording** before leaving the track to review or upload the session.

The reader opens AC's shared memory read-only using the existing desktop Python
runtime. No game plugin or UDP configuration is needed. It waits up to five
seconds for live telemetry. Pause and replay suspend driver samples. Leaving the
session or switching cars or layouts ends the recording.

Recordings include the player's controls, motion, wheel data, lap times, track
layout and car model. AC supplies only the player's position and no elapsed
session clock. The recorder uses its own elapsed time for playback. Live circuit
maps and opponent timing are unavailable for AC.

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

In Pit House, **AI Self-Driving Training** opens on **Recorded session**. Record a video and
its telemetry in Live Session, [label the clips and train a model](#train-full-plans-from-a-recorded-session),
then evaluate it on held-out clips. All learning uses recordings. No virtual
controller or running simulator is needed for training.

Open **AI Self-Driving** in Analyst or select **Live Session** on the Pit House training page to drive manually, evaluate a saved
model or collect examples with random exploration. Live runs keep model weights
fixed. For AI driving, start live telemetry, add **Live Map**
with a matching reference lap and enable screen capture in **Track Vision**.
Kestrel uses the published multilayer segmentation set and relative depth.
The car's world XYZ coordinates and the Track Vision position model are excluded
from the policy and critics. Live Session stays mounted when switching tabs.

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
for AI driving and controller takeover during live driving. Restore your normal controls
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
   in the live driving controls. In **Options → Controls → Wheel**, load the displayed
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
the simulator's input meters before live driving. Controller takeover can relay physical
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
Takeover arms automatically when the mapped steering, throttle and brake are detected.
While AI is driving, movement on any of those controls hands over to you on the next
controller sample. **Enable take over** only arms or disarms this behavior; clicking it
doesn't switch drivers. To return control to AI, use **Return to AI** on screen or map
an optional **Return to AI** button for use while the simulator has focus. The previous
combined Take over / Return to AI binding now only returns control to AI.
Check the live axis values, invert pedals if they read 1 at rest, and calibrate ranges in
Windows controller settings. Mappings save locally. Connect the shared vJoy output and
choose **Start human driving** to drive without a model, telemetry or screen capture.

Steering passes through linearly with no dead zone. Each fresh paddle pull produces
a separate shift press with no cooldown, including rapid repeated or alternating shifts.

Takeover keeps you in control of steering, both pedals and shifts. **Run trained
model** and **Run with random exploration** keep updating the full plan in the
background, including when you start either mode while driving manually.
Use **Return to AI** when ready. With valid, matching observations, AI picks up
the step due on the current plan as soon as vJoy releases the human controls.
Release a held steering or pedal input after returning to AI before using that axis
to take over again. A blocked return press is consumed; release and press again when
AI is ready. Recovery of missing observations never transfers ownership automatically.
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
`DrivingTrainingLoop` keeps the plan clock and frame history running across
handoffs. Human controls update between camera frames. After vJoy acknowledges
neutral, the loop samples the plan using the original capture time and forecast
lead. In Analyst, live driving runs the full plan without scoring telemetry or
calculating a proposed plan score. Reverse exploration still checks for a
blocked car so it can back up.

Disconnecting any mapped device while takeover is enabled stops the session,
even if AI currently owns the controls. A reported pause, missing capture or invalid
input while AI is driving neutralizes vJoy controls and triggers automatic retries.
If the feed stalls while still reporting a valid live pair, the controller keeps
applying the selected plan until a replacement or interruption. During human control,
missing or mismatched AI observations still allow physical input to drive vJoy. Returning to AI
requires valid observations and an explicit handoff. Stop, Escape in the app and
disconnect release both sources. Calibration tests are exclusive and cannot run
during either human or AI driving.

### Run a trained model

Start a simulator practice session with automatic gears enabled and both shift
buttons bound. Share the game window in Live Session and enable Track Vision
segmentation and depth. In the training page, switch to **Live Session**, use
**Open model** to load a trained checkpoint, connect vJoy and choose **Run
trained model**. The policy
outputs one continuous throttle/brake value from −1 (full brake), through 0 (both
pedals released), to 1 (full throttle), plus steering and a driving direction.
The direction is reverse (−1) or forward (1). Neutral (0) is a measured gearbox state.
Positive pedal values apply throttle and negative values apply
brake, so AI output never presses both pedals together. Recorded actions
encode an applied brake as negative brake input, use throttle when brake is released,
and label all engaged forward gears as forward (1) and reverse as −1.
Repositioning and restarting laps are not automated.
**Run trained model** uses deterministic inference without updating weights.

To collect a wider range of driving examples, start a recording in Live Session
and choose **Run with random exploration** on the training page. Kestrel adapts
[GT Sophy's per-car sampling](https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/nature22.pdf#page=23)
to one active simulator car at a time. Each plan gets independent draws for
signed throttle/brake and steering at every step, even when plans overlap.

- **Before training**, a temporary policy samples both axes uniformly over
  their full range. Full braking, full acceleration and sharp turns are all
  possible. Stopping discards the temporary policy. The model file stays empty.
- **After training**, each draw uses the model's predicted mean and spread
  for that step. Train with **QR-SAC** to learn how the spread varies with
  the car and driving conditions. Imitation and IQL preserve any existing
  spread weights. With no learned spread, each axis uses its configured strength.

Live runs keep the weights fixed. Stop the recording and label the clips
**Success** or **Failed** before training. You can also train directly from
existing clips without a warm-up drive.

In **Random exploration settings**, the throttle/brake and steering sliders
scale the trained model's variation and the samples used in recorded QR-SAC.
Uniform warm-up draws ignore these two sliders. The throttle speed limit
still caps extra throttle in both cases.
If enabled, **Reverse exploration** interrupts the plan when the car is blocked
in forward gear. It uses its own reverse duration, then starts a new plan interval.
Kestrel samples forward or reverse separately. **Direction exploration** sets
the temperature for these probabilities during exploration, QR-SAC and IQL.
Direction duration, speed limit and reverse recovery apply only to live exploration.

The live controller executes the timed plan on the control timer.
By default, 51 samples span five seconds at 100 ms spacing. When a plan is ready,
the live controller counts elapsed time from the RGB capture, accounting for the
forecast lead used in recorded training. It starts at the step due at that time.
If the entire forecast has elapsed, the controller uses the final step.
**Run trained model** interpolates steering and signed throttle/brake between
samples every 20 ms (or faster if the configured control interval is shorter).
Pedal transitions pass through zero. **Run with random exploration** holds
each sampled pedal and steering command for one plan step, normally 100 ms
from controller acknowledgement. Each step has two continuous controls and
two direction logits, one for reverse and one for forward.
The current plan continues while the next prediction runs. **Plan swap interval (s)**
under **Live plan settings** applies to both **Run trained model** and
**Run with random exploration**. For example, `4` keeps the same plan in the table
for four seconds as the controller follows its steps, then switches to the newest completed plan.
The first plan starts immediately. Each interval starts when the controller
acknowledges the new plan's first command or, during human control, when the
new plan becomes active. A handoff keeps the same interval. If no replacement is ready when the
interval ends, the current plan continues until one is ready. Each swap uses
the step due at that moment. The interval can be as long as the model's plan
(five seconds by default).

An interval of `0` (the default) turns off timed swaps. Random exploration then
uses the newest completed forecast after the current sampled command finishes.
A positive swap interval takes precedence over that hold. **Run trained model** uses **Plan difference tolerance**
with this interval. Its default of `0` uses each valid new plan.
With a positive tolerance, the current
plan can continue for up to four seconds if the pending direction changes agree in order
and the average absolute differences for steering and signed pedal are each below
the tolerance. The control comparison aligns the plans by elapsed time. Set the
tolerance to `0.4` to restore the previous threshold. A late control tick skips
expired steps. After the final step, the AI keeps its pedals, steering and direction
until the next plan or input interruption.

Any engaged forward gear satisfies a forward command. A reverse request can
trigger a shift-down pulse from any forward gear or neutral. The controller
continues downshifting while the plan requests reverse. It uses the shift-up
binding to select forward from reverse or neutral. Each new pulse requires
a gear reading newer than the preceding pulse.
The controller waits before retrying missed shifts and during brief neutral readings
from automatic forward shifts.
Each pulse releases automatically, including between camera frames.

The observation includes car-local velocity XYZ (m/s), speed (km/h), game/car/map
category encodings,
yaw rate (rad/s, normalized by π and clamped to ±1), g-force XYZ
(in g, divided by `gForceScale`, default 5, and clamped to ±1), current
steering/pedals, current gear, engine RPM, map centerline offsets, aggression, and
all segmentation layers and relative depth from the same frame. Live Session
uses Track Vision for these inputs. Recorded video uses independent segmentation
and depth models with the same published layer set and feature encoder.
The centerline input uses 50 samples behind and 50 ahead. Kestrel anchors the
window at capture-time lap progress and samples every 5 m along the 3D centerline,
spanning 250 m each way and wrapping at start/finish. The model receives relative
XYZ offsets from the centerline at the anchor. The AI observation inputs panel
displays a map of the sampled centerline.
G-force retains the telemetry adapter's axis order, signs and gravity contribution.
The current frame and each of the three preceding frames supply the same inputs.
Each step pairs segmentation and depth with the telemetry, lap progress,
centerline and speed targets for that capture.
The policy uses one **64 × 36 mask-coverage grid** per class in the loaded segmentation
set, in manifest layer order and then class-ID order, followed by a mean relative depth
grid (unitless). Road-surface and driving-use predictions (such as asphalt and directly
drivable) can overlap; each class keeps its own grid. Pooling excludes the models'
letterbox padding. Kestrel saves the ordered class list with its weights and requires
the same list for training and inference.
Eight learned 4 × 4 filters with stride 4 and tanh activation produce eight 16 × 9 feature
maps per frame. A learned dense projection compresses those maps to 256 visual features
by default. The segmentation and depth networks supply the policy's visual inputs and run
with frozen weights during driving training. Live driving waits for a complete capture with
all segmentation layers and relative depth.

A 128-unit GRU processes the observation sequence from oldest to newest, starting
from zero hidden state for every prediction. Recorded QR-SAC and IQL backpropagate
through the sequence, updating the convolution, projection and GRU parameters.
WebGPU runs the encoder, actor, critics, gradient calculations and
weight updates. The CPU supplies aligned measurements and discounted rewards.
Weights, activations and training predictions stay on the GPU. Control decisions
read the small action/value output.
Repeated perception frames share the encoded features within a decision.
Sequence training replays stored feature grids using that batch's encoder weights.
Saving the model reads the current trained weights back after the entire training tick.
Driving model training and inference require WebGPU and report an error if it is unavailable.
Human driving is available without WebGPU.
Run `npx electron scripts/check-driving-gpu.cjs` for real-GPU
gradient checks using finite differences, readback checks and a full training-tick
benchmark, without connecting to simulator controls.

One model can train and run across multiple games, cars and maps. Game/car/map values
are observation features; the checkpoint's `model.context` records where the model was
created and does not restrict reuse. Existing compatible model files keep their learned
weights. Stop the current episode after switching combinations, prepare fresh telemetry,
Track Vision outputs and a matching Live Map reference lap, then restart evaluation
with the same model file. Input layout and encoding must match the saved configuration.
Choose **New model** to retrain policies that used vision-only history or predate
layered segmentation. Blank model files upgrade automatically. Prepared clips
that contain the original telemetry can be reused. Rebuild older sample archives
that lack telemetry for previous frames by selecting the original annotations
and choosing **Prepare samples**.

Live driving uses the current Track Vision frame and the three immediately preceding
frames in capture order, oldest first. AI controls stay neutral while this sequence fills.
Recorded policy training uses the same sequence of three consecutive recorded frames and the current frame for each policy input.
All frames use the same visual encoder. Invalid inputs, a session or
reference change, or backwards timestamps interrupt the sequence. Slow consecutive
captures preserve the frame history and current plan.
Heading, pitch and roll angles are not required for training or used as policy features.
Track Vision takes a telemetry snapshot when it captures each RGB frame.
Kestrel uses that snapshot with the segmentation and depth from the same frame.
Input profiling reports the delays. Live evaluation accepts matching
pairs regardless of processing time. New policies have a 128-unit GRU,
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
Aggression is a policy input.

#### Recorded-session rewards and control costs

QR-SAC and IQL use reference and target speeds to score recorded driving.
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

The speed term is `−timingWeight × integratedGap`. At a weight of 0.005,
a 20 km/h gap held for 0.2 seconds costs 0.02 points. Forward progress on track
earns 0.2 on-track points over the same interval.

**Steering-change penalty** charges the preceding movement when the wheel reverses
direction or starts moving after a pause. Steering through center in the same
direction counts as one movement. The penalty uses the squared distance the wheel moved.

**Pedal-change penalty** uses one signed value from full brake through neutral to full
throttle. Holding that value or moving it in one direction costs zero, even through
neutral. A reversal is free unless it happens less than 500 ms after the previous
reversal. A rapid repeat charges the preceding movement once. The cost sums its
squared changes, each scaled by `100 ms / elapsedMs`.

Both movement weights are 0.05.

**Reverse request penalty** costs 1 point per second while the AI requests
reverse in second gear or higher. For example, 200 ms in third gear costs
0.2 points. The cost stops in first, neutral or reverse, when the AI requests
forward, or when the gear reading becomes unavailable.

In recorded evaluation, **Proposed plan score** discounts these costs across the full plan. Kestrel
predicts direction only, so this estimate uses the starting gear throughout.
Recorded QR-SAC and IQL training use the gear measured at the start of each
interval to weight the actor's probability of requesting reverse. Control
costs are deducted once from the actor objective and stay out of critic targets.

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
not affect the measured rate.

**Forward/backward blocking penalty** can start after a speed that rounds to 0.0 km/h
in the last 500 ms while measured speed stays below 5 km/h and throttle stays above 5%.
Once active, it can continue through rebounds above 5 km/h. Recovery
requires 500 ms of continuous longitudinal movement in the direction of the measured
gear. Steady or decreasing speed qualifies while the car is moving in that direction.
Releasing the throttle ends the penalty. Scoring pauses if gear telemetry is unavailable.
A measured shift between forward and reverse gives the car 500 ms of grace before the
penalty can start again.

**Impact penalty** compares horizontal local velocity between consecutive
recorded samples 20–500 ms apart.
A shared elliptical allowance combines ordinary
acceleration/braking up to 2.5 g with steering-related sideslip. The full horizontal
velocity change is scored against that allowance, with velocity noise removed once,
so diagonal jolts do not disappear into separate speed and direction allowances.
Smaller excess impulses now reach the
50% confidence threshold sooner; confidence is heuristic, not a collision probability.
At every speed, speed loss with the brake below 5% uses a 3 m/s² coasting allowance
and a more sensitive impulse score. With steering also below 5%, this score combines
speed loss and sideways deflection to detect glancing impacts. Acceleration adds no
extra evidence to that score. The calculation uses brake and steering inputs
from both ends of the interval.
Missing telemetry, session changes and pauses do not create synthetic impacts.
Detected impacts subtract `5 × confidence × severity`, with severity reaching 1 at
10 m/s of excess velocity change. Vertical bumps and car damage telemetry are excluded;
spins and extreme braking can still resemble impacts.
**Off-track penalty** subtracts `5 × telemetrySeconds` when the current image's paired
telemetry is off track. iRacing uses `Graphics_player_track_surface === 0` (`irsdk_OffTrack`);
pit states are not off track, and missing/invalid or not-in-world values are unavailable.
ACC checks all four tyre contact points against the matching circuit map's left and right
boundaries in adapter X/Y coordinates. The penalty applies only when all four tyres
are outside; touching a boundary counts as on track. Missing tyre coordinates, missing
or mismatched maps, and unusable boundary sections leave this penalty unavailable.
Boundary interpolation handles start/finish wrapping but does not bridge gaps larger
than 2% of a lap.
The penalty scales with elapsed telemetry time, including while stationary, and does
not add policy inputs or change the saved model format.
**On-track reward** adds `1 × telemetrySeconds` when the same detection confirms the
car is on track, moving forward in a non-reverse gear, and making forward lap-position
progress. It scales with telemetry time so additional samples do not earn extra credit.

The recorded reward combines acceleration/deceleration timing, normalized-position
progress, on-track reward, and the off-track, impact and blocking penalties.
Kestrel caps each interval's total at ±10. Yaw rate remains a policy input and
incurs no instability penalty. New policies start untrained.

Gaps, session changes and large jumps in lap progress end the current
recorded return. In live driving, invalid inputs release controls until fresh
observations match the model, session and reference. **Stop** and Escape in
the app release controls. Escape is not a global simulator hotkey.

All three local velocity and g-force components and yaw rate must be present in telemetry. Gear and RPM do not gate observation validity, so stalled-engine readings can still be used. Missing or non-finite gear/RPM readings use neutral gear and zero RPM as policy inputs. Pitch and roll rates are not used or required.

### Train full plans from a recorded session

1. In **Recorded session**, choose the **Working folder** with your video
   and telemetry JSONL. Set a start and end for each clip. In the **New range**
   row of **Clip labels**, choose up to one value each for **Corner type**,
   **Corner angle** and **Action**, then set **Clip outcome** to **Success**
   or **Failed**. Leave any unknown fields unspecified. Click **Add range** for
   each clip or **Update range** after editing one. Save the annotation and
   select it for training. Annotations without ranges contribute no clips.
2. Choose **New model** and a JSON path for fresh weights, or **Open model**
   to continue a saved run. Under **Recorded training settings**, choose a
   **Recorded training method**. **Imitation learning** copies successful
   demonstrations. **QR-SAC** learns from the driving rewards and penalties
   calculated from recorded telemetry. **Combined plan and per-step IQL**
   uses the same rewards to learn the value of recorded plans and individual steps.
   For QR-SAC or IQL, edit either outcome percentage and choose **Save outcome mix**.
   The other percentage adjusts automatically.
3. Set **Extraction workers** to choose how many recordings to process at once.
   The app remembers this setting on this computer. The default is 2,
   with a range of 1 to 8.
   Each worker loads its own segmentation and depth models. Use fewer workers
   to reduce GPU memory use.
4. Click **Start**. Kestrel checks the working folder for saved sessions and
   extracts sessions without a usable saved file or with changed ranges, labels or outcomes.
   Each completed session has its own
   file in `prepared-driving-samples` with telemetry, frames, segmentation and
   depth. If you stop, the next run reuses completed sessions. Training includes
   previously saved sessions even when their original files are no longer in
   the folder. Uncheck an annotation to exclude it without deleting its file.
   A small index stores the training and evaluation split across the included
   sessions. Kestrel updates the split when the dataset changes. The first run
   with an older session index also rebuilds the split to cover unspecified
   labels, reusing the saved frames.
5. **Label balance** groups training samples by **Corner type**, **Corner angle**,
   **Action** and **Clip outcome**. The totals count each distinct clip and each
   plan once, before repeated draws. Each plan appears once in each category.
   For example, a successful Hairpin with an Overtake and no corner angle counts
   toward **Hairpin**, **Unspecified corner angle**, **Overtake** and **Success**.
   **Eligible** counts plans that pass the training method, outcome mix and all
   three maneuver weights.

   **Missing** means an enabled label has no samples in the training split.
   **Filtered** means it has samples but none are eligible. **Low** means its
   eligible count is below half the largest count in the same category.
   Each **Unspecified** maneuver label participates in these checks within
   its own category. Zero-weight labels and excluded outcomes do not trigger
   warnings. For older data with no outcomes, the default mix shows
   **Unspecified** counts and marks Success and Failed as **Unused**.
   The warning check leaves sampling and training unchanged.
6. Kestrel trains with the selected method, saves after each completed epoch and evaluates
   the full plans when separate held-out footage is available. Stopping during
   an epoch preserves the last completed checkpoint.

Use **Prepare samples** to extract missing sessions and rebuild the split without
training, even before choosing a model. Both **Start** and **Prepare samples**
reuse the saved data when the selected ranges, labels and outcomes match.
Changes to the source video or telemetry alone do not refresh the saved data.
The training seed controls each new split and the order of training batches.
Reselect the working folder to pick up new recordings.
An older single-file archive remains usable on its own. The first run with its
original annotations extracts them once to create the individual session files.

Live Session pairs each saved video frame with one unique telemetry reading. It
skips frames without a reading within 50 ms of capture and preserves elapsed time
across gaps. The recorder checks every MP4 presentation timestamp against the
committed JSONL rows before making the video available. If the check fails, the
telemetry file remains available and the app discards the incomplete video.
Keep the video and its telemetry JSONL together when creating an annotation.
Preview and sample preparation read the recorded pair directly.
Training and evaluation align the prepared video and telemetry every 100 ms and start
a new plan at each aligned frame where the window fits. Each model input
uses the current frame and the three immediately preceding source frames. Each
source frame uses its own paired telemetry, even between 100 ms plan starts.

During **Prepare training data**, Kestrel fills missing 100 ms training targets
between two readings in the same training range. It smoothly interpolates signed
pedal, steering, speed and local velocity and keeps the last measured gear.
The readings must be within `runtime.maxTransitionSeconds` (1.5 s by default)
and `runtime.maxPositionJump` (0.1 lap by default). A pause, a session change
or the end of a clip stops the plan. The fill runs in memory each time you
choose **Start**. Saved recordings, camera history and held-out measurements
stay unchanged.

The recorded models use a 0.5
segmentation confidence threshold and 518-pixel depth input, matching the Live
Session defaults. The car's world XYZ coordinates are excluded from model inputs.

The head directly predicts one 51-step plan, from +0.1 s through +5.1 s relative to
the input frame at the default timing. Short clips contribute only the consecutive
steps covered by the recording. Held-out evaluation reports mean pedal, steering and speed
error across every step of plans with full forecast coverage. It reports the
differences from failed driving separately so matching a failed maneuver
cannot improve the error reported for successful examples.

#### Outcome mix and label weights

For QR-SAC and IQL, **Success** and **Failed** control only how often clips are sampled.
Relabeling the same driving leaves its reward, penalties and discount unchanged.
The default mix is 50% success and 50% failed. Use whole percentages from 0 to
100. If only one outcome is available, give it 100%.
A requested outcome with no eligible training clips blocks training
until you adjust the mix or prepare more footage. When outcomes are present,
clips with an unspecified outcome are excluded. Older datasets with no outcomes can still train
at the default mix. Imitation learning uses
successful clips and ignores the saved outcome mix. If the entire training set
has no outcome labels, imitation learning treats it as demonstration footage.

An epoch draws as many plan windows as there are eligible training windows.
Percentages control draws from each outcome, independent of clip length.
Outcome rounding carries across batches and epochs.

**Sampling weights** are multipliers from 0 to 100. New models start at 1× for
every label. Within each outcome, each eligible plan gets the product of its
three maneuver weights. Blank fields use **Unspecified corner type**,
**Unspecified corner angle** or **Unspecified action** independently.
For example, Hairpin at 2×, Unspecified corner angle at 0.5× and Overtake at
3× give a plan 3× the weight of a plan with neutral labels.
Zero excludes any clip carrying that label. Setting every weight in one
category to zero excludes all plans. Kestrel shuffles clips within each
combination and can repeat windows to reach the requested mix.
Select **Save sampling weights** to apply the changes. New models default to 10 epochs.

Older single labels migrate into their matching category when opened. The next
annotation save writes the grouped fields. Existing outcomes, clip times and
unrelated categories are preserved. Prepared clips with the same labels can
be reused directly. Models with a single **Unlabeled** multiplier keep their
named weights and start the three new weights at 1×. Review these settings
if you previously excluded fully blank clips. Older action-only percentage
settings assign the unrecognized and unlabeled share to **Unspecified action**.
Use **Reset all to 1×** and **Save sampling weights** for a neutral starting point.

**Recorded batch size** sets the number of samples per weight update (default
8). **GPU batch size** sets how many of those samples WebGPU processes together
(default 1). Both settings accept whole numbers from 1 to 256 and are saved
with the model. For example, with a recorded batch of 8 and a GPU batch of 3,
the GPU processes 3, 3 and 2 samples, then applies one update using all 8.
The last update of an epoch uses the remaining samples. A larger GPU batch
uses more GPU memory and never crosses an update boundary. IQL can split GPU
batches further to keep its projections within the device's buffer limit.

Use **Count training clips** to count the saved ranges in the selected annotations.
A clip with an unrecognized legacy label counts as unspecified in all three maneuver
categories. Available labels are listed in
[`recorded-training-labels.json`](src/data/recorded-training-labels.json).

The training panel shows the current stage, with recording progress during sample
preparation and epoch and batch progress during training.

Preparation aims to hold out about 20% of recorded time and include every recorded
maneuver label in evaluation, including the three distinct **Unspecified** labels.
It prefers separate recordings and complete forecasts.
To cover more labels it can reserve disjoint ranges within a recording or split a
long clip in time. Overlapping clips that share video or telemetry use the same
partition at each timestamp. Training and evaluation build their histories and
targets entirely within their own partitions.

Kestrel keeps usable footage for each label and outcome in training. A single
short clip may therefore stay entirely in training. The evaluation summary lists
labels with no aligned plans and labels with only partial forecasts. Only complete
forecasts contribute to the reported errors. **Prepare samples** rebuilds the split.
**Start** reuses the split once the session index is current. Standalone
legacy archives keep their saved split. For an independent comparison after
changing the split, train a fresh model so it has never seen the new holdout.
Choose **Evaluate clips** to run evaluation on its own with the saved model and
held-out split. Select a clip and a plan issue time to see predicted and recorded
pedal, steering, speed, and car-local velocity across the forecast. Expand the action
plan to view the exact values for each step. Short clips may only cover part of the
forecast. Plots show gaps where recorded measurements are unavailable.

Each completed evaluation, whether started automatically after training or with
**Evaluate clips**, saves a new JSON report beside the model. For `model.json`,
look for `model.validation-<UTC timestamp>-<unique ID>.json`. **Clip evaluation**
shows the full path. Earlier reports stay in the folder.

The report includes the model name, training step count, forecast times, summary,
and full-plan metrics by outcome. Each entry in `plans` links to a clip in
`clips` by `clipId` and includes the predicted steps, available measurements,
and plan score when available. Kestrel writes one plan at a time and loads only
the selected plan for the charts. A failed or stopped evaluation leaves the
saved model and earlier reports intact.

For evaluation plots only, Kestrel calculates recorded car-local velocity from consecutive recorded player
positions and the car’s orientation. ACC has the required trajectory and orientation
fields. Existing iRacing recordings and prepared samples without compatible trajectory
data can still be evaluated for pedal, steering, and speed.

#### Recorded imitation learning

Imitation learning fits the recorded pedal, steering, direction, speed and
car-local velocity at every prepared step of the plan. It uses
`learning.demonstrationRate` for supervised updates. It skips reward calculations,
next-state sampling and critic updates. A new model learns the visual encoder
and driving outputs together. When continuing a trained checkpoint, imitation
updates the output layers while preserving the learned encoder.

#### Finite-horizon rewards for QR-SAC and IQL

Each training sample starts at the current observation and ends at its last
prepared plan step, even when the recording continues. The whole-plan target
sums the driving scores through that step, including intermediate telemetry,
with each score capped at ±10 and discounted by elapsed time. An unfilled gap,
clip end or partition boundary can shorten the plan.

Only steps with another target in the same sample use a continuation
value. The last step earns its full interval reward. Neither the last step nor
the whole plan adds any value from a new plan at the endpoint.

#### Recorded QR-SAC

This is an offline adaptation of [Sony AI’s published GT Sophy QR-SAC method](https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/nature22.pdf#page=8).
Kestrel trains one pair of critics for the full plan and a separate pair for
each step. All pairs use the same encoded observation. Each step pair sees
only the controls through its step and has its own hidden layer (up to 16
units), 32 return quantiles per critic and slowly updated target networks.
The full-plan pair sees all measured controls and uses the configured hidden
width. Each pair trains with pairwise quantile Huber loss.

Each step target starts with its own interval's discounted scores. For an
interior step, the next step's target critics evaluate the recorded controls
so far followed by the next sampled policy action, using the original
observation. The discounted continuation uses the entire distribution from
the target critic with the lower mean and the sampled action's entropy.

The actor optimizes the lower mean of each online pair for its sampled
controls, plus an entropy bonus averaged over the plan horizon. Each action
receives feedback from the plan and every measured prefix containing that
action. The actor and critic objectives give half the weight to the plan
and split the other half evenly across all configured steps. Short windows
skip unmeasured steps without increasing the weight of earlier steps.
For each step the actor projects the current GRU state into separate means and
log standard deviations for steering and signed pedal. This includes the
current car's encoded features when enabled. Following
[GT Sophy's action distribution](https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/nature22.pdf#page=7),
both training and live exploration sample independent Gaussian values and
apply `tanh`. Each slider scales the standard deviation relative to 0.05.
The resulting log standard deviation is bounded to [−20, 2]. The direction
uses a separate categorical distribution. Control updates include the critic
values, entropy and calculated control costs.
The motion forecast still learns measured speed and car-local velocity at every
available step. Outcome labels stay out of the model inputs. Adam uses
`learning.actorRate` for the policy and `learning.criticRate` for the critics,
encoder and motion forecast.

#### Combined plan and per-step IQL

Kestrel uses the critic and value updates from [Implicit Q-Learning](https://arxiv.org/abs/2110.06169)
with its existing actor objective. Two critics learn from recorded controls
and rewards. A value network fits the 0.7 expectile of the lower target
critic score for the plan and each measured step. The plan value uses the
starting observation. Each step value also uses the recorded controls
preceding that step. Training requires no random action plans.

Each interior step target adds its interval reward to the discounted value
of the next measured step. The value network uses the starting observation
and the recorded controls through the current step.

The actor maximizes the lower online critic score for its own plan and each
of its prefixes, less the calculated control costs. The actor and critics give
half the weight to the plan and
divide the other half equally across the configured steps. Short clips only
contribute measured steps, with the same weight per step. Kestrel still
predicts all 51 steps at the default timing. The motion forecast learns speed
and car-local velocity across the plan.

Training uses forward and reverse probabilities at `learning.shiftTemperature`.
Inference chooses the more probable direction. IQL keeps QR-SAC exploration
parameters unchanged. Adam uses `learning.actorRate` for the controls and
`learning.criticRate` for the critics, value network, encoder and motion forecast. Control
updates use only the actor objective and are independent of `learning.demonstrationRate`.

### Model JSON

Kestrel uses the same driving rewards and penalties for all models.
The app defines these values in
[`driving-reward-settings.ts`](src/views/ai-driving-training/driving-reward-settings.ts).
Opening a compatible older model ignores its scoring settings. Saving it omits
`configuration.reward` and `configuration.learning.cqlAlpha` and preserves the learned weights.

The defaults for a new model are defined in
[`driving-model-defaults.json`](src/views/ai-driving-training/driving-model-defaults.json).
Each model file contains `format`, `algorithm`, `configuration`, and `model`.
The desktop dialogs label these files **Kestrel self driving model** and default to
`kestrel-self-driving-model.json`. The `format` is `kestrel-self-driving-model`.
`configuration` owns the ordered input features and their normalization/encodings,
the ordered segmentation labels, vision feature encoding and projection size,
the consecutive-frame input encoding, GRU size and layer normalization,
action plan times, shift timing, exploration and learning parameters,
transition limits, outcome percentage (`recordedSuccessPercent`), and aggression.
The saved `telemetryMaxAgeMs` and `visionMaxAgeMs` fields remain compatible with
existing checkpoints. Neither field limits live inputs.
`model` owns the game/car/track, per-timestep input count, learning step count,
convolution weights (`cameraConvolutionWeights`: one row per filter, with channel-major
kernel values and a final bias), dense projection weights (`cameraProjectionWeights`:
one row per output, with filter-major activation values and a final bias),
GRU weights (`gruWeights` with update, reset and candidate row blocks, each with
input, previous hidden state and bias columns), optional GRU normalization scales and
offsets (`gruNormWeights`) and full-plan control weights (`outputWeights`).
The checkpoint records the last completed training method. Reopening a file
selects that method. Changing the selector leaves the trained weights untouched
until you start training. Imitation checkpoints use `algorithm: "direct-imitation"`.
After a switch from QR-SAC to imitation or IQL, `model.retainedQrCritics` marks the
saved quantile critics so you can resume QR-SAC later.
IQL checkpoints use `algorithm: "iql"`. The `model.iql` field stores both Q
networks, their slowly updated targets and the value network. Switching to
another recorded method preserves these weights. Older CQL checkpoints open
with IQL selected. Kestrel preserves the learned weights, initializes the
value network from a copy of the first target critic and writes the IQL
format on the next save.
Recorded QR-SAC checkpoints use `algorithm: "qr-sac"` and store motion weights
(`recordedMotionWeights`), target scales (`recordedPlanCalibration`), both
online and target quantile critics, the target encoder and policy log spreads
(`sac`). The per-step biases in `sac.logStds` and optional GRU projection
`sac.logStdWeights` follow pedal, steering order. Older checkpoints start
with a zero projection and can learn it by resuming QR-SAC. Opening an older
file drops the obsolete pedal and steering noise durations.
Each critic row stores the whole-plan network followed by the step
networks in time order. Older QR-SAC files retain their whole-plan weights
and gain the step networks when the next QR-SAC batch commits. Older compatible
`soft-actor-critic` and `direct-imitation` files can still be opened. Their
scalar critics are replaced when the first recorded QR-SAC batch commits.
Learning steps count the plan windows used for updates. The desktop model
file limit is 128 MiB.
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
Select **New model** to retrain checkpoints that used a single segmentation model.
Legacy live learning settings remain readable for checkpoint compatibility. The recorded return follows the configured plan horizon.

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

### Run Analyst in development

```bash
npm run start:electron
```

The pre-script will:

1. Create/refresh `.venv/py-scripts`
2. Install every package in `src/py-scripts/requirements.txt`
3. Launch the React dev server and Electron shell

### Build the Analyst installer

```bash
npm run build:electron
```

The build writes the renderer to `build/` and the installer to `dist/`.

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

Windows builds include the Python interpreter, standard library and desktop packages
under `resources/python-env` so recording works without the build machine's Python installation. The Electron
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
