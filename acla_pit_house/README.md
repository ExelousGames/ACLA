# Kestrel Motorsport Pit House

Pit House is a standalone Electron desktop app for Live Session recording,
AI Self-Driving Training, Circuit Maps and Segmentation Capture. It has its own
dependencies, Python environments, desktop profile and installer. It uses the same accounts and
backend as Kestrel Motorsport Analyst. You can install and build either app
independently.

## Start in development

Use Windows x64, Node.js 22, npm and Python 3.10 or 3.11. Run these commands
from this directory.

```sh
npm ci
npm start
```

Startup prepares the vision runtime and the development Python environment
in `.venv/py-scripts`, then starts the renderer on port 3001 and opens Electron.
Closing the app stops the development server. Development reads the repository's
`../.dev.env`. Sign-in and server-backed features require the configured backend.

## Build the Windows installer

```sh
npm run build
```

The build uses `../.prod.env`, prepares `.venv/py-scripts-prod`, writes the
renderer to `build/` and packages the Windows x64 installer in `dist/`.
Use `npm run build:ui` to build only the renderer.

To include local depth models, prepare them before starting or building.

```sh
npm run setup:python -- --mode=vision
npm run setup:vision-models
```

For full development setup, `npm run setup:all` also installs vJoy on Windows
and may request administrator access. The packaged installer includes vJoy.

## Record Assetto Corsa

On Windows, enter a driving session in the original **Assetto Corsa**. Open
**Live Session** in Pit House and choose **Start New Session**. For a paired
MP4, share the game screen before selecting **Start Recording**. You can also
record telemetry alone. Select **Stop Recording** to finish.

Pit House reads AC's shared memory without a plugin or UDP setup. It waits up
to five seconds for live telemetry. Pause and replay suspend driver samples.
Leaving the session or changing cars or track layouts ends the recording.

Recordings include controls, motion, wheel data, lap times, track layout and
car model. In **Live Session**, choose **Add Visualization → Live Map** to see
your car on the saved middle line for the current AC track and layout.
The marker follows normalized lap progress. AC reports only the player's
position. Reference laps and opponent timing are unavailable for AC.

## Collect Kestrel training runs in Assetto Corsa

In **AI Self-Driving Training**, **Human control** and **AI control** share
the vJoy output. Each opens independently of **Live Session**, which shows
the live inputs. **AC training** records the player car while Kestrel drives.
The car placement follows [Sony AI's description of varied starting conditions](https://ai.sony/archive/how-to-train-your-race-car).
Kestrel learns from recorded experience after driving. Its weights stay fixed
during a run.

1. Install CSP 0.2.11 or newer and make FFmpeg with libx264 available on
   PATH. In **AC training**, select **Install CSP companion** and choose the
   folder containing `acs.exe`. Restart the session if CSP has not loaded it.
2. In AC, select Wheel and bind the same vJoy device as in Pit House.
   Use X for steering, Y for throttle, Z for brake and buttons 1 and 2 for
   upshift and downshift. Start offline solo Practice with the player camera,
   hide the HUD and leave AC autopilot off. Use a track with a valid spline
   and allow CSP physics changes for recovery.
3. Choose a working folder under **AC training**.
   Start live telemetry, share the game screen and enable Track Vision.
   Check that Live Map shows the saved circuit centerline. In **AI control**,
   connect the wheel and open or create a model. A new model can explore
   before training.
4. For continuous training, leave the driver idle. Set **Exploration duration
   (seconds)** in **AC training** and select **Start automatic training**.
   The default is 60 seconds. The timer counts captured driving time and
   excludes placement delays. Each cycle releases the wheel, exports the
   drive, and trains on that drive alone using the **Recorded session**
   method and settings. Pit House saves each completed epoch, evaluates
   held-out plans when available, then reloads the checkpoint and explores
   again. Earlier drives remain available for manual training.
5. Select **Stop automatic training** or press **Escape** in Pit House to
   stop the loop. A physical takeover cancels capture and leaves the human
   in control. If capture, training, saving or evaluation fails, address the
   reported issue before starting again.

For a single recording, choose **Run trained model** or **Run with random
exploration** in **AI control**, then **Record Kestrel drive** in **AC
training**. Select **Finish driving and export** or let the drive end.
**Recorded session** opens the exported pair. Review the estimated labels
and selected recordings, then select **Start** to train the model.

In the pits or after four seconds stranded, CSP waits for neutral controls,
places the car at a random point on the track and waits for Kestrel's new
plan. Each reset has a 20% chance of a standing start and a 20% chance of
each moving speed range (10–50, 50–100, 100–160 or 160–250 km/h). CSP picks
a whole km/h uniformly within the selected range, including both endpoints.
Allow at least six seconds between resets. Each training window needs three
previous frames and the entire action plan from one attempt.

Each drive has its own `ac_…` subfolder. The `frames` directory preserves
numbered JPEGs and their capture-time telemetry in `session.ndjson`. AC training
saves both the JPEGs and the MP4 at 1280×720, the size requested by Live Session.
Pit House adds padding when needed to preserve the full camera view. Capture
is independent of AC's native replay buffer. After driving ends, Pit House
encodes the MP4, checks every timestamp against the telemetry, and writes the JSONL
and editable `.mp4.training-ranges.json` beside it. Keep those three files
together. Cancelling leaves any captured source files in place.

## AI observation inputs

For AC, ACC and iRacing, save a centerline for the matching track and layout
in **Circuit Maps**. Live driving and recorded training use each frame's
lap progress to sample the centerline alongside telemetry, segmentation
and depth. No reference lap is required.

If a trained checkpoint used reference speed, choose **New model** and
retrain. Blank model files upgrade automatically. Rebuild older prepared
training samples from the original annotations if prompted.

## Capture Assetto Corsa segmentation data

1. Open **Segmentation Capture** and choose an output folder. For the local
   trainer, a subfolder of `../acla_ai_training/storage/annotation_images` works.
2. With Custom Shaders Patch (CSP) 0.2.11 or newer installed, select
   **Install companion** and choose the game folder containing `acs.exe`.
   This adds `apps/lua/KestrelSegmentation` or upgrades an unmodified v1.0
   through v1.7 companion. Version 1.8 includes the new AC training start speeds
   and keeps hidden car parts out of the cockpit mask. Restart the driving
   session if CSP does not pick up the change.
3. Use a single-screen camera in the original Assetto Corsa. Hide the HUD
   and close in-game menus because the JPG includes visible overlays. Once
   the game is detected, select **Start capture**. Switch back to the game.
   Capture continues across Pit House tabs until you select **Stop capture**,
   exit the game or leave the dashboard.
4. Review the most recent frame by toggling outlines or selecting a label.
   Up to once per second the chosen folder receives an original-resolution
   JPG and same-name Labelme JSON. Only the preview has outlines.

Trackside vehicle props such as excavators, ambulances and parked cars are
labeled `buildings` when recognized by mesh or material name. Active cars
keep their individual `car` labels.

The companion projects track surfaces, cars and markings, and see-through
grids into separate masks using the same camera. Wire fences, nets and grilles
get whole outlines that overlap the objects visible through them. Solid walls
and guardrails still block the view. The companion uses transparency settings
and mesh, material and texture names to identify grids.

Pit House uses the lighting in the full-resolution camera image to clip
both the preview outlines and the saved polygons. Near-black areas stay
unlabeled. Only asphalt and its driving-use labels can continue behind
traffic, including across a dark car with lit road on both sides. Paint
and scenery stop at the car. The cockpit still blocks the road.

The exporter labels the lane closest to the bottom center of the camera
view `directly drivable`, including in the pits. If only one road remains
after filtering tiny fragments, it stays `directly drivable` even when the
car is on gravel. Where asphalt extends past the white edge line to a curb,
grass or sand, a strip narrower than the paint gets only the `asphalt road`
label. Separate, farther lanes get `alternative road`. A detached
patch visible only through a fence keeps its `asphalt road` label without
being counted as a second route.
Solid white lines and dashed lines separate lanes in both driving-use
labels. Each alternative lane gets its own polygon. The exporter follows
the current lane through bends and across gaps between dashes, including
the gap from the car to the nearest dash. Beyond the last dash ahead, it
follows the closest continuing lane while respecting any remaining dividers.
Small unlabeled patches enclosed by pit asphalt stay unlabeled without
splitting the lane. Gaps between dashes keep their asphalt. White line
pixels are excluded from both asphalt and driving-use polygons. The exporter
skips tiny fragments and leaves unknown materials unlabeled. Check modded tracks,
transparent surfaces, road splits and paint baked into textures in Labelme
before training. The label rules live in `electron/segmentation/KestrelSegmentation/labels.lua`.

## Build an Assetto Corsa circuit map

1. Start recording in **Live Session**, then open **Circuit Maps** and select
   **Assetto Corsa**. Check that the track and layout match your session.
2. Choose **Bounded Map** for the left boundary, right boundary or pit lane,
   or **Centerline Map** for the middle line. Select **Start Capture** and
   drive the chosen line.
3. Select **Pause Capture** before changing lines. Select **Save** to store
   the map. AC maps are separate from ACC maps, even on the same track.

## Record and train with ACC or iRacing

1. In **Live Session**, share the game screen and start recording. When you
   stop, use **Show local video** and copy the MP4 and matching JSONL to a
   working folder before uploading or discarding the session. Both actions
   remove the local originals.
2. Save the matching map in **Circuit Maps**. Open **AI Self-Driving Training**,
   select the working folder, label the clips and train the model.
3. Save the model JSON and open it in Analyst’s **AI Self-Driving** tab to run
   the model or use random exploration.

## Tests

```sh
npm test -- --watchAll=false --runInBand
node --test scripts/tests/*.test.js
```
