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
   companion to support see-through grids. If CSP does not pick up the app
   while driving, restart the session.
3. Use a single-screen camera in the original Assetto Corsa. Hide the HUD
   and close in-game menus because the PNG includes visible overlays. Once
   the game is detected, select **Start capture**. Switch back to the game.
   Capture continues across Pit House tabs until you select **Stop capture**,
   exit the game or leave the dashboard.
4. Review the most recent frame by toggling outlines or selecting a label.
   Up to once per second the chosen folder receives an original-resolution
   PNG and same-name Labelme JSON. Only the preview has outlines.

The companion projects track surfaces, cars and markings, and see-through
grids into separate masks using the same camera. Wire fences, nets and grilles
get whole outlines that overlap the objects visible through them. Solid walls
and guardrails still block the view. The companion uses transparency settings
and mesh, material and texture names to identify grids. Road regions stay
continuous behind traffic while excluding the cockpit. Known route
meshes get a driving-use polygon alongside the asphalt polygon. The exporter
uses the trainer's road-surface and driving-use label names. It skips tiny
fragments and leaves unknown materials unlabeled. Check modded tracks,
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
