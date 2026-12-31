# Kestrel Motorsport Pit House

Pit House is a standalone Electron desktop app for Live Session recording,
AI Self-Driving Training and Circuit Maps. It has its own dependencies, Python
environments, desktop profile and installer. It uses the same accounts and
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
car model. AC reports only the player's position. The Live Session map viewer,
opponent timing and self-driving training are unavailable for AC.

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
