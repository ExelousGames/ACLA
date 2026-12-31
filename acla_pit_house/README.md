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

## Record and train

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
