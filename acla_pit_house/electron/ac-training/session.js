'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const { randomUUID } = require('node:crypto');
const { setTimeout: delay } = require('node:timers/promises');
const { AcAdapter } = require('../recording/readers/ac/ac-adapter');
const { checkFfmpeg, exportDrive, startFrameWriter, trainingRanges } = require('./export');

async function readFrame(source, adapter) {
  const bytes = await fs.readFile(source);
  const separator = bytes.indexOf(10);
  if (separator < 1 || bytes[separator + 1] !== 0xff || bytes[separator + 2] !== 0xd8) {
    throw new Error('Invalid CSP camera frame.');
  }
  const { timeUs, episode, Physics, Graphics, Static } = JSON.parse(bytes.toString('utf8', 0, separator));
  const sample = adapter.adapt({ type: 'sample', sharedMemory: { Physics, Graphics, Static } });
  if (!Number.isSafeInteger(episode) || episode < 1 || sample.Static_number_of_session !== episode
      || sample.Physics_is_ai_controlled !== false || sample.Graphics_status !== 2 || sample.Graphics_car_coordinates
      || !sample.Static_track || !sample.Static_car_model || sample.Graphics_normalized_car_position === undefined) {
    throw new Error('CSP did not supply a live Kestrel driving sample. Turn off Assetto Corsa autopilot.');
  }
  return { frame: { timeUs, episode, sample }, jpeg: bytes.subarray(separator + 1) };
}

async function captureDrive(documents, folder, session, progress, detectGame) {
  const { signal } = session.controller;
  const root = path.join(documents, 'Assetto Corsa', 'cfg', 'extension', 'state', 'KestrelSegmentation');
  const token = randomUUID().replaceAll('-', '');
  const exchange = path.join(root, token);
  const command = path.join(root, 'kestrel.txt');
  const adapter = new AcAdapter();
  const frames = [];
  let journal, writer;
  await fs.mkdir(exchange, { recursive: true });
  try {
    let nextRequest = 0, lastTick, lastResponse = Date.now(), lastCommand;
    let canFinish = false, elapsedUs = 0;
    while (true) {
      signal.throwIfAborted();
      const now = Date.now();
      const instruction = session.command + ' ' + session.episode;
      if (now >= nextRequest || instruction !== lastCommand) {
        // Replace the entire lease atomically so CSP never sees a partial command.
        const request = path.join(exchange, 'request');
        await fs.writeFile(request, [token, Math.floor(now / 1000) + 5, instruction].join(' '));
        // Windows can briefly block replacement while CSP reads the old lease.
        for (let retry = 0; ; retry++) {
          try {
            await fs.rename(request, command);
            break;
          } catch (error) {
            if (retry >= 8 || !['EPERM', 'EBUSY'].includes(error.code)) throw error;
            await delay(25 * (retry + 1), undefined, { signal });
          }
        }
        lastCommand = instruction;
        nextRequest = now + 1000;
      }
      const status = await fs.readFile(path.join(exchange, 'status'), 'utf8').catch(error => {
        if (error.code !== 'ENOENT') throw error;
      });
      if (status) {
        const { phase, episode, message, tick, frames: count } = JSON.parse(status);
        if (phase === 'error') throw new Error(message);
        if (tick !== lastTick) { lastResponse = now; lastTick = tick; }
        if (count && !journal) {
          await fs.mkdir(folder);
          await fs.mkdir(path.join(folder, 'frames'));
          journal = await fs.open(path.join(folder, 'frames', 'session.ndjson'), 'wx');
        }
        while (frames.length < count) {
          signal.throwIfAborted();
          const source = path.join(exchange, String(frames.length + 1));
          const { frame, jpeg } = await readFrame(source, adapter);
          writer ??= startFrameWriter(folder, session.controller);
          await writer.write(jpeg);
          await journal.writeFile(JSON.stringify(frame) + '\n');
          await fs.unlink(source);
          // The CSP clock can include time spent waiting for placement and a fresh plan.
          const previous = frames.at(-1);
          if (previous?.episode === frame.episode) elapsedUs += frame.timeUs - previous.timeUs;
          frames.push(frame);
        }
        if (phase === 'done') {
          if (session.durationSeconds && session.command !== 'finish') {
            throw new Error('AC session ended before exploration finished.');
          }
          return frames;
        }
        const elapsedSeconds = elapsedUs / 1e6;
        if (session.durationSeconds && elapsedSeconds >= session.durationSeconds && session.command !== 'finish') {
          session.command = 'finish';
          continue;
        }
        if (!canFinish && frames.at(-1)?.timeUs >= 6000000) canFinish = trainingRanges(frames).length > 0;
        const details = { episode, canFinish, frames: frames.length, elapsedSeconds };
        // CSP waits for neutral controls before placing the car, then for a fresh plan.
        if ((phase === 'reset' && session.command === 'drive' && episode === session.episode + 1)
            || (phase === 'placed' && session.command === 'place' && episode === session.episode)) {
          session.pending = { phase, episode };
          progress({ ...details, phase, message: phase === 'reset'
            ? 'Releasing Kestrel controls before repositioning…' : 'Waiting for a fresh Kestrel plan…' });
        } else if (session.command === 'drive' && episode === session.episode && !session.pending
            && (phase === 'driving' || phase === 'waiting')) {
          progress({ ...details, phase: canFinish ? 'driving' : 'waiting',
            message: phase === 'waiting' ? 'Enter the offline driving view and unpause AC.'
              : !canFinish ? 'Kestrel driving. Collecting a full plan…'
              : session.durationSeconds ? 'Kestrel exploring in AC.' : 'Kestrel driving. Finish to generate the recording.' });
        }
      }
      if (now - lastResponse > 8000) {
        if (!session.durationSeconds && frames.length && await detectGame() !== 'ac') return frames;
        throw new Error('No response from CSP. Install the companion and restart the Assetto Corsa session.');
      }
      await delay(200, undefined, { signal });
    }
  } finally {
    try {
      const request = await fs.readFile(command, 'utf8').catch(() => '');
      if (request.startsWith(token + ' ')) await fs.unlink(command);
      await fs.rm(exchange, { recursive: true, force: true, maxRetries: 3 });
    } finally {
      // Flush accepted frames even on cancellation, before releasing the drive.
      await Promise.all([writer?.close(), journal?.close()]);
    }
  }
}

function registerAcTraining({ app, ipcMain, getMainWindow, requireWorkingFolder, writeTrainingAnnotation, detectGame }) {
  let active;
  const handle = (name, operation) => ipcMain.handle('ac-training-' + name, (event, ...args) => {
    const window = getMainWindow();
    if (!window || window.isDestroyed() || event.sender !== window.webContents
        || event.senderFrame !== window.webContents.mainFrame) {
      throw new Error('AC training is available only in the main workspace.');
    }
    return operation(event, ...args);
  });

  handle('acknowledge', (_event, phase, episode) => {
    if (!active?.pending || active.command === 'finish' || active.controller.signal.aborted
        || phase !== active.pending.phase || episode !== active.pending.episode) return;
    active.command = phase === 'reset' ? 'place' : 'drive';
    active.episode = episode;
    active.pending = null;
  });
  handle('finish', () => { if (active) active.command = 'finish'; });
  handle('cancel', () => active?.controller.abort());
  handle('start', async (event, root, durationSeconds) => {
    if (active) throw new Error('An AC session is already in progress.');
    if (durationSeconds !== undefined && (!Number.isSafeInteger(durationSeconds) || durationSeconds < 6)) {
      throw new Error('AC exploration requires at least 6 whole seconds.');
    }
    const session = { controller: new AbortController(), command: 'drive', episode: 1, durationSeconds };
    active = session;
    const { signal } = session.controller;
    const cancel = () => session.controller.abort();
    const owner = event.sender;
    const progress = data => { if (!signal.aborted) owner.send('ac-training-progress', data); };
    owner.once('destroyed', cancel);
    owner.once('render-process-gone', cancel);
    owner.once('did-start-loading', cancel);
    try {
      await requireWorkingFolder(owner, root);
      if (await detectGame() !== 'ac') throw new Error('Open an offline Assetto Corsa session first.');
      await checkFfmpeg();
      const folder = path.join(root, 'ac_' + Date.now() + '_' + randomUUID().slice(0, 8));
      const frames = await captureDrive(app.getPath('documents'), folder, session, progress, detectGame);
      signal.throwIfAborted();
      progress({ phase: 'exporting', frames: frames.length, message: 'Encoding video and matching telemetry…' });
      const { videoPath, telemetryPath, ranges } = await exportDrive(folder, frames, signal);
      signal.throwIfAborted();
      return await writeTrainingAnnotation(event, videoPath, telemetryPath, { game: 'ac', ranges });
    } finally {
      active = null;
      owner.removeListener('destroyed', cancel);
      owner.removeListener('render-process-gone', cancel);
      owner.removeListener('did-start-loading', cancel);
    }
  });
}

module.exports = { registerAcTraining };
