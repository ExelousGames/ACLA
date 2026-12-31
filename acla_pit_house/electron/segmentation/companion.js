const fs = require('node:fs/promises');
const path = require('node:path');
const { createHash, randomUUID } = require('node:crypto');
const { setTimeout: delay } = require('node:timers/promises');

const APP = 'KestrelSegmentation';
const files = ['labels.lua', APP + '.lua', 'manifest.ini'];
// Upgrade only the unmodified two-mask companion. Keep local material rules safe.
const VERSION_ONE = '0bf639555dd8e10e95b1961366d6344b7cff677a3c44e371e57b3cc893d0222d';

async function installCompanion(root) {
  const destination = path.join(root, 'apps', 'lua', APP);
  const sdk = path.join(root, 'extension', 'internal', 'lua-sdk', 'ac_apps', 'lib.lua');
  if (!await fs.stat(path.join(root, 'acs.exe')).catch(() => null)
      || !await fs.stat(sdk).catch(() => null)) {
    throw new Error('Choose the Assetto Corsa folder containing acs.exe and Custom Shaders Patch 0.2.11 or newer.');
  }
  await fs.mkdir(destination, { recursive: true });
  const scripts = await Promise.all(files.map(async name => {
    const source = await fs.readFile(path.join(__dirname, APP, name), 'utf8');
    const target = path.join(destination, name);
    const installed = await fs.readFile(target, 'utf8').catch(error => {
      if (error.code !== 'ENOENT') throw error;
    });
    return { source, target, installed };
  }));
  const existing = scripts.map(file => file.installed).join('').replaceAll('\r\n', '\n');
  const upgrade = createHash('sha256').update(existing).digest('hex') === VERSION_ONE;
  for (const { source, installed } of scripts) {
    if (!upgrade && installed !== undefined && installed.replaceAll('\r\n', '\n') !== source.replaceAll('\r\n', '\n')) {
      throw new Error('An existing KestrelSegmentation file differs. Back up the app folder before reinstalling.');
    }
  }
  for (const { source, target, installed } of scripts) {
    if (upgrade || installed === undefined) await fs.writeFile(target, source, { flag: upgrade ? 'w' : 'wx' });
  }
  return destination;
}

async function requestFrame(documents, signal) {
  const folder = path.join(documents, 'Assetto Corsa', 'cfg', 'extension', 'state', APP);
  await fs.mkdir(folder, { recursive: true });
  const token = randomUUID().replaceAll('-', '');
  const request = path.join(folder, 'request.txt');
  const prefix = path.join(folder, token);
  const reply = prefix + '.txt';
  const images = [prefix + '.png', prefix + '-surface.z', prefix + '-scene.z', prefix + '-grid.z'];
  signal.throwIfAborted();
  await fs.writeFile(request, token);
  try {
    for (let i = 0; i < 100; i++) {
      await delay(80, undefined, { signal });
      const result = await fs.readFile(reply, 'utf8').catch(error => {
        if (error.code !== 'ENOENT') throw error;
      });
      if (!result) continue;
      if (result === 'waiting') return null;
      if (result === 'ready') throw new Error('Select Install companion to upgrade the Assetto Corsa app for see-through grids.');
      if (result !== 'ready-grid') throw new Error('CSP capture failed: ' + result.slice(0, 300));
      return await Promise.all(images.map(file => fs.readFile(file)));
    }
    throw new Error('No camera response. Install the CSP app, restart the driving session and return to the track.');
  } finally {
    await Promise.allSettled([request, reply, ...images].map(file => fs.unlink(file)));
  }
}

module.exports = { installCompanion, requestFrame };
