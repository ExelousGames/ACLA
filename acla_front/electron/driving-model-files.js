const fs = require('fs/promises');
const path = require('path');
const { randomUUID } = require('crypto');

// A 64-step model with independent QR critics, targets and retained IQL weights can exceed 96 MiB.
const MAX_MODEL_BYTES = 128 * 1024 * 1024;
// Limit individual IPC transfers, independently of the number of plans in a report.
const MAX_PLAN_BYTES = 1024 * 1024;

function validateDocument(json) {
  if (typeof json !== 'string' || Buffer.byteLength(json, 'utf8') > MAX_MODEL_BYTES) {
    throw new Error('The model file is too large.');
  }
  const document = JSON.parse(json);
  if (!document || document.format !== 'kestrel-self-driving-model'
    || !['qr-sac', 'cql', 'iql', 'soft-actor-critic', 'direct-imitation'].includes(document.algorithm)
    || !document.configuration || typeof document.configuration !== 'object'
    || !(document.model === null || (document.model && typeof document.model === 'object'))) {
    throw new Error('Invalid self-driving model file.');
  }
}

async function discardValidation(owner, writer) {
  owner.validations.delete(writer.token);
  try { await writer.file.close(); }
  finally { await fs.unlink(writer.temporary).catch((error) => { if (error.code !== 'ENOENT') throw error; }); }
}

async function readValidationPlan(report, filePath, offset, length) {
  if (!report || filePath !== report.path || !Number.isSafeInteger(offset) || offset < 0
    || !Number.isSafeInteger(length) || length < 1 || length > MAX_PLAN_BYTES || offset + length > report.size) {
    throw new Error('Invalid validation plan location.');
  }
  const file = await fs.open(filePath, 'r');
  try {
    const info = await file.stat();
    if (info.dev !== report.dev || info.ino !== report.ino || info.size !== report.size) {
      throw new Error('The validation report has changed.');
    }
    const bytes = Buffer.allocUnsafe(length);
    let read = 0;
    while (read < length) {
      const { bytesRead } = await file.read(bytes, read, length - read, offset + read);
      if (!bytesRead) throw new Error('Incomplete validation plan.');
      read += bytesRead;
    }
    const plan = JSON.parse(bytes.toString('utf8'));
    if (!Array.isArray(plan?.steps)) throw new Error('Invalid validation plan.');
    return plan;
  } finally { await file.close(); }
}

function registerDrivingModelFiles({ app, ipcMain, dialog, getMainWindow, trainingEnabled = true }) {
  const owners = new WeakMap();
  const pending = new Map();
  const queue = (filePath, operation) => {
    const task = (pending.get(filePath) || Promise.resolve()).catch(() => undefined).then(operation);
    pending.set(filePath, task);
    return task.finally(() => { if (pending.get(filePath) === task) pending.delete(filePath); });
  };
  const createOwner = (sender) => {
    const owner = { paths: new Set(), current: null, validations: new Map(), report: null };
    // Keep the selected model across reloads, but release any abandoned validation writers.
    const clear = () => queue(owner, async () => {
      owner.report = null;
      await Promise.allSettled(Array.from(owner.validations.values(), writer => discardValidation(owner, writer)));
    });
    sender.on('destroyed', clear);
    sender.on('render-process-gone', clear);
    sender.on('did-start-navigation', ({ isSameDocument, isMainFrame }) => { if (isMainFrame && !isSameDocument) clear(); });
    owners.set(sender, owner);
    return owner;
  };
  const handle = (name, operation) => ipcMain.handle(`driving-model-${name}`, async (event, ...args) => {
    const window = getMainWindow();
    if (!window || window.isDestroyed() || event.sender !== window.webContents
      || event.senderFrame !== window.webContents.mainFrame) {
      throw new Error('Model files are available only in the main workspace.');
    }
    const owner = owners.get(event.sender) ?? createOwner(event.sender);
    return operation(window, owner, ...args);
  });
  const requireSelected = (owner, filePath) => {
    if (!owner.paths.has(filePath)) throw new Error('Choose a model file first.');
  };

  handle('current', (_window, owner) => owner.current);
  handle('choose', async (window, owner, mode) => {
    const filters = [{ name: 'Kestrel self driving model', extensions: ['json'] }];
    let filePath;
    if (mode === 'new') {
      const result = await dialog.showSaveDialog(window, {
        title: 'Save new Kestrel self driving model', buttonLabel: 'Create model', filters,
        defaultPath: path.join(app.getPath('documents'), 'kestrel-self-driving-model.json'),
      });
      if (!result.canceled) filePath = result.filePath;
    } else if (mode === 'open') {
      const result = await dialog.showOpenDialog(window, {
        title: 'Open Kestrel self driving model', filters, properties: ['openFile'],
        defaultPath: owner.current || app.getPath('documents'),
      });
      if (!result.canceled) filePath = result.filePaths[0];
    } else throw new Error('Invalid model file operation.');
    if (!filePath) return null;
    if (!path.isAbsolute(filePath) || path.extname(filePath).toLowerCase() !== '.json') {
      throw new Error('Choose a .json model file.');
    }
    owner.paths.add(filePath);
    return filePath;
  });
  handle('select', (_window, owner, filePath) => {
    requireSelected(owner, filePath);
    // Only remember the path for this desktop session, after renderer validation.
    owner.current = filePath;
  });
  handle('read', (_window, owner, filePath) => {
    requireSelected(owner, filePath);
    return queue(filePath, async () => {
      const info = await fs.stat(filePath);
      if (!info.isFile() || info.size > MAX_MODEL_BYTES) throw new Error('The model file is too large or is not a file.');
      const json = await fs.readFile(filePath, 'utf8');
      validateDocument(json);
      return json;
    });
  });
  handle('write', (_window, owner, filePath, json) => {
    requireSelected(owner, filePath);
    validateDocument(json);
    return queue(filePath, async () => {
      const temporary = path.join(path.dirname(filePath), `.${path.basename(filePath)}.${randomUUID()}.tmp`);
      try {
        const file = await fs.open(temporary, 'wx');
        try { await file.writeFile(json, 'utf8'); await file.sync(); }
        finally { await file.close(); }
        await fs.rename(temporary, filePath);
      } finally { await fs.unlink(temporary).catch((error) => { if (error.code !== 'ENOENT') throw error; }); }
    });
  });

  if (!trainingEnabled) return;
  handle('validation-begin', (_window, owner, modelPath) => queue(owner, async () => {
    requireSelected(owner, modelPath);
    const token = randomUUID();
    const { dir, name, base } = path.parse(modelPath);
    const createdAt = new Date().toISOString();
    const reportPath = path.join(dir, `${name}.validation-${createdAt.replace(/[:.]/g, '-')}-${token}.json`);
    const temporary = path.join(dir, `.validation-${token}.tmp`);
    const file = await fs.open(temporary, 'wx');
    const header = JSON.stringify({ format: 'kestrel-validation', version: 1, modelFile: base, createdAt });
    owner.validations.set(token, { token, file, reportPath, temporary, header, position: 0 });
    return token;
  }));

  // Serialize appends and finalization with cancellation, including renderer teardown.
  const validation = (name, operation) => handle(`validation-${name}`, (_window, owner, token, ...args) =>
    queue(owner, async () => {
      const writer = owner.validations.get(token);
      if (!writer) {
        if (name === 'abort') return;
        throw new Error('The validation report is closed.');
      }
      try { return await operation(owner, writer, ...args); }
      catch (error) { await discardValidation(owner, writer); throw error; }
    }));
  validation('abort', discardValidation);
  validation('append', async (_owner, writer, clipId, plan) => {
    if (typeof clipId !== 'string' || !Array.isArray(plan?.steps) || !plan.steps.length || !Number.isFinite(plan.issuedAtSeconds)) {
      throw new Error('Invalid validation plan.');
    }
    const json = JSON.stringify({ ...plan, clipId });
    const length = Buffer.byteLength(json);
    if (length > MAX_PLAN_BYTES) throw new Error('The validation plan is too large.');
    // Each line is a complete plan. Keep only its UTF-8 byte range for the viewer.
    const prefix = writer.position ? ',\n' : `${writer.header.slice(0, -1)},"plans":[\n`;
    const offset = writer.position + Buffer.byteLength(prefix);
    await writer.file.writeFile(prefix + json, 'utf8');
    writer.position = offset + length;
    return { offset, length };
  });
  validation('finish', async (owner, writer, metadata) => {
    if (!writer.position || !Array.isArray(metadata?.clips) || typeof metadata.summary !== 'string') {
      throw new Error('Invalid validation report.');
    }
    const { clips, summary, metrics, algorithm, modelSteps, forecastTimes } = metadata;
    const footer = JSON.stringify({ clips, summary, metrics, algorithm, modelSteps, forecastTimes });
    await writer.file.writeFile(`\n],${footer.slice(1)}\n`, 'utf8');
    await writer.file.sync();
    const { dev, ino, size } = await writer.file.stat();
    await writer.file.close();
    await fs.rename(writer.temporary, writer.reportPath);
    owner.validations.delete(writer.token);
    owner.report = { path: writer.reportPath, dev, ino, size };
    return writer.reportPath;
  });
  handle('validation-read', (_window, owner, filePath, offset, length) =>
    readValidationPlan(owner.report, filePath, offset, length));
}

module.exports = { registerDrivingModelFiles };
