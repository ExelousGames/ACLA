const fs = require('fs/promises');
const path = require('path');
const { randomUUID } = require('crypto');
const { promisify } = require('util');
const { deserialize, serialize } = require('v8');
const { constants, deflateRaw, inflateRaw } = require('zlib');

const PREPARED_FOLDER = 'prepared-driving-samples';
const MAX_BATCH_BYTES = 32 * 1024 * 1024;
const MAX_MANIFEST_BYTES = 16 * 1024 * 1024;
// Each versioned file stores batches, the batch-end index and metadata, then the index length.
const MAGIC = Buffer.from('KDSP0001');
const TRAILER_BYTES = MAGIC.length + 4;
const GENERATION_PATTERN = /^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/;
const deflate = promisify(deflateRaw);
const inflate = promisify(inflateRaw);

async function selectedRoot(filePath, relativePath) {
  const parts = typeof relativePath === 'string' ? relativePath.split('/') : [];
  if (typeof filePath !== 'string' || !path.isAbsolute(filePath) || parts.length < 2
    || parts.some((part) => !part || part === '.' || part === '..' || path.basename(part) !== part)) {
    throw new Error('Choose a working folder from Training annotations.');
  }
  const comparableName = (name) => process.platform === 'win32' ? name.toLowerCase() : name;
  let folder = path.resolve(filePath);
  for (let index = parts.length - 1; index >= 0; index -= 1) {
    if (comparableName(path.basename(folder)) !== comparableName(parts[index])) {
      throw new Error('The selected file does not match the working folder.');
    }
    if (index > 0) folder = path.dirname(folder);
  }
  if (!(await fs.stat(filePath)).isFile()) throw new Error('The working folder selection is unavailable.');
  return fs.realpath(folder);
}

async function preparedFolder(owner, workFolder, create = false) {
  if (!owner.folders.has(workFolder)) throw new Error('Choose a working folder first.');
  if (await fs.realpath(workFolder) !== workFolder) throw new Error('Choose the working folder again.');
  const folder = path.join(workFolder, PREPARED_FOLDER);
  if (create) await fs.mkdir(folder).catch((error) => { if (error.code !== 'EEXIST') throw error; });
  const info = await fileInfo(folder);
  if (info && !info.isDirectory()) throw new Error('The prepared samples location must be a directory in the working folder.');
  if (create && !info) throw new Error('The prepared samples directory is unavailable.');
  return info ? folder : null;
}

async function pointerPath(owner, workFolder, sessionKey, create = false) {
  if (sessionKey !== undefined && sessionKey !== 'dataset'
    && (typeof sessionKey !== 'string' || !/^[a-f0-9]{64}$/.test(sessionKey))) {
    throw new Error('Invalid prepared session key.');
  }
  const folder = await preparedFolder(owner, workFolder, create);
  const name = sessionKey === undefined ? 'samples' : sessionKey === 'dataset' ? 'dataset' : `session.${sessionKey}`;
  return folder && path.join(folder, `${name}.current`);
}

function generationPath(pointer, id) {
  return path.join(path.dirname(pointer), `${path.basename(pointer, '.current')}.${id}.bin`);
}

async function fileInfo(filePath) {
  return fs.lstat(filePath).catch((error) => {
    if (error.code !== 'ENOENT') throw error;
    return null;
  });
}

async function currentGeneration(pointer) {
  const info = await fileInfo(pointer);
  if (!info) return null;
  if (!info.isFile() || info.size !== 36) throw invalidFile();
  const id = await fs.readFile(pointer, 'utf8');
  if (!GENERATION_PATTERN.test(id)) throw invalidFile();
  return generationPath(pointer, id);
}

async function readBytes(file, length, position) {
  const bytes = Buffer.allocUnsafe(length);
  let offset = 0;
  while (offset < length) {
    const { bytesRead } = await file.read(bytes, offset, length - offset, position + offset);
    if (!bytesRead) throw invalidFile();
    offset += bytesRead;
  }
  return bytes;
}

async function writeBytes(file, bytes, position) {
  let offset = 0;
  while (offset < bytes.length) {
    const { bytesWritten } = await file.write(bytes, offset, bytes.length - offset, position + offset);
    if (!bytesWritten) throw new Error('Could not write the prepared training samples.');
    offset += bytesWritten;
  }
}

function invalidFile() {
  const error = new Error('The prepared training samples file is invalid. Prepare the samples again.');
  error.code = 'INVALID_PREPARED_SAMPLES';
  return error;
}

function decode(bytes) {
  try { return deserialize(bytes); }
  catch { throw invalidFile(); }
}

async function encodeBatch(samples) {
  if (!Array.isArray(samples) || !samples.length) throw new Error('The prepared sample batch is empty.');
  const raw = serialize(samples);
  if (raw.length > MAX_BATCH_BYTES) throw new Error('The prepared sample batch is too large.');
  const compressed = await deflate(raw, { level: constants.Z_BEST_SPEED });
  return compressed.length < raw.length
    ? Buffer.concat([Buffer.from([1]), compressed])
    : Buffer.concat([Buffer.from([0]), raw]);
}

async function decodeBatch(bytes) {
  let contents = bytes.subarray(1);
  if (bytes[0] === 1) {
    try { contents = await inflate(contents, { maxOutputLength: MAX_BATCH_BYTES }); }
    catch { throw invalidFile(); }
  } else if (bytes[0] !== 0) throw invalidFile();
  const samples = decode(contents);
  if (!Array.isArray(samples) || !samples.length) throw invalidFile();
  return samples;
}

async function readManifest(file) {
  const { size } = await file.stat();
  if (!Number.isSafeInteger(size) || size <= TRAILER_BYTES) throw invalidFile();
  const trailer = await readBytes(file, TRAILER_BYTES, size - TRAILER_BYTES);
  const manifestLength = trailer.readUInt32LE(MAGIC.length);
  const dataLength = size - TRAILER_BYTES - manifestLength;
  if (!trailer.subarray(0, MAGIC.length).equals(MAGIC)
    || !manifestLength || manifestLength > MAX_MANIFEST_BYTES || dataLength <= 0) throw invalidFile();
  const manifest = decode(await readBytes(file, manifestLength, dataLength));
  if (!manifest || !Array.isArray(manifest.batchEnds) || !manifest.batchEnds.length
    || !Object.prototype.hasOwnProperty.call(manifest, 'metadata')) throw invalidFile();
  let previous = 0;
  for (const end of manifest.batchEnds) {
    if (!Number.isSafeInteger(end) || end <= previous + 1 || end - previous > MAX_BATCH_BYTES + 1) throw invalidFile();
    previous = end;
  }
  if (previous !== dataLength) throw invalidFile();
  return manifest;
}

async function readBatch(file, batchEnds, index) {
  if (!Number.isSafeInteger(index) || index < 0 || index >= batchEnds.length) throw new Error('Invalid prepared sample batch.');
  const start = batchEnds[index - 1] ?? 0;
  return decodeBatch(await readBytes(file, batchEnds[index] - start, start));
}

// Local offline tools only. The renderer always goes through the authorized IPC sessions below.
async function openPreparedSamplesReader(folder) {
  const filename = await currentGeneration(path.join(folder, 'samples.current'));
  if (!filename || !(await fileInfo(filename))?.isFile()) throw invalidFile();
  const file = await fs.open(filename, 'r');
  try {
    const { batchEnds, metadata } = await readManifest(file);
    return {
      generation: path.basename(filename, '.bin').slice('samples.'.length),
      metadata, batchCount: batchEnds.length,
      read: index => readBatch(file, batchEnds, index),
      close: () => file.close(),
    };
  } catch (error) {
    await file.close();
    throw error;
  }
}

function enqueue(sessions, token, operation) {
  const session = sessions.get(token);
  if (!session) return Promise.reject(new Error('The prepared samples session is closed.'));
  const next = session.pending.then(() => {
    if (!sessions.has(token)) throw new Error('The prepared samples session is closed.');
    return operation(session);
  });
  session.pending = next.catch(() => {});
  return next;
}

async function discardWriter(owner, token, writer) {
  owner.writers.delete(token);
  try { await writer.file.close(); }
  finally { await fs.unlink(writer.generation).catch((error) => { if (error.code !== 'ENOENT') throw error; }); }
}

function registerPreparedDrivingSamples({ ipcMain, getMainWindow, dialog }) {
  const owners = new WeakMap();
  const pointerTasks = new Map();
  const generations = new Map();
  const queuePointer = (pointer, operation) => {
    const task = (pointerTasks.get(pointer) || Promise.resolve()).catch(() => {}).then(operation);
    pointerTasks.set(pointer, task);
    return task.finally(() => { if (pointerTasks.get(pointer) === task) pointerTasks.delete(pointer); });
  };
  const retire = async (filePath) => {
    if (!filePath) return;
    const generation = generations.get(filePath);
    if (generation) generation.retired = true;
    else await fs.unlink(filePath).catch(() => {});
  };
  const closeReader = async (owner, token, reader) => {
    owner.readers.delete(token);
    await reader.file.close();
    reader.generation.readers -= 1;
    if (reader.generation.readers === 0) {
      generations.delete(reader.generation.path);
      if (reader.generation.retired) await retire(reader.generation.path);
    }
  };
  const createOwner = (sender) => {
    const owner = { folders: new Set(), readers: new Map(), writers: new Map(), destroyed: false };
    const clear = () => {
      owner.destroyed = true;
      owners.delete(sender);
      sender.removeListener('destroyed', clear);
      sender.removeListener('render-process-gone', clear);
      sender.removeListener('did-start-navigation', navigate);
      for (const token of owner.writers.keys()) {
        void enqueue(owner.writers, token, (writer) => discardWriter(owner, token, writer)).catch(() => {});
      }
      for (const token of owner.readers.keys()) {
        void enqueue(owner.readers, token, (reader) => closeReader(owner, token, reader)).catch(() => {});
      }
    };
    // A reload or renderer crash can leave WebContents alive after all workers have gone away.
    const navigate = (_event, _url, inPlace, isMainFrame) => { if (isMainFrame && !inPlace) clear(); };
    sender.on('destroyed', clear);
    sender.on('render-process-gone', clear);
    sender.on('did-start-navigation', navigate);
    owners.set(sender, owner);
    return owner;
  };
  const handle = (name, operation) => ipcMain.handle(`prepared-driving-samples-${name}`, async (event, ...args) => {
    const window = getMainWindow();
    if (!window || window.isDestroyed() || event.sender !== window.webContents
      || event.senderFrame !== window.webContents.mainFrame) {
      throw new Error('Prepared samples are available only in the main workspace.');
    }
    const owner = owners.get(event.sender) ?? createOwner(event.sender);
    return operation(owner, ...args);
  });

  // AC capture can start with an empty working folder, before there is a file to select.
  handle('choose-folder', async owner => {
    const result = await dialog.showOpenDialog(getMainWindow(), {
      title: 'Choose recorded session working folder', properties: ['openDirectory', 'createDirectory'],
    });
    if (result.canceled) return null;
    const folder = await fs.realpath(result.filePaths[0]);
    owner.folders.add(folder);
    return folder;
  });

  handle('select-folder', async (owner, filePath, relativePath) => {
    const folder = await selectedRoot(filePath, relativePath);
    owner.folders.add(folder);
    return folder;
  });

  handle('list-sessions', async (owner, workFolder) => {
    const folder = await preparedFolder(owner, workFolder);
    if (!folder) return [];
    // Only an atomic commit creates a pointer. Ignore in-progress batches and legacy files.
    const entries = await fs.readdir(folder, { withFileTypes: true });
    return entries.flatMap(entry => {
      const match = entry.isFile() && /^session\.([a-f0-9]{64})\.current$/.exec(entry.name);
      return match ? [match[1]] : [];
    }).sort();
  });

  handle('begin', async (owner, workFolder, sessionKey) => {
    const pointer = await pointerPath(owner, workFolder, sessionKey, true);
    const token = randomUUID();
    const generation = generationPath(pointer, token);
    const file = await fs.open(generation, 'wx+');
    const writer = { pointer, generation, file, batchEnds: [], position: 0, pending: Promise.resolve() };
    if (owner.destroyed) {
      await discardWriter(owner, token, writer);
      throw new Error('The prepared samples session is closed.');
    }
    owner.writers.set(token, writer);
    return token;
  });

  handle('append', (owner, token, samples) => enqueue(owner.writers, token, async (writer) => {
    const bytes = await encodeBatch(samples);
    await writeBytes(writer.file, bytes, writer.position);
    writer.position += bytes.length;
    writer.batchEnds.push(writer.position);
  }));

  handle('commit', (owner, token, metadata) => enqueue(owner.writers, token, async (writer) => {
    if (!writer.batchEnds.length) throw new Error('There are no prepared training samples to save.');
    const manifest = serialize({ batchEnds: writer.batchEnds, metadata });
    if (manifest.length > MAX_MANIFEST_BYTES) throw new Error('The prepared samples index is too large.');
    const trailer = Buffer.alloc(TRAILER_BYTES);
    MAGIC.copy(trailer);
    trailer.writeUInt32LE(manifest.length, MAGIC.length);
    const trailerPosition = writer.position + manifest.length;
    await writeBytes(writer.file, manifest, writer.position);
    await writeBytes(writer.file, trailer, trailerPosition);
    await writer.file.truncate(trailerPosition + TRAILER_BYTES);
    await writer.file.sync();
    await queuePointer(writer.pointer, async () => {
      const previous = await currentGeneration(writer.pointer).catch((error) => {
        if (error.code !== 'INVALID_PREPARED_SAMPLES') throw error;
        return null;
      });
      const temporary = `${writer.pointer}.${token}.tmp`;
      try {
        const pointer = await fs.open(temporary, 'wx');
        try { await pointer.writeFile(token, 'utf8'); await pointer.sync(); }
        finally { await pointer.close(); }
        // Replace the pointer while existing readers keep their original batch file open.
        if (owner.destroyed) throw new Error('The prepared samples session is closed.');
        await fs.rename(temporary, writer.pointer);
      } finally { await fs.unlink(temporary).catch(() => {}); }
      owner.writers.delete(token);
      await writer.file.close();
      await retire(previous);
    });
  }));

  handle('cancel', (owner, token) => owner.writers.has(token)
    ? enqueue(owner.writers, token, (writer) => discardWriter(owner, token, writer))
    : undefined);

  handle('open', async (owner, workFolder, sessionKey) => {
    const pointer = await pointerPath(owner, workFolder, sessionKey);
    if (!pointer) return null;
    return queuePointer(pointer, async () => {
      const current = await currentGeneration(pointer);
      if (!current) return null;
      if (!(await fileInfo(current))?.isFile()) throw invalidFile();
      const file = await fs.open(current, 'r');
      try {
        const { batchEnds, metadata } = await readManifest(file);
        if (owner.destroyed) throw new Error('The prepared samples session is closed.');
        const token = randomUUID();
        const generation = generations.get(current) || { path: current, readers: 0, retired: false };
        generation.readers += 1;
        generations.set(current, generation);
        owner.readers.set(token, { file, batchEnds, generation, pending: Promise.resolve() });
        return { token, metadata, batchCount: batchEnds.length };
      } catch (error) {
        await file.close();
        throw error;
      }
    }).catch(error => {
      if (sessionKey && (error.code === 'INVALID_PREPARED_SAMPLES' || error.code === 'ENOENT')) return null;
      throw error;
    });
  });

  handle('read', (owner, token, index) => enqueue(owner.readers, token, ({ file, batchEnds }) =>
    readBatch(file, batchEnds, index)));

  handle('close', (owner, token) => owner.readers.has(token)
    ? enqueue(owner.readers, token, (reader) => closeReader(owner, token, reader))
    : undefined);

  return async (sender, folder) => {
    if (!owners.get(sender)?.folders.has(folder) || await fs.realpath(folder) !== folder) {
      throw new Error('Choose the recorded session working folder again.');
    }
  };
}

module.exports = { registerPreparedDrivingSamples, openPreparedSamplesReader };
