/** @jest-environment node */

const fs = require('fs/promises');
const os = require('os');
const path = require('path');
const { EventEmitter } = require('events');
const { registerPreparedDrivingSamples } = require('../../../electron/prepared-driving-samples');

let directory;
let workFolder;
let pickedFile;
let pickedRelativePath;

beforeEach(async () => {
    directory = await fs.mkdtemp(path.join(await fs.realpath(os.tmpdir()), 'acla-prepared-samples-test-'));
    workFolder = path.join(directory, 'weekend');
    const videoFolder = path.join(workFolder, 'stint');
    await fs.mkdir(videoFolder, { recursive: true });
    pickedFile = path.join(videoFolder, 'recording.mp4');
    await fs.writeFile(pickedFile, '');
    pickedRelativePath = 'weekend/stint/recording.mp4';
});

afterEach(async () => {
    jest.restoreAllMocks();
    if (path.dirname(directory) !== await fs.realpath(os.tmpdir())
        || !path.basename(directory).startsWith('acla-prepared-samples-test-')) {
        throw new Error('Unexpected prepared samples test directory');
    }
    await fs.rm(directory, { recursive: true, force: true });
});

function setup() {
    const handlers = new Map();
    const webContents = Object.assign(new EventEmitter(), { mainFrame: {} });
    const window = { isDestroyed: () => false, webContents };
    const event = { sender: webContents, senderFrame: webContents.mainFrame };
    registerPreparedDrivingSamples({
        ipcMain: { handle: (name, handler) => handlers.set(name, handler) },
        getMainWindow: () => window,
    });
    return {
        webContents,
        raw: (name, senderEvent, ...args) => handlers.get(`prepared-driving-samples-${name}`)(senderEvent, ...args),
        call: (name, ...args) => handlers.get(`prepared-driving-samples-${name}`)(event, ...args),
    };
}

async function committedFile() {
    const samplesFolder = path.join(workFolder, 'prepared-driving-samples');
    const files = await fs.readdir(samplesFolder);
    expect(files).toHaveLength(2);
    expect(files).toContain('samples.current');
    const generation = files.find((file) => file.endsWith('.bin'));
    expect(generation).toMatch(/^samples\.[a-f0-9-]+\.bin$/);
    return path.join(samplesFolder, generation);
}

async function writeDataset(call, samples, metadata, sessionKey) {
    const token = await call('begin', workFolder, sessionKey);
    await call('append', token, samples);
    await call('commit', token, metadata);
}

it('derives the authorized folder from a nested picked file and reopens prepared binary batches after restart', async () => {
    const { call } = setup();
    expect(await call('select-folder', pickedFile, pickedRelativePath)).toBe(workFolder);
    expect(await call('open', workFolder)).toBeNull();
    const token = await call('begin', workFolder);
    const vision = new Uint8Array(64 * 1024);
    vision.set([0, 255, 89]);
    vision[vision.length - 1] = 137;
    await Promise.all([
        call('append', token, [{ vision: vision.buffer }]),
        call('append', token, [{ inputs: new Float32Array([0.75, -1]) }]),
    ]);
    expect(await call('open', workFolder)).toBeNull();
    const metadata = { version: 1, samples: 2 };
    await call('commit', token, metadata);
    expect((await fs.stat(await committedFile())).size).toBeLessThan(vision.byteLength);

    const restarted = setup().call;
    await restarted('select-folder', pickedFile, pickedRelativePath);
    const saved = await restarted('open', workFolder);
    expect(saved).toEqual({ token: expect.any(String), metadata, batchCount: 2 });
    const [first] = await restarted('read', saved.token, 0);
    const [second] = await restarted('read', saved.token, 1);
    expect(new Uint8Array(first.vision)).toEqual(vision);
    expect(second.inputs.constructor.name).toBe('Float32Array');
    expect(Array.from(second.inputs)).toEqual([0.75, -1]);
    await expect(restarted('read', saved.token, 2)).rejects.toThrow(/Invalid prepared sample batch/);
    await restarted('close', saved.token);
    await expect(restarted('read', saved.token, 0)).rejects.toThrow(/session is closed/);
});

it('publishes one shared dataset and lets a reader finish during replacement', async () => {
    const { call } = setup();
    await call('select-folder', pickedFile, pickedRelativePath);
    await writeDataset(call, ['old'], 'old');
    const old = await call('open', workFolder);
    try {
        await writeDataset(call, ['new'], 'new');
        const current = await call('open', workFolder);
        try {
            expect(await call('read', old.token, 0)).toEqual(['old']);
            expect(await call('read', current.token, 0)).toEqual(['new']);
        } finally {
            await call('close', current.token);
        }
    } finally {
        await call('close', old.token);
    }
    await committedFile();
});

const firstKey = 'a'.repeat(64);
const secondKey = 'b'.repeat(64);

it('keeps committed sessions, the dataset index and legacy samples separate across restarts', async () => {
    const { call } = setup();
    await call('select-folder', pickedFile, pickedRelativePath);
    expect(await call('list-sessions', workFolder)).toEqual([]);
    await writeDataset(call, ['legacy'], 'legacy');
    await writeDataset(call, ['second'], 'second', secondKey);
    const first = await call('begin', workFolder, firstKey);
    await call('append', first, ['first']);
    expect(await call('list-sessions', workFolder)).toEqual([secondKey]);
    expect(await call('open', workFolder, firstKey)).toBeNull();
    await call('commit', first, 'first');
    await writeDataset(call, [firstKey, secondKey], 'index', 'dataset');

    const restarted = setup().call;
    await restarted('select-folder', pickedFile, pickedRelativePath);
    expect(await restarted('list-sessions', workFolder)).toEqual([firstKey, secondKey]);
    const files = await fs.readdir(path.join(workFolder, 'prepared-driving-samples'));
    expect(files.filter(file => file.endsWith('.bin'))).toHaveLength(4);
    for (const [key, value, batch] of [
        [firstKey, 'first', ['first']], [secondKey, 'second', ['second']],
        ['dataset', 'index', [firstKey, secondKey]], [undefined, 'legacy', ['legacy']],
    ]) {
        const saved = await restarted('open', workFolder, key);
        expect(saved.metadata).toBe(value);
        expect(await restarted('read', saved.token, 0)).toEqual(batch);
        await restarted('close', saved.token);
    }
});

it('retains completed sessions when another session is cancelled or a replacement fails', async () => {
    const { call } = setup();
    await call('select-folder', pickedFile, pickedRelativePath);
    await writeDataset(call, ['first'], 'original', firstKey);
    const partial = await call('begin', workFolder, secondKey);
    await expect(call('commit', partial, {})).rejects.toThrow(/no prepared training samples/);
    await call('append', partial, ['partial']);
    await call('cancel', partial);
    const replacement = await call('begin', workFolder, firstKey);
    await call('append', replacement, ['replacement']);
    jest.spyOn(fs, 'rename').mockRejectedValueOnce(new Error('Disk unavailable'));
    await expect(call('commit', replacement, {})).rejects.toThrow('Disk unavailable');
    await call('cancel', replacement);
    expect(await call('list-sessions', workFolder)).toEqual([firstKey]);
    expect(await fs.readdir(path.join(workFolder, 'prepared-driving-samples'))).toHaveLength(2);
    const saved = await call('open', workFolder, firstKey);
    expect(saved.metadata).toBe('original');
    await call('close', saved.token);
});

it.each(['missing', 'truncated', 'invalid pointer'])('allows re-extraction after a %s session file', async failure => {
    const { call } = setup();
    await call('select-folder', pickedFile, pickedRelativePath);
    await writeDataset(call, ['before'], 'before', firstKey);
    const folder = path.join(workFolder, 'prepared-driving-samples');
    const pointer = path.join(folder, `session.${firstKey}.current`);
    const generation = path.join(folder, `session.${firstKey}.${await fs.readFile(pointer, 'utf8')}.bin`);
    if (failure === 'missing') await fs.unlink(generation);
    else if (failure === 'truncated') await fs.truncate(generation, 1);
    else await fs.writeFile(pointer, '../bad');
    expect(await call('open', workFolder, firstKey)).toBeNull();
    await writeDataset(call, ['after'], 'after', firstKey);
    const saved = await call('open', workFolder, firstKey);
    expect(saved.metadata).toBe('after');
    await call('close', saved.token);
});

it('rejects invalid session keys before accessing files', async () => {
    const { call } = setup();
    await call('select-folder', pickedFile, pickedRelativePath);
    for (const key of ['', '../samples', 'dataset.current', 'A'.repeat(64), 'c'.repeat(63), null, [firstKey]]) {
        await expect(call('begin', workFolder, key)).rejects.toThrow(/session key/);
        await expect(call('open', workFolder, key)).rejects.toThrow(/session key/);
    }
    expect(await fs.readdir(workFolder)).toEqual(['stint']);
});

it.each(['render-process-gone', 'did-start-navigation'])('releases files on %s while a session is being published', async event => {
    const { call, webContents } = setup();
    await call('select-folder', pickedFile, pickedRelativePath);
    await writeDataset(call, ['retired'], 'retired');
    const reader = await call('open', workFolder);
    await writeDataset(call, ['ready'], 'ready');
    const worker = await call('begin', workFolder, firstKey);
    const output = await call('begin', workFolder, secondKey);
    // Neither a nested frame navigating nor the app changing its own route should interrupt extraction.
    webContents.emit('did-start-navigation', {}, '', false, false);
    webContents.emit('did-start-navigation', {}, '', true, true);
    await call('append', worker, ['partial']);
    await call('append', output, ['partial']);

    // Wait for asynchronous cleanup of the retired reader and both pending sessions.
    const unlink = fs.unlink;
    const discarded = new Promise(resolve => {
        let count = 0;
        jest.spyOn(fs, 'unlink').mockImplementation(async file => {
            await unlink(file);
            if (file.endsWith('.bin') && ++count === 3) resolve();
        });
    });
    const publishing = call('commit', output, 'partial');
    webContents.emit(event, {}, '', false, true);
    await expect(publishing).rejects.toThrow(/session is closed/);
    await discarded;
    await committedFile();

    await expect(call('read', reader.token, 0)).rejects.toThrow(/session is closed/);
    await expect(call('open', workFolder)).rejects.toThrow(/Choose a working folder/);
    await call('select-folder', pickedFile, pickedRelativePath);
    const saved = await call('open', workFolder);
    expect(saved.metadata).toBe('ready');
    await call('close', saved.token);
    expect(webContents.listenerCount(event)).toBe(1);
});

it('preserves the prior preparation after a failed save and removes a cancelled partial file', async () => {
    const { call } = setup();
    await call('select-folder', pickedFile, pickedRelativePath);
    await writeDataset(call, ['ready'], 'ready');
    const writer = await call('begin', workFolder);
    await call('append', writer, ['partial']);
    jest.spyOn(fs, 'rename').mockRejectedValueOnce(new Error('Disk unavailable'));
    await expect(call('commit', writer, 'partial')).rejects.toThrow('Disk unavailable');
    await call('cancel', writer);
    const saved = await call('open', workFolder);
    try {
        expect(saved.metadata).toBe('ready');
        expect(await call('read', saved.token, 0)).toEqual(['ready']);
    } finally {
        await call('close', saved.token);
    }
    await committedFile();
});

it('scopes access to the main frame and the selected working folder', async () => {
    const { call, raw } = setup();
    await expect(raw('select-folder', { sender: {}, senderFrame: {} }, pickedFile, pickedRelativePath))
        .rejects.toThrow(/main workspace/);
    await expect(call('select-folder', pickedFile, 'another/stint/recording.mp4')).rejects.toThrow(/does not match/);
    await expect(call('select-folder', pickedFile, 'weekend/../recording.mp4')).rejects.toThrow(/Choose a working folder/);
    await expect(call('begin', workFolder)).rejects.toThrow(/Choose a working folder/);
    await expect(call('list-sessions', workFolder)).rejects.toThrow(/Choose a working folder/);
    await call('select-folder', pickedFile, pickedRelativePath);
    await expect(call('open', directory)).rejects.toThrow(/Choose a working folder/);
    await expect(call('open', directory, firstKey)).rejects.toThrow(/Choose a working folder/);
    await expect(call('begin', directory)).rejects.toThrow(/Choose a working folder/);
    expect(await fs.readdir(workFolder)).toEqual(['stint']);
});

it('rejects a redirected samples directory and an invalid prepared file', async () => {
    const { call } = setup();
    await call('select-folder', pickedFile, pickedRelativePath);
    const samplesFolder = path.join(workFolder, 'prepared-driving-samples');
    await fs.mkdir(samplesFolder);
    jest.spyOn(fs, 'lstat').mockResolvedValueOnce({ isDirectory: () => false, isSymbolicLink: () => true });
    await expect(call('begin', workFolder)).rejects.toThrow(/must be a directory/);
    expect(await fs.readdir(samplesFolder)).toEqual([]);
    const generation = '00000000-0000-0000-0000-000000000000';
    await fs.writeFile(path.join(samplesFolder, 'samples.current'), generation);
    await fs.writeFile(path.join(samplesFolder, `samples.${generation}.bin`), 'truncated');
    await expect(call('open', workFolder)).rejects.toThrow(/samples file is invalid/);
});
