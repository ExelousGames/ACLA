const fs = require('fs/promises');
const os = require('os');
const path = require('path');
const { EventEmitter } = require('events');
const { registerDrivingModelFiles } = require('../../../electron/driving-model-files');

const document = (steps = 0, algorithm = 'soft-actor-critic') => JSON.stringify({ format: 'kestrel-self-driving-model', algorithm,
    configuration: { aggression: 50 }, model: { steps, gruWeights: [[0.1]], outputWeights: [[0.2]] } });
let directory;
beforeEach(async () => { directory = await fs.mkdtemp(path.join(os.tmpdir(), 'acla-driving-files-test-')); });
afterEach(async () => {
    jest.restoreAllMocks();
    if (path.dirname(directory) !== path.resolve(os.tmpdir()) || !path.basename(directory).startsWith('acla-driving-files-test-')) {
        throw new Error('Unexpected model test directory');
    }
    await fs.rm(directory, { recursive: true, force: true });
});

function setup() {
    const handlers = {};
    const window = { isDestroyed: () => false, webContents: Object.assign(new EventEmitter(), { mainFrame: {} }) };
    const event = { sender: window.webContents, senderFrame: window.webContents.mainFrame };
    const filePath = path.join(directory, 'model.json');
    const dialog = { showSaveDialog: jest.fn(async () => ({ canceled: false, filePath })),
        showOpenDialog: jest.fn(async () => ({ canceled: false, filePaths: [filePath] })) };
    registerDrivingModelFiles({ app: { getPath: () => directory }, dialog,
        ipcMain: { handle: (key, handler) => { handlers[key] = handler; } }, getMainWindow: () => window });
    return { handlers, event, dialog, filePath, call: (name, ...args) => handlers[`driving-model-${name}`](event, ...args) };
}

it.each(['qr-sac', 'cql', 'iql', 'soft-actor-critic', 'direct-imitation'])('creates, saves and reopens a %s model', async (algorithm) => {
    const run = setup();
    expect(await run.call('current')).toBeNull();
    expect(await run.call('choose', 'new')).toBe(run.filePath);
    expect(run.dialog.showSaveDialog).toHaveBeenCalledWith(expect.anything(), expect.objectContaining({
        title: 'Save new Kestrel self driving model',
        filters: [{ name: 'Kestrel self driving model', extensions: ['json'] }],
        defaultPath: path.join(directory, 'kestrel-self-driving-model.json'),
    }));
    await run.call('write', run.filePath, document());
    await run.call('select', run.filePath);
    expect(await run.call('current')).toBe(run.filePath);
    await run.call('write', run.filePath, document(50, algorithm));
    expect(await fs.readFile(run.filePath, 'utf8')).toBe(document(50, algorithm));
    expect(await fs.readdir(directory)).toEqual(['model.json']);
    const restarted = setup();
    expect(await restarted.call('current')).toBeNull();
    expect(await restarted.call('choose', 'open')).toBe(run.filePath);
    expect(restarted.dialog.showOpenDialog).toHaveBeenCalledWith(expect.anything(), expect.objectContaining({
        title: 'Open Kestrel self driving model',
        filters: [{ name: 'Kestrel self driving model', extensions: ['json'] }],
    }));
    expect(await restarted.call('read', run.filePath)).toBe(document(50, algorithm));
});

it.each(['new', 'open'])('cancels %s without changing the current file or writing anything', async (mode) => {
    const run = setup();
    await run.call('choose', 'new');
    await run.call('write', run.filePath, document(10));
    await run.call('select', run.filePath);
    run.dialog.showSaveDialog.mockResolvedValue({ canceled: true });
    run.dialog.showOpenDialog.mockResolvedValue({ canceled: true, filePaths: [] });
    expect(await run.call('choose', mode)).toBeNull();
    expect(await run.call('current')).toBe(run.filePath);
    expect(await fs.readFile(run.filePath, 'utf8')).toBe(document(10));
});

it('restricts every operation to the main window frame and picker-authorized files', async () => {
    const run = setup();
    for (const name of ['current', 'choose', 'select', 'read', 'write', 'validation-begin', 'validation-append',
        'validation-finish', 'validation-abort', 'validation-read']) {
        for (const event of [{ sender: {} }, { ...run.event, senderFrame: {} }]) {
            await expect(run.handlers[`driving-model-${name}`](event, run.filePath, document())).rejects.toThrow(/main workspace/);
        }
    }
    for (const name of ['read', 'write', 'select', 'validation-begin']) {
        await expect(run.call(name, run.filePath, document())).rejects.toThrow(/Choose a model file/);
    }
    expect(await fs.readdir(directory)).toEqual([]);
});

const plan = {
    issuedAtSeconds: 5, score: { total: 0.3 },
    steps: [{ timeSeconds: 0.1, predicted: { pedal: 0.2 }, recorded: { pedal: 0.8 } },
        { timeSeconds: 0.2, predicted: { pedal: 0.6 }, recorded: null }],
};
const metadata = {
    algorithm: 'iql', modelSteps: 50, forecastTimes: [0.1, 0.2],
    summary: 'Two plans', metrics: { plans: 2 }, clips: [{ id: '第一段', title: 'Clip "A"' }],
};

it('streams complete plans to a separate report per validation and reads individual UTF-8 ranges', async () => {
    const run = setup();
    const model = path.join(directory, '赛道.v1.JSON');
    run.dialog.showSaveDialog.mockResolvedValue({ canceled: false, filePath: model });
    await run.call('choose', 'new');
    await run.call('write', model, document(50, 'iql'));
    const token = await run.call('validation-begin', model);
    const plans = [plan, { ...plan, issuedAtSeconds: 6 }];
    const ranges = await Promise.all(plans.map(entry => run.call('validation-append', token, '第一段', entry)));
    expect((await fs.readdir(directory)).filter(file => file.endsWith('.json'))).toEqual([]);
    const filename = await run.call('validation-finish', token, { ...metadata, format: 'invalid', plans: [] });
    expect(path.dirname(filename)).toBe(directory);
    expect(path.basename(filename)).toMatch(/^赛道\.v1\.validation-\d{4}-.*\.json$/);
    const report = JSON.parse(await fs.readFile(filename, 'utf8'));
    expect(report).toEqual({
        ...metadata, format: 'kestrel-validation', version: 1, modelFile: path.basename(model), createdAt: expect.any(String),
        plans: plans.map(entry => ({ ...entry, clipId: '第一段' })),
    });
    for (const [index, { offset, length }] of ranges.entries()) {
        expect(await run.call('validation-read', filename, offset, length)).toEqual(report.plans[index]);
    }
    const { offset, length } = ranges[0];
    await expect(run.call('validation-read', model, offset, length)).rejects.toThrow(/location/);
    await expect(run.call('validation-read', filename, -1, length)).rejects.toThrow(/location/);
    await expect(run.call('validation-read', filename, offset, 2 ** 30)).rejects.toThrow(/location/);
    await expect(setup().call('validation-read', filename, offset, length)).rejects.toThrow(/location/);
    const next = await run.call('validation-begin', model);
    await run.call('validation-append', next, '第一段', plan);
    const second = await run.call('validation-finish', next, metadata);
    expect(second).not.toBe(filename);
    expect(await fs.readdir(directory)).toHaveLength(3);
    expect(JSON.parse(await fs.readFile(filename, 'utf8'))).toEqual(report);
    expect(await fs.readFile(model, 'utf8')).toBe(document(50, 'iql'));
    await expect(run.call('validation-read', filename, offset, length)).rejects.toThrow(/location/);
});

it('discards abandoned, aborted or failed validations without replacing a checkpoint or earlier report', async () => {
    const run = setup();
    await run.call('choose', 'new');
    await run.call('write', run.filePath, document(50));
    const start = async () => {
        const token = await run.call('validation-begin', run.filePath);
        await run.call('validation-append', token, '第一段', plan);
        return token;
    };
    const filename = await run.call('validation-finish', await start(), metadata);
    const first = await fs.readFile(filename, 'utf8');
    const aborted = await start();
    await run.call('validation-abort', aborted);
    await expect(run.call('validation-finish', aborted, metadata)).rejects.toThrow(/closed/);
    const failed = await start();
    jest.spyOn(fs, 'rename').mockRejectedValueOnce(new Error('Disk unavailable'));
    await expect(run.call('validation-finish', failed, metadata)).rejects.toThrow('Disk unavailable');
    await run.call('validation-abort', failed);
    await expect(run.call('validation-append', await start(), '第一段', { steps: [] })).rejects.toThrow(/Invalid/);
    const abandoned = await start();
    run.event.sender.emit('render-process-gone');
    await expect(run.call('validation-append', abandoned, '第一段', plan)).rejects.toThrow(/closed/);
    expect(await fs.readdir(directory)).toHaveLength(2);
    expect(await fs.readFile(filename, 'utf8')).toBe(first);
    expect(await fs.readFile(run.filePath, 'utf8')).toBe(document(50));
});

it('serializes overlapping saves and reads so the last checkpoint wins', async () => {
    const run = setup();
    await run.call('choose', 'new');
    const writes = [10, 50, 100].map((steps) => run.call('write', run.filePath, document(steps)));
    const read = run.call('read', run.filePath);
    await Promise.all(writes);
    expect(await read).toBe(document(100));
    expect(await fs.readdir(directory)).toEqual(['model.json']);
});

it('leaves the last complete file intact after a failed replacement and permits retry', async () => {
    const run = setup();
    await run.call('choose', 'new');
    await run.call('write', run.filePath, document(10));
    jest.spyOn(fs, 'rename').mockRejectedValueOnce(new Error('Disk unavailable'));
    await expect(run.call('write', run.filePath, document(50))).rejects.toThrow('Disk unavailable');
    expect(await fs.readFile(run.filePath, 'utf8')).toBe(document(10));
    expect(await fs.readdir(directory)).toEqual(['model.json']);
    await run.call('write', run.filePath, document(100));
    expect(await run.call('read', run.filePath)).toBe(document(100));
});

it.each(['{broken', '{}', JSON.stringify({ version: 13, weights: [1] }), ' '.repeat(128 * 1024 * 1024 + 1)])(
    'rejects invalid or oversized writes without damaging a saved model %#', async (json) => {
        const run = setup();
        await run.call('choose', 'new');
        await run.call('write', run.filePath, document(10));
        await expect(run.call('write', run.filePath, json)).rejects.toThrow();
        expect(await fs.readFile(run.filePath, 'utf8')).toBe(document(10));
    });

it('reports missing, corrupt and oversized files without selecting them as the active model', async () => {
    const run = setup();
    await run.call('choose', 'open');
    await expect(run.call('read', run.filePath)).rejects.toThrow();
    await fs.writeFile(run.filePath, '{broken');
    await expect(run.call('read', run.filePath)).rejects.toThrow();
    await fs.truncate(run.filePath, 128 * 1024 * 1024 + 1);
    await expect(run.call('read', run.filePath)).rejects.toThrow(/too large/);
    expect(await run.call('current')).toBeNull();
});
