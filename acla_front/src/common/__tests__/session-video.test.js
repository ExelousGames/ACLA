/** @jest-environment node */
const fs = require('fs/promises');
const os = require('os');
const path = require('path');
const { EventEmitter } = require('events');
const { runInThisContext } = require('vm');
const { Output, Mp4OutputFormat, BufferTarget, EncodedVideoPacketSource, EncodedPacket } = require('mediabunny');
const { registerSessionVideo } = require('../../../electron/session-video');

// Jest 27 defaults to the browser bundle. Electron resolves the Node export with FilePathSource.
jest.mock('mediabunny', () => jest.requireActual('mediabunny/dist/bundles/mediabunny.node.cjs'));

jest.mock('../../data/recorded-training-labels.json', () => ({
    cornerType: ['Configured corner', 'Multi-apex corner'],
    cornerAngle: ['Decreasing radius corner'],
    action: ['Warmup', 'Switch lane left', 'Switch lane right', 'Recover from wall contact'],
}));

let directory;
let handlers;
let event;
let telemetry;
let serveTrainingMedia;
let recordVideoFrame;
let waitForVideoFrames;

beforeEach(async () => {
    directory = await fs.mkdtemp(path.join(os.tmpdir(), 'acla-video-test-'));
    telemetry = path.join(directory, 'acc.jsonl');
    await fs.writeFile(telemetry, '{}\n');
    handlers = {};
    const contents = new EventEmitter();
    contents.id = 12;
    contents.mainFrame = {};
    event = { sender: contents, senderFrame: contents.mainFrame };
    recordVideoFrame = jest.fn().mockResolvedValue(undefined);
    waitForVideoFrames = jest.fn().mockResolvedValue(undefined);
    serveTrainingMedia = registerSessionVideo({ ipcMain: { handle: (name, callback) => { handlers[name] = callback; } },
        getMainWindow: () => ({ isDestroyed: () => false, webContents: contents }),
        getRecordingDirectory: () => directory, shell: { showItemInFolder: jest.fn() }, recordVideoFrame, waitForVideoFrames });
});
afterEach(async () => { await fs.rm(directory, { recursive: true, force: true }); });
const call = (name, ...args) => handlers[`session-video-${name}`](event, ...args);

async function videoBytes(times) {
    const target = new BufferTarget();
    const output = new Output({ target, format: new Mp4OutputFormat({ fastStart: 'fragmented' }) });
    const source = new EncodedVideoPacketSource('avc');
    output.addVideoTrack(source);
    await output.start();
    // Black 16×16 AVC key frame and two delta frames, encoded once to avoid needing WebCodecs in Jest.
    const frames = [
        '000000016742c00ad91ec044000003000400000300c83c4899200000000168cb83cb20000000016588840bf2628000abce',
        '00000001419a3817ea', '00000001419a54057a80',
    ];
    const decoderConfig = { codec: 'avc1.42c00a', codedWidth: 16, codedHeight: 16 };
    for (const [index, time] of times.entries()) {
        const data = Uint8Array.from(Buffer.from(frames[index], 'hex'));
        await source.add(new EncodedPacket(data, index ? 'delta' : 'key', time, 0.04), { decoderConfig });
    }
    await output.finalize();
    return new Uint8Array(target.buffer);
}

it('rejects a second video while recording and after saving without changing the first', async () => {
    const { filePath } = await call('create', telemetry);
    await expect(call('create', telemetry)).rejects.toThrow('Only one video is allowed per session');
    const video = await videoBytes([0]);
    await call('append', filePath, video);
    await call('frame', filePath, 0, { Graphics_status: 2 });
    await call('finish', filePath);
    await expect(call('create', telemetry)).rejects.toThrow('Only one video is allowed per session');
    expect(await fs.readFile(filePath)).toEqual(Buffer.from(video));
    expect(await call('list', telemetry)).toHaveLength(1);
});

it('rejects concurrent video creation for the same session', async () => {
    const results = await Promise.allSettled([call('create', telemetry), call('create', telemetry)]);
    expect(results.filter(result => result.status === 'fulfilled')).toHaveLength(1);
    expect(results.find(result => result.status === 'rejected').reason.message).toContain('Only one video');
    expect((await fs.readdir(directory)).filter(name => name.endsWith('.mp4.partial'))).toHaveLength(1);
});

it('recognizes an existing video on disk and allows a separate session to record', async () => {
    await fs.writeFile(`${telemetry}.video-1-abc.mp4`, Uint8Array.from([1]));
    await expect(call('create', telemetry)).rejects.toThrow('Only one video is allowed per session');
    const otherTelemetry = path.join(directory, 'other.jsonl');
    await fs.writeFile(otherTelemetry, '{}\n');
    await expect(call('create', otherTelemetry)).resolves.toHaveProperty('filePath');
});

it('persists ordered bytes and discovers clips again for the same telemetry file', async () => {
    const { filePath } = await call('create', telemetry);
    expect(filePath).toMatch(/\.mp4$/);
    const video = await videoBytes([0]);
    await call('append', filePath, video.subarray(0, 20));
    await call('append', filePath, video.subarray(20));
    await call('frame', filePath, 0, { Graphics_status: 2 });
    await expect(call('read', filePath, 0)).rejects.toThrow('not ready');
    await call('finish', filePath);
    expect(await call('list', telemetry)).toEqual([expect.objectContaining({ filePath, size: video.length, mimeType: 'video/mp4' })]);
    expect(await call('read', filePath, 2)).toEqual({
        data: Buffer.from(video.subarray(2)).toString('base64'), bytesRead: video.length - 2,
    });
    await fs.unlink(telemetry);
    expect(await call('list', telemetry)).toHaveLength(1);
    await call('delete', filePath);
    expect(await call('list', telemetry)).toEqual([]);
});

it('publishes the paired video only after its telemetry rows commit', async () => {
    const beforeCreateUs = Number(process.hrtime.bigint() / 1000n);
    const { filePath, captureClockUs } = await call('create', telemetry);
    expect(Number.isSafeInteger(captureClockUs)).toBe(true);
    expect(captureClockUs).toBeGreaterThanOrEqual(beforeCreateUs);
    expect(captureClockUs).toBeLessThanOrEqual(Number(process.hrtime.bigint() / 1000n));
    const sample = { Graphics_status: 2, Physics_speed_kmh: 70 };
    const video = await videoBytes([0, 0.04]);
    const appending = call('append', filePath, video);
    await expect(call('finish', filePath, true)).rejects.toThrow('Unknown video recording');
    await appending;
    await expect(call('create', telemetry)).rejects.toThrow('Only one video');
    await expect(call('frame', filePath, 0.1, sample)).rejects.toThrow('Invalid recorded video frame');
    await call('frame', filePath, 0, sample);
    await call('frame', filePath, 0.04, sample);
    await expect(call('frame', filePath, 0.04, sample)).rejects.toThrow('Invalid recorded video frame');
    expect(recordVideoFrame.mock.calls).toEqual([
        [{ ownerWebContentsId: 12, filePath: telemetry, timestamp: 0, sample }],
        [{ ownerWebContentsId: 12, filePath: telemetry, timestamp: 0.04, sample }],
    ]);
    let finishCommit;
    const pendingCommit = new Promise(resolve => { finishCommit = resolve; });
    let startedCommit;
    const commitStarted = new Promise(resolve => { startedCommit = resolve; });
    waitForVideoFrames.mockImplementationOnce(() => { startedCommit(); return pendingCommit; });

    const finishing = call('finish', filePath, true);
    await commitStarted;
    expect(waitForVideoFrames).toHaveBeenCalledWith({ ownerWebContentsId: 12, filePath: telemetry, frameCount: 2 });
    expect(await call('list', telemetry)).toEqual([]);
    await expect(fs.stat(filePath)).rejects.toHaveProperty('code', 'ENOENT');
    finishCommit();
    await finishing;

    expect(await call('list', telemetry)).toEqual([expect.objectContaining({ filePath, size: video.length })]);
    await expect(call('frame', filePath, 0.08, sample)).rejects.toThrow('Invalid recorded video frame');
});

it('matches by presentation time across encoder reordering and clock rounding', async () => {
    const { filePath } = await call('create', telemetry);
    await call('append', filePath, await videoBytes([0, 0.08, 1 / 30]));
    for (const time of [0, 0.033333, 0.08]) await call('frame', filePath, time, { Graphics_status: 2 });
    await call('finish', filePath, true);
    expect(await call('list', telemetry)).toHaveLength(1);
});

it.each([
    ['extra video frame', [0, 0.04, 0.08], [0, 0.04]],
    ['missing video frame', [0, 0.04], [0, 0.04, 0.08]],
    ['wrong timestamp', [0, 0.06, 0.08], [0, 0.04, 0.08]],
    ['duplicate timestamp', [0, 0.04, 0.04], [0, 0.04, 0.08]],
    ['missing telemetry', [0], []],
    ['empty video', [], [0]],
])('discards the MP4 when pairing fails (%s)', async (_reason, frames, rows) => {
    // An older caller passing the former "unpaired" flag cannot bypass the check.
    const { filePath } = await call('create', telemetry, false);
    if (frames.length) await call('append', filePath, await videoBytes(frames));
    for (const time of rows) await call('frame', filePath, time, { Graphics_status: 2 });
    await expect(call('finish', filePath, true)).rejects.toThrow(/video.*telemetry/i);
    expect(await fs.readdir(directory)).toEqual([path.basename(telemetry)]);
});

it('discards a paired video if its telemetry rows cannot commit', async () => {
    const { filePath } = await call('create', telemetry);
    await call('append', filePath, Uint8Array.from([1, 2, 3]));
    await call('frame', filePath, 0, { Graphics_status: 2 });
    waitForVideoFrames.mockRejectedValueOnce(new Error('Telemetry write failed'));

    await expect(call('finish', filePath, true)).rejects.toThrow('Telemetry write failed');

    expect(await fs.readdir(directory)).toEqual([path.basename(telemetry)]);
});

it('discards an unreadable video even if its telemetry committed', async () => {
    const { filePath } = await call('create', telemetry);
    await call('append', filePath, Uint8Array.from([1, 2, 3]));
    await call('frame', filePath, 0, { Graphics_status: 2 });
    await expect(call('finish', filePath, true)).rejects.toThrow();
    expect(await fs.readdir(directory)).toEqual([path.basename(telemetry)]);
});

it('allows cancellation when no frame has a telemetry match', async () => {
    const { filePath } = await call('create', telemetry);
    await call('finish', filePath, false);
    expect(waitForVideoFrames).not.toHaveBeenCalled();
    expect(await fs.readdir(directory)).toEqual([path.basename(telemetry)]);
});

it('only lists MP4 recordings and rejects WebM file operations', async () => {
    const legacyPath = `${telemetry}.video-1-abc.webm`;
    await fs.writeFile(legacyPath, Uint8Array.from([1, 2]));
    const filePath = `${telemetry}.video-1-def.mp4`;
    await fs.writeFile(filePath, Uint8Array.from([3, 4]));
    expect(await call('list', telemetry)).toEqual([
        expect.objectContaining({ filePath: await fs.realpath(filePath), mimeType: 'video/mp4', size: 2 }),
    ]);
    await expect(call('read', legacyPath, 0)).rejects.toThrow('Invalid video file');
    await expect(call('reveal', legacyPath)).rejects.toThrow('Invalid video file');
    await expect(call('delete', legacyPath)).rejects.toThrow('Invalid video file');
});

it('leaves a crashed recording undiscoverable and rejects stale writes after recovery', async () => {
    const { filePath } = await call('create', telemetry);
    await call('append', filePath, Uint8Array.from([1]));
    event.sender.emit('render-process-gone');
    expect(await call('list', telemetry)).toEqual([]);
    await expect(call('read', filePath, 0)).rejects.toHaveProperty('code', 'ENOENT');
    await expect(call('create', telemetry)).resolves.toHaveProperty('filePath');
    await expect(call('append', filePath, Uint8Array.from([2]))).rejects.toThrow('Invalid video write');
});

it('rejects foreign frames, unrelated files, and oversized chunks', async () => {
    await expect(handlers['session-video-list']({ ...event, senderFrame: {} }, telemetry)).rejects.toThrow('main workspace');
    await expect(call('read', telemetry, 0)).rejects.toThrow('Invalid video file');
    await expect(call('delete', __filename)).rejects.toThrow('outside');
    const { filePath } = await call('create', telemetry);
    await expect(call('append', filePath, new Uint8Array(512 * 1024 + 1))).rejects.toThrow('Invalid video write');
    await expect(call('read', filePath, -1)).rejects.toThrow('not ready');
});

it('saves and reloads independent annotations with both filenames', async () => {
    const first = path.join(directory, 'first.webm');
    const second = path.join(directory, 'second.mp4');
    await Promise.all([fs.writeFile(first, 'video one'), fs.writeFile(second, 'video two')]);
    const selected = { version: 2, videoFileName: 'first.webm', telemetryFileName: 'acc.jsonl', game: 'acc',
        ranges: [{ start: 1, end: 3, labels: { cornerType: 'Configured corner' } }, { start: 1, end: 3 },
            { start: 2, end: 3.5, labels: { action: 'Switch lane left' } }, { start: 3.5, end: 5, labels: { action: 'Switch lane right' } },
            { start: 5, end: 6 }] };
    const other = { ...selected, videoFileName: 'second.mp4', game: 'iracing', ranges: null, fullRecordingLabels: { action: 'Warmup' } };
    await expect(call('training-read', first)).resolves.toBeNull();
    const draft = { ...selected,
        ranges: [{ start: 1, end: 3, label: '  configured corner ' },
            { ...selected.ranges[1], label: ' ' }, ...selected.ranges.slice(2, 4), { ...selected.ranges[4], label: 'Shift down' }] };
    await expect(call('training-write', first, telemetry, draft)).resolves.toMatchObject({ selection: selected });
    await call('training-write', second, telemetry, other);
    await expect(call('training-read', first)).resolves.toEqual(selected);
    await expect(call('training-read', second)).resolves.toEqual(other);
    const withoutGame = { version: 2, videoFileName: 'second.mp4', telemetryFileName: 'acc.jsonl', ranges: [] };
    await call('training-write', second, telemetry, { ranges: [], game: null });
    await expect(call('training-read', second)).resolves.toEqual(withoutGame);
    await expect(call('training-write', first, telemetry, { ...selected, ranges: [{ start: 2, end: 4 }, { start: 1, end: 3 }] }))
        .rejects.toThrow('sorted by start time');
    await expect(call('training-write', first, telemetry, { ranges: [{ start: 2, end: 2 }] }))
        .rejects.toThrow('an end after the start');
    await expect(call('training-write', first, telemetry, { ranges: [{ start: 1, end: 2, label: 123 }] }))
        .rejects.toThrow('Training range labels must be text');
    await expect(call('training-write', first, telemetry, { ...selected, game: 'unknown' }))
        .rejects.toThrow('Choose a recognized simulator');
    expect(JSON.parse(await fs.readFile(`${first}.training-ranges.json`, 'utf8'))).toEqual(selected);
    expect(await fs.readFile(first, 'utf8')).toBe('video one');
    expect(await fs.readFile(second, 'utf8')).toBe('video two');
    await expect(call('training-write', telemetry, telemetry, selected)).rejects.toThrow('Choose a local video');
    await expect(handlers['session-video-training-write']({ ...event, senderFrame: {} }, first, telemetry, selected)).rejects.toThrow('main workspace');
});

it('supports 2,000 fully labeled clips and rejects excess ranges and oversized files', async () => {
    const video = path.join(directory, 'long.mp4');
    await fs.writeFile(video, 'video');
    const labels = { cornerType: 'Multi-apex corner', cornerAngle: 'Decreasing radius corner', action: 'Recover from wall contact' };
    const ranges = Array.from({ length: 2000 }, () => ({
        start: 1.2345678901234567e-100, end: 2.3456789012345678e-100, labels, outcome: 'success',
    }));
    await call('training-write', video, telemetry, { ranges });
    await expect(call('training-write', video, telemetry, { ranges: [...ranges, ranges[0]] })).rejects.toThrow('Invalid training range file');
    expect((await call('training-read', video)).ranges).toEqual(ranges);
    await fs.appendFile(`${video}.training-ranges.json`, ' '.repeat(1024 * 1024));
    await expect(call('training-read', video)).rejects.toThrow('Invalid training range file');
});

it('keeps session keys across restarts and source edits while renewing media access', async () => {
    const video = path.join(directory, 'camera.webm');
    const annotation = video + '.training-ranges.json';
    await fs.writeFile(video, 'video');
    const first = await call('training-write', video, telemetry, { ranges: null, fullRecordingLabel: ' warmup ' });
    const { sessionKey, videoSourceId, telemetrySourceId } = first;
    const keys = { sessionKey, videoSourceId, telemetrySourceId };
    for (const key of Object.values(keys)) expect(key).toMatch(/^[a-f0-9]{64}$/);

    registerSessionVideo({ ipcMain: { handle: (name, callback) => { handlers[name] = callback; } },
        getMainWindow: () => ({ isDestroyed: () => false, webContents: event.sender }) });
    const [reopened] = await call('training-scan', [annotation]);
    expect(reopened).toMatchObject(keys);
    expect(reopened.id).not.toBe(first.id);
    expect(reopened.videoUrl).not.toBe(first.videoUrl);
    expect(reopened.telemetryUrl).not.toBe(first.telemetryUrl);
    await expect(call('training-update', sessionKey, { ranges: null })).rejects.toThrow('Open the training annotation');

    const other = path.join(directory, 'other.json');
    await fs.copyFile(annotation, other);
    const duplicate = await call('training-open', other);
    expect(duplicate.sessionKey).not.toBe(sessionKey);
    expect(duplicate).toMatchObject({ videoSourceId, telemetrySourceId });
    const edited = await call('training-update', reopened.id, { ranges: [{ start: 1, end: 2 }] });
    expect(edited).toMatchObject(keys);
    await fs.appendFile(telemetry, '{}\n');
    await fs.writeFile(video, 'updated video');
    await expect(call('training-open', annotation)).resolves.toMatchObject(keys);
});

it('edits renamed annotations in place and streams byte ranges for video seeking', async () => {
    global.Headers = runInThisContext('Headers');
    global.Response = runInThisContext('Response');
    const video = path.join(directory, 'camera.webm');
    const annotation = path.join(directory, 'turns.json');
    await fs.writeFile(video, '0123456789');
    await fs.writeFile(annotation, JSON.stringify({ version: 2, videoFileName: 'camera.webm', telemetryFileName: 'acc.jsonl',
        game: 'iracing', ranges: [{ start: 1, end: 2, label: 'Clean corner' }] }));
    const { id, videoUrl, telemetryUrl, selection, name } = await call('training-open', annotation);
    expect(name).toBe('turns.json');
    expect(selection).toMatchObject({ videoFileName: 'camera.webm', telemetryFileName: 'acc.jsonl', game: 'iracing',
        ranges: [{ start: 1, end: 2 }] });
    expect(selection.ranges[0]).not.toHaveProperty('labels');
    expect(JSON.parse(await fs.readFile(annotation, 'utf8')).ranges[0].label).toBe('Clean corner');
    const ranges = [{ start: 2, end: 3, label: 'Clean corner' }, { start: 2.5, end: 3.5 }];
    const updated = { ...selection, ranges: [{ start: 2, end: 3 }, ranges[1]] };
    await expect(call('training-update', id, { ranges })).resolves.toMatchObject({ id, name, selection: updated });
    expect(JSON.parse(await fs.readFile(annotation, 'utf8'))).toEqual(updated);
    await expect(call('training-open', annotation)).resolves.toMatchObject({ selection: updated });
    await call('training-update', id, { ranges, game: null });
    const withoutGame = (await call('training-open', annotation)).selection;
    expect(withoutGame).not.toHaveProperty('game');
    expect(await fs.readdir(directory)).toHaveLength(3);
    const request = (url, range) => ({ url, method: 'GET', headers: new Headers(range ? { range } : {}) });
    try {
        const part = await serveTrainingMedia(request(videoUrl, 'bytes=3-5'));
        expect(part.status).toBe(206);
        expect(part.headers.get('content-range')).toBe('bytes 3-5/10');
        expect(part.headers.get('access-control-expose-headers')).toContain('Content-Range');
        expect(await part.text()).toBe('345');
        expect(await (await serveTrainingMedia(request(telemetryUrl))).text()).toBe('{}\n');
        expect((await serveTrainingMedia(request(videoUrl, 'bytes=12-'))).status).toBe(416);
        event.sender.emit('render-process-gone');
        expect((await serveTrainingMedia(request(videoUrl))).status).toBe(404);
        await expect(call('training-update', id, selection)).rejects.toThrow('Open the training annotation before editing it');
    } finally {
        delete global.Headers;
        delete global.Response;
    }
});

it('migrates a full recording label and clears it when clips are selected', async () => {
    const video = path.join(directory, 'aligned.mp4');
    await fs.writeFile(video, 'video');
    await expect(call('training-write', video, telemetry, { ranges: null, fullRecordingLabel: 'Cornering' }))
        .resolves.toHaveProperty('selection', { version: 2, videoFileName: 'aligned.mp4', telemetryFileName: 'acc.jsonl', ranges: null });
    const { id, selection } = await call('training-write', video, telemetry, { ranges: null, fullRecordingLabel: '  Warmup ' });
    expect(selection.fullRecordingLabels).toEqual({ action: 'Warmup' });
    expect(selection).not.toHaveProperty('fullRecordingLabel');
    await expect(call('training-read', video)).resolves.toEqual(selection);
    await expect(call('training-update', id, { ranges: null })).resolves.toMatchObject({ selection: { ranges: null } });
    expect(await call('training-read', video)).not.toHaveProperty('fullRecordingLabels');
    await call('training-update', id, { ranges: null, fullRecordingLabels: selection.fullRecordingLabels });
    await call('training-update', id, { ranges: [{ start: 0, end: 1 }], fullRecordingLabels: selection.fullRecordingLabels });
    expect(await call('training-read', video)).not.toHaveProperty('fullRecordingLabels');
});

it('round-trips independent clip outcomes and rejects invalid changes without replacing the saved selection', async () => {
    const video = path.join(directory, 'outcomes.mp4');
    await fs.writeFile(video, 'video');
    const labels = { cornerType: 'Configured corner', cornerAngle: 'Decreasing radius corner', action: 'Switch lane right' };
    const ranges = [{ start: 0, end: 1, labels, outcome: 'success' },
        { start: 1, end: 2, outcome: 'failed' }, { start: 2, end: 3 }];
    const { id, selection } = await call('training-write', video, telemetry, { ranges: [
        { ...ranges[0], label: 'Warmup', labels: { ...labels, action: '  switch LANE right  ' } },
        { ...ranges[1], labels: { cornerAngle: ' ' } }, ranges[2],
    ] });
    expect(selection.ranges).toEqual(ranges);
    await expect(call('training-read', video)).resolves.toEqual(selection);
    await expect(call('training-write', video, telemetry, { ranges: [{ start: 1, end: 2, outcome: 'maybe' }] }))
        .rejects.toThrow('Training clip outcome');
    await expect(call('training-update', id, { ranges: null, fullRecordingOutcome: 1 })).rejects.toThrow('Training clip outcome');
    await expect(call('training-read', video)).resolves.toEqual(selection);

    const full = { ranges: null, fullRecordingLabels: labels, fullRecordingOutcome: 'failed' };
    await call('training-update', id, full);
    await expect(call('training-read', video)).resolves.toEqual({ ...selection, ...full });
    await call('training-update', id, { ranges: null });
    await expect(call('training-read', video)).resolves.toEqual({ ...selection, ranges: null });
    await call('training-write', video, telemetry, full);
    await expect(call('training-read', video)).resolves.toEqual({ ...selection, ...full });
    await call('training-update', id, { ...full, ranges });
    await expect(call('training-read', video)).resolves.toEqual(selection);
});

it('rejects misplaced and malformed clip labels without overwriting valid annotations', async () => {
    const video = path.join(directory, 'categories.mp4');
    await fs.writeFile(video, 'video');
    const { id, selection } = await call('training-write', video, telemetry, { ranges: null, fullRecordingLabels: { action: 'Warmup' } });
    for (const labels of [{ action: 'Configured corner' }, { cornerType: 'Warmup' }, { cornerAngle: 'Unknown' },
        { action: 42 }, { outcome: 'success' }, ['Warmup'], null]) {
        await expect(call('training-update', id, { ranges: null, fullRecordingLabels: labels })).rejects.toThrow(/label/);
        await expect(call('training-write', video, telemetry, { ranges: [{ start: 0, end: 1, labels }] })).rejects.toThrow(/label/);
    }
    await expect(call('training-read', video)).resolves.toEqual(selection);
});

it('migrates legacy clip labels and drops obsolete timing metadata only on save', async () => {
    const video = path.join(directory, 'camera.webm');
    const annotation = `${video}.training-ranges.json`;
    const ranges = [{ start: 1, end: 2, labels: { cornerAngle: 'Decreasing radius corner' }, outcome: 'failed' }];
    const selection = { version: 2, videoFileName: 'camera.webm', telemetryFileName: 'acc.jsonl', ranges };
    const legacy = { ...selection, ranges: [{ start: 1, end: 2, label: 'Decreasing radius corner', outcome: 'failed' }],
        offsetSeconds: -0.2, timerAlignment: { field: 'Graphics_current_time' } };
    await Promise.all([fs.writeFile(video, 'video'), fs.writeFile(annotation, JSON.stringify(legacy))]);

    await expect(call('training-read', video)).resolves.toEqual(selection);
    const opened = await call('training-open', annotation);
    expect(opened.selection).toEqual(selection);
    expect(JSON.parse(await fs.readFile(annotation, 'utf8'))).toEqual(legacy);

    await expect(call('training-update', opened.id, legacy)).resolves.toHaveProperty('selection', selection);
    expect(JSON.parse(await fs.readFile(annotation, 'utf8'))).toEqual(selection);
});

it('retains legacy sidecars and rejects missing or out-of-folder media in imported JSON', async () => {
    const video = `${telemetry}.video-1-abc.mp4`;
    const annotation = `${video}.training-ranges.json`;
    const legacy = { version: 1, ranges: null };
    await fs.writeFile(video, 'video');
    await fs.writeFile(annotation, JSON.stringify({ ...legacy, fullRecordingLabel: 'Cornering' }));
    await expect(call('training-read', video)).resolves.toEqual(legacy);
    const opened = await call('training-open', annotation);
    expect(opened).toMatchObject({ selection: {
        ...legacy, version: 2, videoFileName: path.basename(video), telemetryFileName: 'acc.jsonl',
    } });
    const updated = { ...opened.selection, game: 'acc' };
    await expect(call('training-write', video, telemetry, { ranges: null, game: 'acc' }))
        .resolves.toMatchObject({ selection: updated });
    await expect(call('training-read', video)).resolves.toEqual(updated);
    const correctedTelemetry = path.join(directory, 'corrected.jsonl');
    await fs.writeFile(correctedTelemetry, '{}\n');
    await expect(call('training-write', video, correctedTelemetry, { ranges: null }))
        .resolves.toHaveProperty('selection', { version: 2, videoFileName: path.basename(video), telemetryFileName: 'corrected.jsonl',
            ranges: null });
    const changed = { ...legacy, version: 2, videoFileName: path.basename(video), telemetryFileName: 'missing.jsonl' };
    await fs.writeFile(annotation, JSON.stringify(changed));
    await expect(call('training-open', annotation)).rejects.toThrow('Put missing.jsonl in the same folder');
    await fs.writeFile(annotation, JSON.stringify({ ...changed, telemetryFileName: '../acc.jsonl' }));
    await expect(call('training-open', annotation)).rejects.toThrow('Invalid training range file');
});

it('finds legacy and renamed annotations in a folder selection and reports broken pairs', async () => {
    const nested = path.join(directory, 'session');
    await fs.mkdir(nested);
    const legacyVideo = `${telemetry}.video-1-abc.mp4`;
    const sidecar = `${legacyVideo}.training-ranges.json`;
    const renamed = path.join(nested, 'corners.json');
    const missing = path.join(nested, 'missing.training-ranges.json');
    const malformed = path.join(nested, 'bad.training-ranges.json');
    const unrelated = path.join(directory, 'settings.json');
    const legacy = { version: 1, ranges: null };
    const selection = { version: 2, videoFileName: 'camera.mp4', telemetryFileName: 'inputs.jsonl',
        ranges: [{ start: 1, end: 2 }] };
    await Promise.all([
        fs.writeFile(legacyVideo, 'video'),
        fs.writeFile(sidecar, JSON.stringify(legacy)),
        fs.writeFile(path.join(nested, 'camera.mp4'), 'video'),
        fs.writeFile(path.join(nested, 'inputs.jsonl'), '{}\n'),
        fs.writeFile(renamed, JSON.stringify({ ...selection, ranges: [{ ...selection.ranges[0], label: 'Shift up' }] })),
        fs.writeFile(missing, JSON.stringify({ ...selection, telemetryFileName: path.basename(telemetry) })),
        fs.writeFile(malformed, '{'),
        fs.writeFile(unrelated, JSON.stringify({ version: 2, enabled: true })),
    ]);

    const files = [sidecar, unrelated, renamed, missing, malformed];
    const found = await call('training-scan', files);
    expect(found).toEqual([
        expect.objectContaining({ name: path.basename(sidecar), selection: { ...legacy, version: 2,
            videoFileName: path.basename(legacyVideo), telemetryFileName: path.basename(telemetry) } }),
        null,
        expect.objectContaining({ name: 'corners.json', selection }),
        { error: 'Put acc.jsonl in the same folder as this annotation.' },
        { error: expect.any(String) },
    ]);
    await expect(call('training-update', found[2].id, { ranges: [] })).resolves.toMatchObject({
        selection: { ...selection, ranges: [] },
    });
    await expect(handlers['session-video-training-scan']({ ...event, senderFrame: {} }, files)).rejects.toThrow('main workspace');
});
