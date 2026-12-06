const fs = require('fs');
const os = require('os');
const path = require('path');
const { EventEmitter } = require('events');
const {
    LIVE_TELEMETRY_DATASET,
    LIVE_TELEMETRY_FIELDS,
    validateLiveTelemetryRow,
} = require('../../data/live-telemetry-dataset');
const { validateSourceFrame } = require('../../../electron/recording/telemetry-contract');
const {
    recordingStartFailure,
    validateRecordingStartConfig,
} = require('../../../electron/recording/recording-protocol');
const {
    RecordingSessionManager,
    workerLifecycleLogMessage,
} = require('../../../electron/recording/recording-session-manager');
const { RecordingWriter } = require('../../../electron/recording/workers/writer-worker');
const { RecordingView } = require('../../../electron/recording/workers/view-worker');
const { RecordedFileReader } = require('../../../electron/recording/workers/recorded-file-reader-worker');

describe('shared recording architecture', () => {
    it('uses clear console messages for recording worker lifecycle events', () => {
        expect(workerLifecycleLogMessage('reader', 'started')).toBe('[recording] collect worker started.');
        expect(workerLifecycleLogMessage('reader', 'ended')).toBe('[recording] collect worker ended.');
        expect(workerLifecycleLogMessage('writer', 'started')).toBe('[recording] write worker started.');
        expect(workerLifecycleLogMessage('writer', 'ended')).toBe('[recording] write worker ended.');
        expect(workerLifecycleLogMessage('view', 'started')).toBe('[recording] view worker started.');
        expect(workerLifecycleLogMessage('view', 'ended')).toBe('[recording] view worker ended.');
    });

    it('enforces the exhaustive standard flat telemetry contract', () => {
        expect(LIVE_TELEMETRY_FIELDS).toHaveLength(274);
        expect(Object.keys(LIVE_TELEMETRY_DATASET)).toHaveLength(274);
        expect(validateLiveTelemetryRow({
            Physics_speed_kmh: 120.5,
            Graphics_completed_lap: 2,
            Graphics_status: 1,
            Static_track: 'Spa',
        })).toEqual(expect.objectContaining({ ok: true }));
        expect(validateLiveTelemetryRow({ speedKph: 120.5 })).toEqual(expect.objectContaining({ ok: false }));
        expect(validateLiveTelemetryRow({ Graphics_car_id: [1, 2] })).toEqual(expect.objectContaining({ ok: false }));
        expect(validateSourceFrame({ game: 'acc', sample: { Graphics_status: 0 } }, 'acc'))
            .toEqual(expect.objectContaining({ ok: true }));
        expect(validateSourceFrame({ game: 'iracing', sample: { Graphics_status: 0 } }, 'acc'))
            .toEqual(expect.objectContaining({ ok: false }));
    });

    it('matches every field name and type in the documented catalog', () => {
        const catalog = fs.readFileSync(path.join(__dirname, '../../../tmp/telemetry-fields.md'), 'utf8');
        const documented = Object.fromEntries(Array.from(
            catalog.matchAll(/^(Physics|Graphics|Static)_[A-Za-z0-9_]+\s{2,}([^\r\n]+)$/gm),
            (match) => {
                const field = match[0].trim().split(/\s+/)[0];
                const documentedType = match[2].trim().replace(/\s+\(.+\)$/, '');
                const type = documentedType === 'integer[60]'
                    ? 'integer-array'
                    : documentedType.startsWith('array<') ? 'coordinates' : documentedType;
                return [field, type];
            },
        ));

        expect(Object.keys(documented)).toHaveLength(274);
        expect(LIVE_TELEMETRY_DATASET).toEqual(documented);
    });

    it('returns transport-safe discriminated failures for malformed and unknown games', () => {
        expect(validateRecordingStartConfig({})).toEqual({
            ok: false,
            error: expect.objectContaining({ type: 'malformed-recording-game' }),
        });
        expect(validateRecordingStartConfig({ game: 'not-a-game' })).toEqual({
            ok: false,
            error: expect.objectContaining({ type: 'unknown-recording-game' }),
        });
        expect(validateRecordingStartConfig({ game: 'acc' })).toBeNull();
        expect(validateRecordingStartConfig({ game: 'acc', video: true })).toBeNull();
        expect(validateRecordingStartConfig({ game: 'acc', video: 'true' })).toMatchObject({
            ok: false,
            error: { type: 'malformed-recording-game' },
        });
    });

    it('keeps manager construction and unsupported resolution side-effect free', async () => {
        const fork = jest.fn();
        const channel = jest.fn();
        const getMainWindow = jest.fn();
        const getReaderLaunchConfig = jest.fn().mockResolvedValue(
            recordingStartFailure('unsupported-recording-game', 'Coming soon.'),
        );
        const manager = new RecordingSessionManager({
            utilityProcess: { fork },
            MessageChannelMain: channel,
            getMainWindow,
            getReaderLaunchConfig,
            recordingDirectory: path.join(os.tmpdir(), 'acla-recording-manager-test'),
        });

        expect(fork).not.toHaveBeenCalled();
        expect(channel).not.toHaveBeenCalled();
        expect(getMainWindow).not.toHaveBeenCalled();
        expect(getReaderLaunchConfig).not.toHaveBeenCalled();

        await expect(manager.startSession({ game: 'iracing', ownerWebContentsId: 7 })).resolves.toEqual({
            ok: false,
            error: expect.objectContaining({ type: 'unsupported-recording-game' }),
        });
        expect(fork).not.toHaveBeenCalled();
        expect(channel).not.toHaveBeenCalled();
        expect(getMainWindow).not.toHaveBeenCalled();
    });

    it.each(['stop', 'save'])('coordinates the final video telemetry frame during %s', async (action) => {
        const directory = path.join(os.tmpdir(), 'acla-paired-recording');
        const game = 'acc';
        const filePath = path.join(directory, 'acc-recording.jsonl');
        const worker = (onMessage) => Object.assign(new EventEmitter(), { postMessage: jest.fn(onMessage) });
        const writer = worker(({ type }) => {
            if (type === 'initialize') writer.emit('message', { type: 'ready', game, filePath });
        });
        const view = worker(({ type }) => {
            if (type === 'initialize') view.emit('message', { type: 'ready', game });
        });
        const reportCommit = () => {
            writer.emit('message', { type: 'committed', game, fromSequence: 1, toSequence: 1, committedCount: 1 });
        };
        const reader = worker(({ type }) => {
            if (type === 'initialize') reader.emit('message', { type: 'ready', game, startedAt: 1 });
            if (type === 'stop') {
                reader.emit('message', { type: 'stopped', game });
                writer.emit('message', { type: 'finalized', game, filePath, writtenSamples: 1 });
                view.emit('message', { type: 'stopped', game });
            }
        });
        const manager = new RecordingSessionManager({
            utilityProcess: { fork: jest.fn().mockReturnValueOnce(writer).mockReturnValueOnce(view).mockReturnValueOnce(reader) },
            MessageChannelMain: jest.fn(() => ({ port1: {}, port2: {} })),
            getMainWindow: () => ({ webContents: { id: 7, postMessage: jest.fn() } }),
            getReaderLaunchConfig: () => ({ ok: true, config: { game, readerEntryPath: path.join(directory, 'reader.js'), readerOptions: {} } }),
            recordingDirectory: directory,
        });
        await manager.startSession({ game, video: true, ownerWebContentsId: 7 });
        expect(writer.postMessage).toHaveBeenCalledWith(expect.objectContaining({ type: 'initialize', video: true }), expect.any(Array));
        expect(reader.postMessage).toHaveBeenCalledWith(expect.objectContaining({
            type: 'initialize', readerOptions: expect.objectContaining({ pairedVideo: true }),
        }), expect.any(Array));
        const request = { ownerWebContentsId: 7, filePath, timestamp: 0, sample: { Physics_speed_kmh: 110 } };
        await expect(manager.recordVideoFrame({ ...request, ownerWebContentsId: 8 })).rejects.toThrow('active paired recording');
        await expect(manager.recordVideoFrame({ ...request, timestamp: 0.1 })).rejects.toThrow('start at zero');
        const onSaved = jest.fn();
        const saved = manager.recordVideoFrame(request).then(onSaved);
        expect(writer.postMessage).toHaveBeenLastCalledWith({ type: 'video-frame', timestamp: 0, sample: request.sample });
        const stopped = action === 'stop' ? manager.stopSession(7) : undefined;
        expect(reader.postMessage).not.toHaveBeenCalledWith({ type: 'stop' });
        writer.emit('message', { type: 'video-frame-accepted', game, timestamp: 0 });
        await new Promise((resolve) => setTimeout(resolve, 0));
        if (action === 'save') {
            await expect(manager.recordVideoFrame({ ...request, timestamp: 0.1 })).rejects.toThrow('not accepting');
        }
        expect(onSaved).not.toHaveBeenCalled();
        expect(reader.postMessage).not.toHaveBeenCalledWith({ type: 'stop' });
        reportCommit();
        await saved;
        expect(onSaved).toHaveBeenCalledTimes(1);
        if (action === 'save') {
            const finalization = { ownerWebContentsId: 7, filePath, frameCount: 1 };
            await expect(manager.waitForVideoFrames({ ...finalization, frameCount: 2 })).rejects.toThrow('frame counts');
            await expect(manager.waitForVideoFrames(finalization)).resolves.toBeUndefined();
            await expect(manager.recordVideoFrame({ ...request, timestamp: 0.1 })).rejects.toThrow();
        }
        await expect(stopped ?? manager.stopSession(7)).resolves.toEqual({ game, filePath, writtenSamples: 1 });
    });

    it('preserves source samples and keeps commit metadata in memory', async () => {
        const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'acla-writer-'));
        const progress = [];
        const parent = [];
        const writer = new RecordingWriter({
            game: 'acc',
            recordingDirectory: directory,
            progressPort: { postMessage: (message) => progress.push(message) },
            parentSend: (message) => parent.push(message),
        });
        try {
            const filePath = await writer.open();
            const samples = [
                { Physics_speed_kmh: 100, Graphics_status: 2 },
                { Physics_speed_kmh: 101, Graphics_status: 3 },
            ];
            samples.forEach((sample) => writer.acceptFrame({ game: 'acc', sample }));
            const result = await writer.end();
            const rows = fs.readFileSync(filePath, 'utf8').trim().split('\n').map(JSON.parse);

            expect(rows).toEqual(samples);
            samples.forEach((sample) => expect(sample).not.toHaveProperty('Graphics_analyst_session_time'));
            expect(rows[0]).not.toHaveProperty('game');
            expect(rows[0]).not.toHaveProperty('sequence');
            expect(result).toEqual({ filePath, writtenSamples: 2 });
            expect(progress).toEqual(expect.arrayContaining([
                expect.objectContaining({ type: 'committed', fromSequence: 1, toSequence: 2, committedCount: 2 }),
                expect.objectContaining({ type: 'final', writtenSamples: 2 }),
            ]));
            expect(parent).toEqual([
                expect.objectContaining({ type: 'committed', fromSequence: 1, toSequence: 2, committedCount: 2 }),
                expect.objectContaining({ type: 'finalized', writtenSamples: 2 }),
            ]);
        } finally {
            fs.rmSync(directory, { recursive: true, force: true });
        }
    });

    it('writes one telemetry row per video frame and acknowledges simulator packets independently', async () => {
        const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'acla-video-telemetry-'));
        const onReaderFrameAccepted = jest.fn();
        const parentSend = jest.fn();
        const writer = new RecordingWriter({
            game: 'iracing', video: true, recordingDirectory: directory, onReaderFrameAccepted,
            progressPort: { postMessage: jest.fn() }, parentSend,
        });
        try {
            const filePath = await writer.open();
            const sample = { Physics_speed_kmh: 100, Graphics_analyst_session_time: 2.5 };
            for (let index = 0; index < 130; index++) {
                writer.acceptFrame({ game: 'iracing', sample });
            }
            expect(onReaderFrameAccepted).toHaveBeenCalledTimes(130);
            expect(onReaderFrameAccepted).toHaveBeenLastCalledWith(130);
            expect(() => writer.acceptVideoFrame(0.001, sample)).toThrow('out-of-order');
            writer.acceptVideoFrame(0, sample);
            expect(() => writer.acceptVideoFrame(0, sample)).toThrow('out-of-order');
            writer.acceptVideoFrame(0.065, sample);
            await expect(writer.end()).resolves.toEqual({ filePath, writtenSamples: 2 });
            const rows = fs.readFileSync(filePath, 'utf8').trim().split('\n').map(JSON.parse);
            expect(rows).toEqual([
                { ...sample, Graphics_analyst_session_time: 0 },
                { ...sample, Graphics_analyst_session_time: 0.065 },
            ]);
            expect(parentSend).toHaveBeenNthCalledWith(1, expect.objectContaining({ type: 'committed', fromSequence: 1, toSequence: 1 }));
            expect(parentSend).toHaveBeenNthCalledWith(2, expect.objectContaining({ type: 'committed', fromSequence: 2, toSequence: 2 }));
            expect(sample.Graphics_analyst_session_time).toBe(2.5);
        } finally {
            if (writer.stream) await writer.end();
            fs.rmSync(directory, { recursive: true, force: true });
        }
    });

    it.each(['acc', 'iracing'])('preserves %s reader timestamps through disk flushes and shutdown', async (game) => {
        const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'acla-writer-clock-'));
        const createWriter = () => new RecordingWriter({
            game, recordingDirectory: directory,
            progressPort: { postMessage: jest.fn() }, parentSend: jest.fn(),
        });
        const writer = createWriter();
        let nextWriter;
        try {
            const filePath = await writer.open();
            const samples = [
                { Graphics_status: 2, Graphics_game_time: 2027.758 },
                { Graphics_status: 3, Graphics_game_time: 2027.758, Graphics_analyst_session_time: 1.25 },
                { Graphics_status: 0, Graphics_analyst_session_time: 4 },
                { Graphics_status: 2, Graphics_game_time: 0, Graphics_analyst_session_time: 999 },
            ];
            samples.forEach((sample) => writer.acceptFrame({ game, sample }));
            const ending = writer.end();
            writer.acceptFrame({ game, sample: { Graphics_status: 2, Graphics_game_time: 10 } });
            const result = await ending;
            writer.acceptFrame({ game, sample: { Graphics_status: 2 } });
            await expect(writer.end()).resolves.toEqual(result);
            expect(result.writtenSamples).toBe(4);
            expect(fs.readFileSync(filePath, 'utf8').trim().split('\n').map(JSON.parse)).toEqual(
                samples,
            );
            expect(samples[0]).not.toHaveProperty('Graphics_analyst_session_time');
            expect(samples[3].Graphics_analyst_session_time).toBe(999);

            nextWriter = createWriter();
            const nextFilePath = await nextWriter.open();
            nextWriter.acceptFrame({ game, sample: {
                Graphics_status: 2, Graphics_game_time: 100, Graphics_analyst_session_time: 0.5,
            } });
            await nextWriter.end();
            expect(JSON.parse(fs.readFileSync(nextFilePath, 'utf8'))).toEqual({
                Graphics_status: 2, Graphics_game_time: 100, Graphics_analyst_session_time: 0.5,
            });
        } finally {
            await writer.end();
            await nextWriter?.end();
            fs.rmSync(directory, { recursive: true, force: true });
        }
    });

    it('publishes every live frame immediately without batching', () => {
        const updates = [];
        const view = new RecordingView({
            game: 'acc',
            updatesPort: { postMessage: (message) => updates.push(message) },
            parentSend: jest.fn(),
        });
        const samples = [
            { Physics_speed_kmh: 100, Graphics_status: 2 },
            { Physics_speed_kmh: 101, Graphics_status: 2 },
        ];

        view.acceptFrame({ game: 'acc', sample: samples[0] });
        expect(updates).toEqual([expect.objectContaining({
            type: 'frame',
            sample: samples[0],
            sequence: 1,
        })]);

        view.acceptFrame({ game: 'acc', sample: samples[1] });
        expect(updates).toEqual([
            expect.objectContaining({ type: 'frame', sample: samples[0], sequence: 1 }),
            expect.objectContaining({ type: 'frame', sample: samples[1], sequence: 2 }),
        ]);
    });

    it('delivers optional capture timestamps through the recording view bridge', () => {
        const ipcRenderer = new EventEmitter();
        const contextBridge = { exposeInMainWorld: jest.fn() };
        jest.doMock('electron', () => ({ ipcRenderer, contextBridge }));
        try {
            jest.isolateModules(() => require('../preload'));
            const [, electronAPI] = contextBridge.exposeInMainWorld.mock.calls.find(([name]) => name === 'electronAPI');
            const onUpdate = jest.fn();
            electronAPI.onRecordingViewUpdate(onUpdate);
            const port = { start: jest.fn(), close: jest.fn(), postMessage: jest.fn() };
            ipcRenderer.emit('recording-view-port', { ports: [port] }, { game: 'acc' });

            const view = new RecordingView({
                game: 'acc',
                updatesPort: { postMessage: (data) => port.onmessage({ data }) },
                parentSend: jest.fn(),
            });
            const sample = { Physics_speed_kmh: 100 };
            view.acceptFrame({ game: 'acc', sample });
            view.acceptFrame({ game: 'acc', sample, capturedAtUs: 123456 });

            const [first, second] = onUpdate.mock.calls.map(([update]) => update);
            expect(first).not.toHaveProperty('capturedAtUs');
            expect(second).toEqual({ ...first, sequence: 2, capturedAtUs: 123456 });

            port.onmessage({ data: { ...second, sequence: 3, capturedAtUs: 1.5 } });
            expect(onUpdate).toHaveBeenCalledTimes(2);
            expect(port.close).toHaveBeenCalledTimes(1);
        } finally {
            jest.dontMock('electron');
        }
    });

    it('holds each saved-file chunk until its consumer acknowledges it', async () => {
        const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'acla-reader-'));
        const filePath = path.join(directory, 'acc-flow-control.jsonl');
        const rows = Array.from({ length: 251 }, (_, index) => ({ Physics_speed_kmh: index }));
        fs.writeFileSync(filePath, `${rows.map(JSON.stringify).join('\n')}\n`, 'utf8');
        const events = [];
        const parentEvents = [];
        let reader;
        const eventPort = {
            postMessage: (message) => {
                events.push(message);
                if (message.type === 'chunk') {
                    setTimeout(() => reader.acknowledgeChunk(message.chunkIndex), 0);
                }
            },
            close: jest.fn(),
        };
        reader = new RecordedFileReader({
            readId: 'flow-control-read',
            filePath,
            game: 'acc',
            purpose: 'consume',
            recordingDirectory: directory,
            eventPort,
            parentSend: (message) => parentEvents.push(message),
        });

        try {
            await reader.start();
            expect(events.filter((event) => event.type === 'chunk').map((event) => event.rows.length))
                .toEqual([250, 1]);
            expect(events.at(-1)).toEqual(expect.objectContaining({ type: 'complete', rowCount: 251 }));
            expect(parentEvents).toEqual([expect.objectContaining({ type: 'complete' })]);
        } finally {
            fs.rmSync(directory, { recursive: true, force: true });
        }
    });

    it('reads exactly a fixed committed prefix and ignores an incomplete trailing append', async () => {
        const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'acla-active-reader-'));
        const filePath = path.join(directory, 'acc-active.jsonl');
        const committedRows = [
            { Physics_speed_kmh: 100 },
            { Physics_speed_kmh: 101 },
        ];
        fs.writeFileSync(
            filePath,
            `${committedRows.map(JSON.stringify).join('\n')}\n{"Physics_speed_kmh":`,
            'utf8',
        );
        const events = [];
        let reader;
        const eventPort = {
            postMessage: (message) => {
                events.push(message);
                if (message.type === 'chunk') {
                    setTimeout(() => reader.acknowledgeChunk(message.chunkIndex), 0);
                }
            },
            close: jest.fn(),
        };
        reader = new RecordedFileReader({
            readId: 'active-prefix-read',
            filePath,
            game: 'acc',
            purpose: 'consume',
            recordingDirectory: directory,
            rowLimit: 2,
            eventPort,
            parentSend: jest.fn(),
        });

        try {
            await reader.start();
            expect(events.filter((event) => event.type === 'chunk').flatMap((event) => event.rows))
                .toEqual(committedRows);
            expect(events.at(-1)).toEqual(expect.objectContaining({ type: 'complete', rowCount: 2 }));
            expect(events.some((event) => event.type === 'error')).toBe(false);
        } finally {
            fs.rmSync(directory, { recursive: true, force: true });
        }
    });

    it('authorizes active-file snapshots only for the owning renderer, game, and file', () => {
        const directory = path.join(os.tmpdir(), 'acla-active-auth');
        const activeFilePath = path.join(directory, 'acc-active.jsonl');
        const manager = new RecordingSessionManager({
            utilityProcess: { fork: jest.fn() },
            MessageChannelMain: jest.fn(),
            getMainWindow: jest.fn(),
            getReaderLaunchConfig: jest.fn(),
            recordingDirectory: directory,
        });
        manager.active = {
            status: 'running',
            ownerWebContentsId: 7,
            game: 'acc',
            activeFilePath,
            committedRowCount: 12,
        };

        expect(manager.getActiveRecordedFileReadLimit({
            ownerWebContentsId: 7,
            game: 'acc',
            filePath: activeFilePath,
        })).toBe(12);
        expect(() => manager.getActiveRecordedFileReadLimit({
            ownerWebContentsId: 8,
            game: 'acc',
            filePath: activeFilePath,
        })).toThrow('another renderer');
        expect(() => manager.getActiveRecordedFileReadLimit({
            ownerWebContentsId: 7,
            game: 'iracing',
            filePath: activeFilePath,
        })).toThrow('game');
        expect(() => manager.getActiveRecordedFileReadLimit({
            ownerWebContentsId: 7,
            game: 'acc',
            filePath: path.join(directory, 'another.jsonl'),
        })).toThrow('active writer file');
    });
});
