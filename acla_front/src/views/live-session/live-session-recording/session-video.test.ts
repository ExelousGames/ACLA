import { ReadableStream, WritableStream } from 'stream/web';
import { liveTelemetryStore } from '../live-telemetry-store';
import { recordSessionVideo } from './session-video';

function deferred<T = void>() {
    let resolve!: (value: T) => void;
    const promise = new Promise<T>(done => { resolve = done; });
    return { promise, resolve };
}

const mockStart = jest.fn();
const mockFinalize = jest.fn();
const mockCancel = jest.fn();
const mockAdd = jest.fn();
const mockAddVideoTrack = jest.fn();
const mockMp4Format = jest.fn();
let mockTarget: WritableStream<Uint8Array>;

jest.mock('mediabunny', () => ({
    AppendOnlyStreamTarget: class {
        constructor(target: typeof mockTarget) { mockTarget = target; }
    },
    Mp4OutputFormat: class {
        constructor(options: unknown) { mockMp4Format(options); }
    },
    Output: class {
        start = mockStart;
        finalize = mockFinalize;
        cancel = mockCancel;
        addVideoTrack = mockAddVideoTrack;
    },
    VideoSampleSource: class { add = mockAdd; },
    VideoSample: class {
        constructor(frame: VideoFrame, timing: { timestamp: number; duration: number }) {
            Object.assign(this, { close: () => frame.close(), ...timing });
        }
    },
}));

let sourceReady: ReturnType<typeof deferred<void>>;
let sourceController: ReadableStreamDefaultController<VideoFrame>;
const mockTrack = { getSettings: () => ({ frameRate: 20 }) };
const stream = { getVideoTracks: () => [mockTrack] } as unknown as MediaStream;

function frame(timestamp: number, duration?: number) {
    return { timestamp, duration, close: jest.fn() } as unknown as VideoFrame;
}

function capture(onError = jest.fn()) {
    return recordSessionVideo(stream, 'telemetry.jsonl', onError);
}

function publishTelemetry(sequence: number) {
    const sample = { Graphics_status: 2, Physics_speed_kmh: sequence };
    liveTelemetryStore.publishFrame({ type: 'frame', game: 'acc', sample, sequence, committedSequence: 0, committedCount: 0 });
    return sample;
}

beforeEach(() => {
    jest.clearAllMocks();
    liveTelemetryStore.resetSession();
    publishTelemetry(1);
    mockStart.mockResolvedValue(undefined);
    mockFinalize.mockResolvedValue(undefined);
    mockCancel.mockResolvedValue(undefined);
    mockAdd.mockResolvedValue(undefined);
    window.sessionVideo = {
        create: jest.fn().mockResolvedValue({ filePath: 'video.mp4', startedAt: 1 }),
        append: jest.fn().mockResolvedValue(undefined), finish: jest.fn().mockResolvedValue(undefined),
        recordFrame: jest.fn().mockResolvedValue(undefined),
        list: jest.fn().mockResolvedValue([]), read: jest.fn(), delete: jest.fn(), reveal: jest.fn(),
    };

    sourceReady = deferred();
    Object.defineProperty(window, 'WritableStream', { configurable: true, value: WritableStream });
    Object.defineProperty(window, 'VideoEncoder', { configurable: true, value: jest.fn() });
    Object.defineProperty(window, 'MediaStreamTrackProcessor', { configurable: true, value: jest.fn(() => ({
        readable: new ReadableStream<VideoFrame>({ start(controller) {
            sourceController = controller as unknown as ReadableStreamDefaultController<VideoFrame>;
            sourceReady.resolve();
        } }),
    })) });
});

afterEach(() => {
    delete window.sessionVideo;
    for (const name of ['MediaStreamTrackProcessor', 'VideoEncoder', 'WritableStream']) Reflect.deleteProperty(window, name);
    jest.restoreAllMocks();
});

it('records one telemetry snapshot at each encoded frame time on the MP4 clock', async () => {
    const first = frame(2200000);
    const second = frame(2265021, 42000);
    const duplicate = frame(2265022);
    const invalid = frame(NaN);
    const adding = deferred();
    const encoded = deferred();
    mockAdd.mockImplementationOnce(() => { adding.resolve(); return encoded.promise; });
    const pending = capture();
    await sourceReady.promise;
    sourceController.enqueue(first);
    await adding.promise;
    const nextTelemetry = publishTelemetry(2);
    expect(window.sessionVideo!.recordFrame).not.toHaveBeenCalled();
    encoded.resolve();
    sourceController.enqueue(second);
    sourceController.enqueue(duplicate);
    sourceController.enqueue(invalid);
    sourceController.close();
    await new Promise<void>(resolve => setTimeout(resolve, 0));
    await pending.stop();

    expect(MediaStreamTrackProcessor).toHaveBeenCalledWith({ track: mockTrack, maxBufferSize: 8 });
    expect(mockMp4Format).toHaveBeenCalledWith({ fastStart: 'fragmented', minimumFragmentDuration: 1 });
    expect(window.sessionVideo!.create).toHaveBeenCalledWith('telemetry.jsonl', true);
    expect(mockAdd).toHaveBeenNthCalledWith(1, expect.objectContaining({ timestamp: 0, duration: 0.05 }));
    expect(mockAdd).toHaveBeenNthCalledWith(2, expect.objectContaining({ timestamp: 0.065017, duration: 0.042 }));
    expect(mockAdd).toHaveBeenCalledTimes(2);
    expect(window.sessionVideo!.recordFrame).toHaveBeenNthCalledWith(1, 'video.mp4', 0, { Graphics_status: 2, Physics_speed_kmh: 1 });
    expect(window.sessionVideo!.recordFrame).toHaveBeenNthCalledWith(2, 'video.mp4', 0.065017, nextTelemetry);
    expect(window.sessionVideo!.recordFrame).toHaveBeenCalledTimes(2);
    expect(first.close).toHaveBeenCalledTimes(1);
    expect(second.close).toHaveBeenCalledTimes(1);
    expect(duplicate.close).toHaveBeenCalledTimes(1);
    expect(invalid.close).toHaveBeenCalledTimes(1);
    expect(window.sessionVideo!.finish).toHaveBeenCalledWith('video.mp4', true);
});

it('starts the video clock with the first frame that has a current telemetry sample', async () => {
    liveTelemetryStore.beginStream();
    const skipped = frame(10000);
    const pending = capture();
    await sourceReady.promise;
    sourceController.enqueue(skipped);
    await new Promise<void>(resolve => setTimeout(resolve, 0));
    expect(skipped.close).toHaveBeenCalledTimes(1);
    expect(mockStart).not.toHaveBeenCalled();
    const telemetry = publishTelemetry(1);
    sourceController.enqueue(frame(20000));
    sourceController.close();
    await new Promise<void>(resolve => setTimeout(resolve, 0));
    await pending.stop();

    expect(mockAdd).toHaveBeenCalledTimes(1);
    expect(window.sessionVideo!.recordFrame).toHaveBeenCalledTimes(1);
    expect(window.sessionVideo!.recordFrame).toHaveBeenCalledWith('video.mp4', 0, telemetry);
});

it('reports unavailable recording without creating a file', () => {
    Reflect.deleteProperty(window, 'VideoEncoder');
    expect(() => capture()).toThrow('Local video recording is unavailable');
    expect(window.sessionVideo!.create).not.toHaveBeenCalled();
});

it('waits for pending MP4 bytes before finishing and splits writes at the bridge limit', async () => {
    const adding = deferred();
    const writing = deferred();
    const append = window.sessionVideo!.append as jest.Mock;
    append.mockImplementationOnce(() => { writing.resolve(); return appending.promise; });
    const appending = deferred();
    mockAdd.mockImplementationOnce(() => { adding.resolve(); return Promise.resolve(); });
    mockFinalize.mockImplementationOnce(async () => {
        const writer = mockTarget.getWriter();
        await writer.write(new Uint8Array(512 * 1024 + 5));
        await writer.close();
    });
    const pending = capture();
    await sourceReady.promise;
    sourceController.enqueue(frame(10000));
    await adding.promise;
    const stopping = pending.stop();
    await writing.promise;
    expect(window.sessionVideo!.finish).not.toHaveBeenCalled();
    appending.resolve();
    await stopping;

    expect(append.mock.calls.map(([, bytes]) => bytes.byteLength)).toEqual([512 * 1024, 5]);
    expect(window.sessionVideo!.finish).toHaveBeenCalledWith('video.mp4', true);
});

it('cancels a pending start without opening the encoder', async () => {
    const creating = deferred<{ filePath: string }>();
    const requested = deferred();
    (window.sessionVideo!.create as jest.Mock).mockImplementationOnce(() => {
        requested.resolve();
        return creating.promise;
    });
    const pending = capture();
    await requested.promise;
    const stopping = pending.stop();
    creating.resolve({ filePath: 'video.mp4' });
    await stopping;

    expect(MediaStreamTrackProcessor).not.toHaveBeenCalled();
    expect(mockStart).not.toHaveBeenCalled();
    expect(window.sessionVideo!.finish).toHaveBeenCalledWith('video.mp4', false);
});

it('finishes an empty recording without starting the encoder', async () => {
    const pending = capture();
    await sourceReady.promise;
    await pending.stop();

    expect(mockStart).not.toHaveBeenCalled();
    expect(mockFinalize).not.toHaveBeenCalled();
    expect(mockCancel).toHaveBeenCalledTimes(1);
    expect(window.sessionVideo!.finish).toHaveBeenCalledWith('video.mp4', false);
});

it('surfaces finalization errors and discards the incomplete video', async () => {
    const error = jest.fn();
    const adding = deferred();
    mockAdd.mockImplementationOnce(() => { adding.resolve(); return Promise.resolve(); });
    mockFinalize.mockRejectedValueOnce(new Error('Disk full'));
    const pending = capture(error);
    await sourceReady.promise;
    sourceController.enqueue(frame(10000));
    await adding.promise;
    await expect(pending.stop()).rejects.toThrow('Disk full');

    expect(error).toHaveBeenCalledWith(expect.objectContaining({ message: 'Disk full' }));
    expect(window.sessionVideo!.finish).toHaveBeenCalledWith('video.mp4', false);
});

it('waits for a pending telemetry pair on stop and discards video if the pair fails to save', async () => {
    const pairRequested = deferred();
    const pairSaved = deferred();
    (window.sessionVideo!.recordFrame as jest.Mock).mockImplementationOnce(async () => {
        pairRequested.resolve();
        await pairSaved.promise;
        throw new Error('Telemetry write failed');
    });
    const error = jest.fn();
    const pending = capture(error);
    await sourceReady.promise;
    sourceController.enqueue(frame(10000));
    await pairRequested.promise;
    const stopping = pending.stop();
    expect(mockFinalize).not.toHaveBeenCalled();
    expect(window.sessionVideo!.finish).not.toHaveBeenCalled();
    pairSaved.resolve();
    await expect(stopping).rejects.toThrow('Telemetry write failed');

    expect(error).toHaveBeenCalledTimes(1);
    expect(mockFinalize).not.toHaveBeenCalled();
    expect(window.sessionVideo!.finish).toHaveBeenCalledWith('video.mp4', false);
});
