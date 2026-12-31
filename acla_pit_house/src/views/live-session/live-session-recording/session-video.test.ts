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
let mockEmitPacket: (packet: { timestamp: number }) => void;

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
    VideoSampleSource: class {
        constructor(options: { onEncodedPacket: typeof mockEmitPacket }) { mockEmitPacket = options.onEncodedPacket; }
        add = mockAdd;
    },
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
const CAPTURE_CLOCK_US = 10_000_000;
const FIRST_FRAME_US = CAPTURE_CLOCK_US - 200_000;

function frame(timestamp: number, duration?: number) {
    return { timestamp, duration, close: jest.fn() } as unknown as VideoFrame;
}

function capture(onError = jest.fn()) {
    return recordSessionVideo(stream, 'telemetry.jsonl', onError);
}

function publishTelemetry(sequence: number, capturedAtUs = FIRST_FRAME_US, packedId?: number, game: 'ac' | 'acc' = 'acc') {
    const sample = {
        Graphics_status: 2, Physics_speed_kmh: sequence,
        ...(packedId === undefined ? {} : { Physics_packed_id: packedId }),
    };
    const update = {
        type: 'frame' as const, game, sample, sequence, capturedAtUs,
        committedSequence: 0, committedCount: 0,
    };
    liveTelemetryStore.publishFrame(update);
    return sample;
}

beforeEach(() => {
    jest.clearAllMocks();
    liveTelemetryStore.resetSession();
    mockStart.mockResolvedValue(undefined);
    mockFinalize.mockResolvedValue(undefined);
    mockCancel.mockResolvedValue(undefined);
    mockAdd.mockImplementation(async sample => mockEmitPacket(sample));
    window.sessionVideo = {
        create: jest.fn().mockResolvedValue({ filePath: 'video.mp4', startedAt: 1, captureClockUs: CAPTURE_CLOCK_US }),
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
    const first = frame(FIRST_FRAME_US);
    const second = frame(FIRST_FRAME_US + 65_021, 42_000);
    const duplicate = frame(FIRST_FRAME_US + 65_022);
    const invalid = frame(NaN);
    const adding = deferred();
    const encoded = deferred();
    mockAdd.mockImplementationOnce(async sample => { adding.resolve(); await encoded.promise; mockEmitPacket(sample); });
    const pending = capture();
    await sourceReady.promise;
    const firstTelemetry = publishTelemetry(1);
    sourceController.enqueue(first);
    await adding.promise;
    const nextTelemetry = publishTelemetry(2, second.timestamp);
    expect(window.sessionVideo!.recordFrame).not.toHaveBeenCalled();
    encoded.resolve();
    sourceController.enqueue(second);
    sourceController.enqueue(duplicate);
    sourceController.enqueue(invalid);
    sourceController.close();
    await new Promise<void>(resolve => setTimeout(resolve, 0));
    await pending.stop();

    expect(MediaStreamTrackProcessor).toHaveBeenCalledWith({ track: mockTrack, maxBufferSize: 1 });
    expect(mockMp4Format).toHaveBeenCalledWith({ fastStart: 'fragmented', minimumFragmentDuration: 1 });
    expect(window.sessionVideo!.create).toHaveBeenCalledWith('telemetry.jsonl');
    expect(mockAdd).toHaveBeenNthCalledWith(1, expect.objectContaining({ timestamp: 0, duration: 0.05 }), { keyFrame: true });
    expect(mockAdd).toHaveBeenNthCalledWith(2, expect.objectContaining({ timestamp: 0.065017, duration: 0.042 }), { keyFrame: false });
    expect(mockAdd).toHaveBeenCalledTimes(2);
    expect(window.sessionVideo!.recordFrame).toHaveBeenNthCalledWith(1, 'video.mp4', 0, firstTelemetry);
    expect(window.sessionVideo!.recordFrame).toHaveBeenNthCalledWith(2, 'video.mp4', 0.065017, nextTelemetry);
    expect(window.sessionVideo!.recordFrame).toHaveBeenCalledTimes(2);
    expect(first.close).toHaveBeenCalledTimes(1);
    expect(second.close).toHaveBeenCalledTimes(1);
    expect(duplicate.close).toHaveBeenCalledTimes(1);
    expect(invalid.close).toHaveBeenCalledTimes(1);
    expect(window.sessionVideo!.finish).toHaveBeenCalledWith('video.mp4', true);
});

it('starts the video clock with the first frame that has a nearby telemetry sample', async () => {
    const skipped = frame(FIRST_FRAME_US);
    const firstMatched = frame(FIRST_FRAME_US + 100_000);
    const dropped = deferred();
    (skipped.close as jest.Mock).mockImplementation(dropped.resolve);
    const pending = capture();
    await sourceReady.promise;
    sourceController.enqueue(skipped);
    const telemetry = publishTelemetry(1, firstMatched.timestamp);
    await dropped.promise;
    expect(skipped.close).toHaveBeenCalledTimes(1);
    expect(mockStart).not.toHaveBeenCalled();
    sourceController.enqueue(firstMatched);
    sourceController.close();
    await new Promise<void>(resolve => setTimeout(resolve, 0));
    await pending.stop();

    expect(mockAdd).toHaveBeenCalledTimes(1);
    expect(window.sessionVideo!.recordFrame).toHaveBeenCalledTimes(1);
    expect(window.sessionVideo!.recordFrame).toHaveBeenCalledWith('video.mp4', 0, telemetry);
});

it('omits unpaired frames in the middle without reusing telemetry, padding, or compressing time', async () => {
    const pending = capture();
    await sourceReady.promise;
    const first = publishTelemetry(1, FIRST_FRAME_US, 17);
    publishTelemetry(2, FIRST_FRAME_US + 30_000, 17);
    const last = publishTelemetry(3, FIRST_FRAME_US + 150_000, 18);
    const frames = [0, 30_000, 80_000, 150_000].map(delta => frame(FIRST_FRAME_US + delta));
    const closed = deferred();
    (frames[3].close as jest.Mock).mockImplementation(closed.resolve);
    frames.forEach(value => sourceController.enqueue(value));
    await closed.promise;
    await pending.stop();

    expect(mockAdd.mock.calls.map(([sample]) => sample.timestamp)).toEqual([0, 0.15]);
    expect((window.sessionVideo!.recordFrame as jest.Mock).mock.calls).toEqual([
        ['video.mp4', 0, first], ['video.mp4', 0.15, last],
    ]);
    frames.forEach(value => expect(value.close).toHaveBeenCalledTimes(1));
    expect(window.sessionVideo!.finish).toHaveBeenCalledWith('video.mp4', true);
});

it('keeps a shrinking interval after a gap out of the MP4 keyframe boundary', async () => {
    const now = jest.spyOn(performance, 'now').mockReturnValue(0);
    const pending = capture();
    await sourceReady.promise;
    now.mockReturnValue(4000);
    const offsets = [0, 2_020_000, 2_620_000, 3_040_000, 3_140_000, 3_270_000];
    for (let i = 0; i < offsets.length; i++) {
        const current = frame(FIRST_FRAME_US + offsets[i]);
        const closed = deferred();
        (current.close as jest.Mock).mockImplementation(closed.resolve);
        publishTelemetry(i + 1, current.timestamp);
        sourceController.enqueue(current);
        await closed.promise;
    }
    await pending.stop();
    expect(mockAdd.mock.calls.map(([, options]) => options.keyFrame)).toEqual([true, true, false, false, false, true]);
    expect(mockAdd.mock.calls.map(([sample]) => sample.timestamp)).toEqual(offsets.map(delta => delta / 1e6));
});

it('writes telemetry in presentation order even if the first packet arrives last during finalization', async () => {
    mockAdd.mockResolvedValueOnce(undefined);
    const pending = capture();
    await sourceReady.promise;
    const first = publishTelemetry(1);
    const second = publishTelemetry(2, FIRST_FRAME_US + 50_000);
    const closed = deferred();
    const next = frame(FIRST_FRAME_US + 50_000);
    (next.close as jest.Mock).mockImplementation(closed.resolve);
    sourceController.enqueue(frame(FIRST_FRAME_US));
    sourceController.enqueue(next);
    await closed.promise;
    expect(window.sessionVideo!.recordFrame).not.toHaveBeenCalled();
    mockFinalize.mockImplementationOnce(async () => mockEmitPacket({ timestamp: 0 }));
    await pending.stop();
    expect((window.sessionVideo!.recordFrame as jest.Mock).mock.calls).toEqual([
        ['video.mp4', 0, first], ['video.mp4', 0.05, second],
    ]);
    expect(window.sessionVideo!.finish).toHaveBeenCalledWith('video.mp4', true);
});

it.each([
    { packets: [], error: 'did not return every paired frame' },
    { packets: [0, 0], error: 'no unique telemetry match' },
    { packets: [0.05], error: 'no unique telemetry match' },
])('does not publish missing, repeated, or unpaired encoder packets $packets', async ({ packets, error }) => {
    mockAdd.mockImplementationOnce(async () => { packets.forEach(timestamp => mockEmitPacket({ timestamp })); });
    const pending = capture();
    await sourceReady.promise;
    const current = frame(FIRST_FRAME_US);
    const closed = deferred();
    (current.close as jest.Mock).mockImplementation(closed.resolve);
    publishTelemetry(1);
    sourceController.enqueue(current);
    await closed.promise;
    await expect(pending.stop()).rejects.toThrow(error);
    expect(window.sessionVideo!.recordFrame).not.toHaveBeenCalled();
    expect(window.sessionVideo!.finish).toHaveBeenCalledWith('video.mp4', false);
});

it.each([
    { followingDeltaUs: 1_000, expectedSequence: 2 },
    { followingDeltaUs: 3_000, expectedSequence: 1 },
    { followingDeltaUs: 5_000, expectedSequence: 1 },
])('waits for a delayed following sample and pairs by timestamp ($followingDeltaUs µs after the frame)', async ({
    followingDeltaUs, expectedSequence,
}) => {
    const pending = capture();
    await sourceReady.promise;
    sourceController.enqueue(frame(FIRST_FRAME_US));
    const preceding = publishTelemetry(1, FIRST_FRAME_US - 3_000);
    await new Promise<void>(resolve => setTimeout(resolve, 0));
    expect(mockAdd).not.toHaveBeenCalled();
    const following = publishTelemetry(2, FIRST_FRAME_US + followingDeltaUs);
    sourceController.close();
    await new Promise<void>(resolve => setTimeout(resolve, 0));
    await pending.stop();

    expect(window.sessionVideo!.recordFrame).toHaveBeenCalledTimes(1);
    expect(window.sessionVideo!.recordFrame).toHaveBeenCalledWith('video.mp4', 0,
        expectedSequence === 1 ? preceding : following);
});

it.each([
    { game: 'ac', displaySurface: 'window', frameRate: 30, first: 0 },
    { game: 'ac', displaySurface: 'monitor', frameRate: 30, first: 2 },
    { game: 'ac', displaySurface: 'window', frameRate: 60, first: 2 },
    { game: 'acc', displaySurface: 'window', frameRate: 30, first: 2 },
] as const)('matches $game $displaySurface at $frameRate fps to visible telemetry without shifting MP4 time', async ({
    game, displaySurface, frameRate, first,
}) => {
    jest.spyOn(mockTrack, 'getSettings').mockImplementation(() => ({ displaySurface, frameRate }));
    const pending = capture();
    await sourceReady.promise;
    const readings = [-90_000, -40_000, 0, 50_000].map((offset, i) =>
        publishTelemetry(i + 1, FIRST_FRAME_US + offset, i + 1, game));
    const last = frame(FIRST_FRAME_US + 50_000);
    const closed = deferred();
    (last.close as jest.Mock).mockImplementation(closed.resolve);
    sourceController.enqueue(frame(FIRST_FRAME_US));
    sourceController.enqueue(last);
    await closed.promise;
    await pending.stop();
    expect((window.sessionVideo!.recordFrame as jest.Mock).mock.calls).toEqual([
        ['video.mp4', 0, readings[first]], ['video.mp4', 0.05, readings[first + 1]],
    ]);
});

it('consumes each telemetry sample at most once', async () => {
    const pending = capture();
    await sourceReady.promise;
    const preceding = publishTelemetry(1, FIRST_FRAME_US - 1_000);
    const following = publishTelemetry(2, FIRST_FRAME_US + 8_000);
    sourceController.enqueue(frame(FIRST_FRAME_US));
    sourceController.enqueue(frame(FIRST_FRAME_US + 2_000));
    sourceController.close();
    await new Promise<void>(resolve => setTimeout(resolve, 0));
    await pending.stop();

    expect(window.sessionVideo!.recordFrame).toHaveBeenCalledTimes(2);
    expect(window.sessionVideo!.recordFrame).toHaveBeenNthCalledWith(1, 'video.mp4', 0, preceding);
    expect(window.sessionVideo!.recordFrame).toHaveBeenNthCalledWith(2, 'video.mp4', expect.any(Number), following);
});

it.each(['ac', 'acc'] as const)('keeps the first timestamp of a %s physics packet until the stream resets', async (game) => {
    const paired = deferred();
    const recordFrame = window.sessionVideo!.recordFrame as jest.Mock;
    recordFrame.mockImplementationOnce(async () => { paired.resolve(); });
    const pending = capture();
    await sourceReady.promise;
    publishTelemetry(1, FIRST_FRAME_US - 3_000, 7, game);
    sourceController.enqueue(frame(FIRST_FRAME_US));
    publishTelemetry(2, FIRST_FRAME_US, 7, game);
    await new Promise<void>(resolve => setTimeout(resolve, 0));
    expect(mockAdd).not.toHaveBeenCalled();

    const following = publishTelemetry(3, FIRST_FRAME_US + 1_000, 8, game);
    await paired.promise;
    liveTelemetryStore.beginStream();
    const resumedTimestamp = FIRST_FRAME_US + 30_000;
    const resumed = publishTelemetry(1, resumedTimestamp, 8, game);
    sourceController.enqueue(frame(resumedTimestamp));
    sourceController.close();
    await new Promise<void>(resolve => setTimeout(resolve, 0));
    await pending.stop();

    expect(recordFrame).toHaveBeenCalledTimes(2);
    expect(recordFrame).toHaveBeenNthCalledWith(1, 'video.mp4', 0, following);
    expect(recordFrame).toHaveBeenNthCalledWith(2, 'video.mp4', expect.any(Number), resumed);
});

it('drops a frame if a following telemetry sample never arrives', async () => {
    const dropped = deferred();
    const unmatched = frame(FIRST_FRAME_US);
    (unmatched.close as jest.Mock).mockImplementation(dropped.resolve);
    const pending = capture();
    await sourceReady.promise;
    publishTelemetry(1, FIRST_FRAME_US - 1_000);
    sourceController.enqueue(unmatched);
    await dropped.promise;
    await pending.stop();

    expect(mockStart).not.toHaveBeenCalled();
    expect(window.sessionVideo!.recordFrame).not.toHaveBeenCalled();
    expect(window.sessionVideo!.finish).toHaveBeenCalledWith('video.mp4', false);
});

it('cancels a pending match when recording stops', async () => {
    const unmatched = frame(FIRST_FRAME_US);
    const pending = capture();
    await sourceReady.promise;
    sourceController.enqueue(unmatched);
    await new Promise<void>(resolve => setTimeout(resolve, 0));
    expect(unmatched.close).not.toHaveBeenCalled();
    await pending.stop();

    expect(unmatched.close).toHaveBeenCalledTimes(1);
    expect(mockStart).not.toHaveBeenCalled();
    expect(window.sessionVideo!.recordFrame).not.toHaveBeenCalled();
    expect(window.sessionVideo!.finish).toHaveBeenCalledWith('video.mp4', false);
});

it('rejects frame timing that does not share the desktop clock', async () => {
    const error = jest.fn();
    const dropped = deferred();
    const relativeFrame = frame(10_000);
    (relativeFrame.close as jest.Mock).mockImplementation(dropped.resolve);
    const pending = capture(error);
    await sourceReady.promise;
    sourceController.enqueue(relativeFrame);
    await dropped.promise;

    await expect(pending.stop()).rejects.toThrow('The video capture timestamps do not match the desktop telemetry clock.');
    expect(error).toHaveBeenCalledTimes(1);
    expect(mockStart).not.toHaveBeenCalled();
    expect(window.sessionVideo!.finish).toHaveBeenCalledWith('video.mp4', false);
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
    mockAdd.mockImplementationOnce(async sample => { mockEmitPacket(sample); adding.resolve(); });
    mockFinalize.mockImplementationOnce(async () => {
        const writer = mockTarget.getWriter();
        await writer.write(new Uint8Array(512 * 1024 + 5));
        await writer.close();
    });
    const pending = capture();
    await sourceReady.promise;
    publishTelemetry(1);
    sourceController.enqueue(frame(FIRST_FRAME_US));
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
    const creating = deferred<{ filePath: string; captureClockUs: number }>();
    const requested = deferred();
    (window.sessionVideo!.create as jest.Mock).mockImplementationOnce(() => {
        requested.resolve();
        return creating.promise;
    });
    const pending = capture();
    await requested.promise;
    const stopping = pending.stop();
    creating.resolve({ filePath: 'video.mp4', captureClockUs: CAPTURE_CLOCK_US });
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
    publishTelemetry(1);
    sourceController.enqueue(frame(FIRST_FRAME_US));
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
    publishTelemetry(1);
    sourceController.enqueue(frame(FIRST_FRAME_US));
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
