import React from 'react';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { ReadableStream as NodeReadableStream } from 'stream/web';
import trainingLabels from 'data/recorded-training-labels.json';
import RecordedFrameViewer, { RecordedFrameViewerHandle, type RecordedDrivingFrame, type RecordedReplayRole,
    type RecordedReplayFrame } from './RecordedFrameViewer';
import { cloneConfig } from './driving-model-config';
import type { PreparedRecording } from './driving-prepared-clips';
import { createRecordedWorker } from './create-recorded-worker';
import { createExtractionHandler, type ExtractionCommand } from './recorded-extraction';
import { drivingVisionInputs, RecordedDrivingVision, type DrivingVisionFrame } from './driving-vision';
import { parseRecordedDrivingSessionStream, type RecordedDrivingRow, type RecordedDrivingSession } from './recorded-driving-session';
import type { TrainingAnnotation, TrainingSelection } from './RecordedTrainingRanges';

jest.mock('./recorded-driving-session', () => ({
    ...jest.requireActual('./recorded-driving-session'),
    parseRecordedDrivingSessionStream: jest.fn(),
}));
jest.mock('./driving-vision', () => ({
    ...jest.requireActual('./driving-vision-frame'),
    RecordedDrivingVision: { create: jest.fn() },
    loadRecordedVisionWeights: async () => ({ segmentation: {}, depth: {} }),
}));
jest.mock('./create-recorded-worker', () => ({ createRecordedWorker: jest.fn() }));
jest.mock('mediabunny', () => ({
    ALL_FORMATS: [],
    Input: jest.fn(),
    UrlSource: jest.fn(),
    VideoSampleSink: jest.fn(),
}));
const parse = jest.mocked(parseRecordedDrivingSessionStream);
const createVision = jest.mocked(RecordedDrivingVision.create);
const detect = jest.fn<Promise<DrivingVisionFrame>, [HTMLCanvasElement]>();
const dispose = jest.fn(async () => undefined);
const classNames = ['track', 'Car pack', 'Outfield asphalt road'];
const visionFrame = { classNames, features: new Float32Array(drivingVisionInputs(classNames.length)).fill(0.25) };
const telemetryStream = (name: string) => ({ name } as unknown as ReadableStream<Uint8Array>);
const recordedRow = (index: number, timeSeconds: number, throttle: number, brake: number, gear: number): RecordedDrivingRow => ({
    index, timeSeconds, segment: 0, sample: { Physics_gas: throttle, Physics_brake: brake, Physics_gear: gear },
});
const recording: RecordedDrivingSession = { id: 'local-1', game: 'acc',
    rows: [recordedRow(0, 0, 0.2, 0.6, 2), recordedRow(1, 0.125, 0.45, 0.3, 3),
        recordedRow(2, 0.25, 0.7, 0.15, 4), recordedRow(3, 0.3, 0.8, 0.1, 4)],
    durationSeconds: 0.3 };
const media = jest.requireMock<typeof import('mediabunny')>('mediabunny');
const { Input: mockInput, VideoSampleSink: mockVideoSampleSink } = jest.mocked(media);
const decodeSample = (timestamp: number) => ({
    timestamp, displayWidth: 16, displayHeight: 9, draw: jest.fn(), close: jest.fn(),
});
type MockVideoSample = ReturnType<typeof decodeSample>;
const sampleAtTimestamps = jest.fn<AsyncGenerator<MockVideoSample | null>, [Iterable<number>]>();
const samplesInRange = jest.fn<AsyncGenerator<MockVideoSample>, [number, number]>();
const disposeInput = jest.fn();
const frameCallbacks = new WeakMap<HTMLVideoElement, VideoFrameRequestCallback>();
const latestFrameAt = (timeline: number[], at: number) => timeline.filter((timestamp) => timestamp <= at + 1e-9).pop();
let decodedTimes: number[];

function presentFrame(player: HTMLVideoElement, mediaTime: number | null | undefined) {
    if (mediaTime === null || mediaTime === undefined) return;
    const callback = frameCallbacks.get(player);
    frameCallbacks.delete(player);
    callback?.(0, { mediaTime } as VideoFrameCallbackMetadata);
}

const originalFetch = window.fetch;
const configuredActions = [...trainingLabels.action];
function enableShiftLabels() {
    for (const name of ['Shift up', 'Shift down']) {
        if (!trainingLabels.action.includes(name)) trainingLabels.action.push(name);
    }
}

beforeEach(() => {
    parse.mockReset().mockResolvedValue(recording);
    detect.mockReset().mockResolvedValue(visionFrame);
    dispose.mockClear();
    createVision.mockReset().mockResolvedValue({ detect, dispose } as unknown as RecordedDrivingVision);
    decodedTimes = recording.rows.map(({ timeSeconds }) => timeSeconds);
    disposeInput.mockClear();
    mockInput.mockReset().mockImplementation(() => ({
        getPrimaryVideoTrack: async () => ({ computeDuration: async () => 2.5 }),
        dispose: disposeInput,
    } as unknown as InstanceType<typeof media.Input>));
    sampleAtTimestamps.mockReset().mockImplementation(async function* (timestamps) {
        for (const time of Array.from(timestamps)) {
            const timestamp = latestFrameAt(decodedTimes, time);
            yield timestamp === undefined ? null : decodeSample(timestamp);
        }
    });
    samplesInRange.mockReset().mockImplementation(async function* (start, end) {
        for (const time of decodedTimes) {
            if (time >= start && time < end) yield decodeSample(time);
        }
    });
    mockVideoSampleSink.mockReset().mockImplementation(() => ({
        samplesAtTimestamps: sampleAtTimestamps,
        samples: samplesInRange,
    } as unknown as InstanceType<typeof media.VideoSampleSink>));
    Object.defineProperties(HTMLVideoElement.prototype, {
        requestVideoFrameCallback: { configurable: true, value: function (this: HTMLVideoElement, callback: VideoFrameRequestCallback) {
            frameCallbacks.set(this, callback);
            return 1;
        } },
        cancelVideoFrameCallback: { configurable: true, value: function (this: HTMLVideoElement) {
            frameCallbacks.delete(this);
        } },
    });
    Object.defineProperty(URL, 'createObjectURL', { configurable: true, value: jest.fn(() => 'blob:recorded-video') });
    Object.defineProperty(URL, 'revokeObjectURL', { configurable: true, value: jest.fn() });
    jest.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => undefined);
    jest.spyOn(HTMLCanvasElement.prototype, 'toDataURL').mockReturnValue('data:image/jpeg;base64,preview');
    jest.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (this: HTMLCanvasElement) {
        return { drawImage: jest.fn(), fillRect: jest.fn(), fillStyle: '', putImageData: jest.fn(),
            getImageData: () => ({ data: new Uint8ClampedArray(this.width * this.height * 4) }),
            createImageData: (width: number, height: number) => ({ data: new Uint8ClampedArray(width * height * 4) }),
        } as unknown as CanvasRenderingContext2D;
    } as any);
});
afterEach(() => {
    delete window.recordedTrainingRanges;
    delete window.preparedDrivingSamples;
    window.fetch = originalFetch;
    trainingLabels.action.splice(0, trainingLabels.action.length, ...configuredActions);
    jest.restoreAllMocks();
});

function mockVideo(video: HTMLVideoElement, duration: number, origin = 0) {
    let time = origin;
    Object.defineProperties(video, {
        duration: { configurable: true, value: duration }, videoWidth: { configurable: true, value: 16 },
        videoHeight: { configurable: true, value: 9 }, readyState: { configurable: true, value: 2 },
        currentTime: { configurable: true, get: () => time, set: (value: number) => {
            time = value;
            Promise.resolve().then(() => {
                presentFrame(video, latestFrameAt(decodedTimes, video.currentTime));
                video.dispatchEvent(new Event('seeked'));
            });
        } },
    });
    act(() => { presentFrame(video, latestFrameAt(decodedTimes, origin)); });
}
function mockTimeline() {
    const timeline = screen.getByRole('slider', { name: /Recorded frame/ });
    jest.spyOn(timeline, 'getBoundingClientRect').mockReturnValue({
        x: 100, y: 0, top: 0, right: 1100, bottom: 20, left: 100, width: 1000, height: 20, toJSON: () => ({}),
    });
    return timeline;
}
function pointer(timeline: HTMLElement, type: string, clientX: number, pointerType = 'mouse', init?: MouseEventInit) {
    const event = new MouseEvent(type, { bubbles: true, cancelable: true, clientX, ...init });
    Object.defineProperties(event, {
        pointerId: { value: 1 }, isPrimary: { value: true }, pointerType: { value: pointerType },
    });
    fireEvent(timeline, event);
}
function openEditor() {
    fireEvent.click(screen.getByRole('button', { name: 'Add new training annotation' }));
}
async function loadVideo(duration = 2.5, file = new File(['video'], 'drive.mp4', { type: 'video/mp4' })) {
    openEditor();
    fireEvent.change(screen.getByLabelText('Recorded video'), { target: { files: [file] } });
    const video = await screen.findByLabelText('Original recorded video') as HTMLVideoElement;
    mockVideo(video, duration);
    fireEvent.loadedMetadata(video); fireEvent.loadedData(video);
    return video;
}
async function loadTelemetry(name = 'drive.jsonl') {
    const file = new File(['telemetry'], name);
    Object.defineProperty(file, 'stream', { value: () => telemetryStream(name) });
    fireEvent.change(screen.getByLabelText('Telemetry JSONL'), { target: { files: [file] } });
    await waitFor(() => expect(screen.queryByText('Reading telemetry…')).not.toBeInTheDocument());
}
function savedAnnotation(name: string, videoFileName: string, telemetryFileName: string, ranges: TrainingSelection['ranges']): TrainingAnnotation {
    return { id: name, name, videoUrl: `acla-training-media://recording/${videoFileName}`,
        telemetryUrl: `acla-training-media://recording/${telemetryFileName}`,
        selection: { version: 2, videoFileName, telemetryFileName, ranges } };
}
function mockAnnotationPicker(annotations: TrainingAnnotation[]) {
    const open = jest.fn(async (file: File) => {
        const annotation = annotations.find((item) => item.name === file.name);
        if (!annotation) throw new Error('Put the video in the same folder as this annotation.');
        return annotation;
    });
    const scan = jest.fn(async (files: File[]) => files.map((file) => annotations.find((item) => item.name === file.name) ?? null));
    window.recordedTrainingRanges = { read: jest.fn(async () => null), write: jest.fn(), update: jest.fn(), open, scan };
    window.fetch = jest.fn(async (url: string) => ({ ok: true, body: telemetryStream(url.split('/').pop()!) })) as jest.Mock;
    return open;
}
function folderFile(relativePath: string) {
    const file = new File([], relativePath.split('/').pop()!);
    Object.defineProperty(file, 'webkitRelativePath', { value: relativePath });
    return file;
}
async function editAnnotationFromFolder(firstName: string, ...otherNames: string[]) {
    fireEvent.change(screen.getByLabelText('Working folder'), { target: {
        files: [firstName, ...otherNames].map((name) => folderFile(`practice/${name}`)),
    } });
    fireEvent.click(await screen.findByRole('button', { name: `Edit ${firstName}` }));
}
async function loadAnnotationPreview(duration: number) {
    const preview = await screen.findByLabelText('Original recorded video') as HTMLVideoElement;
    mockVideo(preview, duration);
    fireEvent.loadedMetadata(preview); fireEvent.loadedData(preview);
    await waitFor(() => expect(screen.queryByText('Reading telemetry…')).not.toBeInTheDocument());
    return preview;
}

it('starts a new recording at the first telemetry sample and revokes its video URL', async () => {
    const onFrame = jest.fn();
    const view = render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false} onFrame={onFrame} />);
    const video = await loadVideo();
    await loadTelemetry();
    expect(parse).toHaveBeenCalledWith(telemetryStream('drive.jsonl'), 'acc', expect.any(AbortSignal));
    expect(screen.queryByRole('region', { name: 'Frame–telemetry alignment' })).not.toBeInTheDocument();
    expect(video.controls).toBe(true);
    await waitFor(() => expect(onFrame).toHaveBeenLastCalledWith(expect.objectContaining({
        session: recording, videoSeconds: 0, telemetry: recording.rows[0], vision: visionFrame })));
    expect(detect).toHaveBeenLastCalledWith(expect.objectContaining({ width: 16, height: 9 }));
    const timeline = within(screen.getByRole('region', { name: 'Recorded telemetry timeline' }));
    expect(timeline.getByLabelText('Throttle at playhead')).toHaveTextContent('20%');
    expect(timeline.getByLabelText('Brake at playhead')).toHaveTextContent('60%');
    expect(timeline.getByLabelText('Gear at playhead')).toHaveTextContent('1');
    expect(screen.queryByRole('spinbutton', { name: /offset/i })).not.toBeInTheDocument();
    await act(async () => { video.currentTime = 0.125; });
    expect(onFrame).toHaveBeenLastCalledWith(expect.objectContaining({ telemetry: recording.rows[1] }));
    expect(timeline.getByLabelText('Throttle at playhead')).toHaveTextContent('45%');
    expect(timeline.getByLabelText('Brake at playhead')).toHaveTextContent('30%');
    expect(timeline.getByLabelText('Gear at playhead')).toHaveTextContent('2');
    await act(async () => { video.currentTime = 0.25; });
    expect(onFrame).toHaveBeenLastCalledWith(expect.objectContaining({ telemetry: recording.rows[2] }));
    expect(timeline.getByLabelText('Throttle at playhead')).toHaveTextContent('70%');
    expect(timeline.getByLabelText('Gear at playhead')).toHaveTextContent('3');
    expect(screen.getByRole('button', { name: 'Inspect current frame' })).toBeEnabled();
    view.unmount();
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:recorded-video');
    expect(onFrame).toHaveBeenLastCalledWith(null);
    await waitFor(() => expect(dispose).toHaveBeenCalledTimes(1));
});

it('keeps the paired frame, timeline, inspection and annotation on the recording clock when Chromium shifts the MP4', async () => {
    const origin = 1.838524;
    decodedTimes = recording.rows.map(({ timeSeconds }) => origin + timeSeconds);
    const onFrame = jest.fn();
    render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false} onFrame={onFrame} />);
    openEditor();
    fireEvent.change(screen.getByLabelText('Recorded video'), { target: { files: [new File([], 'drive.mp4')] } });
    const video = await screen.findByLabelText('Original recorded video') as HTMLVideoElement;
    mockVideo(video, 2.5, origin);
    fireEvent.loadedMetadata(video); fireEvent.loadedData(video);
    await loadTelemetry();
    const slider = screen.getByRole('slider', { name: 'Recorded frame' });
    expect(slider).toHaveAttribute('aria-valuetext', '0:00.00 of 0:02.50');
    await waitFor(() => expect(screen.getByLabelText('Throttle at playhead')).toHaveTextContent('20%'));
    expect(onFrame).toHaveBeenLastCalledWith(expect.objectContaining({ telemetry: recording.rows[0], videoSeconds: 0 }));

    fireEvent.change(slider, { target: { value: '0.2' } });
    expect(video.currentTime).toBeCloseTo(origin + 0.2, 6);
    await waitFor(() => expect(screen.getByLabelText('Throttle at playhead')).toHaveTextContent('45%'));
    expect(onFrame).toHaveBeenLastCalledWith(expect.objectContaining({ telemetry: recording.rows[1], videoSeconds: 0.125 }));
    fireEvent.click(screen.getByRole('button', { name: 'Mark start here' }));
    expect(screen.getByRole('spinbutton', { name: 'Range start (seconds)' })).toHaveValue(0.2);

    await act(async () => { video.currentTime = origin + 0.27; });
    expect(slider).toHaveAttribute('aria-valuetext', '0:00.27 of 0:02.50');
    expect(screen.getByLabelText('Gear at playhead')).toHaveTextContent('3');
    // The playhead can reach the next row before the next image is presented.
    Object.defineProperty(video, 'paused', { configurable: true, value: false });
    await act(async () => { presentFrame(video, origin + 0.250001); });
    Object.defineProperty(video, 'paused', { configurable: true, value: true });
    Object.defineProperty(video, 'currentTime', { configurable: true, value: origin + 0.31 });
    fireEvent.timeUpdate(video);
    expect(screen.getByLabelText('Throttle at playhead')).toHaveTextContent('70%');
    fireEvent.click(screen.getByRole('button', { name: 'Inspect current frame' }));
    expect(await screen.findByAltText('Original recorded frame at 0:00.25')).toBeVisible();
});

it('publishes only the latest playhead observation after vision inference completes', async () => {
    const onFrame = jest.fn();
    let finish!: (frame: DrivingVisionFrame) => void;
    detect.mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
    render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false} onFrame={onFrame} />);
    const video = await loadVideo();
    await loadTelemetry();
    await waitFor(() => expect(detect).toHaveBeenCalledTimes(1));

    await act(async () => { video.currentTime = 0.125; });
    expect(onFrame).toHaveBeenLastCalledWith(expect.objectContaining({ videoSeconds: 0.125 }));
    expect(detect).toHaveBeenCalledTimes(1);

    const earlierVision = { classNames, features: new Float32Array(drivingVisionInputs(classNames.length)).fill(0.75) };
    await act(async () => { finish(earlierVision); });
    expect(detect).toHaveBeenCalledTimes(2);
    expect(onFrame).not.toHaveBeenCalledWith(expect.objectContaining({ vision: earlierVision }));
    expect(onFrame).toHaveBeenLastCalledWith(expect.objectContaining({ videoSeconds: 0.125, vision: visionFrame }));
});

it('waits for the presented timestamp before pairing preview telemetry or running vision', async () => {
    const onFrame = jest.fn();
    render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false} onFrame={onFrame} />);
    const video = await loadVideo();
    await loadTelemetry();
    await waitFor(() => expect(onFrame).toHaveBeenLastCalledWith(expect.objectContaining({ vision: visionFrame })));
    detect.mockClear();
    decodedTimes = [];

    await act(async () => { video.currentTime = 0.2; });
    expect(onFrame).toHaveBeenLastCalledWith(null);
    expect(screen.getByLabelText('Throttle at playhead')).toHaveTextContent('—');
    await act(async () => { presentFrame(video, 0.19); });
    expect(onFrame).toHaveBeenLastCalledWith(null);
    expect(screen.getByLabelText('Throttle at playhead')).toHaveTextContent('—');
    expect(detect).not.toHaveBeenCalled();

    await act(async () => { presentFrame(video, 0.125); });
    expect(onFrame).toHaveBeenLastCalledWith(expect.objectContaining({
        telemetry: recording.rows[1], videoSeconds: 0.125, vision: visionFrame,
    }));
    expect(screen.getByLabelText('Throttle at playhead')).toHaveTextContent('45%');
    expect(detect).toHaveBeenCalledTimes(1);
});

it('shows the formatted lap time from streamed telemetry while scrubbing and playing', async () => {
    const actual = jest.requireActual<typeof import('./recorded-driving-session')>('./recorded-driving-session');
    parse.mockImplementationOnce(actual.parseRecordedDrivingSessionStream);
    const telemetry = new File(['telemetry'], 'drive.jsonl');
    const rows = [
        { Graphics_analyst_session_time: 0, Graphics_current_time: 62_095 },
        { Graphics_analyst_session_time: 0.25, Graphics_current_time: 62_345 },
        { Graphics_analyst_session_time: 0.5, Graphics_current_time: 0 },
        { Graphics_analyst_session_time: 0.75 },
    ];
    decodedTimes = rows.map(({ Graphics_analyst_session_time }) => Graphics_analyst_session_time);
    Object.defineProperty(telemetry, 'stream', { value: () => new NodeReadableStream<Uint8Array>({ start(controller) {
        controller.enqueue(new TextEncoder().encode(rows.map((row) => JSON.stringify(row)).join('\n')));
        controller.close();
    } }) });
    const onFrame = jest.fn();
    render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false} onFrame={onFrame} />);
    const player = await loadVideo();
    fireEvent.change(screen.getByLabelText('Telemetry JSONL'), { target: { files: [telemetry] } });

    const timeline = within(screen.getByRole('region', { name: 'Recorded telemetry timeline' }));
    const lapTime = timeline.getByText('Current lap time');
    await waitFor(() => expect(lapTime).toHaveTextContent('1:02.095'));

    const playhead = timeline.getByRole('slider', { name: 'Recorded frame' });
    fireEvent.change(playhead, { target: { value: '0.25' } });
    await waitFor(() => expect(onFrame).toHaveBeenLastCalledWith(expect.objectContaining({ videoSeconds: 0.25, vision: visionFrame })));
    expect(lapTime).toHaveTextContent('1:02.345');

    Object.defineProperty(player, 'currentTime', { configurable: true, value: 0.5 });
    act(() => presentFrame(player, 0.5));
    fireEvent.timeUpdate(player);
    await waitFor(() => expect(onFrame).toHaveBeenLastCalledWith(expect.objectContaining({ videoSeconds: 0.5, vision: visionFrame })));
    expect(lapTime).toHaveTextContent('0:00.000');
    Object.defineProperty(player, 'currentTime', { configurable: true, value: 0.75 });
    act(() => presentFrame(player, 0.75));
    fireEvent.timeUpdate(player);
    await waitFor(() => expect(onFrame).toHaveBeenLastCalledWith(expect.objectContaining({ videoSeconds: 0.75, vision: visionFrame })));
    expect(lapTime).toHaveTextContent('—');
});

it('changes recorded video playback speed without moving the playhead and keeps it across videos', async () => {
    jest.mocked(URL.createObjectURL).mockImplementation((file) => `blob:${(file as File).name}`);
    render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false} onFrame={jest.fn()} />);
    const video = await loadVideo();
    const slider = screen.getByRole('slider', { name: 'Playback speed' });
    expect(slider).toHaveAttribute('min', '0.25');
    expect(slider).toHaveAttribute('max', '2');
    expect(slider).toHaveAttribute('step', '0.25');
    expect(slider).toHaveValue('1');
    expect(video.playbackRate).toBe(1);
    await act(async () => { video.currentTime = 0.75; });

    fireEvent.change(slider, { target: { value: '0.5' } });
    expect(video.playbackRate).toBe(0.5);
    expect(video.currentTime).toBe(0.75);
    fireEvent.change(slider, { target: { value: '2' } });
    expect(video.playbackRate).toBe(2);
    expect(video.currentTime).toBe(0.75);

    const next = new File(['video'], 'next.mp4', { type: 'video/mp4' });
    fireEvent.change(screen.getByLabelText('Recorded video'), { target: { files: [next] } });
    fireEvent.change(screen.getByLabelText('Video in folder'), { target: { value: '1' } });
    const replacement = screen.getByLabelText('Original recorded video') as HTMLVideoElement;
    expect(replacement).toHaveAttribute('src', 'blob:next.mp4');
    expect(replacement.playbackRate).toBe(2);
    expect(screen.getByRole('slider', { name: 'Playback speed' })).toHaveValue('2');

    act(() => { replacement.playbackRate = 1.25; });
    expect(screen.getByRole('slider', { name: 'Playback speed' })).toHaveValue('1.25');
});

it('still seeks across the recording on a quick press, a regular drag or a slider value change', async () => {
    render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false} onFrame={jest.fn()} />);
    const video = await loadVideo(600);
    const timeline = mockTimeline();

    await act(async () => {
        pointer(timeline, 'pointerdown', 354);
        pointer(timeline, 'pointerup', 354);
    });
    expect(video.currentTime).toBeCloseTo(150, 1);

    await act(async () => {
        pointer(timeline, 'pointerdown', 354);
        pointer(timeline, 'pointermove', 846);
        pointer(timeline, 'pointerup', 846);
    });
    expect(video.currentTime).toBeCloseTo(450, 1);
    expect(screen.queryByText(/Fine adjustment active/)).not.toBeInTheDocument();

    await act(async () => { fireEvent.change(timeline, { target: { value: '450.01' } }); });
    expect(video.currentTime).toBeCloseTo(450.01, 2);
});

it('keeps the telemetry plot, full recording progress and video in sync while zooming and scrubbing', async () => {
    parse.mockResolvedValue({ ...recording, durationSeconds: 599, rows: [
        recordedRow(0, 0, 0, 1, 2), recordedRow(1, 0.125, 0.1, 0.9, 3),
        recordedRow(2, 225, 0.8, 0.2, 4), recordedRow(3, 300, 0.4, 0.6, 3), recordedRow(4, 599, 1, 0, 5),
    ] });
    render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false} onFrame={jest.fn()} />);
    const video = await loadVideo(600);
    await loadTelemetry();
    const timeline = within(screen.getByRole('region', { name: 'Recorded telemetry timeline' }));
    const plot = timeline.getByTestId('recorded-telemetry-plot');
    const playhead = timeline.getByTestId('recorded-telemetry-playhead');
    const progress = screen.getByRole('slider', { name: /Recorded frame/ });
    const zoomIn = timeline.getByRole('button', { name: 'Zoom in telemetry timeline' });
    const zoomOut = timeline.getByRole('button', { name: 'Zoom out telemetry timeline' });
    const fit = timeline.getByRole('button', { name: 'Fit full recording' });
    jest.spyOn(plot, 'getBoundingClientRect').mockReturnValue({
        x: 100, y: 0, top: 0, right: 1100, bottom: 200, left: 100, width: 1000, height: 200, toJSON: () => ({}),
    });
    expect(timeline.getByText('Throttle')).toBeVisible();
    expect(timeline.getByText('Brake')).toBeVisible();
    expect(timeline.getByText('Gear')).toBeVisible();
    for (const channel of ['throttle', 'brake', 'gear']) {
        expect(timeline.getByTestId(`recorded-telemetry-${channel}-trace`)).toHaveAttribute('d', expect.stringContaining('M'));
    }
    expect(zoomOut).toBeDisabled();

    await act(async () => {
        pointer(plot, 'pointerdown', 600);
        pointer(plot, 'pointerup', 600);
    });
    expect(video.currentTime).toBeCloseTo(300, 2);
    expect(progress).toHaveValue('300');
    expect(parseFloat(playhead.style.left)).toBeCloseTo(50, 2);

    fireEvent.click(zoomIn);
    expect(video.currentTime).toBeCloseTo(300, 2);
    expect(timeline.getByText('2×')).toBeVisible();
    expect(zoomOut).toBeEnabled();
    await act(async () => {
        pointer(plot, 'pointerdown', 550);
        pointer(plot, 'pointermove', 350);
        pointer(plot, 'pointerup', 350);
    });
    expect(video.currentTime).toBeCloseTo(225, 2);
    expect(progress).toHaveValue('225');
    expect(parseFloat(playhead.style.left)).toBeCloseTo(25, 2);

    video.currentTime = 375;
    fireEvent.timeUpdate(video);
    await waitFor(() => expect(progress).toHaveValue('375'));
    expect(parseFloat(playhead.style.left)).toBeCloseTo(75, 2);

    fireEvent.change(progress, { target: { value: '500' } });
    expect(video.currentTime).toBe(500);
    expect(parseFloat(playhead.style.left)).toBeCloseTo(100 * 2 / 3, 2);
    fireEvent.click(timeline.getByText('6:15.00'), { clientX: 350 });
    expect(video.currentTime).toBe(375);
    expect(progress).toHaveValue('375');

    fireEvent.click(zoomOut);
    expect(timeline.getByText('1×')).toBeVisible();
    expect(video.currentTime).toBe(375);
    fireEvent.click(zoomIn);
    fireEvent.click(fit);
    expect(zoomOut).toBeDisabled();
    expect(progress).toHaveValue('375');
    expect(parseFloat(playhead.style.left)).toBeCloseTo(62.5, 2);
});

it.each(['pointerup', 'pointercancel'])('fine-tunes the playhead after a hold and exits on %s', async (end) => {
    render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false} onFrame={jest.fn()} />);
    const video = await loadVideo(600);
    const timeline = mockTimeline();
    expect(timeline).toHaveAccessibleDescription('Hold the progress bar, then drag to fine-tune.');

    jest.useFakeTimers();
    try {
        await act(async () => { pointer(timeline, 'pointerdown', 600, 'touch'); });
        const start = video.currentTime;
        expect(start).toBeCloseTo(300, 1);
        act(() => { jest.advanceTimersByTime(349); });
        expect(screen.queryByText(/Fine adjustment active/)).not.toBeInTheDocument();
        act(() => { jest.advanceTimersByTime(1); });
        expect(screen.getByText(/Fine adjustment active/)).toBeInTheDocument();
        expect(video.currentTime).toBe(start);

        await act(async () => { pointer(timeline, 'pointermove', 620, 'touch'); });
        expect(video.currentTime).toBeCloseTo(start + 0.1, 2);
        await act(async () => { pointer(timeline, 'pointermove', 580, 'touch'); });
        expect(video.currentTime).toBeCloseTo(start - 0.1, 2);

        await act(async () => { pointer(timeline, end, 580, 'touch'); });
        expect(screen.queryByText(/Fine adjustment active/)).not.toBeInTheDocument();
        await act(async () => { pointer(timeline, 'pointermove', 750, 'touch'); });
        expect(video.currentTime).toBeCloseTo(start - 0.1, 2);
    } finally {
        jest.useRealTimers();
    }
});

it.each([[108, 88, 0], [1092, 1112, 599.999]])('keeps a fine adjustment from %s px within the recording', async (startX, outsideX, limit) => {
    render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false} onFrame={jest.fn()} />);
    const video = await loadVideo(600);
    const timeline = mockTimeline();

    jest.useFakeTimers();
    try {
        await act(async () => { pointer(timeline, 'pointerdown', startX); });
        act(() => { jest.advanceTimersByTime(350); });
        expect(screen.getByText(/Fine adjustment active/)).toBeInTheDocument();

        await act(async () => { pointer(timeline, 'pointermove', outsideX); });
        expect(video.currentTime).toBeCloseTo(limit, 3);
        await act(async () => { pointer(timeline, 'pointermove', startX); });
        expect(video.currentTime).toBeCloseTo(limit + Math.sign(startX - outsideX) * 0.1, 2);
        pointer(timeline, 'pointerup', startX);
    } finally {
        jest.useRealTimers();
    }
});

it('uses the shared clock after editing a saved clip', async () => {
    const ranges = [{ start: 0.1, end: 0.3, label: 'Warmup' }];
    const annotation = savedAnnotation('drive.json', 'drive.mp4', 'drive.jsonl', ranges);
    mockAnnotationPicker([annotation]);
    const update = jest.mocked(window.recordedTrainingRanges!.update).mockImplementation(async (_, draft) => ({
        ...annotation, selection: { ...annotation.selection, ranges: draft.ranges },
    }));
    const onFrame = jest.fn();
    const ref = React.createRef<RecordedFrameViewerHandle>();
    render(<RecordedFrameViewer ref={ref} configuration={cloneConfig()} disabled={false} onFrame={onFrame} />);
    await editAnnotationFromFolder(annotation.name);
    const video = await loadAnnotationPreview(2.5);
    await act(async () => { video.currentTime = 0.2; });
    expect(screen.queryByRole('spinbutton', { name: /offset/i })).not.toBeInTheDocument();
    expect(onFrame.mock.lastCall?.[0].telemetry).toBe(recording.rows[1]);

    const timeline = within(screen.getByRole('region', { name: 'Recorded telemetry timeline' }));
    await act(async () => { video.currentTime = 0.25; });
    expect(timeline.getByLabelText('Throttle at playhead')).toHaveTextContent('70%');

    fireEvent.change(screen.getByLabelText('Range start (seconds)'), { target: { value: '0.15' } });
    fireEvent.change(screen.getByLabelText('Range end (seconds)'), { target: { value: '0.35' } });
    fireEvent.click(screen.getByRole('button', { name: 'Add range' }));
    fireEvent.click(screen.getByRole('button', { name: 'Save training annotation' }));
    await screen.findByText('Saved drive.json beside the video.');
    expect(update).toHaveBeenLastCalledWith(annotation.id, { ranges: [
        { start: 0.1, end: 0.3, labels: { action: 'Warmup' } }, { start: 0.15, end: 0.35 },
    ] });
    expect(onFrame.mock.lastCall?.[0].telemetry).toBe(recording.rows[2]);

    const consume = jest.fn(async (_frame: RecordedReplayFrame) => undefined);
    await act(async () => ref.current!.replay(consume, new AbortController().signal));
    expect(consume.mock.calls[0][0].telemetry).toBe(recording.rows[0]);
});

it('previews and saves an annotation for paired telemetry on the video clock', async () => {
    mockAnnotationPicker([]);
    const write = jest.mocked(window.recordedTrainingRanges!.write).mockResolvedValue(
        savedAnnotation('drive.json', 'drive.mp4', 'controls.jsonl', null));
    const onFrame = jest.fn();
    render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false} onFrame={onFrame} />);
    const video = await loadVideo();
    await loadTelemetry('controls.jsonl');
    await act(async () => { video.currentTime = 0.125; });
    expect(screen.queryByRole('spinbutton', { name: /offset/i })).not.toBeInTheDocument();
    expect(onFrame.mock.lastCall?.[0]).toMatchObject({ videoSeconds: 0.125, telemetry: recording.rows[1] });
    fireEvent.click(screen.getByRole('button', { name: 'Save training annotation' }));
    await screen.findByText('Saved drive.json beside the video.');
    expect(write).toHaveBeenLastCalledWith(expect.objectContaining({ name: 'drive.mp4' }),
        expect.objectContaining({ name: 'controls.jsonl' }), { ranges: null });
});

it('uses the replacement telemetry from the same video clock', async () => {
    const first = savedAnnotation('drive.json', 'drive.mp4', 'drive.jsonl', null);
    const write = jest.fn(async (video: File, telemetry: File) =>
        savedAnnotation('drive.json', video.name, telemetry.name, null));
    window.recordedTrainingRanges = { read: jest.fn(async () => first.selection), write, update: jest.fn(), open: jest.fn(), scan: jest.fn() };
    const onFrame = jest.fn();
    render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false} onFrame={onFrame} />);
    const video = await loadVideo();
    await loadTelemetry();
    await act(async () => { video.currentTime = 0.2; });
    expect(onFrame.mock.lastCall?.[0].telemetry).toBe(recording.rows[1]);
    const replacement = recordedRow(1, 0.125, 0.1, 0.7, 2);
    parse.mockResolvedValue({ ...recording, rows: [recording.rows[0], replacement, ...recording.rows.slice(2)] });
    await loadTelemetry('alternative.jsonl');
    expect(onFrame.mock.lastCall?.[0].telemetry).toBe(replacement);
    fireEvent.click(screen.getByRole('button', { name: 'Save training annotation' }));
    await screen.findByText('Saved drive.json beside the video.');
    expect(write).toHaveBeenLastCalledWith(expect.any(File), expect.objectContaining({ name: 'alternative.jsonl' }), { ranges: null });
});

it('requires explicit file choices when a folder contains multiple recordings', () => {
    render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false} onFrame={() => undefined} />);
    openEditor();
    fireEvent.change(screen.getByLabelText('Working folder'), { target: { files: [
        new File(['a'], 'a.mp4'), new File(['b'], 'b.mp4'), new File(['a'], 'a.jsonl'), new File(['b'], 'b.jsonl'),
    ] } });
    expect(screen.getByLabelText('Video in folder')).toHaveValue('');
    expect(screen.getByLabelText('Telemetry in folder')).toHaveValue('');
    expect(screen.queryByLabelText('Original recorded video')).not.toBeInTheDocument();
    expect(parse).not.toHaveBeenCalled();
});

it('passes the selected working folder to the training page even when it only contains prepared samples', async () => {
    const folderChanged = jest.fn();
    const selectWorkingFolder = jest.fn(async () => 'C:/practice');
    window.preparedDrivingSamples = {
        selectWorkingFolder, begin: jest.fn(), append: jest.fn(), listSessions: jest.fn(), commit: jest.fn(), cancel: jest.fn(),
        open: jest.fn(), read: jest.fn(), close: jest.fn(),
    };
    render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false} onFrame={jest.fn()}
        onWorkingFolderChange={folderChanged} />);
    const relativePath = 'practice/prepared-driving-samples/training.bin';
    const manifest = folderFile(relativePath);
    await act(async () => {
        fireEvent.change(screen.getByLabelText('Working folder'), { target: { files: [manifest] } });
    });

    expect(folderChanged).toHaveBeenCalledWith('C:/practice');
    expect(selectWorkingFolder).toHaveBeenCalledWith(manifest, relativePath);
    expect(parse).not.toHaveBeenCalled();
});

it('keeps missing-folder-file errors visible after loading the video and clears them when the pair is complete', async () => {
    render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false} onFrame={() => undefined} />);
    openEditor();
    fireEvent.change(screen.getByLabelText('Working folder'), { target: { files: [new File(['video'], 'drive.mp4')] } });
    await screen.findByLabelText('Original recorded video');
    expect(screen.getByRole('alert')).toHaveTextContent('select the missing file individually');
    await loadTelemetry();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
});

it('discovers pairs from the working folder before opening an editor and updates the training list when rescanned', async () => {
    const first = savedAnnotation('drive.mp4.training-ranges.json', 'drive.mp4', 'drive.jsonl', null);
    const second = savedAnnotation('turns.json', 'track.webm', 'controls.jsonl', [{ start: 0.2, end: 0.4 }]);
    const open = mockAnnotationPicker([]);
    const scan = jest.mocked(window.recordedTrainingRanges!.scan);
    scan.mockResolvedValueOnce([first, second, { error: 'Missing telemetry.' }, null]).mockResolvedValueOnce([first]);
    const firstJson = folderFile(`practice/${first.name}`);
    const secondJson = folderFile(`practice/stint/${second.name}`);
    const missingJson = folderFile('practice/stint/broken.mp4.training-ranges.json');
    const otherJson = folderFile('practice/settings.json');
    const video = folderFile('practice/drive.mp4');
    const telemetry = folderFile('practice/drive.jsonl');
    const readTelemetry = jest.fn(() => telemetryStream(telemetry.name));
    Object.defineProperty(telemetry, 'stream', { value: readTelemetry });
    const onReplayReadyChange = jest.fn();
    render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false}
        onFrame={jest.fn()} onReplayReadyChange={onReplayReadyChange} />);
    const folder = screen.getByLabelText('Working folder');
    expect(folder).toHaveAttribute('webkitdirectory');
    expect(screen.queryByLabelText('Edit saved annotations')).not.toBeInTheDocument();
    fireEvent.change(folder, { target: { files: [firstJson, secondJson, missingJson, otherJson, video, telemetry,
        folderFile('practice/stint/track.webm'), folderFile('practice/stint/broken.mp4'), folderFile('practice/other/track.webm'),
    ] } });

    await screen.findByText('practice · 2 annotated recording pairs found');
    expect(scan).toHaveBeenCalledWith([firstJson, secondJson, missingJson, otherJson]);
    expect(open).not.toHaveBeenCalled();
    expect(window.fetch).not.toHaveBeenCalled();
    expect(screen.getByText('track.webm · controls.jsonl')).toBeInTheDocument();
    expect(screen.getByRole('alert')).toHaveTextContent('stint/broken.mp4.training-ranges.json: Missing telemetry.');
    expect(onReplayReadyChange).toHaveBeenLastCalledWith(true);
    fireEvent.click(screen.getByRole('checkbox', { name: /^drive\.mp4\.training-ranges\.json/ }));
    openEditor();
    expect(within(screen.getByLabelText('Video in folder')).getAllByRole('option').map((option) => option.textContent))
        .toEqual(['Select a video to review', 'practice/other/track.webm']);
    expect(readTelemetry).not.toHaveBeenCalled();

    fireEvent.change(folder, { target: { files: [firstJson, video, telemetry] } });
    await screen.findByText('practice · 1 annotated recording pair found');
    expect(screen.getByRole('checkbox', { name: /^drive\.mp4\.training-ranges\.json/ })).not.toBeChecked();
    expect(screen.queryByRole('button', { name: 'Edit stint/turns.json' })).not.toBeInTheDocument();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.queryByLabelText('Video in folder')).not.toBeInTheDocument();
    expect(onReplayReadyChange).toHaveBeenLastCalledWith(false);
});

it('removes a folder video from the add-new picker as soon as its annotation is saved', async () => {
    mockAnnotationPicker([]);
    const bridge = window.recordedTrainingRanges!;
    jest.mocked(bridge.write).mockResolvedValue(savedAnnotation('drive.mp4.training-ranges.json', 'drive.mp4', 'drive.jsonl', null));
    const telemetry = folderFile('practice/drive.jsonl');
    Object.defineProperty(telemetry, 'stream', { value: () => telemetryStream(telemetry.name) });
    render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false} onFrame={jest.fn()} />);
    fireEvent.change(screen.getByLabelText('Working folder'), { target: { files: [folderFile('practice/drive.mp4'), telemetry] } });
    await screen.findByText('practice · 0 annotated recording pairs found');
    openEditor();
    await loadAnnotationPreview(2.5);
    fireEvent.click(screen.getByRole('button', { name: 'Save training annotation' }));

    await screen.findByText('Saved drive.mp4.training-ranges.json beside the video.');
    expect(screen.getByRole('button', { name: 'Edit drive.mp4.training-ranges.json' })).toHaveAttribute('aria-pressed', 'true');
    openEditor();
    expect(screen.queryByLabelText('Video in folder')).not.toBeInTheDocument();
    expect(screen.getByText('All videos in the working folder already have training annotations.')).toBeVisible();
});

it('inspects the segmentation and depth grids without a driving policy', async () => {
    render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false} onFrame={() => undefined} />);
    await loadVideo();
    const channel = screen.getByLabelText('Vision channel');
    expect(channel).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Inspect current frame' }));
    await screen.findByLabelText('track observation grid');
    expect(within(channel).getAllByRole('option').map((option) => option.textContent)).toEqual([...classNames, 'Relative depth']);
    expect(screen.getByAltText('Original recorded frame at 0:00.00')).toBeInTheDocument();
    fireEvent.change(channel, { target: { value: '2' } });
    expect(screen.getByLabelText('Outfield asphalt road observation grid')).toBeInTheDocument();
    fireEvent.change(channel, { target: { value: String(classNames.length) } });
    expect(screen.getByLabelText('Relative depth observation grid')).toBeInTheDocument();
    expect(detect).toHaveBeenCalledTimes(1);
    await loadTelemetry();
    expect(screen.queryByAltText('Original recorded frame at 0:00.00')).not.toBeInTheDocument();
});

it('replays only the overlap, awaits each training consumer, and stops on cancellation', async () => {
    const annotation = savedAnnotation('drive.json', 'drive.mp4', 'drive.jsonl', null);
    mockAnnotationPicker([{ ...annotation, selection: { ...annotation.selection, fullRecordingLabel: 'Warmup', fullRecordingOutcome: 'success' } }]);
    const ref = React.createRef<RecordedFrameViewerHandle>();
    const onBusyChange = jest.fn();
    render(<RecordedFrameViewer ref={ref} configuration={cloneConfig()} disabled={false}
        onFrame={() => undefined} onBusyChange={onBusyChange} />);
    await editAnnotationFromFolder(annotation.name);
    await loadAnnotationPreview(2.5);
    const abort = new AbortController();
    let finish!: () => void;
    const consume = jest.fn(() => new Promise<void>((resolve) => { finish = resolve; }));
    const onProgress = jest.fn();
    let pending!: Promise<void>;
    await act(async () => { pending = ref.current!.replay(consume, abort.signal, onProgress); await Promise.resolve(); });
    expect(consume).toHaveBeenCalledTimes(1);
    expect(consume).toHaveBeenCalledWith(expect.objectContaining({ videoSeconds: 0, telemetry: recording.rows[0],
        recordingId: annotation.id, clipLabel: 'Warmup', clipOutcome: 'success', vision: visionFrame }));
    expect(onBusyChange).toHaveBeenLastCalledWith(true);
    const progressCalls = onProgress.mock.calls.length;
    await act(async () => {
        abort.abort(); finish();
        await expect(pending).rejects.toMatchObject({ name: 'AbortError' });
    });
    expect(consume).toHaveBeenCalledTimes(1);
    expect(onProgress).toHaveBeenCalledTimes(progressCalls);
    expect(onProgress).toHaveBeenNthCalledWith(1, expect.objectContaining({ processedFrames: 0 }));
    expect(onProgress).toHaveBeenLastCalledWith(expect.objectContaining({ processedFrames: 1, totalFrames: 4 }));
    expect(onBusyChange).toHaveBeenLastCalledWith(false);
});

it('marks, edits and removes saved ranges on the timeline, and restores each video’s selection', async () => {
    let stored: TrainingAnnotation | undefined;
    const write = jest.fn(async (video: File, telemetry: File, { ranges }: Pick<TrainingSelection, 'ranges'>) => {
        stored = savedAnnotation('drive.mp4.training-ranges.json', video.name, telemetry.name, ranges);
        return stored;
    });
    window.recordedTrainingRanges = { read: jest.fn(async () => stored?.selection ?? null), write, update: jest.fn(), open: jest.fn(), scan: jest.fn() };
    const props = { configuration: cloneConfig(), disabled: false, onFrame: jest.fn(), onAnnotationSaved: jest.fn() };
    const view = render(<RecordedFrameViewer {...props} />);
    const video = await loadVideo();
    await loadTelemetry();
    const start = () => screen.getByLabelText('Range start (seconds)');
    const end = () => screen.getByLabelText('Range end (seconds)');
    const label = () => screen.getByRole('combobox', { name: 'Corner type' });
    const outcome = () => screen.getByRole('combobox', { name: 'Clip outcome' });
    for (const select of [outcome(), screen.getByRole('combobox', { name: 'Full recording outcome' })]) {
        expect(within(select).getAllByRole<HTMLOptionElement>('option').map((option) => option.value)).toEqual(['', 'success', 'failed']);
    }
    const table = within(screen.getByRole('table', { name: 'Clip labels' }));
    expect(table.getAllByRole('columnheader').map(header => header.textContent))
        .toEqual(['Clip', 'Corner type', 'Corner angle', 'Action', 'Clip outcome']);
    for (const [name, labels] of [['Corner type', trainingLabels.cornerType], ['Corner angle', trainingLabels.cornerAngle],
        ['Action', trainingLabels.action]] as const) {
        const select = table.getByRole('combobox', { name });
        expect(within(select).getAllByRole<HTMLOptionElement>('option').map((option) => option.value)).toEqual(['', ...labels]);
    }
    for (const direction of ['up', 'down']) {
        expect(Boolean(screen.queryByRole('button', { name: `Add shift ${direction}` })))
            .toBe(trainingLabels.action.some((name) => name.trim().toLowerCase() === `shift ${direction}`));
    }
    fireEvent.click(screen.getByRole('button', { name: 'Mark start here' }));
    await act(async () => { video.currentTime = 0.4; });
    fireEvent.click(screen.getByRole('button', { name: 'Mark end here' }));
    fireEvent.change(label(), { target: { value: 'Hairpin' } });
    fireEvent.change(table.getByRole('combobox', { name: 'Corner angle' }), { target: { value: 'Decreasing radius corner' } });
    fireEvent.change(table.getByRole('combobox', { name: 'Action' }), { target: { value: 'Overtake' } });
    fireEvent.change(outcome(), { target: { value: 'success' } });
    fireEvent.click(screen.getByRole('button', { name: 'Add range' }));
    expect(label()).toHaveValue('');
    expect(table.getByRole('combobox', { name: 'Corner angle' })).toHaveValue('');
    expect(table.getByRole('combobox', { name: 'Action' })).toHaveValue('');
    expect(outcome()).toHaveValue('');
    fireEvent.click(screen.getByRole('button', { name: 'Mark start here' }));
    fireEvent.change(end(), { target: { value: '1.5' } });
    fireEvent.click(screen.getByRole('button', { name: 'Add range' }));
    const timeline = () => within(screen.getByRole('region', { name: 'Label timeline' }));
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    await act(async () => { fireEvent.click(timeline().getByRole('button', { name: 'Range 2: Unlabeled, 0:00.40 – 0:01.50' })); });
    expect(start()).toHaveValue(0.4);
    expect(end()).toHaveValue(1.5);
    fireEvent.change(start(), { target: { value: '0.3' } });
    await act(async () => { fireEvent.click(timeline().getByRole('button', { name: /^Range 2:/ })); });
    expect(start()).toHaveValue(0.3);
    fireEvent.click(screen.getByRole('button', { name: 'Update range' }));
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    const save = () => screen.getByRole('button', { name: 'Save training annotation' });
    expect(props.onAnnotationSaved).not.toHaveBeenCalled();
    fireEvent.click(save());
    await waitFor(() => expect(screen.queryByText('Unsaved annotation changes')).not.toBeInTheDocument());
    expect(props.onAnnotationSaved).toHaveBeenCalledTimes(1);
    const labels = { cornerType: 'Hairpin', cornerAngle: 'Decreasing radius corner', action: 'Overtake' };
    expect(write).toHaveBeenCalledWith(expect.objectContaining({ name: 'drive.mp4' }), expect.objectContaining({ name: 'drive.jsonl' }), {
        ranges: [{ start: 0, end: 0.4, labels, outcome: 'success' }, { start: 0.3, end: 1.5 }] });
    expect(screen.getByText('Outcomes · 1 success · 1 unspecified')).toBeVisible();
    expect(screen.getByRole('checkbox', { name: /drive.mp4.training-ranges.json/ })).toBeChecked();
    view.unmount();

    render(<RecordedFrameViewer {...props} />);
    const reopenedVideo = await loadVideo();
    await loadTelemetry();
    const hairpin = timeline().getByRole('button', { name: 'Range 1: Hairpin · Decreasing radius corner · Overtake, success, 0:00.00 – 0:00.40' });
    const unlabeled = timeline().getByRole('button', { name: 'Range 2: Unlabeled, 0:00.30 – 0:01.50' });
    expect(hairpin).toBeVisible();
    expect(parseFloat(hairpin.style.left)).toBe(0);
    expect(parseFloat(hairpin.style.width)).toBeCloseTo(16);
    expect(parseFloat(unlabeled.style.left)).toBeCloseTo(12);
    expect(parseFloat(unlabeled.style.width)).toBeCloseTo(48);
    expect(timeline().queryByText(/Hairpin|Overtake|Decreasing radius corner/)).not.toBeInTheDocument();
    fireEvent.mouseEnter(hairpin);
    expect(screen.getByRole('tooltip')).toHaveTextContent('Hairpin · Decreasing radius corner · Overtake, success, 0:00.00 – 0:00.40');
    fireEvent.mouseLeave(hairpin);
    expect(screen.queryByRole('tooltip')).not.toBeInTheDocument();
    fireEvent.focus(unlabeled);
    expect(screen.getByRole('tooltip')).toHaveTextContent('Unlabeled, 0:00.30 – 0:01.50');
    fireEvent.blur(unlabeled);
    expect(screen.queryByRole('tooltip')).not.toBeInTheDocument();

    await act(async () => { fireEvent.click(hairpin); });
    expect(label()).toHaveValue(labels.cornerType);
    await act(async () => { fireEvent.click(unlabeled); });
    expect(unlabeled).toHaveAttribute('aria-pressed', 'true');
    expect(start()).toHaveValue(0.3);
    expect(end()).toHaveValue(1.5);
    expect(label()).toHaveValue('');
    expect(outcome()).toHaveValue('');
    expect(reopenedVideo.currentTime).toBeCloseTo(0.3);
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Jump to end of range 2' })); });
    expect(reopenedVideo.currentTime).toBeCloseTo(1.5);
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Jump to start of range 2' })); });
    expect(reopenedVideo.currentTime).toBeCloseTo(0.3);
    fireEvent.click(screen.getByRole('button', { name: 'Remove range 2' }));
    await act(async () => { fireEvent.click(hairpin); });
    expect(start()).toHaveValue(0);
    expect(end()).toHaveValue(0.4);
    expect(label()).toHaveValue(labels.cornerType);
    expect(screen.getByRole('combobox', { name: 'Corner angle' })).toHaveValue(labels.cornerAngle);
    expect(screen.getByRole('combobox', { name: 'Action' })).toHaveValue(labels.action);
    expect(outcome()).toHaveValue('success');
    fireEvent.change(screen.getByRole('combobox', { name: 'Action' }), { target: { value: '' } });
    fireEvent.change(outcome(), { target: { value: 'failed' } });
    fireEvent.click(screen.getByRole('button', { name: 'Update range' }));
    expect(timeline().getByRole('button', { name: 'Range 1: Hairpin · Decreasing radius corner, failed, 0:00.00 – 0:00.40' })).toBeVisible();
    fireEvent.click(screen.getByRole('button', { name: 'Remove range 1' }));
    expect(screen.getByText(/No footage selected/)).toBeInTheDocument();
    fireEvent.click(save());
    await waitFor(() => expect(screen.queryByText('Unsaved annotation changes')).not.toBeInTheDocument());
    expect(write).toHaveBeenLastCalledWith(expect.any(File), expect.any(File), { ranges: [] });
});

it.each([
    { direction: 'up', opposite: 'down' },
    { direction: 'down', opposite: 'up' },
])('adds shift $direction history and nearby matches only in unmarked footage', async ({ direction, opposite }) => {
    enableShiftLabels();
    const hairpin = { start: 0.5, end: 1.75, label: 'Hairpin' };
    const annotation = savedAnnotation('drive.json', 'drive.mp4', 'drive.jsonl', [hairpin]);
    mockAnnotationPicker([annotation]);
    const update = jest.mocked(window.recordedTrainingRanges!.update).mockImplementation(async (_, draft) => ({
        ...annotation, selection: { ...annotation.selection, ranges: draft.ranges },
    }));
    const rows = [[0, 3], [0.5, 3], [0.75, 3], [0.875, 4], [1.25, 4], [1.375, 3], [1.6875, 3], [1.75, 4],
        [2.625, 4], [2.71875, 5], [2.875, 5]]
        .map(([timeSeconds, gear], index) => ({ timeSeconds, index, segment: 0,
            sample: { Graphics_status: 2, Physics_gear: direction === 'up' ? gear : 7 - gear } }));
    parse.mockResolvedValue({ ...recording, rows, durationSeconds: 2.875 });
    const configuration = cloneConfig();
    configuration.runtime.controlIntervalMs = 125;
    render(<RecordedFrameViewer configuration={configuration} disabled={false} onFrame={jest.fn()} />);
    await editAnnotationFromFolder(annotation.name);
    const video = await loadAnnotationPreview(3);
    const timeline = within(screen.getByRole('region', { name: 'Label timeline' }));
    const addOppositeShift = screen.getByRole('button', { name: `Add shift ${opposite}` });
    const addShift = screen.getByRole('button', { name: `Add shift ${direction}` });

    expect(video.currentTime).toBe(0);
    fireEvent.change(screen.getByRole('combobox', { name: 'Clip outcome' }), { target: { value: 'failed' } });
    await act(async () => { fireEvent.click(addShift); });
    expect(video.currentTime).toBe(0.875);
    // Include the 1.75 s match. The 2.71875 s shift is outside the one-second lookahead.
    expect(timeline.getByRole('button', { name: `Range 1: Shift ${direction}, failed, 0:00.00 – 0:01.75` })).toBeVisible();
    expect(screen.getByText('Unsaved annotation changes')).toBeVisible();
    expect(update).not.toHaveBeenCalled();

    fireEvent.click(addOppositeShift);
    expect(screen.getByRole('alert')).toHaveTextContent(`No unmarked shift ${opposite}`);
    expect(timeline.queryByRole('button', { name: new RegExp(`Shift ${opposite}`) })).not.toBeInTheDocument();

    await act(async () => { fireEvent.click(addShift); });
    expect(video.currentTime).toBe(2.71875);
    expect(timeline.getByRole('button', { name: `Range 3: Shift ${direction}, 0:01.75 – 0:02.75` })).toBeVisible();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();

    fireEvent.click(addShift);
    expect(screen.getByRole('alert')).toHaveTextContent(`No unmarked shift ${direction}`);
    fireEvent.click(screen.getByRole('button', { name: 'Save training annotation' }));
    await screen.findByText('Saved drive.json beside the video.');
    expect(update).toHaveBeenCalledWith(annotation.id, { ranges: [
        { start: 0, end: 1.75, labels: { action: `Shift ${direction}` }, outcome: 'failed' },
        { start: 0.5, end: 1.75, labels: { cornerType: 'Hairpin' } },
        { start: 1.75, end: 2.75, labels: { action: `Shift ${direction}` } },
    ] });
});

it('quick shift labels stop at saved shift clips and manual ranges can still overlap', async () => {
    enableShiftLabels();
    const savedShift = { start: 1, end: 1.5, label: 'Shift down' };
    const annotation = savedAnnotation('drive.json', 'drive.mp4', 'drive.jsonl', [savedShift]);
    mockAnnotationPicker([annotation]);
    const rows = [[0, 3], [0.625, 3], [0.75, 4], [1, 4], [1.125, 3], [1.25, 3], [1.375, 4],
        [1.5, 4], [1.625, 3], [1.75, 4], [1.875, 4]]
        .map(([timeSeconds, gear], index) => ({ timeSeconds, index, segment: 0,
            sample: { Graphics_status: 2, Physics_gear: gear } }));
    parse.mockResolvedValue({ ...recording, rows, durationSeconds: 1.875 });
    const configuration = cloneConfig();
    configuration.runtime.controlIntervalMs = 125;
    render(<RecordedFrameViewer configuration={configuration} disabled={false} onFrame={jest.fn()} />);
    await editAnnotationFromFolder(annotation.name);
    const video = await loadAnnotationPreview(2);
    const timeline = within(screen.getByRole('region', { name: 'Label timeline' }));
    const addShiftUp = screen.getByRole('button', { name: 'Add shift up' });

    await act(async () => { fireEvent.click(addShiftUp); });
    expect(video.currentTime).toBe(0.75);
    expect(timeline.getByRole('button', { name: 'Range 1: Shift up, 0:00.00 – 0:00.75' })).toBeVisible();

    await act(async () => { fireEvent.click(addShiftUp); });
    expect(video.currentTime).toBe(1.75);
    expect(timeline.getByRole('button', { name: 'Range 3: Shift up, 0:01.50 – 0:01.75' })).toBeVisible();
    fireEvent.click(addShiftUp);
    expect(screen.getByRole('alert')).toHaveTextContent('No unmarked shift up');

    fireEvent.change(screen.getByLabelText('Range start (seconds)'), { target: { value: '1' } });
    fireEvent.change(screen.getByLabelText('Range end (seconds)'), { target: { value: '1.5' } });
    fireEvent.change(screen.getByRole('combobox', { name: 'Action' }), { target: { value: 'Shift up' } });
    fireEvent.click(screen.getByRole('button', { name: 'Add range' }));
    expect(timeline.getByRole('button', { name: 'Range 2: Shift down, 0:01.00 – 0:01.50' })).toBeVisible();
    expect(timeline.getByRole('button', { name: 'Range 3: Shift up, 0:01.00 – 0:01.50' })).toBeVisible();
});

it('replays the new gear when the shift is at the end of the aligned recording', async () => {
    const otherLabels = configuredActions.filter((name) => !/^shift (up|down)$/i.test(name.trim()));
    trainingLabels.action.splice(0, trainingLabels.action.length, ...otherLabels, 'SHIFT UP');
    const annotation = savedAnnotation('drive.json', 'drive.mp4', 'drive.jsonl', []);
    mockAnnotationPicker([annotation]);
    jest.mocked(window.recordedTrainingRanges!.update).mockImplementation(async (_, draft) => ({
        ...annotation, selection: { ...annotation.selection, ranges: draft.ranges },
    }));
    const rows = [[0, 3], [1, 3], [1.1, 4]].map(([timeSeconds, gear], index) => ({
        timeSeconds, index, segment: 0, sample: { Graphics_status: 2, Physics_gear: gear },
    }));
    decodedTimes = rows.map(({ timeSeconds }) => timeSeconds);
    parse.mockResolvedValue({ ...recording, rows, durationSeconds: 1.1 });
    const ref = React.createRef<RecordedFrameViewerHandle>();
    render(<RecordedFrameViewer ref={ref} configuration={cloneConfig()} disabled={false} onFrame={jest.fn()} />);
    await editAnnotationFromFolder(annotation.name);
    await loadAnnotationPreview(2.5);
    expect(screen.queryByRole('button', { name: 'Add shift down' })).not.toBeInTheDocument();
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Add shift up' })); });
    fireEvent.click(screen.getByRole('button', { name: 'Save training annotation' }));
    await screen.findByText('Saved drive.json beside the video.');
    fireEvent.click(screen.getByRole('checkbox', { name: /^drive\.json/ }));

    const frames: RecordedReplayFrame[] = [];
    await act(async () => ref.current!.replay(async (frame) => { frames.push(frame); },
        new AbortController().signal));
    expect(frames.map(({ videoSeconds }) => videoSeconds)).toEqual([0, 1, 1.1]);
    expect(frames[0]).toMatchObject({ startsRange: true, clipLabels: { action: 'SHIFT UP' } });
    expect(frames.slice(-2).map(({ telemetry }) => telemetry?.sample.Physics_gear)).toEqual([3, 4]);
});

it('shows all labels in one timeline lane and keeps identical ranges independently selectable', async () => {
    const annotation = savedAnnotation('drive.json', 'drive.mp4', 'drive.jsonl', [
        { start: 0.1, end: 0.3, label: 'Hairpin' },
        { start: 0.1, end: 0.3, label: 'Hairpin' },
        { start: 0.4, end: 0.6, label: 'Straight' },
        { start: 1.1, end: 1.4, label: 'Hairpin' },
    ]);
    mockAnnotationPicker([annotation]);
    render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false} onFrame={jest.fn()} />);
    await editAnnotationFromFolder(annotation.name);
    await loadAnnotationPreview(2.5);
    const timeline = within(screen.getByRole('region', { name: 'Label timeline' }));
    const firstCorner = timeline.getByRole('button', { name: /^Range 1: Hairpin/ });
    const duplicate = timeline.getByRole('button', { name: /^Range 2: Hairpin/ });
    const laterCorner = timeline.getByRole('button', { name: /^Range 4: Hairpin/ });
    const straight = timeline.getByRole('button', { name: /^Range 3: Straight/ });

    const ruler = within(timeline.getByRole('group', { name: 'Elapsed video time' }));
    expect(ruler.getByText('0:02.50')).toBeVisible();
    expect(timeline.queryByText('Label')).not.toBeInTheDocument();
    expect(timeline.queryByText(/Hairpin|Straight/)).not.toBeInTheDocument();
    // The shared lane is a layout container with no accessible role.
    // eslint-disable-next-line testing-library/no-node-access
    expect(new Set([firstCorner, duplicate, straight, laterCorner].map(clip => clip.parentElement)).size).toBe(1);
    expect(firstCorner.style.getPropertyValue('--clip-row')).toBe('0');
    expect(duplicate.style.getPropertyValue('--clip-row')).toBe('1');
    expect(straight.style.getPropertyValue('--clip-row')).toBe('0');
    expect(laterCorner.style.getPropertyValue('--clip-row')).toBe('0');

    await act(async () => { fireEvent.click(duplicate); });
    expect(duplicate).toHaveAttribute('aria-pressed', 'true');
    expect(firstCorner).toHaveAttribute('aria-pressed', 'false');
    fireEvent.click(screen.getByRole('button', { name: 'Cancel edit' }));
    expect(screen.getByLabelText('Range end (seconds)')).toHaveValue(null);
    fireEvent.click(screen.getByRole('button', { name: 'Edit range 2' }));
    fireEvent.change(screen.getByLabelText('Range end (seconds)'), { target: { value: '0.5' } });
    fireEvent.click(screen.getByRole('button', { name: 'Update range' }));
    expect(firstCorner).toHaveAccessibleName('Range 1: Hairpin, 0:00.10 – 0:00.30');
    expect(duplicate).toHaveAccessibleName('Range 2: Hairpin, 0:00.10 – 0:00.50');
    fireEvent.click(screen.getByRole('button', { name: 'Remove range 2' }));
    expect(firstCorner).toBeInTheDocument();
    expect(timeline.queryByRole('button', { name: /^Range 2: Hairpin/ })).not.toBeInTheDocument();
    expect(timeline.getByRole('button', { name: /^Range 2: Straight/ })).toBeVisible();
});

it('drag-selects stacked clips with different labels and removes them as one annotation change', async () => {
    const hairpin = { start: 0.5, end: 1, label: 'Hairpin' };
    const straight = { start: 0.7, end: 1.1, label: 'Straight' };
    const chicane = { start: 0.8, end: 1.2, label: 'Chicane' };
    const annotation = savedAnnotation('drive.json', 'drive.mp4', 'drive.jsonl', [hairpin, straight, chicane]);
    mockAnnotationPicker([annotation]);
    const update = jest.mocked(window.recordedTrainingRanges!.update).mockResolvedValue({
        ...annotation, selection: { ...annotation.selection, ranges: [chicane] },
    });
    render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false} onFrame={jest.fn()} />);
    await editAnnotationFromFolder(annotation.name);
    const video = await loadAnnotationPreview(2.5);
    const timeline = within(screen.getByRole('region', { name: 'Label timeline' }));
    const first = timeline.getByRole('button', { name: /^Range 1: Hairpin/ });
    const second = timeline.getByRole('button', { name: /^Range 2: Straight/ });
    const third = timeline.getByRole('button', { name: /^Range 3: Chicane/ });
    expect([first, second, third].map(clip => clip.style.getPropertyValue('--clip-row'))).toEqual(['0', '1', '2']);
    // The layout surfaces and visual marquee have no accessible identities of their own.
    /* eslint-disable testing-library/no-node-access */
    const lane = first.parentElement!;
    const grid = lane.parentElement!;
    const marquee = () => grid.querySelector('.recorded-label-timeline-marquee');
    /* eslint-enable testing-library/no-node-access */
    const mockBounds = (element: Element, left: number, top: number, right: number, bottom: number) => {
        jest.spyOn(element, 'getBoundingClientRect').mockReturnValue({
            x: left, y: top, left, top, right, bottom, width: right - left, height: bottom - top, toJSON: () => ({}),
        });
    };
    mockBounds(grid, 0, 0, 500, 137);
    mockBounds(first, 100, 38, 200, 61);
    mockBounds(second, 140, 73, 220, 96);
    mockBounds(third, 160, 108, 240, 131);

    fireEvent.click(third);
    await waitFor(() => expect(video.currentTime).toBe(chicane.start));
    const selectedClips = () => timeline.getAllByRole('button', { name: /^Range \d+:/, pressed: true });
    for (const [target, clientX, button, buttons] of [[first, 190, 0, 1], [lane, 230, 2, 2]] as const) {
        pointer(target, 'pointerdown', clientX, 'mouse', { clientY: 50, button, buttons });
        pointer(grid, 'pointermove', 150, 'mouse', { clientY: 88, buttons });
        pointer(grid, 'pointerup', 150, 'mouse', { clientY: 88, button });
        expect(selectedClips()).toEqual([third]);
    }

    pointer(lane, 'pointerdown', 230, 'mouse', { clientY: 50, buttons: 1 });
    pointer(grid, 'pointermove', 150, 'mouse', { clientY: 88, buttons: 1 });
    expect(marquee()).toBeVisible();
    pointer(grid, 'pointercancel', 150, 'mouse', { clientY: 88 });
    expect(marquee()).not.toBeInTheDocument();
    expect(selectedClips()).toEqual([third]);

    pointer(lane, 'pointerdown', 230, 'mouse', { clientY: 50, buttons: 1 });
    pointer(grid, 'pointerup', 150, 'mouse', { clientY: 60 });
    expect(selectedClips()).toEqual([first]);
    expect(screen.getByLabelText('Range start (seconds)')).toHaveValue(hairpin.start);
    expect(screen.getByRole('combobox', { name: 'Corner type' })).toHaveValue(hairpin.label);
    expect(screen.getByRole('button', { name: 'Update range' })).toBeEnabled();
    expect(video.currentTime).toBe(chicane.start);

    pointer(lane, 'pointerdown', 230, 'mouse', { clientY: 50, buttons: 1 });
    pointer(grid, 'pointermove', 150, 'mouse', { clientY: 88, buttons: 1 });
    pointer(grid, 'pointerup', 150, 'mouse', { clientY: 88 });

    expect(first).toHaveAttribute('aria-pressed', 'true');
    expect(second).toHaveAttribute('aria-pressed', 'true');
    expect(third).toHaveAttribute('aria-pressed', 'false');
    expect(video.currentTime).toBe(chicane.start);
    expect(timeline.getByText('2 clips selected')).toBeVisible();
    expect(timeline.queryByRole('button', { name: /^Edit range/ })).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Add range' })).toBeDisabled();
    expect(screen.getByLabelText('Range start (seconds)')).toHaveValue(null);

    fireEvent.click(timeline.getByRole('button', { name: 'Remove 2 selected ranges' }));
    expect(timeline.queryByRole('button', { name: /^Range \d+: (Hairpin|Straight)/ })).not.toBeInTheDocument();
    expect(timeline.getByRole('button', { name: /^Range 1: Chicane/ })).toHaveAttribute('aria-pressed', 'false');
    expect(update).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole('button', { name: 'Save training annotation' }));
    await screen.findByText('Saved drive.json beside the video.');
    expect(update).toHaveBeenCalledTimes(1);
    expect(update).toHaveBeenCalledWith(annotation.id, { ranges: [{ start: 0.8, end: 1.2, labels: { cornerType: 'Chicane' } }] });
});

it('zooms and fits the clip timeline without changing clip times', async () => {
    const annotation = savedAnnotation('drive.json', 'drive.mp4', 'drive.jsonl', [
        { start: 0.5, end: 1, label: 'Hairpin' },
    ]);
    mockAnnotationPicker([annotation]);
    render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false} onFrame={jest.fn()} />);
    await editAnnotationFromFolder(annotation.name);
    await loadAnnotationPreview(2.5);
    const timeline = within(screen.getByRole('region', { name: 'Label timeline' }));
    const axis = timeline.getByRole('group', { name: 'Elapsed video time' });
    const ruler = within(axis);
    const viewport = timeline.getByRole('group', { name: 'Label timeline viewport' });
    const zoomIn = timeline.getByRole('button', { name: 'Zoom in timeline' });
    const zoomOut = timeline.getByRole('button', { name: 'Zoom out timeline' });
    const fit = timeline.getByRole('button', { name: 'Fit timeline to view' });
    const zoomLevel = timeline.getByLabelText('Timeline zoom level');
    const clip = timeline.getByRole('button', { name: 'Range 1: Hairpin, 0:00.50 – 0:01.00' });
    const grid = clip.closest<HTMLElement>('.recorded-label-timeline-grid');
    Object.defineProperty(viewport, 'clientWidth', { value: 600 });
    Object.defineProperty(axis, 'offsetWidth', { get: () => viewport.clientWidth * Number(grid?.style.getPropertyValue('--timeline-zoom')) });
    await act(async () => { fireEvent.click(clip); });

    expect(zoomLevel).toHaveTextContent('1×');
    expect(zoomOut).toBeDisabled();
    expect(fit).toBeDisabled();
    expect(ruler.queryByText('0:00.31')).not.toBeInTheDocument();
    fireEvent.click(zoomIn);
    expect(zoomLevel).toHaveTextContent('2×');
    expect(grid?.style.getPropertyValue('--timeline-zoom')).toBe('2');
    expect(ruler.getByText('0:00.31')).toBeVisible();
    expect(clip).toHaveStyle({ left: '20%', width: '20%' });
    expect(viewport.scrollLeft).toBeCloseTo(120);

    for (const level of [4, 8, 16, 32]) {
        fireEvent.click(zoomIn);
        expect(zoomLevel).toHaveTextContent(`${level}×`);
    }
    expect(zoomIn).toBeDisabled();
    fireEvent.click(zoomOut);
    expect(zoomLevel).toHaveTextContent('16×');
    fireEvent.click(fit);
    expect(zoomLevel).toHaveTextContent('1×');
    expect(zoomOut).toBeDisabled();
    expect(viewport.scrollLeft).toBe(0);
    expect(ruler.queryByText('0:00.31')).not.toBeInTheDocument();
});

it('updates a clip label in a saved annotation and preserves its training checkbox', async () => {
    const first = savedAnnotation('first.json', 'first.mp4', 'first.jsonl', null);
    const prior = savedAnnotation('second.json', 'second.mp4', 'second.jsonl',
        [{ start: 0.2, end: 0.4 }]);
    const second: TrainingAnnotation = { ...prior, selection: { ...prior.selection, game: 'iracing' } };
    const resized = { ...second, selection: { ...second.selection, ranges: [{ start: 0.2, end: 0.5 }] } };
    const edited = { ...second, selection: { ...second.selection, ranges: [{ start: 0.2, end: 0.5, labels: { action: 'Switch lane left' } }] } };
    mockAnnotationPicker([first, second]);
    const update = jest.mocked(window.recordedTrainingRanges!.update).mockResolvedValueOnce(resized).mockResolvedValueOnce(edited);
    render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false} onFrame={jest.fn()} />);
    await editAnnotationFromFolder(first.name, second.name);
    await loadAnnotationPreview(2.5);
    const secondCheckbox = screen.getByRole('checkbox', { name: /^second\.json/ });
    fireEvent.click(secondCheckbox);
    fireEvent.click(screen.getByRole('button', { name: 'Edit second.json' }));
    await loadAnnotationPreview(2.5);
    expect(screen.getByLabelText('Recorded video')).not.toBeVisible();
    const label = () => screen.getByRole('combobox', { name: 'Action' });
    const timeline = within(screen.getByRole('region', { name: 'Label timeline' }));
    const editRange = async () => {
        const unlabeled = timeline.getByRole('button', { name: /^Range 1: Unlabeled/ });
        await act(async () => { fireEvent.click(unlabeled); });
    };
    await editRange();
    expect(label()).toHaveValue('');
    fireEvent.change(screen.getByLabelText('Range end (seconds)'), { target: { value: '0.5' } });
    fireEvent.click(screen.getByRole('button', { name: 'Update range' }));
    fireEvent.click(screen.getByRole('button', { name: 'Save training annotation' }));
    await screen.findByText('Saved second.json beside the video.');
    expect(update).toHaveBeenLastCalledWith(second.id, { ranges: resized.selection.ranges, game: 'iracing' });

    await editRange();
    fireEvent.change(label(), { target: { value: 'Switch lane left' } });
    fireEvent.click(screen.getByRole('button', { name: 'Update range' }));
    fireEvent.click(screen.getByRole('button', { name: 'Save training annotation' }));
    await screen.findByText('Saved second.json beside the video.');
    expect(update).toHaveBeenLastCalledWith(second.id, { ranges: edited.selection.ranges, game: 'iracing' });
    expect(timeline.getByRole('button', { name: 'Range 1: Switch lane left, 0:00.20 – 0:00.50' })).toBeVisible();
    expect(window.recordedTrainingRanges!.write).not.toHaveBeenCalled();
    expect(secondCheckbox).not.toBeChecked();
    expect(screen.getByRole('button', { name: 'Save training annotation' })).toBeDisabled();
});

it('adds dimensions to a legacy full recording, replays them and clears only the outcome', async () => {
    const annotation = savedAnnotation('drive.json', 'drive.mp4', 'drive.jsonl', null);
    const labeled = { ...annotation, selection: { ...annotation.selection, fullRecordingLabel: 'Warmup' } };
    mockAnnotationPicker([labeled]);
    const update = jest.mocked(window.recordedTrainingRanges!.update).mockImplementation(async (_, draft) => ({
        ...annotation, selection: { ...annotation.selection, ...draft },
    }));
    const onAnnotationSaved = jest.fn();
    const ref = React.createRef<RecordedFrameViewerHandle>();
    render(<RecordedFrameViewer ref={ref} configuration={cloneConfig()} disabled={false} onFrame={jest.fn()} onAnnotationSaved={onAnnotationSaved} />);
    await editAnnotationFromFolder(annotation.name);
    await loadAnnotationPreview(2.5);
    const outcome = screen.getByRole('combobox', { name: 'Full recording outcome' });
    const save = screen.getByRole('button', { name: 'Save training annotation' });
    const timeline = within(screen.getByRole('region', { name: 'Label timeline' }));
    expect(timeline.getByRole('img', { name: 'Full aligned recording: Warmup, 0:00.00 – 0:00.30' })).toBeVisible();
    const fullRecordingLabels = { cornerType: 'Sweeper', cornerAngle: 'Increasing radius corner', action: 'Warmup' };
    expect(screen.getByRole('combobox', { name: 'Full recording action' })).toHaveValue('Warmup');
    fireEvent.change(screen.getByRole('combobox', { name: 'Full recording corner type' }), { target: { value: 'Sweeper' } });
    fireEvent.change(screen.getByRole('combobox', { name: 'Full recording corner angle' }), { target: { value: 'Increasing radius corner' } });
    fireEvent.change(outcome, { target: { value: 'failed' } });
    expect(outcome).toHaveValue('failed');
    expect(screen.getByRole('combobox', { name: 'Corner type' })).toHaveValue('');
    expect(screen.getByRole('combobox', { name: 'Clip outcome' })).toHaveValue('');
    fireEvent.click(save);
    await screen.findByText('Saved drive.json beside the video.');
    expect(update).toHaveBeenLastCalledWith(annotation.id, { ranges: null, fullRecordingLabels, fullRecordingOutcome: 'failed' });
    expect(onAnnotationSaved).toHaveBeenCalledTimes(1);
    const full = timeline.getByRole('img', { name: 'Full aligned recording: Sweeper · Increasing radius corner · Warmup, failed, 0:00.00 – 0:00.30' });
    expect(full).toBeVisible();
    expect(timeline.queryByText(/Sweeper|Warmup/)).not.toBeInTheDocument();
    fireEvent.mouseEnter(full);
    expect(screen.getByRole('tooltip')).toHaveTextContent('Sweeper · Increasing radius corner · Warmup, failed, 0:00.00 – 0:00.30');
    fireEvent.mouseLeave(full);
    expect(screen.queryByRole('tooltip')).not.toBeInTheDocument();
    expect(timeline.queryByRole('button', { name: /^Range / })).not.toBeInTheDocument();
    expect(ref.current!.countTrainingClips()).toBe(1);
    expect(ref.current!.trainingClipLabels()).toEqual(['Sweeper', 'Increasing radius corner', 'Warmup']);
    const frames: RecordedReplayFrame[] = [];
    await act(async () => ref.current!.replay(async (frame) => { frames.push(frame); }, new AbortController().signal));
    expect(frames).toHaveLength(4);
    for (const frame of frames) expect(frame).toMatchObject({ clipLabels: fullRecordingLabels, clipOutcome: 'failed' });

    fireEvent.change(outcome, { target: { value: '' } });
    fireEvent.click(save);
    await screen.findByText('Saved drive.json beside the video.');
    expect(update).toHaveBeenLastCalledWith(annotation.id, { ranges: null, fullRecordingLabels });
    expect(onAnnotationSaved).toHaveBeenCalledTimes(2);
});

it('uses the saved simulator for renamed telemetry and allows restoring automatic detection', async () => {
    const annotation = savedAnnotation('drive.json', 'drive.mp4', 'renamed.jsonl', null);
    mockAnnotationPicker([annotation]);
    const addedGame: TrainingAnnotation = { ...annotation, selection: { ...annotation.selection, game: 'iracing' } };
    const update = jest.mocked(window.recordedTrainingRanges!.update).mockResolvedValueOnce(addedGame).mockResolvedValueOnce(annotation);
    parse.mockImplementation(async (_, game) => ({ ...recording, game }));
    const ref = React.createRef<RecordedFrameViewerHandle>();
    render(<RecordedFrameViewer ref={ref} configuration={cloneConfig()} disabled={false} onFrame={jest.fn()} />);
    await editAnnotationFromFolder(annotation.name);
    await loadAnnotationPreview(2.5);
    const game = screen.getByLabelText('Game for JSONL without game metadata');
    const save = screen.getByRole('button', { name: 'Save training annotation' });
    expect(game).toHaveValue('');
    expect(parse).toHaveBeenLastCalledWith(telemetryStream('renamed.jsonl'), 'acc', expect.any(AbortSignal));

    fireEvent.change(game, { target: { value: 'iracing' } });
    await screen.findByText(/^iracing ·/);
    const consume = jest.fn(async () => undefined);
    await act(async () => ref.current!.replay(consume, new AbortController().signal));
    expect(consume).toHaveBeenLastCalledWith(expect.objectContaining({ session: expect.objectContaining({ game: 'acc' }) }));

    fireEvent.click(save);
    await screen.findByText('Saved drive.json beside the video.');
    expect(update).toHaveBeenLastCalledWith(annotation.id, { ranges: null, game: 'iracing' });
    consume.mockClear();
    await act(async () => ref.current!.replay(consume, new AbortController().signal));
    expect(consume).toHaveBeenLastCalledWith(expect.objectContaining({ session: expect.objectContaining({ game: 'iracing' }) }));

    fireEvent.change(game, { target: { value: '' } });
    await screen.findByText(/^acc ·/);
    fireEvent.click(save);
    await screen.findByText('Saved drive.json beside the video.');
    expect(update).toHaveBeenLastCalledWith(annotation.id, { ranges: null, game: null });
    expect(game).toHaveValue('');
});

it('decodes and replays the clips from each checked annotation in one pass, including overlapping clips', async () => {
    const ref = React.createRef<RecordedFrameViewerHandle>();
    const config = cloneConfig();
    config.runtime.controlIntervalMs = 200;
    const rows = Array.from({ length: 21 }, (_, index) => recordedRow(index, index / 10, 0, 0, 2));
    decodedTimes = rows.map(({ timeSeconds }) => timeSeconds);
    const first = { ...recording, id: 'first', rows, durationSeconds: 2 };
    const second = { ...recording, id: 'second', rows, durationSeconds: 2 };
    const firstTelemetry = 'iracing_1795554000000_123abc456def.jsonl';
    const secondTelemetry = 'second-controls.jsonl';
    parse.mockImplementation(async (_, game) => ({ ...(game === 'iracing' ? first : second), game }));
    const secondAnnotation = savedAnnotation('second.json', 'second-camera.webm', secondTelemetry,
        [{ start: 0.6, end: 0.7, label: 'Overtake' }]);
    const open = mockAnnotationPicker([
        savedAnnotation('first.json', 'first-camera.mp4', firstTelemetry,
            [{ start: 0, end: 0.3, label: 'Traffic' }, { start: 0.2, end: 0.4, label: 'Hairpin' }, { start: 0.4, end: 0.5 }]),
        { ...secondAnnotation, selection: { ...secondAnnotation.selection, game: 'ac' } },
        savedAnnotation('extra.json', 'extra.mp4', 'extra.jsonl', null),
        savedAnnotation('empty.json', 'empty.mp4', 'empty.jsonl', []),
    ]);
    const onReplayReadyChange = jest.fn();
    const onReplaySelectionChange = jest.fn();
    function View() {
        const [container, setContainer] = React.useState<HTMLDivElement | null>(null);
        return <>
            <RecordedFrameViewer ref={ref} configuration={config} disabled={false}
                trainingPickerContainer={container} onFrame={jest.fn()} onReplayReadyChange={onReplayReadyChange}
                onReplaySelectionChange={onReplaySelectionChange} />
            <section aria-label="AI driver"><div ref={setContainer} /></section>
        </>;
    }
    render(<View />);
    const aiDriver = within(screen.getByRole('region', { name: 'AI driver' }));
    const picker = aiDriver.getByLabelText('Select annotation files for training');
    const selectTrainingFiles = (...names: string[]) => fireEvent.change(picker, { target: {
        files: names.map((name) => new File(['{}'], name)),
    } });
    expect(onReplayReadyChange).toHaveBeenLastCalledWith(false);
    expect(ref.current!.countTrainingClips()).toBe(0);
    expect(ref.current!.trainingClipLabels()).toEqual([]);
    expect(picker).toHaveAttribute('multiple');

    selectTrainingFiles('extra.json');
    const extra = await aiDriver.findByRole('checkbox', { name: /^extra\.json/ });
    expect(extra).toBeChecked();
    expect(ref.current!.countTrainingClips()).toBe(1);
    expect(ref.current!.trainingClipLabels()).toEqual(['Unspecified corner type', 'Unspecified corner angle', 'Unspecified action']);
    expect(onReplayReadyChange).toHaveBeenLastCalledWith(true);
    onReplayReadyChange.mockClear();
    onReplaySelectionChange.mockClear();

    selectTrainingFiles('first.json', 'second.json', 'empty.json', 'missing.json');
    expect(await aiDriver.findByRole('group', { name: 'Annotations for training (2 selected)' })).toBeInTheDocument();
    expect(onReplayReadyChange).not.toHaveBeenCalled();
    expect(onReplaySelectionChange).toHaveBeenCalled();
    expect(extra).not.toBeChecked();
    expect(aiDriver.getByRole('checkbox', { name: /^empty\.json/ })).toBeDisabled();
    expect(ref.current!.countTrainingClips()).toBe(4);
    expect(ref.current!.trainingClipLabels()).toEqual([
        'Unspecified corner type', 'Unspecified corner angle', 'Traffic', 'Hairpin', 'Unspecified action', 'Overtake',
    ]);
    expect(aiDriver.getByRole('alert')).toHaveTextContent('missing.json: Put the video in the same folder');
    expect(open).toHaveBeenCalledTimes(5);
    expect(screen.queryByLabelText('Original recorded video')).not.toBeInTheDocument();
    expect(window.fetch).not.toHaveBeenCalled();

    const frames: RecordedDrivingFrame[] = [];
    const onProgress = jest.fn();
    await act(async () => ref.current!.replay(async (frame) => {
        expect(frame.vision).toBe(visionFrame);
        frames.push(frame);
    }, new AbortController().signal, onProgress));
    expect(createVision).toHaveBeenCalledTimes(1);
    expect(detect).toHaveBeenCalledTimes(11);
    expect(frames.filter(({ replayRole }) => replayRole === 'origin')
        .map(({ recordingId, clipLabel, videoSeconds, telemetry }) => [recordingId, clipLabel, videoSeconds, telemetry?.index])).toEqual([
        ['first.json', 'Traffic', 0, 0], ['first.json', 'Traffic', 0.1, 1],
        ['first.json', 'Traffic', 0.2, 2], ['first.json', 'Traffic', 0.3, 3],
        ['first.json', 'Hairpin', 0.2, 2], ['first.json', 'Hairpin', 0.3, 3], ['first.json', 'Hairpin', 0.4, 4],
        ['first.json', undefined, 0.4, 4], ['first.json', undefined, 0.5, 5],
        ['second.json', 'Overtake', 0.6, 6], ['second.json', 'Overtake', 0.7, 7],
    ]);
    expect(frames.filter(({ startsRange }) => startsRange).map(({ clipLabel, videoSeconds, replayRole }) =>
        [clipLabel, videoSeconds, replayRole])).toEqual([
        ['Traffic', 0, 'origin'], ['Hairpin', 0, 'history'], [undefined, 0.1, 'history'], ['Overtake', 0.3, 'history'],
    ]);
    expect(mockInput).toHaveBeenCalledTimes(2);
    expect(sampleAtTimestamps).toHaveBeenCalledTimes(2);
    for (const [targets] of sampleAtTimestamps.mock.calls) {
        const times = Array.from(targets);
        expect(times.every((time, index) => index === 0 || time > times[index - 1])).toBe(true);
    }
    expect(disposeInput).toHaveBeenCalledTimes(2);
    [14, 5].forEach((totalFrames, index) => {
        const recordingNumber = index + 1;
        const completed = onProgress.mock.calls
            .map(([position]) => position)
            .filter((position) => position.recordingNumber === recordingNumber);
        expect(completed[0]).toEqual({ recordingNumber, recordingCount: 2, processedFrames: 0, totalFrames });
        expect(completed[completed.length - 1]).toEqual({
            recordingNumber, recordingCount: 2, processedFrames: totalFrames, totalFrames,
        });
        expect(completed.every(({ processedFrames }, position) =>
            position === 0 || completed[position - 1].processedFrames < processedFrames)).toBe(true);
    });
    expect(parse.mock.calls).toEqual([
        [telemetryStream(firstTelemetry), 'iracing', expect.any(AbortSignal)],
        [telemetryStream(secondTelemetry), 'ac', expect.any(AbortSignal)],
    ]);

    selectTrainingFiles('empty.json', 'missing.json');
    await waitFor(() => expect(onReplayReadyChange).toHaveBeenLastCalledWith(false));
    expect(aiDriver.getByRole('group', { name: 'Annotations for training (0 selected)' })).toBeInTheDocument();
    expect(ref.current!.countTrainingClips()).toBe(0);
});

it('keeps clip IDs stable within a clip and distinguishes same-label ranges', async () => {
    const annotation = savedAnnotation('drive.json', 'drive.mp4', 'drive.jsonl', [
        { start: 0, end: 0.1, label: 'Hairpin', outcome: 'success' },
        { start: 0.2, end: 0.3, label: 'Hairpin', outcome: 'failed' },
    ]);
    mockAnnotationPicker([annotation]);
    const ref = React.createRef<RecordedFrameViewerHandle>();
    render(<RecordedFrameViewer ref={ref} configuration={cloneConfig()} disabled={false} onFrame={jest.fn()} />);
    await editAnnotationFromFolder(annotation.name);
    await loadAnnotationPreview(2.5);

    const signal = new AbortController().signal;
    const frames: RecordedReplayFrame[] = [];
    await act(async () => ref.current!.replay(async (frame) => { frames.push(frame); }, signal));

    expect(frames.map(({ startsRange, clipLabel }) => [startsRange, clipLabel])).toEqual([
        [true, 'Hairpin'], [true, 'Hairpin'], [false, 'Hairpin'], [false, 'Hairpin'], [false, 'Hairpin'],
    ]);
    const clipIds = frames.map(({ clipId }) => clipId);
    expect(frames.map(({ clipOutcome }) => clipOutcome)).toEqual(['success', 'failed', 'failed', 'failed', 'failed']);
    expect(clipIds).toEqual([expect.any(String), expect.any(String), clipIds[1], clipIds[1], clipIds[1]]);
    expect(clipIds[0]).not.toBe(clipIds[1]);
    expect(frames.every(({ sourceId, telemetrySourceId }) =>
        sourceId === annotation.videoUrl && telemetrySourceId === annotation.telemetryUrl)).toBe(true);
});

it('captures one 100 ms training timeline with adjacent source history for every shared sample', async () => {
    const annotation = savedAnnotation('drive.json', 'drive.mp4', 'drive.jsonl', [
        { start: 0, end: 0.025 }, { start: 0.2, end: 0.6, label: 'Hairpin' }, { start: 0.6, end: 0.8, label: 'Traffic' },
    ]);
    mockAnnotationPicker([annotation]);
    const pairedTimes = Array.from({ length: 33 }, (_, index) => index / 40);
    decodedTimes = pairedTimes.filter(time => time !== 0.3);
    parse.mockResolvedValue({ ...recording, durationSeconds: 0.8,
        rows: pairedTimes.map((time, index) => ({ ...recordedRow(index, time, 0, 0, 2), segment: time < 0.5 ? 0 : 1 })) });
    const ref = React.createRef<RecordedFrameViewerHandle>();
    const config = cloneConfig();
    config.runtime.controlIntervalMs = 250;
    render(<RecordedFrameViewer ref={ref} configuration={config} disabled={false} onFrame={jest.fn()} />);
    fireEvent.change(screen.getByLabelText('Select annotation files for training'), {
        target: { files: [new File(['{}'], annotation.name)] },
    });
    await screen.findByRole('checkbox', { name: /^drive\.json/ });

    detect.mockImplementation(async () => ({ ...visionFrame }));
    const frames: RecordedDrivingFrame[] = [];
    const onProgress = jest.fn();
    await act(async () => ref.current!.replay(async (frame) => { frames.push(frame); }, new AbortController().signal,
        onProgress));

    const times = (label: string, role: RecordedReplayRole) => frames.filter(frame => frame.clipLabel === label
        && frame.replayRole === role).map(frame => frame.videoSeconds);
    expect(times('Hairpin', 'origin')).toEqual([0.2, 0.4, 0.5, 0.6]);
    expect(times('Traffic', 'origin')).toEqual([0.6, 0.7, 0.8]);
    expect(times('Hairpin', 'history')).toEqual([0.125, 0.15, 0.175, 0.225, 0.25, 0.275, 0.325, 0.35, 0.375, 0.525, 0.55, 0.575]);
    expect(times('Traffic', 'history')).toEqual([0.525, 0.55, 0.575, 0.625, 0.65, 0.675, 0.725, 0.75, 0.775]);
    expect(frames.filter(frame => frame.startsRange).map(({ clipLabel, videoSeconds }) => [clipLabel, videoSeconds]))
        .toEqual([['Hairpin', 0.125], ['Hairpin', 0.325], ['Hairpin', 0.5], ['Traffic', 0.525]]);
    const sharedBoundary = frames.filter(({ videoSeconds }) => videoSeconds === 0.6);
    expect(sharedBoundary.map(({ clipLabel }) => clipLabel)).toEqual(['Hairpin', 'Traffic']);
    expect(sharedBoundary[0].vision).toBe(sharedBoundary[1].vision);
    expect(sampleAtTimestamps).toHaveBeenCalledTimes(1);
    expect(detect).toHaveBeenCalledTimes(new Set(frames.map(({ videoSeconds }) => videoSeconds)).size);
    const lastReport = onProgress.mock.calls[onProgress.mock.calls.length - 1][0];
    expect(lastReport.processedFrames).toBe(lastReport.totalFrames);
});

it('keeps shared telemetry available when vision fails and propagates cancellations', async () => {
    const annotation = savedAnnotation('drive.json', 'drive.mp4', 'drive.jsonl', [{ start: 0, end: 0.2 }]);
    mockAnnotationPicker([annotation]);
    decodedTimes = [0, 0.1, 0.2];
    parse.mockResolvedValue({ ...recording, durationSeconds: 0.2,
        rows: decodedTimes.map((time, index) => recordedRow(index, time, 0, 0, 2)) });
    const ref = React.createRef<RecordedFrameViewerHandle>();
    render(<RecordedFrameViewer ref={ref} configuration={cloneConfig()} disabled={false} onFrame={jest.fn()} />);
    fireEvent.change(screen.getByLabelText('Select annotation files for training'), {
        target: { files: [new File(['{}'], annotation.name)] },
    });
    await screen.findByRole('checkbox', { name: /^drive\.json/ });

    const frames: RecordedDrivingFrame[] = [];
    const replay = () => ref.current!.replay(async (frame) => { frames.push(frame); }, new AbortController().signal);
    detect.mockRejectedValueOnce(new Error('GPU frame failed'));
    await act(async () => replay());
    expect(frames.map(({ telemetry, vision, visionError }) => [telemetry?.index, vision, visionError]))
        .toEqual([[0, undefined, 'GPU frame failed'], [1, visionFrame, undefined], [2, visionFrame, undefined]]);

    detect.mockRejectedValueOnce(new DOMException('Vision inference cancelled.', 'AbortError'));
    await act(async () => { await expect(replay()).rejects.toMatchObject({ name: 'AbortError' }); });
    expect(frames).toHaveLength(3);
});

it('ignores an in-flight inspection after cancellation', async () => {
    let finish!: (value: DrivingVisionFrame) => void;
    detect.mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
    render(<RecordedFrameViewer configuration={cloneConfig()} disabled={false} onFrame={() => undefined} />);
    await loadVideo();
    fireEvent.click(screen.getByRole('button', { name: 'Inspect current frame' }));
    await waitFor(() => expect(detect).toHaveBeenCalled());
    fireEvent.click(screen.getByRole('button', { name: 'Cancel inspection' }));
    await act(async () => { finish(visionFrame); });
    expect(screen.queryByLabelText('track observation grid')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Inspect current frame' })).toBeEnabled();
});

it('uses exact frame timestamps and runs vision only for frames with paired telemetry', async () => {
    const annotation = savedAnnotation('drive.json', 'drive.mp4', 'drive.jsonl', [{ start: 0.1, end: 0.5 }]);
    const rows = [0, 0.083333, 0.183333, 0.25, 0.383333, 0.5]
        .map((time, index) => recordedRow(index, time, 0, 0, index + 2));
    parse.mockResolvedValue({ ...recording, rows, durationSeconds: 0.5 });
    mockAnnotationPicker([annotation]);
    const ref = React.createRef<RecordedFrameViewerHandle>();
    render(<RecordedFrameViewer ref={ref} configuration={cloneConfig()} disabled={false} onFrame={jest.fn()} />);
    fireEvent.change(screen.getByLabelText('Select annotation files for training'), { target: { files: [new File(['{}'], annotation.name)] } });
    await screen.findByRole('checkbox', { name: /^drive\.json/ });
    expect(screen.queryByLabelText('Original recorded video')).not.toBeInTheDocument();

    // The video clock can report fractional microseconds while JSONL stores whole microseconds.
    const beforeGap = decodeSample(0.18333333);
    const withoutTelemetry = decodeSample(0.28333333);
    const afterGap = decodeSample(0.38333333);
    sampleAtTimestamps.mockImplementationOnce(async function* () {
        yield* [null, null, beforeGap, withoutTelemetry, afterGap, null];
    });
    const signal = new AbortController().signal;
    const replayed: RecordedDrivingFrame[] = [];
    await act(async () => ref.current!.replay(async (frame) => { replayed.push(frame); }, signal));

    expect(replayed.map(({ videoSeconds, telemetry, vision, startsRange }) => [videoSeconds, telemetry?.index, vision, startsRange]))
        .toEqual([[0.183333, 2, visionFrame, true], [0.383333, 4, visionFrame, true]]);
    expect(replayed.map(({ sampleSeconds, clipStartSeconds, clipEndSeconds }) => [sampleSeconds, clipStartSeconds, clipEndSeconds]))
        .toEqual([[0.2, 0.1, 0.5], [0.4, 0.1, 0.5]]);
    expect(beforeGap.draw).toHaveBeenCalledTimes(1);
    expect(withoutTelemetry.draw).not.toHaveBeenCalled();
    expect(afterGap.draw).toHaveBeenCalledTimes(1);
    expect(detect).toHaveBeenCalledTimes(2);
    for (const { close } of [beforeGap, withoutTelemetry, afterGap]) expect(close).toHaveBeenCalledTimes(1);
});

// Exercise the worker protocol and batch acknowledgements without starting browser threads in jsdom.
const originalCanvas = globalThis.OffscreenCanvas;
const convertToBlob = jest.fn<Promise<Blob>, [object]>();
const createWorker = jest.mocked(createRecordedWorker);
const extractionRows = () => recording.rows.map(row => ({ ...row,
    sample: { ...row.sample, Graphics_analyst_session_time: row.timeSeconds } }));
const extractionOutput = () => ({
    append: jest.fn(async (_batch: unknown[]) => undefined),
    finishRecording: jest.fn(async (_recording: PreparedRecording) => undefined),
});
function setupExtraction() {
    convertToBlob.mockReset().mockResolvedValue(new Blob(['frame pixels'], { type: 'image/png' }));
    globalThis.OffscreenCanvas = class {
        constructor(readonly width: number, readonly height: number) {}
        getContext() { return {}; }
        convertToBlob = convertToBlob;
    } as unknown as typeof OffscreenCanvas;
    createWorker.mockReset().mockImplementation(() => {
        const worker = { terminate: jest.fn(), postMessage: (data: ExtractionCommand) => {
            queueMicrotask(() => { void handle(data); });
        } } as unknown as Worker;
        const handle = createExtractionHandler(data => {
            queueMicrotask(() => worker.onmessage?.(new MessageEvent('message', { data })));
        });
        return worker;
    });
    return jest.fn(async (_index: number) => extractionOutput());
}
afterEach(() => { globalThis.OffscreenCanvas = originalCanvas; });

it('reports selected sessions and extracts only missing ones with stable recording and media IDs', async () => {
    const annotations = ['cached', 'new', 'unchecked', 'empty'].map(name => ({
        ...savedAnnotation(name + '.json', name + '.mp4', name + '.jsonl', name === 'empty' ? [] : null),
        sessionKey: name, videoSourceId: 'video-' + name, telemetrySourceId: 'telemetry-' + name,
    }));
    const labels = { cornerType: 'Chicane', action: 'Traffic' };
    annotations[0].selection.ranges = [{ start: 0, end: 0.2, labels: { action: 'Overtake' } }];
    annotations[1].selection.fullRecordingLabels = labels;
    annotations[1].selection.fullRecordingOutcome = 'success';
    mockAnnotationPicker(annotations);
    const open = setupExtraction();
    parse.mockResolvedValue({ ...recording, rows: extractionRows() });
    const ref = React.createRef<RecordedFrameViewerHandle>();
    render(<RecordedFrameViewer ref={ref} configuration={cloneConfig()} disabled={false} onFrame={jest.fn()} />);
    fireEvent.change(screen.getByLabelText('Select annotation files for training'), { target: {
        files: annotations.map(({ name }) => new File(['{}'], name)),
    } });
    fireEvent.click(await screen.findByRole('checkbox', { name: /^unchecked\.json/ }));
    const selected = ref.current!.extractionSelection();
    expect(selected.sessions).toEqual(['cached', 'new']);
    expect(selected.excluded).toEqual(['unchecked', 'empty']);
    expect(Array.from(selected.annotations ?? [])).toEqual([
        ['cached', annotations[0].selection.ranges],
        ['new', [{ labels, outcome: 'success' }]],
    ]);
    const signal = new AbortController().signal;
    const progress = jest.fn();
    await act(async () => ref.current!.extract(open, signal, progress, 3, new Set()));
    expect(createWorker).not.toHaveBeenCalled();
    expect(open).not.toHaveBeenCalled();
    await act(async () => ref.current!.extract(open, signal, progress, 3, new Set(['new', 'unchecked'])));
    expect(createWorker).toHaveBeenCalledTimes(1);
    expect(open.mock.calls).toEqual([[0]]);
    expect(window.fetch).toHaveBeenCalledTimes(1);
    expect(window.fetch).toHaveBeenCalledWith(annotations[1].telemetryUrl);
    expect(progress).toHaveBeenLastCalledWith(expect.objectContaining({ completedRecordings: 1, recordingCount: 1, workerCount: 1 }));
    const output = await open.mock.results[0].value;
    expect(output.append.mock.calls[0][0][0]).toMatchObject({
        recordingId: 'new', session: { id: 'new' }, clipId: JSON.stringify(['new', 0]),
        sourceId: 'video-new', telemetrySourceId: 'telemetry-new', clipLabels: labels, clipOutcome: 'success',
    });
});

it('tracks extraction across clips and recordings even when a range has no video', async () => {
    const annotations = [
        savedAnnotation('first.json', 'first.mp4', 'first.jsonl', [
            { start: 0.125, end: 0.375 }, { start: 0.25, end: 0.25 }, { start: 2.6, end: 2.9 }, { start: 3.5, end: 3.6 },
        ]),
        savedAnnotation('second.json', 'second.mp4', 'second.jsonl', null),
    ];
    mockAnnotationPicker(annotations);
    parse.mockResolvedValue({ ...recording, durationSeconds: 3.2, rows: extractionRows() });
    decodedTimes = [0.25, 1.25];
    const openWriter = setupExtraction();
    const ref = React.createRef<RecordedFrameViewerHandle>();
    render(<RecordedFrameViewer ref={ref} configuration={cloneConfig()} disabled={false} onFrame={jest.fn()} />);
    fireEvent.change(screen.getByLabelText('Select annotation files for training'), { target: {
        files: annotations.map(({ name }) => new File(['{}'], name)),
    } });
    await screen.findByRole('group', { name: 'Annotations for training (2 selected)' });

    const onProgress = jest.fn();
    await act(async () => ref.current!.extract(openWriter, new AbortController().signal, onProgress));

    const fractions = onProgress.mock.calls.map(([position]) => position.fraction);
    expect(fractions.every((value, index) => index === 0 || value >= fractions[index - 1])).toBe(true);
    expect(fractions[0]).toBe(0);
    const totals = { recordingCount: 2, workerCount: 1 };
    const first = { workerNumber: 1, recordingNumber: 1, recordingName: 'first.json' };
    const second = { workerNumber: 1, recordingNumber: 2, recordingName: 'second.json' };
    expect(onProgress).toHaveBeenCalledWith({ ...totals, completedRecordings: 0, processedFrames: 1, fraction: 0.1,
        workers: [{ ...first, status: 'extracting', processedFrames: 1, fraction: 0.125 }] });
    expect(onProgress).toHaveBeenCalledWith({ ...totals, completedRecordings: 1, processedFrames: 2, fraction: 0.8,
        workers: [{ ...second, status: 'starting', processedFrames: 0, fraction: 0 }] });
    expect(onProgress).toHaveBeenCalledWith({ ...totals, completedRecordings: 1, processedFrames: 4, fraction: 0.9,
        workers: [{ ...second, status: 'extracting', processedFrames: 2, fraction: 0.5 }] });
    expect(onProgress).toHaveBeenLastCalledWith({ ...totals, completedRecordings: 2, processedFrames: 4, fraction: 1,
        workers: [{ ...second, status: 'complete', processedFrames: 2, fraction: 1 }] });
    expect(createVision).toHaveBeenCalledTimes(1);
    expect(dispose).toHaveBeenCalledTimes(1);
    expect(samplesInRange).toHaveBeenCalledTimes(3);
});

it('extracts every native frame and complete telemetry row in the clip, including unmatched data', async () => {
    const labels = { cornerType: 'Kink', cornerAngle: 'Constant radius corner', action: 'Defend' };
    const annotation = savedAnnotation('drive.json', 'drive.mp4', 'drive.jsonl', [{ start: 0.1, end: 0.45, labels, outcome: 'failed' }]);
    const rows = [0, 0.1, 0.2, 0.3, 0.6].map((time, index) => {
        const row = recordedRow(index, time, 0.5, 0, 2);
        return { ...row, sample: { ...row.sample, Graphics_analyst_session_time: time, Graphics_car_coordinates: Array.from({ length: 60 }, () => ({ x: 1, y: 2, z: 3 })) } };
    });
    parse.mockResolvedValue({ ...recording, rows, durationSeconds: 0.6 });
    const sourceFrames = [0.09, 0.1, 0.13, 0.3, 0.44, 0.45, 0.46].map(decodeSample);
    samplesInRange.mockImplementationOnce(async function* () { yield* sourceFrames; });
    const openWriter = setupExtraction();
    mockAnnotationPicker([annotation]);
    const ref = React.createRef<RecordedFrameViewerHandle>();
    render(<RecordedFrameViewer ref={ref} configuration={cloneConfig()} disabled={false} onFrame={jest.fn()} />);
    fireEvent.change(screen.getByLabelText('Select annotation files for training'), { target: { files: [new File(['{}'], annotation.name)] } });
    await screen.findByRole('checkbox', { name: /^drive\.json/ });

    await act(async () => ref.current!.extract(openWriter, new AbortController().signal, undefined, 8));

    expect(createWorker).toHaveBeenCalledTimes(1);
    expect(parse).toHaveBeenCalledWith(telemetryStream('drive.jsonl'), 'acc', undefined, { fullRows: true });
    const { append, finishRecording } = await openWriter.mock.results[0].value;
    const [[header], savedRows, frames, images] = append.mock.calls.map(([batch]: [unknown[]]) => batch);
    expect(header).toMatchObject({ recordingId: annotation.id, startSeconds: 0.1, endSeconds: 0.45, clipLabels: labels, clipOutcome: 'failed' });
    expect(savedRows).toEqual(rows.slice(1, 4));
    expect(frames.map((entry: any) => entry.videoSampleTime)).toEqual([0.1, 0.13, 0.3, 0.44, 0.45]);
    expect(frames.every((entry: any) => entry.vision instanceof ArrayBuffer)).toBe(true);
    expect(images).toHaveLength(5);
    expect(finishRecording).toHaveBeenCalledWith(expect.objectContaining({ labels: classNames }));
    expect(convertToBlob).toHaveBeenCalledTimes(5);
    expect(detect).toHaveBeenCalledTimes(5);
    expect(sampleAtTimestamps).not.toHaveBeenCalled();
    expect(sourceFrames.every((sample) => sample.close.mock.calls.length === 1)).toBe(true);
});

async function selectExtractionJobs() {
    const annotations = ['first', 'second', 'third'].map(name =>
        savedAnnotation(name + '.json', name + '.mp4', name + '.jsonl', null));
    mockAnnotationPicker(annotations);
    const ref = React.createRef<RecordedFrameViewerHandle>();
    render(<RecordedFrameViewer ref={ref} configuration={cloneConfig()} disabled={false} onFrame={jest.fn()} />);
    fireEvent.change(screen.getByLabelText('Select annotation files for training'), { target: {
        files: annotations.map(({ name }) => new File(['{}'], name)),
    } });
    await screen.findByRole('group', { name: 'Annotations for training (3 selected)' });
    return ref.current!;
}

it('waits for each session to be saved before starting the next recording on the same worker', async () => {
    const viewer = await selectExtractionJobs();
    const open = setupExtraction();
    parse.mockResolvedValue({ ...recording, rows: extractionRows() });
    const first = extractionOutput();
    let release!: () => void;
    first.finishRecording.mockImplementationOnce(() => new Promise(resolve => { release = () => resolve(undefined); }));
    open.mockResolvedValueOnce(first);
    let task!: Promise<void>;
    act(() => { task = viewer.extract(open, new AbortController().signal); });
    await waitFor(() => expect(first.finishRecording).toHaveBeenCalledTimes(1));
    expect(open.mock.calls).toEqual([[0]]);
    expect(parse).toHaveBeenCalledTimes(1);
    await act(async () => { release(); await task; });
    expect(open.mock.calls).toEqual([[0], [1], [2]]);
    expect(createWorker).toHaveBeenCalledTimes(1);
});

it('waits for a pending writer to open on cancellation so its partial file can be discarded', async () => {
    const viewer = await selectExtractionJobs();
    const open = setupExtraction();
    const controller = new AbortController();
    parse.mockResolvedValue({ ...recording, rows: extractionRows() });
    let release!: () => void;
    open.mockResolvedValueOnce(extractionOutput()).mockImplementationOnce(() =>
        new Promise(resolve => { release = () => resolve(extractionOutput()); }));
    let task!: Promise<void>;
    act(() => { task = viewer.extract(open, controller.signal); });
    await waitFor(() => expect(open).toHaveBeenCalledTimes(2));
    const cancelled = expect(task).rejects.toThrow(/cancelled/);
    controller.abort();
    await waitFor(() => expect(createWorker.mock.results[0].value.terminate).toHaveBeenCalledTimes(1));
    expect(screen.getByText('Extracting recordings')).toBeInTheDocument();
    await act(async () => { release(); await cancelled; });
    expect(parse).toHaveBeenCalledTimes(1);
    expect(open.mock.calls).toEqual([[0], [1]]);
});

it('runs separate workers concurrently and reuses the free worker for the next session', async () => {
    const viewer = await selectExtractionJobs();
    const open = setupExtraction();
    const session = { ...recording, rows: extractionRows() };
    parse.mockResolvedValue(session);
    let release!: () => void;
    const firstFrame = new Promise<void>(resolve => { release = resolve; });
    const slow = { detect: jest.fn(async () => { await firstFrame; return visionFrame; }), dispose: jest.fn() };
    const fast = { detect: jest.fn(async () => visionFrame), dispose: jest.fn() };
    createVision.mockResolvedValueOnce(slow as unknown as RecordedDrivingVision)
        .mockResolvedValueOnce(fast as unknown as RecordedDrivingVision);
    const progress = jest.fn();
    let task!: Promise<void>;
    act(() => { task = viewer.extract(open, new AbortController().signal, progress, 2); });
    await waitFor(() => expect(fast.dispose).toHaveBeenCalledTimes(1));
    expect(slow.detect).toHaveBeenCalledTimes(1);
    expect(slow.dispose).not.toHaveBeenCalled();
    expect(fast.detect).toHaveBeenCalledTimes(8);
    const first = { workerNumber: 1, recordingNumber: 1, recordingName: 'first.json' };
    const second = { workerNumber: 2, recordingNumber: 2, recordingName: 'second.json' };
    const third = { workerNumber: 2, recordingNumber: 3, recordingName: 'third.json' };
    const starting = { status: 'starting', processedFrames: 0, fraction: 0 };
    const waiting = { ...first, ...starting, status: 'extracting' };
    const complete = { status: 'complete', processedFrames: 4, fraction: 1 };
    expect(progress).toHaveBeenLastCalledWith(expect.objectContaining({ completedRecordings: 2, processedFrames: 8,
        workers: [waiting, { ...third, ...complete }] }));
    await act(async () => {
        release();
        await task;
    });
    expect(createWorker).toHaveBeenCalledTimes(2);
    expect(createVision).toHaveBeenCalledTimes(2);
    expect(slow.dispose).toHaveBeenCalledTimes(1);
    expect(open.mock.calls).toEqual([[0], [1], [2]]);
    const outputs = await Promise.all(open.mock.results.map(r => r.value));
    outputs.forEach((output, index) => {
        expect(output.finishRecording).toHaveBeenCalledTimes(1);
        expect(output.append.mock.calls[0][0][0]).toMatchObject({ recordingName: [first, second, third][index].recordingName });
    });
    // Earlier snapshots still describe the original assignment and an independent frame count.
    expect(progress).toHaveBeenNthCalledWith(1, expect.objectContaining({
        workers: [{ ...first, ...starting }, { ...second, ...starting }] }));
    expect(progress).toHaveBeenCalledWith(expect.objectContaining({ completedRecordings: 0, processedFrames: 2,
        workers: [waiting, { ...second, status: 'extracting', processedFrames: 2, fraction: 0.05 }] }));
    expect(progress).toHaveBeenCalledWith(expect.objectContaining({ completedRecordings: 1, processedFrames: 4,
        workers: [waiting, { ...third, ...starting }] }));
    expect(progress).toHaveBeenLastCalledWith({ completedRecordings: 3, recordingCount: 3, processedFrames: 12,
        workerCount: 2, fraction: 1, workers: [{ ...first, ...complete }, { ...third, ...complete }] });
    const fractions = progress.mock.calls.map(([position]) => position.fraction);
    expect(fractions).toEqual([...fractions].sort((a, b) => a - b));
    for (const { value } of createWorker.mock.results) expect(value.terminate).toHaveBeenCalledTimes(1);
});

it.each(['cancel', 'error'])('stops all extraction workers on %s without scheduling more recordings', async reason => {
    const viewer = await selectExtractionJobs();
    const open = setupExtraction();
    const controller = new AbortController();
    parse.mockImplementation(() => new Promise(() => {}));
    const progress = jest.fn();
    let task!: Promise<void>;
    act(() => { task = viewer.extract(open, controller.signal, progress, 2); });
    await waitFor(() => expect(parse).toHaveBeenCalledTimes(2));
    await act(async () => {
        if (reason === 'cancel') controller.abort();
        else createWorker.mock.results[1].value.onerror({ message: 'worker stopped' });
        await expect(task).rejects.toThrow(reason === 'cancel' ? /cancelled/ : /second.json: worker stopped/);
    });
    expect(parse).toHaveBeenCalledTimes(2);
    expect(progress).toHaveBeenLastCalledWith(expect.objectContaining({ workers: [
        expect.objectContaining({ workerNumber: 1, status: 'extracting' }),
        expect.objectContaining({ workerNumber: 2, status: reason === 'cancel' ? 'extracting' : 'failed' }),
    ] }));
    for (const { value } of createWorker.mock.results) expect(value.terminate).toHaveBeenCalledTimes(1);
});

it('marks the worker whose file write failed and preserves the other worker’s progress', async () => {
    const viewer = await selectExtractionJobs();
    const open = setupExtraction();
    const first = extractionOutput();
    const second = extractionOutput();
    open.mockResolvedValueOnce(first).mockResolvedValueOnce(second);
    parse.mockResolvedValue({ ...recording, rows: extractionRows() });
    first.append.mockImplementation(() => new Promise(() => {}));
    second.append.mockRejectedValueOnce(new Error('Disk full'));
    const progress = jest.fn();
    await act(async () => {
        await expect(viewer.extract(open, new AbortController().signal, progress, 2)).rejects.toThrow('Disk full');
    });
    expect(progress).toHaveBeenLastCalledWith(expect.objectContaining({ completedRecordings: 0, workers: [
        expect.objectContaining({ workerNumber: 1, recordingName: 'first.json', status: 'extracting' }),
        expect.objectContaining({ workerNumber: 2, recordingName: 'second.json', status: 'failed' }),
    ] }));
    expect(parse).toHaveBeenCalledTimes(2);
});
