import React from 'react';
import { act, fireEvent, render as renderComponent, screen, within } from '@testing-library/react';
import LiveTrackVision, { TrackVisionHandle } from './LiveTrackVision';
import { GpuInferenceError, TrackVisionModel } from './track-vision-model';
import { TrackPositionModel } from './track-position-model';
import * as operationComponents from 'contexts/OperationComponentRefContext';
import { drawVisionOverlay } from './vision-overlay';
import { MODEL_LABELS, vision } from './test-fixtures';
import { VISION_MAX_AGE_MS } from './track-vision-types';
import { reconstructTrack } from './track-reconstruction';
import { PhraseEngine } from '../live-phrases/phrase-engine';
import { circuitMap } from '../live-phrases/test-fixtures';
import { liveTelemetryStore } from '../live-telemetry-store';
import { TRACK_VISION_SETTINGS_KEY } from './track-vision-settings';
import type { GpuDepth } from 'common/vision/vision-gpu-depth';
import type { GpuSegments } from 'common/vision/vision-gpu-segments';
import { SessionScreenCaptureControls, SessionScreenCaptureProvider } from '../live-session-recording/SessionScreenCapture';

jest.mock('./vision-overlay', () => ({ drawVisionOverlay: jest.fn() }));
jest.mock('./track-position-model', () => ({ TrackPositionModel: { load: jest.fn() } }));

jest.mock('./track-vision-model', () => ({
    ...jest.requireActual('./track-vision-model'), TrackVisionModel: { loadBuiltin: jest.fn(), loadBackend: jest.fn() },
}));

const selectStep = (name: string) => fireEvent.click(screen.getByRole('tab', { name }));
const cameraButton = (name: string) => {
    selectStep('Camera position');
    return screen.getByRole('button', { name });
};
const render = (element: React.ReactElement) => {
    const view = renderComponent(element, { wrapper: ({ children }) => (
        <SessionScreenCaptureProvider><SessionScreenCaptureControls />{children}</SessionScreenCaptureProvider>
    ) });
    const settings = screen.queryByText('Settings');
    if (settings) fireEvent.click(settings);
    return view;
};

const flush = async () => { await act(async () => { await Promise.resolve(); }); };
const startCapture = async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Refresh sources' }));
    await flush();
    fireEvent.change(screen.getByRole('combobox', { name: 'Game window or screen' }), { target: { value: 'window:42' } });
    fireEvent.click(screen.getByRole('button', { name: 'Share game screen' }));
    await flush();
};

const deferred = <T,>() => {
    let resolve!: (value: T) => void;
    const promise = new Promise<T>((done) => { resolve = done; });
    return { promise, resolve };
};
let track: { stop: jest.Mock; onended: (() => void) | null };
let stream: MediaStream;
let getDisplayMedia: jest.Mock;
let depthModel: { detect: jest.Mock; dispose: jest.Mock; executionProvider: string; name: string; classNames: string[]; inputSize: number };
let positionModel: { detect: jest.Mock; dispose: jest.Mock; resetHistory: jest.Mock; name: string; inputSize: number; requiresOrientation?: boolean };
let model: { detect: jest.Mock; dispose: jest.Mock; executionProvider: 'webgpu'; name: string; classNames: string[]; inputSize: number;
    segmentationLayers: Array<{ name: string; classNames: string[] }> };
const detection = { task: 'segment' as const, width: 2, height: 2, instances: [{
    classId: 0, confidence: 0.9, box: [0, 0, 1, 1] as [number, number, number, number], mask: new Uint8Array(4).fill(1),
}], classNames: ['track', 'curb'], inferenceMs: 50 };

const gpuDepthFixture = () => {
    const gpu = { read: jest.fn().mockResolvedValue(new Float32Array([1, 0.5, 0.25, 0.125])),
        readRange: jest.fn().mockResolvedValue({ near: 0.125, far: 1 }), draw: jest.fn(),
        rangeValues: undefined as { near: number; far: number } | undefined,
        dispose: jest.fn().mockResolvedValue(undefined) };
    gpu.readRange.mockImplementation(async () => { gpu.rangeValues = { near: 0.125, far: 1 }; return gpu.rangeValues; });
    return { gpu, result: { task: 'depth' as const, width: 2, height: 2, scale: 'relative' as const,
        gpu: gpu as unknown as GpuDepth, classNames: [], inferenceMs: 1 } };
};

it('submits depth before mapping same-frame GPU masks and publishes only after masks arrive', async () => {
    const pending = deferred<typeof detection.instances>();
    const gpu = { read: jest.fn(() => pending.promise), dispose: jest.fn().mockResolvedValue(undefined) };
    model.detect.mockResolvedValue({ ...detection, instances: [], gpu: gpu as unknown as GpuSegments });
    depthModel.detect.mockImplementation(async () => {
        expect(gpu.read).not.toHaveBeenCalled();
        return vision(0).detections.depth;
    });
    const ref = React.createRef<TrackVisionHandle>();
    const view = render(<LiveTrackVision ref={ref} name="vision" />);
    await flush(); await startCapture();
    expect(depthModel.detect).toHaveBeenCalledTimes(1);
    expect(gpu.read).toHaveBeenCalledTimes(1);
    expect(ref.current!.getLatestDetection()).toBeNull();
    await act(async () => { pending.resolve(detection.instances); });
    expect(ref.current!.getLatestDetection()?.detections.segment).toHaveProperty('instances', detection.instances);
    view.unmount();
    expect(gpu.dispose).toHaveBeenCalledTimes(1);
});

it('discards GPU masks arriving after capture stops', async () => {
    const pending = deferred<any>();
    const gpu = { read: jest.fn(), dispose: jest.fn().mockResolvedValue(undefined) };
    model.detect.mockReturnValue(pending.promise);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush(); await startCapture();
    fireEvent.click(screen.getByRole('button', { name: 'Stop capture' }));
    await act(async () => { pending.resolve({ ...detection, instances: [], gpu }); });
    expect(gpu.dispose).toHaveBeenCalledTimes(1);
    expect(gpu.read).not.toHaveBeenCalled();
    expect(ref.current!.getLatestDetection()).toBeNull();
});

it('rejects a frame when deferred GPU mask validation fails after depth submission', async () => {
    const gpu = { read: jest.fn().mockRejectedValue(new Error('Segmentation class ID does not match the backend labels.')),
        dispose: jest.fn().mockResolvedValue(undefined) };
    model.detect.mockResolvedValue({ ...detection, instances: [], gpu });
    const depth = gpuDepthFixture();
    depthModel.detect.mockResolvedValue(depth.result);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush(); await startCapture();
    expect(depthModel.detect).toHaveBeenCalledTimes(1);
    expect(ref.current!.getLatestDetection()).toBeNull();
    expect(model.dispose).toHaveBeenCalledTimes(1);
    expect(gpu.dispose).toHaveBeenCalledTimes(1);
    expect(depth.gpu.dispose).toHaveBeenCalledTimes(1);
    expect(depthModel.dispose).not.toHaveBeenCalled();
});

it('keeps capture and depth-map display on the GPU and shares the Filtering readback with CPU consumers', async () => {
    const frame = gpuDepthFixture();
    depthModel.detect.mockResolvedValue(frame.result);
    const ref = React.createRef<TrackVisionHandle>();
    const view = render(<LiveTrackVision ref={ref} name="vision" />);
    await flush(); await startCapture();
    expect(frame.gpu.read).not.toHaveBeenCalled();
    selectStep('Depth map'); await flush();
    expect(frame.gpu.draw).toHaveBeenCalled();
    expect(frame.gpu.readRange).toHaveBeenCalledTimes(1);
    expect(frame.gpu.read).not.toHaveBeenCalled();
    selectStep('Filtering'); await flush();
    expect(frame.gpu.read).toHaveBeenCalledTimes(1);
    expect(ref.current!.getLatestDetection()?.detections.depth).toHaveProperty('values');
    await act(async () => { await ref.current!.requestDepthValues(); });
    expect(frame.gpu.read).toHaveBeenCalledTimes(1);
    view.unmount();
    expect(frame.gpu.dispose).toHaveBeenCalledTimes(1);
});

it('downloads for an external CPU consumer and releases replaced frames without releasing the current one', async () => {
    const first = gpuDepthFixture(), second = gpuDepthFixture();
    depthModel.detect.mockResolvedValueOnce(first.result).mockResolvedValue(second.result);
    const ref = React.createRef<TrackVisionHandle>();
    const view = render(<LiveTrackVision ref={ref} name="vision" />);
    await flush(); await startCapture();
    expect(first.gpu.read).not.toHaveBeenCalled();
    await act(async () => { await ref.current!.requestDepthValues(); });
    expect(first.gpu.read).toHaveBeenCalledTimes(1);
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(second.gpu.read).toHaveBeenCalledTimes(1);
    expect(first.gpu.dispose).toHaveBeenCalledTimes(1);
    expect(second.gpu.dispose).not.toHaveBeenCalled();
    view.unmount();
    expect(second.gpu.dispose).toHaveBeenCalledTimes(1);
});

it('publishes CPU depth with its original capture after a slow GPU result', async () => {
    const slow = gpuDepthFixture(), pending = deferred<typeof slow.result>();
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush(); await startCapture();
    const first = ref.current!.getLatestDetection()!;
    await act(async () => { await ref.current!.requestDepthValues(); });
    depthModel.detect.mockReturnValueOnce(pending.promise);
    await act(async () => { jest.advanceTimersByTime(200); });
    const capturedAt = Date.now();
    await act(async () => { jest.advanceTimersByTime(1800); });
    expect(ref.current!.getLatestDetection()).toBe(first);
    await act(async () => { pending.resolve(slow.result); });
    const frame = ref.current!.getLatestDetection()!;
    expect(frame.capturedAt).toBe(capturedAt);
    expect(frame.detections.depth).toHaveProperty('values', new Float32Array([1, 0.5, 0.25, 0.125]));
    expect(slow.gpu.read).toHaveBeenCalledTimes(1);
});

it('releases GPU depth arriving after capture was stopped', async () => {
    const frame = gpuDepthFixture(), pending = deferred<any>();
    depthModel.detect.mockReturnValue(pending.promise);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush(); await startCapture();
    fireEvent.click(screen.getByRole('button', { name: 'Stop capture' }));
    await act(async () => { pending.resolve(frame.result); });
    expect(frame.gpu.dispose).toHaveBeenCalledTimes(1);
    expect(frame.gpu.read).not.toHaveBeenCalled();
    expect(ref.current!.getLatestDetection()).toBeNull();
});

beforeEach(() => {
    jest.useFakeTimers();
    window.localStorage.clear();
    liveTelemetryStore.resetSession();
    track = { stop: jest.fn(), onended: null };
    stream = { getTracks: () => [track], getVideoTracks: () => [track] } as unknown as MediaStream;
    getDisplayMedia = jest.fn().mockResolvedValue(stream);
    Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: { getDisplayMedia } });
    jest.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue();
    jest.spyOn(HTMLMediaElement.prototype, 'readyState', 'get').mockReturnValue(4);
    jest.spyOn(HTMLVideoElement.prototype, 'videoWidth', 'get').mockReturnValue(1280);
    jest.spyOn(HTMLVideoElement.prototype, 'videoHeight', 'get').mockReturnValue(720);
    const contexts = new WeakMap<HTMLCanvasElement, CanvasRenderingContext2D>();
    jest.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (this: HTMLCanvasElement): any {
        if (!contexts.has(this)) contexts.set(this, { canvas: this, drawImage: jest.fn(), clearRect: jest.fn(), save: jest.fn(), restore: jest.fn(), fillRect: jest.fn(), fillText: jest.fn(), measureText: jest.fn(() => ({ width: 80 })), getImageData: jest.fn((_x, _y, width, height) => ({ data: new Uint8ClampedArray(width * height * 4).fill(64) })), createImageData: jest.fn((width, height) => ({ data: new Uint8ClampedArray(width * height * 4) })), putImageData: jest.fn() } as any);
        return contexts.get(this)!;
    });
    model = { name: 'track-segments', classNames: ['track', 'curb'], detect: jest.fn().mockResolvedValue(detection),
        dispose: jest.fn().mockResolvedValue(undefined), executionProvider: 'webgpu', inputSize: 768,
        get segmentationLayers() { return [{ name: 'road-surface', classNames: this.classNames }]; } };
    (TrackVisionModel.loadBackend as jest.Mock).mockResolvedValue(model);
    positionModel = { name: 'track-position', inputSize: 512, detect: jest.fn(), resetHistory: jest.fn(), dispose: jest.fn().mockResolvedValue(undefined) };
    (TrackPositionModel.load as jest.Mock).mockResolvedValue(positionModel);
    depthModel = { name: 'Depth-Anything-V2-Small', classNames: [], executionProvider: 'webgpu', inputSize: 518, dispose: jest.fn().mockResolvedValue(undefined),
        detect: jest.fn().mockResolvedValue(vision(0).detections.depth) };
    (TrackVisionModel.loadBuiltin as jest.Mock).mockResolvedValue(depthModel);
    window.screenCapture = {
        listSources: jest.fn().mockResolvedValue([{ id: 'window:42', name: 'Simulator' }]),
        selectSource: jest.fn().mockResolvedValue(undefined),
    };
});

afterEach(() => { jest.restoreAllMocks(); jest.clearAllTimers(); jest.useRealTimers(); delete window.screenCapture; });

it('keeps the previous detection until asynchronous inference completes', async () => {
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await startCapture();
    const first = ref.current!.getLatestDetection()!;
    const pending = deferred<typeof detection>();
    model.detect.mockReturnValueOnce(pending.promise);
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(ref.current!.getLatestDetection()).toBe(first);
    await act(async () => { pending.resolve(detection); });
    const second = ref.current!.getLatestDetection()!;
    expect(second.capturedAt).toBeGreaterThan(first.capturedAt);
    expect(second.timing?.captureIntervalMs).toBe(second.capturedAt - first.capturedAt);
});

it('shares from the recording controls before Track Vision opens and keeps capture alive when the panel closes', async () => {
    const ref = React.createRef<TrackVisionHandle>();
    const view = render(<></>);
    await startCapture();
    expect(TrackVisionModel.loadBackend).not.toHaveBeenCalled();
    view.rerender(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(ref.current!.getLatestDetection()?.detections.segment).toEqual(detection);
    const panel = within(screen.getByRole('region', { name: 'Track Vision' }));
    expect(panel.queryByRole('combobox', { name: 'Game window or screen' })).not.toBeInTheDocument();
    expect(panel.queryByRole('button', { name: 'Stop capture' })).not.toBeInTheDocument();
    const handle = ref.current!;
    view.rerender(<></>);
    await flush();
    expect(handle.getLatestDetection()).toBeNull();
    expect(model.dispose).toHaveBeenCalledTimes(1);
    expect(track.stop).not.toHaveBeenCalled();
    expect(screen.getByRole('button', { name: 'Stop capture' })).toBeEnabled();
    view.rerender(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(ref.current!.getLatestDetection()?.detections.segment).toEqual(detection);
    expect(getDisplayMedia).toHaveBeenCalledTimes(1);
    view.unmount();
    expect(track.stop).toHaveBeenCalledTimes(1);
});

it('cancels a pending selection without replacing a newer session capture when the old stream arrives', async () => {
    const pending = deferred<MediaStream>();
    getDisplayMedia.mockReturnValueOnce(pending.promise);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await startCapture();
    fireEvent.click(screen.getByRole('button', { name: 'Cancel capture' }));
    await startCapture();
    expect(ref.current!.getLatestDetection()).not.toBeNull();
    const staleTrack = { stop: jest.fn() };
    await act(async () => { pending.resolve({ getTracks: () => [staleTrack] } as unknown as MediaStream); });
    expect(staleTrack.stop).toHaveBeenCalledTimes(1);
    expect(track.stop).not.toHaveBeenCalled();
    expect(screen.getByRole('button', { name: 'Stop capture' })).toBeEnabled();
    expect(ref.current!.getLatestDetection()).not.toBeNull();
});

it('keeps all settings together below every pipeline step', async () => {
    render(<LiveTrackVision name="vision" />);
    await flush();
    const settings = screen.getByRole('group', { name: 'Track Vision settings' });
    for (const tab of screen.getAllByRole('tab')) {
        fireEvent.click(tab);
        const panel = screen.getByRole('tabpanel');
        expect(within(panel).queryByRole('spinbutton')).not.toBeInTheDocument();
        expect(within(panel).queryByRole('slider')).not.toBeInTheDocument();
        expect(within(panel).queryByRole('combobox')).not.toBeInTheDocument();
        expect(within(settings).getByRole('group', { name: 'Camera position' })).toBeVisible();
        expect(within(settings).getByRole('slider', { name: 'Segmentation confidence' })).toBeVisible();
        expect(within(settings).getByRole('slider', { name: 'Filtering confidence' })).toBeVisible();
        expect(within(settings).getByRole('combobox', { name: 'Display label' })).toBeVisible();
        expect(within(settings).getByRole('group', { name: 'Track models' })).toBeVisible();
        expect(settings.compareDocumentPosition(panel) & Node.DOCUMENT_POSITION_PRECEDING).toBeTruthy();
    }
    expect(settings.compareDocumentPosition(screen.getByRole('status')) & Node.DOCUMENT_POSITION_PRECEDING).toBeTruthy();
});

it('offers each published segmentation layer in the display label picker', async () => {
    (TrackVisionModel.loadBackend as jest.Mock).mockResolvedValue({ ...model,
        classNames: ['asphalt road', 'alternative road', 'directly drivable'], segmentationLayers: [
            { name: 'road-surface', classNames: ['asphalt road'] },
            { name: 'driving-use', classNames: ['alternative road', 'directly drivable'] },
        ] });
    render(<LiveTrackVision name="vision" />);
    await flush();
    const picker = screen.getByRole('combobox', { name: 'Display label' });
    expect(within(within(picker).getByRole('group', { name: 'road surface' })).getByRole('option', { name: 'asphalt road' })).toBeVisible();
    expect(within(within(picker).getByRole('group', { name: 'driving use' })).getByRole('option', { name: 'directly drivable' })).toBeVisible();
    fireEvent.change(picker, { target: { value: 'alternative road' } });
    expect(picker).toHaveValue('alternative road');
});

it('restores local settings and applied calibration when Track Vision is reopened', async () => {
    const ref = React.createRef<TrackVisionHandle>();
    const { unmount } = render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    selectStep('Segmentation');
    fireEvent.change(screen.getByRole('slider', { name: 'Segmentation confidence' }), { target: { value: '0.7' } });
    fireEvent.change(screen.getByRole('slider', { name: 'Filtering confidence' }), { target: { value: '0.8' } });
    fireEvent.change(screen.getByRole('combobox', { name: 'Display label' }), { target: { value: 'curb' } });
    (TrackVisionModel.loadBuiltin as jest.Mock).mockResolvedValue({ ...depthModel, inputSize: 252 });
    fireEvent.change(screen.getByRole('combobox', { name: 'Depth input resolution' }), { target: { value: '252' } });
    await flush();
    await startCapture();
    selectStep('Camera position');
    const cameraValues: Record<string, number> = {
        'Camera height (m)': 1.8, 'Pitch down (°)': 8, 'Horizontal field of view (°)': 100,
        'Yaw right (°)': 2, 'Camera right of car center (m)': -0.5, 'Camera ahead of car origin (m)': 0.5,
    };
    for (const [label, value] of Object.entries(cameraValues)) {
        fireEvent.change(screen.getByLabelText(label), { target: { value } });
    }
    fireEvent.click(cameraButton('Enable on capture'));
    fireEvent.click(cameraButton('Apply camera calibration'));
    const calibration = ref.current!.getLatestDetection()!.calibration;
    unmount();

    render(<LiveTrackVision ref={ref} name="reopened-vision" />);
    await flush();
    expect(ref.current!.getLatestDetection()).toBeNull();
    expect(screen.getByRole('button', { name: 'Share game screen' })).toBeDisabled();
    expect(getDisplayMedia).toHaveBeenCalledTimes(1);
    expect(TrackVisionModel.loadBackend).toHaveBeenLastCalledWith();
    expect(TrackVisionModel.loadBuiltin).toHaveBeenLastCalledWith('depth', 252);
    expect(screen.queryByRole('combobox', { name: 'Segmentation input resolution' })).not.toBeInTheDocument();
    expect(screen.getByRole('combobox', { name: 'Depth input resolution' })).toHaveValue('252');
    selectStep('Segmentation');
    expect(screen.getByRole('slider', { name: 'Segmentation confidence' })).toHaveValue('0.7');
    expect(screen.getByRole('slider', { name: 'Filtering confidence' })).toHaveValue('0.8');
    expect(screen.getByRole('combobox', { name: 'Display label' })).toHaveValue('curb');
    selectStep('Camera position');
    for (const [label, value] of Object.entries(cameraValues)) expect(screen.getByLabelText(label)).toHaveValue(value);
    expect(cameraButton('Disable on capture')).toHaveAttribute('aria-pressed', 'true');
    await startCapture();
    expect(ref.current!.getLatestDetection()).toMatchObject({ calibration, filterConfidence: 0.8 });
    expect(model.detect).toHaveBeenLastCalledWith(expect.any(HTMLCanvasElement), 0.7);
    expect(screen.getByLabelText('Projected ground grid')).toBeVisible();
});

it.each(['edit', 'clear', 'resize'])('does not restore invalidated calibration after %s and reopening', async (action) => {
    const ref = React.createRef<TrackVisionHandle>();
    const { unmount } = render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    fireEvent.click(cameraButton('Apply camera calibration'));
    expect(ref.current!.getLatestDetection()?.calibration).toBeDefined();
    if (action === 'edit') fireEvent.change(screen.getByLabelText('Camera height (m)'), { target: { value: '1.8' } });
    if (action === 'clear') fireEvent.click(cameraButton('Clear calibration'));
    if (action === 'resize') {
        jest.spyOn(HTMLVideoElement.prototype, 'videoWidth', 'get').mockReturnValue(1920);
        await act(async () => { jest.advanceTimersByTime(200); });
    }
    expect(ref.current!.getLatestDetection()?.calibration).toBeUndefined();
    unmount();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    expect(ref.current!.getLatestDetection()?.calibration).toBeUndefined();
    expect(cameraButton('Clear calibration')).toBeDisabled();
    expect(screen.getByLabelText('Camera height (m)')).toHaveValue(action === 'edit' ? 1.8 : 1.2);
});

it('uses the segmentation training resolution even when an old segmentation size was saved', async () => {
    window.localStorage.setItem(TRACK_VISION_SETTINGS_KEY, JSON.stringify({ version: 1,
        inputSizes: { segment: 384, depth: 518 }, depthEnabled: false }));
    (TrackVisionModel.loadBackend as jest.Mock).mockResolvedValue({ ...model, inputSize: 512 });
    render(<LiveTrackVision name="vision" />);
    await flush();
    expect(screen.getByText('track-segments · 512 × 512')).toBeInTheDocument();
    expect(screen.queryByRole('combobox', { name: 'Segmentation input resolution' })).not.toBeInTheDocument();
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(1);
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledWith();
    expect(TrackVisionModel.loadBuiltin).not.toHaveBeenCalled();
});

it.each([
    ['Depth', ['252', '392', '518'], '518'],
])('offers three input resolutions for %s with the original size selected', async (label, sizes, defaultSize) => {
    render(<LiveTrackVision name="vision" />);
    await flush();
    const select = screen.getByRole('combobox', { name: `${label} input resolution` });
    expect(select).toHaveValue(defaultSize);
    const options = within(select).getAllByRole('option') as HTMLOptionElement[];
    expect(options.map((option) => option.value)).toEqual(sizes);
    expect(options.map((option) => option.textContent?.split(' · ')[0])).toEqual(['Low', 'Medium', 'High']);
});

it('reloads only depth at its selected resolution while capture continues', async () => {
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    const original = depthModel;
    const unchanged = model;
    const loader = TrackVisionModel.loadBuiltin;
    const inputSize = 252;
    const replacement = { ...original, inputSize, dispose: jest.fn().mockResolvedValue(undefined) };
    const pending = deferred<typeof replacement>();
    (loader as jest.Mock).mockReturnValueOnce(pending.promise);
    fireEvent.change(screen.getByRole('combobox', { name: 'Depth input resolution' }), { target: { value: inputSize } });
    await flush();
    expect(ref.current!.getLatestDetection()).toBeNull();
    expect(original.dispose).toHaveBeenCalledTimes(1);
    expect(unchanged.dispose).not.toHaveBeenCalled();
    expect(loader).toHaveBeenLastCalledWith('depth', inputSize);
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(ref.current!.getLatestDetection()).toBeNull();
    await act(async () => { pending.resolve(replacement); });
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(ref.current!.getLatestDetection()?.detections).toHaveProperty('depth');
    expect(ref.current!.getLatestDetection()?.detections).toHaveProperty('segment');
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(1);
    expect(TrackVisionModel.loadBuiltin).toHaveBeenCalledTimes(2);
    expect(track.stop).not.toHaveBeenCalled();
    expect(getDisplayMedia).toHaveBeenCalledTimes(1);
});

it('discards pending detections and superseded model loads after rapid resolution changes', async () => {
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    const inference = deferred<typeof detection>();
    model.detect.mockReturnValueOnce(inference.promise);
    await act(async () => { jest.advanceTimersByTime(200); });
    const low = { ...depthModel, inputSize: 252, dispose: jest.fn().mockResolvedValue(undefined) };
    const medium = { ...depthModel, inputSize: 392, dispose: jest.fn().mockResolvedValue(undefined) };
    const pending = deferred<typeof depthModel>();
    (TrackVisionModel.loadBuiltin as jest.Mock).mockReturnValueOnce(pending.promise).mockResolvedValueOnce(medium);
    const select = screen.getByRole('combobox', { name: 'Depth input resolution' });
    fireEvent.change(select, { target: { value: 252 } });
    await flush();
    fireEvent.change(select, { target: { value: 392 } });
    await act(async () => { inference.resolve(detection); });
    expect(ref.current!.getLatestDetection()).toBeNull();
    expect(depthModel.detect).toHaveBeenCalledTimes(1);
    await act(async () => { pending.resolve(low); });
    expect(low.dispose).toHaveBeenCalledTimes(1);
    expect(TrackVisionModel.loadBuiltin).toHaveBeenLastCalledWith('depth', 392);
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(ref.current!.getLatestDetection()?.detections.segment).toEqual(detection);
    expect(select).toHaveValue('392');
    expect(model.dispose).not.toHaveBeenCalled();
    expect(track.stop).not.toHaveBeenCalled();
});

it('counts distinct labels with depth in Filtering and refreshes the mask counts with capture', async () => {
    const instances = [
        { ...detection.instances[0], mask: new Uint8Array([1, 0, 1, 0]) },
        { ...detection.instances[0], mask: new Uint8Array([0, 1, 0, 1]) },
    ];
    model.detect.mockResolvedValue({ ...detection, instances });
    depthModel.detect.mockResolvedValue({ task: 'depth', width: 2, height: 2,
        values: new Float32Array([10, 30, 20, 40]), classNames: [], inferenceMs: 1 });
    render(<LiveTrackVision name="vision" />);
    await flush();
    await startCapture();
    selectStep('Filtering');
    const preview = screen.getByLabelText('Captured game frame with vision detections');
    expect(preview).toBeVisible();
    const counts = () => within(screen.getByRole('tabpanel', { name: 'Filtering' }))
        .getAllByRole('definition').map((element) => element.textContent);
    expect(counts()).toEqual(['2', '2', '1']);
    model.detect.mockResolvedValue({ ...detection, instances: [instances[1]] });
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(counts()).toEqual(['1', '1', '1']);
    fireEvent.click(screen.getByRole('button', { name: 'Stop capture' }));
    expect(preview).not.toBeVisible();
    expect(counts()).toEqual(['—', '—', '—']);
});

it('walks the visual pipeline without restarting capture, reloading models or changing published detections', async () => {
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    expect(screen.getAllByRole('tab').map((tab) => tab.textContent?.slice(2))).toEqual([
        'Capture', 'Camera position', 'Segmentation', 'Filtering', 'Depth map', 'Reconstructed scene',
        "Bird's-eye view",
    ]);
    expect(screen.getByRole('tabpanel', { name: 'Capture' })).toBeVisible();
    expect(within(screen.getByRole('tabpanel')).queryByRole('button', { name: 'Apply camera calibration' })).not.toBeInTheDocument();
    await startCapture();
    const canvas = screen.getByLabelText('Captured game frame with vision detections');
    const result = ref.current!.getLatestDetection();
    (drawVisionOverlay as jest.Mock).mockClear();
    selectStep('Segmentation');
    expect(drawVisionOverlay).toHaveBeenLastCalledWith((canvas as HTMLCanvasElement).getContext('2d'), result, '');
    expect(screen.getByLabelText('Segmentation label legend')).toHaveTextContent('track');
    selectStep('Filtering');
    expect(screen.getByLabelText('Applied filters')).toHaveTextContent('Car interior retained');
    selectStep('Depth map');
    expect(screen.getByLabelText('Depth map color scale')).toBeVisible();
    expect(screen.queryByRole('table')).not.toBeInTheDocument();
    selectStep('Reconstructed scene');
    expect(screen.getByLabelText('2D reconstructed scene')).toBeVisible();
    expect(canvas).not.toBeVisible();
    expect(screen.queryByRole('button', { name: 'Reset view' })).not.toBeInTheDocument();
    expect(screen.queryByRole('tab', { name: '3D overview' })).not.toBeInTheDocument();
    expect(screen.queryByRole('tab', { name: 'Camera view' })).not.toBeInTheDocument();
    expect(screen.queryByRole('region', { name: 'Screen analysis', hidden: true })).not.toBeInTheDocument();
    expect(result).not.toHaveProperty('analysis');
    selectStep("Bird's-eye view");
    expect(screen.getByRole('tabpanel', { name: "Bird's-eye view" })).toBeVisible();
    expect(screen.getByText('STEP 07 / 07')).toBeVisible();
    expect(screen.getByLabelText("Bird's-eye view status")).toHaveTextContent('Set and apply the camera position');
    expect(screen.getByLabelText('2D reconstructed scene')).not.toBeVisible();
    expect(canvas).not.toBeVisible();
    selectStep('Capture');
    expect(screen.getByLabelText('Captured game frame with vision detections')).toBe(canvas);
    expect(canvas).toBeVisible();
    expect(ref.current!.getLatestDetection()).toBe(result);
    expect(model.detect).toHaveBeenCalledTimes(1);
    expect(depthModel.detect).toHaveBeenCalledTimes(1);
    expect(getDisplayMedia).toHaveBeenCalledTimes(1);
    expect(track.stop).not.toHaveBeenCalled();
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(1);
});

it('inspects full-map depths at the mouse, refreshes stationary hover and clears unavailable readings', async () => {
    model.detect.mockResolvedValue({ ...detection, instances: [] });
    const depth = { task: 'depth', width: 4, height: 4, values: new Float32Array(16).fill(24.5), classNames: [], inferenceMs: 1 };
    depthModel.detect.mockResolvedValue(depth);
    render(<LiveTrackVision name="vision" />);
    await flush();
    selectStep('Depth map');
    expect(screen.getByText('Waiting for depth.')).toBeVisible();
    await startCapture();
    const canvas = screen.getByLabelText('Captured game frame with vision detections') as HTMLCanvasElement;
    jest.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({ left: 10, top: 20, width: 640, height: 480 } as DOMRect);
    fireEvent.mouseMove(canvas, { clientX: 330, clientY: 260 });
    expect(screen.getByLabelText('Depth at mouse')).toHaveTextContent('24.50 m');
    expect(screen.getByLabelText('Depth map color scale')).toHaveTextContent('Near 24.5 m');
    depthModel.detect.mockResolvedValue({ ...depth, values: new Float32Array(16).fill(37.25) });
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(screen.getByLabelText('Depth at mouse')).toHaveTextContent('37.25 m');
    fireEvent.mouseMove(canvas, { clientX: 330, clientY: 25 });
    expect(screen.queryByLabelText('Depth at mouse')).not.toBeInTheDocument();
    fireEvent.mouseMove(canvas, { clientX: 330, clientY: 260 });
    depthModel.detect.mockResolvedValue({ ...depth, values: new Float32Array(16) });
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(screen.getByLabelText('Depth at mouse')).toHaveTextContent('No valid depth');
    fireEvent.mouseLeave(canvas);
    expect(screen.queryByLabelText('Depth at mouse')).not.toBeInTheDocument();
    fireEvent.mouseMove(canvas, { clientX: 330, clientY: 260 });
    selectStep('Capture');
    expect(screen.queryByLabelText('Depth at mouse')).not.toBeInTheDocument();
    selectStep('Depth map');
    expect(screen.queryByLabelText('Depth at mouse')).not.toBeInTheDocument();
    fireEvent.mouseMove(canvas, { clientX: 330, clientY: 260 });
    depthModel.detect.mockRejectedValueOnce(new Error('GPU device lost'));
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(screen.queryByLabelText('Depth at mouse')).not.toBeInTheDocument();
    expect(screen.getByText('Waiting for depth.')).toBeVisible();
    fireEvent.click(screen.getByRole('button', { name: 'Stop capture' }));
    expect(canvas).not.toBeVisible();
});

it('shows relative depth in the depth-map hover and legend without meter units', async () => {
    depthModel.detect.mockResolvedValue({ task: 'depth', scale: 'relative', width: 2, height: 2,
        values: new Float32Array(4).fill(0.02), classNames: [], inferenceMs: 1 });
    render(<LiveTrackVision name="vision" />);
    await flush();
    expect(screen.queryByText(/Depth-Anything-V2-Small|track-features-v2|Ultralytics/)).not.toBeInTheDocument();
    await startCapture();
    selectStep('Depth map');
    const canvas = screen.getByLabelText('Captured game frame with vision detections') as HTMLCanvasElement;
    jest.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({ left: 0, top: 0, width: 640, height: 360 } as DOMRect);
    fireEvent.mouseMove(canvas, { clientX: 320, clientY: 180 });
    expect(screen.getByLabelText('Depth at mouse')).toHaveTextContent('0.0200 rel');
    expect(screen.getByLabelText('Depth map color scale')).toHaveTextContent('Near 0.0200 rel');
});

it('keeps the captured window background synchronized with completed scene frames', async () => {
    model.detect.mockResolvedValue(vision(0).detections.segment);
    render(<LiveTrackVision name="vision" />);
    await flush();
    selectStep('Reconstructed scene');
    const background = screen.getByLabelText('Captured window scene') as HTMLCanvasElement;
    expect(background).not.toBeVisible();
    await startCapture();
    expect(background).toBeVisible();
    const context = background.getContext('2d')!;
    const draw = context.drawImage as jest.Mock;
    const preview = screen.getByLabelText('Captured game frame with vision detections') as HTMLCanvasElement;
    const source = (preview.getContext('2d')!.drawImage as jest.Mock).mock.calls[0][0];
    expect(draw).toHaveBeenLastCalledWith(source, 0, 0);
    expect(background).toHaveAttribute('width', '1280');
    expect(background).toHaveAttribute('height', '720');
    const boundaries = screen.getByLabelText('2D reconstructed scene');
    expect(boundaries).toHaveAttribute('viewBox', '0 0 1280 720');
    expect(within(boundaries).getAllByLabelText(/^Track ribbon \d+$/).length).toBeGreaterThan(0);
    const displayed = boundaries.innerHTML;
    expect(within(screen.getByLabelText('Reconstructed cars')).getAllByLabelText(/^Car · \d+% confidence$/)).toHaveLength(1);
    const drawsBefore = draw.mock.calls.length;

    const pending = deferred<typeof detection>();
    model.detect.mockReturnValueOnce(pending.promise);
    await act(async () => { jest.advanceTimersByTime(VISION_MAX_AGE_MS + 1); });
    expect(screen.getByLabelText('Reconstructed scene status')).toHaveTextContent('Showing last frame (stale)');
    expect(background).toBeVisible();
    expect(draw).toHaveBeenCalledTimes(drawsBefore);
    expect(boundaries.innerHTML).toBe(displayed);
    await act(async () => { pending.resolve({ ...detection, instances: [] }); });
    expect(draw).toHaveBeenCalledTimes(drawsBefore + 1);
    for (const label of ['Track ribbons', 'Left track boundary', 'Right track boundary', 'Track middle line']) {
        expect(within(boundaries).getByLabelText(label)).toBeEmptyDOMElement();
    }
    expect(screen.queryByLabelText('Reconstructed cars')).not.toBeInTheDocument();

    jest.spyOn(HTMLVideoElement.prototype, 'videoWidth', 'get').mockReturnValue(1920);
    jest.spyOn(HTMLVideoElement.prototype, 'videoHeight', 'get').mockReturnValue(1080);
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(background).toHaveAttribute('width', '1920');
    expect(background).toHaveAttribute('height', '1080');
    expect(boundaries).toHaveAttribute('viewBox', '0 0 1920 1080');
    expect(draw).toHaveBeenCalledTimes(drawsBefore + 2);

    fireEvent.click(screen.getByRole('button', { name: 'Stop capture' }));
    expect(background).not.toBeVisible();
    expect(context.clearRect).toHaveBeenLastCalledWith(0, 0, background.width, background.height);
    expect(within(boundaries).queryByLabelText('Left track boundary')).not.toBeInTheDocument();
    expect(within(boundaries).queryByLabelText('Right track boundary')).not.toBeInTheDocument();
    expect(within(boundaries).queryByLabelText('Track middle line')).not.toBeInTheDocument();
});

it('supports keyboard navigation and names the active pipeline panel', async () => {
    render(<LiveTrackVision name="vision" />);
    await flush();
    const captureTab = screen.getByRole('tab', { name: 'Capture' });
    captureTab.focus();
    fireEvent.keyDown(captureTab, { key: 'ArrowRight' });
    expect(screen.getByRole('tab', { name: 'Camera position' })).toHaveFocus();
    expect(screen.getByRole('tabpanel', { name: 'Camera position' })).toBeVisible();
    fireEvent.keyDown(screen.getByRole('tab', { name: 'Camera position' }), { key: 'End' });
    expect(screen.getByRole('tab', { name: "Bird's-eye view" })).toHaveFocus();
    fireEvent.keyDown(screen.getByRole('tab', { name: "Bird's-eye view" }), { key: 'ArrowRight' });
    expect(captureTab).toHaveFocus();
    expect(captureTab).toHaveAttribute('aria-selected', 'true');
});

it.each(['left', 'right'] as const)('publishes the displayed BEV for Live Phrases on a %s bend with relative depth', async (corner) => {
    const fixture = vision(0, { width: 1280, height: 720, corner });
    model.detect.mockResolvedValue(fixture.detections.segment);
    depthModel.detect.mockResolvedValue({ ...fixture.detections.depth, scale: 'relative' });
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    expect(ref.current!.getLatestDetection()!.birdsEyeScene).toBeNull();
    selectStep('Camera position');
    // Keep this bend fixture above the 10 m visible-road span required for corner fitting after scale correction.
    fireEvent.change(screen.getByLabelText('Camera height (m)'), { target: { value: '4.8' } });
    fireEvent.click(cameraButton('Apply camera calibration'));
    const detection = ref.current!.getLatestDetection()!;
    expect(detection.geometry).toBeNull();
    expect(detection).not.toHaveProperty('analysis');
    expect(detection.birdsEyeScene!.cars).toHaveLength(1);
    selectStep("Bird's-eye view");
    expect(screen.getByLabelText('Top-down traffic')).toHaveTextContent('Car 1');

    const engine = new PhraseEngine();
    engine.receiveMap(circuitMap(), Date.now());
    engine.receiveVision(detection, Date.now());
    const snapshot = engine.evaluate(Date.now());
    expect(snapshot.visionReady).toBe(true);
    const conditions = snapshot.closures.find(({ id }) => id === 'pressure-feint')!.conditions;
    for (const input of ['carAhead', 'playerPosition', 'opponentPosition']) {
        expect(conditions.find((condition) => 'input' in condition && condition.input === input)).toMatchObject({ conditionFit: true, inputMissing: false });
    }
    expect(conditions.find((condition) => 'input' in condition && condition.input === 'insideLine')).toMatchObject({ conditionFit: false, inputMissing: false });
    fireEvent.click(cameraButton('Clear calibration'));
    expect(ref.current!.getLatestDetection()!.birdsEyeScene).toBeNull();
});

it('projects the previous scene and its cars with relative depth, updates live, and clears with calibration or capture', async () => {
    const fixture = vision(0, { width: 1280, height: 720, corner: 'straight', player: 'middle' });
    model.detect.mockResolvedValue(fixture.detections.segment);
    depthModel.detect.mockResolvedValue({ ...fixture.detections.depth, scale: 'relative' });
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    selectStep("Bird's-eye view");
    expect(screen.getByLabelText("Bird's-eye view status")).toHaveTextContent('Waiting for scene');
    await startCapture();
    expect(screen.queryByLabelText('Your car at the origin')).not.toBeInTheDocument();
    fireEvent.click(cameraButton('Apply camera calibration'));
    const detection = ref.current!.getLatestDetection()!;
    selectStep("Bird's-eye view");
    expect(screen.getByRole('img', { name: 'Top-down track boundaries and cars' })).toBeVisible();
    expect(screen.getByLabelText('Your car at the origin')).toBeVisible();
    expect(screen.getByLabelText('Top-down left boundary')).toBeVisible();
    expect(detection.reconstructedScene!.leftBoundary.length).toBeGreaterThan(0);
    expect(detection.birdsEyeScene!.leftBoundary.length).toBeGreaterThan(0);
    expect(within(screen.getByLabelText('Top-down traffic')).getAllByLabelText(/^Car \d+$/)).toHaveLength(detection.birdsEyeScene!.cars.length);
    expect(screen.getByLabelText('Top-down traffic')).toHaveTextContent('Car 1');
    expect(detection.birdsEyeScene!.cars[0].position.y).toBeCloseTo(1.8, 2);
    expect(screen.getByLabelText('Top-down traffic')).toHaveTextContent('estimated 1.8 m ahead');
    expect(ref.current!.getLatestDetection()).toBe(detection);
    expect(detection.reconstruction).toBeNull();
    expect(detection.geometry).toBeNull();
    expect(screen.getByText(/Flat-road estimate/)).toBeVisible();

    const segment = fixture.detections.segment!;
    if (segment.task !== 'segment') throw new Error('Expected segmentation');
    model.detect.mockResolvedValue({ ...segment, instances: [segment.instances[0]] });
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(within(screen.getByLabelText('Top-down traffic')).queryAllByLabelText(/^Car \d+$/)).toHaveLength(0);
    expect(screen.getByLabelText('Your car at the origin')).toBeVisible();
    model.detect.mockReturnValue(deferred<typeof segment>().promise);
    await act(async () => { jest.advanceTimersByTime(VISION_MAX_AGE_MS); });
    expect(screen.getByLabelText("Bird's-eye view status")).toHaveTextContent('Showing last frame (stale)');
    fireEvent.click(cameraButton('Clear calibration'));
    selectStep("Bird's-eye view");
    expect(screen.queryByRole('img', { name: 'Top-down track boundaries and cars' })).not.toBeInTheDocument();
    expect(screen.getByLabelText("Bird's-eye view status")).toHaveTextContent('Set and apply the camera position');
    fireEvent.click(cameraButton('Apply camera calibration'));
    selectStep("Bird's-eye view");
    expect(screen.getByLabelText('Your car at the origin')).toBeVisible();
    fireEvent.click(screen.getByRole('button', { name: 'Stop capture' }));
    expect(screen.queryByLabelText('Your car at the origin')).not.toBeInTheDocument();
    expect(screen.getByLabelText("Bird's-eye view status")).toHaveTextContent('Waiting for scene');
});

it.each(['acc', 'iracing'] as const)('remembers the road beside the driver using %s capture-time motion and clears it on a telemetry reset', async (game) => {
    const fixture = vision(0, { width: 1280, height: 720, corner: 'straight', player: 'middle', cars: [],
        road: (x, y) => Math.abs(x) <= 5 && y >= 8 && y <= 40 });
    model.detect.mockResolvedValue(fixture.detections.segment);
    depthModel.detect.mockResolvedValue({ ...fixture.detections.depth, scale: 'relative' });
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    let sequence = 0;
    const telemetry = (heading = 0) => act(() => {
        sequence++;
        liveTelemetryStore.publishFrame({ type: 'frame', game, sequence, committedSequence: sequence,
            committedCount: sequence, sample: { Graphics_status: 2, Physics_speed_kmh: 72, Physics_gear: 3, Physics_heading: heading,
                Physics_local_velocity_x: 0, Physics_local_velocity_y: game === 'acc' ? 20 : -3,
                Physics_local_velocity_z: game === 'acc' ? -3 : 20 } });
    });
    telemetry();
    await startCapture();
    fireEvent.click(cameraButton('Apply camera calibration'));
    expect(ref.current!.getLatestDetection()!.birdsEyeScene!.leftBoundary.flat().every((point) => point.observedAt === undefined)).toBe(true);
    for (let i = 0; i < 3; i++) {
        telemetry();
        await act(async () => { jest.advanceTimersByTime(200); });
    }
    const result = ref.current!.getLatestDetection()!;
    expect(result.motion?.forwardMps).toBe(20);
    expect(result.birdsEyeScene!.leftBoundary.flat().some((point) => point.observedAt !== undefined && point.y <= 0)).toBe(true);
    selectStep("Bird's-eye view");
    expect(screen.getByLabelText("Bird's-eye view status")).toHaveTextContent('Nearby track estimated from recent frames');
    expect(within(screen.getByLabelText('Top-down left boundary')).getAllByText('Estimated from a previous frame').length).toBeGreaterThan(0);

    const pending = deferred<typeof fixture.detections.segment>();
    model.detect.mockReturnValueOnce(pending.promise);
    telemetry();
    await act(async () => { jest.advanceTimersByTime(200); });
    telemetry(0.6);
    await act(async () => { pending.resolve(fixture.detections.segment); });
    expect(ref.current!.getLatestDetection()!.motion?.headingRad).toBe(0);
    expect(ref.current!.getLatestDetection()!.birdsEyeScene!.leftBoundary.flat().some((point) => point.observedAt !== undefined)).toBe(true);

    // A pending frame from the previous stream must not restore its motion/history after reset.
    const resetPending = deferred<typeof fixture.detections.segment>();
    model.detect.mockReturnValueOnce(resetPending.promise);
    await act(async () => { jest.advanceTimersByTime(200); });
    act(() => { liveTelemetryStore.beginStream(); });
    expect(ref.current!.getLatestDetection()!.birdsEyeScene!.leftBoundary.flat().every((point) => point.observedAt === undefined)).toBe(true);
    await act(async () => { resetPending.resolve(fixture.detections.segment); });
    expect(ref.current!.getLatestDetection()!.motion).toBeUndefined();
    expect(ref.current!.getLatestDetection()!.birdsEyeScene!.leftBoundary.flat().every((point) => point.observedAt === undefined)).toBe(true);
});

it('reconstructs the full capture without boundary start controls', async () => {
    const fixture = vision(0, { width: 1280, height: 720 });
    model.detect.mockResolvedValue(fixture.detections.segment);
    depthModel.detect.mockResolvedValue(fixture.detections.depth);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    fireEvent.click(cameraButton('Apply camera calibration'));
    const result = ref.current!.getLatestDetection()!;
    expect(result.reconstruction).toEqual(reconstructTrack({ ...fixture, calibration: result.calibration }));
    expect(result.reconstruction!.leftBoundary.length).toBeGreaterThan(0);
    expect(result).not.toHaveProperty('boundaryDetectionStartV');
    const capture = within(screen.getByRole('dialog', { name: 'Capture preview' }));
    expect(capture.queryByRole('slider', { name: 'Boundary start line' })).not.toBeInTheDocument();
    expect(capture.queryByRole('slider', { name: 'Boundary start' })).not.toBeInTheDocument();
    expect(capture.queryByLabelText('Projected ground grid')).not.toBeInTheDocument();
    selectStep('Reconstructed scene');
    expect(within(screen.getByRole('region', { name: 'Reconstructed scene' })).queryByRole('slider')).not.toBeInTheDocument();
    expect(model.detect).toHaveBeenCalledTimes(1);
});

it('publishes 2D boundaries without constructing display polygons or scene memory', async () => {
    const fixture = vision(0, { width: 1280, height: 720 });
    model.detect.mockResolvedValue(fixture.detections.segment);
    depthModel.detect.mockResolvedValue(fixture.detections.depth);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    const scene = ref.current!.getLatestDetection()!.reconstructedScene;
    expect(scene?.leftBoundary.length).toBeGreaterThan(0);
    expect(scene?.rightBoundary.length).toBeGreaterThan(0);
    fireEvent.click(cameraButton('Apply camera calibration'));
    expect(ref.current!.getLatestDetection()).not.toHaveProperty('sceneMemory');
    expect(ref.current!.getLatestDetection()!.reconstruction).not.toHaveProperty('masks');
    expect(ref.current!.getLatestDetection()!.reconstruction).not.toHaveProperty('pointCloud');
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(ref.current!.getLatestDetection()!.reconstructedScene).toEqual(scene);
    expect(screen.queryByLabelText('Perspective 3D masks')).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('Camera height (m)'), { target: { value: '1.8' } });
    expect(ref.current!.getLatestDetection()!.reconstructedScene).toEqual(scene);
    fireEvent.click(screen.getByRole('button', { name: 'Stop capture' }));
    expect(ref.current!.getLatestDetection()).toBeNull();
    expect(screen.queryByLabelText('Rolling scene memory')).not.toBeInTheDocument();
// Exercises several captured frames and calibrated coaching geometry in Jest's VM.
}, 15000);

it.each(['restore', 'escape'])('keeps capture and calibration running while expanding and returning with %s', async (action) => {
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    fireEvent.click(cameraButton('Enable on capture'));
    fireEvent.click(cameraButton('Apply camera calibration'));
    const calibration = ref.current!.getLatestDetection()!.calibration;
    const preview = screen.getByLabelText('Capture preview');
    const canvas = screen.getByLabelText('Captured game frame with vision detections');
    const video = (HTMLMediaElement.prototype.play as jest.Mock).mock.instances[0] as HTMLVideoElement;
    const showModal = jest.fn(() => preview.setAttribute('open', ''));
    const show = jest.fn(() => preview.setAttribute('open', ''));
    const close = jest.fn(() => preview.removeAttribute('open'));
    // jsdom does not implement the native dialog API.
    Object.assign(preview, { showModal, show, close });

    fireEvent.click(screen.getByRole('button', { name: 'Expand capture' }));
    expect(showModal).toHaveBeenCalledTimes(1);
    expect(screen.getByRole('button', { name: 'Restore capture' })).toHaveAttribute('aria-expanded', 'true');
    expect(within(preview).queryByRole('button', { name: 'Stop capture' })).not.toBeInTheDocument();
    const callsBeforeFrame = model.detect.mock.calls.length;
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(model.detect.mock.calls.length).toBeGreaterThan(callsBeforeFrame);
    expect(ref.current!.getLatestDetection()!.calibration).toEqual(calibration);
    expect(within(preview).getByLabelText('Projected ground grid')).toBeVisible();
    expect(within(preview).queryByRole('slider', { name: 'Boundary start line' })).not.toBeInTheDocument();

    if (action === 'restore') fireEvent.click(screen.getByRole('button', { name: 'Restore capture' }));
    else fireEvent(preview, new Event('cancel', { cancelable: true }));
    expect(show).toHaveBeenCalledTimes(1);
    expect(screen.getByRole('button', { name: 'Expand capture' })).toHaveAttribute('aria-expanded', 'false');
    expect(screen.getByLabelText('Captured game frame with vision detections')).toBe(canvas);
    expect(preview).toContainElement(video);
    expect(video.srcObject).toBe(stream);
    expect(getDisplayMedia).toHaveBeenCalledTimes(1);
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(1);
    expect(track.stop).not.toHaveBeenCalled();
    expect(model.dispose).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole('button', { name: 'Stop capture' }));
    expect(track.stop).toHaveBeenCalledTimes(1);
    expect(ref.current!.getLatestDetection()).toBeNull();
    expect(within(preview).getByRole('button', { name: 'Expand capture' })).toBeEnabled();
});

it('shows a 2D scene independent of the optional capture reference grid', async () => {
    model.detect.mockResolvedValue(vision(0).detections.segment);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    selectStep('Camera position');
    expect(screen.getByRole('group', { name: 'Camera position' })).toBeInTheDocument();
    expect(cameraButton('Enable on capture')).toBeDisabled();
    await startCapture();
    const capture = within(screen.getByLabelText('Capture preview'));
    fireEvent.click(cameraButton('Enable on capture'));
    expect(capture.getByLabelText('Projected ground grid')).toBeInTheDocument();
    expect(screen.getByLabelText('2D reconstructed scene')).toBeInTheDocument();
    expect(screen.queryByLabelText('Capture camera')).not.toBeInTheDocument();
    expect(screen.queryByLabelText('Camera field of view')).not.toBeInTheDocument();
    expect(screen.getByLabelText('Left track boundary')).not.toBeEmptyDOMElement();
    const scene = ref.current!.getLatestDetection()!.reconstructedScene!;
    expect(scene.centerline.length).toBeGreaterThan(0);
    scene.centerline.forEach((line) => expect(screen.getByLabelText('Track middle line')).toContainHTML(
        `<polyline vector-effect="non-scaling-stroke" points="${line.map(({ x, y }) => `${x.toFixed(2)},${y.toFixed(2)}`).join(' ')}"></polyline>`));
    expect(ref.current!.getLatestDetection()?.reconstruction).toBeNull();
    fireEvent.click(cameraButton('Apply camera calibration'));
    const applied = ref.current!.getLatestDetection();
    expect(applied?.reconstruction?.cars).toHaveLength(1);
    expect(applied?.geometry).not.toBeNull();
    selectStep('Reconstructed scene');
    expect(screen.getByLabelText('2D reconstructed scene')).toBeVisible();
    expect(screen.queryByRole('button', { name: 'Reset view' })).not.toBeInTheDocument();
    expect(ref.current!.getLatestDetection()).toBe(applied);
    fireEvent.click(cameraButton('Disable on capture'));
    expect(capture.queryByLabelText('Projected ground grid')).not.toBeInTheDocument();
    expect(ref.current!.getLatestDetection()).toBe(applied);
    expect(model.detect).toHaveBeenCalledTimes(1);
    expect(track.stop).not.toHaveBeenCalled();
});

it('publishes metric geometry only after camera calibration is applied', async () => {
    model.detect.mockResolvedValue(vision(0, { classNames: MODEL_LABELS }).detections.segment);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    expect(ref.current!.getLatestDetection()!.geometry).toBeNull();
    expect(screen.getByLabelText('Reconstructed scene status')).toHaveTextContent('Track ribbons fitted to detected edges · 50 point pairs per section');
    const capturedAt = ref.current!.getLatestDetection()!.capturedAt;
    const listener = jest.fn();
    ref.current!.subscribeDetection(listener);
    fireEvent.click(cameraButton('Apply camera calibration'));
    expect(ref.current!.getLatestDetection()).toMatchObject({ capturedAt });
    expect(ref.current!.getLatestDetection()).not.toHaveProperty('analysis');
    expect(ref.current!.getLatestDetection()!.geometry!.trackWidthM).toBeCloseTo(10, 0);
    expect(listener).toHaveBeenCalled();
    expect(screen.queryByLabelText('Visible corner')).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('Camera right of car center (m)'), { target: { value: '-2.5' } });
    expect(ref.current!.getLatestDetection()!.geometry).toBeNull();
    fireEvent.click(cameraButton('Apply camera calibration'));
    expect(ref.current!.getLatestDetection()!.capturedAt).toBe(capturedAt);
    expect(ref.current!.getLatestDetection()!.geometry!.trackWidthM).toBeCloseTo(10, 0);
    fireEvent.click(screen.getByRole('button', { name: 'Stop capture' }));
    expect(ref.current!.getLatestDetection()).toBeNull();
    expect(screen.queryByLabelText('Perspective 3D masks')).not.toBeInTheDocument();
});

it('keeps the reconstructed scene visible and marks it stale during pending inference', async () => {
    model.detect.mockResolvedValue(vision(0).detections.segment);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    fireEvent.click(cameraButton('Enable on capture'));
    fireEvent.click(cameraButton('Apply camera calibration'));
    selectStep('Reconstructed scene');
    const edges = screen.getByLabelText('Left track boundary');
    expect(edges).not.toBeEmptyDOMElement();
    const displayed = edges.innerHTML;
    const displayedCars = screen.getByLabelText('Reconstructed cars').innerHTML;
    const capturedAt = ref.current!.getLatestDetection()!.capturedAt;
    const pending = deferred<typeof detection>();
    model.detect.mockReturnValueOnce(pending.promise);
    await act(async () => { jest.advanceTimersByTime(VISION_MAX_AGE_MS + 1); });
    expect(screen.getByLabelText('Reconstructed scene status')).toHaveTextContent('Showing last frame (stale)');
    expect(screen.getByLabelText('Reconstructed cars').innerHTML).toBe(displayedCars);
    expect(edges.innerHTML).toBe(displayed);
    fireEvent.click(cameraButton('Apply camera calibration'));
    expect(ref.current!.getLatestDetection()!.capturedAt).toBe(capturedAt);
    fireEvent.click(screen.getByRole('button', { name: 'Stop capture' }));
    await act(async () => { pending.resolve(detection); });
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(ref.current!.getLatestDetection()).toBeNull();
    expect(screen.queryByLabelText('Left track boundary')).not.toBeInTheDocument();
    expect(screen.queryByLabelText('Reconstructed cars')).not.toBeInTheDocument();
});

it('shows all cars and car packs independently of track visibility, calibration and the display label', async () => {
    const frame = vision(0, { width: 1280, height: 720, classNames: MODEL_LABELS, road: () => false,
        cars: [[-0.04, 0.7, 0.12, 0.95], [0.3, 0.4, 0.5, 0.6], [0.6, 0.3, 0.95, 0.55]] });
    const segment = frame.detections.segment!;
    if (segment.task !== 'segment') throw new Error('segment');
    segment.instances[3].classId = MODEL_LABELS.indexOf('car pack');
    segment.instances[3].confidence = 0.85;
    segment.instances.push({ ...segment.instances[1], confidence: 0.6 });
    model.classNames = MODEL_LABELS;
    model.detect.mockResolvedValue(segment);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    selectStep('Segmentation');
    fireEvent.change(screen.getByLabelText('Display label'), { target: { value: 'track' } });
    selectStep('Reconstructed scene');
    const cars = screen.getByLabelText('Reconstructed cars');
    expect(cars).toBeVisible();
    const individualCars = within(cars).getAllByLabelText('Car · 90% confidence');
    expect(individualCars).toHaveLength(2);
    expect(within(cars).getAllByLabelText(/^Car(?: pack)? · \d+% confidence$/)).toHaveLength(3);
    expect(within(cars).getByLabelText('Car pack · 85% confidence').innerHTML).toContain('stroke-dasharray="6 4"');
    const [left, top, right] = ref.current!.getLatestDetection()!.reconstructedScene!.cars[0].box;
    expect(left).toBe(0);
    expect(top).toBeCloseTo(504);
    expect(right - left).toBeCloseTo(153.6);
    expect(individualCars[0].innerHTML).toContain(`<rect x="${left}" y="${top}" width="${right - left}"`);
    expect(screen.getByLabelText('Reconstructed scene status')).toHaveTextContent('Detected cars and car packs in 2D');
    expect(ref.current!.getLatestDetection()?.reconstruction).toBeNull();
    expect(ref.current!.getLatestDetection()?.reconstructedScene?.cars).toHaveLength(3);
    expect(depthModel.detect).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole('button', { name: 'Stop capture' }));
    expect(screen.queryByLabelText('Reconstructed cars')).not.toBeInTheDocument();
});

it('validates camera settings and previews height and angle changes without rerunning inference', async () => {
    const fixture = vision(0, { width: 1280, height: 720 });
    model.detect.mockResolvedValue(fixture.detections.segment);
    depthModel.detect.mockResolvedValue(fixture.detections.depth);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    expect(cameraButton('Apply camera calibration')).toBeDisabled();
    await startCapture();
    fireEvent.click(cameraButton('Enable on capture'));
    const capturedAt = ref.current!.getLatestDetection()!.capturedAt;
    const originalGrid = screen.getByLabelText('Projected ground grid').innerHTML;
    const localView = screen.getByLabelText('2D reconstructed scene');
    const originalScene = localView.innerHTML;
    expect(within(localView).getByLabelText('Left track boundary')).not.toBeEmptyDOMElement();
    expect(localView).toHaveAttribute('viewBox', '0 0 1280 720');
    selectStep('Camera position');
    fireEvent.change(screen.getByLabelText('Camera height (m)'), { target: { value: '1.8' } });
    // Camera settings affect coaching geometry, while the 2D scene stays in image space.
    expect(localView.innerHTML).toBe(originalScene);
    selectStep('Camera position');
    fireEvent.change(screen.getByLabelText('Pitch down (°)'), { target: { value: '8' } });
    expect(screen.getByLabelText('Projected ground grid').innerHTML).not.toBe(originalGrid);
    expect(localView.innerHTML).toBe(originalScene);
    expect(model.detect).toHaveBeenCalledTimes(1);
    fireEvent.click(cameraButton('Apply camera calibration'));
    expect(ref.current!.getLatestDetection()).toMatchObject({ capturedAt, calibration: { heightM: 1.8, pitchDeg: 8 } });
    expect(localView.innerHTML).toBe(originalScene);
    fireEvent.change(screen.getByLabelText('Camera height (m)'), { target: { value: '' } });
    expect(ref.current!.getLatestDetection()?.calibration).toBeUndefined();
    expect(cameraButton('Apply camera calibration')).toBeDisabled();
    expect(screen.queryByLabelText('Projected ground grid')).not.toBeInTheDocument();
    expect(screen.queryByLabelText('Perspective 3D masks')).not.toBeInTheDocument();
    fireEvent.click(cameraButton('Disable on capture'));
    expect(cameraButton('Enable on capture')).toBeDisabled();
    fireEvent.change(screen.getByLabelText('Camera height (m)'), { target: { value: '0' } });
    expect(cameraButton('Apply camera calibration')).toBeDisabled();
    fireEvent.change(screen.getByLabelText('Camera height (m)'), { target: { value: '1.8' } });
    fireEvent.click(cameraButton('Apply camera calibration'));
    fireEvent.click(cameraButton('Clear calibration'));
    expect(ref.current!.getLatestDetection()?.calibration).toBeUndefined();
});

it('uses the newest calibration after pending inference, clears it on resize and retains it on restart', async () => {
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    const pending = deferred<typeof detection>();
    model.detect.mockReturnValueOnce(pending.promise);
    await act(async () => { jest.advanceTimersByTime(200); });
    fireEvent.change(screen.getByLabelText('Camera height (m)'), { target: { value: '1.8' } });
    fireEvent.click(cameraButton('Apply camera calibration'));
    await act(async () => { pending.resolve(detection); });
    expect(ref.current!.getLatestDetection()?.calibration?.heightM).toBe(1.8);
    jest.spyOn(HTMLVideoElement.prototype, 'videoWidth', 'get').mockReturnValue(1920);
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(ref.current!.getLatestDetection()?.calibration).toBeUndefined();
    fireEvent.click(cameraButton('Apply camera calibration'));
    expect(ref.current!.getLatestDetection()?.calibration?.imageWidth).toBe(1920);
    fireEvent.click(screen.getByRole('button', { name: 'Stop capture' }));
    await startCapture();
    expect(ref.current!.getLatestDetection()?.calibration).toMatchObject({ heightM: 1.8, imageWidth: 1920 });
});

it('keeps calibration available during detector retry without reviving cleared results', async () => {
    const pending = deferred<typeof model>();
    (TrackVisionModel.loadBackend as jest.Mock).mockRejectedValueOnce(new Error('Backend unavailable')).mockReturnValueOnce(pending.promise);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    fireEvent.click(screen.getByRole('button', { name: 'Retry Segmentation' }));
    await flush();
    fireEvent.change(screen.getByLabelText('Camera height (m)'), { target: { value: '1.8' } });
    fireEvent.click(cameraButton('Apply camera calibration'));
    expect(cameraButton('Clear calibration')).toBeEnabled();
    expect(ref.current!.getLatestDetection()).toBeNull();
    await act(async () => { pending.resolve(model); });
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(ref.current!.getLatestDetection()?.calibration?.heightM).toBe(1.8);
});

it('captures silently, publishes detections, clears empty frames, and stops on unmount', async () => {
    const ref = React.createRef<TrackVisionHandle>();
    const { unmount } = render(<LiveTrackVision ref={ref} name="visualization:track-vision" />);
    await flush();
    const listener = jest.fn();
    ref.current!.subscribeDetection(listener);
    await startCapture();
    expect(getDisplayMedia).toHaveBeenCalledWith(expect.objectContaining({ audio: false }));
    expect(ref.current!.getLatestDetection()?.detections.segment).toEqual(detection);
    expect(screen.getByRole('status')).toHaveTextContent('Segmentation · 50 ms');
    expect(listener).toHaveBeenCalled();
    model.detect.mockResolvedValue({ ...detection, instances: [] });
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(ref.current!.getLatestDetection()?.detections.segment).toMatchObject({ instances: [] });
    const handle = ref.current!;
    unmount();
    expect(track.stop).toHaveBeenCalledTimes(1);
    expect(model.dispose).toHaveBeenCalledTimes(1);
    expect(handle.getLatestDetection()).toBeNull();
});

it('stops a stream that arrives after the panel is removed', async () => {
    const pending = deferred<MediaStream>();
    getDisplayMedia.mockReturnValue(pending.promise);
    const { unmount } = render(<LiveTrackVision name="vision" />);
    await flush();
    await startCapture();
    unmount();
    await act(async () => { pending.resolve(stream); });
    expect(track.stop).toHaveBeenCalledTimes(1);
});

it('discards inference finishing after Stop and never queues overlapping frames', async () => {
    const pending = deferred<typeof detection>();
    model.detect.mockReturnValue(pending.promise);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    await act(async () => { jest.advanceTimersByTime(2000); });
    expect(model.detect).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole('button', { name: 'Stop capture' }));
    await act(async () => { pending.resolve(detection); });
    expect(ref.current!.getLatestDetection()).toBeNull();
    expect(screen.getByRole('status')).toHaveTextContent('Screen capture stopped');
});

it('cleans up when sharing ends and reports permission denials', async () => {
    render(<LiveTrackVision name="vision" />);
    await flush();
    await startCapture();
    act(() => { track.onended!(); });
    expect(track.stop).toHaveBeenCalled();
    getDisplayMedia.mockRejectedValue(new DOMException('Denied', 'NotAllowedError'));
    await startCapture();
    expect(screen.getByRole('alert')).toHaveTextContent('cancelled or denied');
});

it('requires an explicit desktop source and grants it before requesting capture', async () => {
    render(<LiveTrackVision name="vision" />);
    expect(screen.getByRole('button', { name: 'Share game screen' })).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Refresh sources' }));
    await flush();
    fireEvent.change(screen.getByRole('combobox', { name: 'Game window or screen' }), { target: { value: 'window:42' } });
    fireEvent.click(screen.getByRole('button', { name: 'Share game screen' }));
    await flush();
    expect(window.screenCapture!.selectSource).toHaveBeenCalledWith('window:42');
    expect(getDisplayMedia).toHaveBeenCalledTimes(1);
});

it('releases a model whose loading finishes after unmount', async () => {
    const pending = deferred<any>();
    (TrackVisionModel.loadBackend as jest.Mock).mockReturnValue(pending.promise);
    const { unmount } = render(<LiveTrackVision name="vision" />);
    await flush();
    unmount();
    await act(async () => { pending.resolve(model); });
    expect(model.dispose).toHaveBeenCalledTimes(1);
});

it('shows model errors and keeps the screen preview available without weights', async () => {
    (TrackVisionModel.loadBackend as jest.Mock).mockRejectedValue(new Error('Backend model unavailable.'));
    render(<LiveTrackVision name="vision" />);
    await flush();
    expect(screen.getByRole('alert')).toHaveTextContent('Backend model unavailable');
    await startCapture();
    expect(screen.getByLabelText('Captured game frame with vision detections')).toBeVisible();
    expect(screen.getByRole('status')).toHaveTextContent('Waiting for segmentation and depth');
    expect(depthModel.detect).not.toHaveBeenCalled();
    expect(model.detect).not.toHaveBeenCalled();
    selectStep('Reconstructed scene');
    expect(screen.getByLabelText('Captured window scene')).toBeVisible();
    expect(screen.queryByLabelText('Left track boundary')).not.toBeInTheDocument();
    expect(screen.queryByLabelText('Right track boundary')).not.toBeInTheDocument();
    expect(screen.queryByLabelText('Track middle line')).not.toBeInTheDocument();
});

it('loads the backend model automatically and detects without a file upload', async () => {
    const ref = React.createRef<TrackVisionHandle>();
    const { unmount } = render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(1);
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledWith();
    expect(TrackPositionModel.load).toHaveBeenCalledTimes(1);
    expect(screen.getByText('track-segments · 768 × 768')).toBeVisible();
    expect(screen.getByText('track-position · 512 × 512')).toBeVisible();
    expect(screen.queryByRole('checkbox', { name: 'Allow CPU fallback' })).not.toBeInTheDocument();
    expect(screen.getByLabelText('Segmentation inference device')).toHaveTextContent('GPU acceleration active');
    expect(screen.getByLabelText('Model labels')).toHaveTextContent('track, curb');
    expect(screen.queryByRole('checkbox', { name: 'Enable Depth' })).not.toBeInTheDocument();
    expect(screen.getByRole('checkbox', { name: 'Enable segmentation model' })).toBeChecked();
    expect(screen.queryByText('Model settings')).not.toBeInTheDocument();
    expect(TrackVisionModel.loadBuiltin).toHaveBeenCalledWith('depth', 518);
    expect(screen.queryByRole('checkbox', { name: 'Enable Semantic' })).not.toBeInTheDocument();
    await startCapture();
    expect(model.detect).toHaveBeenCalledTimes(1);
    expect(ref.current!.getLatestDetection()?.detections.segment).toEqual(detection);
    unmount();
    expect(model.dispose).toHaveBeenCalledTimes(1);
});

it('filters the current and future preview frames without changing detection or scene reconstruction', async () => {
    const fixture = vision(0, { classNames: MODEL_LABELS });
    model.classNames = MODEL_LABELS;
    model.detect.mockResolvedValue(fixture.detections.segment);
    depthModel.detect.mockResolvedValue(fixture.detections.depth);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    selectStep('Segmentation');
    const selector = screen.getByRole('combobox', { name: 'Display label' });
    expect(selector).toHaveValue('');
    expect(within(selector).getAllByRole('option').map((option) => option.textContent)).toEqual(['All labels', ...MODEL_LABELS]);
    await startCapture();
    fireEvent.click(cameraButton('Apply camera calibration'));
    const result = ref.current!.getLatestDetection()!;
    expect(result.geometry).not.toBeNull();
    const listener = jest.fn();
    ref.current!.subscribeDetection(listener);
    const preview = screen.getByLabelText('Captured game frame with vision detections') as HTMLCanvasElement;
    const context = preview.getContext('2d')!;
    selectStep('Segmentation');
    const drawsBefore = (context.drawImage as jest.Mock).mock.calls.length;

    fireEvent.change(selector, { target: { value: 'car' } });
    expect(context.drawImage).toHaveBeenCalledTimes(drawsBefore + 1);
    expect(drawVisionOverlay).toHaveBeenLastCalledWith(context, result, 'car');
    expect(ref.current!.getLatestDetection()).toBe(result);
    expect(listener).not.toHaveBeenCalled();
    expect(model.detect).toHaveBeenCalledTimes(1);
    expect(depthModel.detect).toHaveBeenCalledTimes(1);

    await act(async () => { jest.advanceTimersByTime(200); });
    expect(drawVisionOverlay).toHaveBeenLastCalledWith(context, expect.objectContaining({ detections: result.detections }), 'car');
    expect(ref.current!.getLatestDetection()!.reconstructedScene).toEqual(result.reconstructedScene);
    expect(selector).toHaveValue('car');
    fireEvent.change(selector, { target: { value: '' } });
    expect(drawVisionOverlay).toHaveBeenLastCalledWith(context, ref.current!.getLatestDetection(), '');
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(1);
    expect(model.dispose).not.toHaveBeenCalled();
    expect(track.stop).not.toHaveBeenCalled();
});

it('disables label selection without segmentation and resets labels missing from a reloaded model', async () => {
    render(<LiveTrackVision name="vision" />);
    selectStep('Segmentation');
    const selector = screen.getByRole('combobox', { name: 'Display label' });
    expect(selector).toBeDisabled();
    await flush();
    expect(selector).toBeEnabled();
    fireEvent.change(selector, { target: { value: 'curb' } });
    expect(selector).toHaveValue('curb');
    model.detect.mockRejectedValueOnce(new Error('GPU device lost'));
    await startCapture();
    expect(selector).toBeDisabled();
    const classNames = ['track', 'grass'];
    (TrackVisionModel.loadBackend as jest.Mock).mockResolvedValue({ ...model, classNames,
        segmentationLayers: [{ name: 'road-surface', classNames }] });
    fireEvent.click(screen.getByRole('button', { name: 'Retry Segmentation' }));
    await flush();
    expect(selector).toBeEnabled();
    expect(selector).toHaveValue('');
    expect(within(selector).queryByRole('option', { name: 'curb' })).not.toBeInTheDocument();
    expect(within(selector).getByRole('option', { name: 'grass' })).toBeInTheDocument();
});

it('allows retrying a failed backend load', async () => {
    (TrackVisionModel.loadBackend as jest.Mock).mockRejectedValueOnce(new Error('Backend model unavailable.'));
    render(<LiveTrackVision name="vision" />);
    await flush();
    expect(screen.getByRole('alert')).toHaveTextContent('Backend model unavailable');
    fireEvent.click(screen.getByRole('button', { name: 'Retry Segmentation' }));
    await flush();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.getByLabelText('Segmentation inference device')).toHaveTextContent('GPU acceleration active');
});

it('runs depth alongside backend segmentation and releases both models on unmount', async () => {
    const depthResult = { task: 'depth', width: 2, height: 2, values: new Float32Array([1, 2, 3, 4]), inferenceMs: 20, classNames: [] };
    const depth = { ...model, name: 'Depth-Anything-V2-Small', classNames: [], detect: jest.fn().mockResolvedValue(depthResult), dispose: jest.fn().mockResolvedValue(undefined) };
    (TrackVisionModel.loadBuiltin as jest.Mock).mockResolvedValue(depth);
    const ref = React.createRef<TrackVisionHandle>();
    const { unmount } = render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    expect(TrackVisionModel.loadBuiltin).toHaveBeenCalledWith('depth', 518);
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(1);
    expect(screen.getByLabelText('Depth inference device')).toHaveTextContent('GPU acceleration active');
    expect(screen.queryByRole('group', { name: /Depth range/ })).not.toBeInTheDocument();
    expect(screen.queryByRole('slider', { name: 'Close depth' })).not.toBeInTheDocument();
    expect(screen.queryByRole('slider', { name: 'Far depth' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Reset depth range' })).not.toBeInTheDocument();
    await startCapture();
    expect(ref.current!.getLatestDetection()?.detections).toEqual({ segment: detection, depth: depthResult });
    selectStep('Segmentation');
    const preview = screen.getByLabelText('Captured game frame with vision detections') as HTMLCanvasElement;
    expect(drawVisionOverlay).toHaveBeenLastCalledWith(preview.getContext('2d'), expect.objectContaining({
        detections: { segment: detection, depth: depthResult },
    }), '');
    expect(depth.detect.mock.calls[0][0]).toBe(model.detect.mock.calls[0][0]);
    unmount();
    expect(ref.current).toBeNull();
    expect(depth.dispose).toHaveBeenCalledTimes(1);
    expect(model.dispose).toHaveBeenCalledTimes(1);
    expect(track.stop).toHaveBeenCalledTimes(1);
});

it('restores disabled segmentation without loading it and keeps the depth map available', async () => {
    window.localStorage.setItem(TRACK_VISION_SETTINGS_KEY, JSON.stringify({ version: 1, segmentEnabled: false }));
    const depth = gpuDepthFixture();
    depthModel.detect.mockResolvedValue(depth.result);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    expect(screen.getByRole('checkbox', { name: 'Enable segmentation model' })).not.toBeChecked();
    expect(screen.getByRole('checkbox', { name: 'Enable depth model' })).toBeChecked();
    expect(screen.getByRole('combobox', { name: 'Display label' })).toBeDisabled();
    expect(screen.getByText('Disabled')).toBeVisible();
    expect(TrackVisionModel.loadBackend).not.toHaveBeenCalled();
    await startCapture();
    fireEvent.click(cameraButton('Apply camera calibration'));
    const result = ref.current!.getLatestDetection()!;
    expect(result.detections).toEqual({ depth: depth.result });
    expect(result.reconstructedScene).toBeNull();
    expect(result.birdsEyeScene).toBeNull();
    expect(result.geometry).toBeNull();
    expect(screen.getByRole('status')).toHaveTextContent('Depth ·');
    expect(screen.getByRole('status')).not.toHaveTextContent('Segmentation');
    for (const step of ['Segmentation', 'Filtering', 'Reconstructed scene', "Bird's-eye view"]) {
        selectStep(step);
        expect(screen.getByRole('tabpanel')).toHaveTextContent('Segmentation model is disabled. Enable it in Settings');
        expect(screen.queryByText('Waiting for segmentation.')).not.toBeInTheDocument();
    }
    selectStep('Depth map');
    await flush();
    expect(depth.gpu.draw).toHaveBeenCalled();
    expect(screen.getByLabelText('Depth map color scale')).toBeVisible();
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(depthModel.detect).toHaveBeenCalledTimes(2);
    expect(model.detect).not.toHaveBeenCalled();
    expect(track.stop).not.toHaveBeenCalled();
});

it.each(['segment', 'depth'])('disables segmentation during pending %s inference and re-enables it during capture', async (task) => {
    const fixture = vision(0, { width: 1280, height: 720 });
    model.detect.mockResolvedValue(fixture.detections.segment);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    fireEvent.click(cameraButton('Apply camera calibration'));
    expect(ref.current!.getLatestDetection()?.birdsEyeScene).not.toBeNull();
    const pending = deferred<any>();
    const gpu = { read: jest.fn(), dispose: jest.fn().mockResolvedValue(undefined) };
    (task === 'segment' ? model : depthModel).detect.mockReturnValueOnce(pending.promise);
    await act(async () => { jest.advanceTimersByTime(200); });
    const segmentCalls = model.detect.mock.calls.length;
    const toggle = screen.getByRole('checkbox', { name: 'Enable segmentation model' });
    fireEvent.click(toggle);
    await flush();
    expect(ref.current!.getLatestDetection()).toBeNull();
    expect(model.dispose).toHaveBeenCalledTimes(1);
    expect(depthModel.dispose).not.toHaveBeenCalled();
    expect(positionModel.dispose).not.toHaveBeenCalled();
    expect(JSON.parse(window.localStorage.getItem(TRACK_VISION_SETTINGS_KEY)!)).toMatchObject({ segmentEnabled: false });
    await act(async () => { pending.resolve({ ...fixture.detections[task as 'segment' | 'depth'], gpu }); });
    expect(ref.current!.getLatestDetection()).toBeNull();
    expect(gpu.dispose).toHaveBeenCalledTimes(1);
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(ref.current!.getLatestDetection()?.detections).toEqual({ depth: vision(0).detections.depth });
    expect(ref.current!.getLatestDetection()?.birdsEyeScene).toBeNull();
    expect(model.detect).toHaveBeenCalledTimes(segmentCalls);

    const replacement = { ...model, dispose: jest.fn().mockResolvedValue(undefined) };
    const loading = deferred<typeof replacement>();
    (TrackVisionModel.loadBackend as jest.Mock).mockReturnValueOnce(loading.promise);
    fireEvent.click(toggle);
    await flush();
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(ref.current!.getLatestDetection()).toBeNull();
    expect(screen.getByRole('status')).toHaveTextContent('Waiting for segmentation and depth');
    await act(async () => { loading.resolve(replacement); });
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(ref.current!.getLatestDetection()?.detections.segment).toEqual(fixture.detections.segment);
    expect(ref.current!.getLatestDetection()?.birdsEyeScene).not.toBeNull();
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(2);
    expect(TrackVisionModel.loadBuiltin).toHaveBeenCalledTimes(1);
    expect(TrackPositionModel.load).toHaveBeenCalledTimes(1);
    expect(track.stop).not.toHaveBeenCalled();
    expect(getDisplayMedia).toHaveBeenCalledTimes(1);
});

it('discards a pending segmentation load after disabling it and continues with depth', async () => {
    const pending = deferred<typeof model>();
    (TrackVisionModel.loadBackend as jest.Mock).mockReturnValueOnce(pending.promise);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    fireEvent.click(screen.getByRole('checkbox', { name: 'Enable segmentation model' }));
    await act(async () => { pending.resolve(model); });
    expect(model.dispose).toHaveBeenCalledTimes(1);
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(ref.current!.getLatestDetection()?.detections).toEqual({ depth: vision(0).detections.depth });
    expect(model.detect).not.toHaveBeenCalled();
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(1);
    expect(screen.getByText('Disabled')).toBeVisible();
});

it('cancels segmentation GPU retries when disabled and remembers the choice when reopened', async () => {
    (TrackVisionModel.loadBackend as jest.Mock).mockRejectedValueOnce(new GpuInferenceError('Segmentation GPU unavailable'));
    const ref = React.createRef<TrackVisionHandle>();
    const { unmount } = render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    expect(ref.current!.getLatestDetection()).toBeNull();
    fireEvent.click(screen.getByRole('checkbox', { name: 'Enable segmentation model' }));
    await act(async () => { jest.advanceTimersByTime(3000); });
    expect(ref.current!.getLatestDetection()?.detections).toEqual({ depth: vision(0).detections.depth });
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(1);
    unmount();
    render(<LiveTrackVision name="reopened-vision" />);
    await flush();
    expect(screen.getByRole('checkbox', { name: 'Enable segmentation model' })).not.toBeChecked();
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(1);
});

it('restores disabled depth without loading it and publishes segmentation, scene and BEV during capture', async () => {
    window.localStorage.setItem(TRACK_VISION_SETTINGS_KEY, JSON.stringify({ version: 1, depthEnabled: false }));
    const fixture = vision(0, { width: 1280, height: 720 });
    model.detect.mockResolvedValue(fixture.detections.segment);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    expect(screen.getByRole('checkbox', { name: 'Enable depth model' })).not.toBeChecked();
    expect(screen.getByRole('combobox', { name: 'Depth input resolution' })).toBeDisabled();
    expect(screen.getByText('Disabled')).toBeVisible();
    expect(TrackVisionModel.loadBuiltin).not.toHaveBeenCalled();
    await startCapture();
    fireEvent.click(cameraButton('Apply camera calibration'));
    const result = ref.current!.getLatestDetection()!;
    expect(result.detections).toEqual({ segment: fixture.detections.segment });
    expect(result.geometry).toBeNull();
    expect(result.reconstructedScene!.leftBoundary.length).toBeGreaterThan(0);
    expect(result.reconstructedScene!.cars).toHaveLength(1);
    expect(result.birdsEyeScene!.leftBoundary.length).toBeGreaterThan(0);
    expect(result.birdsEyeScene!.cars).toHaveLength(1);
    expect(screen.getAllByText('Running')).toHaveLength(2);
    expect(screen.getByRole('status')).toHaveTextContent('Segmentation ·');
    expect(screen.getByRole('status')).not.toHaveTextContent('Depth');
    selectStep('Filtering');
    expect(screen.getByLabelText('Applied filters')).toHaveTextContent('Overlaps resolved by mask size');
    expect(screen.getByLabelText('Applied filters')).not.toHaveTextContent('Valid depth only');
    selectStep('Depth map');
    expect(screen.getByRole('tabpanel')).toHaveTextContent('Depth model is disabled. Enable it in Settings to view depth.');
    expect(screen.queryByText('Waiting for depth.')).not.toBeInTheDocument();
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(model.detect).toHaveBeenCalledTimes(2);
    expect(depthModel.detect).not.toHaveBeenCalled();
    expect(track.stop).not.toHaveBeenCalled();
});

it.each(['segment', 'depth'])('disables depth during pending %s inference and can re-enable it without restarting capture', async (task) => {
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    const toggle = screen.getByRole('checkbox', { name: 'Enable depth model' });
    expect(toggle).toBeChecked();
    await startCapture();
    const pending = deferred<any>();
    (task === 'segment' ? model : depthModel).detect.mockReturnValueOnce(pending.promise);
    await act(async () => { jest.advanceTimersByTime(200); });
    const depthCalls = depthModel.detect.mock.calls.length;
    fireEvent.click(toggle);
    await flush();
    expect(ref.current!.getLatestDetection()).toBeNull();
    expect(depthModel.dispose).toHaveBeenCalledTimes(1);
    expect(model.dispose).not.toHaveBeenCalled();
    expect(JSON.parse(window.localStorage.getItem(TRACK_VISION_SETTINGS_KEY)!)).toMatchObject({ depthEnabled: false });
    await act(async () => { pending.resolve(task === 'segment' ? detection : vision(0).detections.depth); });
    expect(ref.current!.getLatestDetection()).toBeNull();
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(ref.current!.getLatestDetection()?.detections).toEqual({ segment: detection });
    expect(depthModel.detect).toHaveBeenCalledTimes(depthCalls);
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(1);
    expect(TrackVisionModel.loadBuiltin).toHaveBeenCalledTimes(1);

    const replacement = { ...depthModel, detect: jest.fn().mockResolvedValue(vision(0).detections.depth), dispose: jest.fn().mockResolvedValue(undefined) };
    const loading = deferred<typeof replacement>();
    (TrackVisionModel.loadBuiltin as jest.Mock).mockReturnValueOnce(loading.promise);
    fireEvent.click(toggle);
    await flush();
    const segmentCalls = model.detect.mock.calls.length;
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(ref.current!.getLatestDetection()).toBeNull();
    expect(model.detect).toHaveBeenCalledTimes(segmentCalls);
    expect(screen.getByRole('status')).toHaveTextContent('Waiting for segmentation and depth');
    await act(async () => { loading.resolve(replacement); });
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(ref.current!.getLatestDetection()?.detections).toEqual({ segment: detection, depth: vision(0).detections.depth });
    expect(TrackVisionModel.loadBuiltin).toHaveBeenCalledTimes(2);
    expect(TrackVisionModel.loadBuiltin).toHaveBeenLastCalledWith('depth', 518);
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(1);
    expect(track.stop).not.toHaveBeenCalled();
    expect(getDisplayMedia).toHaveBeenCalledTimes(1);
});

it('discards a pending depth load after disabling it while segmentation continues', async () => {
    const pending = deferred<typeof depthModel>();
    (TrackVisionModel.loadBuiltin as jest.Mock).mockReturnValueOnce(pending.promise);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    fireEvent.click(screen.getByRole('checkbox', { name: 'Enable depth model' }));
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(ref.current!.getLatestDetection()?.detections).toEqual({ segment: detection });
    await act(async () => { pending.resolve(depthModel); });
    expect(depthModel.dispose).toHaveBeenCalledTimes(1);
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(ref.current!.getLatestDetection()?.detections).toEqual({ segment: detection });
    expect(depthModel.detect).not.toHaveBeenCalled();
    expect(TrackVisionModel.loadBuiltin).toHaveBeenCalledTimes(1);
    expect(screen.getByText('Disabled')).toBeVisible();
});

it('cancels depth GPU retries when disabled and remembers the choice when reopened', async () => {
    (TrackVisionModel.loadBuiltin as jest.Mock).mockRejectedValueOnce(new GpuInferenceError('Depth GPU unavailable'));
    const ref = React.createRef<TrackVisionHandle>();
    const { unmount } = render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    expect(ref.current!.getLatestDetection()).toBeNull();
    fireEvent.click(screen.getByRole('checkbox', { name: 'Enable depth model' }));
    await act(async () => { jest.advanceTimersByTime(3000); });
    expect(ref.current!.getLatestDetection()?.detections).toEqual({ segment: detection });
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(TrackVisionModel.loadBuiltin).toHaveBeenCalledTimes(1);
    unmount();
    render(<LiveTrackVision name="reopened-vision" />);
    await flush();
    expect(screen.getByRole('checkbox', { name: 'Enable depth model' })).not.toBeChecked();
    expect(TrackVisionModel.loadBuiltin).toHaveBeenCalledTimes(1);
});

it('loads depth but waits for masks when backend segmentation cannot load', async () => {
    const depthResult = { task: 'depth', width: 2, height: 2, values: new Float32Array([1, 2, 3, 4]), inferenceMs: 20, classNames: [] };
    const depth = { ...model, detect: jest.fn().mockResolvedValue(depthResult), dispose: jest.fn().mockResolvedValue(undefined) };
    (TrackVisionModel.loadBackend as jest.Mock).mockRejectedValue(new Error('Backend unavailable'));
    (TrackVisionModel.loadBuiltin as jest.Mock).mockResolvedValue(depth);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    expect(ref.current!.getLatestDetection()).toBeNull();
    expect(depth.detect).not.toHaveBeenCalled();
    expect(screen.getByRole('alert')).toHaveTextContent('Backend unavailable');
    expect(track.stop).not.toHaveBeenCalled();
});

it('waits for same-frame masks and preserves the full image including the interior for depth', async () => {
    const pending = deferred<typeof detection>();
    const segmented = { ...detection, classNames: ['track', 'car interior', 'fence'], instances: [
        { ...detection.instances[0], mask: new Uint8Array([1, 1, 0, 0]) },
        { ...detection.instances[0], classId: 1, confidence: 0.6, mask: new Uint8Array([0, 1, 0, 0]) },
        { ...detection.instances[0], classId: 2, mask: new Uint8Array([0, 0, 0, 1]) },
    ] };
    model.classNames = segmented.classNames;
    model.detect.mockReturnValue(pending.promise);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    selectStep('Segmentation');
    fireEvent.change(screen.getByRole('combobox', { name: 'Display label' }), { target: { value: 'track' } });
    await startCapture();
    expect(depthModel.detect).not.toHaveBeenCalled();
    fireEvent.change(screen.getByRole('slider', { name: 'Segmentation confidence' }), { target: { value: '0.95' } });
    await act(async () => { pending.resolve(segmented); });
    expect(depthModel.detect).toHaveBeenCalledWith(model.detect.mock.calls[0][0], 0.5);
    expect(ref.current!.getLatestDetection()?.detections.segment).toEqual(segmented);
});

it.each(['empty', 'interior only', 'entire image is interior'])('runs depth on the full image when segmentation is %s', async (reason) => {
    model.detect.mockResolvedValue({ ...detection, classNames: ['car interior'], instances: [
        { ...detection.instances[0], mask: new Uint8Array([0, 1, 0, 0]) },
    ] });
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    expect(depthModel.detect).toHaveBeenLastCalledWith(expect.any(HTMLCanvasElement), 0.5);
    model.detect.mockResolvedValue({ ...detection, classNames: ['car interior'], instances: reason === 'empty' ? [] : [
        { ...detection.instances[0], mask: new Uint8Array(reason === 'entire image is interior' ? [1, 1, 1, 1] : [0, 0, 1, 0]) },
    ] });
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(depthModel.detect).toHaveBeenCalledTimes(2);
    expect(depthModel.detect).toHaveBeenLastCalledWith(expect.any(HTMLCanvasElement), 0.5);
    expect(ref.current!.getLatestDetection()?.detections.depth).toBeDefined();
    expect(screen.getByRole('status')).not.toHaveTextContent('waiting');
});

it('does not reuse old masks for depth after segmentation fails', async () => {
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    expect(depthModel.detect).toHaveBeenCalledTimes(1);
    model.detect.mockRejectedValue(new Error('Segmentation failed'));
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(depthModel.detect).toHaveBeenCalledTimes(1);
    expect(ref.current!.getLatestDetection()?.detections.depth).toBeUndefined();
    expect(ref.current!.getLatestDetection()).toBeNull();
    expect(screen.getByRole('status')).toHaveTextContent('Waiting for segmentation and depth');
    expect(track.stop).not.toHaveBeenCalled();
});

it('pauses scene updates and further inference when depth inference fails', async () => {
    const depth = { ...model, detect: jest.fn().mockRejectedValue(new Error('Depth inference failed')), dispose: jest.fn().mockResolvedValue(undefined) };
    (TrackVisionModel.loadBuiltin as jest.Mock).mockResolvedValue(depth);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    expect(ref.current!.getLatestDetection()).toBeNull();
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(model.detect).toHaveBeenCalledTimes(1);
    expect(depth.detect).toHaveBeenCalledTimes(1);
    expect(screen.getByRole('alert')).toHaveTextContent('Depth inference failed');
    expect(depth.dispose).toHaveBeenCalledTimes(1);
    expect(model.dispose).not.toHaveBeenCalled();
    expect(track.stop).not.toHaveBeenCalled();
});

it('automatically retries GPU failures until loading succeeds', async () => {
    (TrackVisionModel.loadBackend as jest.Mock)
        .mockRejectedValueOnce(new GpuInferenceError('GPU device lost'))
        .mockRejectedValueOnce(new GpuInferenceError('GPU device lost'));
    render(<LiveTrackVision name="vision" />);
    await flush();
    expect(screen.getByText('Retrying GPU…')).toBeInTheDocument();
    await act(async () => { jest.advanceTimersByTime(2999); });
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(1);
    await act(async () => { jest.advanceTimersByTime(1); });
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(2);
    expect(screen.getByText('Retrying GPU…')).toBeInTheDocument();
    await act(async () => { jest.advanceTimersByTime(3000); });
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(3);
    expect(TrackVisionModel.loadBackend).toHaveBeenLastCalledWith();
    expect(screen.getByLabelText('Segmentation inference device')).toHaveTextContent('GPU acceleration active');
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    await act(async () => { jest.advanceTimersByTime(6000); });
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(3);
});

it('leaves missing weights available for manual retry without automatic loading', async () => {
    (TrackVisionModel.loadBackend as jest.Mock).mockRejectedValue(new Error('Weights unavailable'));
    render(<LiveTrackVision name="vision" />);
    await flush();
    await act(async () => { jest.advanceTimersByTime(10000); });
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(1);
    expect(screen.getByRole('button', { name: 'Retry Segmentation' })).toBeEnabled();
});

it('cancels scheduled GPU retries on unmount', async () => {
    (TrackVisionModel.loadBackend as jest.Mock).mockRejectedValue(new GpuInferenceError('GPU device lost'));
    const { unmount } = render(<LiveTrackVision name="vision" />);
    await flush();
    unmount();
    await flush();
    await act(async () => { jest.advanceTimersByTime(10000); });
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(1);
});

it('automatically recovers GPU inference during capture', async () => {
    const recovered = { ...model, detect: jest.fn().mockResolvedValue(detection), dispose: jest.fn().mockResolvedValue(undefined) };
    model.detect.mockRejectedValue(new Error('GPU device lost'));
    (TrackVisionModel.loadBackend as jest.Mock).mockResolvedValueOnce(model).mockResolvedValue(recovered);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    expect(model.dispose).toHaveBeenCalledTimes(1);
    expect(screen.getByText('Retrying GPU…')).toBeInTheDocument();
    await act(async () => { jest.advanceTimersByTime(3000); });
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(TrackVisionModel.loadBackend).toHaveBeenLastCalledWith();
    expect(ref.current!.getLatestDetection()?.detections.segment).toEqual(detection);
    expect(track.stop).not.toHaveBeenCalled();
});

it('applies filtering confidence to current and pending frames, reconstruction and coaching without reloading models', async () => {
    const fixture = vision(0, { width: 1280, height: 720 });
    model.detect.mockResolvedValue(fixture.detections.segment);
    depthModel.detect.mockResolvedValue(fixture.detections.depth);
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    const slider = screen.getByRole('slider', { name: 'Filtering confidence' });
    expect(slider).toHaveValue('0.65');
    await startCapture();
    fireEvent.click(cameraButton('Apply camera calibration'));
    const initial = ref.current!.getLatestDetection()!;
    expect(initial.geometry).not.toBeNull();
    expect(initial.reconstructedScene!.cars).toHaveLength(1);
    const listener = jest.fn();
    ref.current!.subscribeDetection(listener);
    const pending = deferred<typeof fixture.detections.segment>();
    model.detect.mockReturnValueOnce(pending.promise);
    await act(async () => { jest.advanceTimersByTime(200); });

    fireEvent.change(slider, { target: { value: '0.95' } });
    const filtered = ref.current!.getLatestDetection()!;
    expect(filtered.filterConfidence).toBe(0.95);
    expect(filtered.detections).toBe(initial.detections);
    expect(filtered.capturedAt).toBe(initial.capturedAt);
    expect(filtered.geometry).toBeNull();
    expect(filtered.reconstructedScene).toMatchObject({ cars: [], leftBoundary: [], rightBoundary: [] });
    expect(filtered.birdsEyeScene).toMatchObject({ cars: [], leftBoundary: [], rightBoundary: [] });
    expect(listener).toHaveBeenCalledTimes(1);
    selectStep('Filtering');
    expect(screen.getByLabelText('Applied filters')).toHaveTextContent('Confidence ≥ 95%');
    expect(within(screen.getByRole('tabpanel')).getAllByRole('definition')[1]).toHaveTextContent('0');
    await act(async () => { pending.resolve(fixture.detections.segment); });
    expect(ref.current!.getLatestDetection()!.filterConfidence).toBe(0.95);
    expect(ref.current!.getLatestDetection()!.reconstructedScene!.cars).toHaveLength(0);

    fireEvent.change(slider, { target: { value: '0.65' } });
    expect(ref.current!.getLatestDetection()!.geometry).toEqual(initial.geometry);
    expect(ref.current!.getLatestDetection()!.reconstructedScene).toEqual(initial.reconstructedScene);
    expect(ref.current!.getLatestDetection()!.birdsEyeScene).toEqual(initial.birdsEyeScene);
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(1);
    expect(TrackVisionModel.loadBuiltin).toHaveBeenCalledTimes(1);
    expect(model.detect).toHaveBeenCalledTimes(2);
    expect(depthModel.detect).toHaveBeenCalledTimes(2);
    expect(track.stop).not.toHaveBeenCalled();
}, 15000);

it.each(['Segmentation', 'Depth'])('waits for %s to load before running either model and resumes after retry', async (label) => {
    const loader = label === 'Segmentation' ? TrackVisionModel.loadBackend : TrackVisionModel.loadBuiltin;
    (loader as jest.Mock).mockRejectedValueOnce(new Error('Weights unavailable'));
    const ref = React.createRef<TrackVisionHandle>();
    render(<LiveTrackVision ref={ref} name="vision" />);
    await flush();
    await startCapture();
    expect(model.detect).not.toHaveBeenCalled();
    expect(depthModel.detect).not.toHaveBeenCalled();
    expect(ref.current!.getLatestDetection()).toBeNull();
    expect(screen.getByLabelText('Captured game frame with vision detections')).toBeVisible();
    selectStep('Reconstructed scene');
    const background = screen.getByLabelText('Captured window scene') as HTMLCanvasElement;
    const preview = screen.getByLabelText('Captured game frame with vision detections') as HTMLCanvasElement;
    const backgroundDraws = (background.getContext('2d')!.drawImage as jest.Mock).mock.calls.length;
    const previewDraws = (preview.getContext('2d')!.drawImage as jest.Mock).mock.calls.length;
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(background.getContext('2d')!.drawImage).toHaveBeenCalledTimes(backgroundDraws + 1);
    expect(preview.getContext('2d')!.drawImage).toHaveBeenCalledTimes(previewDraws + 1);
    expect(model.detect).not.toHaveBeenCalled();
    expect(depthModel.detect).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: `Retry ${label}` }));
    await flush();
    await act(async () => { jest.advanceTimersByTime(200); });
    expect(ref.current!.getLatestDetection()?.detections).toEqual({ segment: detection, depth: vision(0).detections.depth });
    expect(model.detect).toHaveBeenCalledTimes(1);
    expect(depthModel.detect).toHaveBeenCalledTimes(1);
    expect(model.dispose).not.toHaveBeenCalled();
    expect(depthModel.dispose).not.toHaveBeenCalled();
});

it('requires the Electron bridge before loading models or offering capture', async () => {
    delete window.screenCapture;
    render(<LiveTrackVision name="vision" />);
    await flush();
    expect(screen.getByRole('alert')).toHaveTextContent('Track Vision is available only in the Electron desktop app.');
    expect(screen.queryByRole('button', { name: 'Share game screen' })).not.toBeInTheDocument();
    expect(TrackVisionModel.loadBackend).not.toHaveBeenCalled();
    expect(getDisplayMedia).not.toHaveBeenCalled();
});

describe('separate segmentation and position models', () => {
    const references = { reference: { x: 1, y: -2, z: 3 } };
    const prediction = { coordinateFrame: 'car_local' as const, referenceDelta: [-1, 2, -3], inferenceMs: 20 };
    let mapHandle: { getCircuitMap: jest.Mock; getReferenceLap: jest.Mock; getPositionReferences: jest.Mock };
    let sequence: number;
    const telemetry = (position = 0.25, status = 2, game: 'acc' | 'iracing' = 'acc', gameTime?: number, orientation?: [number, number, number]) => act(() => {
        sequence++;
        expect(liveTelemetryStore.publishFrame({ type: 'frame', game, sequence, committedSequence: sequence,
            committedCount: sequence, sample: { Graphics_status: status, Graphics_normalized_car_position: position,
                ...(gameTime === undefined ? {} : { Graphics_game_time: gameTime }),
                ...(orientation ? { Physics_heading: orientation[0], Physics_pitch: orientation[1], Physics_roll: orientation[2] } : {}),
                Static_track: 'monza', Graphics_player_car_id: 0,
                Graphics_car_coordinates: Array.from({ length: 60 }, () => ({ x: 900, y: 901, z: 902 })) } })).toBe(true);
    });
    beforeEach(() => {
        sequence = 0;
        positionModel.detect.mockResolvedValue(prediction);
        mapHandle = { getCircuitMap: jest.fn().mockReturnValue({ id: 'map', circuit_name: 'Autodromo Nazionale Monza', source_track_key: 'monza' }),
            getReferenceLap: jest.fn().mockReturnValue({ car: 'car' }), getPositionReferences: jest.fn().mockReturnValue(references) };
        jest.spyOn(operationComponents, 'useOptionalOperationComponentRefDirectory').mockReturnValue({
            findComponentRef: (name: string) => name === 'visualization:live-trajectory-map' ? { current: mapHandle } : null,
        } as any);
    });

    it('restores a disabled position model and loads the saved version when enabled', async () => {
        window.localStorage.setItem(TRACK_VISION_SETTINGS_KEY, JSON.stringify({ version: 1, positionEnabled: false, positionModelVersion: 'v2' }));
        const v2 = { ...positionModel, name: 'position_model_v2' };
        (TrackPositionModel.load as jest.Mock).mockResolvedValue(v2);
        const ref = React.createRef<TrackVisionHandle>();
        render(<LiveTrackVision ref={ref} name="vision" />);
        await flush(); telemetry(); await startCapture();

        const toggle = screen.getByRole('checkbox', { name: 'Enable position model' });
        const selector = screen.getByRole('combobox', { name: 'Position model version' });
        expect(toggle).not.toBeChecked();
        expect(selector).toBeDisabled();
        expect(selector).toHaveValue('v2');
        expect(screen.getByText(/Position: disabled/)).toBeVisible();
        expect(TrackPositionModel.load).not.toHaveBeenCalled();
        expect(mapHandle.getPositionReferences).not.toHaveBeenCalled();
        expect(ref.current!.getLatestDetection()?.detections).toEqual({ segment: detection, depth: vision(0).detections.depth });

        fireEvent.click(toggle);
        await flush();
        expect(selector).toBeEnabled();
        expect(TrackPositionModel.load).toHaveBeenCalledTimes(1);
        expect(TrackPositionModel.load).toHaveBeenCalledWith('v2');
        await act(async () => { jest.advanceTimersByTime(200); });
        expect(ref.current!.getLatestDetection()?.position).toMatchObject(prediction);
        expect(JSON.parse(window.localStorage.getItem(TRACK_VISION_SETTINGS_KEY)!)).toMatchObject({ positionEnabled: true, positionModelVersion: 'v2' });
    });

    it('disables position during capture and discards an in-flight position prediction', async () => {
        const ref = React.createRef<TrackVisionHandle>();
        render(<LiveTrackVision ref={ref} name="vision" />);
        await flush(); telemetry(); await startCapture();
        selectStep("Bird's-eye view");
        expect(screen.getByLabelText('Reference lap position marker')).toBeVisible();

        const pending = deferred<typeof prediction>();
        positionModel.detect.mockReturnValueOnce(pending.promise);
        await act(async () => { jest.advanceTimersByTime(200); });
        expect(positionModel.detect).toHaveBeenCalledTimes(2);

        const toggle = screen.getByRole('checkbox', { name: 'Enable position model' });
        expect(toggle).toBeChecked();
        fireEvent.click(toggle);
        await flush();
        expect(positionModel.dispose).toHaveBeenCalledTimes(1);
        expect(screen.queryByLabelText('Position add-on result')).not.toBeInTheDocument();
        expect(JSON.parse(window.localStorage.getItem(TRACK_VISION_SETTINGS_KEY)!)).toMatchObject({ positionEnabled: false });

        await act(async () => { pending.resolve(prediction); });
        expect(ref.current!.getLatestDetection()?.position).toBeUndefined();
        await act(async () => { jest.advanceTimersByTime(200); });
        expect(ref.current!.getLatestDetection()?.detections).toEqual({ segment: detection, depth: vision(0).detections.depth });
        expect(ref.current!.getLatestDetection()?.position).toBeUndefined();
        expect(positionModel.detect).toHaveBeenCalledTimes(2);
        expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(1);
        expect(TrackVisionModel.loadBuiltin).toHaveBeenCalledTimes(1);
        expect(getDisplayMedia).toHaveBeenCalledTimes(1);
        expect(track.stop).not.toHaveBeenCalled();
    });

    it('disposes a position model that finishes loading after it is disabled', async () => {
        const pending = deferred<typeof positionModel>();
        (TrackPositionModel.load as jest.Mock).mockReturnValueOnce(pending.promise);
        render(<LiveTrackVision name="vision" />);
        await flush();
        expect(TrackPositionModel.load).toHaveBeenCalledTimes(1);

        fireEvent.click(screen.getByRole('checkbox', { name: 'Enable position model' }));
        await act(async () => { pending.resolve(positionModel); });
        expect(positionModel.dispose).toHaveBeenCalledTimes(1);
        expect(TrackPositionModel.load).toHaveBeenCalledTimes(1);
        expect(screen.getByText(/Position: disabled/)).toBeVisible();
    });

    it('switches position versions during capture, saves the choice and reloads only position', async () => {
        const v2 = { ...positionModel, name: 'position_model_v2', inputSize: 768,
            detect: jest.fn().mockResolvedValue({ ...prediction, referenceDelta: [4, 5, 6] }),
            dispose: jest.fn().mockResolvedValue(undefined), resetHistory: jest.fn() };
        const ref = React.createRef<TrackVisionHandle>();
        const view = render(<LiveTrackVision ref={ref} name="vision" />);
        await flush(); telemetry(); await startCapture();
        const selector = screen.getByRole('combobox', { name: 'Position model version' });
        expect(selector).toHaveValue('v1');
        expect(within(selector).getAllByRole('option').map((option) => option.textContent)).toEqual(['V1', 'V2']);
        expect(TrackPositionModel.load).toHaveBeenLastCalledWith('v1');
        expect(ref.current!.getLatestDetection()?.position).toMatchObject(prediction);
        const disposal = deferred<void>();
        positionModel.dispose.mockReturnValueOnce(disposal.promise);
        (TrackPositionModel.load as jest.Mock).mockResolvedValue(v2);
        fireEvent.change(selector, { target: { value: 'v2' } });
        await flush();
        expect(ref.current!.getLatestDetection()).toBeNull();
        expect(positionModel.dispose).toHaveBeenCalledTimes(1);
        expect(TrackPositionModel.load).toHaveBeenCalledTimes(1);
        await act(async () => { disposal.resolve(); });
        expect(TrackPositionModel.load).toHaveBeenLastCalledWith('v2');
        expect(screen.getByText('position_model_v2 · 768 × 768')).toBeInTheDocument();
        await act(async () => { jest.advanceTimersByTime(200); });
        expect(ref.current!.getLatestDetection()?.position?.referenceDelta).toEqual([4, 5, 6]);
        expect(getDisplayMedia).toHaveBeenCalledTimes(1);
        expect(track.stop).not.toHaveBeenCalled();
        expect(model.dispose).not.toHaveBeenCalled();
        expect(depthModel.dispose).not.toHaveBeenCalled();
        expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(1);
        expect(TrackVisionModel.loadBuiltin).toHaveBeenCalledTimes(1);
        expect(JSON.parse(window.localStorage.getItem(TRACK_VISION_SETTINGS_KEY)!)).toMatchObject({ positionModelVersion: 'v2' });
        view.unmount();
        render(<LiveTrackVision name="vision" />);
        await flush();
        const restored = screen.getByRole('combobox', { name: 'Position model version' });
        expect(restored).toHaveValue('v2');
        expect(TrackPositionModel.load).toHaveBeenLastCalledWith('v2');
        (TrackPositionModel.load as jest.Mock).mockResolvedValue(positionModel);
        fireEvent.change(restored, { target: { value: 'v1' } });
        await flush();
        expect(TrackPositionModel.load).toHaveBeenLastCalledWith('v1');
        expect(screen.getByText('track-position · 512 × 512')).toBeInTheDocument();
        expect(JSON.parse(window.localStorage.getItem(TRACK_VISION_SETTINGS_KEY)!)).toMatchObject({ positionModelVersion: 'v1' });
    });

    it('ignores an in-flight prediction from the previous position version', async () => {
        const pending = deferred<typeof prediction>();
        positionModel.detect.mockReturnValueOnce(pending.promise);
        const ref = React.createRef<TrackVisionHandle>();
        render(<LiveTrackVision ref={ref} name="vision" />);
        await flush(); telemetry(); await startCapture();
        expect(positionModel.detect).toHaveBeenCalledTimes(1);
        const v2 = { ...positionModel, name: 'position_model_v2',
            detect: jest.fn().mockResolvedValue({ ...prediction, referenceDelta: [4, 5, 6] }) };
        (TrackPositionModel.load as jest.Mock).mockResolvedValue(v2);
        fireEvent.change(screen.getByRole('combobox', { name: 'Position model version' }), { target: { value: 'v2' } });
        await flush();
        await act(async () => { pending.resolve(prediction); });
        expect(ref.current!.getLatestDetection()).toBeNull();
        await act(async () => { jest.advanceTimersByTime(200); });
        expect(ref.current!.getLatestDetection()?.position?.referenceDelta).toEqual([4, 5, 6]);
        expect(track.stop).not.toHaveBeenCalled();
    });

    it('disposes a superseded download and loads the latest selected version', async () => {
        const pending = deferred<typeof positionModel>();
        const v2 = { ...positionModel, name: 'position_model_v2', dispose: jest.fn().mockResolvedValue(undefined) };
        (TrackPositionModel.load as jest.Mock).mockReturnValueOnce(pending.promise).mockResolvedValue(v2);
        render(<LiveTrackVision name="vision" />);
        await flush();
        fireEvent.change(screen.getByRole('combobox', { name: 'Position model version' }), { target: { value: 'v2' } });
        await flush();
        expect(TrackPositionModel.load).toHaveBeenCalledTimes(1);
        await act(async () => { pending.resolve(positionModel); });
        expect(positionModel.dispose).toHaveBeenCalledTimes(1);
        expect(TrackPositionModel.load).toHaveBeenLastCalledWith('v2');
        expect(v2.dispose).not.toHaveBeenCalled();
        expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(1);
        expect(TrackVisionModel.loadBuiltin).toHaveBeenCalledTimes(1);
    });

    it('retries a failed v2 load without falling back to v1 or restarting capture', async () => {
        const ref = React.createRef<TrackVisionHandle>();
        render(<LiveTrackVision ref={ref} name="vision" />);
        await flush(); telemetry(); await startCapture();
        (TrackPositionModel.load as jest.Mock).mockRejectedValueOnce(new Error('No ONNX position_model_v2 model'));
        fireEvent.change(screen.getByRole('combobox', { name: 'Position model version' }), { target: { value: 'v2' } });
        await flush();
        expect(screen.getByRole('alert')).toHaveTextContent('No ONNX position_model_v2 model');
        await act(async () => { jest.advanceTimersByTime(200); });
        expect(ref.current!.getLatestDetection()?.detections.segment).toEqual(detection);
        expect(ref.current!.getLatestDetection()?.position).toBeUndefined();
        (TrackPositionModel.load as jest.Mock).mockResolvedValue({ ...positionModel, name: 'position_model_v2' });
        fireEvent.click(screen.getByRole('button', { name: 'Retry Position' }));
        await flush();
        expect((TrackPositionModel.load as jest.Mock).mock.calls).toEqual([['v1'], ['v2'], ['v2']]);
        expect(screen.queryByRole('alert')).not.toBeInTheDocument();
        expect(getDisplayMedia).toHaveBeenCalledTimes(1);
        expect(track.stop).not.toHaveBeenCalled();
    });

    it('keeps capture and position running with both segmentation and depth disabled', async () => {
        window.localStorage.setItem(TRACK_VISION_SETTINGS_KEY, JSON.stringify({ version: 1, segmentEnabled: false, depthEnabled: false }));
        const ref = React.createRef<TrackVisionHandle>();
        render(<LiveTrackVision ref={ref} name="vision" />);
        await flush();
        telemetry();
        await startCapture();
        expect(TrackVisionModel.loadBackend).not.toHaveBeenCalled();
        expect(TrackVisionModel.loadBuiltin).not.toHaveBeenCalled();
        expect(ref.current!.getLatestDetection()?.detections).toEqual({});
        expect(ref.current!.getLatestDetection()?.position).toMatchObject(prediction);
        expect(screen.getByRole('status')).toHaveTextContent('Screen shared. Segmentation and depth are disabled.');
        selectStep("Bird's-eye view");
        expect(screen.getByLabelText('Reference lap position marker')).toBeVisible();
        await act(async () => { jest.advanceTimersByTime(200); });
        expect(positionModel.detect).toHaveBeenCalledTimes(2);
        expect(track.stop).not.toHaveBeenCalled();
    });

    it.each(['segment', 'depth'])('keeps the capture and position inference running when %s inference fails', async (task) => {
        (task === 'segment' ? model : depthModel).detect.mockRejectedValueOnce(new Error('Model unavailable'));
        const ref = React.createRef<TrackVisionHandle>();
        render(<LiveTrackVision ref={ref} name="vision" />);
        await flush(); telemetry(); await startCapture();
        expect(ref.current!.getLatestDetection()).toBeNull();
        expect(positionModel.detect).toHaveBeenCalledTimes(1);
        expect(track.stop).not.toHaveBeenCalled();
        fireEvent.click(screen.getByRole('button', { name: 'Stop capture' }));
        expect(track.stop).toHaveBeenCalledTimes(1);
    });

    it('reports async stage delays while position is pending and preserves original publication timings', async () => {
        const segment = deferred<typeof detection>(), depth = deferred<any>(), position = deferred<typeof prediction>();
        model.detect.mockReturnValueOnce(segment.promise);
        depthModel.detect.mockReturnValueOnce(depth.promise);
        positionModel.detect.mockReturnValueOnce(position.promise);
        const ref = React.createRef<TrackVisionHandle>();
        render(<LiveTrackVision ref={ref} name="vision" />);
        await flush(); telemetry(); await startCapture();
        expect(ref.current!.getTimingSnapshot()).toMatchObject({ currentStage: 'segment', state: 'processing' });
        await act(async () => { jest.advanceTimersByTime(145); segment.resolve(detection); });
        await act(async () => { jest.advanceTimersByTime(64); depth.resolve(vision(0).detections.depth); });
        await act(async () => { jest.advanceTimersByTime(900); });
        expect(ref.current!.getLatestDetection()).toBeNull();
        expect(ref.current!.getTimingSnapshot()).toMatchObject({ currentStage: 'position', stageElapsedMs: 900,
            totalMs: 1109, stages: { segment: 145, depth: 64 }, state: 'processing' });
        await act(async () => { position.resolve(prediction); });
        const published = ref.current!.getLatestDetection()!;
        expect(published.timing).toMatchObject({ capturedAt: published.capturedAt, currentStage: null,
            totalMs: 1109, stages: { segment: 145, depth: 64, position: 900, track: 0, scene: 0, birdsEye: 0 }, state: 'complete' });
        expect(published.timing!.finishedAt! - published.capturedAt).toBe(1109);
        fireEvent.click(cameraButton('Enable on capture'));
        fireEvent.click(cameraButton('Apply camera calibration'));
        expect(ref.current!.getLatestDetection()!.timing).toEqual(published.timing);
        fireEvent.click(screen.getByRole('button', { name: 'Stop capture' }));
        expect(ref.current!.getTimingSnapshot()).toBeNull();
    });

    it('keeps segmentation and depth available when the position ONNX is missing', async () => {
        (TrackPositionModel.load as jest.Mock).mockRejectedValueOnce(new Error('No ONNX track-position model'));
        const ref = React.createRef<TrackVisionHandle>();
        render(<LiveTrackVision ref={ref} name="vision" />);
        fireEvent.click(screen.getByText('Settings'));
        await flush();
        expect(screen.getByLabelText('Track Vision settings')).toHaveAttribute('open');
        expect(screen.getByText(/Position: error/)).toBeVisible();
        telemetry();
        await startCapture();
        expect(ref.current!.getLatestDetection()?.detections).toEqual({ segment: detection, depth: vision(0).detections.depth });
        expect(ref.current!.getLatestDetection()?.position).toBeUndefined();
        expect(positionModel.detect).not.toHaveBeenCalled();
        expect(screen.getByRole('alert')).toHaveTextContent('No ONNX track-position model');
        fireEvent.click(screen.getByRole('button', { name: 'Retry Position' }));
        await flush();
        expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(1);
        expect(TrackVisionModel.loadBuiltin).toHaveBeenCalledTimes(1);
        expect(TrackPositionModel.load).toHaveBeenCalledTimes(2);
    });

    it('runs segmentation while position is still downloading and disposes a late load after unmount', async () => {
        const pending = deferred<typeof positionModel>();
        (TrackPositionModel.load as jest.Mock).mockReturnValueOnce(pending.promise);
        const ref = React.createRef<TrackVisionHandle>();
        const view = render(<LiveTrackVision ref={ref} name="vision" />);
        await flush();
        telemetry();
        await startCapture();
        expect(ref.current!.getLatestDetection()?.detections.segment).toEqual(detection);
        expect(ref.current!.getLatestDetection()?.position).toBeUndefined();
        view.unmount();
        await act(async () => { pending.resolve(positionModel); });
        expect(positionModel.dispose).toHaveBeenCalledTimes(1);
    });

    it('uses capture-time normalized progress with the loaded map and publishes signed car-local offsets', async () => {
        const pending = deferred<typeof prediction>();
        positionModel.detect.mockReturnValueOnce(pending.promise);
        const ref = React.createRef<TrackVisionHandle>();
        const view = render(<LiveTrackVision ref={ref} name="vision" />);
        await flush();
        telemetry(0.25);
        await startCapture();
        telemetry(0.75);
        await act(async () => { pending.resolve(prediction); });
        expect(mapHandle.getPositionReferences).toHaveBeenCalledWith(0.25);
        expect(positionModel.detect).toHaveBeenCalledWith(expect.any(HTMLCanvasElement), references, {
            normalized_position: 0.25, game: 'acc', map_name: ['Autodromo Nazionale Monza', 'monza', 'monza'],
        });
        expect(ref.current!.getLatestDetection()!.position).toEqual({ ...prediction, references, normalizedPosition: 0.25,
            referenceLap: mapHandle.getReferenceLap() });
        expect(TrackPositionModel.load).toHaveBeenCalledTimes(1);
        expect(positionModel.detect).toHaveBeenCalledTimes(1);
        expect(screen.queryByLabelText('Position add-on result')).not.toBeInTheDocument();
        selectStep("Bird's-eye view");
        const output = within(screen.getByRole('tabpanel', { name: "Bird's-eye view" })).getByLabelText('Position add-on result');
        expect(output).toHaveTextContent('Reference local ΔXYZ: -1.000, 2.000, -3.000');
        expect(output).not.toHaveTextContent('Centerline');
        expect(screen.getByRole('img', { name: 'Top-down track boundaries and cars' })).toBeVisible();
        expect(screen.getByLabelText('Reference lap position marker')).toBeVisible();
        expect(screen.queryByLabelText('Centerline position marker')).not.toBeInTheDocument();
        act(() => liveTelemetryStore.resetSession());
        expect(ref.current!.getLatestDetection()!.position).toBeUndefined();
        expect(screen.getByLabelText('Position add-on result')).toHaveTextContent('Position add-on: waiting for live normalized position and reference lap.');
        expect(screen.queryByLabelText('Reference lap position marker')).not.toBeInTheDocument();
        view.unmount();
        expect(positionModel.dispose).toHaveBeenCalledTimes(1);
    });

    it('passes capture-time orientation and pauses position inference when orientation disappears', async () => {
        positionModel.requiresOrientation = true;
        const ref = React.createRef<TrackVisionHandle>();
        render(<LiveTrackVision ref={ref} name="vision" />);
        await flush();
        telemetry(0.25, 2, 'acc', 100, [1.2, -0.1, 0.3]);
        await startCapture();
        expect(positionModel.detect).toHaveBeenLastCalledWith(expect.any(HTMLCanvasElement), references,
            expect.objectContaining({ orientation: [1.2, -0.1, 0.3] }));
        positionModel.detect.mockClear();
        positionModel.resetHistory.mockClear();
        telemetry(0.26, 2, 'acc', 101);
        await act(async () => { jest.advanceTimersByTime(200); });
        expect(positionModel.detect).not.toHaveBeenCalled();
        expect(positionModel.resetHistory).toHaveBeenCalled();
        expect(ref.current!.getLatestDetection()!.position).toBeUndefined();
        expect(ref.current!.getLatestDetection()!.detections.segment).toEqual(detection);
        telemetry(0.27, 2, 'acc', 102, [1.3, -0.2, 0.4]);
        await act(async () => { jest.advanceTimersByTime(200); });
        expect(positionModel.detect).toHaveBeenLastCalledWith(expect.any(HTMLCanvasElement), references,
            expect.objectContaining({ orientation: [1.3, -0.2, 0.4] }));
    });

    it.each(['missing references', 'stale telemetry', 'paused telemetry'])('keeps segmentation available with %s', async (condition) => {
        const ref = React.createRef<TrackVisionHandle>();
        render(<LiveTrackVision ref={ref} name="vision" />);
        await flush();
        telemetry(0.25, condition === 'paused telemetry' ? 3 : 2);
        if (condition === 'missing references') mapHandle.getPositionReferences.mockReturnValue(null);
        if (condition === 'stale telemetry') await act(async () => { jest.advanceTimersByTime(501); });
        await startCapture();
        expect(positionModel.detect).not.toHaveBeenCalled();
        expect(model.detect).toHaveBeenCalledWith(expect.any(HTMLCanvasElement), 0.5);
        expect(ref.current!.getLatestDetection()!.detections.segment).toEqual(detection);
        expect(ref.current!.getLatestDetection()!.position).toBeUndefined();
        selectStep("Bird's-eye view");
        expect(screen.queryByLabelText('Reference lap position marker')).not.toBeInTheDocument();
        expect(screen.getByLabelText('Position add-on result')).toHaveTextContent('waiting for live normalized position');
    });

    it('plots XY offsets for iRacing, refreshes the markers and clears stale results when capture stops', async () => {
        render(<LiveTrackVision name="vision" />);
        await flush();
        telemetry(0.25, 2, 'iracing');
        await startCapture();
        selectStep("Bird's-eye view");
        expect(screen.getByRole('img', { name: 'Top-down track boundaries and cars' })).toBeVisible();
        const firstMarker = screen.getByLabelText('Reference lap position marker').querySelector('circle')!.getAttribute('cx');
        positionModel.detect.mockResolvedValue({ ...prediction, referenceDelta: [2, 0, 1] });
        await act(async () => { jest.advanceTimersByTime(200); });
        expect(screen.getByLabelText('Reference lap position marker').querySelector('circle')!.getAttribute('cx')).not.toEqual(firstMarker);
        expect(screen.getByLabelText('Position add-on result')).toHaveTextContent('Reference local ΔXYZ: 2.000, 0.000, 1.000');
        positionModel.detect.mockReturnValue(deferred<typeof prediction>().promise);
        await act(async () => { jest.advanceTimersByTime(VISION_MAX_AGE_MS); });
        expect(screen.getByLabelText('Position add-on result')).toHaveTextContent('Last frame (stale)');
        fireEvent.click(screen.getByRole('button', { name: 'Stop capture' }));
        expect(screen.queryByLabelText('Reference lap position marker')).not.toBeInTheDocument();
        expect(screen.getByLabelText('Position add-on result')).not.toHaveTextContent('Reference local ΔXYZ: 2.000, 0.000, 1.000');
    });

    it.each(['reset', 'stream reset', 'game change', 'map change', 'reference change', 'seek', 'clock rewind'])(
        'discards pending position inference and resets memory after %s', async (condition) => {
        const pending = deferred<typeof prediction>();
        positionModel.detect.mockReturnValueOnce(pending.promise);
        const ref = React.createRef<TrackVisionHandle>();
        const view = render(<LiveTrackVision ref={ref} name="vision" />);
        await flush();
        telemetry(0.25, 2, 'acc', 100);
        await startCapture();
        expect(positionModel.detect).toHaveBeenCalledTimes(1);
        positionModel.resetHistory.mockClear();
        if (condition === 'reset') act(() => liveTelemetryStore.resetSession());
        if (condition === 'stream reset') act(() => liveTelemetryStore.beginStream());
        if (condition === 'game change') telemetry(0.25, 2, 'iracing');
        if (condition === 'map change') mapHandle.getCircuitMap.mockReturnValue({ id: 'next-map' });
        if (condition === 'reference change') mapHandle.getReferenceLap.mockReturnValue({ car: 'next-car' });
        if (condition === 'seek') fireEvent.seeking(view.container.querySelector('video')!);
        if (condition === 'clock rewind') telemetry(0.2, 2, 'acc', 90);
        await act(async () => { pending.resolve(prediction); });
        expect(ref.current!.getLatestDetection()!.position).toBeUndefined();
        expect(positionModel.resetHistory).toHaveBeenCalled();
    });

    it.each(['map change', 'reference change', 'missing references', 'stale telemetry', 'paused telemetry'])(
        'clears completed position history on %s before the next prediction', async (condition) => {
        render(<LiveTrackVision name="vision" />);
        await flush();
        telemetry();
        await startCapture();
        positionModel.resetHistory.mockClear();
        positionModel.detect.mockClear();
        if (condition === 'map change') mapHandle.getCircuitMap.mockReturnValue({ id: 'next-map' });
        if (condition === 'reference change') mapHandle.getReferenceLap.mockReturnValue({ car: 'next-car' });
        if (condition === 'missing references') mapHandle.getPositionReferences.mockReturnValue(null);
        if (condition === 'paused telemetry') telemetry(0.25, 3);
        const ticks = condition === 'stale telemetry' ? 3 : 1;
        for (let tick = 0; tick < ticks; tick++) await act(async () => { jest.advanceTimersByTime(200); });
        expect(positionModel.resetHistory).toHaveBeenCalled();
        if (condition === 'map change' || condition === 'reference change') {
            expect(positionModel.resetHistory.mock.invocationCallOrder[0]).toBeLessThan(positionModel.detect.mock.invocationCallOrder[0]);
        }
        mapHandle.getPositionReferences.mockReturnValue(references);
        telemetry();
        await act(async () => { jest.advanceTimersByTime(200); });
        expect(positionModel.detect).toHaveBeenCalled();
        expect(positionModel.resetHistory.mock.invocationCallOrder[0])
            .toBeLessThan(positionModel.detect.mock.invocationCallOrder[positionModel.detect.mock.calls.length - 1]);
    });

    it('clears position history when capture stops and restarts', async () => {
        render(<LiveTrackVision name="vision" />);
        await flush();
        telemetry();
        await startCapture();
        positionModel.resetHistory.mockClear();
        fireEvent.click(screen.getByRole('button', { name: 'Stop capture' }));
        expect(positionModel.resetHistory).toHaveBeenCalled();
        positionModel.resetHistory.mockClear();
        await startCapture();
        expect(positionModel.resetHistory).toHaveBeenCalled();
        expect(TrackPositionModel.load).toHaveBeenCalledTimes(1);
    });

    it('retries only position after its inference fails while segmentation continues', async () => {
        positionModel.detect.mockRejectedValueOnce(new Error('Position GPU lost'));
        const ref = React.createRef<TrackVisionHandle>();
        render(<LiveTrackVision ref={ref} name="vision" />);
        await flush();
        telemetry();
        await startCapture();
        expect(ref.current!.getLatestDetection()?.detections.segment).toEqual(detection);
        expect(ref.current!.getLatestDetection()?.position).toBeUndefined();
        expect(model.dispose).not.toHaveBeenCalled();
        expect(positionModel.dispose).toHaveBeenCalledTimes(1);
        expect(screen.getByText('Position GPU lost')).toBeInTheDocument();
        await act(async () => { jest.advanceTimersByTime(3000); });
        expect(TrackPositionModel.load).toHaveBeenCalledTimes(2);
        expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(1);
    });
});
