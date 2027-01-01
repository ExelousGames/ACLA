import trainingLabels from 'data/recorded-training-labels.json';
import { mockDrivingGpu } from './driving-gpu-test-model';
import React from 'react';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { liveTelemetryStore } from 'views/live-session/live-telemetry-store';
import AiDrivingTraining from './AiDrivingTraining';
import type { AcTrainingProgress } from './ac-training';
import type { TrainingAnnotation } from './RecordedTrainingRanges';
import { DrivingPolicy, emptyTrainingDocument } from './driving-policy';
import { DrivingDynamicsModel } from './driving-mpc';
import { DrivingTrainingLoop } from './driving-training-loop';
import { LiveDrivingVisionReader } from './live-driving-vision';
import { cloneConfig, DEFAULT_DRIVING_CONFIG, emptyRecordedSamplingWeights } from './driving-model-config';
import { DRIVING_PLAN_STATE_OUTPUTS, drivingPlanStepOutputCount } from './driving-plan-state';
import type { DrivingPolicyInput } from './driving-memory';
import { circuitMapFixture, trainingFixture, withFixtureVision } from './training-fixtures';
import { parseRecordedDrivingSession } from './recorded-driving-session';
import type { RecordedDrivingFrame, RecordedExtractionPosition, RecordedFrameViewerHandle } from './RecordedFrameViewer';
import { loadRecordedDrivingMaps } from './recorded-driving-maps';
import { RecordedDrivingEvaluation, type RecordedClipPlan } from './driving-recorded-evaluation';
import { recordedSamplingCategories as mockSamplingCategories } from './recorded-driving-balance';
import { archiveRecordedVisionFrame as mockArchiveRecordedVisionFrame } from './driving-recorded-input-archive';
import { createPreparedClipWriter as mockCreatePreparedClipWriter, forEachPreparedRecordedClip } from './driving-prepared-clips';
import { recordedPreparationKey, savePreparedRecordedSamples } from './driving-prepared-samples';

let mockFrames: RecordedDrivingFrame[] = [];
let mockExtract: RecordedFrameViewerHandle['extract'] | undefined;
let mockWaitForCancel = false;
let mockDecodedReplays = 0;
let mockWorkerLimits: number[] = [];
let mockTrainingReplays = 0;
let mockSelectedTrainingClips = 1;
const workingFolder = 'C:/recordings';
let mockWorkingFolder = workingFolder;

function mockIncludeRecordedContext(currents: RecordedDrivingFrame[]): RecordedDrivingFrame[] {
    if (currents.some(frame => frame.replayRole !== undefined)) return currents;
    const clips: RecordedDrivingFrame[][] = [];
    for (const frame of currents) {
        const clip = clips[clips.length - 1];
        const previous = clip?.[clip.length - 1];
        if (!previous || frame.startsRange || frame.session !== previous.session || frame.clipId !== previous.clipId) clips.push([frame]);
        else clip.push(frame);
    }
    return clips.flatMap(clip => {
        const frames = new Map<number, RecordedDrivingFrame>();
        for (const frame of clip) {
            const row = frame.telemetry!;
            frames.set(row.index, { ...frame, replayRole: 'origin' });
            for (let index = row.index - 3; index < row.index; index++) {
                const preceding = frame.session.rows[index];
                if (!preceding || preceding.segment !== row.segment || frames.has(index)) continue;
                const sameFrame = currents.find(source => source.session === frame.session && source.telemetry?.index === index);
                frames.set(index, { ...frame, vision: sameFrame ? sameFrame.vision : frame.vision,
                    telemetry: preceding, videoSeconds: preceding.timeSeconds, replayRole: 'history' });
            }
        }
        return Array.from(frames.values()).sort((a, b) => a.videoSeconds - b.videoSeconds)
            .map((frame, index) => ({ ...frame, startsRange: index === 0 }));
    });
}

function mockRecordingJobs() {
    const sessions = new Map<string, RecordedDrivingFrame[][]>();
    for (const frame of mockIncludeRecordedContext(mockFrames)) {
        const key = frame.recordingId ?? frame.session.id;
        const clips = sessions.get(key) ?? [];
        if (!clips.length || frame.startsRange) clips.push([]);
        clips[clips.length - 1].push(frame);
        sessions.set(key, clips);
    }
    return Array.from(sessions, ([key, clips]) => ({ key, clips }));
}

function mockClipRange(frames: RecordedDrivingFrame[]) {
    const first = frames[0];
    const start = first.clipStartSeconds ?? first.videoSeconds;
    // Most fixtures supply only the captured rows needed by the test's plan.
    const end = first.clipEndSeconds ?? Math.max(frames[frames.length - 1].videoSeconds, start + 5.1);
    return { start, end, labels: first.clipLabels, label: first.clipLabel };
}

const mockFindComponentRef = jest.fn();
jest.mock('contexts/OperationComponentRefContext', () => ({
    useOptionalOperationComponentRefDirectory: () => ({ findComponentRef: mockFindComponentRef }),
}));
jest.mock('./recorded-driving-maps', () => ({
    ...jest.requireActual('./recorded-driving-maps'), loadRecordedDrivingMaps: jest.fn(),
}));
jest.mock('./RecordedFrameViewer', () => {
    const React = require('react');
    return { __esModule: true, default: React.forwardRef((props: any, ref: any) => {
        const loaded = React.useRef(false);
        const waitForCancel = async (signal: AbortSignal) => {
            if (mockWaitForCancel && !signal.aborted) {
                await new Promise<void>((resolve) => signal.addEventListener('abort', () => resolve(), { once: true }));
            }
        };
        const extract: RecordedFrameViewerHandle['extract'] = async (openWriter, signal, onProgress, workerLimit = 1, sessionKeys) => {
            mockDecodedReplays++;
            mockWorkerLimits.push(workerLimit);
            const jobs = mockRecordingJobs().filter(({ key }) => !sessionKeys || sessionKeys.has(key));
            const totalFrames = jobs.flatMap(({ clips }) => clips.flat()).length;
            let processedFrames = 0;
            const workerCount = Math.min(workerLimit, jobs.length);
            const report = (completedRecordings: number) => onProgress?.({ completedRecordings, recordingCount: jobs.length,
                workerCount, workers: [], processedFrames, fraction: processedFrames / totalFrames });
            report(0);
            for (let index = 0; index < jobs.length; index++) {
                const output = await openWriter(index);
                const consumer = mockCreatePreparedClipWriter(output.append, () => !signal.aborted);
                for (const frames of jobs[index].clips) {
                    const first = frames[0];
                    const last = frames[frames.length - 1];
                    const { start: startSeconds, end: endSeconds } = mockClipRange(frames);
                    const clipId = `${first.clipId ?? first.session.id}/${startSeconds}/${endSeconds}`;
                    const rows = first.session.rows.filter(row => row.timeSeconds >= first.videoSeconds && row.timeSeconds <= last.videoSeconds);
                    await consumer.beginClip({ clipId, startSeconds, endSeconds, session: { ...first.session, rows },
                        recordingId: first.recordingId ?? first.session.id, recordingName: first.recordingName ?? 'Test recording',
                        sourceId: first.sourceId ?? first.session.id,
                        telemetrySourceId: first.telemetrySourceId ?? first.session.id, clipLabel: first.clipLabel,
                        clipLabels: first.clipLabels });
                    for (const frame of frames) {
                        if (signal.aborted) return;
                        await consumer.frame({ videoSampleTime: frame.videoSampleTime ?? frame.videoSeconds,
                            image: new Blob(['frame'], { type: 'image/webp' }),
                            vision: frame.vision && mockArchiveRecordedVisionFrame(frame.vision),
                            visionError: frame.visionError ?? (!frame.vision ? 'Recorded test frame has no vision.' : undefined) });
                        processedFrames++;
                        report(index);
                    }
                }
                if (signal.aborted) return;
                await output.finishRecording(await consumer.finish());
                report(index + 1);
            }
            await waitForCancel(signal);
        };
        const replay: RecordedFrameViewerHandle['replay'] = async (consume, signal, onProgress) => {
            mockTrainingReplays++;
            const frames = mockIncludeRecordedContext(mockFrames);
            let processedFrames = 0;
            for (const frame of frames) {
                if (signal.aborted) return;
                await consume(frame);
                onProgress?.({ recordingNumber: 1, recordingCount: 1, totalFrames: frames.length, processedFrames: ++processedFrames });
            }
            await waitForCancel(signal);
        };
        React.useImperativeHandle(ref, () => ({
            extract: mockExtract ?? extract,
            replay,
            extractionSelection: (annotation?: TrainingAnnotation) => {
                if (annotation) {
                    const key = annotation.sessionKey ?? annotation.id;
                    return { sessions: [key], excluded: [], onlySelected: true, annotations: new Map([[key, annotation.selection.ranges]]) };
                }
                const jobs = loaded.current && mockSelectedTrainingClips ? mockRecordingJobs() : [];
                return {
                    sessions: jobs.map(({ key }) => key), excluded: [],
                    annotations: new Map(jobs.map(({ key, clips }) => [key, clips.map(mockClipRange)])),
                };
            },
            countTrainingClips: () => mockSelectedTrainingClips,
            trainingClipLabels: () => Array.from(new Set(mockFrames.flatMap(({ clipLabels, clipLabel }) => mockSamplingCategories(clipLabels, clipLabel)))),
        }));
        return <>
            <button disabled={props.disabled} onClick={() => {
                loaded.current = false;
                props.onReplayReadyChange(false);
                props.onWorkingFolderChange?.(mockWorkingFolder);
            }}>Pick test working folder</button>
            <button disabled={props.disabled} onClick={() => props.onAnnotationSaved?.()}>Save test annotation</button>
            <button disabled={props.disabled} onClick={() => {
                loaded.current = true;
                props.onFrame(mockFrames[0]); props.onReplayReadyChange(mockSelectedTrainingClips > 0);
                props.onReplaySelectionChange?.();
            }}>Load test recording</button>
        </>;
    }) };
});
const flush = async (turns = 80) => {
    const { setImmediate } = jest.requireActual('timers');
    await act(async () => {
        // jsdom reads archived training samples through FileReader on the real event loop.
        for (let step = 0; step < turns; step++) await new Promise<void>((resolve) => setImmediate(resolve));
    });
};
let savedJson: string;
const trainingSeedKey = 'acla-ai-driving-recorded-training-seed';
const extractionWorkersKey = 'acla-ai-driving-extraction-workers';

function mockPreparedSampleStorage() {
    type Store = { metadata: unknown; batches: unknown[][] };
    let nextWriter = 0;
    const pending = new Map<string, { folder: string; key?: string; batches: unknown[][] }>();
    const stores = new Map<string, Store & { folder: string; key?: string }>();
    const file = (folder: string, key?: string) => JSON.stringify([folder, key]);
    window.preparedDrivingSamples = {
        selectWorkingFolder: jest.fn(async () => workingFolder),
        listSessions: jest.fn(async folder => Array.from(stores.values())
            .flatMap(store => store.folder === folder && store.key && store.key !== 'dataset' ? [store.key] : [])),
        begin: jest.fn(async (folder, key) => {
            const token = `writer-${++nextWriter}`;
            pending.set(token, { folder, key, batches: [] });
            return token;
        }),
        append: jest.fn(async (token, batch) => { pending.get(token)!.batches.push(batch); }),
        commit: jest.fn(async (token, metadata) => {
            const { folder, key, batches } = pending.get(token)!;
            stores.set(file(folder, key), { folder, key, metadata, batches });
            pending.delete(token);
        }),
        cancel: jest.fn(async (token) => { pending.delete(token); }),
        open: jest.fn(async (folder, key) => {
            const token = file(folder, key);
            const store = stores.get(token);
            return store ? { token, metadata: store.metadata, batchCount: store.batches.length } : null;
        }),
        read: jest.fn(async (token, batch) => stores.get(token)!.batches[batch]),
        close: jest.fn(async () => undefined),
    };
}

function mockValidationStorage() {
    let nextWriter = 0;
    const plans = new Map<string, RecordedClipPlan[]>();
    window.drivingValidationFiles = {
        begin: jest.fn(async () => {
            const token = `validation-${++nextWriter}`;
            plans.set(token, []);
            return token;
        }),
        append: jest.fn(async (token, _clipId, plan) => ({ offset: plans.get(token)!.push(plan) - 1, length: 1 })),
        finish: jest.fn(async token => {
            const path = `C:/models/test.${token}.json`;
            plans.set(path, plans.get(token)!);
            plans.delete(token);
            return path;
        }),
        abort: jest.fn(async token => { plans.delete(token); }),
        read: jest.fn(async (path, offset) => plans.get(path)![offset]),
    };
}

beforeEach(() => {
    jest.useFakeTimers(); mockDrivingGpu(); mockWaitForCancel = false;
    mockDecodedReplays = 0; mockWorkerLimits = []; mockTrainingReplays = 0; mockExtract = undefined;
    mockSelectedTrainingClips = 1; mockWorkingFolder = workingFolder;
    mockPreparedSampleStorage();
    mockValidationStorage();
    const fixture = trainingFixture(1000);
    const session = parseRecordedDrivingSession(Array.from({ length: 13 }, (_, index) => JSON.stringify({ ...fixture.live.currentTelemetry,
        Graphics_analyst_session_time: index / 10, Graphics_status: 2 })).join('\n'), 'acc');
    mockFrames = session.rows.slice(3).map((row) => ({ session, videoSeconds: row.timeSeconds,
        telemetry: row, vision: fixture.observation.vision }));
    jest.mocked(loadRecordedDrivingMaps).mockResolvedValue(new Map([['monza', fixture.circuitMap]]));
    const config = cloneConfig(); config.network.hiddenUnits = 2; config.network.cameraProjectionUnits = 2;
    config.recordedEpochCount = 1;
    config.actions.planTimesSeconds = [0];

    savedJson = JSON.stringify(emptyTrainingDocument(config));
    window.drivingModelFiles = { current: jest.fn(async () => 'C:/models/test.json'), choose: jest.fn(), select: jest.fn(),
        read: jest.fn(async () => savedJson), write: jest.fn(async (_path, json) => { savedJson = json; }) };
    window.virtualController = { connect: jest.fn(), apply: jest.fn(), disconnect: jest.fn(async () => undefined), installAccPreset: jest.fn() };
});
afterEach(async () => { await flush(); delete window.drivingModelFiles; delete window.virtualController;
    delete window.acSessionTraining;
    delete window.preparedDrivingSamples;
    delete window.drivingValidationFiles;
    localStorage.removeItem(trainingSeedKey); localStorage.removeItem(extractionWorkersKey);
    jest.restoreAllMocks(); jest.useRealTimers(); });

async function openRecordedTraining() {
    const view = render(<AiDrivingTraining onOpenLiveSession={() => undefined} />); await flush();
    expect(screen.getByRole('button', { name: 'Recorded session' })).toHaveAttribute('aria-expanded', 'true');
    fireEvent.click(screen.getByRole('button', { name: 'Pick test working folder' })); await flush();
    return view;
}

async function loadRecording() {
    const view = await openRecordedTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Load test recording' })); await flush();
    act(() => { jest.advanceTimersByTime(250); }); await flush();
    return view;
}

const extractionWorkers = () => screen.getByRole('combobox', { name: 'Extraction workers' });
const prepareSamplesButton = () => screen.getByRole('button', { name: 'Prepare samples' });
const evaluateClipsButton = () => screen.getByRole('button', { name: 'Evaluate clips' });
const trainingMethod = () => screen.getByRole('combobox', { name: 'Recorded training method' });
const trainingStages = () => within(screen.getByRole('region', { name: 'Training progress' })).getAllByRole('listitem');

const trainingLabelsTable = () => within(screen.getByRole('table', { name: 'Training samples by label' }));
const unspecifiedLabels = ['Unspecified corner type', 'Unspecified corner angle', 'Unspecified action'];
function trainingLabelCells(label: string) {
    const row = trainingLabelsTable().getAllByRole('row').find(row => within(row).queryByRole('rowheader', { name: label }))!;
    return within(row).getAllByRole('cell').map(cell => cell.textContent);
}
const trainingLabelCounts = (label: string) => trainingLabelCells(label).slice(0, 3);

async function advanceRecordedTurn(turns?: number) {
    act(() => { jest.advanceTimersByTime(1); });
    await flush(turns);
}

async function finishRecordedRun(turns?: number) {
    const stop = screen.getByRole<HTMLButtonElement>('button', { name: 'Stop replay' });
    await flush(turns);
    for (let yieldCount = 0; yieldCount < 40 && !stop.disabled; yieldCount++) {
        await advanceRecordedTurn(turns);
    }
    expect(stop).toBeDisabled();
}

async function evaluateClips(turns?: number) {
    fireEvent.click(evaluateClipsButton());
    await finishRecordedRun(turns);
    expect(screen.getByText(/Clip evaluation complete/)).toBeInTheDocument();
}

async function prepareRecording(turns?: number) {
    const start = prepareSamplesButton();
    expect(start).toBeEnabled();
    fireEvent.click(start);
    await flush(turns ?? 500);
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.getByText(/Recorded clips prepared/)).toBeInTheDocument();
}

async function loadPreparedRecording(turns?: number) {
    const view = await loadRecording();
    await prepareRecording(turns);
    return view;
}

function recordedManeuverClip(clipLabel: string, frameCount: number, steering: number | ((index: number) => number),
    clipEndSeconds?: number): RecordedDrivingFrame[] {
    const { session: source, vision } = mockFrames[0];
    const session = parseRecordedDrivingSession(Array.from({ length: frameCount + 3 }, (_, index) => JSON.stringify({
        ...source.rows[0].sample, Graphics_analyst_session_time: index / 10,
        Graphics_normalized_car_position: 0.1 + index * 0.0075,
        Physics_steer_angle: typeof steering === 'number' ? steering : steering(Math.max(0, index - 3)),
    })).join('\n'), 'acc');
    return session.rows.slice(3).map((row, index) => ({
        session, recordingId: session.id, telemetrySourceId: session.id, clipId: session.id, clipLabel,
        startsRange: index === 0, videoSeconds: row.timeSeconds, telemetry: row, vision, clipEndSeconds,
    }));
}

function expectConsecutiveInput(input: DrivingPolicyInput, intervalMs = 100) {
    const time = Math.round(input.recurrent!.capturedAt);
    expect(input.history.map(frame => Math.round(frame.capturedAt)))
        .toEqual([time - intervalMs * 3, time - intervalMs * 2, time - intervalMs]);
}

async function openAutomaticTraining() {
    const document = JSON.parse(savedJson);
    document.configuration.actions.planTimesSeconds = DEFAULT_DRIVING_CONFIG.actions.planTimesSeconds;
    savedJson = JSON.stringify(document);
    const fixture = trainingFixture(Date.now());
    const map = { ...fixture.circuitMap, game: 'ac' as const };
    const live = { ...fixture.live, game: 'ac' as const };
    const frame = (age: number) => ({ capturedAt: Date.now() - age, telemetry: { ...live, receivedAt: Date.now() - age },
        vision: fixture.observation.vision, timing: undefined });
    jest.spyOn(liveTelemetryStore, 'getSnapshot').mockReturnValue(live);
    jest.spyOn(LiveDrivingVisionReader.prototype, 'read').mockImplementation(() => frame(0));
    jest.spyOn(LiveDrivingVisionReader.prototype, 'getHistory').mockImplementation(() => [60, 40, 20].map(frame));
    mockFindComponentRef.mockImplementation(name => name === 'visualization:live-trajectory-map' ? { current: { getCircuitMap: () => map } } : null);
    jest.mocked(loadRecordedDrivingMaps).mockResolvedValue(new Map([['monza', map]]));
    let progress!: (data: AcTrainingProgress) => void;
    let complete!: (item: TrainingAnnotation) => void;
    let cancel!: (reason: Error) => void;
    const api = window.acSessionTraining = {
        chooseFolder: jest.fn(), install: jest.fn(), acknowledge: jest.fn(), finish: jest.fn(),
        start: jest.fn(() => new Promise<TrainingAnnotation>((resolve, reject) => { complete = resolve; cancel = reject; })),
        cancel: jest.fn(async () => cancel(new Error('Cancelled'))),
        onProgress: (listener: typeof progress) => { progress = listener; return jest.fn(); },
    };
    const drive = jest.spyOn(DrivingTrainingLoop.prototype, 'start');
    const button = (name: string) => screen.getByRole('button', { name });
    await openRecordedTraining();
    fireEvent.click(button('AC training'));
    fireEvent.click(button('AI control'));
    fireEvent.click(button('Connect wheel')); await flush();
    return { button, api, drive, progress, complete: (item: TrainingAnnotation) => complete(item) };
}

it('cancels automatic AC training on Escape while waiting for the first live plan', async () => {
    const { button, api, drive } = await openAutomaticTraining();
    jest.mocked(LiveDrivingVisionReader.prototype.getHistory).mockReturnValue([]);
    fireEvent.click(button('Start automatic training')); await flush();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('AI');
    fireEvent.keyDown(window, { key: 'Escape' }); await flush();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('No driver');
    expect(button('Start automatic training')).toBeEnabled();
    expect(drive).toHaveBeenCalledTimes(1);
    expect(api.start).not.toHaveBeenCalled();
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
});

async function startAutomaticCheckpoint() {
    const { button, api, drive, progress, complete } = await openAutomaticTraining();
    mockFrames = recordedManeuverClip('Straight', 112, 0.15);
    mockFrames[0].session.game = 'ac';
    const annotation: TrainingAnnotation = {
        id: 'capture', sessionKey: mockFrames[0].session.id, name: 'drive.mp4.training-ranges.json',
        videoUrl: 'acla-training-media://recording/drive.mp4', telemetryUrl: 'acla-training-media://recording/drive.jsonl',
        selection: { version: 2, game: 'ac', videoFileName: 'drive.mp4', telemetryFileName: 'drive.jsonl',
            ranges: [{ start: 0, end: 11.4, labels: { cornerType: 'Straight' } }] },
    };
    const train = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    let release!: () => void, fail!: (reason: Error) => void;
    const pending = new Promise<void>((resolve, reject) => { release = resolve; fail = reject; });
    const write = jest.mocked(window.drivingModelFiles!.write).mockImplementationOnce(async (_, json) => {
        await pending;
        savedJson = json;
    });
    fireEvent.change(screen.getByRole('spinbutton', { name: 'Exploration duration (seconds)' }), { target: { value: '12' } });
    fireEvent.click(button('Start automatic training')); await flush();
    expect(api.start).toHaveBeenCalledWith(workingFolder, 12);
    expect(drive).toHaveBeenCalledWith(expect.objectContaining({ steps: 0 }), 'random');
    act(() => progress({ phase: 'exporting', frames: 115, message: 'Encoding' })); await flush();
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith({ throttle: 0, brake: 0, steering: 0 });
    act(() => complete(annotation));
    for (let turn = 0; turn < 40 && !write.mock.calls.length; turn++) await advanceRecordedTurn(400);
    expect(write).toHaveBeenCalledTimes(1);
    expect(train.mock.calls.flatMap(([batch]) => batch.map(({ plan }) => plan.length))).toContain(51);
    expect(drive).toHaveBeenCalledTimes(1);
    expect(button('Recorded session')).toBeDisabled();
    return { button, api, drive, write, release, fail };
}

it('reloads the saved AC checkpoint and explores again with the updated model', async () => {
    const { button, api, drive, write, release } = await startAutomaticCheckpoint();
    release();
    for (let turn = 0; turn < 40 && api.start.mock.calls.length < 2; turn++) await advanceRecordedTurn(400);
    const { steps } = JSON.parse(savedJson).model;
    expect(steps).toBeGreaterThan(0);
    expect(drive).toHaveBeenNthCalledWith(2, expect.objectContaining({ steps }), 'random');
    const lastRead = jest.mocked(window.drivingModelFiles!.read).mock.invocationCallOrder.at(-1)!;
    expect(lastRead).toBeGreaterThan(write.mock.invocationCallOrder[0]);
    expect(lastRead).toBeGreaterThan(jest.mocked(window.drivingValidationFiles!.finish).mock.invocationCallOrder[0]);
    expect(lastRead).toBeLessThan(drive.mock.invocationCallOrder[1]);
    expect(api.start).toHaveBeenNthCalledWith(2, workingFolder, 12);
    fireEvent.click(button('Stop automatic training')); await flush();
    expect(api.cancel).toHaveBeenCalledTimes(1);
    expect(button('Recorded session')).toBeEnabled();
});

it.each(['stop', 'save failure'])('never resumes automatic AC driving after %s during a checkpoint write', async outcome => {
    const { button, api, drive, release, fail } = await startAutomaticCheckpoint();
    if (outcome === 'stop') {
        fireEvent.click(button('Stop automatic training'));
        release();
    } else fail(new Error('Disk full.'));
    await advanceRecordedTurn(400);
    expect(drive).toHaveBeenCalledTimes(1);
    expect(api.start).toHaveBeenCalledTimes(1);
    expect(screen.queryAllByText(/Disk full/)).toHaveLength(outcome === 'stop' ? 0 : 1);
    expect(button('Recorded session')).toBeEnabled();
});

it('counts selected training clips without a model or frame replay', async () => {
    window.drivingModelFiles!.current = jest.fn(async () => null);
    mockSelectedTrainingClips = 27;
    const initializeGpu = jest.spyOn(DrivingPolicy.prototype, 'initializeGpu');
    await loadRecording();
    expect(screen.getByRole('button', { name: 'Start' })).toBeDisabled();
    expect(prepareSamplesButton()).toBeEnabled();
    expect(evaluateClipsButton()).toBeDisabled();
    const count = screen.getByRole('button', { name: 'Count training clips' });
    const status = () => screen.getByRole('status', { name: 'Training clip count' });
    expect(count).toBeEnabled();
    fireEvent.click(count);
    expect(status()).toHaveTextContent('27 training clips selected.');

    mockSelectedTrainingClips = 1;
    fireEvent.click(screen.getByRole('button', { name: 'Load test recording' }));
    expect(screen.queryByText('27 training clips selected.')).not.toBeInTheDocument();
    fireEvent.click(count);
    expect(status()).toHaveTextContent('1 training clip selected.');

    mockSelectedTrainingClips = 0;
    fireEvent.click(screen.getByRole('button', { name: 'Load test recording' }));
    expect(count).toBeEnabled();
    fireEvent.click(count);
    expect(status()).toHaveTextContent('0 training clips selected.');
    expect(mockDecodedReplays).toBe(0);
    expect(initializeGpu).not.toHaveBeenCalled();
    expect(window.drivingModelFiles!.read).not.toHaveBeenCalled();
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
});

it('prepares, trains with QR-SAC and evaluates a local recording after one Start click', async () => {
    const trainQrSac = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    const predict = jest.spyOn(DrivingPolicy.prototype, 'predictRecordedPlanAsync');
    const storage = window.preparedDrivingSamples!;
    const validation = window.drivingValidationFiles!;
    const write = jest.mocked(window.drivingModelFiles!.write);
    mockFrames = [...mockFrames, ...recordedManeuverClip('Hairpin', 4, 0.5), ...recordedManeuverClip('Warmup', 4, 0.25)];
    const view = await loadRecording();
    const trainingSection = within(screen.getByRole('region', { name: 'Training' }));
    expect(screen.queryByRole('button', { name: 'Connect wheel' })).not.toBeInTheDocument();
    expect(trainingMethod()).toHaveValue('qr-sac');
    expect(within(trainingMethod()).getByRole('option', { name: 'Imitation learning' })).toHaveValue('direct-imitation');
    expect(within(trainingMethod()).getByRole('option', { name: 'Combined plan and per-step IQL' })).toHaveValue('iql');
    const start = trainingSection.getByRole('button', { name: 'Start' });
    expect(start).toBeEnabled();
    expect(screen.queryByRole('checkbox', { name: 'Prepare training samples' })).not.toBeInTheDocument();
    const stages = trainingStages();
    expect(stages).toHaveLength(4);
    ['Extract telemetry and frames', 'Prepare training data', 'Train model', 'Evaluate held-out clips'].forEach((title, index) => {
        expect(stages[index]).toHaveTextContent(title);
        expect(stages[index]).toHaveTextContent('Waiting');
    });

    fireEvent.click(start);
    expect(start).toBeDisabled();
    expect(trainingMethod()).toBeDisabled();
    await flush(500);
    expect(trainingSection.getByRole('progressbar', { name: 'Training sample preparation progress' }))
        .toHaveAttribute('aria-valuetext', 'Aligning and ranking training plans by category…');
    expect(stages[0]).toHaveTextContent('Complete · 100%');
    expect(stages[1]).toHaveAttribute('aria-current', 'step');
    expect(stages[1]).toHaveTextContent('33%');
    expect(stages[2]).toHaveTextContent('Waiting');
    expect(stages[0]).toHaveTextContent('3 sessions extracted · 0 sessions reused');
    expect(storage.commit).toHaveBeenCalledTimes(4);
    expect(trainQrSac).not.toHaveBeenCalled();
    expect(predict).not.toHaveBeenCalled();

    await finishRecordedRun();
    expect(mockDecodedReplays).toBe(1);
    // The blank recording can be held out because Hairpin and Warmup together cover all three unspecified labels.
    expect(JSON.parse(savedJson)).toMatchObject({ algorithm: 'qr-sac', model: { steps: 2 } });
    expect(trainingLabelCounts('Hairpin')).toEqual(['1', '1', '1']);
    expect(trainingLabelCounts('Warmup')).toEqual(['1', '1', '1']);
    expect(trainingLabelCounts('Unspecified corner type')).toEqual(['1', '1', '1']);
    expect(trainingLabelCounts('Unspecified corner angle')).toEqual(['2', '2', '2']);
    expect(trainingLabelCounts('Unspecified action')).toEqual(['1', '1', '1']);
    expect(screen.getByText(/Checkpoint saved.*Clip evaluation complete/)).toBeInTheDocument();
    stages.forEach(stage => expect(stage).toHaveTextContent('Complete · 100%'));
    expect(stages[3]).toHaveTextContent(/plans? compared/);
    expect(trainQrSac).toHaveBeenCalledTimes(1);
    expect(write).toHaveBeenCalledTimes(1);
    expect(predict).toHaveBeenCalled();
    const order = [trainQrSac, write, predict].map(mock => mock.mock.invocationCallOrder[0]);
    expect(order).toEqual([...order].sort((left, right) => left - right));
    expect(screen.getByRole('heading', { name: 'Clip evaluation' })).toBeInTheDocument();
    expect(validation.begin).toHaveBeenCalledWith('C:/models/test.json');
    expect(validation.append).toHaveBeenCalledTimes(predict.mock.calls.length);
    expect(validation.finish).toHaveBeenCalledWith('validation-1', expect.objectContaining({
        algorithm: 'qr-sac', modelSteps: 2, summary: expect.stringContaining('Clip evaluation complete'),
    }));
    expect(screen.getByRole('region', { name: 'Clip evaluation' })).toHaveTextContent('C:/models/test.validation-1.json');
    const balance = screen.getByRole('region', { name: 'Label balance' });
    expect(balance).toHaveTextContent('Warning');
    const groups = trainingLabelsTable().getAllByRole('rowgroup');
    for (const [title, expected] of Object.entries({
        'Corner type': [...trainingLabels.cornerType, 'Unspecified corner type'],
        'Corner angle': [...trainingLabels.cornerAngle, 'Unspecified corner angle'],
        Action: [...trainingLabels.action, 'Unspecified action'],
        'Sample rank': Array.from({ length: 10 }, (_, index) => `Rank ${index + 1}`),
    })) {
        const group = groups.find(group => within(group).queryByText(title));
        expect(group).toBeDefined();
        const labels = within(group!).getAllByRole('rowheader').map(row => row.textContent).filter(text => text !== title);
        expect(labels.sort()).toEqual([...expected].sort());
    }
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();

    const trained = savedJson;
    write.mockClear();
    predict.mockClear();
    await evaluateClips();
    expect(validation.begin).toHaveBeenNthCalledWith(2, 'C:/models/test.json');
    expect(validation.finish).toHaveBeenNthCalledWith(2, 'validation-2', expect.any(Object));
    expect(validation.abort).not.toHaveBeenCalled();
    expect(screen.getByRole('region', { name: 'Clip evaluation' })).toHaveTextContent('C:/models/test.validation-2.json');
    stages.slice(0, 3).forEach(stage => expect(stage).toHaveTextContent('Skipped'));
    expect(stages[3]).toHaveTextContent('Complete · 100%');
    expect(mockDecodedReplays).toBe(1);
    expect(predict).toHaveBeenCalled();
    expect(write).not.toHaveBeenCalled();
    expect(savedJson).toBe(trained);
    expect(balance).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Load test recording' }));
    expect(screen.queryByRole('region', { name: 'Label balance' })).not.toBeInTheDocument();
    stages.forEach(stage => expect(stage).toHaveTextContent('Waiting'));
    fireEvent.change(screen.getByLabelText('Driving caution'), { target: { value: '73' } }); await flush();
    expect(JSON.parse(savedJson).configuration.aggression).toBe(73);
    fireEvent.keyDown(window, { key: 'Escape' }); await flush();
    expect(window.virtualController!.connect).not.toHaveBeenCalled();
    expect(window.virtualController!.apply).not.toHaveBeenCalled();
    view.unmount(); await flush();
    expect(window.virtualController!.apply).not.toHaveBeenCalled();
});

it('archives recorded frames, telemetry, segmentation and depth without reading live inputs or opening a driving model', async () => {
    const readLive = jest.spyOn(LiveDrivingVisionReader.prototype, 'read');
    const trainBatch = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    const initializeGpu = jest.spyOn(DrivingPolicy.prototype, 'initializeGpu');
    const predict = jest.spyOn(DrivingPolicy.prototype, 'predictRecordedPlanAsync');
    const storage = window.preparedDrivingSamples!;
    window.drivingModelFiles!.current = jest.fn(async () => null);
    mockFrames = [...mockFrames, ...recordedManeuverClip('Hairpin', 4, 0.5)];
    await loadRecording();
    jest.mocked(loadRecordedDrivingMaps).mockClear();
    expect(mockDecodedReplays).toBe(0);
    await prepareRecording();
    const stages = trainingStages();
    expect(stages[0]).toHaveTextContent('2 sessions extracted · 0 sessions reused');
    expect(stages[1]).toHaveTextContent('Clips and evaluation split saved');
    stages.slice(2).forEach(stage => expect(stage).toHaveTextContent('Skipped'));

    const keys = mockRecordingJobs().map(({ key }) => key);
    expect(jest.mocked(storage.begin).mock.calls).toEqual([...keys, 'dataset'].map(key => [workingFolder, key]));
    expect(await storage.listSessions(workingFolder)).toEqual(keys);
    expect(storage.commit).toHaveBeenCalledTimes(3);
    const imageEntries = jest.mocked(storage.append).mock.calls.flatMap(([, batch]) => batch)
        .filter((entry) => (entry as { type?: string }).type === 'image/webp');
    expect(imageEntries).toHaveLength(20);
    expect(imageEntries).toEqual(Array.from({ length: 20 }, () => ({ type: 'image/webp', bytes: expect.any(ArrayBuffer) })));
    const clips: { frames: number; rows: number; partitions: Set<string> }[] = [];
    await forEachPreparedRecordedClip(workingFolder, async (clip, frames, partitionAt) => {
        let count = 0;
        for await (const frame of frames) {
            expect(frame.vision?.classNames).toEqual(mockFrames[0].vision!.classNames);
            count++;
        }
        clips.push({ frames: count, rows: clip.session.rows.length,
            partitions: new Set([partitionAt(clip.startSeconds), partitionAt(clip.endSeconds)]) });
    }, () => true);
    expect(clips).toEqual([{ frames: 13, rows: 13, partitions: new Set(['train', 'validation']) },
        { frames: 7, rows: 7, partitions: new Set(['train']) }]);
    expect(screen.getByText('20 frames across 2 prepared clips.')).toBeInTheDocument();
    expect(trainBatch).not.toHaveBeenCalled();
    expect(readLive).not.toHaveBeenCalled();
    expect(mockTrainingReplays).toBe(0);
    expect(initializeGpu).not.toHaveBeenCalled();
    expect(predict).not.toHaveBeenCalled();
    expect(loadRecordedDrivingMaps).not.toHaveBeenCalled();
    expect(window.drivingModelFiles!.read).not.toHaveBeenCalled();
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
});

it('saves the extraction limit locally and applies it without an open model', async () => {
    window.drivingModelFiles!.current = jest.fn(async () => null);
    localStorage.setItem(extractionWorkersKey, '2.5');
    mockFrames = [4, 5, 6, 7].flatMap(count => recordedManeuverClip('Warmup', count, 0.15));
    const view = await loadRecording();
    const workers = extractionWorkers();
    expect(workers).toBeEnabled();
    expect(workers).toHaveValue('2');
    expect(within(workers).getAllByRole('option')).toHaveLength(8);
    fireEvent.change(workers, { target: { value: '3' } });
    expect(localStorage.getItem(extractionWorkersKey)).toBe('3');
    view.unmount(); await flush();

    await loadRecording();
    expect(extractionWorkers()).toHaveValue('3');
    await prepareRecording();
    expect(mockWorkerLimits).toEqual([3]);
    expect(extractionWorkers()).toBeEnabled();
    fireEvent.change(extractionWorkers(), { target: { value: '1' } });
    mockFrames.push(...recordedManeuverClip('Warmup', 8, 0.15));
    await prepareRecording();
    expect(mockWorkerLimits).toEqual([3, 1]);
    expect(trainingStages()[0]).toHaveTextContent('1 session extracted · 4 sessions reused');
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
});

it.each(['stop', 'failure'])('shows separate worker progress during extraction and after a %s', async reason => {
    const position: RecordedExtractionPosition = {
        completedRecordings: 0, recordingCount: 2, workerCount: 2, fraction: 0.5, processedFrames: 4,
        workers: [
            { workerNumber: 1, recordingNumber: 1, recordingName: 'Monza', processedFrames: 1, fraction: 0.25, status: 'extracting' },
            { workerNumber: 2, recordingNumber: 2, recordingName: 'Spa', processedFrames: 3, fraction: 0.75, status: 'extracting' },
        ],
    };
    let fail!: () => void;
    mockExtract = async (_, signal, report) => {
        report?.(position);
        await new Promise<void>((resolve, reject) => {
            signal.addEventListener('abort', () => resolve(), { once: true });
            fail = () => {
                report?.({ ...position, workers: [position.workers[0], { ...position.workers[1], status: 'failed' }] });
                reject(new Error('Could not read Spa'));
            };
        });
    };
    await loadRecording();
    fireEvent.click(prepareSamplesButton()); await flush();
    const extraction = within(trainingStages()[0]);
    const first = extraction.getByRole('group', { name: 'Worker 1' });
    const second = extraction.getByRole('group', { name: 'Worker 2' });
    expect(first).toHaveTextContent('Recording 1 · Monza');
    expect(second).toHaveTextContent('Recording 2 · Spa');
    expect(first).toHaveTextContent('1 frame');
    expect(second).toHaveTextContent('3 frames');
    expect(within(first).getByRole('progressbar', { name: 'Worker 1 progress' })).toHaveAttribute('value', '0.25');
    expect(within(second).getByRole('progressbar', { name: 'Worker 2 progress' })).toHaveAttribute('value', '0.75');
    expect(extraction.getByRole('progressbar', { name: 'Training sample preparation progress' })).toHaveAttribute('value', '0.5');

    if (reason === 'stop') fireEvent.click(screen.getByRole('button', { name: 'Stop replay' }));
    else act(() => fail());
    await flush();
    expect(first).toHaveTextContent('Stopped · 25%');
    expect(second).toHaveTextContent(reason === 'stop' ? 'Stopped · 75%' : 'Failed · 75%');
});

it('preserves a finished session when stopping the next file and resumes with only the unfinished session', async () => {
    mockFrames = [...mockFrames, ...recordedManeuverClip('Hairpin', 4, 0.5)];
    const [first, second] = mockRecordingJobs();
    const storage = window.preparedDrivingSamples!;
    const append = jest.mocked(storage.append);
    const saveBatch = append.getMockImplementation()!;
    let release!: () => void;
    const paused = new Promise<void>(resolve => { release = resolve; });
    append.mockImplementation(async (token, batch) => {
        if ((batch[0] as RecordedDrivingFrame).recordingId === second.key) await paused;
        await saveBatch(token, batch);
    });
    await loadRecording();
    fireEvent.click(prepareSamplesButton()); await flush(500);
    const stages = trainingStages();
    expect(stages[0]).toHaveAttribute('aria-current', 'step');
    expect(stages[0]).toHaveTextContent('1 / 2 recordings complete');
    expect(stages[1]).toHaveTextContent('Waiting');
    expect(extractionWorkers()).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Stop replay' }));
    release(); await flush();
    expect(stages[0]).toHaveTextContent('Stopped');
    stages.slice(1).forEach(stage => expect(stage).toHaveTextContent('Skipped'));
    expect(storage.commit).toHaveBeenCalledTimes(1);
    expect(storage.cancel).toHaveBeenCalledTimes(1);
    expect(await storage.listSessions(workingFolder)).toEqual([first.key]);
    expect(extractionWorkers()).toBeEnabled();

    jest.mocked(storage.begin).mockClear();
    await prepareRecording();
    expect(jest.mocked(storage.begin).mock.calls).toEqual([[workingFolder, second.key], [workingFolder, 'dataset']]);
    expect(stages[0]).toHaveTextContent('1 session extracted · 1 session reused');
    expect(await storage.listSessions(workingFolder)).toEqual([first.key, second.key]);
});

it('retries a failed split save without decoding completed recordings again', async () => {
    mockFrames = [...mockFrames, ...recordedManeuverClip('Hairpin', 4, 0.5)];
    const storage = window.preparedDrivingSamples!;
    const commit = jest.mocked(storage.commit);
    const save = commit.getMockImplementation()!;
    commit.mockImplementationOnce(save).mockImplementationOnce(save).mockRejectedValueOnce(new Error('Split file unavailable'));
    await loadRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await finishRecordedRun();
    expect(screen.getByRole('alert')).toHaveTextContent('Split file unavailable');
    const stages = trainingStages();
    expect(stages[0]).toHaveTextContent('Complete · 100%');
    expect(stages[1]).toHaveTextContent('Failed');
    stages.slice(2).forEach(stage => expect(stage).toHaveTextContent('Skipped'));
    expect(await storage.listSessions(workingFolder)).toHaveLength(2);
    expect(storage.cancel).toHaveBeenCalledWith(commit.mock.calls[2][0]);
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();

    let release!: () => void;
    const paused = new Promise<void>(resolve => { release = resolve; });
    commit.mockImplementationOnce(async (...args) => { await paused; await save(...args); });
    fireEvent.click(prepareSamplesButton()); await flush(500);
    expect(stages[0]).toHaveTextContent('Using saved clips · 2 sessions reused');
    expect(stages[1]).toHaveAttribute('aria-current', 'step');
    expect(stages[1]).toHaveTextContent('Splitting recorded clips into training and evaluation data');
    release(); await flush();
    expect(stages[1]).toHaveTextContent('Clips and evaluation split saved');
    expect(mockDecodedReplays).toBe(1);
});

it('refreshes changed labels and keeps other sessions even when their source files are absent', async () => {
    const storage = window.preparedDrivingSamples!;
    const begin = jest.mocked(storage.begin);
    const train = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    await loadRecording();
    const start = async () => {
        train.mockClear();
        begin.mockClear();
        fireEvent.click(screen.getByRole('button', { name: 'Start' })); await finishRecordedRun();
        expect(screen.queryByRole('alert')).not.toBeInTheDocument();
        expect(train).toHaveBeenCalled();
        return begin.mock.calls.map(([, key]) => key);
    };
    const first = mockFrames[0].session.id;
    expect(await start()).toEqual([first, 'dataset']);
    expect(trainingStages()[0]).toHaveTextContent('1 session extracted · 0 sessions reused');
    expect(await start()).toEqual([]);
    expect(trainingStages()[0]).toHaveTextContent('Using saved clips · 1 session reused');
    expect(mockDecodedReplays).toBe(1);
    expect(storage.commit).toHaveBeenCalledTimes(2);

    const added = recordedManeuverClip('Hairpin', 4, 0.5);
    const second = added[0].session.id;
    mockFrames.push(...added);
    fireEvent.click(screen.getByRole('button', { name: 'Load test recording' }));
    expect(await start()).toEqual([second, 'dataset']);
    expect(trainingStages()[0]).toHaveTextContent('1 session extracted · 1 session reused');
    expect(screen.getByText('20 frames across 2 prepared clips.')).toBeInTheDocument();
    expect(mockDecodedReplays).toBe(2);

    // Only the newer source is still available. The first session should remain in the dataset.
    const clipLabels = { cornerType: 'Chicane', action: 'Traffic' };
    mockFrames = added.map(frame => ({ ...frame, clipLabel: undefined, clipLabels }));
    fireEvent.click(screen.getByRole('button', { name: 'Save test annotation' }));
    expect(await start()).toEqual([second, 'dataset']);
    expect(trainingStages()[0]).toHaveTextContent('1 session extracted · 1 session reused');
    expect(mockDecodedReplays).toBe(3);
    expect(await storage.listSessions(workingFolder)).toEqual([first, second]);
    const clips: [string, RecordedDrivingFrame['clipLabels']][] = [];
    await forEachPreparedRecordedClip(workingFolder, async clip => { clips.push([clip.recordingId, clip.clipLabels]); }, () => true);
    expect(clips).toEqual([[first, undefined], [second, clipLabels]]);
    expect(await start()).toEqual([]);
});

it('rebuilds the split on request and reuses it after reopening', async () => {
    const trainBatch = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    const storage = window.preparedDrivingSamples!;
    mockFrames = [...mockFrames, ...recordedManeuverClip('Hairpin', 4, 0.5)];
    const view = await loadPreparedRecording();
    await prepareRecording();
    expect(mockDecodedReplays).toBe(1);
    expect(storage.commit).toHaveBeenCalledTimes(4);
    expect(trainBatch).not.toHaveBeenCalled();

    view.unmount(); await flush();
    await openRecordedTraining();
    const reopenedTrain = screen.getByRole('button', { name: 'Start' });
    expect(reopenedTrain).toBeEnabled();
    fireEvent.click(reopenedTrain); await finishRecordedRun();

    expect(trainBatch).toHaveBeenCalled();
    expect(screen.getByText(/Recorded plan training complete/)).toBeInTheDocument();
    expect(mockDecodedReplays).toBe(1);
    expect(storage.commit).toHaveBeenCalledTimes(4);
    expect(storage.open).toHaveBeenCalledWith(workingFolder, 'dataset');
    expect(trainingStages()[0]).toHaveTextContent('Using saved clips · 2 sessions reused');
    expect(storage.read).toHaveBeenCalled();
});

it('requires prepared clips in the selected folder and reuses them after changing model settings', async () => {
    const trainBatch = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    mockFrames = [...mockFrames, ...recordedManeuverClip('Hairpin', 4, 0.5)];
    await loadPreparedRecording();
    mockWorkingFolder = 'C:/other-recordings';
    fireEvent.click(screen.getByRole('button', { name: 'Pick test working folder' }));
    await flush();
    const missingClipsStart = screen.getByRole('button', { name: 'Start' });
    expect(missingClipsStart).toBeDisabled();
    expect(window.preparedDrivingSamples!.listSessions).toHaveBeenCalledWith(mockWorkingFolder);
    expect(trainBatch).not.toHaveBeenCalled();

    mockWorkingFolder = workingFolder;
    fireEvent.click(screen.getByRole('button', { name: 'Pick test working folder' }));
    await flush();
    const aggression = screen.getByRole<HTMLInputElement>('slider', { name: 'Driving caution' });
    fireEvent.change(aggression, { target: { value: '73' } }); await flush();
    expect(aggression).toHaveAccessibleDescription(/Braking or applying throttle while steering incurs 73% of the maximum penalty/);
    expect(JSON.parse(savedJson).configuration.aggression).toBe(73);
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await finishRecordedRun();
    expect(window.preparedDrivingSamples!.open).toHaveBeenCalledWith(workingFolder, 'dataset');
    expect(trainBatch).toHaveBeenCalled();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(mockDecodedReplays).toBe(1);
    expect(window.preparedDrivingSamples!.commit).toHaveBeenCalledTimes(3);
});

it('does not start QR-SAC training if saving prepared samples fails', async () => {
    const trainQrSac = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    const storage = window.preparedDrivingSamples!;
    jest.mocked(storage.commit).mockRejectedValueOnce(new Error('Test sample save failure'));
    await loadRecording();

    const train = screen.getByRole('button', { name: 'Start' });
    fireEvent.click(train); await finishRecordedRun();
    expect(screen.getByRole('alert')).toHaveTextContent('Test sample save failure');
    expect(trainingStages()[0]).toHaveTextContent('Failed');
    expect(trainingStages()[1]).toHaveTextContent('Skipped');
    expect(trainingStages()[2]).toHaveTextContent('Skipped');
    expect(storage.cancel).toHaveBeenCalledWith(jest.mocked(storage.commit).mock.calls[0][0]);
    expect(trainQrSac).not.toHaveBeenCalled();
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
    expect(train).toBeEnabled();
});

it('trains measured steps at 100 ms origins and reuses them from prepared footage', async () => {
    const document = JSON.parse(savedJson);
    document.configuration.actions.planTimesSeconds = DEFAULT_DRIVING_CONFIG.actions.planTimesSeconds;
    savedJson = JSON.stringify(document);
    const training = recordedManeuverClip('Warmup', 68, (index) => index / 100);
    for (let index = 0; index < 3; index++) training[index] = { ...training[index], vision: undefined };
    // A separate complete Warmup leaves the training timeline intact.
    mockFrames = [...training, ...recordedManeuverClip('Warmup', 53, 0), ...recordedManeuverClip('Chicane', 4, -0.5)];
    const trainQrSac = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    const predict = jest.spyOn(DrivingPolicy.prototype, 'predictRecordedPlanAsync');
    const view = await loadPreparedRecording(400);
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await finishRecordedRun(400);

    expect(screen.getByText(/Recorded plan training complete/)).toBeInTheDocument();
    const readPlans = () => trainQrSac.mock.calls.flatMap(([batch]) => batch).map(({ input, plan }) => {
        expectConsecutiveInput(input);
        return { start: Math.round(input.recurrent!.capturedAt), targets: plan?.map(({ step, action }) => ({ step, action })) };
    }).sort((left, right) => left.start - right.start);
    const plans = readPlans();
    const warmup = plans.filter(({ targets }) => targets[0].action.steering > 0);
    expect(trainingLabelCounts('Warmup')).toEqual(['1', '12', '12']);
    expect(warmup.map(({ start, targets }) => [start, targets.length]))
        .toEqual([...Array.from({ length: 11 }, (_, tick) => [900 + tick * 100, 51]), [2000, 50]]);
    for (const { start, targets } of warmup) {
        expect(targets.map(({ step }) => step)).toEqual(Array.from({ length: targets.length }, (_, step) => step));
        targets.forEach(({ step, action }) => expect(action.steering).toBeCloseTo((start - 200) / 10000 + step / 100));
    }

    const validation = window.drivingValidationFiles!;
    const start = screen.getByRole('combobox', { name: 'Plan start' });
    const options = within(start).getAllByRole<HTMLOptionElement>('option');
    expect(options.length).toBeGreaterThan(1);
    expect(validation.read).toHaveBeenCalledTimes(1);
    expect(validation.read).toHaveBeenCalledWith('C:/models/test.validation-1.json', 0, 1);
    fireEvent.change(start, { target: { value: options[1].value } }); await flush();
    expect(validation.read).toHaveBeenCalledTimes(2);
    expect(validation.read).toHaveBeenLastCalledWith('C:/models/test.validation-1.json', 1, 1);
    expect(screen.getByRole('img', { name: 'Pedal (%)' })).toBeInTheDocument();

    view.unmount(); await flush();
    await openRecordedTraining();
    trainQrSac.mockClear();
    predict.mockClear();
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await finishRecordedRun(400);
    expect(screen.getByText(/Recorded plan training complete/)).toBeInTheDocument();
    expect(readPlans()).toEqual(plans);
    expect(mockDecodedReplays).toBe(1);
    for (const [input] of predict.mock.calls) expectConsecutiveInput(input);
    expect(predict).toHaveBeenCalled();
});

it('fills missing telemetry ticks in a full training plan without inventing camera inputs', async () => {
    const document = JSON.parse(savedJson);
    document.configuration.actions.planTimesSeconds = DEFAULT_DRIVING_CONFIG.actions.planTimesSeconds;
    document.configuration.learning.discount = 0.64;
    savedJson = JSON.stringify(document);
    const missing = new Set([2, 46, 47]);
    const training = recordedManeuverClip('Warmup', 56, tick => tick / 100).filter(({ telemetry }, tick) => {
        if (missing.has(tick)) return false;
        const pedal = (tick - 2) / 64;
        telemetry!.sample = { ...telemetry!.sample, Physics_gas: Math.max(0, pedal), Physics_brake: Math.max(0, -pedal),
            Physics_speed_kmh: 80 + tick, Physics_local_velocity_y: 20 + tick / 4 };
        return true;
    });
    // Remove both halves of the recorded pairs, keeping the source row indices contiguous.
    const { session } = training[0];
    session.rows = session.rows.filter(row => !missing.has(row.index - 3));
    session.rows.forEach((row, index) => { row.index = index; });
    mockFrames = [...training, ...recordedManeuverClip('Warmup', 53, 0), ...recordedManeuverClip('Chicane', 4, -0.5)];
    const train = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    await loadPreparedRecording(400);
    const beginArchive = jest.mocked(window.preparedDrivingSamples!.begin);
    beginArchive.mockClear();
    fireEvent.click(screen.getByRole('button', { name: 'Start' }));
    await finishRecordedRun(400);

    expect(mockDecodedReplays).toBe(1);
    expect(beginArchive).not.toHaveBeenCalled();
    const samples = train.mock.calls.flatMap(([batch]) => batch).filter(({ plan }) => plan[0].action.steering > 0);
    const { plan, stepRewards, stepDiscounts, reward } = samples.find(({ input }) => input.recurrent!.capturedAt === 300)!;
    expect(plan.length).toBe(51);
    expect(stepRewards).toHaveLength(51);
    expect(stepDiscounts).toHaveLength(51);
    expect(reward).toBeCloseTo(stepRewards.reduce((sum, value, step) => sum + value * 0.8 ** step, 0));
    plan.forEach(({ step, action, speedKmh, localVelocity }, index) => {
        const tick = index + 1;
        expect(step).toBe(index);
        expect(stepDiscounts[step]).toBeCloseTo(step === 50 ? 0 : 0.8);
        // Tick 2 is the coasting midpoint. The later gap spans three intervals.
        const t = (tick - 45) / 3;
        const expected = tick === 46 || tick === 47 ? 45 + 3 * t * t * (3 - 2 * t) : tick;
        expect(action.pedal).toBeCloseTo((expected - 2) / 64, 5);
        expect(action.steering).toBeCloseTo(expected / 100, 5);
        expect(speedKmh).toBeCloseTo(80 + expected, 5);
        expect(localVelocity[1]).toBeCloseTo(20 + expected / 4, 5);
    });
    const times = session.rows.map(row => Math.round(row.timeSeconds * 1000));
    expect(samples.some(({ input }) => input.recurrent!.capturedAt > 500)).toBe(true);
    for (const { input } of samples) {
        const origin = times.indexOf(Math.round(input.recurrent!.capturedAt));
        expect(origin).toBeGreaterThanOrEqual(3);
        expect(input.history.map(row => Math.round(row.capturedAt))).toEqual(times.slice(origin - 3, origin));
    }
});

it('graphs the saved model’s full action plan against a held-out clip', async () => {
    const configuration = JSON.parse(savedJson).configuration;
    configuration.actions.planTimesSeconds = [0, 0.1];
    const { observation } = trainingFixture();
    const initial = new DrivingPolicy(observation.context, observation.features.length, () => 0.25, withFixtureVision(configuration)).checkpoint();
    initial.model.steps = 10;
    savedJson = JSON.stringify(initial);
    const training = recordedManeuverClip('Hairpin', 12, 0.9);
    const holdout = recordedManeuverClip('Hairpin', 4, 0.4);
    holdout[0].session.rows.forEach((row, index) => {
        row.sample = { ...row.sample, Graphics_player_car_id: 4,
            Graphics_car_id: [4, ...Array<number>(59).fill(-1)],
            Graphics_car_coordinates: [{ x: 100, y: index * 2.5, z: 5 }, ...Array(59).fill({ x: 0, y: 0, z: 0 })],
            Physics_heading: 0, Physics_pitch: 0, Physics_roll: 0, Physics_speed_kmh: 90 };
    });
    mockFrames = [...training, ...holdout, ...recordedManeuverClip('Hairpin', 10, 0.6)];
    const predict = jest.spyOn(DrivingPolicy.prototype, 'predictRecordedPlanAsync').mockImplementation(async function (this: DrivingPolicy) {
        expect(this.steps).toBe(10);
        return this.recordedForecastTimes.map((timeSeconds, step) => ({ timeSeconds,
            action: { pedal: step === 0 ? 0.3 : -0.5, steering: step === 0 ? 0.4 : -0.2, gear: 1 },
            speedKmh: step === 0 ? 90 : 75, localVelocity: [0, step === 0 ? 25 : 20, 0],
        }));
    });
    const consume = jest.spyOn(RecordedDrivingEvaluation.prototype, 'consume');
    const train = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    await loadPreparedRecording();

    await evaluateClips();
    expect(mockDecodedReplays).toBe(1);
    expect(predict).toHaveBeenCalled();
    expect(train).not.toHaveBeenCalled();
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
    const clip = screen.getByRole('combobox', { name: 'Clip' });
    const hairpin = within(clip).getByRole<HTMLOptionElement>('option', { name: /Hairpin/ });
    fireEvent.change(clip, { target: { value: hairpin.value } }); await flush();
    const validation = window.drivingValidationFiles!;
    expect(validation.append).toHaveBeenCalledWith('validation-1', hairpin.value, expect.objectContaining({
        steps: [
            expect.objectContaining({ timeSeconds: 0.1 }),
            expect.objectContaining({ timeSeconds: 0.2, predicted: expect.objectContaining({ speedKmh: 75 }),
                recorded: expect.objectContaining({ speedKmh: 90 }) }),
        ],
    }));
    expect(validation.finish).toHaveBeenCalledWith('validation-1', expect.objectContaining({
        forecastTimes: [0.1, 0.2], modelSteps: 10,
        metrics: expect.objectContaining({
            planCount: predict.mock.calls.length, clipCount: 1,
            meanAbsoluteDifference: expect.objectContaining({ speedKmh: 7.5 }),
        }),
        clips: expect.arrayContaining([expect.objectContaining({ id: hairpin.value, label: 'Hairpin' })]),
    }));
    for (const name of ['Pedal (%)', 'Steering (%)', 'Speed (km/h)']) {
        expect(screen.getByRole('img', { name })).toBeInTheDocument();
    }
    const velocityGraph = screen.getByRole('img', { name: 'Local XY trajectory (m)' });
    expect(velocityGraph).toHaveTextContent('Kestrel X 0 · Y 4.5 m at 0.2 s');
    fireEvent.click(screen.getByText('Action plan values'));
    const table = within(screen.getByRole('table', { name: 'Forecast and recorded values by step' }));
    const planRows = table.getAllByRole('rowheader');
    expect(planRows.map((row) => row.textContent)).toEqual(['0.1', '0.2']);
    const lateStep = within(table.getByRole('row', { name: /^0\.2 / }));
    expect(lateStep.getAllByRole('cell').map((cell) => cell.textContent)).toEqual([
        '-50', '-20', '75', '0', '20', '0', 'Forward', '30', '40', '90', '0', '25', '0',
    ]);
    const hairpinTargets = consume.mock.calls.find(([, targets, origin]) => origin.title.includes('Hairpin') && targets.length === 2)?.[1];
    expect(hairpinTargets?.[1]).toMatchObject({ step: 1, pedal: 0.3, steering: 0.4, speedKmh: 90 });
    expect(hairpinTargets?.[1].trajectoryLocalVelocity?.[1]).toBeCloseTo(25);
    expect(screen.getByText(/Mean absolute error across those plans is 40\.0 percentage points for pedal, 30\.0 percentage points for steering, and 7\.5 km\/h for speed/))
        .toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Load test recording' }));
    expect(screen.queryByRole('img', { name: 'Pedal (%)' })).not.toBeInTheDocument();
});

it('keeps the trained checkpoint if automatic evaluation is canceled and reuses the prepared split for a retry', async () => {
    mockFrames = [...mockFrames, ...recordedManeuverClip('Hairpin', 4, 0.5), ...recordedManeuverClip('Warmup', 6, 0.25)];
    await loadPreparedRecording();
    const write = jest.mocked(window.drivingModelFiles!.write);
    const runPrediction = DrivingPolicy.prototype.predictRecordedPlanAsync;
    let releasePrediction!: () => void;
    const pendingPrediction = new Promise<void>((resolve) => { releasePrediction = resolve; });
    const predict = jest.spyOn(DrivingPolicy.prototype, 'predictRecordedPlanAsync').mockImplementationOnce(async function (this: DrivingPolicy, input) {
        await pendingPrediction;
        return runPrediction.call(this, input);
    });
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await flush();
    await advanceRecordedTurn();
    await advanceRecordedTurn();
    expect(predict).toHaveBeenCalledTimes(1);
    expect(write).toHaveBeenCalledTimes(1);
    const trained = savedJson;
    expect(JSON.parse(trained).model.steps).toBe(2);
    const stages = trainingStages();
    expect(stages[0]).toHaveTextContent('Using saved clips');
    expect(stages[2]).toHaveTextContent('Complete · 100%');
    expect(stages[3]).toHaveAttribute('aria-current', 'step');
    expect(within(stages[3]).getByRole('progressbar', { name: 'Clip evaluation progress' })).toHaveAttribute('value', '0.5');
    write.mockClear();
    expect(evaluateClipsButton()).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Start' })).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Stop replay' }));
    releasePrediction(); await flush();
    expect(stages[3]).toHaveTextContent('Stopped · 50%');
    expect(stages[3]).not.toHaveAttribute('aria-current');
    expect(screen.queryByText(/Clip evaluation complete/)).not.toBeInTheDocument();
    expect(screen.queryByRole('img', { name: 'Pedal (%)' })).not.toBeInTheDocument();
    const validation = window.drivingValidationFiles!;
    expect(validation.abort).toHaveBeenCalledWith('validation-1');
    expect(validation.finish).not.toHaveBeenCalled();

    await evaluateClips();
    expect(validation.finish).toHaveBeenCalledWith('validation-2', expect.any(Object));
    expect(mockDecodedReplays).toBe(1);
    expect(write).not.toHaveBeenCalled();
    expect(savedJson).toBe(trained);
});

it('aborts a failed validation write and allows retry without retraining the saved checkpoint', async () => {
    mockFrames = [...mockFrames, ...recordedManeuverClip('Hairpin', 4, 0.5), ...recordedManeuverClip('Warmup', 4, 0.25)];
    const validation = window.drivingValidationFiles!;
    jest.mocked(validation.append).mockRejectedValueOnce(new Error('Validation disk full'));
    await loadRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await finishRecordedRun();

    expect(screen.getByRole('alert')).toHaveTextContent('Could not save validation results. Validation disk full');
    expect(screen.getByText(/Checkpoint saved.*Clip evaluation failed/)).toBeInTheDocument();
    expect(screen.queryByRole('region', { name: 'Clip evaluation' })).not.toBeInTheDocument();
    expect(validation.abort).toHaveBeenCalledWith('validation-1');
    expect(validation.finish).not.toHaveBeenCalled();
    const trained = savedJson;
    await evaluateClips();
    expect(validation.finish).toHaveBeenCalledWith('validation-2', expect.any(Object));
    expect(window.drivingModelFiles!.write).toHaveBeenCalledTimes(1);
    expect(savedJson).toBe(trained);
});

it('trains on complete maneuvers in every epoch and saves completed checkpoints', async () => {
    const configuration = JSON.parse(savedJson).configuration;
    configuration.recordedEpochCount = 2;
    configuration.recordedBatchSize = 3;
    configuration.actions.planTimesSeconds = [0, 0.1, 0.2];
    const { observation } = trainingFixture();
    const config = withFixtureVision(configuration);
    const initial = new DrivingPolicy(observation.context, observation.features.length, () => 0.25, config).checkpoint();
    const dynamics = new DrivingDynamicsModel(config);
    expect(dynamics.observe(observation, { pedal: 0.3, steering: 0.15, gear: 1 }, observation, 0.5, 0.1)).toBe(true);
    initial.model.dynamics = dynamics.checkpoint();
    initial.model.steps = 7;
    initial.model.criticPretrainingSteps = 2;
    savedJson = JSON.stringify(initial);
    const trainQrSac = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    const trainingSteering = (index: number) => 0.15 + index * 0.01;
    mockFrames = [4, 5, 6, 7, 8, 9].flatMap(count => recordedManeuverClip('Warmup', count, trainingSteering));
    const predict = jest.spyOn(DrivingPolicy.prototype, 'predictRecordedPlanAsync');
    await loadPreparedRecording();

    const trainingSection = within(screen.getByRole('region', { name: 'Training' }));
    const train = trainingSection.getByRole('button', { name: 'Start' });
    expect(train).toBeEnabled();

    fireEvent.click(train);
    expect(train).toBeDisabled();
    await finishRecordedRun();

    expect(await screen.findByText(/Recorded plan training complete/)).toBeInTheDocument();
    expect(mockDecodedReplays).toBe(1);
    const batchSizes = trainQrSac.mock.calls.map(([batch]) => batch.length);
    expect(batchSizes.length).toBeGreaterThan(2);
    expect(batchSizes.every(size => size > 0 && size <= configuration.recordedBatchSize)).toBe(true);
    expect(batchSizes.slice(0, batchSizes.length / 2)).toEqual(batchSizes.slice(batchSizes.length / 2));
    const transitions = trainQrSac.mock.calls.flatMap(([batch]) => batch);
    expect(transitions.every(({ plan }) => plan.every(({ action }) => action.pedal === 0.3 && action.steering < 0.31))).toBe(true);
    const maneuvers = within(trainingSection.getByLabelText('Recorded maneuvers'));
    expect(maneuvers.getByText('Training samples').nextElementSibling).toHaveTextContent(String(transitions.length / 2));
    for (const { input, plan } of transitions) {
        expect(plan.map(({ step }) => step)).toEqual([0, 1, 2]);
        const originIndex = Math.round((input.recurrent!.capturedAt - 300) / 100);
        expectConsecutiveInput(input);
        expect(plan.map(({ action }) => action.steering)).toEqual([1, 2, 3].map(offset => trainingSteering(originIndex + offset)));
    }
    expect(predict).toHaveBeenCalled();
    const write = jest.mocked(window.drivingModelFiles!.write);
    expect(write.mock.calls.map(([, json]) => JSON.parse(json).model.steps)).toEqual([
        initial.model.steps + transitions.length / 2,
        initial.model.steps + transitions.length,
    ]);
    const trained = JSON.parse(savedJson).model;
    expect(trained.steps).toBe(initial.model.steps + transitions.length);
    expect(trained.criticPretrainingSteps).toBe(initial.model.criticPretrainingSteps);
    expect(trained.dynamics).toEqual(initial.model.dynamics);
    const planStride = drivingPlanStepOutputCount(configuration);
    const controlCount = configuration.actions.outputs.length;
    const separateOutputRows = (weights: number[][]) => weights.filter((_, row) =>
        row % planStride >= controlCount || row === weights.length - 1);
    expect(separateOutputRows(trained.outputWeights)).toEqual(separateOutputRows(initial.model.outputWeights));
    expect(trained.recordedCriticWeights).toEqual(initial.model.recordedCriticWeights);
    const firstCheckpoint = JSON.parse(write.mock.calls[0][1]).model;
    expect(firstCheckpoint.outputWeights).not.toEqual(initial.model.outputWeights);
    expect(trained.outputWeights).not.toEqual(firstCheckpoint.outputWeights);
    expect(trained.sac).not.toEqual(initial.model.sac);
    expect(window.virtualController!.connect).not.toHaveBeenCalled();
    expect(window.virtualController!.apply).not.toHaveBeenCalled();

    expect(train).toBeEnabled();
});

it('trains overlapping full recorded plans through neutral gear shifts', async () => {
    const document = JSON.parse(savedJson);
    document.configuration.actions.planTimesSeconds = [...DEFAULT_DRIVING_CONFIG.actions.planTimesSeconds];
    savedJson = JSON.stringify(document);
    // ACC gear values: reverse is 0, neutral is 1, and first gear is 2.
    const gears = [2, 1, 3, 2, 1, 0, 1, 2, ...Array<number>(43).fill(2), 1, 3];
    mockFrames = [...recordedManeuverClip('Warmup', gears.length, 0.2), ...recordedManeuverClip('Warmup', 4, 0.1),
        ...recordedManeuverClip('Chicane', 4, -0.1)];
    mockFrames.forEach(({ telemetry }, index) => {
        if (index < gears.length) telemetry!.sample = { ...telemetry!.sample, Physics_gear: gears[index] };
    });
    const trainQrSac = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    await loadPreparedRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Start' }));
    await finishRecordedRun();

    expect(await screen.findByText(/Recorded plan training complete/)).toBeInTheDocument();
    const plans = trainQrSac.mock.calls.flatMap(([batch]) => batch).filter(({ plan }) => plan.length === 51)
        .sort((a, b) => a.input.recurrent!.capturedAt - b.input.recurrent!.capturedAt);
    expect(plans.map(({ input }) => Math.round(input.recurrent!.capturedAt))).toEqual([300, 400]);
    const directions = gears.map((_, frame) => frame === 5 || frame === 6 ? -1 : 1);
    plans.forEach(({ plan }, origin) => {
        expect(plan.map(({ step }) => step)).toEqual(Array.from({ length: 51 }, (_, step) => step));
        expect(plan.map(({ action }) => action.gear)).toEqual(directions.slice(origin + 1, origin + 52));
    });
    expect(JSON.parse(savedJson).model.recordedMotionWeights).toHaveLength(51 * DRIVING_PLAN_STATE_OUTPUTS);
    fireEvent.click(screen.getByText('Action plan values'));
    const values = screen.getByRole('table', { name: 'Forecast and recorded values by step' });
    const planSteps = within(values).getAllByRole('rowheader');
    expect(planSteps).toHaveLength(51);
    expect(planSteps[50]).toHaveTextContent('5.1');
});

it('reopens an old recorded checkpoint for retraining and evaluates after the new plan is saved', async () => {
    const { observation } = trainingFixture();
    const config = withFixtureVision(JSON.parse(savedJson).configuration);
    const legacy = new DrivingPolicy(observation.context, observation.features.length, () => 0.25, config).checkpoint();
    legacy.algorithm = 'direct-imitation';
    legacy.model.steps = 10;
    legacy.model.recordedPlanWeights = Array.from({ length: 4 * legacy.model.outputWeights.length },
        (_, row) => legacy.model.outputWeights[row % legacy.model.outputWeights.length].slice());
    const original = savedJson = JSON.stringify(legacy);
    mockFrames = [...mockFrames, ...recordedManeuverClip('Hairpin', 4, 0.5), ...recordedManeuverClip('Warmup', 4, 0.25)];
    const predict = jest.spyOn(DrivingPolicy.prototype, 'predictRecordedPlanAsync');
    await loadPreparedRecording();

    expect(evaluateClipsButton()).toBeDisabled();
    expect(screen.getByText(/uses the old recorded plan head/)).toBeInTheDocument();
    expect(savedJson).toBe(original);
    expect(predict).not.toHaveBeenCalled();
    const train = screen.getByRole('button', { name: 'Start' });
    fireEvent.click(train);
    await finishRecordedRun();

    expect(screen.getByText(/Checkpoint saved.*Clip evaluation complete/)).toBeInTheDocument();
    expect(evaluateClipsButton()).toBeEnabled();
    expect(predict).toHaveBeenCalled();
    expect(JSON.parse(savedJson).model.recordedMotionWeights).toHaveLength(DRIVING_PLAN_STATE_OUTPUTS);
});

it('saves sampling weights and trains only on the weighted labels', async () => {
    const document = JSON.parse(savedJson);
    document.configuration.actions.planTimesSeconds = [0, 0.1, 0.2];
    savedJson = JSON.stringify(document);
    const trainQrSac = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    const training = recordedManeuverClip('Hairpin', 28, 0.5).map((frame, index) => {
        if (index >= 10) return { ...frame, startsRange: index === 10, clipLabel: undefined,
            clipLabels: { cornerType: 'Hairpin', cornerAngle: 'Constant radius corner', action: 'Traffic' } };
        frame.telemetry!.sample = { ...frame.telemetry!.sample, Physics_steer_angle: 0.15 };
        return { ...frame, clipLabel: 'Warmup', clipId: `${frame.clipId}-warmup` };
    });
    mockFrames = [...training, ...recordedManeuverClip('Chicane', 6, -0.5)];
    await loadPreparedRecording();
    const train = screen.getByRole('button', { name: 'Start' });
    const saveWeights = screen.getByRole('button', { name: 'Save sampling weights' });
    fireEvent.change(screen.getByRole('spinbutton', { name: 'Warmup (×)' }), { target: { value: '0' } });
    fireEvent.change(screen.getByRole('spinbutton', { name: 'Chicane (×)' }), { target: { value: '0' } });
    fireEvent.change(screen.getByRole('spinbutton', { name: 'Hairpin (×)' }), { target: { value: '4' } });
    expect(train).toBeDisabled();
    expect(saveWeights).toBeEnabled();

    fireEvent.click(saveWeights); await flush();
    expect(JSON.parse(savedJson).configuration.recordedSamplingWeights).toMatchObject({ Warmup: 0, Hairpin: 4 });
    expect(train).toBeEnabled();
    fireEvent.click(train); await finishRecordedRun();

    expect(await screen.findByText(/Recorded plan training complete/)).toBeInTheDocument();
    const trainSteering = trainQrSac.mock.calls.flatMap(([batch]) => batch.map(({ plan }) => plan[0].action.steering));
    expect(trainSteering.length).toBeGreaterThan(0);
    expect(new Set(trainSteering)).toEqual(new Set([0.5]));
    expect(trainingLabelCounts('Warmup')).toEqual(['1', '1', '0']);
    expect(trainingLabelCounts('Hairpin')).toEqual(['1', '1', '1']);
    expect(trainingLabelCounts('Constant radius corner')).toEqual(['1', '1', '1']);
    expect(trainingLabelCounts('Traffic')).toEqual(['1', '1', '1']);
    // The three labels describe one plan. Warmup and Chicane each have zero weight.
    expect(trainingLabelCells('Chicane')).toEqual(['1', '1', '0', 'Excluded']);
    expect(trainingLabelCells('Unspecified corner type')).toEqual(['1', '1', '0', 'Filtered']);
    expect(trainingLabelCells('Unspecified corner angle')).toEqual(['2', '2', '0', 'Filtered']);
    expect(trainingLabelCells('Unspecified action')).toEqual(['1', '1', '0', 'Filtered']);
    expect(screen.getByRole('region', { name: 'Label balance' })).toHaveTextContent('3 clips · 3 samples · 1 eligible');
});

it('restores the saved model when QR-SAC training stops after its first batch', async () => {
    const configuration = JSON.parse(savedJson).configuration;
    configuration.recordedBatchSize = 1;
    configuration.actions.planTimesSeconds = [0, 0.1, 0.2];
    const { observation } = trainingFixture();
    const initial = new DrivingPolicy(observation.context, observation.features.length, () => 0.25, withFixtureVision(configuration)).checkpoint();
    savedJson = JSON.stringify(initial);
    const trainBatch = DrivingPolicy.prototype.trainRecordedQrSacAsync;
    let releaseBatch!: () => void;
    const pendingBatch = new Promise<void>((resolve) => { releaseBatch = resolve; });
    let attemptedBatches = 0;
    const fit = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync').mockImplementation(async function (
        this: DrivingPolicy, ...args
    ) {
        if (++attemptedBatches === 2) await pendingBatch;
        return trainBatch.apply(this, args);
    });
    mockFrames = [4, 5, 6].flatMap(count => recordedManeuverClip('Warmup', count, 0.15));
    await loadPreparedRecording();

    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await flush();
    await advanceRecordedTurn();
    await advanceRecordedTurn();
    expect(fit).toHaveBeenCalledTimes(2);
    expect(screen.getByRole('progressbar', { name: 'Recorded plan training progress' }).getAttribute('aria-valuetext'))
        .toMatch(/Training recorded plans with QR-SAC.*Epoch 1 of 1 · 1 \/ \d+ batches completed/);
    fireEvent.click(screen.getByRole('button', { name: 'Stop replay' }));
    releaseBatch(); await flush();

    expect(screen.queryByRole('progressbar', { name: 'Recorded plan training progress' })).not.toBeInTheDocument();
    expect(fit).toHaveBeenCalledTimes(2);
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Save model' })); await flush();
    expect(window.drivingModelFiles!.write).toHaveBeenCalledTimes(1);
    expect(JSON.parse(savedJson).model).toEqual(initial.model);
});

it('trains on short and complete windows and predicts the full plan on short holdouts', async () => {
    const document = JSON.parse(savedJson);
    document.configuration.actions.planTimesSeconds = [0, 0.1, 0.2, 0.3];
    document.configuration.recordedSamplingWeights = { ...emptyRecordedSamplingWeights(), Warmup: 50, Chicane: 50,
        'Unspecified corner type': 1, 'Unspecified corner angle': 1, 'Unspecified action': 1 };
    savedJson = JSON.stringify(document);
    mockFrames = [
        ...recordedManeuverClip('Warmup', 5, 0.15, 5.1),
        ...recordedManeuverClip('Chicane', 4, 0.75, 0.6),
        ...recordedManeuverClip('Hairpin', 3, 0.5, 0.5),
        ...recordedManeuverClip('Hairpin', 3, 0.5, 0.5),
    ];
    const trainQrSac = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    const consume = jest.spyOn(RecordedDrivingEvaluation.prototype, 'consume');
    await loadPreparedRecording();
    const partitions = new Map();
    await forEachPreparedRecordedClip(workingFolder, async (clip, _frames, partitionAt) => {
        partitions.set(clip.clipLabel, partitionAt(clip.startSeconds));
    }, () => true);
    expect(partitions).toEqual(new Map([['Warmup', 'train'], ['Chicane', 'train'], ['Hairpin', 'validation']]));

    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await finishRecordedRun();

    expect(await screen.findByText(/Recorded plan training complete/)).toBeInTheDocument();
    expect(screen.getByRole('region', { name: 'Label balance' })).not.toHaveTextContent('Warning');
    expect(trainingLabelCounts('Warmup')).toEqual(['1', '1', '1']);
    expect(trainingLabelCounts('Chicane')).toEqual(['1', '1', '1']);
    expect(trainingLabelCounts('Hairpin')).toEqual(['1', '1', '0']);
    const training = trainQrSac.mock.calls.flatMap(([batch]) => batch.map(({ plan }) => ({
        steering: plan[0].action.steering, steps: plan.map(({ step }) => step),
    })));
    expect(training).toHaveLength(2);
    expect(training).toEqual(expect.arrayContaining([
        { steering: 0.15, steps: [0, 1, 2, 3] }, { steering: 0.75, steps: [0, 1, 2] },
    ]));
    expect(screen.getByText(/Clip evaluation complete.*held-out clips cover only part of the forecast horizon/)).toBeInTheDocument();
    expect(screen.getByText(/Evaluated 3 of 6 prepared maneuver labels.*No evaluation plans for Unspecified corner type, Warmup, Chicane.*Only partial plans for Unspecified corner angle, Unspecified action, Hairpin/))
        .toBeInTheDocument();
    expect(consume.mock.calls.map(([, targets]) => targets.map(({ step }) => step))).toEqual([[0, 1]]);
    const options = within(screen.getByRole('combobox', { name: 'Clip' }));
    expect(options.getByRole('option', { name: /Hairpin/ })).toBeInTheDocument();
    expect(options.queryByRole('option', { name: /Warmup/ })).not.toBeInTheDocument();
    const start = screen.getByRole('combobox', { name: 'Plan start' });
    const starts = within(start).getAllByRole<HTMLOptionElement>('option');
    expect(starts.map((option) => option.textContent)).toEqual(['0.3 s']);
    fireEvent.click(screen.getByText('Action plan values'));
    const table = within(screen.getByRole('table', { name: 'Forecast and recorded values by step' }));
    expect(table.getAllByRole('rowheader').map((row) => row.textContent)).toEqual(['0.1', '0.2', '0.3', '0.4']);
    const finalCells = within(table.getByRole('row', { name: /^0\.4 / })).getAllByRole('cell');
    expect(finalCells[0]).not.toHaveTextContent('—');
    expect(finalCells.slice(7).map((cell) => cell.textContent)).toEqual(Array(6).fill('—'));
});

it('trains the measured prefix from one short clip and saves a 51-step head', async () => {
    const document = JSON.parse(savedJson);
    document.configuration.actions.planTimesSeconds = DEFAULT_DRIVING_CONFIG.actions.planTimesSeconds;
    savedJson = JSON.stringify(document);
    mockFrames = recordedManeuverClip('Warmup', 5, 0.15, 0.7);
    const trainQrSac = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    await loadRecording();

    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await finishRecordedRun();

    expect(screen.getByText(/Recorded plan training complete.*No separate held-out samples fit/)).toBeInTheDocument();
    expect(trainingStages()[3]).toHaveTextContent(/Skipped.*No held-out plans available/);
    expect(window.drivingValidationFiles!.begin).not.toHaveBeenCalled();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(trainQrSac.mock.calls.flatMap(([batch]) => batch.map(({ plan }) => plan.map(({ step }) => step)))).toEqual([[0, 1, 2, 3]]);
    expect(window.drivingModelFiles!.write).toHaveBeenCalledTimes(1);
    const checkpoint = JSON.parse(savedJson);
    expect(checkpoint.configuration.actions.planTimesSeconds).toEqual(DEFAULT_DRIVING_CONFIG.actions.planTimesSeconds);
    expect(checkpoint.model.recordedMotionWeights).toHaveLength(51 * DRIVING_PLAN_STATE_OUTPUTS);
    const samples = within(screen.getByLabelText('Recorded maneuvers'));
    expect(samples.getByText('Training samples').nextElementSibling).toHaveTextContent('1');
    expect(samples.getByText('Samples with full forecast coverage').nextElementSibling).toHaveTextContent('0');
});

it('trains on controls and motion from two different measured demonstrations', async () => {
    const document = JSON.parse(savedJson);
    document.configuration.actions.planTimesSeconds = DEFAULT_DRIVING_CONFIG.actions.planTimesSeconds;
    savedJson = JSON.stringify(document);
    const maneuver = (holdsBrake: boolean) => recordedManeuverClip(holdsBrake ? 'Warmup' : 'Recover off track', 4, 0.15)
        .map((frame, index) => {
            const brake = index < 2 || (holdsBrake && index === 2) ? 0.7 : 0;
            const speed = !holdsBrake && index === 3 ? 4 : 30;
            frame.telemetry!.sample = { ...frame.telemetry!.sample, Physics_brake: brake, Physics_gas: brake ? 0 : 0.2,
                Physics_local_velocity_y: speed, Physics_speed_kmh: speed * 3.6 };
            return frame;
        });
    mockFrames = [...maneuver(false), ...maneuver(true)];
    const trainQrSac = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    await loadRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Start' }));
    await finishRecordedRun();

    const transitions = trainQrSac.mock.calls.flatMap(([batch]) => batch);
    expect(transitions).toHaveLength(2);
    const [early, held] = transitions.sort((a, b) => b.plan[1].action.pedal - a.plan[1].action.pedal);
    expect(early.plan.map(({ action }) => action.pedal)).toEqual([-0.7, 0.2, 0.2]);
    expect(held.plan.map(({ action }) => action.pedal)).toEqual([-0.7, -0.7, 0.2]);
    expect(early.plan.map(({ speedKmh }) => speedKmh)).toEqual([108, 108, 14.4]);
    expect(held.plan.map(({ speedKmh }) => speedKmh)).toEqual([108, 108, 108]);
});

it('reuses measured targets in a legacy prepared archive for QR-SAC training', async () => {
    const document = JSON.parse(savedJson);
    const config = document.configuration;
    config.actions.planTimesSeconds = [0];
    savedJson = JSON.stringify(document);
    const { vision, ...observation } = trainingFixture().observation;
    const archived = mockArchiveRecordedVisionFrame(vision);
    const frames = Array.from({ length: 5 }, (_, index) => ({
        recordingId: 'short-recording', sourceId: 'short-recording', videoSeconds: 1 + index / 10,
        telemetryIndex: index, startsRange: index === 0, historyOnly: false, vision: archived,
        observation: { ...observation, capturedAt: 1000 + index * 100, measuredAt: 1000 + index * 100 },
    }));
    await savePreparedRecordedSamples(workingFolder, recordedPreparationKey(config), {
        frames, labels: [...vision.classNames], partitions: frames.map(() => 'train'),
        samples: [{ partition: 'train', startSeconds: 1.3, endSeconds: 1.4, input: { frame: 3, history: [0, 1, 2] },
            targets: [{ step: 0, frame: 4 }] }],
    });
    const trainQrSac = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    await openRecordedTraining();

    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await finishRecordedRun();

    expect(screen.getByText(/Recorded plan training complete/)).toBeInTheDocument();
    for (const label of unspecifiedLabels) expect(trainingLabelCounts(label)).toEqual(['1', '1', '1']);
    expect(trainQrSac.mock.calls.flatMap(([batch]) => batch.map(({ plan }) => plan.map(({ step }) => step)))).toEqual([[0]]);
    expect(mockDecodedReplays).toBe(0);
});

it.each(['ac', 'acc', 'iracing'] as const)('keeps full %s holdout plans separate from training histories and targets', async (game) => {
    const document = JSON.parse(savedJson);
    document.configuration.actions.planTimesSeconds = DEFAULT_DRIVING_CONFIG.actions.planTimesSeconds;
    savedJson = JSON.stringify(document);
    mockFrames = recordedManeuverClip('Warmup', 112, 0.15);
    mockFrames[0].session.game = game;
    jest.mocked(loadRecordedDrivingMaps).mockResolvedValue(new Map([['monza', { ...circuitMapFixture(), game }]]));
    const trainQrSac = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    const evaluate = jest.spyOn(RecordedDrivingEvaluation.prototype, 'consume');
    await loadPreparedRecording();

    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await finishRecordedRun(400);

    expect(await screen.findByText(/Recorded plan training complete/)).toBeInTheDocument();
    const trainingTimes = new Set<number>();
    const training = trainQrSac.mock.calls.flatMap(([batch]) => batch);
    const steps = DEFAULT_DRIVING_CONFIG.actions.planTimesSeconds.map((_, step) => step);
    expect(training.map(({ plan }) => plan.map(({ step }) => step))).toContainEqual(steps);
    for (const { input, plan } of training) {
        const time = Math.round(input.recurrent!.capturedAt);
        trainingTimes.add(time);
        plan.forEach(({ step }) => trainingTimes.add(time + (step + 1) * 100));
        input.history.forEach(({ capturedAt }) => trainingTimes.add(Math.round(capturedAt)));
    }
    expect(trainingTimes.size).toBeGreaterThan(0);
    expect(evaluate.mock.calls.map(([, targets]) => targets.map(({ step }) => step))).toContainEqual(steps);
    for (const [input, targets] of evaluate.mock.calls) {
        const time = Math.round(input.recurrent!.capturedAt);
        const validationTimes = [time, ...targets.map(({ step }) => time + (step + 1) * 100),
            ...input.history.map(({ capturedAt }) => Math.round(capturedAt))];
        expect(validationTimes.every(sample => !trainingTimes.has(sample))).toBe(true);
    }
});

it('shows shared sample preparation progress and can stop collecting frames without replacing the checkpoint', async () => {
    mockWaitForCancel = true;
    const trainQrSac = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    const originalJson = savedJson;
    await loadRecording();
    const trainingSection = within(screen.getByRole('region', { name: 'Training' }));
    const train = prepareSamplesButton();
    fireEvent.click(train); await flush();

    expect(trainingSection.getByRole('progressbar', { name: 'Training sample preparation progress' })).toBeInTheDocument();
    expect(trainingSection.queryByRole('progressbar', { name: 'Recorded plan training progress' })).not.toBeInTheDocument();
    expect(train).toBeDisabled();
    expect(extractionWorkers()).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Live Session' })).toBeDisabled();
    fireEvent.click(trainingSection.getByRole('button', { name: 'Stop replay' })); await flush();

    expect(trainingSection.queryByRole('progressbar', { name: 'Training sample preparation progress' })).not.toBeInTheDocument();
    expect(train).toBeEnabled();
    expect(window.preparedDrivingSamples!.commit).toHaveBeenCalledTimes(1);
    expect(window.preparedDrivingSamples!.begin).not.toHaveBeenCalledWith(workingFolder, 'dataset');
    expect(trainQrSac).not.toHaveBeenCalled();
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
    expect(savedJson).toBe(originalJson);
});

it('locks source and model changes during automatic preparation and cancels before QR-SAC training', async () => {
    mockWaitForCancel = true;
    const fit = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    const originalJson = savedJson;
    await loadRecording();
    const trainingSection = within(screen.getByRole('region', { name: 'Training' }));
    fireEvent.click(trainingSection.getByRole('button', { name: 'Start' }));
    await flush();
    const progress = trainingSection.getByRole('progressbar', { name: 'Training sample preparation progress' });
    expect(progress).toHaveAttribute('aria-valuetext', '1 worker · 1 / 1 recording complete · 13 frames extracted');
    expect(extractionWorkers()).toBeDisabled();
    expect(trainingStages()[0]).toHaveAttribute('aria-current', 'step');
    expect(progress).toHaveAttribute('value', '1');
    expect(screen.getByRole('button', { name: 'AC training' })).toBeDisabled();
    expect(trainingSection.getByRole('spinbutton', { name: 'Warmup (×)' })).toBeDisabled();
    expect(trainingSection.getByRole('spinbutton', { name: 'Recorded batch size' })).toBeDisabled();
    expect(trainingSection.getByRole('spinbutton', { name: 'GPU batch size' })).toBeDisabled();
    expect(trainingSection.getByRole('spinbutton', { name: 'Recorded epochs' })).toBeDisabled();
    expect(trainingSection.getByText('Model file')).toBeInTheDocument();
    for (const name of ['New model', 'Open model', 'Save model']) {
        expect(trainingSection.getByRole('button', { name })).toBeDisabled();
    }
    fireEvent.click(trainingSection.getByRole('button', { name: 'Stop replay' })); await flush();
    expect(screen.getByText(/^Stopped\./)).toBeInTheDocument();
    expect(progress).not.toBeInTheDocument();
    expect(fit).not.toHaveBeenCalled();
    expect(savedJson).toBe(originalJson);
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
    expect(screen.getByRole('button', { name: 'AC training' })).toBeEnabled();
    expect(window.virtualController!.apply).not.toHaveBeenCalled();
});

it('can stop while checking label balance before initializing the GPU', async () => {
    const initializeGpu = jest.spyOn(DrivingPolicy.prototype, 'initializeGpu');
    await loadPreparedRecording();
    expect(screen.queryByRole('region', { name: 'Label balance' })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await flush();
    await advanceRecordedTurn();
    expect(screen.getByRole('progressbar', { name: 'Training sample preparation progress' }))
        .toHaveAttribute('aria-valuetext', 'Checking label balance…');
    fireEvent.click(screen.getByRole('button', { name: 'Stop replay' }));
    await finishRecordedRun();
    expect(screen.getByText(/^Stopped\./)).toBeInTheDocument();
    expect(initializeGpu).not.toHaveBeenCalled();
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
});

it.each(['Stop replay', 'unmount'])('keeps the latest completed checkpoint after %s during QR-SAC training', async (stop) => {
    const checkpoint = JSON.parse(savedJson);
    checkpoint.configuration.recordedEpochCount = 3;
    checkpoint.configuration.recordedBatchSize = 1;
    checkpoint.configuration.runtime.saveEverySteps = 1;
    savedJson = JSON.stringify(checkpoint);
    mockFrames = [4, 5, 6].flatMap(count => recordedManeuverClip('Warmup', count, 0.15));
    const trainRecordedBatch = DrivingPolicy.prototype.trainRecordedQrSacAsync;
    let releaseBatch!: () => void;
    const pendingBatch = new Promise<void>((resolve) => { releaseBatch = resolve; });
    let attemptedBatches = 0;
    const trainBatch = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync').mockImplementation(async function (
        this: DrivingPolicy, ...args
    ) {
        attemptedBatches++;
        if (attemptedBatches === 4) await pendingBatch;
        return trainRecordedBatch.apply(this, args);
    });

    const view = await loadPreparedRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await flush();
    await advanceRecordedTurn();
    await advanceRecordedTurn();
    expect(trainBatch).toHaveBeenCalledTimes(4);
    expect(screen.getByRole('progressbar', { name: 'Recorded plan training progress' }))
        .toHaveAttribute('aria-valuetext', 'Training recorded plans with QR-SAC · Epoch 2 of 3 · 1 / 2 batches completed');
    expect(trainingStages()[2]).toHaveTextContent('50%');
    const completedCheckpoint = savedJson;
    expect(JSON.parse(completedCheckpoint).model.steps).toBe(2);
    if (stop === 'unmount') view.unmount();
    else fireEvent.click(screen.getByRole('button', { name: stop }));
    releaseBatch(); await flush();

    expect(trainBatch).toHaveBeenCalledTimes(4);
    expect(window.drivingModelFiles!.write).toHaveBeenCalledTimes(1);
    expect(savedJson).toBe(completedCheckpoint);
    if (stop === 'unmount') return;
    expect(trainingStages()[2]).toHaveTextContent('Stopped · 50%');
    expect(screen.getByText(/^Stopped\..*Epoch 2 of 3.*1 \/ 2 batches completed/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Save model' })); await flush();
    expect(JSON.parse(savedJson).model).toEqual(JSON.parse(completedCheckpoint).model);
});

it('keeps the previously saved checkpoint and can retry when writing a completed epoch fails', async () => {
    const document = JSON.parse(savedJson);
    document.configuration.recordedEpochCount = 2;
    savedJson = JSON.stringify(document);
    const write = jest.mocked(window.drivingModelFiles!.write);
    write.mockImplementationOnce(async (_path, checkpoint) => { savedJson = checkpoint; })
        .mockRejectedValueOnce(new Error('Test checkpoint write failure'));
    mockFrames = [...mockFrames, ...recordedManeuverClip('Hairpin', 4, 0.5), ...recordedManeuverClip('Chicane', 6, 0.25)];

    await loadPreparedRecording();
    const train = screen.getByRole('button', { name: 'Start' });
    fireEvent.click(train); await finishRecordedRun();
    expect(screen.getByRole('alert')).toHaveTextContent('Test checkpoint write failure');
    expect(trainingStages()[2]).toHaveTextContent(/Failed.*Saving checkpoint/);
    expect(trainingStages()[2]).not.toHaveTextContent('100%');
    expect(trainingStages()[3]).toHaveTextContent('Skipped');
    const stepsPerEpoch = JSON.parse(savedJson).model.steps;
    expect(stepsPerEpoch).toBeGreaterThan(0);
    expect(write).toHaveBeenCalledTimes(2);

    fireEvent.click(train); await finishRecordedRun();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.getByText(/Recorded plan training complete\. Checkpoint saved/)).toBeInTheDocument();
    expect(mockDecodedReplays).toBe(1);
    expect(JSON.parse(savedJson).model.steps).toBe(3 * stepsPerEpoch);
});

it('keeps the preview frame visible while preparing samples in the background', async () => {
    mockFrames = mockFrames.slice(0, 6);
    mockFrames.forEach(({ telemetry }, index) => {
        telemetry!.sample = { ...telemetry!.sample, Physics_speed_kmh: 108 + index * 10 };
    });
    await loadRecording();
    mockWaitForCancel = true;
    fireEvent.click(prepareSamplesButton()); await flush();
    const inputs = within(screen.getByLabelText('AI observation inputs'));
    const speed = () => inputs.getByText('Speed', { selector: 'dt' }).nextElementSibling;
    expect(screen.getByRole('button', { name: 'Stop replay' })).toBeEnabled();
    expect(speed()).toHaveTextContent('108.0 km/h');
    for (let tick = 0; tick < 3; tick++) {
        act(() => { jest.advanceTimersByTime(250); }); await flush();
        expect(speed()).toHaveTextContent('108.0 km/h');
    }
    fireEvent.click(screen.getByRole('button', { name: 'Stop replay' })); await flush();
});

it('extracts telemetry even when a frame cannot produce a driving observation', async () => {
    await loadRecording();
    const lastRow = mockFrames[mockFrames.length - 1].telemetry!;
    lastRow.sample = { ...lastRow.sample, Graphics_status: 1 };
    await prepareRecording();
    await forEachPreparedRecordedClip(workingFolder, async (clip) => {
        expect(clip.session.rows).toHaveLength(13);
        expect(clip.session.rows[12]).toEqual(lastRow);
    }, () => true);
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
});

it('reports unavailable circuit maps and retries using only the recorded track centerline', async () => {
    jest.mocked(loadRecordedDrivingMaps).mockRejectedValueOnce(new Error('Map download failed.')).mockResolvedValueOnce(new Map());
    await loadRecording();
    const inputs = within(screen.getByLabelText('AI observation inputs'));
    const reload = async () => {
        fireEvent.click(inputs.getByRole('button', { name: 'Reload recorded maps' })); await flush();
        act(() => { jest.advanceTimersByTime(250); }); await flush();
    };
    expect(inputs.getByText(/Could not load recorded circuit maps/)).toBeInTheDocument();
    await reload();
    expect(inputs.getByText(/matching circuit map with a usable centerline/)).toBeInTheDocument();
    await reload();
    expect(inputs.getByText('Current frame ready')).toBeInTheDocument();
    expect(inputs.queryByText(/reference lap|reference speed/i)).not.toBeInTheDocument();
    expect(inputs.getByText('3 consecutive previous frames required for policy input')).toBeInTheDocument();
});

it('trains one model across recordings and clears policy history between close ranges', async () => {
    const first = mockFrames.slice(0, 6).map((frame, index) => ({ ...frame, recordingName: 'first.mp4', startsRange: index === 0 || index === 2 }));
    const secondSession = { ...first[0].session, id: 'second' };
    const second = first.map((frame, index) => ({ ...frame, session: secondSession, recordingName: 'second.mp4', startsRange: index === 0 }));
    mockFrames = [...first, ...second, ...recordedManeuverClip('Warmup', 4, 0.3)];
    const trainBatch = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    await loadPreparedRecording();
    jest.mocked(loadRecordedDrivingMaps).mockClear();
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await finishRecordedRun();
    expect(JSON.parse(savedJson).model.steps).toBe(3);
    expect(loadRecordedDrivingMaps).toHaveBeenCalledTimes(1);
    const inputs = trainBatch.mock.calls.flatMap(([batch]) => batch.map(({ input }) => input));
    inputs.forEach(input => expectConsecutiveInput(input));
    expect(inputs.map(input => Math.round(input.recurrent!.capturedAt)).sort((a, b) => a - b)).toEqual([300, 300, 500]);
    expect(screen.getByText(/Recorded plan training complete/)).toBeInTheDocument();
});

it('saves independent sampling weights by category and trains on tagged origins', async () => {
    const { session: source, vision } = mockFrames[0];
    const session = parseRecordedDrivingSession(Array.from({ length: 15 }, (_, row) => {
        const index = Math.max(0, row - 3);
        return JSON.stringify({ ...source.rows[0].sample, Graphics_analyst_session_time: row / 10,
            Physics_gear: index < 4 ? 4 : 5, Physics_steer_angle: index >= 2 && index < 6 ? 0.3 : 0 });
    }).join('\n'), 'acc');
    mockFrames = session.rows.slice(3).map((row, index) => ({ session, videoSeconds: row.timeSeconds, telemetry: row,
        vision, startsRange: [0, 5, 8, 10].includes(index),
        clipLabel: index < 5 ? 'Warmup' : index < 8 ? 'Recover off track' : index < 10 ? 'Hairpin' : 'Shift up' }));
    await loadPreparedRecording();
    const weights = within(screen.getByRole('group', { name: 'Recorded training settings' }));
    const categories = [...Object.values(trainingLabels).flat(), ...unspecifiedLabels];
    expect(weights.getAllByRole('spinbutton', { name: /\(×\)$/ })).toHaveLength(categories.length + 10);
    categories.forEach((label) => expect(weights.getByRole('spinbutton', { name: `${label} (×)` })).toBeInTheDocument());
    const warmup = within(weights.getByRole('group', { name: 'Action' })).getByRole('spinbutton', { name: 'Warmup (×)' });
    const hairpin = within(weights.getByRole('group', { name: 'Corner type' })).getByRole('spinbutton', { name: 'Hairpin (×)' });
    const angle = within(weights.getByRole('group', { name: 'Corner angle' })).getByRole('spinbutton', { name: 'Increasing radius corner (×)' });
    const unspecified = within(weights.getByRole('group', { name: 'Action' })).getByRole('spinbutton', { name: 'Unspecified action (×)' });
    const saveWeights = weights.getByRole('button', { name: 'Save sampling weights' });
    expect(warmup).toHaveValue(1);
    expect(hairpin).toHaveValue(1);
    expect(unspecified).toHaveValue(1);
    fireEvent.change(angle, { target: { value: '-1' } });
    expect(saveWeights).toBeDisabled();
    const angles = within(weights.getByRole('group', { name: 'Corner angle' }));
    for (const input of angles.getAllByRole('spinbutton')) fireEvent.change(input, { target: { value: '0' } });
    expect(angles.getByRole('status')).toHaveTextContent('All corner angle weights are zero.');
    fireEvent.change(angles.getByRole('spinbutton', { name: 'Unspecified corner angle (×)' }), { target: { value: '1' } });
    expect(angles.queryByRole('status')).not.toBeInTheDocument();
    fireEvent.click(weights.getByRole('button', { name: 'Reset all to 1×' }));
    expect(angle).toHaveValue(1);
    fireEvent.change(hairpin, { target: { value: '25' } });
    fireEvent.change(warmup, { target: { value: '15' } });
    expect(saveWeights).toBeEnabled();
    fireEvent.change(unspecified, { target: { value: '24' } });
    expect(saveWeights).toBeEnabled();
    jest.mocked(window.drivingModelFiles!.write).mockRejectedValueOnce(new Error('Test save failure'));
    fireEvent.click(saveWeights); await flush();
    expect(screen.getByRole('alert')).toHaveTextContent('Test save failure');
    expect(saveWeights).toBeEnabled();
    fireEvent.click(saveWeights); await flush();
    expect(JSON.parse(savedJson).configuration.recordedSamplingWeights).toEqual({
        ...DEFAULT_DRIVING_CONFIG.recordedSamplingWeights, Warmup: 15, Hairpin: 25, 'Unspecified action': 24,
    });

    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await finishRecordedRun();
    expect(screen.getByText(/Recorded plan training complete/)).toBeInTheDocument();
    expect(mockDecodedReplays).toBe(1);
    const trained = savedJson;
    fireEvent.change(warmup, { target: { value: '16' } });
    expect(screen.getByRole('button', { name: 'Start' })).toBeDisabled();
    expect(savedJson).toBe(trained);
    expect(warmup).toHaveValue(16);
    expect(JSON.parse(savedJson).configuration.recordedSamplingWeights.Warmup).toBe(15);
});

it('validates, resets and saves the ten rank weights across training methods', async () => {
    const view = await loadRecording();
    const ranks = within(screen.getByRole('group', { name: 'Rank weights' }));
    const inputs = ranks.getAllByRole('spinbutton');
    const save = screen.getByRole('button', { name: 'Save sampling weights' });
    const train = screen.getByRole('button', { name: 'Start' });
    const write = jest.mocked(window.drivingModelFiles!.write);
    expect(screen.queryByRole('spinbutton', { name: /Success clips|Failed clips/ })).not.toBeInTheDocument();
    expect(inputs).toHaveLength(10);
    inputs.forEach((input, index) => {
        expect(input).toHaveAccessibleName(`Rank ${index + 1} (×)`);
        expect(input).toHaveValue(1);
    });
    expect(save).toBeDisabled();
    expect(train).toBeEnabled();

    for (const value of ['', '-1', '101']) {
        fireEvent.change(inputs[0], { target: { value } });
        expect(save).toBeDisabled();
        expect(train).toBeDisabled();
    }
    for (const input of inputs) fireEvent.change(input, { target: { value: '0' } });
    expect(save).toBeDisabled();
    expect(train).toBeDisabled();
    expect(write).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Reset all to 1×' }));
    for (const input of inputs) expect(input).toHaveValue(1);
    expect(train).toBeEnabled();

    fireEvent.change(inputs[0], { target: { value: '0' } });
    fireEvent.change(inputs[1], { target: { value: '0.5' } });
    fireEvent.change(inputs[9], { target: { value: '100' } });
    fireEvent.change(trainingMethod(), { target: { value: 'direct-imitation' } });
    expect(save).toBeEnabled();
    expect(train).toBeDisabled();
    write.mockRejectedValueOnce(new Error('Rank weight save failed'));
    fireEvent.click(save); await flush();
    expect(screen.getByRole('alert')).toHaveTextContent('Rank weight save failed');
    expect(JSON.parse(savedJson).configuration.recordedRankWeights).toEqual(Array(10).fill(1));
    expect(save).toBeEnabled();
    expect(train).toBeDisabled();
    fireEvent.click(save); await flush();
    expect(JSON.parse(savedJson).configuration.recordedRankWeights).toEqual([0, 0.5, 1, 1, 1, 1, 1, 1, 1, 100]);
    expect(save).toBeDisabled();
    expect(train).toBeEnabled();

    view.unmount(); await flush();
    await openRecordedTraining();
    expect(screen.getByRole('spinbutton', { name: 'Rank 1 (×)' })).toHaveValue(0);
    expect(screen.getByRole('spinbutton', { name: 'Rank 2 (×)' })).toHaveValue(0.5);
    expect(screen.getByRole('spinbutton', { name: 'Rank 10 (×)' })).toHaveValue(100);
});

it('filters imitation by automatic rank and reuses the same plans when switching to QR-SAC and back', async () => {
    const document = JSON.parse(savedJson);
    document.configuration.actions.planTimesSeconds = [0, 0.1, 0.2];
    savedJson = JSON.stringify(document);
    mockFrames = [
        ...recordedManeuverClip('Warmup', 5, 0.25),
        ...recordedManeuverClip('Warmup', 5, -0.75),
        ...recordedManeuverClip('Warmup', 4, 0.7),
    ];
    const imitate = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedImitationAsync');
    const qr = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    const view = await loadRecording();
    const start = () => screen.getByRole('button', { name: 'Start' });
    fireEvent.change(trainingMethod(), { target: { value: 'direct-imitation' } });
    fireEvent.change(screen.getByRole('spinbutton', { name: 'Rank 1 (×)' }), { target: { value: '0' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save sampling weights' })); await flush();
    fireEvent.click(start()); await finishRecordedRun(300);
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(qr).not.toHaveBeenCalled();
    expect(imitate).toHaveBeenCalledTimes(1);
    expect(trainingLabelCounts('Warmup')).toEqual(['2', '2', '1']);
    expect(trainingLabelCounts('Rank 10')).toEqual(['1', '1', '1']);
    expect(trainingLabelCells('Rank 1')).toEqual(['1', '1', '0', 'Excluded']);
    expect(trainingLabelsTable().queryByText('Clip outcome')).not.toBeInTheDocument();
    const [samples] = imitate.mock.calls[0];
    expect(samples).toHaveLength(1);
    expect(Object.keys(samples[0]).sort()).toEqual(['input', 'plan']);
    expectConsecutiveInput(samples[0].input);
    expect(samples[0].plan.map(step => step.action.steering)).toEqual([0.25, 0.25, 0.25]);
    expect(JSON.parse(savedJson)).toMatchObject({ algorithm: 'direct-imitation', model: { steps: 1 } });
    expect(screen.getByText(/Checkpoint saved.*Clip evaluation complete/)).toBeInTheDocument();

    view.unmount(); await flush();
    await loadRecording();
    expect(trainingMethod()).toHaveValue('direct-imitation');
    fireEvent.change(trainingMethod(), { target: { value: 'qr-sac' } });
    expect(screen.getByRole('spinbutton', { name: 'Rank 1 (×)' })).toHaveValue(0);
    fireEvent.click(screen.getByRole('button', { name: 'Reset all to 1×' }));
    fireEvent.click(screen.getByRole('button', { name: 'Save sampling weights' })); await flush();
    fireEvent.click(start()); await finishRecordedRun(300);
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(imitate).toHaveBeenCalledTimes(1);
    expect(qr).toHaveBeenCalledTimes(1);
    expect(trainingLabelCounts('Warmup')).toEqual(['2', '2', '2']);
    expect(trainingLabelCounts('Rank 1')).toEqual(['1', '1', '1']);
    expect(trainingLabelCounts('Rank 10')).toEqual(['1', '1', '1']);
    const plans = [[0.25, 0.25, 0.25], [-0.75, -0.75, -0.75]];
    expect(qr.mock.calls[0][0].map(({ plan }) => plan.map(step => step.action.steering))).toEqual(expect.arrayContaining(plans));
    const saved = JSON.parse(savedJson);
    expect(saved).toMatchObject({ algorithm: 'qr-sac', model: { steps: 3 } });
    fireEvent.change(trainingMethod(), { target: { value: 'direct-imitation' } });
    fireEvent.click(start()); await finishRecordedRun(300);
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(imitate).toHaveBeenCalledTimes(2);
    expect(imitate.mock.calls[1][0].map(({ plan }) => plan.map(step => step.action.steering))).toEqual(expect.arrayContaining(plans));
    expect(qr).toHaveBeenCalledTimes(1);
    expect(JSON.parse(savedJson)).toMatchObject({ algorithm: 'direct-imitation', model: { steps: 5, sac: saved.model.sac } });
    expect(mockDecodedReplays).toBe(1);
});

it('selects IQL for a legacy CQL configuration without overwriting the file on open', async () => {
    savedJson = JSON.stringify({ ...JSON.parse(savedJson), algorithm: 'cql' });
    await loadRecording();
    expect(trainingMethod()).toHaveValue('iql');
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
});

it('trains IQL with measured full and partial plans and restores the method after evaluation', async () => {
    const document = JSON.parse(savedJson);
    document.configuration.actions.planTimesSeconds = DEFAULT_DRIVING_CONFIG.actions.planTimesSeconds;
    document.configuration.learning.demonstrationRate = 0;
    savedJson = JSON.stringify(document);
    mockFrames = [0.25, -0.75, 0.7].flatMap(steering => recordedManeuverClip('Warmup', 52, steering));
    const imitate = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedImitationAsync');
    const train = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedIqlAsync');
    const view = await loadPreparedRecording();
    fireEvent.change(trainingMethod(), { target: { value: 'iql' } });
    expect(trainingMethod()).toHaveAccessibleDescription(/Implicit Q-learning.*recorded actions and rewards to train the critics.*actor learns.*its own full plan and each step/i);
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await finishRecordedRun(300);
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.getByText(/Checkpoint saved.*Clip evaluation complete/)).toBeInTheDocument();
    expect(imitate).not.toHaveBeenCalled();
    expect(train).toHaveBeenCalledTimes(1);
    const [batch] = train.mock.calls[0];
    expect(batch.map(({ plan }) => plan.length).sort()).toEqual([50, 50, 51, 51]);
    expect(trainingLabelCounts('Warmup')).toEqual(['2', '4', '4']);
    for (const sample of batch) {
        const { plan, stepRewards, stepDiscounts } = sample;
        expect(plan.map(step => step.action.steering)).toEqual(Array(plan.length).fill(plan[0].action.steering));
        expect(stepRewards).toHaveLength(plan.length);
        expect(stepDiscounts).toHaveLength(plan.length);
        expect(stepDiscounts[plan.length - 1]).toBe(0);
        expect(sample.discount).toBe(0);
        expect(sample).not.toHaveProperty('next');
        expect(sample).not.toHaveProperty('rank');
    }
    expect(JSON.parse(savedJson)).toMatchObject({ algorithm: 'iql', model: { steps: 4 } });
    view.unmount(); await flush();
    await loadRecording();
    expect(trainingMethod()).toHaveValue('iql');
});

it.each(['actorRate', 'criticRate'])('blocks IQL before updating the model when %s is zero', async rate => {
    const document = JSON.parse(savedJson);
    document.configuration.learning[rate] = 0;
    savedJson = JSON.stringify(document);
    await loadPreparedRecording();
    fireEvent.change(trainingMethod(), { target: { value: 'iql' } });
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await finishRecordedRun();
    expect(screen.getByRole('alert')).toHaveTextContent('IQL needs positive actor and critic learning rates.');
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
});

it('imitates unlabeled plans with neutral rank weights and QR-SAC rates disabled', async () => {
    const document = JSON.parse(savedJson);
    Object.assign(document.configuration.learning, { actorRate: 0, criticRate: 0 });
    document.algorithm = 'direct-imitation';
    savedJson = JSON.stringify(document);
    const imitate = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedImitationAsync');
    await loadPreparedRecording();
    expect(trainingMethod()).toHaveValue('direct-imitation');
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await finishRecordedRun();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(imitate).toHaveBeenCalled();
    const total = imitate.mock.calls.flatMap(([batch]) => batch).length.toString();
    for (const label of unspecifiedLabels) expect(trainingLabelCounts(label).slice(1)).toEqual([total, total]);
    expect(JSON.parse(savedJson).algorithm).toBe('direct-imitation');
});

it.each(['direct-imitation', 'qr-sac', 'iql'])('blocks %s when rank weights exclude every plan', async method => {
    const document = JSON.parse(savedJson);
    document.configuration.recordedRankWeights[4] = 0;
    document.algorithm = method;
    savedJson = JSON.stringify(document);
    mockFrames = recordedManeuverClip('Warmup', 5, -0.5);
    const initialize = jest.spyOn(DrivingPolicy.prototype, 'initializeGpu');
    await loadPreparedRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await finishRecordedRun();
    expect(screen.getByRole('alert')).toHaveTextContent('The prepared samples have no training plans with a positive sampling weight.');
    expect(trainingLabelCounts('Warmup')).toEqual(['1', '1', '0']);
    expect(trainingLabelCells('Rank 5')).toEqual(['1', '1', '0', 'Excluded']);
    expect(initialize).not.toHaveBeenCalled();
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
});

it('weights QR-SAC draws by rank across batches without changing measured rewards', async () => {
    const document = JSON.parse(savedJson);
    document.configuration.actions.planTimesSeconds = [0, 0.1, 0.2];
    document.configuration.recordedBatchSize = 2;
    document.configuration.recordedRankWeights[9] = 9;
    savedJson = JSON.stringify(document);
    mockFrames = [0.15, 0.25, 0.35, 0.45, 0.55].flatMap(steering => recordedManeuverClip('Warmup', 5, steering));
    const trainQrSac = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    await loadRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await finishRecordedRun(300);

    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.getByText(/Checkpoint saved.*Clip evaluation complete/)).toBeInTheDocument();
    expect(trainQrSac.mock.calls.map(([batch]) => batch.length)).toEqual([2, 2]);
    expect(trainingLabelCounts('Warmup')).toEqual(['4', '4', '4']);
    expect(trainingLabelCounts('Rank 10')).toEqual(['1', '1', '1']);
    const samples = trainQrSac.mock.calls.flatMap(([batch]) => batch);
    // With four distinct scores the top plan gets 9 / (9 + 1 + 1 + 1) of the draws.
    const steering = samples.map(({ plan }) => plan[0].action.steering);
    const best = Math.min(...steering);
    expect(steering.filter(value => value === best)).toHaveLength(3);
    for (const sample of samples) {
        expect(sample).not.toHaveProperty('rank');
        expect(sample).not.toHaveProperty('clipOutcome');
        const { input, reward, discount, plan, stepDiscounts } = sample;
        expectConsecutiveInput(input);
        expect(plan.map(step => step.action.steering)).toEqual(Array(3).fill(plan[0].action.steering));
        expect(sample).not.toHaveProperty('next');
        expect(discount).toBe(0);
        expect(stepDiscounts[plan.length - 1]).toBe(0);
        expect(Number.isFinite(reward)).toBe(true);
        expect(reward).toBeCloseTo(samples[0].reward);
    }
    expect(JSON.parse(savedJson)).toMatchObject({ algorithm: 'qr-sac', model: { steps: 4 } });
});

it.each([
    { label: 'Recorded batch size', button: 'Save batch size', key: 'recordedBatchSize', initial: 8 },
    { label: 'GPU batch size', button: 'Save GPU batch size', key: 'recordedGpuBatchSize', initial: 1 },
])('validates $label and keeps the last saved value on save failure', async ({ label, button, key, initial }) => {
    await loadPreparedRecording();
    const batchSize = screen.getByRole('spinbutton', { name: label });
    const saveBatchSize = screen.getByRole('button', { name: button });
    const train = screen.getByRole('button', { name: 'Start' });
    const write = jest.mocked(window.drivingModelFiles!.write);
    expect(batchSize).toHaveValue(initial);
    expect(saveBatchSize).toBeDisabled();

    for (const value of ['', '0', '8.5', '257']) {
        fireEvent.change(batchSize, { target: { value } });
        expect(saveBatchSize).toBeDisabled();
        expect(train).toBeDisabled();
    }
    expect(write).not.toHaveBeenCalled();

    fireEvent.change(batchSize, { target: { value: '256' } });
    expect(saveBatchSize).toBeEnabled();
    expect(train).toBeDisabled();
    write.mockRejectedValueOnce(new Error('Test batch-size save failure'));
    fireEvent.click(saveBatchSize); await flush();
    expect(screen.getByRole('alert')).toHaveTextContent('Test batch-size save failure');
    expect(JSON.parse(savedJson).configuration).toMatchObject({ recordedBatchSize: 8, recordedGpuBatchSize: 1 });
    expect(batchSize).toHaveValue(256);
    expect(saveBatchSize).toBeEnabled();
    expect(train).toBeDisabled();

    fireEvent.click(saveBatchSize); await flush();
    expect(JSON.parse(savedJson).configuration).toMatchObject({ recordedBatchSize: 8, recordedGpuBatchSize: 1, [key]: 256 });
    expect(train).toBeEnabled();
});

it('defaults to ten recorded epochs and only saves a valid whole count', async () => {
    const document = JSON.parse(savedJson);
    document.configuration.recordedEpochCount = DEFAULT_DRIVING_CONFIG.recordedEpochCount;
    savedJson = JSON.stringify(document);
    await loadPreparedRecording();
    const epochs = screen.getByRole('spinbutton', { name: 'Recorded epochs' });
    const saveEpochs = screen.getByRole('button', { name: 'Save epochs' });
    const train = screen.getByRole('button', { name: 'Start' });
    const write = jest.mocked(window.drivingModelFiles!.write);
    expect(epochs).toHaveValue(10);
    expect(saveEpochs).toBeDisabled();

    for (const value of ['', '0', '-1', '2.5', '1001']) {
        fireEvent.change(epochs, { target: { value } });
        expect(saveEpochs).toBeDisabled();
        expect(train).toBeDisabled();
    }
    expect(write).not.toHaveBeenCalled();

    fireEvent.change(epochs, { target: { value: '3' } });
    write.mockRejectedValueOnce(new Error('Test epoch-count save failure'));
    fireEvent.click(saveEpochs); await flush();
    expect(screen.getByRole('alert')).toHaveTextContent('Test epoch-count save failure');
    expect(JSON.parse(savedJson).configuration.recordedEpochCount).toBe(10);
    expect(epochs).toHaveValue(3);
    expect(saveEpochs).toBeEnabled();
    expect(train).toBeDisabled();

    fireEvent.click(saveEpochs); await flush();
    expect(JSON.parse(savedJson).configuration.recordedEpochCount).toBe(3);
    expect(train).toBeEnabled();
});

it('keeps the saved holdout after reopening and uses a changed seed for the next preparation', async () => {
    mockFrames = Array.from({ length: 4 }, (_, index) => recordedManeuverClip('Warmup', 7, 0.15)
        .map(frame => ({ ...frame, recordingName: `Recording ${index + 1}` }))).flat();

    const trainBatch = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    const evaluation = jest.spyOn(RecordedDrivingEvaluation.prototype, 'consume');
    const runTrainingAndEvaluation = async () => {
        trainBatch.mockClear();
        evaluation.mockClear();
        fireEvent.click(screen.getByRole('button', { name: 'Start' })); await finishRecordedRun();
        expect(screen.getByText(/Checkpoint saved.*Clip evaluation complete/)).toBeInTheDocument();
        return {
            trainingBatches: trainBatch.mock.calls.map(([batch]) => batch.map(({ input }) => input.recurrent!.capturedAt)),
            evaluationOrigins: evaluation.mock.calls.map(([, , origin]) => [origin.title, origin.issuedAtSeconds]),
        };
    };

    const startingCheckpoint = savedJson;
    const view = await loadRecording();
    const seed = screen.getByRole('spinbutton', { name: 'Training seed' });
    const saveSeed = screen.getByRole('button', { name: 'Save seed' });
    const prepare = prepareSamplesButton();
    expect(seed).toHaveValue(42);
    expect(saveSeed).toBeDisabled();
    for (const value of ['', '-1', '0.5', '4294967296']) {
        fireEvent.change(seed, { target: { value } });
        expect(saveSeed).toBeDisabled();
        expect(prepare).toBeDisabled();
    }

    fireEvent.change(seed, { target: { value: '104729' } });
    fireEvent.click(saveSeed);
    expect(localStorage.getItem(trainingSeedKey)).toBe('104729');
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
    expect(prepare).toBeEnabled();

    await prepareRecording();
    const first = await runTrainingAndEvaluation();
    expect(first.trainingBatches.length).toBeGreaterThan(0);
    expect(first.evaluationOrigins.length).toBeGreaterThan(0);
    expect(JSON.parse(savedJson)).not.toHaveProperty('configuration.recordedTrainingSeed');

    view.unmount(); await flush();
    savedJson = startingCheckpoint;
    await loadRecording();
    const reopenedSeed = screen.getByRole('spinbutton', { name: 'Training seed' });
    expect(reopenedSeed).toHaveValue(104729);
    expect(await runTrainingAndEvaluation()).toEqual(first);
    expect(mockDecodedReplays).toBe(1);

    savedJson = startingCheckpoint;
    fireEvent.change(reopenedSeed, { target: { value: '42' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save seed' }));
    expect(screen.getByRole('button', { name: 'Start' })).toBeEnabled();
    expect((await runTrainingAndEvaluation()).evaluationOrigins).toEqual(first.evaluationOrigins);
    expect(mockDecodedReplays).toBe(1);

    savedJson = startingCheckpoint;
    await prepareRecording();
    expect((await runTrainingAndEvaluation()).evaluationOrigins).not.toEqual(first.evaluationOrigins);
    expect(mockDecodedReplays).toBe(1);
});

it('fits every training clip once per epoch and reopens the latest checkpoint with its settings', async () => {
    mockFrames = Array.from({ length: 10 }, (_, index) => recordedManeuverClip('Warmup', 4, index / 10)).flat();
    const trainBatch = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    const view = await loadPreparedRecording();
    fireEvent.change(screen.getByRole('spinbutton', { name: 'Recorded batch size' }), { target: { value: '3' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save batch size' })); await flush();
    fireEvent.change(screen.getByRole('spinbutton', { name: 'GPU batch size' }), { target: { value: '2' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save GPU batch size' })); await flush();
    expect(screen.queryByRole('spinbutton', { name: 'Batches per epoch' })).not.toBeInTheDocument();
    fireEvent.change(screen.getByRole('spinbutton', { name: 'Recorded epochs' }), { target: { value: '3' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save epochs' })); await flush();
    const trainingSettings = { recordedBatchSize: 3, recordedGpuBatchSize: 2, recordedEpochCount: 3 };
    expect(JSON.parse(savedJson).configuration).toMatchObject(trainingSettings);

    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await finishRecordedRun(300);
    expect(screen.getByText(/Recorded plan training complete/)).toBeInTheDocument();
    expect(trainBatch.mock.calls.map(([batch]) => batch.length)).toEqual([3, 3, 2, 3, 3, 2, 3, 3, 2]);
    const firstEpoch = trainBatch.mock.calls.slice(0, 3).flatMap(([batch]) => batch.map(({ plan }) => plan[0].action.steering)).sort();
    expect(new Set(firstEpoch).size).toBe(8);
    for (let batchIndex = 0; batchIndex < trainBatch.mock.calls.length; batchIndex += 3) {
        const steering = trainBatch.mock.calls.slice(batchIndex, batchIndex + 3)
            .flatMap(([batch]) => batch.map(({ plan }) => plan[0].action.steering)).sort();
        expect(steering).toEqual(firstEpoch);
    }
    expect(JSON.parse(savedJson).model.steps).toBe(24);
    expect(JSON.parse(savedJson).configuration).toMatchObject(trainingSettings);
    const write = jest.mocked(window.drivingModelFiles!.write);
    write.mockClear();
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await finishRecordedRun(300);
    expect(screen.getByText(/Recorded plan training complete/)).toBeInTheDocument();
    expect(write.mock.calls.map(([, json]) => JSON.parse(json).model.steps)).toEqual([32, 40, 48]);

    view.unmount(); await flush();
    await loadRecording();
    expect(screen.getByRole('spinbutton', { name: 'Recorded batch size' })).toHaveValue(3);
    expect(screen.getByRole('spinbutton', { name: 'GPU batch size' })).toHaveValue(2);
    expect(screen.getByRole('spinbutton', { name: 'Recorded epochs' })).toHaveValue(3);
});

it.each([1, 4])('samples by plan weight and excludes zero weights with batch size %d', async (batchSize) => {
    const document = JSON.parse(savedJson);
    document.configuration.recordedBatchSize = batchSize;
    document.configuration.recordedSamplingWeights = { ...emptyRecordedSamplingWeights(), Warmup: 75, Hairpin: 25,
        'Unspecified corner type': 1, 'Unspecified corner angle': 1, 'Unspecified action': 1 };
    document.configuration.actions.planTimesSeconds = [0, 0.1, 0.2];
    savedJson = JSON.stringify(document);
    mockFrames = [
        ...recordedManeuverClip('Warmup', 4, 0),
        ...[0.4, 0.5, 0.6, 0.7].flatMap(steering => recordedManeuverClip('Hairpin', 4, steering)),
        ...recordedManeuverClip('Chicane', 4, 0.8),
    ];
    const trainBatch = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    await loadPreparedRecording();

    const train = screen.getByRole('button', { name: 'Start' });
    fireEvent.click(train); await finishRecordedRun();
    expect(mockDecodedReplays).toBe(1);
    expect(trainBatch.mock.calls.map(([batch]) => batch.length)).toEqual(batchSize === 1 ? [1, 1, 1, 1] : [4]);
    const steeringByExample = trainBatch.mock.calls.flatMap(([batch]) => batch.map(({ plan }) => plan[0].action.steering));
    expect(new Set(steeringByExample).size).toBe(3);
    expect(steeringByExample.filter(value => value === 0)).toHaveLength(2);
    expect(steeringByExample.every(steering => [0, 0.4, 0.5, 0.6, 0.7].includes(steering))).toBe(true);
    expect(screen.getByText(/Recorded plan training complete/)).toBeInTheDocument();
});

it('trains on the exact vision features and telemetry paired during replay', async () => {
    const fixture = trainingFixture();
    const sample = (time: number, steering: number) => JSON.stringify({
        ...fixture.live.currentTelemetry, Graphics_analyst_session_time: time, Physics_steer_angle: steering,
    });
    const depthIndex = fixture.observation.vision.features.length - 1;
    const depthAtTime = new Map<number, number>();
    const steeringAtTime = new Map<number, number>();
    const pairedFrames = (count: number, start: number, clipLabel: string) => {
        const times = Array.from({ length: count }, (_, index) => start + index / 10);
        const session = parseRecordedDrivingSession([sample(0, 0), sample(start - 0.2, 0), sample(start - 0.1, 0),
            ...times.flatMap(time => [sample(time, 0), sample(time + 0.025, 0.6)])].join('\n'), 'acc');
        const currentFrames = times.map((_, index): RecordedDrivingFrame => {
            const telemetry = session.rows[4 + index * 2];
            return { session, videoSeconds: telemetry.timeSeconds, telemetry, clipLabel, startsRange: index === 0 };
        });
        return mockIncludeRecordedContext(currentFrames).map(frame => {
            const features = fixture.observation.vision.features.slice();
            features[depthIndex] = (frame.telemetry!.index + 1) / (session.rows.length + 1);
            depthAtTime.set(frame.telemetry!.timeSeconds * 1000, features[depthIndex]);
            steeringAtTime.set(frame.telemetry!.timeSeconds * 1000, frame.telemetry!.sample.Physics_steer_angle!);
            return { ...frame, vision: { ...fixture.observation.vision, features } };
        });
    };
    mockFrames = [...pairedFrames(7, 0.3, 'Warmup'), ...pairedFrames(3, 10, 'Warmup')];
    const trainBatch = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');

    await loadPreparedRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await finishRecordedRun();

    expect(screen.getByText(/Recorded plan training complete/)).toBeInTheDocument();
    const plans = trainBatch.mock.calls.flatMap(([batch]) => batch);
    expect(plans).toHaveLength(2);
    expect(JSON.parse(savedJson).model.steps).toBe(plans.length);
    expect(JSON.parse(savedJson).configuration.segmentationLabels).toEqual(fixture.observation.vision.classNames);
    for (const { input } of plans) {
        expect(input.vision.features[depthIndex]).toBe(depthAtTime.get(input.recurrent!.capturedAt));
        expect(input.features[56]).toBe(steeringAtTime.get(input.recurrent!.capturedAt));
        expect(input.vision.classNames).toEqual(fixture.observation.vision.classNames);
        expect(input.history).toHaveLength(3);
        for (const { capturedAt, features, vision } of input.history) {
            expect(features[56]).toBe(steeringAtTime.get(capturedAt));
            expect(vision.features[depthIndex]).toBe(depthAtTime.get(capturedAt));
            expect(vision.classNames).toEqual(fixture.observation.vision.classNames);
        }
    }
});

it('archives all extracted frames, including ones with no usable vision', async () => {
    const { session: source, vision } = mockFrames[0];
    const session = parseRecordedDrivingSession(Array.from({ length: 15 }, (_, index) => JSON.stringify({
        ...source.rows[0].sample, Graphics_analyst_session_time: index / 10,
    })).join('\n'), 'acc');
    mockFrames = session.rows.slice(3).map((row, index) => ({ session, videoSeconds: row.timeSeconds, telemetry: row,
        vision: index === 2 ? undefined : vision, startsRange: index === 0 || index === 6,
        clipLabel: index < 6 ? 'Warmup' : 'Unlabeled' }));

    await loadRecording();
    await prepareRecording();

    expect(mockDecodedReplays).toBe(1);
    expect(screen.getByText('18 frames across 2 prepared clips.')).toBeInTheDocument();
    expect(screen.getByText('Segmentation or depth is unavailable for 1 frame.')).toBeInTheDocument();
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
});

it('keeps decoded pairs shared by overlapping ranges in one partition', async () => {
    const source = mockFrames;
    mockFrames = [
        ...source.slice(0, 4).map((frame, index) => ({ ...frame, startsRange: index === 0 })),
        ...source.slice(2).map((frame, index) => ({ ...frame, startsRange: index === 0 })),
    ];
    await loadRecording();
    await prepareRecording();
    const seen = new Map<number, string>();
    let repeated = 0;
    await forEachPreparedRecordedClip(workingFolder, async (_clip, frames, partitionAt) => {
        for await (const { videoSampleTime } of frames) {
            const partition = partitionAt(videoSampleTime);
            if (seen.has(videoSampleTime)) {
                expect(seen.get(videoSampleTime)).toBe(partition);
                repeated++;
            }
            seen.set(videoSampleTime, partition);
        }
    }, () => true);
    expect(repeated).toBe(5);
    expect(new Set(seen.values())).toEqual(new Set(['train', 'validation']));
});

it('samples across simulators and tracks and loads each circuit map once', async () => {
    const fixture = trainingFixture();
    const loadMaps = jest.mocked(loadRecordedDrivingMaps);
    loadMaps.mockClear().mockImplementation(async ({ game, rows }) => {
        const track = rows[0].sample.Static_track!;
        return new Map([[track, { ...circuitMapFixture(), game, source_track_key: track, circuit_name: track }]]);
    });
    const recordings = [
        { game: 'acc', track: 'monza', frames: 7 },
        { game: 'acc', track: 'spa', frames: 3 },
        { game: 'iracing', track: 'monza', frames: 5 },
    ] as const;
    mockFrames = recordings.flatMap(({ game, track, frames }) => {
        const session = parseRecordedDrivingSession(Array.from({ length: frames + 3 }, (_, index) => JSON.stringify({
            ...fixture.live.currentTelemetry, Static_track: track, Graphics_analyst_session_time: index / 10,
        })).join('\n'), game);
        return session.rows.slice(3).map((row, index) => ({ session, recordingId: session.id, startsRange: index === 0,
            videoSeconds: row.timeSeconds, telemetry: row, vision: fixture.observation.vision, clipLabel: 'Warmup' }));
    });

    await loadPreparedRecording();
    loadMaps.mockClear();
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await finishRecordedRun();

    expect(screen.getByText(/Recorded plan training complete/)).toBeInTheDocument();
    expect(JSON.parse(savedJson).model.steps).toBe(2);
    expect(loadMaps).toHaveBeenCalledTimes(recordings.length);
    expect(new Set(loadMaps.mock.calls.map(([{ game, rows }]) => `${game}/${rows[0].sample.Static_track}`)))
        .toEqual(new Set(recordings.map(({ game, track }) => `${game}/${track}`)));
});
