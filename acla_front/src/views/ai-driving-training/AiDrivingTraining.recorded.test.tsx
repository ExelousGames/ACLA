import trainingLabels from 'data/recorded-training-labels.json';
import { mockDrivingGpu } from './driving-gpu-test-model';
import React from 'react';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import AiDrivingTraining from './AiDrivingTraining';
import { DrivingPolicy, emptyTrainingDocument } from './driving-policy';
import { DrivingDynamicsModel } from './driving-mpc';
import { cloneConfig, DEFAULT_DRIVING_CONFIG, emptyRecordedSamplingWeights } from './driving-model-config';
import type { DrivingPolicyInput } from './driving-memory';
import { circuitMapFixture, trainingFixture, withFixtureVision } from './training-fixtures';
import { parseRecordedDrivingSession } from './recorded-driving-session';
import type { RecordedDrivingFrame, RecordedFrameViewerHandle } from './RecordedFrameViewer';
import { loadRecordedDrivingReferences } from './recorded-driving-reference';
import { RecordedDrivingEvaluation } from './driving-recorded-evaluation';
import { loadPreparedRecordedSamples, recordedPreparationKey } from './driving-prepared-samples';

let mockFrames: RecordedDrivingFrame[] = [];
let mockWaitForCancel = false;
let mockDecodedReplays = 0;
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

jest.mock('contexts/OperationComponentRefContext', () => ({ useOptionalOperationComponentRefDirectory: () => null }));
jest.mock('./recorded-driving-reference', () => ({
    ...jest.requireActual('./recorded-driving-reference'), loadRecordedDrivingReferences: jest.fn(),
}));
jest.mock('./RecordedFrameViewer', () => {
    const React = require('react');
    return { __esModule: true, default: React.forwardRef((props: any, ref: any) => {
        const replay: RecordedFrameViewerHandle['replay'] = async (consume, signal, onProgress) => {
            mockDecodedReplays++;
            const replayFrames = mockIncludeRecordedContext(mockFrames);
            const totalFrames = replayFrames.length;
            let processedFrames = 0;
            onProgress?.({ recordingNumber: 1, recordingCount: 1, processedFrames, totalFrames });
            for (const frame of replayFrames) {
                if (signal.aborted) return;
                await consume(frame);
                processedFrames++;
                onProgress?.({ recordingNumber: 1, recordingCount: 1, processedFrames, totalFrames });
            }
            if (mockWaitForCancel && !signal.aborted) await new Promise<void>((resolve) => signal.addEventListener('abort', () => resolve(), { once: true }));
        };
        React.useImperativeHandle(ref, () => ({
            replay,
            countTrainingClips: () => mockSelectedTrainingClips,
            trainingClipLabels: () => Array.from(new Set(mockFrames.map(({ clipLabel }) => clipLabel ?? null))),
        }));
        return <>
            <button disabled={props.disabled} onClick={() => props.onWorkingFolderChange?.(mockWorkingFolder)}>Pick test working folder</button>
            <button disabled={props.disabled} onClick={() => {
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

function mockPreparedSampleStorage() {
    type Store = { metadata: unknown; batches: unknown[][] };
    const pending = new Map<string, unknown[][]>();
    const stores = new Map<string, Store>();
    window.preparedDrivingSamples = {
        selectWorkingFolder: jest.fn(async () => workingFolder),
        begin: jest.fn(async (folder) => {
            pending.set(folder, []);
            return folder;
        }),
        append: jest.fn(async (token, batch) => { pending.get(token)!.push(batch); }),
        commit: jest.fn(async (token, metadata) => {
            stores.set(token, { metadata, batches: pending.get(token)! });
            pending.delete(token);
        }),
        cancel: jest.fn(async (token) => { pending.delete(token); }),
        open: jest.fn(async (folder) => {
            const store = stores.get(folder);
            return store ? { token: folder, metadata: store.metadata, batchCount: store.batches.length } : null;
        }),
        read: jest.fn(async (token, batch) => stores.get(token)!.batches[batch]),
        close: jest.fn(async () => undefined),
    };
}

beforeEach(() => {
    jest.useFakeTimers(); mockDrivingGpu(); mockWaitForCancel = false;
    mockDecodedReplays = 0; mockSelectedTrainingClips = 1; mockWorkingFolder = workingFolder;
    mockPreparedSampleStorage();
    const fixture = trainingFixture(1000);
    const session = parseRecordedDrivingSession(Array.from({ length: 13 }, (_, index) => JSON.stringify({ ...fixture.live.currentTelemetry,
        Graphics_analyst_session_time: index / 10, Graphics_status: 2 })).join('\n'), 'acc');
    mockFrames = session.rows.slice(3).map((row) => ({ session, videoSeconds: row.timeSeconds,
        telemetry: row, vision: fixture.observation.vision }));
    (loadRecordedDrivingReferences as jest.Mock).mockResolvedValue({ laps: [fixture.referenceLap], maps: new Map([['monza', fixture.circuitMap]]) });
    const config = cloneConfig(); config.network.hiddenUnits = 2; config.network.cameraProjectionUnits = 2;
    config.recordedEpochCount = 1;
    config.actions.planTimesSeconds = [0];

    savedJson = JSON.stringify(emptyTrainingDocument(config));
    window.drivingModelFiles = { current: jest.fn(async () => 'C:/models/test.json'), choose: jest.fn(), select: jest.fn(),
        read: jest.fn(async () => savedJson), write: jest.fn(async (_path, json) => { savedJson = json; }) };
    window.virtualController = { connect: jest.fn(), apply: jest.fn(), disconnect: jest.fn(async () => undefined), installAccPreset: jest.fn() };
});
afterEach(async () => { await flush(); delete window.drivingModelFiles; delete window.virtualController;
    delete window.preparedDrivingSamples;
    localStorage.removeItem(trainingSeedKey); jest.restoreAllMocks(); jest.useRealTimers(); });

async function openRecordedTraining() {
    const view = render(<AiDrivingTraining onOpenLiveSession={() => undefined} />); await flush();
    expect(screen.getByLabelText('AI observation input source')).toHaveValue('live');
    fireEvent.change(screen.getByLabelText('AI observation input source'), { target: { value: 'recorded' } });
    fireEvent.click(screen.getByRole('button', { name: 'Pick test working folder' })); await flush();
    return view;
}

async function loadRecording() {
    const view = await openRecordedTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Load test recording' })); await flush();
    act(() => { jest.advanceTimersByTime(250); }); await flush();
    return view;
}

const prepareSamplesCheckbox = () => screen.getByRole<HTMLInputElement>('checkbox', { name: 'Prepare training samples' });
const evaluateClipsButton = () => screen.getByRole('button', { name: 'Evaluate clips' });

async function evaluateClips(turns?: number) {
    fireEvent.click(evaluateClipsButton());
    await flush(turns);
    for (let yieldCount = 0; yieldCount < 40 && screen.queryByText(/Evaluating held-out clips/); yieldCount++) {
        act(() => { jest.advanceTimersByTime(0); });
        await flush(turns);
    }
    expect(screen.getByText(/Clip evaluation complete/)).toBeInTheDocument();
}

function setPrepareSamples(checked: boolean) {
    const checkbox = prepareSamplesCheckbox();
    expect(checkbox).toBeEnabled();
    if (checkbox.checked !== checked) fireEvent.click(checkbox);
    expect(checkbox.checked).toBe(checked);
}

async function readSavedSamples() {
    const key = recordedPreparationKey(JSON.parse(savedJson).configuration);
    const saved = await loadPreparedRecordedSamples(workingFolder, key);
    if (!saved) throw new Error('Expected prepared samples in the working folder');
    return saved;
}

function recordedSacClip(clipLabel: string, frameCount: number, steering: number | ((index: number) => number)): RecordedDrivingFrame[] {
    const { session: source, vision } = mockFrames[0];
    const session = parseRecordedDrivingSession(Array.from({ length: frameCount + 3 }, (_, index) => JSON.stringify({
        ...source.rows[0].sample, Graphics_analyst_session_time: index / 10,
        Graphics_normalized_car_position: 0.1 + index * 0.0075,
        Physics_steer_angle: typeof steering === 'number' ? steering : steering(Math.max(0, index - 3)),
    })).join('\n'), 'acc');
    return session.rows.slice(3).map((row, index) => ({
        session, recordingId: session.id, telemetrySourceId: session.id, clipId: session.id, clipLabel,
        startsRange: index === 0, videoSeconds: row.timeSeconds, telemetry: row, vision,
    }));
}

function expectConsecutiveInput(input: DrivingPolicyInput, intervalMs = 100) {
    const time = Math.round(input.recurrent!.capturedAt);
    expect(input.history.map(frame => Math.round(frame.capturedAt)))
        .toEqual([time - intervalMs * 3, time - intervalMs * 2, time - intervalMs]);
}

it('counts selected training clips without a model or frame replay', async () => {
    window.drivingModelFiles!.current = jest.fn(async () => null);
    mockSelectedTrainingClips = 27;
    const initializeGpu = jest.spyOn(DrivingPolicy.prototype, 'initializeGpu');
    await loadRecording();
    expect(screen.getByRole('button', { name: 'Start' })).toBeDisabled();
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

it('trains and separately evaluates a local recording without connecting or writing virtual controls', async () => {
    const predict = jest.spyOn(DrivingPolicy.prototype, 'predictRecordedPlanAsync');
    mockFrames = [...mockFrames, ...recordedSacClip('Hairpin', 4, 0.5)];
    const view = await loadRecording();
    const trainingSection = within(screen.getByRole('region', { name: 'Training' }));
    expect(screen.queryByRole('button', { name: 'Connect wheel' })).not.toBeInTheDocument();
    expect(trainingSection.queryByRole('combobox', { name: 'Recorded training method' })).not.toBeInTheDocument();
    expect(trainingSection.getByRole('button', { name: 'Start' })).toBeEnabled();
    fireEvent.click(trainingSection.getByRole('button', { name: 'Start' })); await flush();
    expect(mockDecodedReplays).toBe(1);
    expect(JSON.parse(savedJson).model.steps).toBe(1);
    expect(screen.getByText(/SAC reinforcement learning complete/)).toBeInTheDocument();
    expect(predict).not.toHaveBeenCalled();
    expect(screen.queryByRole('heading', { name: 'Clip evaluation' })).not.toBeInTheDocument();
    const trained = savedJson;
    const write = jest.mocked(window.drivingModelFiles!.write);
    write.mockClear();
    setPrepareSamples(false);
    await evaluateClips();
    expect(mockDecodedReplays).toBe(1);
    expect(predict).toHaveBeenCalled();
    expect(write).not.toHaveBeenCalled();
    expect(savedJson).toBe(trained);
    fireEvent.change(screen.getByLabelText('Driving aggression'), { target: { value: '73' } }); await flush();
    expect(JSON.parse(savedJson).configuration.aggression).toBe(73);
    fireEvent.keyDown(window, { key: 'Escape' }); await flush();
    expect(window.virtualController!.connect).not.toHaveBeenCalled();
    expect(window.virtualController!.apply).not.toHaveBeenCalled();
    view.unmount(); await flush();
    expect(window.virtualController!.apply).not.toHaveBeenCalled();
});

it('prepares fresh samples on every checked Start and reuses them after reopening with preparation unchecked', async () => {
    const trainBatch = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedSacAsync');
    const storage = window.preparedDrivingSamples!;
    mockFrames = [...mockFrames, ...recordedSacClip('Hairpin', 4, 0.5)];
    const view = await loadRecording();
    const train = screen.getByRole('button', { name: 'Start' });
    expect(prepareSamplesCheckbox()).toBeChecked();
    expect(screen.queryByRole('button', { name: 'Start preparing' })).not.toBeInTheDocument();
    setPrepareSamples(false);
    setPrepareSamples(true);
    await flush();
    expect(mockDecodedReplays).toBe(0);
    expect(storage.begin).not.toHaveBeenCalled();
    expect(trainBatch).not.toHaveBeenCalled();
    expect(train).toBeEnabled();
    fireEvent.click(train); await flush();
    expect(storage.begin).toHaveBeenCalledWith(workingFolder);
    expect(storage.commit).toHaveBeenCalledTimes(1);
    expect(storage.commit).toHaveBeenCalledWith(workingFolder, expect.objectContaining({ sampleCount: 2 }));
    expect(screen.getByText('2 prepared samples.')).toBeInTheDocument();
    expect(trainBatch).toHaveBeenCalled();
    expect(jest.mocked(storage.commit).mock.invocationCallOrder[0]).toBeLessThan(trainBatch.mock.invocationCallOrder[0]);
    expect(screen.getByText(/SAC reinforcement learning complete/)).toBeInTheDocument();

    trainBatch.mockClear();
    expect(prepareSamplesCheckbox()).toBeChecked();
    fireEvent.click(train); await flush();
    expect(mockDecodedReplays).toBe(2);
    expect(storage.commit).toHaveBeenCalledTimes(2);
    expect(trainBatch).toHaveBeenCalled();
    expect(jest.mocked(storage.commit).mock.invocationCallOrder[1]).toBeLessThan(trainBatch.mock.invocationCallOrder[0]);

    view.unmount(); await flush();
    await openRecordedTraining();
    const reopenedTrain = screen.getByRole('button', { name: 'Start' });
    expect(reopenedTrain).toBeDisabled();
    setPrepareSamples(false);
    expect(reopenedTrain).toBeEnabled();
    trainBatch.mockClear();
    fireEvent.click(reopenedTrain); await flush();

    expect(trainBatch).toHaveBeenCalled();
    expect(screen.getByText(/SAC reinforcement learning complete/)).toBeInTheDocument();
    expect(mockDecodedReplays).toBe(2);
    expect(storage.commit).toHaveBeenCalledTimes(2);
    expect(storage.open).toHaveBeenCalledWith(workingFolder);
    expect(storage.read).toHaveBeenCalled();
});

it('requires compatible saved samples in the selected working folder when preparation is unchecked', async () => {
    const trainBatch = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedSacAsync');
    await loadRecording();
    const train = screen.getByRole('button', { name: 'Start' });
    fireEvent.click(train); await flush();
    expect(trainBatch).toHaveBeenCalled();
    trainBatch.mockClear();

    setPrepareSamples(false);
    mockWorkingFolder = 'C:/other-recordings';
    fireEvent.click(screen.getByRole('button', { name: 'Pick test working folder' }));
    expect(train).toBeEnabled();
    fireEvent.click(train); await flush();
    expect(window.preparedDrivingSamples!.open).toHaveBeenLastCalledWith(mockWorkingFolder);
    expect(screen.getByRole('alert')).toHaveTextContent(/no prepared training samples were found/i);
    expect(trainBatch).not.toHaveBeenCalled();

    mockWorkingFolder = workingFolder;
    fireEvent.click(screen.getByRole('button', { name: 'Pick test working folder' }));
    const aggression = screen.getByRole<HTMLInputElement>('slider', { name: 'Driving aggression' });
    const originalAggression = aggression.value;
    fireEvent.change(aggression, { target: { value: '73' } }); await flush();
    fireEvent.click(train); await flush();
    expect(window.preparedDrivingSamples!.open).toHaveBeenLastCalledWith(workingFolder);
    expect(screen.getByRole('alert')).toHaveTextContent(/different settings/i);
    expect(trainBatch).not.toHaveBeenCalled();

    fireEvent.change(aggression, { target: { value: originalAggression } }); await flush();
    fireEvent.click(train); await flush();
    expect(window.preparedDrivingSamples!.open).toHaveBeenLastCalledWith(workingFolder);
    expect(trainBatch).toHaveBeenCalled();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(mockDecodedReplays).toBe(1);
});

it('does not start fitting if saving prepared samples fails', async () => {
    const trainBatch = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedSacAsync');
    const storage = window.preparedDrivingSamples!;
    jest.mocked(storage.commit).mockRejectedValueOnce(new Error('Test sample save failure'));
    await loadRecording();

    const train = screen.getByRole('button', { name: 'Start' });
    fireEvent.click(train); await flush();
    expect(screen.getByRole('alert')).toHaveTextContent('Test sample save failure');
    expect(storage.cancel).toHaveBeenCalledWith(workingFolder);
    expect(trainBatch).not.toHaveBeenCalled();
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
    expect(train).toBeEnabled();
});

it('prepares full five-second plans every 500 ms from the first usable start and reuses their exact targets', async () => {
    const document = JSON.parse(savedJson);
    document.configuration.actions.planTimesSeconds = DEFAULT_DRIVING_CONFIG.actions.planTimesSeconds;
    savedJson = JSON.stringify(document);
    const training = recordedSacClip('Warmup', 68, (index) => index / 100);
    for (let index = 0; index < 3; index++) training[index] = { ...training[index], vision: undefined };
    mockFrames = [...training, ...recordedSacClip('Hairpin', 53, 0)];
    const trainSac = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedSacAsync');
    const predict = jest.spyOn(DrivingPolicy.prototype, 'predictRecordedPlanAsync');
    const view = await loadRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await flush(400);

    expect(screen.getByText(/SAC reinforcement learning complete/)).toBeInTheDocument();
    const readPlans = () => trainSac.mock.calls.flatMap(([batch]) => batch).map(({ input, plan }) => {
        expectConsecutiveInput(input);
        return { start: Math.round(input.recurrent!.capturedAt), targets: plan?.map(({ step, action }) => ({ step, action })) };
    }).sort((left, right) => left.start - right.start);
    const plans = readPlans();
    expect(plans.map(({ start }) => start)).toEqual([900, 1400, 1900]);
    const { samples, sampleCount } = await readSavedSamples();
    expect(sampleCount).toBe(4);
    const trainingSamples = samples.filter(({ partition }) => partition === 'train');
    expect(trainingSamples.map(({ startSeconds }) => Math.round(startSeconds * 1000))).toEqual([900, 1400, 1900]);
    expect(trainingSamples.map(({ endSeconds, startSeconds }) => Math.round((endSeconds - startSeconds) * 1000)))
        .toEqual([5000, 5000, 5000]);
    expect(trainingSamples.map(({ targets }) => targets.length)).toEqual([51, 51, 51]);
    expect(screen.getByText('4 prepared samples.')).toBeInTheDocument();
    expect(predict).not.toHaveBeenCalled();
    for (const { start, targets } of plans) {
        expect(targets?.map(({ step }) => step)).toEqual(Array.from({ length: 51 }, (_, step) => step));
        expect(targets?.[0].action.steering).toBeCloseTo((start - 200) / 10000);
        expect(targets?.[50].action.steering).toBeCloseTo((start - 200) / 10000 + 0.5);
    }

    view.unmount(); await flush();
    await openRecordedTraining();
    setPrepareSamples(false);
    trainSac.mockClear();
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await flush(400);
    expect(screen.getByText(/SAC reinforcement learning complete/)).toBeInTheDocument();
    expect(readPlans()).toEqual(plans);
    expect(mockDecodedReplays).toBe(1);
    await evaluateClips(400);
    for (const [input] of predict.mock.calls) expectConsecutiveInput(input);
    expect(predict).toHaveBeenCalledTimes(1);
});

it('graphs the saved model’s full action plan against a held-out clip', async () => {
    const configuration = JSON.parse(savedJson).configuration;
    configuration.actions.planTimesSeconds = [0, 0.1];
    const { observation } = trainingFixture();
    const initial = new DrivingPolicy(observation.context, observation.features.length, () => 0.25, withFixtureVision(configuration)).checkpoint();
    initial.model.steps = 10;
    savedJson = JSON.stringify(initial);
    const training = recordedSacClip('Warmup', 12, 0.9);
    const holdout = recordedSacClip('Hairpin', 4, 0.4);
    holdout[0].session.rows.forEach((row, index) => {
        row.sample = { ...row.sample, Graphics_player_car_id: 4, Graphics_car_id: [4],
            Graphics_car_coordinates: [{ x: 100, y: index * 2.5, z: 5 }],
            Physics_heading: 0, Physics_pitch: 0, Physics_roll: 0, Physics_speed_kmh: 90 };
    });
    mockFrames = [...training, ...holdout];
    const predict = jest.spyOn(DrivingPolicy.prototype, 'predictRecordedPlanAsync').mockImplementation(async function (this: DrivingPolicy) {
        expect(this.steps).toBe(10);
        return this.recordedForecastTimes.map((timeSeconds, step) => ({ timeSeconds,
            action: { pedal: step === 0 ? 0.3 : -0.5, steering: step === 0 ? 0.4 : -0.2, gear: 1 },
            speedKmh: step === 0 ? 90 : 75, localVelocity: [0, step === 0 ? 25 : 20, 0],
        }));
    });
    const consume = jest.spyOn(RecordedDrivingEvaluation.prototype, 'consume');
    const train = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedSacAsync');
    await loadRecording();

    await evaluateClips();
    expect(mockDecodedReplays).toBe(1);
    expect(predict).toHaveBeenCalled();
    expect(train).not.toHaveBeenCalled();
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
    const clip = screen.getByRole('combobox', { name: 'Clip' });
    const hairpin = within(clip).getByRole<HTMLOptionElement>('option', { name: /Hairpin/ });
    fireEvent.change(clip, { target: { value: hairpin.value } });
    for (const name of ['Pedal (%)', 'Steering (%)', 'Speed (km/h)', 'Lateral velocity (m/s)',
        'Forward velocity (m/s)', 'Vertical velocity (m/s)']) {
        expect(screen.getByRole('img', { name })).toBeInTheDocument();
    }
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

    fireEvent.click(screen.getByRole('button', { name: 'Load test recording' }));
    expect(screen.queryByRole('img', { name: 'Pedal (%)' })).not.toBeInTheDocument();
});

it('cancels evaluation in progress and can retry using the prepared split', async () => {
    mockFrames = [...mockFrames, ...recordedSacClip('Hairpin', 4, 0.5)];
    await loadRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await flush();
    expect(screen.getByText(/SAC reinforcement learning complete/)).toBeInTheDocument();
    const trained = savedJson;
    const write = jest.mocked(window.drivingModelFiles!.write);
    write.mockClear();
    setPrepareSamples(false);

    const runPrediction = DrivingPolicy.prototype.predictRecordedPlanAsync;
    let releasePrediction!: () => void;
    const pendingPrediction = new Promise<void>((resolve) => { releasePrediction = resolve; });
    const predict = jest.spyOn(DrivingPolicy.prototype, 'predictRecordedPlanAsync').mockImplementationOnce(async function (this: DrivingPolicy, input) {
        await pendingPrediction;
        return runPrediction.call(this, input);
    });
    fireEvent.click(evaluateClipsButton()); await flush();
    expect(predict).toHaveBeenCalledTimes(1);
    expect(evaluateClipsButton()).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Start' })).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Stop replay' }));
    releasePrediction(); await flush();
    expect(screen.queryByText(/Clip evaluation complete/)).not.toBeInTheDocument();
    expect(screen.queryByRole('img', { name: 'Pedal (%)' })).not.toBeInTheDocument();

    await evaluateClips();
    expect(mockDecodedReplays).toBe(1);
    expect(write).not.toHaveBeenCalled();
    expect(savedJson).toBe(trained);
});

it('trains recorded SAC across every epoch and saves completed checkpoints', async () => {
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
    const trainSac = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedSacAsync');
    const trainingSteering = (index: number) => 0.15 + index * 0.01;
    mockFrames = [4, 5, 6, 7, 8, 9].flatMap(count => recordedSacClip('Warmup', count, trainingSteering));
    const predict = jest.spyOn(DrivingPolicy.prototype, 'predictRecordedPlanAsync');
    await loadRecording();

    const trainingSection = within(screen.getByRole('region', { name: 'Training' }));
    const train = trainingSection.getByRole('button', { name: 'Start' });
    expect(train).toBeEnabled();

    fireEvent.click(train);
    expect(train).toBeDisabled();
    await flush();

    expect(await screen.findByText(/SAC reinforcement learning complete/)).toBeInTheDocument();
    expect(mockDecodedReplays).toBe(1);
    const batchSizes = trainSac.mock.calls.map(([batch]) => batch.length);
    expect(batchSizes.length).toBeGreaterThan(2);
    expect(batchSizes.every(size => size > 0 && size <= configuration.recordedBatchSize)).toBe(true);
    expect(batchSizes.slice(0, batchSizes.length / 2)).toEqual(batchSizes.slice(batchSizes.length / 2));
    const transitions = trainSac.mock.calls.flatMap(([batch]) => batch);
    expect(transitions.every(({ action, reward }) => action.pedal === 0.3 && action.steering < 0.31 && Number.isFinite(reward))).toBe(true);
    expect(transitions.some(({ reward }) => reward !== 0)).toBe(true);
    const reward = within(trainingSection.getByLabelText('Recorded human reward'));
    expect(reward.getByText('Scored training samples').nextElementSibling).toHaveTextContent(String(transitions.length / 2));
    const completeTransitions = transitions.filter(({ plan }) => plan?.length === 3);
    expect(completeTransitions.length).toBeGreaterThan(0);
    for (const { input, plan } of completeTransitions) {
        expect(plan?.map(({ step }) => step)).toEqual([0, 1, 2]);
        const originIndex = Math.round((input.recurrent!.capturedAt - 300) / 100);
        expectConsecutiveInput(input);
        plan?.forEach(({ input: executionInput }) => expectConsecutiveInput(executionInput));
        expect(plan?.map(({ action }) => action.steering)).toEqual([1, 2, 3].map(offset => trainingSteering(originIndex + offset)));
        expect(plan?.map(({ input: executionInput }) => Math.round(executionInput.recurrent!.capturedAt - input.recurrent!.capturedAt)))
            .toEqual([0, 100, 200]);
    }
    expect(predict).not.toHaveBeenCalled();
    const write = jest.mocked(window.drivingModelFiles!.write);
    expect(write.mock.calls.map(([, json]) => JSON.parse(json).model.steps)).toEqual([
        initial.model.steps + transitions.length / 2,
        initial.model.steps + transitions.length,
    ]);
    const trained = JSON.parse(savedJson).model;
    expect(trained.steps).toBe(initial.model.steps + transitions.length);
    expect(trained.criticPretrainingSteps).toBe(initial.model.criticPretrainingSteps);
    expect(trained.dynamics).toEqual(initial.model.dynamics);
    expect(trained.outputWeights).not.toEqual(initial.model.outputWeights);
    expect(trained.sac.criticWeights).not.toEqual(initial.model.sac.criticWeights);
    expect(trained.sac.targetCriticWeights).not.toEqual(initial.model.sac.targetCriticWeights);
    expect(window.virtualController!.connect).not.toHaveBeenCalled();
    expect(window.virtualController!.apply).not.toHaveBeenCalled();

    expect(train).toBeEnabled();
});

it('saves sampling weights and trains only on the weighted labels', async () => {
    const document = JSON.parse(savedJson);
    document.configuration.actions.planTimesSeconds = [0, 0.1, 0.2];
    savedJson = JSON.stringify(document);
    const trainSac = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedSacAsync');
    const training = recordedSacClip('Hairpin', 28, 0.5).map((frame, index) => {
        if (index >= 10) return index === 10 ? { ...frame, startsRange: true } : frame;
        frame.telemetry!.sample = { ...frame.telemetry!.sample, Physics_steer_angle: 0.15 };
        return { ...frame, clipLabel: 'Warmup', clipId: `${frame.clipId}-warmup` };
    });
    mockFrames = [...training, ...recordedSacClip('Chicane', 6, -0.5)];
    await loadRecording();
    const train = screen.getByRole('button', { name: 'Start' });
    const saveWeights = screen.getByRole('button', { name: 'Save sampling weights' });
    fireEvent.change(screen.getByRole('spinbutton', { name: 'Warmup (%)' }), { target: { value: '0' } });
    fireEvent.change(screen.getByRole('spinbutton', { name: 'Hairpin (%)' }), { target: { value: '4' } });
    expect(train).toBeDisabled();
    expect(saveWeights).toBeEnabled();

    fireEvent.click(saveWeights); await flush();
    expect(JSON.parse(savedJson).configuration.recordedSamplingWeights).toMatchObject({ Warmup: 0, Hairpin: 4 });
    expect(train).toBeEnabled();
    fireEvent.click(train); await flush();

    expect(await screen.findByText(/SAC reinforcement learning complete/)).toBeInTheDocument();
    const trainSteering = trainSac.mock.calls.flatMap(([batch]) => batch.map(({ action }) => action.steering));
    expect(trainSteering.length).toBeGreaterThan(0);
    expect(new Set(trainSteering)).toEqual(new Set([0.5]));
});

it('restores the saved model when recorded SAC training stops after its first batch', async () => {
    const configuration = JSON.parse(savedJson).configuration;
    configuration.recordedBatchSize = 1;
    configuration.actions.planTimesSeconds = [0, 0.1, 0.2];
    const { observation } = trainingFixture();
    const initial = new DrivingPolicy(observation.context, observation.features.length, () => 0.25, withFixtureVision(configuration)).checkpoint();
    savedJson = JSON.stringify(initial);
    const trainBatch = DrivingPolicy.prototype.trainRecordedSacAsync;
    let releaseBatch!: () => void;
    const pendingBatch = new Promise<void>((resolve) => { releaseBatch = resolve; });
    let attemptedBatches = 0;
    const trainSac = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedSacAsync').mockImplementation(async function (
        this: DrivingPolicy, batch, active,
    ) {
        if (++attemptedBatches === 2) await pendingBatch;
        return trainBatch.call(this, batch, active);
    });
    mockFrames = [4, 5, 6].flatMap(count => recordedSacClip('Warmup', count, 0.15));
    await loadRecording();

    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await flush();
    expect(trainSac).toHaveBeenCalledTimes(2);
    expect(screen.getByRole('progressbar', { name: 'SAC reinforcement learning progress' }).getAttribute('aria-valuetext'))
        .toMatch(/Epoch 1 of 1 · 1 \/ \d+ batches completed/);
    fireEvent.click(screen.getByRole('button', { name: 'Stop replay' }));
    releaseBatch(); await flush();

    expect(screen.queryByRole('progressbar', { name: 'SAC reinforcement learning progress' })).not.toBeInTheDocument();
    expect(trainSac).toHaveBeenCalledTimes(2);
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Save model' })); await flush();
    expect(window.drivingModelFiles!.write).toHaveBeenCalledTimes(1);
    expect(JSON.parse(savedJson).model).toEqual(initial.model);
});

it('keeps the most complete short clip for training and evaluates the remaining clip', async () => {
    const document = JSON.parse(savedJson);
    document.configuration.actions.planTimesSeconds = [0, 0.1, 0.2, 0.3];
    document.configuration.recordedSamplingWeights = { ...emptyRecordedSamplingWeights(), Warmup: 50, Hairpin: 50 };
    savedJson = JSON.stringify(document);
    mockFrames = [...recordedSacClip('Warmup', 4, 0.15), ...recordedSacClip('Hairpin', 3, 0.5)];
    const trainSac = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedSacAsync');
    const consume = jest.spyOn(RecordedDrivingEvaluation.prototype, 'consume');
    await loadRecording();

    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await flush();

    expect(await screen.findByText(/SAC reinforcement learning complete/)).toBeInTheDocument();
    const training = trainSac.mock.calls.flatMap(([batch]) => batch.map(({ action, plan }) => ({
        steering: action.steering, steps: plan?.map(({ step }) => step),
    })));
    expect(training).toEqual([{ steering: 0.15, steps: [0, 1, 2] }]);
    const { samples } = await readSavedSamples();
    expect(samples.map(({ partition, startSeconds, endSeconds }) => [partition, Math.round((endSeconds - startSeconds) * 1000)]))
        .toEqual([['train', 300], ['validation', 200]]);
    setPrepareSamples(false);
    await evaluateClips();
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

it('keeps a chronological SAC holdout separate from training histories and future targets', async () => {
    const document = JSON.parse(savedJson);
    document.configuration.actions.planTimesSeconds = DEFAULT_DRIVING_CONFIG.actions.planTimesSeconds;
    savedJson = JSON.stringify(document);
    mockFrames = recordedSacClip('Warmup', 112, 0.15);
    const trainSac = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedSacAsync');
    const evaluate = jest.spyOn(RecordedDrivingEvaluation.prototype, 'consume');
    await loadRecording();

    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await flush(400);

    expect(await screen.findByText(/SAC reinforcement learning complete/)).toBeInTheDocument();
    const trainingTimes = new Set<number>();
    for (const { plan } of trainSac.mock.calls.flatMap(([batch]) => batch)) {
        for (const { input } of plan ?? []) {
            const time = Math.round(input.recurrent!.capturedAt);
            trainingTimes.add(time);
            trainingTimes.add(time + 100);
            input.history.forEach(({ capturedAt }) => trainingTimes.add(Math.round(capturedAt)));
        }
    }
    expect(trainingTimes.size).toBeGreaterThan(0);
    expect(evaluate).not.toHaveBeenCalled();
    setPrepareSamples(false);
    await evaluateClips(400);
    expect(evaluate).toHaveBeenCalled();
    for (const [input, targets] of evaluate.mock.calls) {
        const time = Math.round(input.recurrent!.capturedAt);
        const validationTimes = [time, ...targets.map(({ step }) => time + (step + 1) * 100),
            ...input.history.map(({ capturedAt }) => Math.round(capturedAt))];
        expect(validationTimes.every(sample => !trainingTimes.has(sample))).toBe(true);
    }
});

it('shows shared sample preparation progress and can stop collecting frames without replacing the checkpoint', async () => {
    mockWaitForCancel = true;
    const trainSac = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedSacAsync');
    const originalJson = savedJson;
    await loadRecording();
    const trainingSection = within(screen.getByRole('region', { name: 'Training' }));
    const train = trainingSection.getByRole('button', { name: 'Start' });
    fireEvent.click(train); await flush();

    expect(trainingSection.getByRole('progressbar', { name: 'Training sample preparation progress' })).toBeInTheDocument();
    expect(trainingSection.queryByRole('progressbar', { name: 'SAC reinforcement learning progress' })).not.toBeInTheDocument();
    expect(train).toBeDisabled();
    expect(prepareSamplesCheckbox()).toBeDisabled();
    expect(screen.getByLabelText('AI observation input source')).toBeDisabled();
    fireEvent.click(trainingSection.getByRole('button', { name: 'Stop replay' })); await flush();

    expect(trainingSection.queryByRole('progressbar', { name: 'Training sample preparation progress' })).not.toBeInTheDocument();
    expect(train).toBeEnabled();
    expect(window.preparedDrivingSamples!.commit).not.toHaveBeenCalled();
    expect(trainSac).not.toHaveBeenCalled();
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
    expect(savedJson).toBe(originalJson);
});

it('locks source and model changes during replay and cancels before fitting', async () => {
    mockWaitForCancel = true;
    const trainBatch = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedSacAsync');
    const originalJson = savedJson;
    await loadRecording();
    const trainingSection = within(screen.getByRole('region', { name: 'Training' }));
    fireEvent.click(trainingSection.getByRole('button', { name: 'Start' }));
    const progress = trainingSection.getByRole('progressbar', { name: 'Training sample preparation progress' });
    expect(progress).toHaveAttribute('aria-valuetext', 'Preparing recorded training samples…');
    await flush();
    expect(progress).toHaveAttribute('value', '1');
    expect(progress).toHaveAttribute('aria-valuetext', 'Recording 1 of 1 · 13 / 13 frames processed');
    expect(screen.getByLabelText('AI observation input source')).toBeDisabled();
    expect(trainingSection.getByRole('spinbutton', { name: 'Warmup (%)' })).toBeDisabled();
    expect(trainingSection.getByRole('spinbutton', { name: 'Recorded batch size' })).toBeDisabled();
    expect(trainingSection.getByRole('spinbutton', { name: 'Recorded epochs' })).toBeDisabled();
    expect(trainingSection.getByText('Model file')).toBeInTheDocument();
    for (const name of ['New model', 'Open model', 'Save model']) {
        expect(trainingSection.getByRole('button', { name })).toBeDisabled();
    }
    fireEvent.click(trainingSection.getByRole('button', { name: 'Stop replay' })); await flush();
    expect(screen.getByText(/^Stopped\. Collecting samples from recording/)).toBeInTheDocument();
    expect(progress).not.toBeInTheDocument();
    expect(trainBatch).not.toHaveBeenCalled();
    expect(savedJson).toBe(originalJson);
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
    expect(screen.getByLabelText('AI observation input source')).toBeEnabled();
    expect(window.virtualController!.apply).not.toHaveBeenCalled();
});

it.each(['Stop replay', 'unmount'])('keeps the latest completed checkpoint after %s during later fitting', async (stop) => {
    const checkpoint = JSON.parse(savedJson);
    checkpoint.configuration.recordedEpochCount = 3;
    checkpoint.configuration.recordedBatchSize = 1;
    checkpoint.configuration.runtime.saveEverySteps = 1;
    savedJson = JSON.stringify(checkpoint);
    mockFrames = [4, 5, 6].flatMap(count => recordedSacClip('Warmup', count, 0.15));
    const trainRecordedBatch = DrivingPolicy.prototype.trainRecordedSacAsync;
    let releaseBatch!: () => void;
    const pendingBatch = new Promise<void>((resolve) => { releaseBatch = resolve; });
    let attemptedBatches = 0;
    const trainBatch = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedSacAsync').mockImplementation(async function (
        this: DrivingPolicy, batch, active,
    ) {
        attemptedBatches++;
        if (attemptedBatches === 4) await pendingBatch;
        return trainRecordedBatch.call(this, batch, active);
    });

    const view = await loadRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await flush();
    expect(trainBatch).toHaveBeenCalledTimes(4);
    expect(screen.getByRole('progressbar', { name: 'SAC reinforcement learning progress' }))
        .toHaveAttribute('aria-valuetext', 'Epoch 2 of 3 · 1 / 2 batches completed');
    const completedCheckpoint = savedJson;
    expect(JSON.parse(completedCheckpoint).model.steps).toBe(2);
    if (stop === 'unmount') view.unmount();
    else fireEvent.click(screen.getByRole('button', { name: stop }));
    releaseBatch(); await flush();

    expect(trainBatch).toHaveBeenCalledTimes(4);
    expect(window.drivingModelFiles!.write).toHaveBeenCalledTimes(1);
    expect(savedJson).toBe(completedCheckpoint);
    if (stop === 'Stop replay') {
        expect(screen.getByText(/^Stopped\..*Epoch 2 of 3.*1 \/ 2 batches completed/)).toBeInTheDocument();
        fireEvent.click(screen.getByRole('button', { name: 'Save model' })); await flush();
        expect(JSON.parse(savedJson).model).toEqual(JSON.parse(completedCheckpoint).model);
    }
});

it('keeps the previously saved checkpoint and can retry when writing a completed epoch fails', async () => {
    const document = JSON.parse(savedJson);
    document.configuration.recordedEpochCount = 2;
    savedJson = JSON.stringify(document);
    const write = jest.mocked(window.drivingModelFiles!.write);
    write.mockImplementationOnce(async (_path, checkpoint) => { savedJson = checkpoint; })
        .mockRejectedValueOnce(new Error('Test checkpoint write failure'));

    await loadRecording();
    const train = screen.getByRole('button', { name: 'Start' });
    fireEvent.click(train); await flush();
    expect(screen.getByRole('alert')).toHaveTextContent('Test checkpoint write failure');
    expect(JSON.parse(savedJson).model.steps).toBe(1);
    expect(write).toHaveBeenCalledTimes(2);

    setPrepareSamples(false);
    fireEvent.click(train); await flush();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.getByText(/SAC reinforcement learning complete/)).toBeInTheDocument();
    expect(mockDecodedReplays).toBe(1);
    expect(JSON.parse(savedJson).model.steps).toBe(3);
});

it('keeps the consumed frame visible during sample preparation between replay updates', async () => {
    mockFrames = mockFrames.slice(0, 6);
    mockFrames.forEach(({ telemetry }, index) => {
        telemetry!.sample = { ...telemetry!.sample, Physics_speed_kmh: 108 + index * 10 };
    });
    await loadRecording();
    mockWaitForCancel = true;
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await flush();
    const inputs = within(screen.getByLabelText('AI observation inputs'));
    const speed = () => inputs.getByText('Speed', { selector: 'dt' }).nextElementSibling;
    expect(screen.getByRole('button', { name: 'Stop replay' })).toBeEnabled();
    expect(speed()).toHaveTextContent('158.0 km/h');
    for (let tick = 0; tick < 3; tick++) {
        act(() => { jest.advanceTimersByTime(250); }); await flush();
        expect(speed()).toHaveTextContent('158.0 km/h');
    }
    fireEvent.click(screen.getByRole('button', { name: 'Stop replay' })); await flush();
});

it('keeps skipped sample errors visible during sample preparation between replay updates', async () => {
    await loadRecording();
    const lastRow = mockFrames[mockFrames.length - 1].telemetry!;
    lastRow.sample = { ...lastRow.sample, Graphics_status: 1 };
    mockWaitForCancel = true;
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await flush();
    const inputs = within(screen.getByLabelText('AI observation inputs'));
    const error = 'This recorded telemetry sample is not marked as running (Graphics_status = 2).';
    expect(inputs.getByText(error)).toBeInTheDocument();
    expect(inputs.getByText('Speed', { selector: 'dt' }).nextElementSibling).toHaveTextContent('—');
    act(() => { jest.advanceTimersByTime(750); }); await flush();
    expect(inputs.getByText(error)).toBeInTheDocument();
    expect(inputs.queryByText('Current frame ready')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Stop replay' })); await flush();
});

it('reports unavailable recording references and supports retry', async () => {
    (loadRecordedDrivingReferences as jest.Mock).mockRejectedValueOnce(new Error('Reference download failed.'));
    await loadRecording();
    expect(screen.getByText(/Could not load recorded training references/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Reload recorded references' })); await flush();
    act(() => { jest.advanceTimersByTime(250); }); await flush();
    const inputs = within(screen.getByLabelText('AI observation inputs'));
    expect(inputs.getByText('Current frame ready')).toBeInTheDocument();
    expect(inputs.getByText('3 consecutive previous frames required for policy input')).toBeInTheDocument();
});

it('trains one model across recordings and clears policy history between close ranges', async () => {
    const first = mockFrames.slice(0, 6).map((frame, index) => ({ ...frame, recordingName: 'first.mp4', startsRange: index === 0 || index === 2 }));
    const secondSession = { ...first[0].session, id: 'second' };
    const second = first.map((frame, index) => ({ ...frame, session: secondSession, recordingName: 'second.mp4', startsRange: index === 0 }));
    mockFrames = [...first, ...second];
    await loadRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await flush();
    expect(JSON.parse(savedJson).model.steps).toBe(2);
    expect(loadRecordedDrivingReferences).toHaveBeenCalledWith(secondSession);
    expect(screen.getByText(/SAC reinforcement learning complete/)).toBeInTheDocument();
});

it('saves a fixed sampling mix and trains on tagged origins', async () => {
    const { session: source, vision } = mockFrames[0];
    const session = parseRecordedDrivingSession(Array.from({ length: 15 }, (_, row) => {
        const index = Math.max(0, row - 3);
        return JSON.stringify({ ...source.rows[0].sample, Graphics_analyst_session_time: row / 10,
            Physics_gear: index < 4 ? 4 : 5, Physics_steer_angle: index >= 2 && index < 6 ? 0.3 : 0 });
    }).join('\n'), 'acc');
    mockFrames = session.rows.slice(3).map((row, index) => ({ session, videoSeconds: row.timeSeconds, telemetry: row,
        vision, startsRange: [0, 5, 8, 10].includes(index),
        clipLabel: index < 5 ? 'Warmup' : index < 8 ? 'Recover off track' : index < 10 ? 'Hairpin' : 'Shift up' }));
    await loadRecording();
    const weights = within(screen.getByRole('group', { name: 'Recorded training settings' }));
    const categories = [...trainingLabels, 'Unlabeled'];
    expect(weights.getAllByRole('spinbutton', { name: /\(%\)$/ })).toHaveLength(categories.length);
    categories.forEach((label) => expect(weights.getByRole('spinbutton', { name: `${label} (%)` })).toBeInTheDocument());
    expect(weights.queryByRole('spinbutton', { name: 'Race pace (%)' })).not.toBeInTheDocument();
    expect(weights.queryByRole('spinbutton', { name: 'Shifting (%)' })).not.toBeInTheDocument();
    expect(weights.queryByRole('spinbutton', { name: 'Cornering (%)' })).not.toBeInTheDocument();
    expect(weights.queryByRole('spinbutton', { name: 'Shift up (%)' })).not.toBeInTheDocument();
    const warmup = weights.getByRole('spinbutton', { name: 'Warmup (%)' });
    const hairpin = weights.getByRole('spinbutton', { name: 'Hairpin (%)' });
    const unlabeled = weights.getByRole('spinbutton', { name: 'Unlabeled (%)' });
    const saveWeights = weights.getByRole('button', { name: 'Save sampling weights' });
    expect(warmup).toHaveValue(4);
    expect(hairpin).toHaveValue(0);
    expect(unlabeled).toHaveValue(60);
    fireEvent.change(hairpin, { target: { value: '25' } });
    fireEvent.change(warmup, { target: { value: '15' } });
    expect(saveWeights).toBeDisabled();
    fireEvent.change(unlabeled, { target: { value: '24' } });
    expect(saveWeights).toBeEnabled();
    jest.mocked(window.drivingModelFiles!.write).mockRejectedValueOnce(new Error('Test save failure'));
    fireEvent.click(saveWeights); await flush();
    expect(screen.getByRole('alert')).toHaveTextContent('Test save failure');
    expect(saveWeights).toBeEnabled();
    fireEvent.click(saveWeights); await flush();
    expect(JSON.parse(savedJson).configuration.recordedSamplingWeights).toEqual({
        ...DEFAULT_DRIVING_CONFIG.recordedSamplingWeights, Warmup: 15, Hairpin: 25, Unlabeled: 24,
    });

    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await flush();
    expect(screen.getByText(/SAC reinforcement learning complete/)).toBeInTheDocument();
    expect(mockDecodedReplays).toBe(1);
    const trained = savedJson;
    fireEvent.change(warmup, { target: { value: '16' } });
    expect(screen.getByRole('button', { name: 'Start' })).toBeDisabled();
    expect(savedJson).toBe(trained);
    expect(warmup).toHaveValue(16);
    expect(JSON.parse(savedJson).configuration.recordedSamplingWeights.Warmup).toBe(15);
});

it('requires a valid whole recorded batch size and keeps the last saved value on save failure', async () => {
    await loadRecording();
    const batchSize = screen.getByRole('spinbutton', { name: 'Recorded batch size' });
    const saveBatchSize = screen.getByRole('button', { name: 'Save batch size' });
    const train = screen.getByRole('button', { name: 'Start' });
    const write = jest.mocked(window.drivingModelFiles!.write);
    expect(batchSize).toHaveValue(8);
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
    expect(JSON.parse(savedJson).configuration.recordedBatchSize).toBe(8);
    expect(batchSize).toHaveValue(256);
    expect(saveBatchSize).toBeEnabled();
    expect(train).toBeDisabled();

    fireEvent.click(saveBatchSize); await flush();
    expect(JSON.parse(savedJson).configuration.recordedBatchSize).toBe(256);
    expect(train).toBeEnabled();
});

it('defaults to ten recorded epochs and only saves a valid whole count', async () => {
    const document = JSON.parse(savedJson);
    document.configuration.recordedEpochCount = DEFAULT_DRIVING_CONFIG.recordedEpochCount;
    savedJson = JSON.stringify(document);
    await loadRecording();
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
    mockFrames = [0, 3, 6, 9].flatMap(offset => recordedSacClip('Warmup', 7 + offset, 0.15).slice(offset));

    const trainBatch = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedSacAsync');
    const predict = jest.spyOn(DrivingPolicy.prototype, 'predictRecordedPlanAsync');
    const runTrainingAndEvaluation = async () => {
        trainBatch.mockClear();
        predict.mockClear();
        fireEvent.click(screen.getByRole('button', { name: 'Start' })); await flush();
        expect(screen.getByText(/SAC reinforcement learning complete/)).toBeInTheDocument();
        expect(predict).not.toHaveBeenCalled();
        setPrepareSamples(false);
        await evaluateClips();
        return {
            trainingBatches: trainBatch.mock.calls.map(([batch]) => batch.map(({ input }) => input.recurrent!.capturedAt)),
            evaluationOrigins: predict.mock.calls.map(([input]) => input.recurrent!.capturedAt),
        };
    };

    const startingCheckpoint = savedJson;
    const view = await loadRecording();
    const seed = screen.getByRole('spinbutton', { name: 'Training seed' });
    const saveSeed = screen.getByRole('button', { name: 'Save seed' });
    const train = screen.getByRole('button', { name: 'Start' });
    expect(seed).toHaveValue(42);
    expect(saveSeed).toBeDisabled();
    for (const value of ['', '-1', '0.5', '4294967296']) {
        fireEvent.change(seed, { target: { value } });
        expect(saveSeed).toBeDisabled();
        expect(train).toBeDisabled();
    }

    fireEvent.change(seed, { target: { value: '104729' } });
    fireEvent.click(saveSeed);
    expect(localStorage.getItem(trainingSeedKey)).toBe('104729');
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
    expect(train).toBeEnabled();

    const first = await runTrainingAndEvaluation();
    expect(first.trainingBatches.length).toBeGreaterThan(0);
    expect(first.evaluationOrigins.length).toBeGreaterThan(0);
    expect(JSON.parse(savedJson)).not.toHaveProperty('configuration.recordedTrainingSeed');

    view.unmount(); await flush();
    savedJson = startingCheckpoint;
    await loadRecording();
    const reopenedSeed = screen.getByRole('spinbutton', { name: 'Training seed' });
    expect(reopenedSeed).toHaveValue(104729);
    setPrepareSamples(false);
    expect(await runTrainingAndEvaluation()).toEqual(first);
    expect(mockDecodedReplays).toBe(1);

    savedJson = startingCheckpoint;
    fireEvent.change(reopenedSeed, { target: { value: '42' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save seed' }));
    expect(screen.getByRole('button', { name: 'Start' })).toBeEnabled();
    expect((await runTrainingAndEvaluation()).evaluationOrigins).toEqual(first.evaluationOrigins);
    expect(mockDecodedReplays).toBe(1);

    savedJson = startingCheckpoint;
    setPrepareSamples(true);
    expect((await runTrainingAndEvaluation()).evaluationOrigins).not.toEqual(first.evaluationOrigins);
    expect(mockDecodedReplays).toBe(2);
});

it('fits every training clip once per epoch and reopens the latest checkpoint with its settings', async () => {
    mockFrames = Array.from({ length: 10 }, (_, index) => recordedSacClip('Warmup', 4, index / 10)).flat();
    const trainBatch = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedSacAsync');
    const view = await loadRecording();
    fireEvent.change(screen.getByRole('spinbutton', { name: 'Recorded batch size' }), { target: { value: '3' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save batch size' })); await flush();
    expect(screen.queryByRole('spinbutton', { name: 'Batches per epoch' })).not.toBeInTheDocument();
    fireEvent.change(screen.getByRole('spinbutton', { name: 'Recorded epochs' }), { target: { value: '3' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save epochs' })); await flush();
    const trainingSettings = { recordedBatchSize: 3, recordedEpochCount: 3 };
    expect(JSON.parse(savedJson).configuration).toMatchObject(trainingSettings);

    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await flush();
    expect(screen.getByText(/SAC reinforcement learning complete/)).toBeInTheDocument();
    expect(trainBatch.mock.calls.map(([batch]) => batch.length)).toEqual([3, 3, 2, 3, 3, 2, 3, 3, 2]);
    const firstEpoch = trainBatch.mock.calls.slice(0, 3).flatMap(([batch]) => batch.map(({ action }) => action.steering)).sort();
    expect(new Set(firstEpoch).size).toBe(8);
    for (let batchIndex = 0; batchIndex < trainBatch.mock.calls.length; batchIndex += 3) {
        const steering = trainBatch.mock.calls.slice(batchIndex, batchIndex + 3)
            .flatMap(([batch]) => batch.map(({ action }) => action.steering)).sort();
        expect(steering).toEqual(firstEpoch);
    }
    expect(JSON.parse(savedJson).model.steps).toBe(24);
    expect(JSON.parse(savedJson).configuration).toMatchObject(trainingSettings);
    const write = jest.mocked(window.drivingModelFiles!.write);
    write.mockClear();
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await flush();
    expect(screen.getByText(/SAC reinforcement learning complete/)).toBeInTheDocument();
    expect(write.mock.calls.map(([, json]) => JSON.parse(json).model.steps)).toEqual([32, 40, 48]);

    view.unmount(); await flush();
    await loadRecording();
    expect(screen.getByRole('spinbutton', { name: 'Recorded batch size' })).toHaveValue(3);
    expect(screen.getByRole('spinbutton', { name: 'Recorded epochs' })).toHaveValue(3);
});

it.each([1, 4])('includes positively weighted labels once with batch size %d', async (batchSize) => {
    const document = JSON.parse(savedJson);
    document.configuration.recordedBatchSize = batchSize;
    document.configuration.recordedSamplingWeights = { ...emptyRecordedSamplingWeights(), Warmup: 75, Hairpin: 25 };
    document.configuration.actions.planTimesSeconds = [0, 0.1, 0.2];
    savedJson = JSON.stringify(document);
    mockFrames = [
        ...recordedSacClip('Warmup', 2, 0),
        ...[0.4, 0.5, 0.6, 0.7].flatMap(steering => recordedSacClip('Hairpin', 2, steering)),
        ...recordedSacClip('Chicane', 4, 0.8),
    ];
    const trainBatch = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedSacAsync');
    await loadRecording();

    const train = screen.getByRole('button', { name: 'Start' });
    fireEvent.click(train); await flush();
    expect(mockDecodedReplays).toBe(1);
    expect(trainBatch.mock.calls.map(([batch]) => batch.length)).toEqual(batchSize === 1 ? [1, 1, 1, 1] : [4]);
    const steeringByExample = trainBatch.mock.calls.flatMap(([batch]) => batch.map(({ action }) => action.steering));
    expect(new Set(steeringByExample).size).toBe(4);
    expect(steeringByExample).toContain(0);
    expect(steeringByExample.every(steering => [0, 0.4, 0.5, 0.6, 0.7].includes(steering))).toBe(true);
    expect(screen.getByText(/SAC reinforcement learning complete/)).toBeInTheDocument();
});

it('trains on the exact vision features and telemetry paired during replay', async () => {
    const fixture = trainingFixture();
    const sample = (time: number, steering: number) => JSON.stringify({
        ...fixture.live.currentTelemetry, Graphics_analyst_session_time: time, Physics_steer_angle: steering,
    });
    const depthIndex = fixture.observation.vision.features.length - 1;
    const depthAtTime = new Map<number, number>();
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
            return { ...frame, vision: { ...fixture.observation.vision, features } };
        });
    };
    mockFrames = [...pairedFrames(7, 0.3, 'Warmup'), ...pairedFrames(3, 10, 'Warmup')];
    const trainBatch = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedSacAsync');

    await loadRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await flush();

    expect(screen.getByText(/SAC reinforcement learning complete/)).toBeInTheDocument();
    expect(JSON.parse(savedJson).model.steps).toBe(1);
    expect(JSON.parse(savedJson).configuration.segmentationLabels).toEqual(fixture.observation.vision.classNames);
    const plans = trainBatch.mock.calls.flatMap(([batch]) => batch);
    expect(plans.map(({ action }) => action.steering)).toEqual([0.6]);
    for (const { input } of plans) {
        expect(input.vision.features[depthIndex]).toBe(depthAtTime.get(input.recurrent!.capturedAt));
        expect(input.vision.classNames).toEqual(fixture.observation.vision.classNames);
        expect(input.history).toHaveLength(3);
        for (const { capturedAt, vision } of input.history) {
            expect(vision.features[depthIndex]).toBe(depthAtTime.get(capturedAt));
            expect(vision.classNames).toEqual(fixture.observation.vision.classNames);
        }
    }
});

it('collects usable vision and telemetry once before splitting and training', async () => {
    const { session: source, vision } = mockFrames[0];
    const session = parseRecordedDrivingSession(Array.from({ length: 15 }, (_, index) => JSON.stringify({
        ...source.rows[0].sample, Graphics_analyst_session_time: index / 10,
    })).join('\n'), 'acc');
    mockFrames = session.rows.slice(3).map((row, index) => ({ session, videoSeconds: row.timeSeconds, telemetry: row,
        vision: index === 2 ? undefined : vision, startsRange: index === 0 || index === 6,
        clipLabel: index < 6 ? 'Warmup' : 'Unlabeled' }));

    await loadRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await flush();

    expect(mockDecodedReplays).toBe(1);
    expect(screen.getByText(/SAC reinforcement learning complete/)).toBeInTheDocument();
    expect(JSON.parse(savedJson).model.steps).toBe(1);
});

it('keeps decoded pairs shared by overlapping ranges in one partition', async () => {
    const source = mockFrames;
    mockFrames = [
        ...source.slice(0, 4).map((frame, index) => ({ ...frame, startsRange: index === 0 })),
        ...source.slice(2).map((frame, index) => ({ ...frame, startsRange: index === 0 })),
    ];
    await loadRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await flush();

    expect(screen.getByText(/SAC reinforcement learning complete/)).toBeInTheDocument();
    const seen = new Map<number, string>();
    let repeated = 0;
    const { frames, partitions, samples } = await readSavedSamples();
    expect(samples.map(({ partition }) => partition)).toEqual(['train', 'train']);
    frames.forEach(({ observation, historyOnly }, index) => {
        const time = observation?.capturedAt, partition = partitions[index];
        if (time === undefined || historyOnly || !partition) return;
        if (seen.has(time)) {
            expect(seen.get(time)).toBe(partition);
            repeated++;
        }
        seen.set(time, partition);
    });
    expect(repeated).toBe(2);
    expect(new Set(seen.values())).toEqual(new Set(['train']));
});

it('samples across simulators and tracks and loads each recording reference once', async () => {
    const fixture = trainingFixture();
    const references = jest.mocked(loadRecordedDrivingReferences);
    references.mockClear().mockImplementation(async ({ game, rows }) => {
        const track = rows[0].sample.Static_track!;
        const lap = { ...fixture.referenceLap, game, track };
        return { laps: [lap], maps: new Map([[track, circuitMapFixture(lap)]]) };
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

    await loadRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Start' })); await flush();

    expect(screen.getByText(/SAC reinforcement learning complete/)).toBeInTheDocument();
    expect(JSON.parse(savedJson).model.steps).toBe(2);
    expect(references).toHaveBeenCalledTimes(recordings.length);
});
