import trainingLabels from 'data/recorded-training-labels.json';
import { mockDrivingGpu } from './driving-gpu-test-model';
import React from 'react';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import AiDrivingTraining from './AiDrivingTraining';
import { DrivingPolicy, emptyTrainingDocument } from './driving-policy';
import { cloneConfig, DEFAULT_DRIVING_CONFIG, emptyRecordedSamplingWeights } from './driving-model-config';
import { circuitMapFixture, trainingFixture, withFixtureVision } from './training-fixtures';
import { parseRecordedDrivingSession } from './recorded-driving-session';
import type { RecordedDrivingFrame, RecordedFrameViewerHandle } from './RecordedFrameViewer';
import { loadRecordedDrivingReferences } from './recorded-driving-reference';
import { RecordedDrivingReplay } from './recorded-driving-replay';
import type { DrivingPlanState } from './driving-plan-state';

const predictedMotion: DrivingPlanState = { speedKmh: 100, localVelocity: [0, 0, 0] };

let mockFrames: RecordedDrivingFrame[] = [];
let mockWaitForCancel = false;
let mockReplayFrame = (frame: RecordedDrivingFrame) => frame;
let mockDecodedReplays = 0;
let mockSelectedTrainingClips = 1;
jest.mock('contexts/OperationComponentRefContext', () => ({ useOptionalOperationComponentRefDirectory: () => null }));
jest.mock('./recorded-driving-reference', () => ({
    ...jest.requireActual('./recorded-driving-reference'), loadRecordedDrivingReferences: jest.fn(),
}));
jest.mock('./RecordedFrameViewer', () => {
    const React = require('react');
    return { __esModule: true, default: React.forwardRef((props: any, ref: any) => {
        const replay: RecordedFrameViewerHandle['replay'] = async (consume, signal, onProgress, _interval, options) => {
            mockDecodedReplays++;
            const totalFrames = mockFrames.length;
            let processedFrames = 0;
            onProgress?.({ recordingNumber: 1, recordingCount: 1, processedFrames, totalFrames });
            for (const { vision, imitationRole, ...frame } of mockFrames) {
                if (signal.aborted) return;
                await consume(mockReplayFrame({ ...frame, ...(options?.includeVision !== false && { vision }),
                    ...(options?.imitation && { imitationRole }) }));
                processedFrames++;
                onProgress?.({ recordingNumber: 1, recordingCount: 1, processedFrames, totalFrames });
            }
            if (mockWaitForCancel && !signal.aborted) await new Promise<void>((resolve) => signal.addEventListener('abort', () => resolve(), { once: true }));
        };
        React.useImperativeHandle(ref, () => ({ replay, countTrainingClips: () => mockSelectedTrainingClips }));
        return <button disabled={props.disabled} onClick={() => {
            props.onFrame(mockFrames[0]); props.onReplayReadyChange(mockSelectedTrainingClips > 0);
            props.onReplaySelectionChange?.();
        }}>Load test recording</button>;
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

beforeEach(() => {
    jest.useFakeTimers(); mockDrivingGpu(); mockWaitForCancel = false; mockReplayFrame = (frame) => frame;
    mockDecodedReplays = 0; mockSelectedTrainingClips = 1;
    const fixture = trainingFixture(1000);
    const session = parseRecordedDrivingSession(Array.from({ length: 6 }, (_, index) => JSON.stringify({ ...fixture.live.currentTelemetry,
        Graphics_analyst_session_time: index / 10, Graphics_status: 2 })).join('\n'), 'acc');
    mockFrames = session.rows.map((row) => ({ session, videoSeconds: row.timeSeconds,
        telemetry: row, vision: fixture.observation.vision }));
    (loadRecordedDrivingReferences as jest.Mock).mockResolvedValue({ laps: [fixture.referenceLap], maps: new Map([['monza', fixture.circuitMap]]) });
    const config = cloneConfig(); config.network.hiddenUnits = 2; config.network.cameraProjectionUnits = 2;
    config.recordedEpochCount = 1;

    savedJson = JSON.stringify(emptyTrainingDocument(config));
    window.drivingModelFiles = { current: jest.fn(async () => 'C:/models/test.json'), choose: jest.fn(), select: jest.fn(),
        read: jest.fn(async () => savedJson), write: jest.fn(async (_path, json) => { savedJson = json; }) };
    window.virtualController = { connect: jest.fn(), apply: jest.fn(), disconnect: jest.fn(async () => undefined), installAccPreset: jest.fn() };
});
afterEach(async () => { await flush(); delete window.drivingModelFiles; delete window.virtualController;
    localStorage.removeItem(trainingSeedKey); jest.restoreAllMocks(); jest.useRealTimers(); });

async function loadRecording() {
    const view = render(<AiDrivingTraining onOpenLiveSession={() => undefined} />); await flush();
    expect(screen.getByLabelText('AI observation input source')).toHaveValue('live');
    fireEvent.change(screen.getByLabelText('AI observation input source'), { target: { value: 'recorded' } });
    fireEvent.click(screen.getByRole('button', { name: 'Load test recording' })); await flush();
    act(() => { jest.advanceTimersByTime(250); }); await flush();
    return view;
}

it('counts selected training clips without a model or frame replay', async () => {
    window.drivingModelFiles!.current = jest.fn(async () => null);
    mockSelectedTrainingClips = 27;
    const initializeGpu = jest.spyOn(DrivingPolicy.prototype, 'initializeGpu');
    await loadRecording();
    expect(screen.getByRole('button', { name: 'Train from annotations' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Pretrain SAC critics' })).toBeDisabled();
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

it('trains and validates local recording without connecting or writing virtual controls', async () => {
    const view = await loadRecording();
    const aiDriver = within(screen.getByRole('region', { name: 'AI driver' }));
    const pretrainCritics = jest.spyOn(DrivingPolicy.prototype, 'pretrainRecordedCriticsAsync');
    expect(screen.queryByRole('button', { name: 'Connect wheel' })).not.toBeInTheDocument();
    expect(aiDriver.getByRole('button', { name: 'Train from annotations' })).toBeEnabled();
    fireEvent.click(aiDriver.getByRole('button', { name: 'Train from annotations' })); await flush();
    expect(mockDecodedReplays).toBe(1);
    expect(JSON.parse(savedJson).model.steps).toBe(3);
    expect(screen.getByText(/Completed\. Learning from recording/)).toBeInTheDocument();
    const validation = within(aiDriver.getByLabelText('Recorded training validation'));
    expect(validation.getByText('Best checkpoint saved (epoch 1)')).toBeInTheDocument();
    expect(validation.getAllByText(
        /throttle MAE [\d.]+ · brake MAE [\d.]+ · left MAE [\d.]+ · right MAE [\d.]+ · speed MAE [\d.]+ km\/h · local velocity XYZ MAE [\d.]+ \/ [\d.]+ \/ [\d.]+ m\/s · direction accuracy [\d.]+% · checkpoint score [\d.]+/,
    )).toHaveLength(2);
    expect(aiDriver.queryByRole('progressbar', { name: 'Annotation training progress' })).not.toBeInTheDocument();
    expect(aiDriver.queryByRole('button', { name: 'Evaluate annotations' })).not.toBeInTheDocument();
    const diagnostics = within(aiDriver.getByRole('region', { name: 'Recorded action-plan diagnostics' }));
    expect(diagnostics.getByRole('rowheader', { name: 'Unlabeled' })).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('Driving aggression'), { target: { value: '73' } }); await flush();
    expect(JSON.parse(savedJson).configuration.aggression).toBe(73);
    expect(pretrainCritics).not.toHaveBeenCalled();
    fireEvent.keyDown(window, { key: 'Escape' }); await flush();
    expect(window.virtualController!.connect).not.toHaveBeenCalled();
    expect(window.virtualController!.apply).not.toHaveBeenCalled();
    view.unmount(); await flush();
    expect(window.virtualController!.apply).not.toHaveBeenCalled();
});

it('trains and validates sampled origins using preceding camera frames and later labels', async () => {
    const { session: source, vision } = mockFrames[0];
    const clip = (start: number, duration: number, origins: number[], history: number[][]) => {
        const targets = new Set(Array.from({ length: duration + 1 }, (_, index) => (start + index) / 10));
        const times = [0, ...Array.from(targets), ...history.flat()].sort((a, b) => a - b);
        const session = parseRecordedDrivingSession(times.map(time => JSON.stringify({
            ...source.rows[0].sample, Graphics_analyst_session_time: time,
            Physics_steer_angle: time / 10,
            ...(targets.has(time) ? {} : { Physics_local_velocity_x: undefined, Physics_gas: undefined }),
        })).join('\n'), 'acc');
        return session.rows.slice(1).map((row, index): RecordedDrivingFrame => ({
            session, vision, telemetry: row, videoSeconds: row.timeSeconds, startsRange: index === 0, clipId: session.id,
            imitationRole: origins.includes(row.timeSeconds) ? 'origin' : targets.has(row.timeSeconds) ? 'target' : 'history',
        }));
    };
    const history = [[0.02, 0.06, 2.98], [3.41, 3.45, 3.48], [3.905, 3.951, 3.984]];
    mockFrames = [...clip(30, 61, [3, 3.5, 4], history), ...clip(5, 3, [0.5], [[0.19, 0.39, 0.48]])];
    // Omit the middle predecessor of the last origin to check that history stops at a missing raw frame.
    mockFrames = mockFrames.filter(frame => frame.videoSeconds !== 3.951);
    const learn = jest.spyOn(DrivingPolicy.prototype, 'learnRecordedBatchAsync');
    const predict = jest.spyOn(DrivingPolicy.prototype, 'predictRecordedPlanAsync');
    await loadRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Train from annotations' })); await flush(400);
    expect(screen.getByText(/Completed\. Learning from recording.*3 training pairs/)).toBeInTheDocument();

    const plans = learn.mock.calls.flatMap(([batch]) => batch)
        .sort((a, b) => a.input.recurrent!.capturedAt - b.input.recurrent!.capturedAt);
    expect(plans.map(({ input }) => input.recurrent!.capturedAt)).toEqual([3000, 3500, 4000]);
    plans.forEach(({ input, targets }, index) => {
        const expected = index === 2 ? history[index].slice(-1) : history[index];
        expect(input.history.map(frame => Math.round(frame.capturedAt))).toEqual(expected.map(time => Math.round(time * 1000)));
        expect(input.history).toEqual(input.history.map(({ capturedAt }) => ({ capturedAt, vision })));
        expect(targets.map(target => target.step)).toEqual(Array.from({ length: 51 }, (_, step) => step));
        expect(targets[0].action.steering).toBeCloseTo((31 + index * 5) / 100);
        expect(targets[50].action.steering).toBeCloseTo((81 + index * 5) / 100);
    });
    expect(predict.mock.calls.map(([input]) => input.recurrent!.capturedAt)).toEqual([500]);
    expect(predict.mock.calls[0][0].history.map(frame => frame.capturedAt)).toEqual([190, 390, 480]);
    expect(screen.getByLabelText('Recorded training validation')).toHaveTextContent('1 plans · 3 labeled steps');
});

it('reports future-step errors and full-plan agreement by held-out clip label for the best checkpoint', async () => {
    const configuration = JSON.parse(savedJson).configuration;
    configuration.actions.planTimesSeconds = [0, 0.1];
    const { observation } = trainingFixture();
    const initial = new DrivingPolicy(observation.context, observation.features.length, () => 0.25, withFixtureVision(configuration)).checkpoint();
    initial.model.steps = 10;
    savedJson = JSON.stringify(initial);
    const { session, vision } = mockFrames[0];
    const validationSession = parseRecordedDrivingSession(Array.from({ length: 9 }, (_, index) => JSON.stringify({
        ...session.rows[0].sample, Graphics_analyst_session_time: index / 10,
        Physics_gas: index < 2 || index >= 6 ? 0 : 0.5,
        Physics_brake: index >= 6 ? 0.5 : [0.75, 0.5][index] ?? 0,
        Physics_steer_angle: index >= 6 ? 0.4 : [-0.3, 0.2][index] ?? 0,
    })).join('\n'), 'acc');
    const trainingSession = parseRecordedDrivingSession(Array.from({ length: 12 }, (_, index) => JSON.stringify({
        ...validationSession.rows[0].sample, Graphics_analyst_session_time: index / 10,
        Physics_gas: 1, Physics_steer_angle: 0.9,
    })).join('\n'), 'acc');
    mockFrames = [...trainingSession.rows.map((row) => ({
        session: trainingSession, recordingId: 'training-source', videoSeconds: row.timeSeconds, telemetry: row, vision,
    })), ...validationSession.rows.map((row, index) => ({
        session: validationSession, recordingId: 'validation-source', videoSeconds: row.timeSeconds, telemetry: row, vision,
        clipLabel: index < 6 ? 'Chicane' : 'Hairpin', clipId: index < 6 ? 'first-clip' : 'second-clip', startsRange: index === 6,
    }))];
    jest.spyOn(DrivingPolicy.prototype, 'predictRecordedPlanAsync').mockImplementation(async function (this: DrivingPolicy) {
        return this.recordedForecastTimes.map((timeSeconds) => ({
            timeSeconds, action: { pedal: 0.5, steering: 0, gear: 1 }, ...predictedMotion,
        }));
    });
    await loadRecording();

    fireEvent.click(screen.getByRole('button', { name: 'Train from annotations' })); await flush();
    expect(screen.getByText(/^Completed\. Learning from recording/)).toBeInTheDocument();
    const validation = within(screen.getByLabelText('Recorded training validation'));
    expect(validation.getByText('Best checkpoint saved (starting checkpoint)')).toBeInTheDocument();
    expect(validation.getAllByText(/7 plans · 12 labeled steps · pedal MAE 0\.333 · steering MAE 0\.117/)).toHaveLength(2);

    const diagnostics = within(screen.getByRole('region', { name: 'Recorded action-plan diagnostics' }));
    const comparison = within(diagnostics.getByRole('table', { name: 'Recorded action-plan results by clip label' }));
    const motionErrors = ['8.00', '1.00 / 30.00 / 0.00'];
    expect(comparison.getAllByRole('rowheader').map((label) => label.textContent)).toEqual(['Chicane', 'Hairpin']);
    expect(within(comparison.getByRole('row', { name: /^Chicane/ })).getAllByRole('cell').map((cell) => cell.textContent))
        .toEqual(['3 / 4 (75.0%)', '4 / 5', '8 / 9', ...motionErrors]);
    expect(within(comparison.getByRole('row', { name: /^Hairpin/ })).getAllByRole('cell').map((cell) => cell.textContent))
        .toEqual(['0 / 1 (0.0%)', '1 / 2', '0 / 3', ...motionErrors]);
    expect(diagnostics.queryByText(/throttle on brak/i)).not.toBeInTheDocument();
    expect(diagnostics.queryByText('Throttle on coasting steps')).not.toBeInTheDocument();
    expect(diagnostics.queryByText('Mean pedal near recorded full throttle')).not.toBeInTheDocument();
    const planSteps = diagnostics.getByRole('table', { name: 'Recorded action-plan steps' });
    expect(planSteps).toHaveAccessibleDescription(/Direction and all-control counts use steps with an engaged gear/);
    const table = within(planSteps);
    const rows = table.getAllByRole('row');
    expect(rows).toHaveLength(3);
    expect(table.getAllByRole('rowheader').map((label) => label.textContent)).toEqual(['0.1 s', '0.2 s']);
    expect(within(rows[1]).getAllByRole('cell').map((cell) => cell.textContent))
        .toEqual(['5', '+0.200', '0.200', '-0.040', '0.040', '5 / 5', '4 / 5', ...motionErrors]);
    expect(within(rows[2]).getAllByRole('cell').map((cell) => cell.textContent))
        .toEqual(['4', '0.000', '0.000', '0.000', '0.000', '4 / 4', '4 / 4', ...motionErrors]);
    fireEvent.change(diagnostics.getByRole('combobox', { name: 'Clip label for forecast steps' }), { target: { value: 'Hairpin' } });
    const hairpinRows = within(diagnostics.getByRole('table', { name: 'Recorded action-plan steps' })).getAllByRole('row');
    expect(within(hairpinRows[1]).getAllByRole('cell').map((cell) => cell.textContent))
        .toEqual(['2', '+1.000', '1.000', '-0.400', '0.400', '2 / 2', '0 / 2', ...motionErrors]);
    expect(within(hairpinRows[2]).getAllByRole('cell').map((cell) => cell.textContent))
        .toEqual(['1', '+1.000', '1.000', '-0.400', '0.400', '1 / 1', '0 / 1', ...motionErrors]);
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole('button', { name: 'Load test recording' }));
    expect(screen.queryByRole('region', { name: 'Recorded action-plan diagnostics' })).not.toBeInTheDocument();
});

it('scores human driving and saves a critic-pretrained model through its own recorded action', async () => {
    const configuration = JSON.parse(savedJson).configuration;
    const fixture = trainingFixture();
    const initial = new DrivingPolicy(fixture.observation.context, fixture.observation.features.length, () => 0.25, withFixtureVision(configuration)).checkpoint();
    savedJson = JSON.stringify(initial);
    const pretrainCritics = jest.spyOn(DrivingPolicy.prototype, 'pretrainRecordedCriticsAsync');
    const learnAnnotations = jest.spyOn(DrivingPolicy.prototype, 'learnRecordedBatchAsync');
    mockFrames[0].session.rows.forEach((row, index) => {
        row.sample = { ...row.sample, Graphics_normalized_car_position: 0.1 + index * 0.0075, Physics_steer_angle: 0.15 };
    });

    const view = render(<AiDrivingTraining onOpenLiveSession={() => undefined} />); await flush();
    expect(screen.queryByRole('button', { name: 'Pretrain SAC critics' })).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('AI observation input source'), { target: { value: 'recorded' } });
    const aiDriver = within(screen.getByRole('region', { name: 'AI driver' }));
    const pretrain = aiDriver.getByRole('button', { name: 'Pretrain SAC critics' });
    expect(pretrain).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Load test recording' })); await flush();

    expect(pretrain).toBeEnabled();
    expect(aiDriver.getByRole('button', { name: 'Train from annotations' })).toBeEnabled();
    fireEvent.click(pretrain); await flush();

    expect(screen.getByText(/SAC critic pretraining complete/i)).toBeInTheDocument();
    expect(screen.getByLabelText('Recorded human reward')).toBeInTheDocument();
    expect(aiDriver.queryByRole('button', { name: 'Evaluate annotations' })).not.toBeInTheDocument();
    const transitions = pretrainCritics.mock.calls.flatMap(([batch]) => batch);
    expect(transitions.length).toBeGreaterThan(0);
    expect(transitions.every(({ action, reward }) => action.pedal === 0.3 && action.steering === 0.15 && Number.isFinite(reward))).toBe(true);
    expect(transitions.some(({ reward }) => reward !== 0)).toBe(true);
    expect(learnAnnotations).not.toHaveBeenCalled();
    expect(window.drivingModelFiles!.write).toHaveBeenCalledTimes(1);
    const trained = JSON.parse(savedJson).model;
    expect(trained.criticPretrainingSteps).toBe(transitions.length);
    expect(trained.steps).toBe(initial.model.steps);
    expect(trained.sac.criticWeights).not.toEqual(initial.model.sac.criticWeights);
    expect(trained.outputWeights).toEqual(initial.model.outputWeights);
    expect(trained.gruWeights).toEqual(initial.model.gruWeights);
    expect(trained.sac.logStds).toEqual(initial.model.sac.logStds);
    expect(window.virtualController!.connect).not.toHaveBeenCalled();
    expect(window.virtualController!.apply).not.toHaveBeenCalled();
    view.unmount(); await flush();
});

it('trains and saves the SAC policy from recorded transitions when SAC is selected', async () => {
    const configuration = JSON.parse(savedJson).configuration;
    configuration.recordedEpochCount = 2;
    configuration.recordedBatchSize = 3;
    const { observation } = trainingFixture();
    const initial = new DrivingPolicy(observation.context, observation.features.length, () => 0.25, withFixtureVision(configuration)).checkpoint();
    initial.model.steps = 7;
    initial.model.criticPretrainingSteps = 2;
    savedJson = JSON.stringify(initial);
    const trainSac = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedSacAsync');
    const pretrainCritics = jest.spyOn(DrivingPolicy.prototype, 'pretrainRecordedCriticsAsync');
    const learnAnnotations = jest.spyOn(DrivingPolicy.prototype, 'learnRecordedBatchAsync');
    mockFrames[0].session.rows.forEach((row, index) => {
        row.sample = { ...row.sample, Graphics_normalized_car_position: 0.1 + index * 0.0075, Physics_steer_angle: 0.15 };
    });
    await loadRecording();

    const aiDriver = within(screen.getByRole('region', { name: 'AI driver' }));
    const method = aiDriver.getByRole('combobox', { name: 'Training method' });
    expect(within(method).getByRole('option', { name: 'Imitation learning', selected: true })).toBeInTheDocument();
    expect(aiDriver.getByRole('button', { name: 'Pretrain SAC critics' })).toBeEnabled();
    expect(aiDriver.queryByRole('button', { name: 'Train with SAC' })).not.toBeInTheDocument();
    fireEvent.change(method, { target: { value: 'sac' } });
    expect(within(method).getByRole('option', { name: 'SAC reinforcement learning', selected: true })).toBeInTheDocument();
    expect(aiDriver.queryByRole('button', { name: 'Pretrain SAC critics' })).not.toBeInTheDocument();
    expect(aiDriver.queryByRole('button', { name: 'Train from annotations' })).not.toBeInTheDocument();
    expect(aiDriver.getByRole('button', { name: 'Train dynamics from recordings' })).toBeEnabled();

    fireEvent.click(aiDriver.getByRole('button', { name: 'Train with SAC' }));
    expect(method).toBeDisabled();
    expect(aiDriver.getByRole('progressbar', { name: 'SAC reinforcement learning progress' })).toBeInTheDocument();
    await flush();

    expect(screen.getByText('SAC reinforcement learning complete. Checkpoint saved.')).toBeInTheDocument();
    expect(method).toBeEnabled();
    expect(mockDecodedReplays).toBe(1);
    expect(trainSac.mock.calls.map(([batch]) => batch.length)).toEqual([3, 2, 3, 2]);
    const transitions = trainSac.mock.calls.flatMap(([batch]) => batch);
    expect(transitions.every(({ action, reward }) => action.pedal === 0.3 && action.steering === 0.15 && Number.isFinite(reward))).toBe(true);
    expect(transitions.some(({ reward }) => reward !== 0)).toBe(true);
    expect(learnAnnotations).not.toHaveBeenCalled();
    expect(pretrainCritics).not.toHaveBeenCalled();
    expect(window.drivingModelFiles!.write).toHaveBeenCalledTimes(1);
    const trained = JSON.parse(savedJson).model;
    expect(trained.steps).toBe(initial.model.steps + transitions.length);
    expect(trained.criticPretrainingSteps).toBe(initial.model.criticPretrainingSteps);
    expect(trained.outputWeights).not.toEqual(initial.model.outputWeights);
    expect(trained.sac.criticWeights).not.toEqual(initial.model.sac.criticWeights);
    expect(trained.sac.targetCriticWeights).not.toEqual(initial.model.sac.targetCriticWeights);
    expect(window.virtualController!.connect).not.toHaveBeenCalled();
    expect(window.virtualController!.apply).not.toHaveBeenCalled();

    fireEvent.change(method, { target: { value: 'imitate' } });
    expect(aiDriver.getByRole('button', { name: 'Pretrain SAC critics' })).toBeEnabled();
});

it('saves sampling weights in SAC mode and trains only on the weighted labels', async () => {
    const trainSac = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedSacAsync');
    mockFrames[0].session.rows.forEach((row, index) => {
        row.sample = { ...row.sample, Physics_steer_angle: index < 3 ? 0.15 : 0.5 };
    });
    mockFrames = mockFrames.map((frame, index) => {
        const clipLabel = index < 3 ? 'Warmup' : 'Hairpin';
        return { ...frame, clipLabel, clipId: clipLabel, startsRange: index % 3 === 0 };
    });
    await loadRecording();
    fireEvent.change(screen.getByRole('combobox', { name: 'Training method' }), { target: { value: 'sac' } });
    const train = screen.getByRole('button', { name: 'Train with SAC' });
    const saveWeights = screen.getByRole('button', { name: 'Save sampling weights' });
    expect(train).toBeEnabled();
    fireEvent.change(screen.getByRole('spinbutton', { name: 'Warmup (%)' }), { target: { value: '0' } });
    fireEvent.change(screen.getByRole('spinbutton', { name: 'Hairpin (%)' }), { target: { value: '4' } });
    expect(train).toBeDisabled();
    expect(saveWeights).toBeEnabled();

    fireEvent.click(saveWeights); await flush();
    expect(JSON.parse(savedJson).configuration.recordedSamplingWeights).toMatchObject({ Warmup: 0, Hairpin: 4 });
    expect(train).toBeEnabled();
    fireEvent.click(train); await flush();

    expect(screen.getByText('SAC reinforcement learning complete. Checkpoint saved.')).toBeInTheDocument();
    expect(trainSac.mock.calls.flatMap(([batch]) => batch.map(({ action }) => action.steering))).toEqual([0.5, 0.5]);
    expect(JSON.parse(savedJson).model.steps).toBe(2);
});

it('restores the saved model when recorded SAC training stops after its first batch', async () => {
    const configuration = JSON.parse(savedJson).configuration;
    configuration.recordedBatchSize = 2;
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
    await loadRecording();

    fireEvent.change(screen.getByRole('combobox', { name: 'Training method' }), { target: { value: 'sac' } });
    fireEvent.click(screen.getByRole('button', { name: 'Train with SAC' })); await flush();
    expect(trainSac).toHaveBeenCalledTimes(2);
    expect(screen.getByRole('progressbar', { name: 'SAC reinforcement learning progress' }))
        .toHaveAttribute('aria-valuetext', 'Training with SAC · Epoch 1 of 1 · 1 / 3 batches completed');
    fireEvent.click(screen.getByRole('button', { name: 'Stop replay' }));
    releaseBatch(); await flush();

    expect(screen.queryByRole('progressbar', { name: 'SAC reinforcement learning progress' })).not.toBeInTheDocument();
    expect(trainSac).toHaveBeenCalledTimes(2);
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Save model' })); await flush();
    expect(window.drivingModelFiles!.write).toHaveBeenCalledTimes(1);
    expect(JSON.parse(savedJson).model).toEqual(initial.model);
});

it('fits recorded MPC dynamics without GPU initialization or changing the SAC checkpoint', async () => {
    const configuration = JSON.parse(savedJson).configuration;
    const { observation } = trainingFixture();
    const initial = new DrivingPolicy(observation.context, observation.features.length, () => 0.25, withFixtureVision(configuration)).checkpoint();
    initial.model.steps = 7;
    savedJson = JSON.stringify(initial);
    const initializeGpu = jest.spyOn(DrivingPolicy.prototype, 'initializeGpu');
    await loadRecording();

    fireEvent.click(screen.getByRole('button', { name: 'Train dynamics from recordings' }));

    expect(await screen.findByText('MPC dynamics training complete. Checkpoint saved.')).toBeInTheDocument();
    const { dynamics, ...sacCheckpoint } = JSON.parse(savedJson).model;
    expect(dynamics.steps).toBeGreaterThan(0);
    expect(sacCheckpoint).toEqual(initial.model);
    expect(initializeGpu).not.toHaveBeenCalled();
    expect(window.virtualController!.apply).not.toHaveBeenCalled();
});

it('shows critic pretraining progress and can stop collecting frames without replacing the checkpoint', async () => {
    mockWaitForCancel = true;
    const pretrainCritics = jest.spyOn(DrivingPolicy.prototype, 'pretrainRecordedCriticsAsync');
    const originalJson = savedJson;
    await loadRecording();
    const aiDriver = within(screen.getByRole('region', { name: 'AI driver' }));
    const pretrain = aiDriver.getByRole('button', { name: 'Pretrain SAC critics' });
    fireEvent.click(pretrain); await flush();

    expect(aiDriver.getByRole('progressbar', { name: 'SAC critic pretraining progress' })).toBeInTheDocument();
    expect(aiDriver.queryByRole('progressbar', { name: 'Annotation training progress' })).not.toBeInTheDocument();
    expect(pretrain).toBeDisabled();
    expect(aiDriver.getByRole('button', { name: 'Train from annotations' })).toBeDisabled();
    expect(screen.getByLabelText('AI observation input source')).toBeDisabled();
    fireEvent.click(aiDriver.getByRole('button', { name: 'Stop replay' })); await flush();

    expect(aiDriver.queryByRole('progressbar', { name: 'SAC critic pretraining progress' })).not.toBeInTheDocument();
    expect(pretrain).toBeEnabled();
    expect(pretrainCritics).not.toHaveBeenCalled();
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
    expect(savedJson).toBe(originalJson);
});

it('retries critic pretraining from the saved model after a checkpoint write fails', async () => {
    const original = savedJson;
    const write = jest.mocked(window.drivingModelFiles!.write);
    write.mockRejectedValueOnce(new Error('Critic checkpoint write failed'));
    await loadRecording();

    const pretrain = screen.getByRole('button', { name: 'Pretrain SAC critics' });
    fireEvent.click(pretrain); await flush();
    expect(screen.getByRole('alert')).toHaveTextContent('Critic checkpoint write failed');
    expect(savedJson).toBe(original);
    expect(pretrain).toBeEnabled();

    fireEvent.click(pretrain); await flush();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.getByText(/SAC critic pretraining complete/i)).toBeInTheDocument();
    expect(write).toHaveBeenCalledTimes(2);
    const failedSteps = JSON.parse(write.mock.calls[0][1]).model.criticPretrainingSteps;
    expect(failedSteps).toBeGreaterThan(0);
    expect(JSON.parse(savedJson).model.criticPretrainingSteps).toBe(failedSteps);
});

it('locks source and model changes during replay and cancels before fitting', async () => {
    mockWaitForCancel = true;
    const learnBatch = jest.spyOn(DrivingPolicy.prototype, 'learnRecordedBatchAsync');
    const originalJson = savedJson;
    await loadRecording();
    const aiDriver = within(screen.getByRole('region', { name: 'AI driver' }));
    fireEvent.click(aiDriver.getByRole('button', { name: 'Train from annotations' }));
    const progress = aiDriver.getByRole('progressbar', { name: 'Annotation training progress' });
    expect(progress).not.toHaveAttribute('value');
    await flush();
    expect(progress).toHaveAttribute('value', '1');
    expect(progress).toHaveAttribute('aria-valuetext', 'Recording 1 of 1 · 6 / 6 frames processed');
    expect(screen.getByLabelText('AI observation input source')).toBeDisabled();
    expect(aiDriver.getByRole('spinbutton', { name: 'Warmup (%)' })).toBeDisabled();
    expect(aiDriver.getByRole('spinbutton', { name: 'Recorded batch size' })).toBeDisabled();
    expect(aiDriver.getByRole('spinbutton', { name: 'Recorded epochs' })).toBeDisabled();
    expect(aiDriver.getByText('Model file')).toBeInTheDocument();
    for (const name of ['New model', 'Open model', 'Save model']) {
        expect(aiDriver.getByRole('button', { name })).toBeDisabled();
    }
    fireEvent.click(aiDriver.getByRole('button', { name: 'Stop replay' })); await flush();
    expect(screen.getByText(/^Stopped\. Collecting samples from recording/)).toBeInTheDocument();
    expect(progress).not.toBeInTheDocument();
    expect(learnBatch).not.toHaveBeenCalled();
    expect(savedJson).toBe(originalJson);
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
    expect(screen.getByLabelText('AI observation input source')).toBeEnabled();
    expect(window.virtualController!.apply).not.toHaveBeenCalled();
});

it.each(['Stop replay', 'unmount'])('keeps the best evaluated checkpoint after %s during later fitting', async (stop) => {
    const checkpoint = JSON.parse(savedJson);
    checkpoint.configuration.recordedEpochCount = 3;
    checkpoint.configuration.recordedBatchSize = 2;
    checkpoint.configuration.runtime.saveEverySteps = 1;
    savedJson = JSON.stringify(checkpoint);
    const learnRecordedBatch = DrivingPolicy.prototype.learnRecordedBatchAsync;
    let releaseBatch!: () => void;
    const pendingBatch = new Promise<void>((resolve) => { releaseBatch = resolve; });
    let attemptedBatches = 0;
    const learnBatch = jest.spyOn(DrivingPolicy.prototype, 'learnRecordedBatchAsync').mockImplementation(async function (
        this: DrivingPolicy, batch, active,
    ) {
        attemptedBatches++;
        if (attemptedBatches === 4) await pendingBatch;
        return learnRecordedBatch.call(this, batch, active);
    });

    const view = await loadRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Train from annotations' })); await flush();
    expect(learnBatch).toHaveBeenCalledTimes(4);
    expect(screen.getByRole('progressbar', { name: 'Annotation training progress' }))
        .toHaveAttribute('aria-valuetext', 'Epoch 2 of 3 · 1 / 2 batches completed');
    const best = savedJson;
    expect(JSON.parse(best).model.steps).toBe(3);
    if (stop === 'unmount') view.unmount();
    else fireEvent.click(screen.getByRole('button', { name: stop }));
    releaseBatch(); await flush();

    expect(learnBatch).toHaveBeenCalledTimes(4);
    expect(window.drivingModelFiles!.write).toHaveBeenCalledTimes(1);
    expect(savedJson).toBe(best);
    if (stop === 'Stop replay') {
        expect(screen.getByText(/^Stopped\..*Epoch 2 of 3.*1 \/ 2 batches completed/)).toBeInTheDocument();
        fireEvent.click(screen.getByRole('button', { name: 'Save model' })); await flush();
        expect(JSON.parse(savedJson).model).toEqual(JSON.parse(best).model);
    }
});

it('keeps the previously saved checkpoint and can retry when writing a better checkpoint fails', async () => {
    const document = JSON.parse(savedJson);
    document.configuration.recordedEpochCount = 2;
    savedJson = JSON.stringify(document);
    jest.spyOn(DrivingPolicy.prototype, 'predictRecordedPlanAsync').mockImplementation(async function (this: DrivingPolicy) {
        const steering = this.steps === 6 ? 0 : 0.5;
        return this.recordedForecastTimes.map((timeSeconds) => ({ timeSeconds, action: { pedal: 0.3, steering, gear: 1 }, ...predictedMotion }));
    });
    const write = jest.mocked(window.drivingModelFiles!.write);
    write.mockImplementationOnce(async (_path, checkpoint) => { savedJson = checkpoint; })
        .mockRejectedValueOnce(new Error('Test checkpoint write failure'));

    await loadRecording();
    const train = screen.getByRole('button', { name: 'Train from annotations' });
    fireEvent.click(train); await flush();
    expect(screen.getByRole('alert')).toHaveTextContent('Test checkpoint write failure');
    expect(screen.getByText('Best checkpoint saved (epoch 1)')).toBeInTheDocument();
    expect(JSON.parse(savedJson).model.steps).toBe(3);
    expect(write).toHaveBeenCalledTimes(2);

    fireEvent.click(train); await flush();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.getByText(/Completed\. Learning from recording.*2 epochs completed/)).toBeInTheDocument();
    expect(JSON.parse(savedJson).model.steps).toBe(6);
});

it('keeps the consumed frame visible during annotation training between replay updates', async () => {
    mockFrames[0].session.rows.forEach((row, index) => { row.sample = { ...row.sample, Physics_speed_kmh: 108 + index * 10 }; });
    await loadRecording();
    mockWaitForCancel = true;
    fireEvent.click(screen.getByRole('button', { name: 'Train from annotations' })); await flush();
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

it('keeps skipped sample errors visible during annotation training between replay updates', async () => {
    await loadRecording();
    const lastRow = mockFrames[0].session.rows[5];
    lastRow.sample = { ...lastRow.sample, Graphics_status: 1 };
    mockWaitForCancel = true;
    fireEvent.click(screen.getByRole('button', { name: 'Train from annotations' })); await flush();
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
    expect(inputs.getByText('Up to 3 consecutive previous frames')).toBeInTheDocument();
});

it('trains one model across recordings and clears imitation history between close ranges', async () => {
    const first = mockFrames.map((frame, index) => ({ ...frame, recordingName: 'first.mp4', startsRange: index === 0 || index === 2 }));
    const secondSession = { ...first[0].session, id: 'second' };
    const second = mockFrames.map((frame, index) => ({ ...frame, session: secondSession, recordingName: 'second.mp4', startsRange: index === 0 }));
    mockFrames = [...first, ...second];
    await loadRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Train from annotations' })); await flush();
    expect(JSON.parse(savedJson).model.steps).toBe(5);
    expect(loadRecordedDrivingReferences).toHaveBeenCalledWith(secondSession);
    expect(screen.getByText(/Completed\. Learning from recording · second\.mp4.*9 samples/)).toBeInTheDocument();
});

it('saves a fixed sampling mix, trains on tagged origins, and evaluates plans with future labels', async () => {
    const { session: source, vision } = mockFrames[0];
    const session = parseRecordedDrivingSession(Array.from({ length: 12 }, (_, index) => JSON.stringify({
        ...source.rows[0].sample, Graphics_analyst_session_time: index / 10,
        Physics_gear: index < 4 ? 4 : 5, Physics_steer_angle: index >= 2 && index < 6 ? 0.3 : 0,
    })).join('\n'), 'acc');
    mockFrames = session.rows.map((row, index) => ({ session, videoSeconds: row.timeSeconds, telemetry: row,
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

    fireEvent.click(screen.getByRole('button', { name: 'Train from annotations' })); await flush();
    expect(screen.getByText(/Completed\. Learning from recording.*1 epoch completed/)).toBeInTheDocument();
    const trained = savedJson;
    fireEvent.change(warmup, { target: { value: '16' } });
    expect(screen.getByRole('button', { name: 'Train from annotations' })).toBeDisabled();
    expect(screen.getByRole('region', { name: 'Recorded action-plan diagnostics' })).toBeInTheDocument();
    expect(savedJson).toBe(trained);
    expect(warmup).toHaveValue(16);
    expect(JSON.parse(savedJson).configuration.recordedSamplingWeights.Warmup).toBe(15);
});

it('requires a valid whole recorded batch size and keeps the last saved value on save failure', async () => {
    await loadRecording();
    const batchSize = screen.getByRole('spinbutton', { name: 'Recorded batch size' });
    const saveBatchSize = screen.getByRole('button', { name: 'Save batch size' });
    const train = screen.getByRole('button', { name: 'Train from annotations' });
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
    const train = screen.getByRole('button', { name: 'Train from annotations' });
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

it('saves the training seed in the app and repeats training and validation sampling after reopening', async () => {
    const { session: source, vision } = mockFrames[0];
    const session = parseRecordedDrivingSession(Array.from({ length: 12 }, (_, index) => JSON.stringify({
        ...source.rows[0].sample, Graphics_analyst_session_time: index / 10,
    })).join('\n'), 'acc');
    mockFrames = session.rows.map((row) => ({ session, videoSeconds: row.timeSeconds, telemetry: row, vision }));

    const learnBatch = jest.spyOn(DrivingPolicy.prototype, 'learnRecordedBatchAsync');
    const predict = jest.spyOn(DrivingPolicy.prototype, 'predictRecordedPlanAsync');
    const runTraining = async () => {
        learnBatch.mockClear();
        predict.mockClear();
        fireEvent.click(screen.getByRole('button', { name: 'Train from annotations' })); await flush();
        expect(screen.getByText(/Completed\. Learning from recording/)).toBeInTheDocument();
        return {
            trainingBatches: learnBatch.mock.calls.map(([batch]) => batch.map(({ input }) => input.recurrent!.capturedAt)),
            validationOrigins: predict.mock.calls.map(([input]) => input.recurrent!.capturedAt),
        };
    };

    const startingCheckpoint = savedJson;
    const view = await loadRecording();
    const seed = screen.getByRole('spinbutton', { name: 'Training seed' });
    const saveSeed = screen.getByRole('button', { name: 'Save seed' });
    const train = screen.getByRole('button', { name: 'Train from annotations' });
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

    const first = await runTraining();
    expect(first.trainingBatches.length).toBeGreaterThan(0);
    expect(first.validationOrigins.length).toBeGreaterThan(0);
    expect(JSON.parse(savedJson)).not.toHaveProperty('configuration.recordedTrainingSeed');

    view.unmount(); await flush();
    savedJson = startingCheckpoint;
    await loadRecording();
    const reopenedSeed = screen.getByRole('spinbutton', { name: 'Training seed' });
    expect(reopenedSeed).toHaveValue(104729);
    expect(await runTraining()).toEqual(first);

    savedJson = startingCheckpoint;
    fireEvent.change(reopenedSeed, { target: { value: '42' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save seed' }));
    expect((await runTraining()).validationOrigins).not.toEqual(first.validationOrigins);
});

it('fits every training clip once per epoch, saves the best checkpoint, and reopens with its settings', async () => {
    const { session: source, vision } = mockFrames[0];
    const session = parseRecordedDrivingSession(Array.from({ length: 12 }, (_, index) => JSON.stringify({
        ...source.rows[0].sample, Graphics_analyst_session_time: index / 10, Physics_steer_angle: index < 9 ? index / 10 : 0,
    })).join('\n'), 'acc');
    mockFrames = session.rows.map((row) => ({
        session, videoSeconds: row.timeSeconds, telemetry: row, vision,
    }));
    jest.spyOn(DrivingPolicy.prototype, 'predictRecordedPlanAsync').mockImplementation(async function (this: DrivingPolicy) {
        return this.recordedForecastTimes.map((timeSeconds) => ({ timeSeconds,
            action: { pedal: 0.3, steering: this.steps === 8 ? 0 : 1, gear: 1 }, ...predictedMotion }));
    });
    const learnBatch = jest.spyOn(DrivingPolicy.prototype, 'learnRecordedBatchAsync');
    const view = await loadRecording();
    fireEvent.change(screen.getByRole('spinbutton', { name: 'Recorded batch size' }), { target: { value: '3' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save batch size' })); await flush();
    expect(screen.queryByRole('spinbutton', { name: 'Batches per epoch' })).not.toBeInTheDocument();
    fireEvent.change(screen.getByRole('spinbutton', { name: 'Recorded epochs' }), { target: { value: '3' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save epochs' })); await flush();
    const trainingSettings = { recordedBatchSize: 3, recordedEpochCount: 3 };
    expect(JSON.parse(savedJson).configuration).toMatchObject(trainingSettings);

    fireEvent.click(screen.getByRole('button', { name: 'Train from annotations' })); await flush();
    expect(screen.getByText(/Completed\. Learning from recording.*3 epochs completed/)).toBeInTheDocument();
    expect(screen.getByText('Latest validation (epoch 3)')).toBeInTheDocument();
    expect(screen.getByText('Best checkpoint saved (epoch 1)')).toBeInTheDocument();
    expect(learnBatch.mock.calls.map(([batch]) => batch.length)).toEqual([3, 3, 2, 3, 3, 2, 3, 3, 2]);
    for (let batchIndex = 0; batchIndex < learnBatch.mock.calls.length; batchIndex += 3) {
        const steering = learnBatch.mock.calls.slice(batchIndex, batchIndex + 3)
            .flatMap(([batch]) => batch.map(({ targets }) => targets[0].action.steering)).sort();
        expect(steering).toEqual([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]);
    }
    expect(JSON.parse(savedJson).model.steps).toBe(8);
    expect(JSON.parse(savedJson).configuration).toMatchObject(trainingSettings);
    const best = savedJson;
    const write = jest.mocked(window.drivingModelFiles!.write);
    write.mockClear();
    fireEvent.click(screen.getByRole('button', { name: 'Train from annotations' })); await flush();
    expect(screen.getByText('Best checkpoint saved (starting checkpoint)')).toBeInTheDocument();
    expect(savedJson).toBe(best);
    expect(write).not.toHaveBeenCalled();

    view.unmount(); await flush();
    await loadRecording();
    expect(screen.getByRole('spinbutton', { name: 'Recorded batch size' })).toHaveValue(3);
    expect(screen.getByRole('spinbutton', { name: 'Recorded epochs' })).toHaveValue(3);
});

it.each([1, 4])('includes positively weighted labels once with batch size %d', async (batchSize) => {
    const document = JSON.parse(savedJson);
    document.configuration.recordedBatchSize = batchSize;
    document.configuration.recordedSamplingWeights = { ...emptyRecordedSamplingWeights(), Warmup: 75, Hairpin: 25 };
    savedJson = JSON.stringify(document);
    const trainFrames = mockFrames.map((frame, index) => {
        const row = frame.session.rows[index];
        row.sample = { ...row.sample, Physics_steer_angle: index === 3 ? 0.8 : index === 2 || index > 3 ? 0.5 : 0 };
        return { ...frame, clipLabel: index === 0 ? 'Warmup' : index === 2 ? 'Unlabeled' : 'Hairpin' };
    });
    const validationSession = { ...mockFrames[0].session, id: 'validation-source' };
    const validationFrames = mockFrames.slice(0, 2).map((frame, index) => ({ ...frame,
        session: validationSession, startsRange: index === 0, clipLabel: 'Unlabeled' }));
    mockFrames = [...trainFrames, ...validationFrames];
    const learnBatch = jest.spyOn(DrivingPolicy.prototype, 'learnRecordedBatchAsync');
    await loadRecording();

    const train = screen.getByRole('button', { name: 'Train from annotations' });
    fireEvent.click(train); await flush();
    expect(mockDecodedReplays).toBe(1);
    expect(learnBatch.mock.calls.map(([batch]) => batch.length)).toEqual(batchSize === 1 ? [1, 1, 1, 1] : [4]);
    const steeringByExample = learnBatch.mock.calls.flatMap(([batch]) => batch.map(({ targets }) => targets[0].action.steering));
    expect(steeringByExample.sort()).toEqual([0, 0.5, 0.5, 0.5]);
    expect(screen.getByText(/Completed\. Learning from recording.*1 epoch completed/)).toBeInTheDocument();
});

it('trains on the exact vision features and telemetry paired during replay', async () => {
    const fixture = trainingFixture();
    const sample = (time: number, steering: number) => JSON.stringify({
        ...fixture.live.currentTelemetry, Graphics_analyst_session_time: time, Physics_steer_angle: steering,
    });
    const times = Array.from({ length: 10 }, (_, index) => index / 10);
    const session = parseRecordedDrivingSession(times.flatMap((time) => [sample(time, 0), sample(time + 0.025, 0.6)]).join('\n'), 'acc');
    const depthIndex = fixture.observation.vision.features.length - 1;
    const depthAtTime = new Map<number, number>();
    mockFrames = times.map((time, index) => {
        const features = fixture.observation.vision.features.slice();
        features[depthIndex] = (index + 1) / 11;
        depthAtTime.set(session.rows[2 * index + 1].timeSeconds * 1000, features[depthIndex]);
        return { session, videoSeconds: time, telemetry: session.rows[2 * index], vision: { ...fixture.observation.vision, features } };
    });
    mockReplayFrame = (frame) => {
        const telemetry = session.rows[frame.telemetry!.index + 1];
        return { ...frame, videoSeconds: telemetry.timeSeconds, telemetry };
    };
    const learnBatch = jest.spyOn(DrivingPolicy.prototype, 'learnRecordedBatchAsync');

    await loadRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Train from annotations' })); await flush();

    expect(screen.getByText(/Completed\. Learning from recording.*8 samples.*1 epoch completed/)).toBeInTheDocument();
    expect(JSON.parse(savedJson).model.steps).toBe(6);
    expect(JSON.parse(savedJson).configuration.segmentationLabels).toEqual(fixture.observation.vision.classNames);
    const plans = learnBatch.mock.calls.flatMap(([batch]) => batch);
    expect(plans.map(({ targets }) => targets[0].action.steering)).toEqual(Array(6).fill(0.6));
    for (const { input } of plans) {
        expect(input.vision.features[depthIndex]).toBe(depthAtTime.get(input.recurrent!.capturedAt));
        expect(input.vision.classNames).toEqual(fixture.observation.vision.classNames);
        for (const { capturedAt, vision } of input.history) {
            expect(vision.features[depthIndex]).toBe(depthAtTime.get(capturedAt));
            expect(vision.classNames).toEqual(fixture.observation.vision.classNames);
        }
    }
});

it('collects usable vision and telemetry once before splitting and training', async () => {
    const { session: source, vision } = mockFrames[0];
    const session = parseRecordedDrivingSession(Array.from({ length: 12 }, (_, index) => JSON.stringify({
        ...source.rows[0].sample, Graphics_analyst_session_time: index / 10,
    })).join('\n'), 'acc');
    mockFrames = session.rows.map((row, index) => ({ session, videoSeconds: row.timeSeconds, telemetry: row,
        vision: index === 2 ? undefined : vision, startsRange: index === 0 || index === 6,
        clipLabel: index < 6 ? 'Warmup' : 'Unlabeled' }));

    await loadRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Train from annotations' })); await flush();

    expect(mockDecodedReplays).toBe(1);
    expect(screen.getByText(/Completed\. Learning from recording.*1 skipped.*1 epoch completed/)).toBeInTheDocument();
    expect(JSON.parse(savedJson).model.steps).toBe(5);
});

it('keeps decoded pairs shared by overlapping ranges in one partition', async () => {
    const source = mockFrames;
    mockFrames = [
        ...source.slice(0, 4).map((frame, index) => ({ ...frame, startsRange: index === 0 })),
        ...source.slice(2).map((frame, index) => ({ ...frame, startsRange: index === 0 })),
    ];
    const consume = jest.spyOn(RecordedDrivingReplay.prototype, 'consume');

    await loadRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Train from annotations' })); await flush();

    expect(screen.getByText(/Completed\. Learning from recording/)).toBeInTheDocument();
    const seen = new Map<number, string>();
    let repeated = 0;
    for (const [result, , , , partition] of consume.mock.calls) {
        const time = result.observation?.capturedAt;
        if (time === undefined || partition === undefined) continue;
        if (seen.has(time)) {
            expect(seen.get(time)).toBe(partition);
            repeated++;
        }
        seen.set(time, partition);
    }
    expect(repeated).toBe(2);
    expect(new Set(seen.values())).toEqual(new Set(['train', 'validation']));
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
        const session = parseRecordedDrivingSession(Array.from({ length: frames }, (_, index) => JSON.stringify({
            ...fixture.live.currentTelemetry, Static_track: track, Graphics_analyst_session_time: index / 10,
        })).join('\n'), game);
        return session.rows.map((row, index) => ({ session, recordingId: session.id, startsRange: index === 0,
            videoSeconds: row.timeSeconds, telemetry: row, vision: fixture.observation.vision, clipLabel: 'Warmup' }));
    });

    await loadRecording();
    fireEvent.click(screen.getByRole('button', { name: 'Train from annotations' })); await flush();

    expect(screen.getByText(/Completed\. Learning from recording.*12 samples.*1 epoch completed/)).toBeInTheDocument();
    expect(JSON.parse(savedJson).model.steps).toBe(10);
    expect(references).toHaveBeenCalledTimes(recordings.length);
});
