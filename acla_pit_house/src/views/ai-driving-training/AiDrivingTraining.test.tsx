import { mockDrivingGpu } from './driving-gpu-test-model';
import React from 'react';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import AiDrivingTraining from './AiDrivingTraining';
import type { AcTrainingProgress } from './ac-training';
import type { TrainingAnnotation } from './RecordedTrainingRanges';
import { DrivingPlanScorePanel } from './DrivingPlanScorePanel';
import { readDrivingTelemetry, type ObservationResult } from './driving-observation';
import { circuitMapFixture, trainingFixture, withFixtureVision } from './training-fixtures';
import { DrivingPolicy, emptyTrainingDocument, type PolicyCheckpoint } from './driving-policy';
import { DrivingTrainingLoop } from './driving-training-loop';
import { cloneConfig, DRIVING_ANALOG_AXES, DRIVING_GEAR_COUNT, drivingGearIndex } from './driving-model-config';
import { DRIVING_REWARD } from './driving-reward-settings';
import { saveDrivingModel } from './driving-model-storage';
import { drivingPlanStepOutputCount, encodeDrivingPlanState } from './driving-plan-state';
import { liveTelemetryStore } from 'views/live-session/live-telemetry-store';
import { LiveDrivingVisionReader } from './live-driving-vision';
import type { TrackVisionDetection } from 'views/live-session/track-vision/track-vision-types';
import type { CircuitMapDto } from 'views/circuit-maps/circuit-map-types';

let mockInput: ObservationResult;
const mockRead = jest.fn();
const mockFindComponentRef = jest.fn();
jest.mock('contexts/OperationComponentRefContext', () => ({
    OPERATION_COMPONENT_NAMES: { LIVE_SESSION: 'live-session' },
    useOptionalOperationComponentRefDirectory: () => ({ findComponentRef: mockFindComponentRef }),
}));
jest.mock('./driving-observation', () => ({
    ...jest.requireActual('./driving-observation'),
    readDrivingObservation: (...args: unknown[]) => args[5] === undefined
        ? jest.requireActual('./driving-observation').readDrivingObservation(...args) : mockRead(...args),
}));
// Match definition-list values to their terms through semantic queries.
const getDefinition = (label: string) => screen.getAllByRole('definition')[
    screen.getAllByRole('term').findIndex((term) => term.textContent === label)];
const flush = async () => { await act(async () => { for (let i = 0; i < 40; i++) await Promise.resolve(); }); };
const screenFrame = ({ vision }: ReturnType<typeof trainingFixture>) => ({ capturedAt: vision.capturedAt,
    vision: vision.vision!, telemetry: vision.telemetry!, timing: { capturedAt: vision.capturedAt,
        stages: { capture: 5 }, totalMs: 5, currentStage: null, finishedAt: vision.capturedAt + 5, state: 'complete' as const } });
const MODEL_PATH = 'C:/models/driving.json';
const files = new Map<string, string>();
let selectedFile: string | null;
const renderTraining = async (onOpenLiveSession = () => undefined) => {
    const view = render(<AiDrivingTraining onOpenLiveSession={onOpenLiveSession} />);
    fireEvent.click(screen.getByRole('button', { name: 'Human control' }));
    fireEvent.click(screen.getByRole('button', { name: 'AI control' }));
    fireEvent.click(screen.getByRole('button', { name: 'Live Session' }));
    await flush();
    return view;
};
const setCheckpointTargetGear = (checkpoint: PolicyCheckpoint, gear: number) => {
    const { planTimesSeconds } = checkpoint.configuration.actions;
    planTimesSeconds.forEach((_, step) => {
        const firstGear = step * drivingPlanStepOutputCount(checkpoint.configuration) + DRIVING_ANALOG_AXES;
        checkpoint.model.outputWeights.slice(firstGear, firstGear + DRIVING_GEAR_COUNT).forEach((row, i) => {
            row.fill(0);
            row[row.length - 1] = i === drivingGearIndex(gear) ? 4 : 0;
        });
    });
};

beforeEach(() => {
    jest.useFakeTimers();
    // Keep interpolated UI controls deterministic; policy tests cover exploration.
    jest.spyOn(Math, 'random').mockReturnValue(0.5);
    mockDrivingGpu();
    jest.spyOn(DrivingPolicy.prototype, 'initializeGpu');
    localStorage.clear();
    files.clear();
    const visionFixture = trainingFixture(Date.now());
    const { observation } = visionFixture;
    const config = withFixtureVision();
    config.network.hiddenUnits = 3;
    config.network.cameraProjectionUnits = 8;
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint();
    checkpoint.model.steps = 15;
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    selectedFile = MODEL_PATH;
    window.drivingModelFiles = {
        current: jest.fn(async () => selectedFile),
        choose: jest.fn(async () => MODEL_PATH),
        select: jest.fn(async (filePath) => { selectedFile = filePath; }),
        read: jest.fn(async (filePath) => {
            const json = files.get(filePath);
            if (json === undefined) throw new Error('Model file not found.');
            return json;
        }),
        write: jest.fn(async (filePath, json) => { files.set(filePath, json); }),
    };
    mockInput = { error: 'Waiting for live telemetry.' };
    const readVision = LiveDrivingVisionReader.prototype.read;
    const reader = jest.spyOn(LiveDrivingVisionReader.prototype, 'read').mockImplementation(function (this: LiveDrivingVisionReader, source) {
        const observation = mockInput.observation;
        if (source || !observation) return readVision.call(this, source);
        return { capturedAt: observation.capturedAt, vision: observation.vision,
            telemetry: { ...visionFixture.live, receivedAt: observation.measuredAt }, timing: undefined };
    });
    jest.spyOn(LiveDrivingVisionReader.prototype, 'getHistory').mockImplementation(() => {
        const frame = reader.mock.results[reader.mock.results.length - 1]?.value;
        if (!frame?.telemetry) return [];
        return [60, 40, 20].map((age) => ({ ...frame, capturedAt: frame.capturedAt - age,
            telemetry: { ...frame.telemetry, receivedAt: frame.telemetry.receivedAt - age } }));
    });
    mockRead.mockReset().mockImplementation((live, frame) => {
        if (!mockInput.observation || !frame || frame.capturedAt === mockInput.observation.capturedAt) return mockInput;
        return { observation: { ...mockInput.observation, capturedAt: frame.capturedAt, measuredAt: live.receivedAt } };
    });
    mockFindComponentRef.mockReset();
    window.virtualController = { connect: jest.fn().mockResolvedValue(undefined), apply: jest.fn().mockResolvedValue(undefined),
        disconnect: jest.fn().mockResolvedValue(undefined),
        installAccPreset: jest.fn().mockImplementation(async (deviceId) => ({
            name: `ACLA AI Training - vJoy ${deviceId}`, path: '/preset.json', deviceId,
        })) };
});
afterEach(async () => { await flush(); delete window.virtualController; delete window.drivingModelFiles; jest.restoreAllMocks(); jest.useRealTimers(); });

it('forwards every fresh telemetry event between controller ticks without a camera', async () => {
    const collect = jest.spyOn(DrivingTrainingLoop.prototype, 'recordTelemetry');
    const { live } = trainingFixture(Date.now());
    await renderTraining();
    act(() => { liveTelemetryStore.resetSession(); });
    collect.mockClear();
    act(() => {
        liveTelemetryStore.publishFrame({ type: 'frame', game: 'acc', sequence: 1, committedSequence: 1, committedCount: 1,
            sample: { ...live.currentTelemetry, Physics_gas: 0.2 } });
        liveTelemetryStore.publishFrame({ type: 'frame', game: 'acc', sequence: 2, committedSequence: 2, committedCount: 2,
            sample: { ...live.currentTelemetry, Physics_gas: 0.8 } });
    });
    expect(collect.mock.calls.map(([sample]) => sample.controls.throttle)).toEqual([0.2, 0.8]);
    expect(collect.mock.calls.map(([sample]) => sample.sampleIndex)).toEqual([0, 1]);
    expect(collect.mock.calls[1][0].measuredAt).toBe(collect.mock.calls[0][0].measuredAt);
    expect(mockInput.observation).toBeUndefined();
});

it.each([['ac', 'X/Y'], ['iracing', 'X/Z']])('shows the %s centerline, measured controls and paired history', async (game, axes) => {
    const { observation } = trainingFixture(Date.now());
    mockInput = { observation: { ...observation, context: { ...observation.context, game },
        controls: { throttle: 0.3, brake: 0.125, steering: -0.4 } } };
    await renderTraining();
    expect(screen.getByText('Current frame ready')).toBeInTheDocument();
    expect(screen.getByRole('img', { name: `Centerline input map (${axes})` })).toBeInTheDocument();
    expect(getDefinition('Measured throttle')).toHaveTextContent('30.0%');
    expect(getDefinition('Measured brake')).toHaveTextContent('12.5%');
    expect(getDefinition('Measured steering')).toHaveTextContent('-40.0%');
    expect(getDefinition('Vision and telemetry history')).toHaveTextContent('3 consecutive previous frames required');
    expect(screen.getByText(/Each frame pairs layered segmentation and relative depth with the telemetry/)).toBeInTheDocument();
    expect(getDefinition('Lap position')).toHaveTextContent('25.0%');
    expect(getDefinition('Speed')).toHaveTextContent('108.0 km/h');
});

it('waits for the map centerline instead of running on zero offsets', async () => {
    const fixture = trainingFixture(Date.now());
    jest.spyOn(LiveDrivingVisionReader.prototype, 'read').mockImplementation(() => screenFrame(fixture));
    jest.spyOn(liveTelemetryStore, 'getSnapshot').mockImplementation(() => fixture.live);
    mockRead.mockImplementation((...args) => jest.requireActual('./driving-observation').readDrivingObservation(...args));
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    expect(screen.getByLabelText('AI start status')).toHaveTextContent(/centerline/i);
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeDisabled();
    expect(getDefinition('Centerline')).toHaveTextContent('Waiting');
    expect(screen.queryByRole('img', { name: 'Centerline input map (X/Y)' })).not.toBeInTheDocument();
});

it('passes the Live Map and boundaries to observations and displays centerline and track rewards', async () => {
    const circuitMap: CircuitMapDto = { id: 'monza', game: 'acc', source_track_key: 'monza', circuit_name: 'Monza', resolution: 1000,
        samples: { ...circuitMapFixture().samples, ...Object.fromEntries(([['left_boundary', -5], ['right_boundary', 5]] as const).map(([side, x]) => [side,
            [-10, 0, 10].map((y, i) => ({ x, y, z: 0, normalized_position: 0.24 + i * 0.01, bin: 240 + i * 10,
                sample_count: 1, updated_at: '' }))])) } };
    let fixture = trainingFixture(Date.now(), 50, circuitMap);
    const map = { getCircuitMap: () => circuitMap };
    jest.spyOn(LiveDrivingVisionReader.prototype, 'read').mockImplementation(() => screenFrame(fixture));
    mockFindComponentRef.mockImplementation((name) => name === 'visualization:live-trajectory-map' ? { current: map } : null);
    jest.spyOn(liveTelemetryStore, 'getSnapshot').mockImplementation(() => fixture.live);
    mockRead.mockImplementation((...args) => jest.requireActual('./driving-observation').readDrivingObservation(...args));
    await renderTraining();
    expect(mockRead).toHaveBeenLastCalledWith(fixture.live, screenFrame(fixture), circuitMap, 50, expect.any(Number), expect.anything());
    expect(screen.getByLabelText('AI observation inputs')).not.toHaveTextContent(/reference lap|reference speed/i);
    expect(getDefinition('Centerline')).toHaveTextContent(/^50 samples behind · 50 samples ahead$/);
    const centerlineMap = screen.getByRole('img', { name: 'Centerline input map (X/Y)' });
    const lines = centerlineMap.querySelectorAll('polyline');
    expect(lines).toHaveLength(2);
    lines.forEach((line) => expect(line.getAttribute('points')?.split(' ')).toHaveLength(50));
    expect(lines[0].getAttribute('points')).not.toBe(lines[1].getAttribute('points'));
    expect(screen.queryByRole('slider', { name: 'Inspect centerline sample' })).not.toBeInTheDocument();
    expect(screen.getByLabelText('Off-track detection')).toHaveTextContent('Waiting for a scored transition.');
    expect(getDefinition('On-track reward').textContent).toBe('0');
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    act(() => { jest.advanceTimersByTime(200); }); await flush();
    fixture = trainingFixture(Date.now(), 50, circuitMap);
    ['front_left', 'front_right', 'rear_left', 'rear_right'].forEach((wheel, i) => {
        Object.assign(fixture.live.currentTelemetry, { [`Physics_tyre_contact_point_${wheel}_x`]: 7 + i % 2,
            [`Physics_tyre_contact_point_${wheel}_y`]: i < 2 ? 2 : -2 });
    });
    act(() => { jest.advanceTimersByTime(100); }); await flush();
    expect(getDefinition('Off-track penalty').textContent).toBe('-1');
    expect(getDefinition('On-track reward').textContent).toBe('0');
    expect(screen.getByLabelText('Off-track detection')).toHaveTextContent('Off track');
    act(() => { jest.advanceTimersByTime(200); }); await flush();
    fixture = trainingFixture(Date.now(), 50, circuitMap);
    Object.assign(fixture.live.currentTelemetry, { Graphics_normalized_car_position: 0.252 });
    ['front_left', 'front_right', 'rear_left', 'rear_right'].forEach((wheel, i) => {
        Object.assign(fixture.live.currentTelemetry, { [`Physics_tyre_contact_point_${wheel}_x`]: i % 2 ? 1 : -1,
            [`Physics_tyre_contact_point_${wheel}_y`]: i < 2 ? 4 : 0 });
    });
    act(() => { jest.advanceTimersByTime(100); }); await flush();
    expect(getDefinition('On-track reward').textContent).toBe('0.3');
    expect(getDefinition('Off-track penalty').textContent).toBe('0');
    expect(screen.getByLabelText('Off-track detection')).toHaveTextContent('On track');
    act(() => { jest.advanceTimersByTime(200); }); await flush();
    fixture = trainingFixture(Date.now(), 50, circuitMap);
    act(() => { jest.advanceTimersByTime(100); }); await flush();
    expect(getDefinition('Off-track penalty').textContent).toBe('0');
    expect(screen.getByLabelText('Off-track detection')).toHaveTextContent('Off-track detection unavailable');
    expect(getDefinition('On-track reward').textContent).toBe('0');
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
});

it('shows a GPU startup failure without starting AI controls', async () => {
    mockInput = { observation: trainingFixture(Date.now()).observation };
    jest.spyOn(DrivingPolicy.prototype, 'initializeGpu').mockRejectedValue(new Error('A hardware WebGPU device is required.'));
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    expect(screen.getByRole('alert')).toHaveTextContent('A hardware WebGPU device is required.');
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('No driver');
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeEnabled();
    expect(window.virtualController!.apply).not.toHaveBeenCalled();
});

it.each([false, true])('writes model files without legacy scoring settings (trained=%s)', async trained => {
    const original = trained ? JSON.parse(files.get(MODEL_PATH)!) : emptyTrainingDocument();
    const learning = { ...original.configuration.learning, cqlAlpha: 0.5 };
    const configuration = { ...original.configuration, learning, reward: { timingWeight: 1, totalLimit: 20 } };
    await saveDrivingModel(MODEL_PATH, { ...original, configuration });
    const saved = JSON.parse(files.get(MODEL_PATH)!);
    expect(saved.configuration).not.toHaveProperty('reward');
    expect(saved.configuration.learning).not.toHaveProperty('cqlAlpha');
    expect(saved).toEqual(original);
});

it('scores steering and pedal overlap even when the checkpoint contains old penalties', async () => {
    const { observation } = trainingFixture(Date.now()), config = cloneConfig();
    observation.controls = { throttle: 0.3, brake: 0, steering: -0.4 };
    config.network.hiddenUnits = 2;
    config.network.cameraProjectionUnits = 2;

    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, () => 0.5, withFixtureVision(config)).checkpoint();
    const reward = { timingWeight: 1, totalLimit: 0.1, pedalReversalWindowMs: 1, steeringChangeWeight: 0 };
    files.set(MODEL_PATH, JSON.stringify({ ...checkpoint, configuration: { ...checkpoint.configuration, reward } }));
    mockInput = { observation };
    const infer = DrivingPolicy.prototype.decideAsync;
    const pedalValues = [0.8, -0.6, 0.4];
    jest.spyOn(DrivingPolicy.prototype, 'decideAsync').mockImplementation(async function (this: DrivingPolicy, ...args) {
        const decision = await infer.apply(this, args);
        decision.explorationGearAt = undefined;
        decision.plan.forEach((point, step) => {
            // Request reverse for the last 200 ms of the observation while third gear stays engaged.
            point.action.gear = step < 2 ? 1 : -1;
            point.action.steering = step === 1 ? -0.4 : 0.4;
            point.action.pedal = pedalValues[step] ?? -0.2;
            point.latent[0] = Math.atanh(point.action.pedal);
            point.latent[1] = Math.atanh(point.action.steering);
        });
        return decision;
    });
    const learn = jest.spyOn(DrivingPolicy.prototype, 'learnAsync');
    await renderTraining();
    expect(getDefinition('Steering and pedal overlap penalty').textContent).toBe('0');
    expect(getDefinition('Steering-change penalty').textContent).toBe('0');
    expect(getDefinition('Pedal-change penalty').textContent).toBe('0');
    expect(getDefinition('Reverse request penalty').textContent).toBe('0');
    expect(screen.queryByText('Direction mismatch penalty')).not.toBeInTheDocument();
    expect(screen.queryByText('Throttle-change penalty')).not.toBeInTheDocument();
    expect(screen.queryByText('Brake-change penalty')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    for (let i = 0; i < 4; i++) {
        act(() => { jest.advanceTimersByTime(100); }); await flush();
    }
    mockInput = { observation: { ...observation, capturedAt: Date.now(), measuredAt: Date.now() } };
    act(() => { jest.advanceTimersByTime(20); }); await flush();
    expect(getDefinition('Normalized position progress').textContent).toBe('0');
    expect(Number(getDefinition('Steering and pedal overlap penalty').textContent)).toBeCloseTo(-0.024, 6);
    expect(screen.queryByText(/Scored speed gap/)).not.toBeInTheDocument();
    expect(Number(getDefinition('Steering-change penalty').textContent)).toBeCloseTo(-0.032);
    expect(Number(getDefinition('Pedal-change penalty').textContent)).toBeCloseTo(-0.05);
    expect(Number(getDefinition('Reverse request penalty').textContent)).toBeCloseTo(-0.2);
    expect(learn).not.toHaveBeenCalled();
    const driver = within(screen.getByRole('region', { name: 'AI driver' }));
    expect(Number(driver.getByText(/^-/, { selector: 'strong' }).textContent)).toBeCloseTo(-0.306, 6);
    expect(screen.getByText(/reverse steering direction or resume turning after a pause/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
});

it.each([[30, 0, 0, 0], [30, 23, 0, 0], [10 / 3.6, 0, 0, 0], [30, 24, -6, 0.4], [30, 36, 6, 0.4]])(
    'shows impact confidence, severity, penalty and unavailable timing after a jolt (from=%s, forward=%s, right=%s, steering=%s)', async (initial, forward, right, steering) => {
    const observation = { ...trainingFixture(Date.now()).observation, speed: initial * 3.6,
        localVelocity: [0, initial, 0] as [number, number, number] };
    observation.controls = { ...observation.controls, steering };
    mockInput = { observation };
    await renderTraining();
    expect(screen.getByLabelText('Impact estimate')).toHaveTextContent('Waiting for two fresh motion samples.');
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    act(() => { jest.advanceTimersByTime(200); }); await flush();
    mockInput = { observation: { ...observation, capturedAt: Date.now(), measuredAt: Date.now(),
        localVelocity: [right, forward, 0], speed: Math.hypot(right, forward) * 3.6 } };
    act(() => { jest.advanceTimersByTime(100); }); await flush();
    if (initial === 30 && forward === 0) {
        expect(getDefinition('Impact penalty').textContent).toBe('-5');
        expect(screen.getByLabelText('Impact estimate')).toHaveTextContent('Possible impact · Confidence 100% · Estimated severity 100/100');
    } else {
        expect(Number(getDefinition('Impact penalty').textContent)).toBeLessThan(-0.4);
        expect(screen.getByLabelText('Impact estimate')).toHaveTextContent('Possible impact');
    }
    expect(screen.getByLabelText('Impact estimate')).toHaveTextContent(/Excess Δv .* m\/s/);
    act(() => { jest.setSystemTime(Date.now() + 500); });
    mockInput = { observation: { ...observation, capturedAt: Date.now(), measuredAt: Date.now() } };
    act(() => { jest.advanceTimersByTime(100); }); await flush();
    expect(getDefinition('Impact penalty').textContent).toBe('0');
    expect(screen.getByLabelText('Impact estimate')).toHaveTextContent('Impact estimate unavailable');
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
});

it.each([20, 80])('shows a brief %s km/h impact from live telemetry between slow AI frames', async (kph) => {
    const fixture = trainingFixture(Date.now());
    act(() => liveTelemetryStore.resetSession());
    let sequence = 0;
    const speed = kph / 3.6;
    const publish = (forward = speed, right = 0) => {
        sequence++;
        liveTelemetryStore.publishFrame({ type: 'frame', game: 'acc', sequence,
            committedSequence: sequence, committedCount: sequence, sample: { ...fixture.live.currentTelemetry,
                Physics_local_velocity_x: right, Physics_local_velocity_y: forward, Physics_speed_kmh: Math.hypot(right, forward) * 3.6 } });
    };
    act(() => publish());
    const live = liveTelemetryStore.getSnapshot();
    const initial = { ...fixture.observation, speed: kph, localVelocity: [0, speed, 0] as [number, number, number],
        session: JSON.stringify([live.sessionGeneration, live.streamGeneration, 'acc', 'GT3', 'monza']) };
    mockInput = { observation: initial };
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    act(() => { jest.advanceTimersByTime(100); publish(speed * 0.6, speed * 0.3); }); await flush();
    for (let i = 0; i < 7; i++) {
        act(() => { jest.advanceTimersByTime(100); publish(); }); await flush();
    }
    mockInput = { observation: { ...initial, capturedAt: Date.now(), measuredAt: Date.now() } };
    act(() => { jest.advanceTimersByTime(100); publish(); }); await flush();
    expect(Number(getDefinition('Impact penalty').textContent)).toBeLessThan(0);
    expect(screen.getByLabelText('Impact estimate')).toHaveTextContent('Possible impact');
    // The next image must follow the acknowledgement of the newly applied action.
    act(() => { jest.advanceTimersByTime(100); publish(); }); await flush();
    mockInput = { observation: { ...initial, capturedAt: Date.now(), measuredAt: Date.now() } };
    act(() => { jest.advanceTimersByTime(100); publish(); }); await flush();
    expect(Number(getDefinition('Impact penalty').textContent)).toBe(0);
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
});

it.each([
    { motion: 'wrong G-force while gaining forward speed below the blocking threshold', blocking: null,
        forward: 0.1, longitudinalGForce: 0.8, longitudinalAcceleration: 0.3, gear: 3, pedal: 0.8 },
    { motion: 'wrong G-force while slowing in reverse below the blocking threshold', blocking: null,
        forward: -1.1, longitudinalGForce: -0.8, longitudinalAcceleration: 0.4, gear: -1, pedal: 0.8 },
    { motion: 'motion against the selected gear above the blocking threshold', blocking: null,
        forward: 12, gear: -1, pedal: 0.8 },
    { motion: 'repeated wall bumps at 90% throttle', blocking: 'Forward/backward',
        forward: 0, longitudinalVelocityCycle: [0, 0.1, 0.4, 0.8, 1.1, 0.65, 0.3, 0.05],
        longitudinalForceCycle: [-1.15, -0.45, 0.3, 0.32, 0.34, 0.36, 0.34, 0.3],
        sampleIntervalMs: 30, sampleCount: 36, gear: 1, pedal: 0.9 },
    { motion: 'weak repeated wall bumps while crawling at high throttle', blocking: 'Forward/backward',
        forward: 0.1, longitudinalVelocityCycle: [0.1, 0.16, 0.12, 0, -0.04, 0, 0.06, 0.1],
        longitudinalForceCycle: [-0.07, -0.052, 0.018, 0.028, 0.031, 0.025, 0.02],
        sampleIntervalMs: 30, sampleCount: 36, gear: 1, pedal: 0.95 },
    { motion: 'weak repeated wall bumps that display zero speed', blocking: 'Forward/backward',
        forward: 0.1, longitudinalVelocityCycle: [0.1, 0.16, 0.12, 0.001, -0.04, 0.001, 0.06, 0.1],
        longitudinalForceCycle: [-0.07, -0.052, 0.018, 0.028, 0.031, 0.025, 0.02],
        sampleIntervalMs: 30, sampleCount: 36, gear: 1, pedal: 0.95 },
    { motion: 'weak repeated wall bumps while displayed speed stays above zero', blocking: null,
        forward: 0.1, longitudinalVelocityCycle: [0.1, 0.16, 0.12, 0.02, -0.04, 0.02, 0.06, 0.1],
        longitudinalForceCycle: [-0.07, -0.052, 0.018, 0.028, 0.031, 0.025, 0.02],
        sampleIntervalMs: 30, sampleCount: 36, gear: 1, pedal: 0.95 },
    { motion: 'steady forward crawl without longitudinal G-force', blocking: null,
        forward: 0.02, gear: 1, pedal: 0.4 },
    { motion: 'sustained throttle at a standstill without longitudinal G-force', blocking: 'Forward/backward',
        forward: 0, gear: 1, pedal: 0.4 },
    { motion: 'wrong G-force at a standstill in forward gear', blocking: 'Forward/backward',
        forward: 0, longitudinalGForce: 0.8, gear: 3, pedal: 0.8 },
    { motion: 'held throttle at a standstill in neutral', blocking: 'Forward/backward',
        forward: 0, gear: 0, pedal: 0.95 },
    { motion: 'neutral without throttle', blocking: null,
        forward: 0, gear: 0, pedal: 0 },
    { motion: 'sideways rebounds', blocking: 'Horizontal',
        forward: 20, lateralRebound: 1.2, steering: 0.3, gear: 3, pedal: 0 },
    { motion: 'correct G-force for less than 500 ms at a standstill', blocking: 'Forward/backward',
        forward: 0, longitudinalGForce: -0.8, gear: 3, pedal: 0.8, sampleCount: 6 },
    { motion: 'sustained correct G-force at a standstill in forward gear', blocking: 'Forward/backward',
        forward: 0, longitudinalGForce: -0.8, gear: 3, pedal: 0.8 },
    { motion: 'sustained correct G-force at a standstill in reverse gear', blocking: 'Forward/backward',
        forward: 0, longitudinalGForce: 0.8, gear: -1, pedal: 0.8 },
    { motion: 'sustained force under brake only', blocking: null,
        forward: 0, longitudinalGForce: -0.8, gear: 3, pedal: -0.8 },
])('scores the expected blocking penalties for $motion', async ({
    blocking, forward, longitudinalGForce = 0, longitudinalAcceleration = 0, lateralRebound = 0, steering = 0, gear, pedal,
    longitudinalForceCycle, longitudinalVelocityCycle, sampleIntervalMs = 50, sampleCount = 28,
}) => {
    const startedAt = Date.now();
    const fixture = trainingFixture(startedAt);
    act(() => liveTelemetryStore.resetSession());
    const throttle = Math.max(0, pedal);
    const brake = Math.max(0, -pedal);
    let longitudinal = forward;
    let force = longitudinalGForce;
    let sequence = 0;
    const publish = (lateral = 0) => {
        sequence++;
        liveTelemetryStore.publishFrame({ type: 'frame', game: 'acc', sequence,
            committedSequence: sequence, committedCount: sequence, sample: { ...fixture.live.currentTelemetry,
                Physics_local_velocity_x: lateral, Physics_local_velocity_y: longitudinal, Physics_g_force_y: force,
                Physics_speed_kmh: Math.hypot(lateral, longitudinal) * 3.6,
                Physics_local_angular_vel_z: 0, Physics_steer_angle: steering, Physics_gas: throttle, Physics_brake: brake,
                Physics_gear: gear + 1 } });
    };
    act(() => publish());
    const live = liveTelemetryStore.getSnapshot();
    const initial = { ...fixture.observation, speed: Math.abs(forward) * 3.6, localVelocity: [0, forward, 0] as [number, number, number],
        gForce: [0, longitudinalGForce, 1] as [number, number, number],
        yawRate: 0, gear, controls: { throttle, brake, steering },
        session: JSON.stringify([live.sessionGeneration, live.streamGeneration, 'acc', 'GT3', 'monza']) };
    mockInput = { observation: initial };
    await renderTraining();
    expect(getDefinition('Forward/backward blocking penalty')).toHaveTextContent('—');
    expect(getDefinition('Horizontal blocking penalty')).toHaveTextContent('0');
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    const sampleMotion = (index: number) => {
        jest.advanceTimersByTime(sampleIntervalMs);
        if (longitudinalForceCycle) force = longitudinalForceCycle[index % longitudinalForceCycle.length];
        if (longitudinalVelocityCycle) longitudinal = longitudinalVelocityCycle[index % longitudinalVelocityCycle.length];
        else longitudinal += longitudinalAcceleration * sampleIntervalMs / 1000;
        publish(index % 8 >= 4 ? lateralRebound : 0);
    };
    const scoreObservation = async () => {
        mockInput = { observation: { ...initial, capturedAt: Date.now(), measuredAt: Date.now(),
            localVelocity: [0, longitudinal, 0], speed: Math.abs(longitudinal) * 3.6, gForce: [0, force, 1] } };
        act(() => { jest.advanceTimersByTime(20); }); await flush();
    };
    for (let i = 0; i < sampleCount; i++) {
        act(() => sampleMotion(i));
        await flush();
    }
    await scoreObservation();
    const episodeReward = () => Number(screen.getByText('Episode reward').previousElementSibling?.textContent);
    const previousTotal = episodeReward();
    act(() => sampleMotion(sampleCount));
    await flush();
    await scoreObservation();
    for (const direction of ['Forward/backward', 'Horizontal']) {
        const penalty = Number(getDefinition(`${direction} blocking penalty`).textContent);
        if (direction === blocking) expect(penalty).toBeLessThan(0);
        else expect(penalty).toBe(0);
    }
    const rewardBreakdown = within(screen.getByRole('region', { name: 'Reward signal' })).getAllByRole('definition')
        .reduce((total, entry) => total + Number(entry.textContent), 0);
    const { totalLimit } = DRIVING_REWARD;
    const total = Math.max(-totalLimit, Math.min(totalLimit, rewardBreakdown));
    expect(episodeReward() - previousTotal).toBeCloseTo(total, 9);
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
});

it('keeps the longitudinal blocking penalty through live and scored rebound motion', async () => {
    const fixture = trainingFixture(Date.now());
    act(() => liveTelemetryStore.resetSession());
    let sequence = 0;
    const publishMotion = (forward: number, freshCamera = true) => {
        sequence++;
        liveTelemetryStore.publishFrame({ type: 'frame', game: 'acc', sequence,
            committedSequence: sequence, committedCount: sequence, sample: { ...fixture.live.currentTelemetry,
                Physics_local_velocity_x: 0, Physics_local_velocity_y: forward, Physics_g_force_y: 0,
                Physics_speed_kmh: forward * 3.6 } });
        const telemetry = readDrivingTelemetry(liveTelemetryStore.getSnapshot())!;
        const observation = freshCamera
            ? { ...fixture.observation, ...telemetry, capturedAt: Date.now() }
            : mockInput.observation!;
        mockInput = { observation, telemetry };
    };
    const advance = async (ms: number) => {
        act(() => { jest.advanceTimersByTime(ms); }); await flush();
    };
    const episodeReward = () => Number(screen.getByText('Episode reward').previousElementSibling?.textContent);
    const blockingPenalty = () => Number(getDefinition('Forward/backward blocking penalty').textContent);

    act(() => publishMotion(0));
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    for (let i = 0; i < 4; i++) {
        await advance(100);
        act(() => publishMotion(0));
    }
    await advance(50);
    const stationaryPenalty = blockingPenalty();
    expect(stationaryPenalty).toBeLessThan(0);
    const stationaryReward = episodeReward();

    // The live feed reports movement before a new camera frame can be scored.
    act(() => publishMotion(1.5, false));
    await advance(150);
    expect(getDefinition('Speed')).toHaveTextContent('0.0 km/h');
    expect(blockingPenalty()).toBe(stationaryPenalty);
    expect(episodeReward()).toBe(stationaryReward);

    act(() => publishMotion(2));
    await advance(50);
    expect(blockingPenalty()).toBeLessThan(0);
    const rewardBreakdown = within(screen.getByRole('region', { name: 'Reward signal' })).getAllByRole('definition')
        .reduce((total, entry) => total + Number(entry.textContent), 0);
    const { totalLimit } = DRIVING_REWARD;
    const total = Math.max(-totalLimit, Math.min(totalLimit, rewardBreakdown));
    expect(episodeReward()).not.toBe(stationaryReward);
    expect(episodeReward() - stationaryReward).toBeCloseTo(total, 9);
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
});

it.each([
    { maneuver: 'forward to reverse through neutral', direction: 1, throughNeutral: true },
    { maneuver: 'reverse to forward', direction: -1, throughNeutral: false },
])('scores longitudinal blocking after the fixed grace period when changing from $maneuver', async ({ direction, throughNeutral }) => {
    const fixture = trainingFixture(Date.now());
    act(() => liveTelemetryStore.resetSession());
    let sequence = 0;
    let normalizedPosition = fixture.observation.normalizedPosition!;
    const publishMotion = (velocity: number, gear: number, throttle: number) => {
        sequence++;
        normalizedPosition += velocity * 0.08 / 400;
        liveTelemetryStore.publishFrame({ type: 'frame', game: 'acc', sequence, committedSequence: sequence, committedCount: 1,
            sample: { ...fixture.live.currentTelemetry, Physics_gas: throttle, Physics_gear: gear + 1,
                Graphics_normalized_car_position: normalizedPosition,
                Physics_local_velocity_x: 0, Physics_local_velocity_y: velocity, Physics_g_force_y: -0.35 * gear,
                Physics_speed_kmh: Math.abs(velocity) * 3.6 } });
        const telemetry = readDrivingTelemetry(liveTelemetryStore.getSnapshot())!;
        mockInput = { observation: { ...fixture.observation, ...telemetry, normalizedPosition, capturedAt: Date.now() }, telemetry };
    };
    const advance = async () => {
        act(() => { jest.advanceTimersByTime(80); });
        await flush();
    };
    const episodeReward = () => Number(screen.getByText('Episode reward').previousElementSibling?.textContent);
    const scoreMotion = async (velocity: number, gear: number, throttle: number) => {
        const previousTotal = episodeReward();
        act(() => publishMotion(velocity, gear, throttle));
        await advance();
        expect(episodeReward()).not.toBe(previousTotal);
    };

    act(() => publishMotion(3 * direction, direction, 0.3));
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    await advance();
    await scoreMotion(2 * direction, direction, 0.3);
    if (throughNeutral) await scoreMotion(1.6 * direction, 0, 0);
    for (const velocity of [0.85, 0.75, 0.65, 0.55, 0.45, 0, 0.25]) {
        await scoreMotion(velocity * direction, -direction, 0.7);
        expect(getDefinition('Forward/backward blocking penalty')).toHaveTextContent(/^0$/);
    }
    await scoreMotion(0.15 * direction, -direction, 0.7);
    await scoreMotion(0.05 * direction, -direction, 0.7);
    const blockingPenalty = () => Number(getDefinition('Forward/backward blocking penalty').textContent);
    expect(blockingPenalty()).toBeLessThan(0);

    for (let sample = 0; sample < 7; sample++) {
        await scoreMotion(-0.3 * direction, -direction, 0.7);
        expect(blockingPenalty()).toBeLessThan(0);
    }
    await scoreMotion(-0.3 * direction, -direction, 0.7);
    await scoreMotion(-0.3 * direction, -direction, 0.7);
    expect(blockingPenalty()).toBe(0);
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
});

it('honors Stop while preparing the GPU', async () => {
    mockInput = { observation: trainingFixture(Date.now()).observation };
    let ready!: () => void;
    jest.spyOn(DrivingPolicy.prototype, 'initializeGpu').mockImplementation(() => new Promise<void>((resolve) => { ready = resolve; }));
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    expect(screen.getByText('Preparing GPU…')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    ready(); await flush();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('No driver');
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeEnabled();
});

it('enables a restored model with unchanged inputs even when its context keys were reordered', async () => {
    const { observation } = trainingFixture(Date.now());
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision()).checkpoint();
    checkpoint.model.steps = 10;
    const { game, car, map } = checkpoint.model.context;
    checkpoint.model.context = { map, car, game };
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    mockInput = { observation };
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    act(() => { jest.advanceTimersByTime(250); });
    expect(screen.queryByText(/does not match|belongs to different inputs/)).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeEnabled();
    expect(JSON.parse(files.get(MODEL_PATH)!)).toEqual(checkpoint);
});

it('uses the paired capture after a slow model load for inference', async () => {
    const fixture = trainingFixture(Date.now());
    const config = cloneConfig();
    config.network.hiddenUnits = 3;
    config.network.cameraProjectionUnits = 8;

    const checkpoint = new DrivingPolicy(fixture.observation.context, fixture.observation.features.length, Math.random, withFixtureVision(config)).checkpoint();
    checkpoint.model.steps = 10;
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    const map = { getCircuitMap: () => fixture.circuitMap };
    jest.spyOn(LiveDrivingVisionReader.prototype, 'read').mockImplementation(() => screenFrame(fixture));
    mockFindComponentRef.mockImplementation((name) => name === 'visualization:live-trajectory-map' ? { current: map } : null);
    jest.spyOn(liveTelemetryStore, 'getSnapshot').mockImplementation(() => fixture.live);
    mockRead.mockImplementation((...args) => jest.requireActual('./driving-observation').readDrivingObservation(...args));
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeEnabled();

    const restore = DrivingPolicy.restore;
    jest.spyOn(DrivingPolicy, 'restore').mockImplementation((document) => {
        const restored = restore(document);
        // Large JSON validation/copying blocks delivery of the next telemetry event.
        jest.setSystemTime(Date.now() + Math.max(config.runtime.telemetryMaxAgeMs, config.runtime.visionMaxAgeMs) + 1);
        return restored;
    });
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('AI');
    const table = screen.getByRole('table', { name: 'Planned driving actions' });
    expect(within(table).getAllByRole('rowheader')).toHaveLength(config.actions.planTimesSeconds.length);
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    expect(JSON.parse(files.get(MODEL_PATH)!)).toEqual(checkpoint);
});

it('runs a saved model from another game, car and map', async () => {
    const { observation } = trainingFixture(Date.now());
    const config = cloneConfig();
    config.network.hiddenUnits = 3;
    config.network.cameraProjectionUnits = 8;

    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision(config)).checkpoint();
    checkpoint.model.steps = 10;
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    mockInput = { observation: { ...observation, context: { game: 'iracing', car: 'MX5', map: 'spa' }, session: 'another-session' } };
    const view = await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeEnabled();
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('AI');
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    expect(JSON.parse(files.get(MODEL_PATH)!)).toEqual(checkpoint);
    view.unmount(); await flush();
    mockInput = { observation };
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('AI');
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(window.drivingModelFiles!.choose).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
});

it('shows input layout mismatches and recovers on another combination without replacing the saved model', async () => {
    const { observation } = trainingFixture(Date.now());
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision()).checkpoint();
    checkpoint.model.steps = 10;
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    mockInput = { observation: { ...observation, context: { game: 'iracing', car: 'MX5', map: 'spa' },
        features: observation.features.slice(16) } };
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    act(() => { jest.advanceTimersByTime(250); });
    const warning = screen.getByRole('alert');
    expect(warning).not.toHaveTextContent('Game:');
    expect(warning).not.toHaveTextContent('Car:');
    expect(warning).not.toHaveTextContent('Track:');
    expect(warning).not.toHaveTextContent('Segmentation labels');
    expect(warning).toHaveTextContent(`Input count: saved ${observation.features.length}; live ${observation.features.length - 16}.`);
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeDisabled();
    mockInput = { observation: { ...mockInput.observation!, features: observation.features } };
    act(() => { jest.advanceTimersByTime(250); });
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeEnabled();
    expect(JSON.parse(files.get(MODEL_PATH)!)).toEqual(checkpoint);
});

it('shows overlap and reverse costs separately and includes reversal frequency in the steering cost', () => {
    const costs = { steeringPedal: 0.04, steeringChange: 0.0106, pedalChange: 0.02, highGearReverse: 0.2, total: 0.2706, reversals: 3, reversalHz: 0.6 };
    const view = render(<DrivingPlanScorePanel score={{ costs, learned: 0.02, expectedReturn: -0.2506 }} />);
    expect(getDefinition('Critic estimate')).toHaveTextContent('0.0200');
    expect(getDefinition('Calculated costs')).toHaveTextContent('0.2706');
    expect(getDefinition('Expected return')).toHaveTextContent('-0.2506');
    expect(within(screen.getByLabelText('Discounted control costs')).getAllByRole('term')).toHaveLength(4);
    expect(getDefinition('Steering and pedal overlap')).toHaveTextContent('0.0400');
    expect(getDefinition('Steering movement')).toHaveTextContent('0.0106');
    expect(getDefinition('Pedal reversals')).toHaveTextContent('0.0200');
    expect(getDefinition('Reverse request in second gear or higher')).toHaveTextContent('0.2000');
    expect(screen.getByText(/using the starting gear for every step/)).toBeInTheDocument();
    expect(screen.getByText(/Steering reversals · 3/)).toHaveTextContent('(0.60/s) · Steering cost includes a 1.06× multiplier.');
    view.rerender(<DrivingPlanScorePanel score={{ costs }} />);
    expect(getDefinition('Critic estimate')).toHaveTextContent('—');
    expect(getDefinition('Calculated costs')).toHaveTextContent('0.2706');
    expect(getDefinition('Expected return')).toHaveTextContent('—');
});

it('displays the complete action plan in a focusable scroll region and clears it on Stop', async () => {
    const { observation } = trainingFixture(Date.now());
    const config = cloneConfig();
    config.network.hiddenUnits = 3;

    config.network.cameraProjectionUnits = 8;
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision(config)).checkpoint();
    checkpoint.model.steps = 10;
    config.actions.planTimesSeconds.forEach((_, step) => {
        const state = encodeDrivingPlanState(config, { speedKmh: 40 + step, localVelocity: [-step, 2, 3] });
        const offset = step * drivingPlanStepOutputCount(config) + config.actions.outputs.length;
        state.forEach((value, index) => { checkpoint.model.outputWeights[offset + index][config.network.hiddenUnits] = value; });
    });
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    mockInput = { observation };
    await renderTraining();
    const planRegion = screen.getByRole('region', { name: 'Scrollable action plan' });
    expect(planRegion).toHaveAttribute('tabindex', '0');
    const table = within(planRegion).getByRole('table', { name: 'Planned driving actions' });
    expect(table).toHaveAccessibleDescription(/The plan selects reverse \(-1\) or forward \(1\)/);
    expect(within(table).getByText('Start an AI run to see its plan.')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    act(() => { jest.advanceTimersByTime(250); });
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    expect(within(table).getAllByRole('row')).toHaveLength(52);
    const score = screen.getByRole('region', { name: 'Proposed plan score' });
    expect(score).toHaveTextContent('Calculated costs');
    expect(within(table).getByRole('columnheader', { name: 'Drive direction' })).toBeInTheDocument();
    expect(within(table).getByRole('columnheader', { name: 'Speed (km/h)' })).toBeInTheDocument();
    expect(within(table).getByRole('columnheader', { name: 'Local velocity XYZ (m/s)' })).toBeInTheDocument();
    within(table).getAllByRole('row').slice(1).forEach((row, step) => {
        const cells = within(row).getAllByRole('cell');
        expect(cells[3]).toHaveTextContent(`${40 + step}.0`);
        expect(cells[4]).toHaveTextContent(`${(-step).toFixed(2)} / 2.00 / 3.00`);
    });
    expect(within(table).getAllByRole('rowheader').map((cell) => cell.textContent))
        .toEqual(Array.from({ length: 51 }, (_, step) => `${(step / 10).toFixed(1)} s`));
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    expect(within(table).getByText('Start an AI run to see its plan.')).toBeInTheDocument();
    expect(score).not.toBeInTheDocument();
});

it('waits for same-frame live segmentation and depth and drops the observation when sharing stops', async () => {
    const fixture = trainingFixture(Date.now());
    const depth = fixture.vision.detections.depth!;
    if (depth.task !== 'depth') throw new Error('Expected a depth fixture.');
    const withDepth = depth.values;
    delete depth.values;
    const getLatestDetection = jest.fn((): TrackVisionDetection | null => fixture.vision);
    const requestDepthValues = jest.fn(async () => undefined);
    const map = { getCircuitMap: () => fixture.circuitMap };
    mockFindComponentRef.mockImplementation((name) => name === 'visualization:track-vision' ? { current: { getLatestDetection, requestDepthValues } }
        : name === 'visualization:live-trajectory-map' ? { current: map } : null);
    const telemetry = jest.spyOn(liveTelemetryStore, 'getSnapshot').mockReturnValue(fixture.live);
    mockRead.mockImplementation((...args) => jest.requireActual('./driving-observation').readDrivingObservation(...args));
    await renderTraining();
    expect(screen.getByText('Waiting for segmentation and relative depth from the same capture.')).toBeInTheDocument();
    expect(requestDepthValues).toHaveBeenCalled();

    depth.values = withDepth;
    const latest = { ...fixture.live, receivedAt: Date.now(), currentTelemetry: { ...fixture.live.currentTelemetry, Physics_speed_kmh: 150 } };
    telemetry.mockReturnValue(latest);
    act(() => { jest.advanceTimersByTime(250); });
    const frame = mockRead.mock.calls[mockRead.mock.calls.length - 1][1];
    expect(frame.vision).toEqual(fixture.observation.vision);
    expect(frame.telemetry).toBe(fixture.vision.telemetry);
    expect(frame).not.toHaveProperty('position');
    expect(frame).not.toHaveProperty('camera');
    expect(getDefinition('Speed')).toHaveTextContent('108.0 km/h');
    expect(mockFindComponentRef).toHaveBeenCalledWith('visualization:track-vision');

    getLatestDetection.mockReturnValue(null);
    telemetry.mockReturnValue({ ...latest, receivedAt: Date.now() });
    act(() => { jest.advanceTimersByTime(250); });
    expect(screen.getByText(/Waiting for fresh Track Vision/)).toBeInTheDocument();
});

it('runs live inference with the three immediately preceding publications even between polls', async () => {
    jest.mocked(LiveDrivingVisionReader.prototype.read).mockRestore();
    jest.mocked(LiveDrivingVisionReader.prototype.getHistory).mockRestore();
    const startedAt = Date.now();
    const fixture = trainingFixture(startedAt);
    const config = withFixtureVision(cloneConfig());
    config.network.hiddenUnits = 3;
    config.network.cameraProjectionUnits = 8;
    const { observation } = fixture;
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint();
    checkpoint.model.steps = 10;
    files.set(MODEL_PATH, JSON.stringify(checkpoint));

    let capture = fixture.vision;
    let onDetection: (() => void) | undefined;
    const source = { getLatestDetection: () => capture, requestDepthValues: async () => undefined,
        subscribeDetection: (listener: () => void) => {
            onDetection = listener;
            return () => { onDetection = undefined; };
        } };
    const map = { getCircuitMap: () => fixture.circuitMap };
    mockFindComponentRef.mockImplementation((name) => name === 'visualization:track-vision' ? { current: source }
        : name === 'visualization:live-trajectory-map' ? { current: map } : null);
    jest.spyOn(liveTelemetryStore, 'getSnapshot').mockImplementation(() => capture.telemetry!);
    mockRead.mockImplementation((...args) => jest.requireActual('./driving-observation').readDrivingObservation(...args));
    const decide = jest.spyOn(DrivingPolicy.prototype, 'decideAsync');

    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    expect(decide).not.toHaveBeenCalled();
    expect(screen.getByText(/waiting for three consecutive previous frames/)).toBeInTheDocument();

    for (const elapsed of [200, 405, 630, 845]) {
        const capturedAt = startedAt + elapsed;
        capture = { ...capture, capturedAt, telemetry: { ...fixture.live, receivedAt: capturedAt,
            currentTelemetry: { ...fixture.live.currentTelemetry, Physics_gas: elapsed / 1000 } } };
        onDetection?.();
    }
    jest.setSystemTime(capture.capturedAt);
    act(() => { jest.advanceTimersByTime(20); }); await flush();
    expect(decide).toHaveBeenCalledTimes(1);
    const [input] = decide.mock.calls[0];
    expect(input.recurrent?.capturedAt).toBe(startedAt + 845);
    expect(input.history.map(({ capturedAt }) => capturedAt - startedAt)).toEqual([200, 405, 630]);
    expect(input.history.map(({ features }) => features[54])).toEqual([0.2, 0.405, 0.63]);
    expect(input.features[54]).toBe(0.845);
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
});

it('shows direct observation inputs without summary metadata', async () => {
    mockInput = { observation: trainingFixture(Date.now()).observation };
    await renderTraining();
    act(() => { jest.advanceTimersByTime(250); });
    ['Current observation', 'Observation history', 'Total policy inputs'].forEach((label) => {
        expect(screen.queryByText(label)).not.toBeInTheDocument();
    });
    expect(getDefinition('Driving vision')).toHaveTextContent('64 × 36 layered segmentation and relative depth');
    expect(getDefinition('Driving vision')).not.toHaveTextContent(/Waiting/);
    for (const label of ['Reconstructed scene', 'Depth model', 'Segmentation labels']) {
        expect(screen.queryByText(label)).not.toBeInTheDocument();
    }
    mockInput = { error: 'Invalid segmentation and depth features.' };
    act(() => { jest.advanceTimersByTime(250); });
    expect(getDefinition('Driving vision')).toHaveTextContent('64 × 36 layered segmentation and relative depth · Waiting');
    expect(screen.getByText('Invalid segmentation and depth features.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeDisabled();
});

it('displays the live consumer sample without independently polling while control is pending', async () => {
    const { observation } = trainingFixture(Date.now()), config = cloneConfig();
    config.network.hiddenUnits = 3;
    config.network.cameraProjectionUnits = 8;

    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision(config)).checkpoint();
    checkpoint.model.steps = 10;
    setCheckpointTargetGear(checkpoint, 1);
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    mockInput = { observation: { ...observation, speed: 108 } };
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();

    let release!: () => void;
    (window.virtualController!.apply as jest.Mock).mockImplementationOnce(() => new Promise<void>((resolve) => { release = resolve; }));
    mockInput = { observation: { ...observation, speed: 128, capturedAt: Date.now() + 20, measuredAt: Date.now() + 20 } };
    act(() => { jest.advanceTimersByTime(20); }); await flush();
    expect(release).toBeDefined();
    mockRead.mockClear();
    mockInput = { observation: { ...observation, speed: 208, capturedAt: Date.now() + 20, measuredAt: Date.now() + 20 } };
    act(() => { jest.advanceTimersByTime(750); }); await flush();
    expect(mockRead).not.toHaveBeenCalled();
    expect(getDefinition('Speed')).toHaveTextContent('128.0 km/h');
    expect(getDefinition('Vision and telemetry history')).toHaveTextContent('3 of 3 consecutive previous frames');

    const profiling = screen.getByRole('checkbox', { name: 'Enable profiling' });
    fireEvent.click(profiling);
    expect(profiling).toBeChecked();
    expect(mockRead).not.toHaveBeenCalled();
    expect(getDefinition('Speed')).toHaveTextContent('128.0 km/h');
    fireEvent.click(profiling);
    expect(profiling).not.toBeChecked();
    expect(mockRead).not.toHaveBeenCalled();

    // Configuration changes also wait for the consumer's next sample.
    fireEvent.change(screen.getByLabelText('Driving caution'), { target: { value: '60' } }); await flush();
    expect(mockRead).not.toHaveBeenCalled();
    expect(getDefinition('Speed')).toHaveTextContent('128.0 km/h');
    release(); await flush();

    (window.virtualController!.apply as jest.Mock).mockImplementationOnce(() => new Promise<void>((resolve) => { release = resolve; }));
    mockInput = { error: 'Waiting for a fresh camera observation.' };
    act(() => { jest.advanceTimersByTime(20); }); await flush();
    mockRead.mockClear();
    mockInput = { observation: { ...observation, speed: 208 } };
    act(() => { jest.advanceTimersByTime(750); }); await flush();
    expect(mockRead).not.toHaveBeenCalled();
    expect(within(screen.getByRole('region', { name: 'AI observation inputs' })).getByText('Waiting for a fresh camera observation.')).toBeInTheDocument();
    expect(getDefinition('Speed')).toHaveTextContent('—');
    release(); await flush();

    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    act(() => { jest.advanceTimersByTime(250); }); await flush();
    expect(mockRead).toHaveBeenCalled();
    expect(getDefinition('Speed')).toHaveTextContent('208.0 km/h');
});

it('reports input ages without expiring a paired frame at legacy model limits', async () => {
    const document = emptyTrainingDocument();
    document.configuration.runtime.visionMaxAgeMs = 1000;
    document.configuration.runtime.telemetryMaxAgeMs = 300;
    files.set(MODEL_PATH, JSON.stringify(document));
    let fixture = trainingFixture(Date.now() - 900);
    jest.spyOn(liveTelemetryStore, 'getSnapshot').mockImplementation(() => fixture.live);
    const map = { getCircuitMap: () => fixture.circuitMap };
    mockFindComponentRef.mockImplementation((name) => name === 'visualization:live-trajectory-map' ? { current: map } : null);
    mockRead.mockImplementation((...args) => jest.requireActual('./driving-observation').readDrivingObservation(...args));
    const frame = screenFrame(fixture);
    frame.telemetry = { ...frame.telemetry, receivedAt: frame.capturedAt - 400 };
    const reader = jest.spyOn(LiveDrivingVisionReader.prototype, 'read')
        .mockReturnValue({ ...frame, timing: { ...frame.timing, captureIntervalMs: 67 } });
    await renderTraining();
    const profiling = screen.getByRole('checkbox', { name: 'Enable profiling' });
    expect(profiling).not.toBeChecked();
    expect(screen.queryByText('Live telemetry age')).not.toBeInTheDocument();
    fireEvent.click(profiling);
    expect(getDefinition('Live telemetry age')).toHaveTextContent(/^900 ms$/);
    expect(getDefinition('Image age for AI')).toHaveTextContent(/^900 ms$/);
    expect(getDefinition('Telemetry age at image capture')).toHaveTextContent(/^400 ms$/);
    expect(getDefinition('Screen frame copy')).toHaveTextContent('5 ms');
    expect(getDefinition('Track Vision processing')).toHaveTextContent('5 ms');
    expect(getDefinition('Capture interval')).toHaveTextContent('67 ms');
    expect(getDefinition('Time since frame published')).toHaveTextContent('895 ms');

    act(() => { jest.advanceTimersByTime(250); });
    expect(getDefinition('Image age for AI')).toHaveTextContent(/^1150 ms$/);
    expect(getDefinition('Paired telemetry age now')).toHaveTextContent(/^1550 ms$/);
    expect(getDefinition('Time since frame published')).toHaveTextContent('1145 ms');
    expect(getDefinition('Observation validation / assembly')).not.toHaveTextContent('Inputs invalid');
    expect(screen.getByText('Current frame ready')).toBeInTheDocument();

    fixture = trainingFixture(Date.now());
    reader.mockReturnValue(screenFrame(fixture));
    act(() => { jest.advanceTimersByTime(250); });
    expect(getDefinition('Image age for AI')).toHaveTextContent(/^250 ms$/);
    reader.mockReturnValue(null);
    act(() => { jest.advanceTimersByTime(250); });
    expect(getDefinition('Image age for AI')).toHaveTextContent('Unavailable');
    expect(getDefinition('Time since frame published')).toHaveTextContent('Unavailable');
    expect(getDefinition('Observation validation / assembly')).toHaveTextContent('Inputs invalid');
});

it('shows completed driving model timings without running timers and retains the last cycle when inputs become invalid or driving stops', async () => {
    const { observation } = trainingFixture(Date.now());
    const config = cloneConfig();
    config.network.hiddenUnits = 3;

    config.network.cameraProjectionUnits = 8;
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision(config)).checkpoint();
    checkpoint.model.steps = 10;
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    mockInput = { observation };
    let finish!: () => void;
    const decide = DrivingPolicy.prototype.decideAsync;
    jest.spyOn(DrivingPolicy.prototype, 'decideAsync').mockImplementation(function (this: DrivingPolicy, input, explore, gears) {
        const decision = decide.call(this, input, explore, gears);
        return new Promise((resolve) => { finish = () => resolve(decision); });
    });
    await renderTraining();
    const profiling = screen.getByRole('checkbox', { name: 'Enable profiling' });
    fireEvent.click(profiling);
    const table = screen.getByRole('table', { name: 'Driving model processing' });
    expect(within(table).getByRole('row', { name: 'Driving policy inference Unavailable' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    act(() => { jest.advanceTimersByTime(250); }); await flush();
    expect(within(table).getByRole('row', { name: 'Driving policy inference Running' })).toBeInTheDocument();
    expect(within(table).getByRole('row', { name: 'Total driving model cycle Running' })).toBeInTheDocument();
    finish(); await flush();
    mockInput = { error: 'Waiting for a fresh image.' };
    act(() => { jest.advanceTimersByTime(250); }); await flush();
    expect(within(table).getByRole('row', { name: 'Driving policy inference 250 ms' })).toBeInTheDocument();
    expect(within(table).queryByRole('row', { name: /Training (CPU|GPU)/ })).not.toBeInTheDocument();
    expect(getDefinition('History length')).toHaveTextContent('3');
    expect(within(table).getByRole('row', { name: 'Total driving model cycle 250 ms · Complete' })).toBeInTheDocument();
    expect(screen.getByText(/Latest model cycle · Evaluation · AI control/)).toHaveTextContent('Finished 250 ms ago.');
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    act(() => { jest.advanceTimersByTime(250); }); await flush();
    expect(within(table).getByRole('row', { name: 'Total driving model cycle 250 ms · Complete' })).toBeInTheDocument();
    expect(screen.getByText(/Latest model cycle · Evaluation · AI control/)).toHaveTextContent('Finished 500 ms ago.');

    fireEvent.click(profiling);
    expect(table).not.toBeInTheDocument();
    fireEvent.click(profiling);
    expect(screen.getByRole('row', { name: 'Driving policy inference Unavailable' })).toBeInTheDocument();
});

it('omits the AI driver overview while keeping the recorded-session guidance', async () => {
    await renderTraining();
    const aiDriver = within(screen.getByRole('region', { name: 'AI driver' }));
    const overview = /Start AI training or evaluation|CNN–GRU soft actor–critic|observation history covers|Live training learns|One action plan predicts|When running a trained model|Each model JSON contains|Use the same model across games/;
    expect(aiDriver.queryByText(overview)).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Recorded session' }));
    await flush();
    const training = within(screen.getByRole('region', { name: 'Training' }));
    expect(screen.queryByRole('checkbox', { name: 'Enable profiling' })).not.toBeInTheDocument();
    expect(training.queryByText(overview)).not.toBeInTheDocument();
    expect(training.getByText(/Training uses the observed steps in each clip.*one full 51-step plan/)).toBeInTheDocument();
    const method = training.getByLabelText('Recorded training method');
    for (const value of ['qr-sac', 'iql']) {
        fireEvent.change(method, { target: { value } });
        expect(training.getByText('Expected return = critic estimate − calculated costs')).toBeInTheDocument();
        expect(training.getByText(/The critics learn/)).toHaveTextContent('once across the proposed 51-step plan');
        expect(training.getByText(/Steering while braking/)).toHaveTextContent('|steering| × |pedal| × (caution / 100)');
        expect(training.getByText(/When steering reverses/)).toHaveTextContent('once by 1 + (reversals per second × 0.1 s)');
        expect(training.getByText(/Two pedal reversals/)).toHaveTextContent('less than 500 ms apart');
        expect(training.getByText(/Requesting reverse in second gear or higher/)).toHaveTextContent(
            'costs 1 point per second. QR-SAC and IQL use the measured gear at the start of each recorded interval.');
    }
    fireEvent.change(method, { target: { value: 'direct-imitation' } });
    expect(training.queryByText(/Expected return =/)).not.toBeInTheDocument();
    expect(screen.getByText(/Imitation learning copies recorded controls without this penalty/)).toBeInTheDocument();
});

it('shows motion inputs with axes and units, and clears them when observations are unavailable', async () => {
    await renderTraining();
    const labels = ['Local velocity', 'G-force', 'Yaw rate'];
    labels.forEach((label) => expect(getDefinition(label)).toHaveTextContent('—'));
    mockInput = { observation: trainingFixture(Date.now()).observation };
    act(() => { jest.advanceTimersByTime(250); });
    expect(getDefinition('Local velocity')).toHaveTextContent('X 1.00 · Y 30.00 · Z 0.00 m/s');
    expect(getDefinition('G-force')).toHaveTextContent('X 0.50 · Y -1.00 · Z 1.00 g');
    expect(screen.queryByText('Reference error')).not.toBeInTheDocument();
    expect(screen.queryByText('World-space velocity')).not.toBeInTheDocument();
    expect(screen.queryByText('Orientation')).not.toBeInTheDocument();
    expect(getDefinition('Yaw rate')).toHaveTextContent('-0.200 rad/s');
    const observation = trainingFixture(Date.now()).observation;
    mockInput = { observation: { ...observation, context: { ...observation.context, game: 'iracing' },
        localVelocity: [1, 0, 30], gForce: [-0.5, 1, 2], yawRate: -0.2 } };
    act(() => { jest.advanceTimersByTime(250); });
    expect(getDefinition('Local velocity')).toHaveTextContent('X 1.00 · Y 0.00 · Z 30.00 m/s');
    expect(getDefinition('G-force')).toHaveTextContent('X -0.50 · Y 1.00 · Z 2.00 g');
    expect(screen.queryByText('Reference error')).not.toBeInTheDocument();
    expect(getDefinition('Yaw rate')).toHaveTextContent('-0.200 rad/s');
    mockInput = { error: 'Waiting for fresh, running live telemetry.' };
    act(() => { jest.advanceTimersByTime(250); });
    labels.forEach((label) => expect(getDefinition(label)).toHaveTextContent('—'));
});

it('installs an ACC preset for the selected device and explains how to activate it', async () => {
    await renderTraining();
    fireEvent.change(screen.getByRole('combobox', { name: 'vJoy device' }), { target: { value: '3' } });
    fireEvent.click(screen.getByRole('button', { name: 'Install ACC preset' })); await flush();
    expect(window.virtualController!.installAccPreset).toHaveBeenCalledWith(3);
    expect(screen.getByText(/Installed “ACLA AI Training - vJoy 3”/)).toHaveTextContent('load this preset');
    expect(window.virtualController!.connect).not.toHaveBeenCalled();
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeDisabled();
    fireEvent.change(screen.getByRole('combobox', { name: 'vJoy device' }), { target: { value: '2' } });
    expect(screen.queryByText(/Installed “/)).not.toBeInTheDocument();
});

it('locks the device choice during installation and reports failures without claiming success', async () => {
    let rejectInstall!: (reason: Error) => void;
    (window.virtualController!.installAccPreset as jest.Mock).mockImplementation(() => new Promise((_, reject) => { rejectInstall = reject; }));
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Install ACC preset' }));
    expect(screen.getByRole('button', { name: 'Installing ACC preset…' })).toBeDisabled();
    expect(screen.getByRole('combobox', { name: 'vJoy device' })).toBeDisabled();
    await act(async () => { rejectInstall(new Error('ACC controls were not found.')); });
    expect(screen.getByRole('alert')).toHaveTextContent('ACC controls were not found');
    expect(screen.queryByText(/Installed “/)).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Install ACC preset' })).toBeEnabled();
});

it('enables evaluation when a model, controller and live inputs are ready', async () => {
    const openLive = jest.fn();
    await renderTraining(openLive);
    expect(getDefinition('Centerline')).toHaveTextContent('Waiting');
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeDisabled();
    expect(screen.getByLabelText('AI start status')).toHaveTextContent('Connect the virtual wheel.');
    fireEvent.click(screen.getByRole('button', { name: 'Open Live Session' }));
    expect(openLive).toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeDisabled();
    expect(screen.getByLabelText('AI start status')).toHaveTextContent('Waiting for live telemetry.');
    mockInput = { observation: trainingFixture(Date.now()).observation };
    act(() => { jest.advanceTimersByTime(250); });
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeEnabled();
    expect(screen.getByLabelText('AI start status')).toHaveTextContent('Ready to run the loaded model.');
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Install ACC preset' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Hold to test shift up' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Test shift down in 5 seconds' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Stop' })).toBeEnabled();
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith({ throttle: 0, brake: 0, steering: 0 });
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
});

it('keeps the session active through invalid inputs and resumes automatically', async () => {
    // Keep shift pulses out of this input-recovery test's short observation intervals.
    jest.spyOn(Math, 'random').mockReturnValue(0.1);
    const observation = trainingFixture(Date.now()).observation;
    // UI recovery uses the GPU stub; keep repeated checkpoint serialization small.
    const config = cloneConfig();

    config.network.cameraProjectionUnits = 8;
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision(config)).checkpoint();
    checkpoint.model.steps = 10;
    setCheckpointTargetGear(checkpoint, 1);
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    mockInput = { observation };
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    act(() => { jest.advanceTimersByTime(250); }); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    for (const error of ['Waiting for fresh, running live telemetry.', 'Invalid camera pixels.']) {
        mockInput = { error };
        act(() => { jest.advanceTimersByTime(250); }); await flush();
        expect(screen.getByText(`AI control • waiting for valid inputs; retrying: ${error}`)).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Stop' })).toBeEnabled();
        expect(screen.getByRole('button', { name: 'Run trained model' })).toBeDisabled();
        expect(screen.getByRole('button', { name: 'New model' })).toBeDisabled();
        expect(screen.getByLabelText('Current control owner')).toHaveTextContent('AI');
        expect(window.virtualController!.apply).toHaveBeenLastCalledWith({ throttle: 0, brake: 0, steering: 0 });
    }
    const recover = async () => {
        act(() => {
            jest.advanceTimersByTime(100);
            mockInput = { observation: { ...observation, capturedAt: Date.now(), measuredAt: Date.now() } };
        });
        await flush();
    };
    await recover();
    expect(screen.getByText('AI control • fixed policy')).toBeInTheDocument();
    expect(within(screen.getByRole('region', { name: 'AI driver' })).getByText('10', { selector: 'strong' })).toBeInTheDocument();
    expect(window.virtualController!.apply).not.toHaveBeenLastCalledWith({ throttle: 0, brake: 0, steering: 0 });
    await recover();
    expect(within(screen.getByRole('region', { name: 'AI driver' })).getByText('10', { selector: 'strong' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('No driver');
    const saved = JSON.parse(files.get(MODEL_PATH)!);
    expect(saved).toEqual(checkpoint);
});

it('removes retired saves and leaves a new model empty until recorded training', async () => {
    files.set(MODEL_PATH, JSON.stringify(emptyTrainingDocument()));
    const { observation } = trainingFixture(Date.now());
    const keys = ['acla.self-driving.policy.v1', 'acla.self-driving.policy.v13', 'acla.self-driving.policy.v987'];
    keys.forEach((key) => localStorage.setItem(key, '{"version":13}'));
    localStorage.setItem('unrelated', 'keep');
    mockInput = { observation };
    await renderTraining();
    keys.forEach((key) => expect(localStorage.getItem(key)).toBeNull());
    expect(screen.queryByRole('button', { name: 'Export previous model' })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeDisabled();
    expect(screen.getByLabelText('AI start status')).toHaveTextContent('temporary, untrained model');
    expect(screen.getByRole('button', { name: 'Run with random exploration' })).toBeEnabled();
    expect(screen.getByText(/uniformly across the full range/)).toHaveTextContent(/full brake to full throttle/);
    const document = JSON.parse(files.get(MODEL_PATH)!);
    expect(document.format).toBe('kestrel-self-driving-model');
    expect(document).not.toHaveProperty('version');
    expect(document.model).toBeNull();
    expect(localStorage.getItem('unrelated')).toBe('keep');
});

it.each([
    { gear: 1, measuredGear: 3, label: 'Forward (1)', shift: null },
    { gear: 1, measuredGear: 0, label: 'Forward (1)', shift: 'up' },
    { gear: -1, measuredGear: 0, label: 'Reverse (-1)', shift: 'down' },
    { gear: -1, measuredGear: 3, label: 'Reverse (-1)', shift: 'down' },
])('shows direction $gear from measured gear $measuredGear and pulses only to change direction', async ({ gear, measuredGear, label: targetLabel, shift }) => {
    const fixture = trainingFixture(Date.now());
    const observation = { ...fixture.observation, gear: measuredGear };
    const config = cloneConfig();
    config.network.hiddenUnits = 3;

    config.network.cameraProjectionUnits = 8;
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision(config)).checkpoint();
    checkpoint.model.steps = 10;
    setCheckpointTargetGear(checkpoint, gear);
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    mockInput = { observation };
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    act(() => { jest.advanceTimersByTime(250); });
    expect(screen.getByText('Measured gear / RPM').nextElementSibling).toHaveTextContent(`${measuredGear || 'N'} / 6000`);
    expect(screen.getByText(/Enable automatic gears/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    const planRows = within(screen.getByRole('table', { name: 'Planned driving actions' })).getAllByRole('row').slice(1);
    expect(planRows.map((row) => within(row).getAllByRole('cell')[2].textContent))
        .toEqual(config.actions.planTimesSeconds.map(() => targetLabel));
    const reverseCost = Number(getDefinition('Reverse request in second gear or higher').textContent);
    if (gear === -1 && measuredGear > 1) expect(reverseCost).toBeGreaterThan(0);
    else expect(reverseCost).toBe(0);
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith(expect.objectContaining({ shiftUp: shift === 'up', shiftDown: shift === 'down' }));
    if (shift) expect(screen.getByLabelText(`Shift ${shift} output`)).toHaveTextContent('Pressed');
    // Let each 20 ms control tick settle throughout the 100 ms paddle pulse.
    for (let elapsed = 0; elapsed < 100; elapsed += 20) {
        act(() => { jest.advanceTimersByTime(20); }); await flush();
    }
    expect(screen.getByLabelText('Shift up output')).toHaveTextContent('Released');
    expect(screen.getByLabelText('Shift down output')).toHaveTextContent('Released');
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith(expect.objectContaining({ shiftUp: false, shiftDown: false }));
    fireEvent.keyDown(window, { key: 'Escape' }); await flush();
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith({ throttle: 0, brake: 0, steering: 0 });
    expect(JSON.parse(files.get(MODEL_PATH)!)).toEqual(checkpoint);
});

it('arms takeover on detection and gives vJoy ownership to steering, throttle or brake on the next read', async () => {
    const device = { id: 'wheel', name: 'Test wheel', axes: { axis0: 0.5, axis1: 0.8, axis2: 0 }, buttons: [false, false],
        buttonPressEpoch: 'wheel-session', buttonPressCounts: [0, 0] };
    window.virtualController!.readPhysicalControls = jest.fn().mockResolvedValue([device]);
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    const enableTakeover = screen.getByRole('button', { name: 'Enable take over' });
    expect(enableTakeover).toBeDisabled();
    expect(screen.queryByRole('button', { name: 'Enable controller takeover' })).not.toBeInTheDocument();
    for (const [label, axis] of [['Steering', 'axis0'], ['Throttle', 'axis1'], ['Brake', 'axis2']]) {
        fireEvent.change(screen.getByRole('combobox', { name: label }), { target: { value: JSON.stringify(['wheel', axis]) } });
    }
    expect(screen.getByLabelText('Manual throttle preview')).toHaveTextContent('0.800');
    fireEvent.click(screen.getByRole('checkbox', { name: 'Invert throttle' }));
    expect(screen.getByLabelText('Manual throttle preview')).toHaveTextContent('0.200');
    expect(JSON.parse(localStorage.getItem('acla.self-driving.manual-mapping.v1')!).throttle.inverted).toBe(true);
    fireEvent.change(screen.getByRole('combobox', { name: 'Return to AI button' }), { target: { value: JSON.stringify(['wheel', 0]) } });
    fireEvent.change(screen.getByRole('combobox', { name: 'Shift up button' }), { target: { value: JSON.stringify(['wheel', 1]) } });
    expect(enableTakeover).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('No driver');
    device.axes.axis1 = 1;
    mockInput = { observation: trainingFixture(Date.now()).observation };
    act(() => { jest.advanceTimersByTime(250); }); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    expect(screen.getByRole('combobox', { name: 'Steering' })).toBeDisabled();
    expect(screen.queryByRole('button', { name: 'Take over' })).not.toBeInTheDocument();

    const tick = async () => { act(() => { jest.advanceTimersByTime(20); }); await flush(); };
    const owner = screen.getByLabelText('Current control owner');
    device.buttonPressCounts[0]++;
    device.buttons[1] = true;
    await tick();
    expect(owner).toHaveTextContent('AI');
    device.buttons[1] = false;

    fireEvent.click(enableTakeover);
    expect(enableTakeover).toHaveAttribute('aria-pressed', 'false');
    device.axes.axis0 = 0.75;
    await tick();
    expect(owner).toHaveTextContent('AI');
    device.axes.axis0 = 0.5;
    fireEvent.click(enableTakeover);
    expect(enableTakeover).toHaveAttribute('aria-pressed', 'true');
    await tick();
    expect(owner).toHaveTextContent('AI');

    device.axes.axis0 = 0.75;
    await tick();
    expect(owner).toHaveTextContent('Human');
    expect(screen.getByText('Planning while you drive')).toBeInTheDocument();
    expect(within(screen.getByRole('table', { name: 'Planned driving actions' })).getAllByRole('rowheader')).toHaveLength(51);
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith(expect.objectContaining({ steering: 0.5, throttle: 0, brake: 0 }));

    // The mapped button can hand back to AI from the simulator, even between reads.
    device.buttonPressCounts[0]++;
    await tick();
    expect(owner).toHaveTextContent('AI');
    await tick();
    expect(owner).toHaveTextContent('AI');

    // Steering can remain held after the return without blocking a new pedal input.
    device.axes.axis1 = 0.8;
    await tick();
    expect(owner).toHaveTextContent('Human');
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith(expect.objectContaining({ steering: 0.5, throttle: expect.closeTo(0.2), brake: 0 }));

    fireEvent.click(screen.getByRole('button', { name: 'Return to AI' })); await flush();
    await tick();
    expect(owner).toHaveTextContent('AI');
    device.axes.axis2 = 0.65;
    await tick();
    expect(owner).toHaveTextContent('Human');
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith(expect.objectContaining({ brake: 0.65 }));

    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    expect(owner).toHaveTextContent('No driver');
    expect(screen.getByRole('button', { name: 'Start human driving' })).toBeEnabled();
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith({ throttle: 0, brake: 0, steering: 0 });
});

it('arms a mapped controller detected during AI driving and releases vJoy if it disconnects under human control', async () => {
    const device = { id: 'wheel', name: 'Test wheel', axes: { axis0: 0.5, axis1: 0, axis2: 0 }, buttons: [] };
    const readControls = jest.fn().mockResolvedValue([]);
    window.virtualController!.readPhysicalControls = readControls;
    localStorage.setItem('acla.self-driving.manual-mapping.v1', JSON.stringify({
        steering: { deviceId: 'wheel', axis: 'axis0', inverted: false },
        throttle: { deviceId: 'wheel', axis: 'axis1', inverted: false },
        brake: { deviceId: 'wheel', axis: 'axis2', inverted: false },
    }));
    mockInput = { observation: trainingFixture(Date.now()).observation };
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    let finishDetection!: (devices: typeof device[]) => void;
    readControls.mockImplementationOnce(() => new Promise((resolve) => { finishDetection = resolve; }));
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    const owner = screen.getByLabelText('Current control owner');
    const enableTakeover = screen.getByRole('button', { name: 'Enable take over' });
    const tick = async () => { act(() => { jest.advanceTimersByTime(20); }); await flush(); };
    expect(owner).toHaveTextContent('AI');
    expect(enableTakeover).toHaveAttribute('aria-pressed', 'false');

    // A slow controller discovery must not hold up AI output while takeover is unarmed.
    const writesBeforeDetection = (window.virtualController!.apply as jest.Mock).mock.calls.length;
    await tick();
    expect((window.virtualController!.apply as jest.Mock).mock.calls.length).toBeGreaterThan(writesBeforeDetection);
    readControls.mockResolvedValue([device]);
    finishDetection([device]); await flush();
    expect(enableTakeover).toHaveAttribute('aria-pressed', 'true');
    expect(owner).toHaveTextContent('AI');

    readControls.mockResolvedValue([]);
    await tick();
    expect(enableTakeover).toHaveAttribute('aria-pressed', 'false');
    expect(owner).toHaveTextContent('AI');
    readControls.mockResolvedValue([device]);
    await tick();
    expect(enableTakeover).toHaveAttribute('aria-pressed', 'true');

    device.axes.axis2 = 0.8;
    await tick();
    expect(owner).toHaveTextContent('Human');
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith(expect.objectContaining({ brake: 0.8 }));

    readControls.mockResolvedValue([]);
    await tick();
    expect(owner).toHaveTextContent('No driver');
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith({ throttle: 0, brake: 0, steering: 0 });
});

it.each([
    ['Run trained model', 'Evaluation · learning off'],
    ['Run with random exploration', 'Random exploration · learning off'],
])('starts human driving without AI inputs and keeps planning under human control with %s', async (run, mode) => {
    const device = { id: 'wheel', name: 'Test wheel', axes: { axis0: 0.5, axis1: 0.6, axis2: 0.1 }, buttons: [] };
    window.virtualController!.readPhysicalControls = jest.fn().mockResolvedValue([device]);
    localStorage.setItem('acla.self-driving.manual-mapping.v1', JSON.stringify({
        steering: { deviceId: 'wheel', axis: 'axis0', inverted: false },
        throttle: { deviceId: 'wheel', axis: 'axis1', inverted: false },
        brake: { deviceId: 'wheel', axis: 'axis2', inverted: false },
    }));
    await renderTraining();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('No driver');
    expect(screen.getByRole('heading', { name: 'Human takeover' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    const enableTakeover = screen.getByRole('button', { name: 'Enable take over' });
    expect(enableTakeover).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeDisabled();
    fireEvent.click(enableTakeover); // Disarming automatic takeover doesn't prevent standalone human driving.
    fireEvent.click(screen.getByRole('button', { name: 'Start human driving' })); await flush();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('Human');
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith(expect.objectContaining({ throttle: 0.6, brake: 0.1, steering: 0 }));
    expect(screen.getByRole('button', { name: 'Return to AI' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Hold to test throttle' })).toBeDisabled();
    expect(localStorage.getItem('acla.self-driving.model')).toBeNull();
    const observation = trainingFixture(Date.now()).observation;
    mockInput = { observation };
    act(() => { jest.advanceTimersByTime(250); }); await flush();
    fireEvent.click(screen.getByRole('checkbox', { name: 'Enable profiling' }));
    fireEvent.click(screen.getByRole('button', { name: run })); await flush();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('Human');
    expect(screen.getByText('Human control • learning off')).toBeInTheDocument();
    expect(screen.getByText(mode)).toBeInTheDocument();
    const plan = within(screen.getByRole('table', { name: 'Planned driving actions' }));
    expect(plan.getAllByRole('rowheader')).toHaveLength(51);
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith(expect.objectContaining({ throttle: 0.6, brake: 0.1, steering: 0 }));
    expect(screen.getByRole('button', { name: 'Return to AI' })).toBeEnabled();
    device.axes.axis1 = 0.8;
    mockInput = { error: 'Capture disconnected.' };
    act(() => { jest.advanceTimersByTime(20); }); await flush();
    act(() => { jest.advanceTimersByTime(230); }); await flush();
    expect(screen.getByRole('button', { name: 'Return to AI' })).toBeDisabled();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('Human');
    expect(screen.getByText('Human control • learning off • Capture disconnected.')).toBeInTheDocument();
    expect(plan.getByText('Waiting for a plan from live inputs.')).toBeInTheDocument();
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith(expect.objectContaining({ throttle: 0.8, brake: 0.1, steering: 0 }));
    const recoveredAt = Date.now() + 100;
    mockInput = { observation: { ...observation, capturedAt: recoveredAt, measuredAt: recoveredAt } };
    act(() => { jest.advanceTimersByTime(100); }); await flush();
    act(() => { jest.advanceTimersByTime(150); }); await flush();
    expect(plan.getAllByRole('rowheader')).toHaveLength(51);
    expect(screen.getByText(/Latest model cycle/)).toHaveTextContent(`${mode.split(' · ')[0]} · Human control`);
    expect(screen.getByRole('row', { name: 'AI control output Not run' })).toBeInTheDocument();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('Human');
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith(expect.objectContaining({ throttle: 0.8, brake: 0.1, steering: 0 }));
    fireEvent.click(screen.getByRole('button', { name: 'Return to AI' })); await flush();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('AI');
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('No driver');
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith({ throttle: 0, brake: 0, steering: 0 });
});

it('locks human driving during a calibration test and returns to no driver on cancellation', async () => {
    const device = { id: 'wheel', name: 'Test wheel', axes: { axis0: 0.5, axis1: 0, axis2: 0 }, buttons: [] };
    window.virtualController!.readPhysicalControls = jest.fn().mockResolvedValue([device]);
    localStorage.setItem('acla.self-driving.manual-mapping.v1', JSON.stringify({
        steering: { deviceId: 'wheel', axis: 'axis0', inverted: false },
        throttle: { deviceId: 'wheel', axis: 'axis1', inverted: false },
        brake: { deviceId: 'wheel', axis: 'axis2', inverted: false },
    }));
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    expect(screen.getByRole('button', { name: 'Enable take over' })).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByRole('button', { name: 'Start human driving' })).toBeEnabled();
    fireEvent.click(screen.getByRole('button', { name: 'Test throttle in 5 seconds' })); await flush();
    expect(screen.getByRole('button', { name: 'Start human driving' })).toBeDisabled();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('Calibration test');
    fireEvent.keyDown(window, { key: 'Escape' }); await flush();
    expect(screen.getByRole('button', { name: 'Start human driving' })).toBeEnabled();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('No driver');
});

it('shows driver setup errors without claiming the controller is connected', async () => {
    (window.virtualController!.connect as jest.Mock).mockRejectedValue(new Error('Install vJoy and enable X, Y and Z axes.'));
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    expect(screen.getByRole('alert')).toHaveTextContent('Install vJoy');
    expect(screen.getByRole('button', { name: 'Disconnect' })).toBeDisabled();
});

it('offers only wheel output and reconnects to the selected vJoy device', async () => {
    await renderTraining();
    expect(screen.getByRole('heading', { name: 'Steering wheel (vJoy)' })).toBeInTheDocument();
    expect(screen.queryByRole('combobox', { name: 'Controller output' })).not.toBeInTheDocument();
    expect(screen.queryByRole('option', { name: /Xbox|XInput|gamepad/i })).not.toBeInTheDocument();
    expect(screen.getByRole('combobox', { name: 'vJoy device' })).toHaveValue('1');
    fireEvent.change(screen.getByRole('combobox', { name: 'vJoy device' }), { target: { value: '3' } });
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    expect(window.virtualController!.connect).toHaveBeenLastCalledWith({ deviceId: 3 });
    expect(screen.getByRole('combobox', { name: 'vJoy device' })).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Disconnect' })); await flush();
    expect(screen.getByRole('combobox', { name: 'vJoy device' })).toBeEnabled();
    fireEvent.change(screen.getByRole('combobox', { name: 'vJoy device' }), { target: { value: '4' } });
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    expect(window.virtualController!.connect).toHaveBeenLastCalledWith({ deviceId: 4 });
});

it('keeps the working vJoy device when reopening training with the same AC bindings', async () => {
    const view = await renderTraining();
    fireEvent.change(screen.getByRole('combobox', { name: 'vJoy device' }), { target: { value: '2' } });
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Disconnect' })); await flush();
    fireEvent.change(screen.getByRole('combobox', { name: 'vJoy device' }), { target: { value: '3' } });
    (window.virtualController!.connect as jest.Mock).mockRejectedValueOnce(new Error('Device unavailable'));
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    view.unmount();

    await renderTraining();
    expect(screen.getByRole('combobox', { name: 'vJoy device' })).toHaveValue('2');
    expect(window.virtualController!.connect).toHaveBeenCalledTimes(2);
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    expect(window.virtualController!.connect).toHaveBeenLastCalledWith({ deviceId: 2 });
});

it('keeps a timed binding test alive in the simulator and releases automatically', async () => {
    const api = window.virtualController!;
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Test throttle in 5 seconds' })); await flush();
    expect(screen.getByRole('button', { name: 'Install ACC preset' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Stop' })).toBeEnabled();
    expect(screen.getByRole('button', { name: 'Hold to test steering' })).toBeDisabled();
    expect(api.apply).toHaveBeenLastCalledWith({ throttle: 0, brake: 0, steering: 0 });
    fireEvent.blur(window); await flush();
    act(() => { jest.advanceTimersByTime(4900); }); await flush();
    expect(api.apply).toHaveBeenLastCalledWith({ throttle: 0, brake: 0, steering: 0 });
    act(() => { jest.advanceTimersByTime(100); }); await flush();
    expect(api.apply).toHaveBeenLastCalledWith({ throttle: 1, brake: 0, steering: 0 });
    act(() => { jest.advanceTimersByTime(10000); }); await flush();
    expect(api.apply).toHaveBeenLastCalledWith({ throttle: 0, brake: 0, steering: 0 });
    expect(screen.getByRole('button', { name: 'Stop' })).toBeDisabled();
    const count = (api.apply as jest.Mock).mock.calls.length;
    act(() => { jest.advanceTimersByTime(1000); }); await flush();
    expect(api.apply).toHaveBeenCalledTimes(count);
});

it.each(['Stop', 'Escape', 'Disconnect'])('cancels a pending timed test with %s', async (stop) => {
    const api = window.virtualController!;
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Test brake in 5 seconds' })); await flush();
    if (stop === 'Escape') fireEvent.keyDown(window, { key: 'Escape' });
    else fireEvent.click(screen.getByRole('button', { name: stop }));
    await flush();
    act(() => { jest.advanceTimersByTime(16000); }); await flush();
    expect((api.apply as jest.Mock).mock.calls.every(([action]) => action.brake === 0)).toBe(true);
});

it.each([-1, -0.2, 0, 0.2, 1])('supports steering calibration position %s', async (position) => {
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.change(screen.getByRole('combobox', { name: 'Timed steering position' }), { target: { value: String(position) } });
    fireEvent.click(screen.getByRole('button', { name: 'Test steering in 5 seconds' })); await flush();
    act(() => { jest.advanceTimersByTime(4900); }); await flush();
    act(() => { jest.advanceTimersByTime(100); }); await flush();
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith({ throttle: 0, brake: 0, steering: position });
});

it('cancels a timed test on unmount before any non-neutral input is sent', async () => {
    const api = window.virtualController!;
    const { unmount } = await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Test throttle in 5 seconds' })); await flush();
    unmount();
    act(() => { jest.advanceTimersByTime(16000); }); await flush();
    expect((api.apply as jest.Mock).mock.calls.every(([action]) => action.throttle === 0)).toBe(true);
    expect(api.disconnect).toHaveBeenCalled();
});

it('stops timed tests and reports a rejected device write', async () => {
    const api = window.virtualController!;
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    (api.apply as jest.Mock).mockRejectedValueOnce(new Error('vJoy device disconnected.'));
    fireEvent.click(screen.getByRole('button', { name: 'Test brake in 5 seconds' })); await flush();
    expect(screen.getByRole('alert')).toHaveTextContent('vJoy device disconnected');
    expect(screen.getByRole('button', { name: 'Test brake in 5 seconds' })).toBeDisabled();
    const count = (api.apply as jest.Mock).mock.calls.length;
    act(() => { jest.advanceTimersByTime(16000); }); await flush();
    expect(api.apply).toHaveBeenCalledTimes(count);
});

it('releases a held test axis on Escape and disconnects on unmount', async () => {
    const api = window.virtualController!;
    const { unmount } = await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.keyDown(screen.getByRole('button', { name: 'Hold to test throttle' }), { key: ' ' }); await flush();
    expect(api.apply).toHaveBeenLastCalledWith({ throttle: 0.25, brake: 0, steering: 0 });
    fireEvent.keyDown(window, { key: 'Escape' }); await flush();
    expect(api.apply).toHaveBeenLastCalledWith({ throttle: 0, brake: 0, steering: 0 });
    const count = (api.apply as jest.Mock).mock.calls.length;
    act(() => { jest.advanceTimersByTime(500); }); await flush();
    expect(api.apply).toHaveBeenCalledTimes(count);
    fireEvent.keyDown(screen.getByRole('button', { name: 'Hold to test steering' }), { key: ' ' }); await flush();
    fireEvent.blur(window); await flush();
    expect(api.apply).toHaveBeenLastCalledWith({ throttle: 0, brake: 0, steering: 0 });
    unmount();
    expect(api.disconnect).toHaveBeenCalled();
});

it.each([
    ['shiftUp', 'shift up', 'Shift up output'], ['shiftDown', 'shift down', 'Shift down output'],
])('presses and releases %s from pointer and keyboard controls', async (key, label, outputLabel) => {
    const api = window.virtualController!;
    await renderTraining();
    const button = screen.getByRole('button', { name: `Hold to test ${label}` });
    expect(button).toBeDisabled();
    expect(screen.getByRole('button', { name: `Test ${label} in 5 seconds` })).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    button.setPointerCapture = jest.fn();
    const neutral = { throttle: 0, brake: 0, steering: 0 };
    fireEvent.pointerDown(button, { pointerId: 1 }); await flush();
    expect(api.apply).toHaveBeenLastCalledWith({ ...neutral, [key]: true });
    expect(button).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByLabelText(outputLabel)).toHaveTextContent('Pressed');
    fireEvent.pointerUp(button); await flush();
    expect(api.apply).toHaveBeenLastCalledWith(neutral);
    expect(button).toHaveAttribute('aria-pressed', 'false');
    expect(screen.getByLabelText(outputLabel)).toHaveTextContent('Released');
    fireEvent.keyDown(button, { key: 'Enter' }); await flush();
    expect(api.apply).toHaveBeenLastCalledWith({ ...neutral, [key]: true });
    fireEvent.keyUp(button, { key: 'Enter' }); await flush();
    expect(api.apply).toHaveBeenLastCalledWith(neutral);
});

it.each([['shiftUp', 'shift up'], ['shiftDown', 'shift down']])('pulses %s once after the countdown while the simulator has focus', async (key, label) => {
    const api = window.virtualController!;
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: `Test ${label} in 5 seconds` })); await flush();
    const neutral = { throttle: 0, brake: 0, steering: 0 };
    fireEvent.blur(window); await flush();
    expect(screen.getByRole('button', { name: 'Hold to test shift up' })).toBeDisabled();
    act(() => { jest.advanceTimersByTime(4900); }); await flush();
    expect(api.apply).toHaveBeenLastCalledWith(neutral);
    act(() => { jest.advanceTimersByTime(100); }); await flush();
    expect(api.apply).toHaveBeenLastCalledWith({ ...neutral, [key]: true });
    act(() => { jest.advanceTimersByTime(300); }); await flush();
    expect(api.apply).toHaveBeenLastCalledWith(neutral);
    expect(screen.getByRole('button', { name: 'Stop' })).toBeDisabled();
    const count = (api.apply as jest.Mock).mock.calls.length;
    act(() => { jest.advanceTimersByTime(10000); }); await flush();
    expect(api.apply).toHaveBeenCalledTimes(count);
});

it.each(['Stop', 'Escape', 'Disconnect', 'blur', 'pointerCancel', 'lostPointerCapture', 'unmount'])('releases a held shift button on %s', async (stop) => {
    const api = window.virtualController!;
    const { unmount } = await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    const button = screen.getByRole('button', { name: 'Hold to test shift down' });
    fireEvent.keyDown(button, { key: ' ' }); await flush();
    expect(api.apply).toHaveBeenLastCalledWith({ throttle: 0, brake: 0, steering: 0, shiftDown: true });
    if (stop === 'unmount') unmount();
    else if (stop === 'Escape') fireEvent.keyDown(window, { key: 'Escape' });
    else if (stop === 'blur') fireEvent.blur(window);
    else if (stop === 'pointerCancel') fireEvent.pointerCancel(button);
    else if (stop === 'lostPointerCapture') fireEvent.lostPointerCapture(button);
    else fireEvent.click(screen.getByRole('button', { name: stop }));
    await flush();
    expect(api.apply).toHaveBeenLastCalledWith({ throttle: 0, brake: 0, steering: 0 });
    const count = (api.apply as jest.Mock).mock.calls.length;
    act(() => { jest.advanceTimersByTime(1000); }); await flush();
    expect(api.apply).toHaveBeenCalledTimes(count);
});

it('saves exploration settings with an empty model and discards temporary weights after driving', async () => {
    const config = cloneConfig();
    config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;
    files.set(MODEL_PATH, JSON.stringify(emptyTrainingDocument(config)));
    const { observation } = trainingFixture(Date.now());
    mockInput = { observation };
    const start = jest.spyOn(DrivingTrainingLoop.prototype, 'start');
    const view = await renderTraining();
    const openSettings = () => {
        fireEvent.click(screen.getByText('Random exploration settings'));
        return within(screen.getByRole('group', { name: 'Random exploration' }));
    };
    const settings = openSettings();
    const setValue = (name: string, value: string) => {
        const input = settings.getByLabelText(name);
        fireEvent.change(input, { target: { value } });
        fireEvent.blur(input);
    };
    setValue('Throttle/brake exploration', '0.15');
    setValue('Steering exploration', '0.35');
    setValue('Direction exploration', '0.6');
    expect(settings.queryByLabelText(/^(Steering|Throttle\/brake) exploration duration/)).not.toBeInTheDocument();
    setValue('Direction exploration duration (s)', '2');
    expect(settings.queryByLabelText(/new plan interval/i)).not.toBeInTheDocument();
    setValue('Throttle exploration speed limit', '120');
    expect(settings.getByLabelText('Reverse duration (s)')).toBeDisabled();
    fireEvent.click(settings.getByRole('button', { name: 'Reverse exploration' }));
    setValue('Reverse duration (s)', '2.4');
    setValue('Reverse steering exploration', '0.45');
    await flush();
    const saved = files.get(MODEL_PATH)!;
    expect(JSON.parse(saved)).toMatchObject({ model: null, configuration: { learning: {
        pedalExplorationSigma: 0.15, steeringExplorationSigma: 0.35, shiftTemperature: 0.6,
        gearExplorationUpdateHz: 0.5,
        throttleExplorationSpeedLimitKmh: 120, reverseExplorationEnabled: true,
        reverseExplorationDurationSeconds: 2.4, reverseSteeringExploration: 0.45,
    } } });
    view.unmount();
    await renderTraining();
    const restored = openSettings();
    expect(JSON.parse(saved).configuration.learning).not.toHaveProperty('explorationPlanIntervalSeconds');
    expect(restored.getByLabelText('Direction exploration duration (s)')).toHaveValue(2);
    expect(restored.getByLabelText('Reverse duration (s)')).toBeEnabled();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Run with random exploration' })); await flush();
    expect(screen.getByText('Random exploration · learning off')).toBeInTheDocument();
    expect(restored.getByLabelText('Steering exploration')).toBeDisabled();
    const [temporary, mode] = start.mock.calls[0];
    expect(mode).toBe('random');
    expect(temporary.configuration.learning.steeringExplorationSigma).toBe(0.35);
    fireEvent.change(screen.getByLabelText('Driving caution'), { target: { value: '100' } }); await flush();
    expect(temporary.configuration.aggression).toBe(100);
    fireEvent.click(screen.getByRole('button', { name: 'Reset to 50%' })); await flush();
    const dispose = jest.spyOn(temporary, 'dispose');
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    expect(dispose).toHaveBeenCalledTimes(1);
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeDisabled();
    expect(files.get(MODEL_PATH)).toBe(saved);
    fireEvent.click(restored.getByRole('button', { name: 'Reset exploration' })); await flush();
    expect(JSON.parse(files.get(MODEL_PATH)!)).toMatchObject({ model: null, configuration: { learning: config.learning } });
});

it('keeps the random exploration plan on screen for four seconds before switching to the newest prediction', async () => {
    const { observation } = trainingFixture(Date.now());
    mockInput = { observation };
    const infer = DrivingPolicy.prototype.decideAsync;
    let generated = 0;
    jest.spyOn(DrivingPolicy.prototype, 'decideAsync').mockImplementation(async function (this: DrivingPolicy, ...args) {
        const decision = await infer.apply(this, args);
        const steering = ++generated / 10;
        decision.plan.forEach(({ action }) => { action.steering = steering; });
        return decision;
    });
    await renderTraining();
    expect(screen.getByText(/around the trained model’s predictions/)).toHaveTextContent(/100 ms by default/);
    const interval = screen.getByRole('spinbutton', { name: 'Plan swap interval (s)' });
    fireEvent.change(interval, { target: { value: '4' } });
    fireEvent.blur(interval); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Run with random exploration' })); await flush();
    const table = within(screen.getByRole('table', { name: 'Planned driving actions' }));
    expect(table.getAllByText('0.100')).toHaveLength(51);
    for (const ms of [1000, 1000, 1000, 980]) {
        const capturedAt = Date.now() + ms;
        mockInput = { observation: { ...observation, capturedAt, measuredAt: capturedAt } };
        act(() => { jest.advanceTimersByTime(ms); }); await flush();
        expect(table.getAllByText('0.100')).toHaveLength(51);
        expect(window.virtualController!.apply).toHaveBeenLastCalledWith(expect.objectContaining({ steering: 0.1 }));
    }
    expect(generated).toBe(5);
    // No new camera frame arrives on the tick at four seconds.
    act(() => { jest.advanceTimersByTime(20); }); await flush();
    expect(table.getAllByText('0.500')).toHaveLength(51);
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith(expect.objectContaining({ steering: 0.5 }));
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
});

it('saves the trained model’s swap interval and restores its tolerance when timed swaps are off', async () => {
    const { observation } = trainingFixture(Date.now()), config = cloneConfig();
    config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;

    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision(config)).checkpoint();
    checkpoint.model.steps = 7;
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    mockInput = { observation };
    const start = jest.spyOn(DrivingTrainingLoop.prototype, 'start');
    const tolerance = () => screen.getByRole('spinbutton', { name: 'Plan difference tolerance' });
    const interval = () => screen.getByRole('spinbutton', { name: 'Plan swap interval (s)' });

    const view = await renderTraining();
    expect(interval()).toHaveValue(0);
    expect(interval()).toHaveAttribute('max', '5');
    expect(interval()).toHaveAccessibleDescription(/latest plan generated in the background/i);
    expect(tolerance()).toHaveValue(0);
    fireEvent.change(tolerance(), { target: { value: '0.25' } });
    fireEvent.blur(tolerance()); await flush();
    fireEvent.change(interval(), { target: { value: '0.5' } });
    fireEvent.blur(interval()); await flush();
    expect(tolerance()).toBeDisabled();
    const saved = JSON.parse(files.get(MODEL_PATH)!);
    expect(saved.configuration.runtime.inferencePlanSwapIntervalSeconds).toBe(0.5);
    expect(saved.configuration.runtime.inferencePlanTolerance).toBe(0.25);
    expect(saved.model).toEqual(checkpoint.model);

    view.unmount();
    await renderTraining();
    expect(interval()).toHaveValue(0.5);
    expect(tolerance()).toHaveValue(0.25);
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    expect(start).toHaveBeenCalledWith(expect.objectContaining({ configuration: expect.objectContaining({
        runtime: expect.objectContaining({ inferencePlanSwapIntervalSeconds: 0.5, inferencePlanTolerance: 0.25 }),
    }) }));
    expect(interval()).toBeDisabled();
    expect(tolerance()).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    expect(interval()).toBeEnabled();
    fireEvent.change(interval(), { target: { value: '0' } });
    fireEvent.blur(interval()); await flush();
    expect(tolerance()).toBeEnabled();
    expect(tolerance()).toHaveValue(0.25);
});

it('persists driving caution and resets to half the maximum overlap penalty', async () => {
    const view = await renderTraining();
    const slider = screen.getByRole('slider', { name: 'Driving caution' });
    expect(slider).toHaveValue('50');
    expect(slider).toHaveAttribute('min', '0');
    expect(slider).toHaveAttribute('max', '100');
    fireEvent.change(slider, { target: { value: '0' } }); await flush();
    expect(slider).toHaveAccessibleDescription('No penalty for braking or applying throttle while steering.');
    expect(screen.getByText('0% · Aggressive')).toBeInTheDocument();
    expect(screen.getByText('100% · Cautious')).toBeInTheDocument();
    expect(JSON.parse(files.get(MODEL_PATH)!).configuration.aggression).toBe(0);
    view.unmount();
    await renderTraining();
    expect(screen.getByRole('slider', { name: 'Driving caution' })).toHaveValue('0');
    fireEvent.click(screen.getByRole('button', { name: 'Reset to 50%' })); await flush();
    expect(screen.getByRole('slider', { name: 'Driving caution' })).toHaveValue('50');
    expect(JSON.parse(files.get(MODEL_PATH)!).configuration.aggression).toBe(50);
});

it.each(['null', '"100"', '-1', '101', 'invalid'])('uses default caution when the saved setting is invalid: %s', async (value) => {
    localStorage.setItem('acla.self-driving.aggression', value);
    await renderTraining();
    expect(screen.getByRole('slider', { name: 'Driving caution' })).toHaveValue('50');
});

it('applies caution to overlap during evaluation with only the map centerline', async () => {
    const circuitMap = circuitMapFixture();
    let fixture = trainingFixture(Date.now(), 50, circuitMap);
    fixture.live.currentTelemetry.Physics_steer_angle = -0.4;
    const map = { getCircuitMap: () => circuitMap };
    jest.spyOn(LiveDrivingVisionReader.prototype, 'read').mockImplementation(() => screenFrame(fixture));
    mockFindComponentRef.mockImplementation((name) => name === 'visualization:live-trajectory-map' ? { current: map } : null);
    jest.spyOn(liveTelemetryStore, 'getSnapshot').mockImplementation(() => fixture.live);
    mockRead.mockImplementation((...args) => jest.requireActual('./driving-observation').readDrivingObservation(...args));
    const config = cloneConfig();
    config.network.hiddenUnits = 3;
    config.network.cameraProjectionUnits = 8;
    const checkpoint = new DrivingPolicy(fixture.observation.context, fixture.observation.features.length, Math.random, withFixtureVision(config)).checkpoint();
    checkpoint.model.steps = 10;
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    act(() => { jest.advanceTimersByTime(250); });
    const slider = screen.getByRole('slider', { name: 'Driving caution' });
    fireEvent.change(slider, { target: { value: '100' } });
    expect(slider).toHaveAccessibleDescription('Braking or applying throttle while steering incurs 100% of the maximum penalty.');
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    expect(slider).toBeEnabled();
    const sampledAtStart = mockRead.mock.calls.length;
    fireEvent.change(slider, { target: { value: '0' } });
    expect(mockRead).toHaveBeenCalledTimes(sampledAtStart);
    // The loop samples the changed setting; the panel then displays that sample.
    act(() => { jest.advanceTimersByTime(20); }); await flush();
    act(() => { jest.advanceTimersByTime(230); }); await flush();
    expect(mockRead).toHaveBeenLastCalledWith(fixture.live, screenFrame(fixture), circuitMap, 0, expect.any(Number), expect.objectContaining({ aggression: 0 }));
    expect(screen.queryByRole('table', { name: 'Live pedals · current aggression' })).not.toBeInTheDocument();
    expect(screen.queryByText('Reference speed')).not.toBeInTheDocument();
    expect(screen.queryByText('Aggression target speed')).not.toBeInTheDocument();
    expect(slider).toHaveAccessibleDescription('No penalty for braking or applying throttle while steering.');
    expect(screen.queryByText('Reference error')).not.toBeInTheDocument();
    expect(screen.queryByText('Reference pedal reward')).not.toBeInTheDocument();
    expect(screen.queryByText('Drive fast')).not.toBeInTheDocument();
    expect(screen.queryByText('Penalize instability')).not.toBeInTheDocument();
    expect(screen.queryByText('Acceleration / deceleration')).not.toBeInTheDocument();
    expect(getDefinition('Normalized position progress').textContent).toBe('0');
    expect(screen.queryByText('Drive toward the reference line')).not.toBeInTheDocument();
    fixture = trainingFixture(Date.now(), 50, circuitMap);
    fixture.live.currentTelemetry.Graphics_normalized_car_position = 0.252;
    fixture.live.currentTelemetry.Physics_steer_angle = -0.4;
    act(() => { jest.advanceTimersByTime(100); }); await flush();
    expect(Number(getDefinition('Steering and pedal overlap penalty').textContent)).toBeLessThan(0);
    const progress = Number(getDefinition('Normalized position progress').textContent);
    expect(progress).toBeGreaterThan(0);
    expect(screen.queryByText('Follow the reference line')).not.toBeInTheDocument();
    expect(screen.queryByText('Drive toward the reference line')).not.toBeInTheDocument();
    act(() => { jest.advanceTimersByTime(100); }); await flush();
    fixture = trainingFixture(Date.now(), 50, circuitMap);
    fixture.live.currentTelemetry.Graphics_normalized_car_position = 0.252;
    fixture.live.currentTelemetry.Physics_steer_angle = -0.4;
    fixture.live.currentTelemetry.Physics_speed_kmh = 0.5;
    act(() => { jest.advanceTimersByTime(100); }); await flush();
    expect(getDefinition('Steering and pedal overlap penalty').textContent).toBe('0');
    expect(Number(getDefinition('Normalized position progress').textContent)).toBeLessThan(0);
    fireEvent.click(screen.getByRole('button', { name: 'Reset to 50%' }));
    expect(slider).toHaveValue('50');
    expect(slider).toHaveAccessibleDescription('Braking or applying throttle while steering incurs 50% of the maximum penalty.');
    expect(screen.getByRole('button', { name: 'Stop' })).toBeEnabled();
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    const saved = JSON.parse(files.get(MODEL_PATH)!);
    expect(saved.model).toEqual(checkpoint.model);
});

it('restores a saved model after remount', async () => {
    const { observation } = trainingFixture();
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision()).checkpoint();
    checkpoint.model.steps = 321;
    const oldKeys = [1, 2, 3, 4, 5, 6, 7].map((version) => `acla.self-driving.policy.v${version}`);
    oldKeys.forEach((key) => localStorage.setItem(key, 'old-model'));
    localStorage.setItem('acla.self-driving.aggression', '75');
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    const view = await renderTraining();
    expect(screen.getByText('321')).toBeInTheDocument();
    expect(oldKeys.map((key) => localStorage.getItem(key))).toEqual(oldKeys.map(() => null));
    expect(localStorage.getItem('acla.self-driving.aggression')).toBeNull();
    view.unmount();
    await renderTraining();
    expect(screen.getByText('321')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Save model' })).toBeEnabled();
    expect(JSON.parse(files.get(MODEL_PATH)!)).toEqual(checkpoint);
});

it('opens a full model file and saves subsequent changes back to that file', async () => {
    files.set(MODEL_PATH, JSON.stringify(emptyTrainingDocument()));
    const { observation } = trainingFixture();
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision()).checkpoint();
    checkpoint.model.steps = 44;
    const otherPath = 'C:/models/other.json';
    files.set(otherPath, JSON.stringify(checkpoint));
    await renderTraining();
    (window.drivingModelFiles!.choose as jest.Mock).mockResolvedValue(otherPath);
    fireEvent.click(screen.getByRole('button', { name: 'Open model' })); await flush();
    expect(screen.getByText(otherPath)).toBeInTheDocument();
    expect(screen.getByText('44')).toBeInTheDocument();
    expect(selectedFile).toBe(otherPath);
    fireEvent.change(screen.getByRole('slider', { name: 'Driving caution' }), { target: { value: '80' } }); await flush();
    expect(JSON.parse(files.get(otherPath)!).configuration.aggression).toBe(80);
    expect(JSON.parse(files.get(otherPath)!).model).toEqual(checkpoint.model);
    expect(JSON.parse(files.get(MODEL_PATH)!).model).toBeNull();
    expect(localStorage.getItem('acla.self-driving.model')).toBeNull();
});

it('rejects an unsupported model file without replacing the current model', async () => {
    const { observation } = trainingFixture();
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision()).checkpoint();
    checkpoint.model.steps = 321;
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    await renderTraining();
    files.set('unsupported.json', JSON.stringify({ version: 13, algorithm: 'online-actor-critic', ...checkpoint.model }));
    (window.drivingModelFiles!.choose as jest.Mock).mockResolvedValue('unsupported.json');
    fireEvent.click(screen.getByRole('button', { name: 'Open model' })); await flush();
    expect(screen.getByRole('alert')).toHaveTextContent('Invalid or incompatible self-driving model checkpoint.');
    expect(screen.getByText('321')).toBeInTheDocument();
    expect(selectedFile).toBe(MODEL_PATH);
    expect(JSON.parse(files.get(MODEL_PATH)!)).toEqual(checkpoint);
});

it('removes the saved model on New model and stays empty after remount', async () => {
    const { observation } = trainingFixture();
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision()).checkpoint();
    checkpoint.model.steps = 321;
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    const view = await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'New model' })); await flush();
    expect(JSON.parse(files.get(MODEL_PATH)!).model).toBeNull();
    view.unmount();
    await renderTraining();
    expect(screen.queryByText('321')).not.toBeInTheDocument();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Save model' })).toBeEnabled();
    expect(JSON.parse(files.get(MODEL_PATH)!).model).toBeNull();
});

it('reloads JSON weights, caution and plan timing every time evaluation starts', async () => {
    const { observation } = trainingFixture(Date.now());
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision()).checkpoint();
    checkpoint.model.steps = 10;
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    mockInput = { observation };
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    for (const pedalBias of [1, -1]) {
        // Simulate an updated JSON between runs without remounting the page.
        const config = cloneConfig(checkpoint.configuration);
        config.aggression = 50 + pedalBias * 30;
        config.actions.planTimesSeconds = [0, 0.4];
        const updated = new DrivingPolicy(observation.context, observation.features.length, () => 0.5, config).checkpoint();
        updated.model.steps = checkpoint.model.steps;
        setCheckpointTargetGear(updated, 1);
        updated.model.outputWeights[0][config.network.hiddenUnits] = pedalBias;
        files.set(MODEL_PATH, JSON.stringify(updated));
        fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
        expect(window.virtualController!.apply).toHaveBeenLastCalledWith(expect.objectContaining({
            throttle: Math.max(0, Math.tanh(pedalBias)), brake: Math.max(0, -Math.tanh(pedalBias)),
        }));
        expect(screen.getByRole('slider', { name: 'Driving caution' })).toHaveValue(String(50 + pedalBias * 30));
        const plan = within(screen.getByRole('table', { name: 'Planned driving actions' }));
        expect(plan.getAllByRole('row')).toHaveLength(3);
        expect(plan.getByRole('columnheader', { name: 'Throttle/brake' })).toBeVisible();
        expect(within(plan.getAllByRole('row')[1]).getAllByRole('cell').map((cell) => cell.textContent))
            .toEqual([Math.tanh(pedalBias).toFixed(3), '0.000', 'Forward (1)', '0.0', '0.00 / 0.00 / 0.00']);
        fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
        expect(JSON.parse(files.get(MODEL_PATH)!)).toEqual(updated);
    }
}, 15000);

it('opens configuration before training and saves the same complete JSON', async () => {
    const document = emptyTrainingDocument();
    document.configuration.aggression = 80;
    document.configuration.network.hiddenUnits = 12;
    selectedFile = null;
    files.set(MODEL_PATH, JSON.stringify(document));
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Open model' })); await flush();
    expect(screen.getByRole('slider', { name: 'Driving caution' })).toHaveValue('80');
    fireEvent.click(screen.getByRole('button', { name: 'Save model' })); await flush();
    expect(JSON.parse(files.get(MODEL_PATH)!)).toEqual(document);
    expect(window.drivingModelFiles!.write).toHaveBeenCalledWith(MODEL_PATH, JSON.stringify(document));
});

it.each(['mount', 'start'])('does not overwrite corrupt saved JSON discovered at %s', async (when) => {
    const { observation } = trainingFixture(Date.now());
    mockInput = { observation };
    if (when === 'mount') files.set(MODEL_PATH, '{broken');
    const view = await renderTraining();
    if (when === 'start') {
        fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
        files.set(MODEL_PATH, '{broken');
        fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    }
    expect(screen.getByRole('alert')).toBeInTheDocument();
    view.unmount();
    expect(files.get(MODEL_PATH)).toBe('{broken');
});

it('does not open or rewrite a single-layer model and directs the driver to retrain', async () => {
    const { observation } = trainingFixture(Date.now());
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision()).checkpoint();
    const oldModel = JSON.stringify({ ...checkpoint, configuration: { ...checkpoint.configuration,
        observation: { ...checkpoint.configuration.observation, visionEncoding: 'track-vision-segmentation-depth-64x36-v3' } } });
    files.set(MODEL_PATH, oldModel);
    mockInput = { observation };

    const view = await renderTraining();
    expect(screen.getByRole('alert')).toHaveTextContent(/Choose New model to train with multilayer segmentation and depth/);
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeDisabled();
    view.unmount();
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
    expect(files.get(MODEL_PATH)).toBe(oldModel);
});

it('discards browser models and requires recorded training before a new file can be run', async () => {
    selectedFile = null;
    files.clear();
    const { observation } = trainingFixture(Date.now());
    const legacyConfig = cloneConfig();
    legacyConfig.network.hiddenUnits = 32;

    legacyConfig.network.cameraProjectionUnits = 8;
    const oldModel = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision(legacyConfig)).checkpoint();
    oldModel.model.steps = 321;
    localStorage.setItem('acla.self-driving.model', JSON.stringify(oldModel));
    localStorage.setItem('acla.self-driving.policy.v13', 'old');
    localStorage.setItem('acla.self-driving.aggression', '80');
    localStorage.setItem('unrelated', 'keep');
    mockInput = { observation };
    await renderTraining();
    expect(localStorage.getItem('acla.self-driving.model')).toBeNull();
    expect(localStorage.getItem('acla.self-driving.policy.v13')).toBeNull();
    expect(localStorage.getItem('acla.self-driving.aggression')).toBeNull();
    expect(localStorage.getItem('unrelated')).toBe('keep');
    expect(screen.queryByText('321')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeDisabled();
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'New model' })); await flush();
    expect(window.drivingModelFiles!.choose).toHaveBeenCalledWith('new');
    expect(screen.getByText(MODEL_PATH)).toBeInTheDocument();
    expect(JSON.parse(files.get(MODEL_PATH)!)).toEqual(emptyTrainingDocument());
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeDisabled();
    expect(window.virtualController!.apply).not.toHaveBeenCalled();
    expect(localStorage.getItem('acla.self-driving.model')).toBeNull();
    expect(screen.queryByRole('button', { name: 'Export model' })).not.toBeInTheDocument();
    expect(screen.queryByLabelText('Import model checkpoint')).not.toBeInTheDocument();
});

it.each(['New model', 'Open model'])('cancels %s without changing the active file', async (button) => {
    const before = files.get(MODEL_PATH);
    await renderTraining();
    (window.drivingModelFiles!.choose as jest.Mock).mockResolvedValue(null);
    fireEvent.click(screen.getByRole('button', { name: button })); await flush();
    expect(files.get(MODEL_PATH)).toBe(before);
    expect(selectedFile).toBe(MODEL_PATH);
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
    expect(screen.getByText(MODEL_PATH)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: button })).toBeEnabled();
});

it('keeps the current file selected when creation fails', async () => {
    await renderTraining();
    (window.drivingModelFiles!.choose as jest.Mock).mockResolvedValue('C:/models/new.json');
    (window.drivingModelFiles!.write as jest.Mock).mockRejectedValueOnce(new Error('Disk full'));
    fireEvent.click(screen.getByRole('button', { name: 'New model' })); await flush();
    expect(screen.getByRole('alert')).toHaveTextContent('Disk full');
    expect(selectedFile).toBe(MODEL_PATH);
    expect(screen.getByText(MODEL_PATH)).toBeInTheDocument();
    expect(files.has('C:/models/new.json')).toBe(false);
});

it('reports a failed save, blocks stale reloads and permits retrying the in-memory model', async () => {
    mockInput = { observation: trainingFixture(Date.now()).observation };
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    (window.drivingModelFiles!.write as jest.Mock).mockRejectedValueOnce(new Error('Disk full'));
    fireEvent.change(screen.getByRole('slider', { name: 'Driving caution' }), { target: { value: '80' } }); await flush();
    expect(screen.getByRole('alert')).toHaveTextContent(`Could not save model to ${MODEL_PATH}. Disk full`);
    expect(screen.getByText(/Model not saved/)).toBeInTheDocument();
    expect(JSON.parse(files.get(MODEL_PATH)!).configuration.aggression).toBe(50);
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    expect(screen.getByRole('alert')).toHaveTextContent('Save the model successfully before starting again.');
    expect(window.virtualController!.apply).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Save model' })); await flush();
    expect(JSON.parse(files.get(MODEL_PATH)!).configuration.aggression).toBe(80);
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.getByText(/Model saved to file/)).toBeInTheDocument();
});

it('honors Stop while reading the model before starting', async () => {
    mockInput = { observation: trainingFixture(Date.now()).observation };
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    let finish!: (json: string) => void;
    (window.drivingModelFiles!.read as jest.Mock).mockImplementationOnce(() => new Promise<string>((resolve) => { finish = resolve; }));
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    finish(files.get(MODEL_PATH)!); await flush();
    expect(DrivingPolicy.prototype.initializeGpu).not.toHaveBeenCalled();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('No driver');
});

it('defaults to recorded training and keeps live evaluation and exploration separate from learning', async () => {
    render(<AiDrivingTraining onOpenLiveSession={() => undefined} />);
    await flush();
    const sessions = screen.getAllByRole('button', { name: /^(Human control|AI control|Live Session|AC training|Recorded session)$/ });
    expect(sessions.map(button => button.getAttribute('aria-expanded'))).toEqual(['false', 'false', 'false', 'false', 'true']);
    expect(sessions[0]).toHaveAccessibleName('Human control');
    expect(sessions[1]).toHaveAccessibleName('AI control');
    expect(sessions[2]).toHaveAccessibleName('Live Session');
    expect(sessions[3]).toHaveAccessibleName('AC training');
    expect(sessions[4]).toHaveAccessibleName('Recorded session');
    expect(screen.getByRole('group', { name: 'Recorded training settings' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Run with random exploration' })).not.toBeInTheDocument();
    fireEvent.click(sessions[4]);
    expect(sessions[4]).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByRole('group', { name: 'Recorded training settings' })).not.toBeInTheDocument();
    fireEvent.click(sessions[2]);
    const live = within(screen.getByRole('region', { name: 'Live Session' }));
    expect(live.getByRole('button', { name: 'Open Live Session' })).toBeVisible();
    expect(live.getByRole('region', { name: 'AI observation inputs' })).toBeVisible();
    expect(screen.queryByRole('region', { name: 'Shared vJoy output' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Run trained model' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Start human driving' })).not.toBeInTheDocument();
    fireEvent.click(sessions[1]);
    await flush();
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Start training|Train dynamics only/i })).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Run with random exploration' })).toBeInTheDocument();
    expect(screen.queryByRole('group', { name: 'Recorded training settings' })).not.toBeInTheDocument();
});

it('opens controls independently of Live Session and keeps takeover available with AI driving', async () => {
    mockInput = { observation: trainingFixture(Date.now()).observation };
    const device = { id: 'wheel', name: 'Test wheel', axes: { axis0: 0.5, axis1: 0, axis2: 0 }, buttons: [] };
    window.virtualController!.readPhysicalControls = jest.fn().mockResolvedValue([device]);
    localStorage.setItem('acla.self-driving.manual-mapping.v1', JSON.stringify({
        steering: { deviceId: 'wheel', axis: 'axis0', inverted: false },
        throttle: { deviceId: 'wheel', axis: 'axis1', inverted: false },
        brake: { deviceId: 'wheel', axis: 'axis2', inverted: false },
    }));
    render(<AiDrivingTraining onOpenLiveSession={jest.fn()} />);
    const button = (name: string) => screen.getByRole('button', { name });
    fireEvent.click(button('Human control')); await flush();
    expect(button('Start human driving')).toBeVisible();
    expect(button('AI control')).toHaveAttribute('aria-expanded', 'false');
    expect(button('Live Session')).toHaveAttribute('aria-expanded', 'false');
    expect(button('Recorded session')).toHaveAttribute('aria-expanded', 'false');
    fireEvent.click(button('Connect wheel')); await flush();
    fireEvent.click(button('AI control'));
    fireEvent.click(button('Human control'));
    fireEvent.click(button('Run trained model')); await flush();
    const owner = screen.getByLabelText('Current control owner');
    expect(owner).toHaveTextContent('AI');
    fireEvent.click(button('AC training'));
    expect(button('Record Kestrel drive')).toBeDisabled();
    expect(button('Recorded session')).toBeDisabled();
    fireEvent.click(button('Live Session'));
    expect(button('Open Live Session')).toBeVisible();
    fireEvent.click(button('Live Session'));
    expect(owner).toHaveTextContent('AI');
    device.axes.axis2 = 0.8;
    act(() => { jest.advanceTimersByTime(20); }); await flush();
    expect(owner).toHaveTextContent('Human');
    fireEvent.click(button('Return to AI')); await flush();
    expect(owner).toHaveTextContent('AI');
    fireEvent.click(button('Stop')); await flush();
    fireEvent.click(button('AC training'));
    expect(screen.getByRole('region', { name: 'Shared vJoy output' })).toBeVisible();
    expect(button('AI control')).toHaveAttribute('aria-expanded', 'true');
});

it('records Kestrel, waits for fresh plans across CSP resets and opens both exported runs for training', async () => {
    const originalFetch = window.fetch;
    const folder = 'D:/AC recordings';
    const button = (name: string) => screen.getByRole('button', { name });
    const annotation: TrainingAnnotation = {
        id: '1', name: 'run.mp4.training-ranges.json', videoUrl: 'acla-training-media://recording/run.mp4',
        telemetryUrl: 'acla-training-media://recording/run.jsonl',
        selection: { version: 2, videoFileName: 'run.mp4', telemetryFileName: 'run.jsonl', game: 'ac',
            ranges: [{ start: 0, end: 10, labels: { cornerType: 'Straight' } }] },
    };
    let complete!: (item: TrainingAnnotation) => void;
    let update!: (data: AcTrainingProgress) => void;
    const api = window.acSessionTraining = {
        chooseFolder: jest.fn(async () => folder), install: jest.fn(async () => 'D:/AC'),
        start: jest.fn(() => new Promise<TrainingAnnotation>(resolve => { complete = resolve; })),
        finish: jest.fn(async () => undefined), cancel: jest.fn(async () => undefined), acknowledge: jest.fn(async () => undefined),
        onProgress: (listener: typeof update) => { update = listener; return jest.fn(); },
    };
    window.recordedTrainingRanges = { read: jest.fn(), write: jest.fn(), open: jest.fn(), scan: jest.fn(), update: jest.fn() };
    window.fetch = jest.fn(async () => {
        const value = new TextEncoder().encode('{"Graphics_analyst_session_time":0}\n{"Graphics_analyst_session_time":10}');
        const read = jest.fn().mockResolvedValueOnce({ value }).mockResolvedValue({ done: true });
        return { ok: true, body: { getReader: () => ({ read, releaseLock: jest.fn(), cancel: async () => undefined }) } };
    }) as jest.Mock;
    try {
        const observation = trainingFixture(Date.now()).observation;
        observation.context.game = 'ac';
        mockInput = { observation };
        const decide = jest.spyOn(DrivingPolicy.prototype, 'decideAsync');
        render(<AiDrivingTraining onOpenLiveSession={jest.fn()} />);
        fireEvent.click(button('AC training')); await flush();
        fireEvent.click(button('Choose folder')); await flush();
        expect(button('Record Kestrel drive')).toBeDisabled();
        fireEvent.click(button('AI control'));
        fireEvent.click(button('Connect wheel')); await flush();
        fireEvent.click(button('Run trained model')); await flush();
        expect(decide).toHaveBeenCalled();
        fireEvent.click(button('Record Kestrel drive'));
        expect(api.start).toHaveBeenCalledWith(folder);
        expect(button('Human control')).toBeEnabled();
        expect(button('Recorded session')).toBeDisabled();
        expect(button('Change folder')).toBeDisabled();
        expect(button('Finish driving and export')).toBeDisabled();
        act(() => update({ phase: 'reset', episode: 2, frames: 90, message: 'Reset' })); await flush();
        expect(window.virtualController!.apply).toHaveBeenLastCalledWith({ throttle: 0, brake: 0, steering: 0 });
        expect(api.acknowledge).toHaveBeenCalledWith('reset', 2);
        act(() => update({ phase: 'placed', episode: 2, frames: 90, message: 'Placed' }));
        act(() => { jest.advanceTimersByTime(100); }); await flush();
        expect(api.acknowledge).toHaveBeenCalledTimes(1);
        mockInput = { observation: { ...observation, capturedAt: Date.now(), measuredAt: Date.now(), normalizedPosition: 0.85 } };
        act(() => { jest.advanceTimersByTime(20); }); await flush();
        expect(api.acknowledge).toHaveBeenLastCalledWith('placed', 2);
        expect(decide).toHaveBeenCalledTimes(2);
        act(() => update({ phase: 'driving', episode: 2, canFinish: true, frames: 280, message: 'Driving' }));
        fireEvent.click(button('Finish driving and export'));
        expect(api.finish).toHaveBeenCalledTimes(1);
        act(() => update({ phase: 'exporting', frames: 282, message: 'Encoding' })); await flush();
        expect(screen.getByLabelText('Current control owner')).toHaveTextContent('No driver');
        expect(window.virtualController!.apply).toHaveBeenLastCalledWith({ throttle: 0, brake: 0, steering: 0 });
        await act(async () => complete(annotation));
        const recorded = within(screen.getByRole('region', { name: 'Recorded session' }));
        expect(recorded.getByLabelText('Original recorded video')).toHaveAttribute('src', annotation.videoUrl);
        expect(recorded.getByText('ac · 2 samples · 10.00 seconds')).toBeVisible();
        expect(recorded.getByRole('checkbox', { name: /run.mp4.training-ranges.json/ })).toBeChecked();
        fireEvent.click(button('AC training')); fireEvent.click(button('AI control')); await flush();
        fireEvent.click(button('Run with random exploration')); await flush();
        expect(decide.mock.calls.at(-1)?.[1]).toBe('random');
        fireEvent.click(button('Record Kestrel drive'));
        expect(api.start).toHaveBeenCalledTimes(2);
        await act(async () => complete({ ...annotation, name: 'next.json', id: '2' }));
        expect(recorded.getByRole('group', { name: 'Annotations for training (2 selected)' })).toBeVisible();
        expect(button('Edit next.json')).toHaveAttribute('aria-pressed', 'true');
    } finally {
        window.fetch = originalFetch;
        delete window.acSessionTraining;
        delete window.recordedTrainingRanges;
    }
});

it.each([
    ['Run trained model', 'stop'],
    ['Run trained model', 'unmount'],
    ['Run with random exploration', 'stop'],
    ['Run with random exploration', 'unmount'],
])('keeps the loaded model unchanged during %s and on %s', async (run, end) => {
    const { observation } = trainingFixture(Date.now());
    observation.controls = { throttle: 0.3, brake: 0, steering: 0.2 };
    mockInput = { observation };
    const before = files.get(MODEL_PATH);
    const train = jest.spyOn(DrivingPolicy.prototype, 'trainBatchAsync');
    const learn = jest.spyOn(DrivingPolicy.prototype, 'trainRecordedQrSacAsync');
    const decide = jest.spyOn(DrivingPolicy.prototype, 'decideAsync');
    const dynamics = jest.spyOn(DrivingPolicy.prototype, 'observeDynamicsSequence');
    const view = await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: run })); await flush();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('AI');
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Run with random exploration' })).toBeDisabled();
    expect(decide.mock.calls[0][1]).toBe(run === 'Run trained model' ? false : 'random');
    for (let i = 0; i < 6; i++) {
        act(() => { jest.advanceTimersByTime(1000); });
        mockInput = { observation: { ...observation, capturedAt: Date.now(), measuredAt: Date.now() } };
        act(() => { jest.advanceTimersByTime(20); }); await flush();
    }
    expect(screen.getByText('Episode reward').previousElementSibling?.textContent).not.toBe('0');
    if (end === 'stop') {
        fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    }
    view.unmount(); await flush();
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith({ throttle: 0, brake: 0, steering: 0 });
    expect(train).not.toHaveBeenCalled();
    expect(learn).not.toHaveBeenCalled();
    expect(dynamics).not.toHaveBeenCalled();
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
    expect(files.get(MODEL_PATH)).toEqual(before);
});
