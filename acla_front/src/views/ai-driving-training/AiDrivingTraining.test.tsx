import { mockDrivingGpu } from './driving-gpu-test-model';
import React from 'react';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import AiDrivingTraining from './AiDrivingTraining';
import { readDrivingTelemetry, type ObservationResult } from './driving-observation';
import { DrivingDynamicsModel } from './driving-mpc';
import { circuitMapFixture, referenceLapFixture, trainingFixture, withFixtureVision } from './training-fixtures';
import { DrivingPolicy, emptyTrainingDocument, type PolicyCheckpoint } from './driving-policy';
import { DrivingGpuModel } from './driving-gpu-model';
import { DrivingTrainingLoop } from './driving-training-loop';
import { cloneConfig, DRIVING_ANALOG_AXES, DRIVING_GEAR_COUNT, drivingGearIndex } from './driving-model-config';
import { drivingPlanOutputCount, drivingPlanStepOutputCount, encodeDrivingPlanState } from './driving-plan-state';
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
    files.set(MODEL_PATH, JSON.stringify(emptyTrainingDocument()));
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
    const visionFixture = trainingFixture(Date.now());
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

it('shows measured controls and vision history for a current frame without lap position', async () => {
    const { observation } = trainingFixture(Date.now());
    mockInput = { observation: { ...observation, normalizedPosition: null, speedTargets: null, centerlineAvailable: false,
        controls: { throttle: 0.3, brake: 0.125, steering: -0.4 } } };
    await renderTraining();
    expect(screen.getByText('Current frame ready')).toBeInTheDocument();
    expect(getDefinition('Measured throttle')).toHaveTextContent('30.0%');
    expect(getDefinition('Measured brake')).toHaveTextContent('12.5%');
    expect(getDefinition('Measured steering')).toHaveTextContent('-40.0%');
    expect(getDefinition('Vision history')).toHaveTextContent('3 consecutive previous frames required');
    expect(screen.getByText(/Previous frames supply layered segmentation and relative depth only/)).toBeInTheDocument();
    expect(getDefinition('Centerline')).toHaveTextContent('Unavailable');
    expect(screen.getByText('The model receives zero centerline offsets while the map centerline is unavailable.')).toBeInTheDocument();
    expect(screen.queryByRole('img', { name: 'Centerline input map (X/Y)' })).not.toBeInTheDocument();
    for (const label of ['Reference speed', 'Aggression target speed', 'Lap position']) {
        expect(getDefinition(label)).toHaveTextContent('—');
    }
    expect(getDefinition('Speed')).toHaveTextContent('108.0 km/h');
});

it('passes the Live Map and boundaries to observations and displays centerline and track rewards', async () => {
    const circuitMap: CircuitMapDto = { id: 'monza', game: 'acc', source_track_key: 'monza', circuit_name: 'Monza', resolution: 1000,
        samples: { ...circuitMapFixture().samples, ...Object.fromEntries(([['left_boundary', -5], ['right_boundary', 5]] as const).map(([side, x]) => [side,
            [-10, 0, 10].map((y, i) => ({ x, y, z: 0, normalized_position: 0.24 + i * 0.01, bin: 240 + i * 10,
                sample_count: 1, updated_at: '' }))])) } };
    const referenceLap = referenceLapFixture();
    let fixture = trainingFixture(Date.now(), 50, referenceLap);
    const map = { getReferenceLap: () => referenceLap, getCircuitMap: () => circuitMap };
    jest.spyOn(LiveDrivingVisionReader.prototype, 'read').mockImplementation(() => screenFrame(fixture));
    mockFindComponentRef.mockImplementation((name) => name === 'visualization:live-trajectory-map' ? { current: map } : null);
    jest.spyOn(liveTelemetryStore, 'getSnapshot').mockImplementation(() => fixture.live);
    mockRead.mockImplementation((...args) => jest.requireActual('./driving-observation').readDrivingObservation(...args));
    await renderTraining();
    expect(mockRead).toHaveBeenLastCalledWith(fixture.live, screenFrame(fixture), referenceLap, 50, expect.any(Number), expect.anything(), circuitMap);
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
    fireEvent.click(screen.getByRole('button', { name: 'Start training' })); await flush();
    act(() => { jest.advanceTimersByTime(200); }); await flush();
    fixture = trainingFixture(Date.now(), 50, referenceLap);
    ['front_left', 'front_right', 'rear_left', 'rear_right'].forEach((wheel, i) => {
        Object.assign(fixture.live.currentTelemetry, { [`Physics_tyre_contact_point_${wheel}_x`]: 7 + i % 2,
            [`Physics_tyre_contact_point_${wheel}_y`]: i < 2 ? 2 : -2 });
    });
    act(() => { jest.advanceTimersByTime(100); }); await flush();
    expect(getDefinition('Off-track penalty').textContent).toBe('-1');
    expect(getDefinition('On-track reward').textContent).toBe('0');
    expect(screen.getByLabelText('Off-track detection')).toHaveTextContent('Off track');
    act(() => { jest.advanceTimersByTime(200); }); await flush();
    fixture = trainingFixture(Date.now(), 50, referenceLap);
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
    fixture = trainingFixture(Date.now(), 50, referenceLap);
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
    fireEvent.click(screen.getByRole('button', { name: 'Start training' })); await flush();
    expect(screen.getByRole('alert')).toHaveTextContent('A hardware WebGPU device is required.');
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('No driver');
    expect(screen.getByRole('button', { name: 'Start training' })).toBeEnabled();
    expect(window.virtualController!.apply).not.toHaveBeenCalled();
});

it('shows each control-change penalty and sends the combined reward to learning', async () => {
    const { observation } = trainingFixture(Date.now()), config = cloneConfig();
    config.learning.sequenceSeconds = 0.001;
    config.network.hiddenUnits = 2;
    config.network.cameraProjectionUnits = 2;

    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, () => 0.5, withFixtureVision(config)).checkpoint();
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    mockInput = { observation };
    const infer = DrivingPolicy.prototype.decideAsync;
    jest.spyOn(DrivingPolicy.prototype, 'decideAsync').mockImplementation(async function (this: DrivingPolicy, ...args) {
        const decision = await infer.apply(this, args);
        decision.plan.forEach((point, step) => {
            point.action.steering = step === 1 ? -0.4 : 0.4;
            point.action.pedal = step === 1 ? -0.6 : 0.8;
            point.latent[0] = Math.atanh(point.action.pedal);
            point.latent[1] = Math.atanh(point.action.steering);
        });
        return decision;
    });
    const learn = jest.spyOn(DrivingPolicy.prototype, 'learnAsync');
    await renderTraining();
    expect(getDefinition('Steering-change penalty').textContent).toBe('0');
    expect(getDefinition('Throttle-change penalty').textContent).toBe('0');
    expect(getDefinition('Brake-change penalty').textContent).toBe('0');
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Start training' })); await flush();
    for (let i = 0; i < 3; i++) {
        act(() => { jest.advanceTimersByTime(100); }); await flush();
    }
    mockInput = { observation: { ...observation, capturedAt: Date.now(), measuredAt: Date.now() } };
    act(() => { jest.advanceTimersByTime(20); }); await flush();
    expect(getDefinition('Normalized position progress').textContent).toBe('0');
    expect(Number(getDefinition('Acceleration / deceleration').textContent)).toBeCloseTo(-1.5);
    expect(screen.getByText(/Scored speed gap 30\.00/)).toBeInTheDocument();
    expect(Number(getDefinition('Steering-change penalty').textContent)).toBeCloseTo(-0.032);
    expect(Number(getDefinition('Throttle-change penalty').textContent)).toBeCloseTo(-0.032);
    expect(Number(getDefinition('Brake-change penalty').textContent)).toBeCloseTo(-0.036);
    expect(learn).toHaveBeenCalledTimes(3);
    // Every replay proxy shares the same observed endpoints and full Bellman reward.
    learn.mock.calls.forEach(([, reward]) => expect(reward).toBeCloseTo(-1.6));
    const total = learn.mock.calls[0][1];
    expect(screen.getByText('Episode reward').previousElementSibling?.textContent).toBe(String(total));
    expect(screen.getByText(/Turning the wheel in one direction costs zero/)).toBeInTheDocument();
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
    fireEvent.click(screen.getByRole('button', { name: 'Start training' })); await flush();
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
    fireEvent.click(screen.getByRole('button', { name: 'Start training' })); await flush();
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
    fireEvent.click(screen.getByRole('button', { name: 'Start training' })); await flush();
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
    const { totalLimit } = cloneConfig().reward;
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
    fireEvent.click(screen.getByRole('button', { name: 'Start training' })); await flush();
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
    const { totalLimit } = cloneConfig().reward;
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
    const publishMotion = (velocity: number, gear: number, throttle: number) => {
        sequence++;
        liveTelemetryStore.publishFrame({ type: 'frame', game: 'acc', sequence, committedSequence: sequence, committedCount: 1,
            sample: { ...fixture.live.currentTelemetry, Physics_gas: throttle, Physics_gear: gear + 1,
                Physics_local_velocity_x: 0, Physics_local_velocity_y: velocity, Physics_g_force_y: -0.35 * gear,
                Physics_speed_kmh: Math.abs(velocity) * 3.6 } });
        const telemetry = readDrivingTelemetry(liveTelemetryStore.getSnapshot())!;
        mockInput = { observation: { ...fixture.observation, ...telemetry, capturedAt: Date.now() }, telemetry };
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
    fireEvent.click(screen.getByRole('button', { name: 'Start training' })); await flush();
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
    fireEvent.click(screen.getByRole('button', { name: 'Start training' })); await flush();
    expect(screen.getByText('Preparing GPU…')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    ready(); await flush();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('No driver');
    expect(screen.getByRole('button', { name: 'Start training' })).toBeEnabled();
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
    expect(screen.getByRole('button', { name: 'Start training' })).toBeEnabled();
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeEnabled();
    expect(JSON.parse(files.get(MODEL_PATH)!)).toEqual(checkpoint);
});

it.each(['Start training', 'Run trained model'])('waits for fresh telemetry after loading a model for %s', async (button) => {
    let fixture = trainingFixture(Date.now());
    const config = cloneConfig();
    config.network.hiddenUnits = 3;
    config.network.cameraProjectionUnits = 8;

    const checkpoint = new DrivingPolicy(fixture.observation.context, fixture.observation.features.length, Math.random, withFixtureVision(config)).checkpoint();
    checkpoint.model.steps = 10;
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    const map = { getReferenceLap: () => fixture.referenceLap, getCircuitMap: () => fixture.circuitMap };
    jest.spyOn(LiveDrivingVisionReader.prototype, 'read').mockImplementation(() => screenFrame(fixture));
    mockFindComponentRef.mockImplementation((name) => name === 'visualization:live-trajectory-map' ? { current: map } : null);
    jest.spyOn(liveTelemetryStore, 'getSnapshot').mockImplementation(() => fixture.live);
    mockRead.mockImplementation((...args) => jest.requireActual('./driving-observation').readDrivingObservation(...args));
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    expect(screen.getByRole('button', { name: button })).toBeEnabled();

    const restore = DrivingPolicy.restore;
    jest.spyOn(DrivingPolicy, 'restore').mockImplementation((document) => {
        const restored = restore(document);
        // Large JSON validation/copying blocks delivery of the next telemetry event.
        jest.setSystemTime(Date.now() + config.runtime.telemetryMaxAgeMs + 1);
        return restored;
    });
    fireEvent.click(screen.getByRole('button', { name: button })); await flush();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('No driver');
    expect(window.virtualController!.apply).not.toHaveBeenCalled();
    fixture = trainingFixture(Date.now());
    act(() => { jest.advanceTimersByTime(100); }); await flush();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('AI');
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    expect(JSON.parse(files.get(MODEL_PATH)!)).toEqual(checkpoint);
});

it.each(['Start training', 'Run trained model'])('allows %s with a saved model from another game, car and map', async (button) => {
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
    expect(screen.getByRole('button', { name: button })).toBeEnabled();
    fireEvent.click(screen.getByRole('button', { name: button })); await flush();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('AI');
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    expect(JSON.parse(files.get(MODEL_PATH)!)).toEqual(checkpoint);
    view.unmount(); await flush();
    mockInput = { observation };
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: button })); await flush();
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
    expect(screen.getByRole('button', { name: 'Start training' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeDisabled();
    mockInput = { observation: { ...mockInput.observation!, features: observation.features } };
    act(() => { jest.advanceTimersByTime(250); });
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Start training' })).toBeEnabled();
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeEnabled();
    expect(JSON.parse(files.get(MODEL_PATH)!)).toEqual(checkpoint);
});

it('displays the complete action plan in one table and clears it on Stop', async () => {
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
    const table = screen.getByRole('table', { name: 'Planned driving actions' });
    expect(table).toHaveAccessibleDescription(/The plan selects reverse \(-1\) or forward \(1\)/);
    expect(within(table).getByText('Waiting for AI control and fresh inputs.')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    act(() => { jest.advanceTimersByTime(250); });
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    expect(within(table).getAllByRole('row')).toHaveLength(52);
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
    expect(within(table).getByText('Waiting for AI control and fresh inputs.')).toBeInTheDocument();
});

it('waits for same-frame live segmentation and depth and drops the observation when sharing stops', async () => {
    const fixture = trainingFixture(Date.now());
    const depth = fixture.vision.detections.depth!;
    if (depth.task !== 'depth') throw new Error('Expected a depth fixture.');
    const withDepth = depth.values;
    delete depth.values;
    const getLatestDetection = jest.fn((): TrackVisionDetection | null => fixture.vision);
    const requestDepthValues = jest.fn(async () => undefined);
    const map = { getReferenceLap: () => fixture.referenceLap, getCircuitMap: () => fixture.circuitMap };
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
    const map = { getReferenceLap: () => fixture.referenceLap, getCircuitMap: () => fixture.circuitMap };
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
        capture = { ...capture, capturedAt, telemetry: { ...fixture.live, receivedAt: capturedAt } };
        onDetection?.();
    }
    jest.setSystemTime(capture.capturedAt);
    act(() => { jest.advanceTimersByTime(20); }); await flush();
    expect(decide).toHaveBeenCalledTimes(1);
    const [input] = decide.mock.calls[0];
    expect(input.recurrent?.capturedAt).toBe(startedAt + 845);
    expect(input.history.map(({ capturedAt }) => capturedAt - startedAt)).toEqual([200, 405, 630]);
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
    expect(screen.getByRole('button', { name: 'Start training' })).toBeDisabled();
});

it.each([true, false])('displays the live consumer sample without independently polling while control is pending (training=%s)', async (train) => {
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
    fireEvent.click(screen.getByRole('button', { name: train ? 'Start training' : 'Run trained model' })); await flush();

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
    expect(getDefinition('Vision history')).toHaveTextContent('3 of 3 consecutive previous frames');

    const profiling = screen.getByRole('checkbox', { name: 'Enable profiling' });
    fireEvent.click(profiling);
    expect(profiling).toBeChecked();
    expect(mockRead).not.toHaveBeenCalled();
    expect(getDefinition('Speed')).toHaveTextContent('128.0 km/h');
    fireEvent.click(profiling);
    expect(profiling).not.toBeChecked();
    expect(mockRead).not.toHaveBeenCalled();

    // Configuration changes also wait for the consumer's next sample.
    fireEvent.change(screen.getByLabelText('Driving aggression'), { target: { value: '60' } }); await flush();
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

it('keeps all input delays visible across stale frames and recovery using the saved freshness limits', async () => {
    const document = emptyTrainingDocument();
    document.configuration.runtime.visionMaxAgeMs = 1000;
    document.configuration.runtime.telemetryMaxAgeMs = 300;
    files.set(MODEL_PATH, JSON.stringify(document));
    let fixture = trainingFixture(Date.now() - 900);
    jest.spyOn(liveTelemetryStore, 'getSnapshot').mockImplementation(() => ({ ...fixture.live, receivedAt: Date.now() - 40 }));
    const frame = screenFrame(fixture);
    const reader = jest.spyOn(LiveDrivingVisionReader.prototype, 'read')
        .mockReturnValue({ ...frame, timing: { ...frame.timing, captureIntervalMs: 67 } });
    mockInput = { observation: fixture.observation };
    await renderTraining();
    const profiling = screen.getByRole('checkbox', { name: 'Enable profiling' });
    expect(profiling).not.toBeChecked();
    expect(screen.queryByText('Live telemetry age')).not.toBeInTheDocument();
    fireEvent.click(profiling);
    expect(getDefinition('Live telemetry age')).toHaveTextContent('40 ms / 300 ms limit · Fresh');
    expect(getDefinition('Image age for AI')).toHaveTextContent('900 ms / 1000 ms limit · Fresh');
    expect(getDefinition('Telemetry age at image capture')).toHaveTextContent('0 ms / 300 ms limit · Fresh');
    expect(getDefinition('Screen frame copy')).toHaveTextContent('5 ms');
    expect(getDefinition('Track Vision processing')).toHaveTextContent('5 ms');
    expect(getDefinition('Capture interval')).toHaveTextContent('67 ms');
    expect(getDefinition('Time since frame published')).toHaveTextContent('895 ms');

    mockInput = { error: 'Share the game screen from the Live Session recording bar. A fresh image is required.' };
    act(() => { jest.advanceTimersByTime(250); });
    expect(getDefinition('Image age for AI')).toHaveTextContent('1150 ms / 1000 ms limit · Stale');
    expect(getDefinition('Image age for AI')).toHaveAttribute('data-stale', 'true');
    expect(getDefinition('Paired telemetry age now')).toHaveTextContent('1150 ms');
    expect(getDefinition('Time since frame published')).toHaveTextContent('1145 ms');
    expect(getDefinition('Observation validation / assembly')).toHaveTextContent('Inputs invalid');

    fixture = trainingFixture(Date.now());
    reader.mockReturnValue(screenFrame(fixture));
    mockInput = { observation: fixture.observation };
    act(() => { jest.advanceTimersByTime(250); });
    expect(getDefinition('Image age for AI')).toHaveTextContent('250 ms / 1000 ms limit · Fresh');
    expect(getDefinition('Image age for AI')).toHaveAttribute('data-stale', 'false');
    reader.mockReturnValue(null);
    act(() => { jest.advanceTimersByTime(250); });
    expect(getDefinition('Image age for AI')).toHaveTextContent('Unavailable');
    expect(getDefinition('Time since frame published')).toHaveTextContent('Unavailable');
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
    expect(within(table).getByRole('row', { name: 'Training CPU preparation / submission Not run' })).toBeInTheDocument();
    expect(within(table).getByRole('row', { name: 'Training GPU completion wait Not run' })).toBeInTheDocument();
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

    fireEvent.change(screen.getByLabelText('AI observation input source'), { target: { value: 'recorded' } });
    await flush();
    const training = within(screen.getByRole('region', { name: 'Training' }));
    expect(screen.queryByRole('checkbox', { name: 'Enable profiling' })).not.toBeInTheDocument();
    expect(training.queryByText(overview)).not.toBeInTheDocument();
    expect(training.getByText(/Preparation aligns frames every 100 ms/)).toBeInTheDocument();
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
    expect(screen.getByRole('button', { name: 'Start training' })).toBeDisabled();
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

it.each(['Start training', 'Run trained model'])('enables %s on a new model once the controller and live inputs are ready', async (button) => {
    const openLive = jest.fn();
    await renderTraining(openLive);
    expect(getDefinition('Centerline')).toHaveTextContent('Waiting');
    expect(screen.getByRole('button', { name: button })).toBeDisabled();
    expect(screen.getByLabelText('AI start status')).toHaveTextContent('Connect the virtual wheel.');
    fireEvent.click(screen.getByRole('button', { name: 'Open Live Session' }));
    expect(openLive).toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    expect(screen.getByRole('button', { name: button })).toBeDisabled();
    expect(screen.getByLabelText('AI start status')).toHaveTextContent('Waiting for live telemetry.');
    mockInput = { observation: trainingFixture(Date.now()).observation };
    act(() => { jest.advanceTimersByTime(250); });
    expect(screen.getByRole('button', { name: button })).toBeEnabled();
    expect(screen.getByLabelText('AI start status')).toHaveTextContent('Ready to train or run the loaded model.');
    fireEvent.click(screen.getByRole('button', { name: button })); await flush();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Install ACC preset' })).toBeDisabled();
    expect(screen.getByRole('button', { name: button })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Hold to test shift up' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Test shift down in 5 seconds' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Stop' })).toBeEnabled();
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith({ throttle: 0, brake: 0, steering: 0 });
    expect(JSON.parse(files.get(MODEL_PATH)!)).toMatchObject({ algorithm: 'soft-actor-critic', format: 'kestrel-self-driving-model' });
});

it.each([true, false])('keeps the session active through invalid inputs and resumes automatically (training=%s)', async (train) => {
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
    fireEvent.click(screen.getByRole('button', { name: train ? 'Start training' : 'Run trained model' })); await flush();
    for (const error of ['Waiting for fresh, running live telemetry.', 'Invalid camera pixels.']) {
        mockInput = { error };
        act(() => { jest.advanceTimersByTime(250); }); await flush();
        expect(screen.getByText(`AI control • waiting for valid inputs; retrying: ${error}`)).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Stop' })).toBeEnabled();
        expect(screen.getByRole('button', { name: 'Start training' })).toBeDisabled();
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
    expect(screen.getByText(train ? 'AI control • soft actor–critic' : 'AI control • fixed policy')).toBeInTheDocument();
    expect(within(screen.getByRole('region', { name: 'AI driver' })).getByText('10', { selector: 'strong' })).toBeInTheDocument();
    expect(window.virtualController!.apply).not.toHaveBeenLastCalledWith({ throttle: 0, brake: 0, steering: 0 });
    await recover();
    expect(within(screen.getByRole('region', { name: 'AI driver' })).getByText('10', { selector: 'strong' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('No driver');
    const saved = JSON.parse(files.get(MODEL_PATH)!);
    if (train) expect(saved.model.steps).toBe(11); // Stop trains the single observed interval after recovery.
    else expect(saved).toEqual(checkpoint);
});

it('removes retired saves and starts a new JSON model', async () => {
    const { observation } = trainingFixture(Date.now());
    const keys = ['acla.self-driving.policy.v1', 'acla.self-driving.policy.v13', 'acla.self-driving.policy.v987'];
    keys.forEach((key) => localStorage.setItem(key, '{"version":13}'));
    localStorage.setItem('unrelated', 'keep');
    mockInput = { observation };
    await renderTraining();
    keys.forEach((key) => expect(localStorage.getItem(key)).toBeNull());
    expect(screen.queryByRole('button', { name: 'Export previous model' })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Start training' })); await flush();
    const document = JSON.parse(files.get(MODEL_PATH)!);
    expect(document.format).toBe('kestrel-self-driving-model');
    expect(document).not.toHaveProperty('version');
    expect(document.model.steps).toBe(0);
    expect(localStorage.getItem('unrelated')).toBe('keep');
});

it.each([
    { gear: 1, measuredGear: 3, label: 'Forward (1)', shift: null },
    { gear: 1, measuredGear: 0, label: 'Forward (1)', shift: 'up' },
    { gear: -1, measuredGear: 0, label: 'Reverse (-1)', shift: 'down' },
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
    fireEvent.click(screen.getByRole('button', { name: 'Start training' })); await flush();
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

it('arms a mapped controller detected during AI training and releases vJoy if it disconnects under human control', async () => {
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
    fireEvent.click(screen.getByRole('button', { name: 'Start training' })); await flush();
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

it('starts human driving without AI inputs, arms training without stealing control, and explicitly hands off', async () => {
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
    expect(screen.getByRole('button', { name: 'Start training' })).toBeDisabled();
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
    fireEvent.click(screen.getByRole('button', { name: 'Start training' })); await flush();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('Human');
    expect(screen.getByText('Human control • learning off')).toBeInTheDocument();
    expect(screen.getByText('Training armed')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Return to AI' })).toBeEnabled();
    device.axes.axis1 = 0.8;
    mockInput = { error: 'Capture disconnected.' };
    act(() => { jest.advanceTimersByTime(20); }); await flush();
    act(() => { jest.advanceTimersByTime(230); }); await flush();
    expect(screen.getByRole('button', { name: 'Return to AI' })).toBeDisabled();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('Human');
    expect(screen.getByText('Human control • learning off • Capture disconnected.')).toBeInTheDocument();
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith(expect.objectContaining({ throttle: 0.8, brake: 0.1, steering: 0 }));
    mockInput = { observation: { ...observation, capturedAt: Date.now(), measuredAt: Date.now() } };
    act(() => { jest.advanceTimersByTime(20); }); await flush();
    act(() => { jest.advanceTimersByTime(230); }); await flush();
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

const explorationDurationLabels = ['Throttle/brake', 'Steering', 'Direction'].map((control) => `${control} exploration duration (s)`);
const setSeconds = (input: HTMLElement, value: number) => {
    fireEvent.change(input, { target: { value: String(value) } });
    fireEvent.blur(input);
};

it('saves exploration with an untrained model, restores it on remount and resets its defaults', async () => {
    const view = await renderTraining();
    const panel = () => within(screen.getByRole('group', { name: 'Training exploration' }));
    let settings = panel();
    const mode = () => settings.getByRole('combobox', { name: 'Exploration mode' });
    expect(mode()).toHaveValue('mpc');
    expect(settings.queryByRole('button', { name: 'Random exploration' })).not.toBeInTheDocument();
    fireEvent.change(mode(), { target: { value: 'random' } });
    const labels = ['Throttle/brake exploration', 'Steering exploration'];
    const sliders = labels.map((name) => settings.getByLabelText(name));
    const gearSlider = () => settings.getByLabelText('Direction exploration');
    const gears = gearSlider();
    const speedLimit = () => settings.getByLabelText('Throttle exploration speed limit');
    const durations = explorationDurationLabels.map((name) => settings.getByLabelText(name));
    const defaultDurations = [0.5, 0.5, 0.1];
    const planInterval = () => settings.getByLabelText('New plan interval (s)');
    const randomToggle = () => settings.getByRole('button', { name: 'Random exploration' });
    const reverseGroup = () => settings.getByRole('group', { name: 'Reverse exploration' });
    const reverseToggle = () => within(reverseGroup()).getByRole('button', { name: 'Reverse exploration' });
    const reverseDuration = () => within(reverseGroup()).getByLabelText('Reverse duration (s)');
    const reverseSteering = () => within(reverseGroup()).getByLabelText('Reverse steering exploration');
    expect(randomToggle()).toHaveAttribute('aria-pressed', 'true');
    expect(reverseToggle()).toHaveAttribute('aria-pressed', 'false');
    expect(reverseDuration()).toBeDisabled();
    expect(reverseSteering()).toBeDisabled();
    expect(settings.queryByRole('button', { name: 'Maneuver exploration' })).not.toBeInTheDocument();
    expect(planInterval()).toHaveValue(2);
    durations.forEach((input, i) => expect(input).toHaveValue(defaultDurations[i]));
    sliders.forEach((slider) => expect(slider).toHaveValue('0.05'));
    expect(gears).toHaveValue('0.25');
    expect(speedLimit()).toHaveValue('400');
    fireEvent.change(speedLimit(), { target: { value: '120' } });
    expect(speedLimit()).toHaveAttribute('aria-valuetext', '120 km/h');
    fireEvent.change(sliders[0], { target: { value: '0.15' } });
    expect(sliders[1]).toHaveValue('0.05');
    fireEvent.change(sliders[1], { target: { value: '0.35' } });
    expect(sliders[0]).toHaveValue('0.15');
    const durationValues = [0.4, 2, 0.2];
    durations.forEach((input, i) => {
        setSeconds(input, durationValues[i]);
        durations.forEach((other, j) => expect(other).toHaveValue(j <= i ? durationValues[j] : defaultDurations[j]));
    });
    fireEvent.change(gears, { target: { value: '0.6' } });
    setSeconds(planInterval(), 0.75);
    fireEvent.click(randomToggle());
    expect(randomToggle()).toHaveAttribute('aria-pressed', 'false');
    expect(randomToggle()).toBeEnabled();
    expect(gears).toBeDisabled();
    expect(planInterval()).toBeEnabled();
    fireEvent.click(reverseToggle());
    expect(reverseToggle()).toHaveAttribute('aria-pressed', 'true');
    expect(reverseDuration()).toBeEnabled();
    expect(reverseSteering()).toBeEnabled();
    setSeconds(reverseDuration(), 2.4);
    fireEvent.change(reverseSteering(), { target: { value: '0.7' } });
    expect(sliders[1]).toHaveValue('0.35');
    fireEvent.click(randomToggle());
    expect(randomToggle()).toHaveAttribute('aria-pressed', 'true');
    expect(gears).toBeEnabled();
    expect(gears).toHaveValue('0.6');
    fireEvent.click(randomToggle());
    expect(gearSlider()).toBeDisabled();
    expect(reverseToggle()).toHaveAttribute('aria-pressed', 'true');
    expect(reverseDuration()).toHaveValue(2.4);
    expect(reverseSteering()).toHaveValue('0.7');
    fireEvent.click(reverseToggle());
    expect(reverseDuration()).toBeDisabled();
    expect(reverseSteering()).toBeDisabled();
    fireEvent.click(reverseToggle());
    expect(reverseDuration()).toBeEnabled();
    expect(reverseSteering()).toBeEnabled();
    setSeconds(reverseDuration(), 3.2);
    fireEvent.change(reverseSteering(), { target: { value: '0.45' } });
    expect(gearSlider()).toBeDisabled();
    expect(planInterval()).toBeEnabled();
    expect(speedLimit()).toBeEnabled();
    await flush();
    expect(JSON.parse(files.get(MODEL_PATH)!)).toMatchObject({ model: null,
        configuration: { learning: { explorationMode: 'random', randomExplorationEnabled: false, explorationPlanIntervalSeconds: 0.75,
            pedalExplorationSigma: 0.15, throttleExplorationSpeedLimitKmh: 120,
            steeringExplorationSigma: 0.35, shiftTemperature: 0.6, pedalExplorationUpdateHz: 2.5,
            steeringExplorationUpdateHz: 0.5, gearExplorationUpdateHz: 5,
            reverseExplorationEnabled: true, reverseExplorationDurationSeconds: 3.2, reverseSteeringExploration: 0.45 } } });
    view.unmount();
    await renderTraining();
    settings = panel();
    expect(mode()).toHaveValue('random');
    expect(randomToggle()).toHaveAttribute('aria-pressed', 'false');
    expect(reverseToggle()).toHaveAttribute('aria-pressed', 'true');
    expect(reverseDuration()).toHaveValue(3.2);
    expect(reverseSteering()).toHaveValue('0.45');
    expect(planInterval()).toHaveValue(0.75);
    labels.forEach((name, i) => expect(settings.getByLabelText(name)).toHaveValue(['0.15', '0.35'][i]));
    expect(gearSlider()).toHaveValue('0.6');
    expect(speedLimit()).toHaveValue('120');
    explorationDurationLabels.forEach((name, i) => expect(settings.getByLabelText(name)).toHaveValue(durationValues[i]));
    fireEvent.change(mode(), { target: { value: 'mpc' } });
    await flush();
    expect(settings.queryByRole('button', { name: 'Random exploration' })).not.toBeInTheDocument();
    expect(JSON.parse(files.get(MODEL_PATH)!).configuration.learning).toMatchObject({ explorationMode: 'mpc', randomExplorationEnabled: false });
    fireEvent.change(mode(), { target: { value: 'random' } });
    expect(randomToggle()).toHaveAttribute('aria-pressed', 'false');
    fireEvent.click(settings.getByRole('button', { name: 'Reset exploration' })); await flush();
    expect(mode()).toHaveValue('mpc');
    expect(settings.queryByRole('button', { name: 'Random exploration' })).not.toBeInTheDocument();
    expect(reverseToggle()).toHaveAttribute('aria-pressed', 'false');
    expect(reverseDuration()).toHaveValue(1.5);
    expect(reverseSteering()).toHaveValue('0.5');
    expect(planInterval()).toHaveValue(2);
    expect(speedLimit()).toHaveValue('400');
    expect(JSON.parse(files.get(MODEL_PATH)!).configuration.learning).toMatchObject({ pedalExplorationSigma: 0.05, throttleExplorationSpeedLimitKmh: 400,
        explorationMode: 'mpc', randomExplorationEnabled: true, explorationPlanIntervalSeconds: 2,
        steeringExplorationSigma: 0.05, shiftTemperature: 0.25,
        pedalExplorationUpdateHz: 2, steeringExplorationUpdateHz: 2, gearExplorationUpdateHz: 10 });
    fireEvent.change(screen.getByLabelText('AI observation input source'), { target: { value: 'recorded' } });
    await flush();
    expect(screen.queryByRole('group', { name: 'Training exploration' })).not.toBeInTheDocument();
    expect(screen.queryByRole('group', { name: 'Model predictive control (MPC)' })).not.toBeInTheDocument();
});

it.each([true, false])('loads exploration into the GPU and locks it for the run without changing weights (training=%s)', async (train) => {
    const { observation } = trainingFixture(Date.now()), config = cloneConfig();
    config.network.hiddenUnits = 2;
    config.network.cameraProjectionUnits = 2;

    config.learning.explorationMode = 'random';
    config.learning.pedalExplorationSigma = 0.12;
    config.learning.steeringExplorationSigma = 0.14;
    config.learning.shiftTemperature = 0.4;
    config.learning.pedalExplorationUpdateHz = 1;
    config.learning.steeringExplorationUpdateHz = 2;
    config.learning.gearExplorationUpdateHz = 3;
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision(config)).checkpoint();
    checkpoint.model.steps = 7;
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    mockInput = { observation };
    const decide = jest.spyOn(DrivingPolicy.prototype, 'decideAsync');
    await renderTraining();
    const sliders = ['Throttle/brake exploration', 'Steering exploration']
        .map((name) => screen.getByRole('slider', { name }));
    const gears = screen.getByRole('slider', { name: 'Direction exploration' });
    const mode = screen.getByRole('combobox', { name: 'Exploration mode' });
    const durations = explorationDurationLabels.map((name) => screen.getByRole('spinbutton', { name }));
    const planInterval = screen.getByRole('spinbutton', { name: 'New plan interval (s)' });
    const randomToggle = screen.getByRole('button', { name: 'Random exploration' });
    durations.forEach((input, i) => expect(input).toHaveValue([1, 0.5, 0.333333][i]));
    sliders.forEach((slider, i) => expect(slider).toHaveValue(['0.12', '0.14'][i]));
    expect(gears).toHaveValue('0.4');
    sliders.forEach((slider, i) => fireEvent.change(slider, { target: { value: ['0.2', '0.4'][i] } }));
    durations.forEach((input, i) => setSeconds(input, [0.25, 0.4, 0.5][i]));
    setSeconds(planInterval, 0.8);
    fireEvent.change(gears, { target: { value: '0.7' } }); await flush();
    expect(JSON.parse(files.get(MODEL_PATH)!).model).toEqual(checkpoint.model);
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    const startLabel = train ? 'Start training' : 'Run trained model';
    fireEvent.click(screen.getByRole('button', { name: startLabel }));
    sliders.forEach((slider) => expect(slider).toBeDisabled());
    expect(gears).toBeDisabled();
    expect(mode).toBeDisabled();
    [...durations, randomToggle, planInterval].forEach((control) => expect(control).toBeDisabled());
    await flush();
    expect(DrivingGpuModel.create).toHaveBeenLastCalledWith(expect.objectContaining({
        learning: expect.objectContaining({ explorationMode: 'random', pedalExplorationSigma: 0.2,
            steeringExplorationSigma: 0.4, shiftTemperature: 0.7, pedalExplorationUpdateHz: 4,
            steeringExplorationUpdateHz: 2.5, gearExplorationUpdateHz: 2, explorationPlanIntervalSeconds: 0.8 }),
    }), checkpoint.model);
    expect(decide).toHaveBeenCalledWith(expect.anything(), train, { max: 1 },
        { throttleLimited: false, currentGear: observation.gear });
    sliders.forEach((slider) => expect(slider).toBeDisabled());
    expect(gears).toBeDisabled();
    [...durations, randomToggle, planInterval].forEach((control) => expect(control).toBeDisabled());
    expect(screen.getByRole('button', { name: 'Reset exploration' })).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    sliders.forEach((slider) => expect(slider).toBeEnabled());
    expect(gears).toBeEnabled();
    [...durations, randomToggle, planInterval].forEach((control) => expect(control).toBeEnabled());
    setSeconds(durations[2], 2);
    fireEvent.change(sliders[0], { target: { value: '0.08' } });
    fireEvent.click(randomToggle);
    fireEvent.change(mode, { target: { value: 'mpc' } }); await flush();
    fireEvent.click(screen.getByRole('button', { name: startLabel })); await flush();
    expect(mode).toBeDisabled();
    expect(screen.queryByRole('button', { name: 'Random exploration' })).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Reverse exploration' })).toBeDisabled();
    expect(DrivingGpuModel.create).toHaveBeenCalledTimes(2);
    expect(DrivingGpuModel.create).toHaveBeenLastCalledWith(expect.objectContaining({
        learning: expect.objectContaining({ explorationMode: 'mpc', randomExplorationEnabled: false, pedalExplorationSigma: 0.08,
            steeringExplorationSigma: 0.4, shiftTemperature: 0.7, pedalExplorationUpdateHz: 4,
            steeringExplorationUpdateHz: 2.5, gearExplorationUpdateHz: 0.5, explorationPlanIntervalSeconds: 0.8 }),
    }), checkpoint.model);
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
});

it('keeps exploration disabled until a model file is selected', async () => {
    selectedFile = null;
    await renderTraining();
    expect(screen.getByRole('combobox', { name: 'Exploration mode' })).toBeDisabled();
    expect(screen.getByRole('spinbutton', { name: 'New plan interval (s)' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Reverse exploration' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Reset exploration' })).toBeDisabled();
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
});

it('plays later MPC training steps before the selected new-plan interval', async () => {
    const { observation } = trainingFixture(Date.now());
    const config = cloneConfig();
    config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;

    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision(config)).checkpoint();
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    mockInput = { observation };
    jest.spyOn(DrivingDynamicsModel.prototype, 'ready', 'get').mockReturnValue(true);
    const plan = jest.spyOn(DrivingDynamicsModel.prototype, 'planTrainingAsync').mockImplementation(async (_input, steps) =>
        steps.map(({ action }, index) => ({ ...action, steering: Math.min(index * 0.2, 1), gear: 1 })));

    await renderTraining();
    fireEvent.change(screen.getByRole('combobox', { name: 'Exploration mode' }), { target: { value: 'mpc' } });
    setSeconds(screen.getByRole('spinbutton', { name: 'New plan interval (s)' }), 0.3); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Start training' })); await flush();
    expect(plan).toHaveBeenCalledTimes(1);

    const advance = async () => {
        const next = Date.now() + 100;
        mockInput = { observation: { ...observation, capturedAt: next, measuredAt: next } };
        act(() => { jest.advanceTimersByTime(100); }); await flush();
    };
    await advance();
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith(expect.objectContaining({ steering: 0.2 }));
    await advance();
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith(expect.objectContaining({ steering: 0.4 }));
    expect(plan).toHaveBeenCalledTimes(1);
    await advance();
    expect(plan).toHaveBeenCalledTimes(2);
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
});

it('saves the plan difference tolerance and uses it when running the trained model', async () => {
    const { observation } = trainingFixture(Date.now()), config = cloneConfig();
    config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;

    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision(config)).checkpoint();
    checkpoint.model.steps = 7;
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    mockInput = { observation };
    const start = jest.spyOn(DrivingTrainingLoop.prototype, 'start');
    const tolerance = () => screen.getByRole('spinbutton', { name: 'Plan difference tolerance' });

    const view = await renderTraining();
    expect(tolerance()).toHaveValue(0);
    fireEvent.change(tolerance(), { target: { value: '0.25' } });
    fireEvent.blur(tolerance()); await flush();
    const saved = JSON.parse(files.get(MODEL_PATH)!);
    expect(saved.configuration.runtime.inferencePlanTolerance).toBe(0.25);
    expect(saved.model).toEqual(checkpoint.model);

    view.unmount();
    await renderTraining();
    expect(tolerance()).toHaveValue(0.25);
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
    expect(start).toHaveBeenCalledWith(expect.objectContaining({ configuration: expect.objectContaining({
        runtime: expect.objectContaining({ inferencePlanTolerance: 0.25 }),
    }) }), false, undefined);
    expect(tolerance()).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    expect(tolerance()).toBeEnabled();
});

it('persists the aggression setting, restores it on remount and resets to reference', async () => {
    const view = await renderTraining();
    const slider = screen.getByRole('slider', { name: 'Driving aggression' });
    expect(slider).toHaveValue('50');
    expect(slider).toHaveAttribute('min', '0');
    expect(slider).toHaveAttribute('max', '100');
    fireEvent.change(slider, { target: { value: '0' } }); await flush();
    expect(screen.getByText(/Uses the same speed targets as Live Phrases/)).toHaveTextContent('100% braking adjustment');
    expect(JSON.parse(files.get(MODEL_PATH)!).configuration.aggression).toBe(0);
    view.unmount();
    await renderTraining();
    expect(screen.getByRole('slider', { name: 'Driving aggression' })).toHaveValue('0');
    fireEvent.click(screen.getByRole('button', { name: 'Reset to reference' })); await flush();
    expect(screen.getByRole('slider', { name: 'Driving aggression' })).toHaveValue('50');
    expect(JSON.parse(files.get(MODEL_PATH)!).configuration.aggression).toBe(50);
});

it.each(['null', '"100"', '-1', '101', 'invalid'])('uses reference aggression when the saved setting is invalid: %s', async (value) => {
    localStorage.setItem('acla.self-driving.aggression', value);
    await renderTraining();
    expect(screen.getByRole('slider', { name: 'Driving aggression' })).toHaveValue('50');
});

it.each([true, false])('uses Live Map’s speed targets and applies slider changes during training=%s', async (train) => {
    const referenceLap = referenceLapFixture();
    let fixture = trainingFixture(Date.now(), 50, referenceLap);
    const map = { getReferenceLap: () => referenceLap };
    jest.spyOn(LiveDrivingVisionReader.prototype, 'read').mockImplementation(() => screenFrame(fixture));
    mockFindComponentRef.mockImplementation((name) => name === 'visualization:live-trajectory-map' ? { current: map } : null);
    mockRead.mockImplementation((_live, detected, lap, aggression) =>
        jest.requireActual('./driving-observation').readDrivingObservation(fixture.live, detected, lap, aggression, Date.now(), undefined, fixture.circuitMap));
    const config = cloneConfig();

    config.network.cameraProjectionUnits = 8;
    const checkpoint = new DrivingPolicy(fixture.observation.context, fixture.observation.features.length, Math.random, withFixtureVision(config)).checkpoint();
    checkpoint.model.steps = 10;
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    act(() => { jest.advanceTimersByTime(250); });
    const slider = screen.getByRole('slider', { name: 'Driving aggression' });
    fireEvent.change(slider, { target: { value: '0' } });
    fireEvent.click(screen.getByRole('button', { name: train ? 'Start training' : 'Run trained model' })); await flush();
    expect(slider).toBeEnabled();
    const sampledAtStart = mockRead.mock.calls.length;
    fireEvent.change(slider, { target: { value: '100' } });
    expect(mockRead).toHaveBeenCalledTimes(sampledAtStart);
    // The loop samples the changed setting; the panel then displays that sample.
    act(() => { jest.advanceTimersByTime(20); }); await flush();
    act(() => { jest.advanceTimersByTime(230); }); await flush();
    expect(mockRead).toHaveBeenLastCalledWith(expect.anything(), screenFrame(fixture), referenceLap, 100, expect.any(Number), expect.objectContaining({ aggression: 100 }), null);
    expect(screen.queryByRole('table', { name: 'Live pedals · current aggression' })).not.toBeInTheDocument();
    expect(getDefinition('Reference speed')).toHaveTextContent('100.0 km/h');
    expect(getDefinition('Aggression target speed')).toHaveTextContent('150.0 km/h');
    expect(screen.getByText(/Raises reference speed by 50%/)).toBeInTheDocument();
    expect(screen.queryByText('Reference error')).not.toBeInTheDocument();
    expect(screen.queryByText('Reference pedal reward')).not.toBeInTheDocument();
    expect(screen.queryByText('Drive fast')).not.toBeInTheDocument();
    expect(screen.queryByText('Penalize instability')).not.toBeInTheDocument();
    expect(screen.getByText('Acceleration / deceleration')).toBeInTheDocument();
    expect(getDefinition('Normalized position progress').textContent).toBe('0');
    expect(screen.queryByText('Drive toward the reference line')).not.toBeInTheDocument();
    fixture = trainingFixture(Date.now(), 50, referenceLap);
    fixture.live.currentTelemetry.Graphics_normalized_car_position = 0.252;
    act(() => { jest.advanceTimersByTime(100); }); await flush();
    expect(screen.getByText(/Last scored at aggression 0/)).toBeInTheDocument();
    expect(Number(getDefinition('Acceleration / deceleration').textContent)).toBeLessThan(0);
    const progress = Number(getDefinition('Normalized position progress').textContent);
    expect(progress).toBeGreaterThan(0);
    expect(screen.queryByText('Follow the reference line')).not.toBeInTheDocument();
    expect(screen.queryByText('Drive toward the reference line')).not.toBeInTheDocument();
    act(() => { jest.advanceTimersByTime(100); }); await flush();
    fixture = trainingFixture(Date.now(), 50, referenceLap);
    fixture.live.currentTelemetry.Graphics_normalized_car_position = 0.252;
    fixture.live.currentTelemetry.Physics_speed_kmh = 0.5;
    act(() => { jest.advanceTimersByTime(100); }); await flush();
    expect(Number(getDefinition('Normalized position progress').textContent)).toBeLessThan(0);
    fireEvent.click(screen.getByRole('button', { name: 'Reset to reference' }));
    expect(slider).toHaveValue('50');
    expect(screen.getByText(/Reference uses the recorded speed targets/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Stop' })).toBeEnabled();
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    const saved = JSON.parse(files.get(MODEL_PATH)!);
    if (train) expect(saved.model.steps).toBeGreaterThan(10);
    else expect(saved.model).toEqual(checkpoint.model);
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
    fireEvent.change(screen.getByRole('slider', { name: 'Driving aggression' }), { target: { value: '80' } }); await flush();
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

it('reloads JSON weights, aggression and plan timing every time evaluation starts', async () => {
    const { observation } = trainingFixture(Date.now());
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision()).checkpoint();
    checkpoint.model.steps = 10;
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    mockInput = { observation };
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    for (const pedalBias of [1, -1]) {
        // Simulate an updated JSON between runs without remounting the page.
        checkpoint.configuration.aggression = 50 + pedalBias * 30;
        checkpoint.configuration.actions.planTimesSeconds = [0, 0.4];
        checkpoint.model.outputWeights = checkpoint.model.outputWeights.slice(0, drivingPlanOutputCount(checkpoint.configuration));
        checkpoint.model.sac.logStds = checkpoint.model.sac.logStds.slice(0, checkpoint.configuration.actions.planTimesSeconds.length * 2);
        checkpoint.model.outputWeights.forEach((row) => row.fill(0));
        setCheckpointTargetGear(checkpoint, 1);
        checkpoint.model.outputWeights[0][checkpoint.configuration.network.hiddenUnits] = pedalBias;
        files.set(MODEL_PATH, JSON.stringify(checkpoint));
        fireEvent.click(screen.getByRole('button', { name: 'Run trained model' })); await flush();
        expect(window.virtualController!.apply).toHaveBeenLastCalledWith(expect.objectContaining({
            throttle: Math.max(0, Math.tanh(pedalBias)), brake: Math.max(0, -Math.tanh(pedalBias)),
        }));
        expect(screen.getByRole('slider', { name: 'Driving aggression' })).toHaveValue(String(50 + pedalBias * 30));
        const plan = within(screen.getByRole('table', { name: 'Planned driving actions' }));
        expect(plan.getAllByRole('row')).toHaveLength(3);
        expect(plan.getByRole('columnheader', { name: 'Throttle/brake' })).toBeVisible();
        expect(within(plan.getAllByRole('row')[1]).getAllByRole('cell').map((cell) => cell.textContent))
            .toEqual([Math.tanh(pedalBias).toFixed(3), '0.000', 'Forward (1)', '0.0', '0.00 / 0.00 / 0.00']);
        fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
        expect(JSON.parse(files.get(MODEL_PATH)!)).toEqual(checkpoint);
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
    expect(screen.getByRole('slider', { name: 'Driving aggression' })).toHaveValue('80');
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
        fireEvent.click(screen.getByRole('button', { name: 'Start training' })); await flush();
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
    expect(screen.getByRole('alert')).toHaveTextContent(/Choose New model to train with multilayer Track Vision/);
    expect(screen.getByRole('button', { name: 'Start training' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Run trained model' })).toBeDisabled();
    view.unmount();
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
    expect(files.get(MODEL_PATH)).toBe(oldModel);
});

it('discards browser models and requires a chosen file before training', async () => {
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
    expect(screen.getByRole('button', { name: 'Start training' })).toBeDisabled();
    expect(window.drivingModelFiles!.write).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'New model' })); await flush();
    expect(window.drivingModelFiles!.choose).toHaveBeenCalledWith('new');
    expect(screen.getByText(MODEL_PATH)).toBeInTheDocument();
    expect(JSON.parse(files.get(MODEL_PATH)!)).toEqual(emptyTrainingDocument());
    expect(screen.getByRole('button', { name: 'Start training' })).toBeEnabled();
    fireEvent.click(screen.getByRole('button', { name: 'Start training' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    expect(JSON.parse(files.get(MODEL_PATH)!).model.steps).toBe(0);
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
    fireEvent.change(screen.getByRole('slider', { name: 'Driving aggression' }), { target: { value: '80' } }); await flush();
    expect(screen.getByRole('alert')).toHaveTextContent(`Could not save model to ${MODEL_PATH}. Disk full`);
    expect(screen.getByText(/Model not saved/)).toBeInTheDocument();
    expect(JSON.parse(files.get(MODEL_PATH)!).configuration.aggression).toBe(50);
    fireEvent.click(screen.getByRole('button', { name: 'Start training' })); await flush();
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
    fireEvent.click(screen.getByRole('button', { name: 'Start training' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    finish(files.get(MODEL_PATH)!); await flush();
    expect(DrivingPolicy.prototype.initializeGpu).not.toHaveBeenCalled();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('No driver');
});

it.each([0, 49])('automatically saves when a completed consequence window reaches the save interval (initial steps=%s)', async (initialSteps) => {
    jest.spyOn(Math, 'random').mockReturnValue(0.1);
    const observation = trainingFixture(Date.now()).observation;
    const config = cloneConfig();

    config.network.cameraProjectionUnits = 8;
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision(config)).checkpoint();
    checkpoint.model.steps = initialSteps;
    checkpoint.configuration.runtime.saveEverySteps = initialSteps ? 50 : 1;
    checkpoint.configuration.learning.sequenceSeconds = 0.3;
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    mockInput = { observation };
    await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Start training' })); await flush();
    (window.drivingModelFiles!.write as jest.Mock).mockClear();
    const advance = async () => {
        act(() => {
            jest.advanceTimersByTime(100);
            mockInput = { observation: { ...observation, capturedAt: Date.now(), measuredAt: Date.now() } };
        });
        await flush();
    };
    await advance(); await advance(); await advance(); await advance();
    const saved = JSON.parse(files.get(MODEL_PATH)!);
    expect(saved.model.steps).toBeGreaterThan(initialSteps);
    expect(saved.model.steps).toBeGreaterThanOrEqual(checkpoint.configuration.runtime.saveEverySteps);
    expect(saved.model.gruWeights).not.toEqual(checkpoint.model.gruWeights);
    expect(window.drivingModelFiles!.write).toHaveBeenCalledWith(MODEL_PATH, expect.any(String));
    expect(screen.getByRole('button', { name: 'Stop' })).toBeEnabled();
    expect(localStorage.getItem('acla.self-driving.model')).toBeNull();
});

it('autosaves live dynamics-only training with the SAC checkpoint frozen', async () => {
    const { observation } = trainingFixture(Date.now());
    const config = cloneConfig();
    config.network.hiddenUnits = 3;

    config.network.cameraProjectionUnits = 2;
    config.runtime.saveEverySteps = 1;
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision(config)).checkpoint();
    checkpoint.model.steps = 7;
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    mockInput = { observation };
    await renderTraining();
    const mpc = within(screen.getByRole('group', { name: 'Model predictive control (MPC)' }));
    expect(mpc.getByLabelText('MPC readiness')).toHaveTextContent('Warmup · 0 of 64 samples');
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(mpc.getByRole('button', { name: 'Train dynamics only' })); await flush();
    (window.drivingModelFiles!.write as jest.Mock).mockClear();

    for (let i = 0; i < 3; i++) {
        const next = Date.now() + 100;
        mockInput = { observation: { ...observation, capturedAt: next, measuredAt: next } };
        act(() => { jest.advanceTimersByTime(100); }); await flush();
    }

    expect(window.drivingModelFiles!.write).toHaveBeenCalled();
    const { dynamics, ...sacCheckpoint } = JSON.parse(files.get(MODEL_PATH)!).model;
    expect(dynamics.steps).toBeGreaterThan(0);
    expect(mpc.getByLabelText('MPC readiness')).toHaveTextContent(`Warmup · ${dynamics.steps} of 64 samples`);
    expect(sacCheckpoint).toEqual(checkpoint.model);
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
});

it.each([false, true])('saves the final partial training window after Stop releases the wheel (remount=%s)', async (remount) => {
    const { observation } = trainingFixture(Date.now());
    const config = cloneConfig();
    config.network.hiddenUnits = 3;

    config.network.cameraProjectionUnits = 8;
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision(config)).checkpoint();
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    mockInput = { observation };
    const view = await renderTraining();
    fireEvent.click(screen.getByRole('button', { name: 'Connect wheel' })); await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Start training' })); await flush();
    const next = Date.now() + 100;
    mockInput = { observation: { ...observation, capturedAt: next, measuredAt: next } };
    act(() => { jest.advanceTimersByTime(100); }); await flush();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    let finishUpdate!: () => void;
    jest.mocked(gpu.finishTraining).mockImplementationOnce(() => new Promise<void>((resolve) => { finishUpdate = resolve; }));
    fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await flush();
    expect(window.virtualController!.apply).toHaveBeenLastCalledWith({ throttle: 0, brake: 0, steering: 0 });
    expect(screen.getByText('Finishing training…')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Start training' })).toBeDisabled();
    if (remount) {
        view.unmount();
        await renderTraining();
        expect(screen.getByRole('button', { name: 'Open model' })).toBeDisabled();
    }
    expect(JSON.parse(files.get(MODEL_PATH)!).model.steps).toBe(0);
    finishUpdate(); await flush();
    const saved = JSON.parse(files.get(MODEL_PATH)!).model;
    expect(saved.steps).toBeGreaterThan(0);
    expect(saved.gruWeights).not.toEqual(checkpoint.model.gruWeights);
    expect(screen.getByRole('button', { name: 'Open model' })).toBeEnabled();
    expect(screen.getByLabelText('Current control owner')).toHaveTextContent('No driver');
    if (!remount) expect(screen.getByText('Training finished. Controller released.')).toBeInTheDocument();
});

it('waits for a departing page’s GPU checkpoint before reopening the file', async () => {
    const { observation } = trainingFixture();
    const config = cloneConfig();
    config.network.hiddenUnits = 3;

    config.network.cameraProjectionUnits = 8;
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, withFixtureVision(config)).checkpoint();
    checkpoint.model.steps = 10;
    files.set(MODEL_PATH, JSON.stringify(checkpoint));
    const view = await renderTraining();
    const updated = { ...checkpoint, model: { ...checkpoint.model, steps: 25 } };
    let finish!: (document: typeof checkpoint) => void;
    jest.spyOn(DrivingPolicy.prototype, 'checkpointAsync').mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
    view.unmount(); await flush();
    render(<AiDrivingTraining onOpenLiveSession={() => undefined} />); await flush();
    expect(within(screen.getByRole('region', { name: 'AI driver' })).queryByText('10', { selector: 'strong' })).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Open model' })).toBeDisabled();
    finish(updated); await flush();
    expect(screen.getByText('25')).toBeInTheDocument();
    expect(JSON.parse(files.get(MODEL_PATH)!).model.steps).toBe(25);
});
