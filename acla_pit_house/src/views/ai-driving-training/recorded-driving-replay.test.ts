import { DrivingMemory } from './driving-memory';
import { cloneConfig, emptyRecordedSamplingWeights } from './driving-model-config';
import type { DrivingObservation } from './driving-observation';
import { assembleDrivingInput } from './driving-policy-input';
import { interpolateRecordedTrainingTargets, isConsecutiveRecordedObservation, recordedSampleWindows, trainRecordedEpochs,
    type RecordedEpochProgress } from './recorded-driving-replay';
import { parseRecordedDrivingSession, readRecordedDrivingObservation } from './recorded-driving-session';
import { trainingFixture } from './training-fixtures';

type Trainer = Parameters<typeof trainRecordedEpochs>[1];
type ReplayFrame = Parameters<typeof recordedSampleWindows>[0][number];
type ReplayOrigin = Extract<ReplayFrame, { replayRole: 'origin' }>;

function setupEpochs() {
    const configuration = cloneConfig();
    configuration.recordedBatchSize = 2;
    configuration.recordedEpochCount = 3;
    const policy = { configuration, steps: 0, predictRecordedPlanAsync: jest.fn() };
    const trainingSamples = 5;
    const trainEpoch = jest.fn<ReturnType<Trainer['trainEpoch']>, Parameters<Trainer['trainEpoch']>>(async (active, report) => {
        for (let batch = 1; batch <= 3 && active(); batch++) await report(batch);
    });
    return { policy, trainer: { trainingSamples, trainEpoch } };
}

it('waits for each recorded checkpoint before starting another epoch', async () => {
    const { policy, trainer } = setupEpochs();
    let signalFirstCheckpoint!: () => void;
    let releaseFirstCheckpoint!: () => void;
    const checkpointStarted = new Promise<void>(resolve => { signalFirstCheckpoint = resolve; });
    const checkpointWrite = new Promise<void>(resolve => { releaseFirstCheckpoint = resolve; });
    const onCheckpoint = jest.fn(async ({ epoch }: RecordedEpochProgress) => {
        if (epoch === 1) {
            signalFirstCheckpoint();
            await checkpointWrite;
        }
    });
    const onProgress = jest.fn();
    const training = trainRecordedEpochs(policy, trainer, undefined, { onProgress, onCheckpoint });

    await checkpointStarted;
    expect(trainer.trainEpoch).toHaveBeenCalledTimes(1);
    releaseFirstCheckpoint();
    await training;

    expect(trainer.trainEpoch).toHaveBeenCalledTimes(3);
    expect(policy.predictRecordedPlanAsync).not.toHaveBeenCalled();
    expect(onCheckpoint.mock.calls.map(([checkpoint]) => checkpoint)).toEqual([1, 2, 3].map(epoch => ({
        epoch, totalEpochs: 3, totalBatches: 3, completedBatches: 3, phase: 'complete',
    })));
    expect(onProgress.mock.calls.map(([status]) => [status.epoch, status.completedBatches, status.phase])).toEqual(
        [1, 2, 3].flatMap(epoch => [
            [epoch, 0, 'training'], [epoch, 1, 'training'], [epoch, 2, 'training'],
            [epoch, 3, 'training'], [epoch, 3, 'complete'],
        ]),
    );
});

it('keeps the previous checkpoint when training is cancelled during a later epoch', async () => {
    const { policy, trainer } = setupEpochs();
    let active = true;
    const onProgress = jest.fn((status: RecordedEpochProgress) => {
        if (status.epoch === 2 && status.completedBatches === 1) active = false;
    });
    const onCheckpoint = jest.fn();

    await trainRecordedEpochs(policy, trainer, () => active, { onProgress, onCheckpoint });

    expect(trainer.trainEpoch).toHaveBeenCalledTimes(2);
    expect(onCheckpoint).toHaveBeenCalledTimes(1);
    expect(onCheckpoint).toHaveBeenCalledWith(expect.objectContaining({ epoch: 1, phase: 'complete' }));
    expect(onProgress).toHaveBeenLastCalledWith(expect.objectContaining({ epoch: 2, completedBatches: 1, phase: 'training' }));
});

it('checks for usable training samples and bounds the learning update count before a training run', async () => {
    const { policy, trainer } = setupEpochs();
    await expect(trainRecordedEpochs(policy, { ...trainer, trainingSamples: 0 })).rejects.toThrow(/consecutive aligned controls/);
    policy.steps = Number.MAX_SAFE_INTEGER - 1;
    await expect(trainRecordedEpochs(policy, trainer)).rejects.toThrow(/maximum learning step count/);
    expect(trainer.trainEpoch).not.toHaveBeenCalled();
});

it('skips a cancelled run and refuses to checkpoint an incomplete active epoch', async () => {
    const { policy, trainer } = setupEpochs();
    const onCheckpoint = jest.fn();
    await trainRecordedEpochs(policy, trainer, () => false, { onCheckpoint });
    expect(trainer.trainEpoch).not.toHaveBeenCalled();
    trainer.trainEpoch.mockImplementationOnce(async (_active, report) => { await report(1); });
    await expect(trainRecordedEpochs(policy, trainer, undefined, { onCheckpoint })).rejects.toThrow(/Could not finish/);
    expect(onCheckpoint).not.toHaveBeenCalled();
});

it('stops during the first epoch without checkpointing', async () => {
    const { policy, trainer } = setupEpochs();
    let active = true;
    const onCheckpoint = jest.fn();
    await trainRecordedEpochs(policy, trainer, () => active, {
        onProgress: ({ completedBatches }) => { if (completedBatches === 1) active = false; },
        onCheckpoint,
    });
    expect(trainer.trainEpoch).toHaveBeenCalledTimes(1);
    expect(onCheckpoint).not.toHaveBeenCalled();
});

function timedObservations() {
    const { observation } = trainingFixture();
    return (at: number, overrides: Partial<DrivingObservation> = {}): DrivingObservation =>
        ({ ...observation, capturedAt: at, measuredAt: at, normalizedPosition: 0.25, ...overrides });
}

function replayOrigins() {
    const observationAt = timedObservations();
    return (index: number, patch: Partial<Omit<ReplayOrigin, 'observation' | 'replayRole'>> = {}): ReplayOrigin => ({
        observation: observationAt(1000 + index * 100), consecutive: index !== 0, replayRole: 'origin',
        historyStart: index >= 3 ? index - 3 : null, ...patch,
    });
}

it('smooths only missing training ticks using the measured clock and wraps lap progress', () => {
    const frame = timedObservations();
    const from = frame(975, { normalizedPosition: 0.98, gear: 3, controls: { throttle: 1, brake: 0, steering: -1 },
        speed: 100, localVelocity: [1, 20, -2] });
    const to = frame(1375, { normalizedPosition: 0.02, gear: 4, controls: { throttle: 0.8, brake: 1, steering: 1 },
        speed: 60, localVelocity: [-1, 10, 2] });
    const targets = interpolateRecordedTrainingTargets({ observation: from, sampleSeconds: 1 },
        { observation: to, sampleSeconds: 1.4 }, cloneConfig());

    expect(targets).toHaveLength(3);
    targets!.forEach(({ sampleSeconds, observation }, index) => {
        const at = 1100 + index * 100;
        const t = (at - 975) / 400;
        const weight = t * t * (3 - 2 * t);
        expect(sampleSeconds).toBeCloseTo(at / 1000);
        expect(observation.measuredAt).toBeCloseTo(at);
        expect(observation.capturedAt).toBeCloseTo(at);
        expect(observation.centerlineKey).toBe(from.centerlineKey);
        expect(observation.normalizedPosition).toBeCloseTo((0.98 + 0.04 * t) % 1);
        expect(observation.gear).toBe(3);
        expect(observation.controls.steering).toBeCloseTo(2 * weight - 1);
        expect(observation.controls.throttle).toBeCloseTo(Math.max(0, 1 - 2 * weight));
        expect(observation.controls.brake).toBeCloseTo(Math.max(0, 2 * weight - 1));
        expect(observation.speed).toBeCloseTo(100 - 40 * weight);
        [1 - 2 * weight, 20 - 10 * weight, 4 * weight - 2].forEach((value, axis) =>
            expect(observation.localVelocity[axis]).toBeCloseTo(value));
    });
});

it('requires a bounded, continuous pair and never extrapolates a training target', () => {
    const frame = timedObservations();
    const config = cloneConfig();
    config.runtime.maxTransitionSeconds = 0.4;
    const from = { observation: frame(1000), sampleSeconds: 1 };
    const fill = (observation: DrivingObservation, sampleSeconds = 1.4) =>
        interpolateRecordedTrainingTargets(from, { observation, sampleSeconds }, config);
    expect(fill(frame(1400))).toHaveLength(3);
    expect(fill(frame(1401))).toBeNull();
    expect(fill(frame(1400, { normalizedPosition: 0.6 }))).toBeNull();
    expect(fill(frame(1400, { session: 'new session' }))).toBeNull();
    expect(fill(frame(1400, { centerlineKey: 'different-map' }))).toBeNull();
    expect(fill(frame(1400, { gearAvailable: false }))).toBeNull();
    expect(fill(frame(1000))).toBeNull();
    expect(fill(frame(1290))).toBeNull();
    expect(fill(frame(1090), 1.1)).toEqual([]);
});

it('starts plans every 100 ms and aligns all measured steps despite frame timestamp jitter', () => {
    const observationAt = timedObservations();
    const clipStartSeconds = 0.25;
    const clipEndSeconds = 6.35;
    const frames: ReplayFrame[] = Array.from({ length: 3 }, () => ({ replayRole: 'history' }));
    for (let position = 0; position <= 61; position++) {
        const sampleSeconds = clipStartSeconds + position / 10;
        const videoSeconds = sampleSeconds - (position % 2 ? 0.016 : 0.004);
        frames.push({
            replayRole: 'origin', observation: observationAt(videoSeconds * 1000), consecutive: position !== 0,
            historyStart: position, clipStartSeconds, clipEndSeconds, sampleSeconds, videoSeconds,
        });
    }

    const windows = recordedSampleWindows(frames, cloneConfig());

    expect(windows).toHaveLength(12);
    windows.forEach(({ index, startSeconds, endSeconds, historyStart, targets }, tick) => {
        expect(index).toBe(3 + tick);
        expect(startSeconds).toBeCloseTo(clipStartSeconds + tick / 10);
        expect(endSeconds - startSeconds).toBeCloseTo(5);
        expect(historyStart).toBe(index - 3);
        // The last window ends at the clip boundary, one measurement before the +5.1 s target.
        const length = tick === 11 ? 50 : 51;
        expect(targets).toEqual(Array.from({ length }, (_, step) => ({ step, index: index + step + 1 })));
    });
});

it('prepares one shorter window from the first usable history and stops at recording gaps', () => {
    const origin = replayOrigins();
    const frames = Array.from({ length: 25 }, (_, index) => origin(index, {
        consecutive: index !== 0 && index !== 18, clipStartSeconds: 0, clipEndSeconds: 2.4,
        sampleSeconds: index / 10, videoSeconds: index / 10,
    }));

    expect(recordedSampleWindows(frames, cloneConfig())).toEqual([{
        index: 3, historyStart: 0, startSeconds: 0.3, endSeconds: 1.7,
        targets: Array.from({ length: 14 }, (_, step) => ({ step, index: step + 4 })),
    }]);
});

it('retains a shorter sample when a missing clip-start capture leaves no full window', () => {
    const origin = replayOrigins();
    const frames = Array.from({ length: 50 }, (_, index) => origin(index + 1, {
        clipStartSeconds: 0, clipEndSeconds: 5, sampleSeconds: (index + 1) / 10,
        videoSeconds: (index + 1) / 10, historyStart: index < 3 ? null : index - 3,
    }));

    expect(recordedSampleWindows(frames, cloneConfig())).toEqual([expect.objectContaining({
        index: 3, startSeconds: 0.4, endSeconds: 5,
    })]);
});

it('prepares available targets within each clip even when one has zero training weight', () => {
    const origin = replayOrigins();
    const observationAt = timedObservations();
    const configuration = cloneConfig();
    configuration.actions.planTimesSeconds = [0, 0.1];
    configuration.recordedSamplingWeights = { ...emptyRecordedSamplingWeights(), Warmup: 100 };
    const frames: ReplayFrame[] = [0, 1, 2].map(() => ({ replayRole: 'history' }));
    frames.push(...[3, 4].map(index => origin(index, { clipLabel: 'Warmup', clipId: 'warmup' })));
    frames.push(...[5, 6, 7].map(() => ({ replayRole: 'history' } as const)));
    frames.push(...[8, 9].map(index => ({
        ...origin(index, { clipLabel: 'Switch lane left', clipId: 'lane-change' }),
        observation: observationAt(1500 + (index - 8) * 100),
    })));

    expect(recordedSampleWindows(frames, configuration)).toEqual([
        { index: 3, historyStart: 0, startSeconds: 1.3, endSeconds: 1.4, targets: [{ step: 0, index: 4 }] },
        { index: 8, historyStart: 5, startSeconds: 1.5, endSeconds: 1.6, targets: [{ step: 0, index: 9 }] },
    ]);
});

it.each([
    { change: 'a telemetry gap', before: {}, after: { capturedAt: 3000, measuredAt: 3000 } },
    { change: 'a capture gap above tolerance', before: {}, after: { capturedAt: 1301, measuredAt: 1301 } },
    { change: 'a session change', before: {}, after: { session: 'new-session' } },
    { change: 'a position jump', before: {}, after: { normalizedPosition: 0.55 } },
    { change: 'a repeated capture timestamp', before: {}, after: { capturedAt: 1100 } },
    { change: 'telemetry still at the prior frame', before: { measuredAt: 1050 }, after: { measuredAt: 1100 } },
])('breaks recorded alignment after $change', ({ before, after }) => {
    const frame = timedObservations();
    expect(isConsecutiveRecordedObservation(frame(1100, before), frame(1200, after), cloneConfig())).toBe(false);
});

it('requires the same centerline and accepts lap wrap and missing lap progress', () => {
    const frame = timedObservations();
    const configuration = cloneConfig();
    const before = frame(1100, { normalizedPosition: 0.99 });
    const next = frame(1300, { normalizedPosition: 0.01 });
    expect(isConsecutiveRecordedObservation(before, next, configuration)).toBe(true);
    expect(isConsecutiveRecordedObservation(before, { ...next, normalizedPosition: null }, configuration)).toBe(true);
    expect(isConsecutiveRecordedObservation(before, { ...next, centerlineKey: 'different-map' }, configuration)).toBe(false);
});

it('builds identical recorded model inputs when only the car’s XYZ coordinates change', () => {
    const config = cloneConfig();
    const { live, observation, circuitMap } = trainingFixture();
    config.segmentationLabels = [...observation.vision.classNames];
    const featuresAt = (x: number, y: number, z: number) => {
        const session = parseRecordedDrivingSession([0, 0.1].map(time => JSON.stringify({ ...live.currentTelemetry,
            Graphics_analyst_session_time: time, Graphics_car_coordinates: Array(60).fill({ x, y, z }),
        })).join('\n'), 'acc');
        const memory = new DrivingMemory(config);
        const inputs = session.rows.map(row => memory.encode(readRecordedDrivingObservation(session, row,
            observation.vision, circuitMap, 50, config).observation!));
        return assembleDrivingInput(inputs[1], config).features;
    };
    expect(featuresAt(500000, -375, 17)).toEqual(featuresAt(-123, 4, 98700));
});
