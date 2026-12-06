import { RecordedDrivingReplay, type RecordedEpochProgress } from './recorded-driving-replay';
import { cloneConfig, emptyRecordedSamplingWeights } from './driving-model-config';
import type { DrivingPolicy, PlannedAction, PlannedActionTarget, RecordedPlanTarget } from './driving-policy';
import type { DrivingObservation } from './driving-observation';
import { DrivingMemory, type DrivingPolicyInput } from './driving-memory';
import { assembleDrivingInput } from './driving-policy-input';
import { parseRecordedDrivingSession, readRecordedDrivingObservation } from './recorded-driving-session';
import { referenceLapFixture, trainingFixture } from './training-fixtures';

beforeEach(() => { jest.spyOn(Math, 'random').mockReturnValue(0.999); });
afterEach(() => { jest.restoreAllMocks(); });

function setup(train = true, batchSize = 2, epochCount = 1, batchesPerEpoch = 1) {
    const configuration = cloneConfig();
    configuration.recordedBatchSize = batchSize;
    configuration.recordedEpochCount = epochCount;
    configuration.recordedBatchesPerEpoch = batchesPerEpoch;
    configuration.memory.windowMs = 300;
    configuration.memory.intervalMs = 100;
    configuration.memory.features = ['speed', 'vision'];
    configuration.actions.planTimesSeconds = [0, 0.1, 0.2, 0.3];
    const learnRecordedPlanAsync = jest.fn(async (_input: DrivingPolicyInput, _targets: PlannedActionTarget[]) => undefined);
    const fake = {
        configuration, planTimes: configuration.actions.planTimesSeconds, steps: 0,
        matches: jest.fn(() => true),
        trainBatchAsync: jest.fn(async (run: () => Promise<void>) => run()),
        learnRecordedPlanAsync,
        learnRecordedBatchAsync: jest.fn(async (batch: readonly RecordedPlanTarget[], active: () => boolean) => {
            if (!active()) return false;
            for (const { input, targets } of batch) await learnRecordedPlanAsync(input, targets);
            fake.steps += batch.length;
            return true;
        }),
        predictRecordedPlanAsync: jest.fn(async (_input: DrivingPolicyInput) => configuration.actions.planTimesSeconds.map(timeSeconds =>
            ({ timeSeconds, action: { pedal: 0.5, steering: 0.2, gear: 3 } }))),
        decideAsync: jest.fn(),
    };
    const replay = new RecordedDrivingReplay(fake as unknown as DrivingPolicy, train);
    const lap = referenceLapFixture();
    const frame = (at: number, overrides: Partial<DrivingObservation> = {}): DrivingObservation => ({
        ...trainingFixture(at, 50, lap).observation, ...overrides,
    });
    const validation = async (targetReplay = replay) => {
        await targetReplay.consume({ observation: frame(50000) }, undefined, undefined, undefined, 'validation');
        await targetReplay.consume({ observation: frame(50100) }, undefined, undefined, undefined, 'validation');
    };
    const finish = async (targetReplay = replay) => { await validation(targetReplay); await targetReplay.finish(); };
    const learned = () => [...fake.learnRecordedPlanAsync.mock.calls].sort(([a], [b]) => a.recurrent!.capturedAt - b.recurrent!.capturedAt);
    return { fake, replay, frame, validation, finish, learned };
}

it.each([1, 3])('runs %i epochs of full replay batches and evaluates the fixed holdout after each one', async (epochCount) => {
    const batchesPerEpoch = 3;
    const batchSize = 4;
    const { fake, replay, frame, validation } = setup(true, batchSize, epochCount, batchesPerEpoch);
    for (let index = 0; index < 4; index++) {
        await replay.consume({ observation: frame(3000 + index * 100) });
    }
    expect(fake.learnRecordedBatchAsync).not.toHaveBeenCalled();

    await validation();
    const progress = jest.fn();
    const savedAt: number[] = [];
    const saveBest = jest.fn(() => { savedAt.push(fake.steps); });
    await replay.finish(undefined, { onProgress: progress, onBestCheckpoint: saveBest });
    const batches = fake.learnRecordedBatchAsync.mock.calls.map(([batch]) => batch);
    expect(batches.map(batch => batch.length)).toEqual(new Array(epochCount * batchesPerEpoch).fill(batchSize));
    expect(new Set(batches.flat().map(({ input }) => input.recurrent!.capturedAt))).toEqual(new Set([3000, 3100, 3200]));
    expect(fake.steps).toBe(epochCount * batchesPerEpoch * batchSize);
    expect(fake.predictRecordedPlanAsync.mock.calls.map(([input]) => input.recurrent!.capturedAt)).toEqual(new Array(epochCount).fill(50000));
    expect(saveBest).toHaveBeenCalledTimes(1); // Identical scores keep the first checkpoint.
    expect(savedAt).toEqual([batchesPerEpoch * batchSize]);
    expect(progress).toHaveBeenLastCalledWith(expect.objectContaining({ epoch: epochCount, completedBatches: batchesPerEpoch,
        totalBatches: batchesPerEpoch, phase: 'complete', best: expect.objectContaining({ epoch: 1 }) }));
});

it('reports committed batches outside the checkpoint lock and skips validation on mid-epoch cancellation', async () => {
    const { fake, replay, frame, validation } = setup(true, 1, 10, 2);
    await replay.consume({ observation: frame(1000) });
    await replay.consume({ observation: frame(1100) });
    await replay.consume({ observation: frame(1200) });
    await validation();
    let locked = false;
    let active = true;
    fake.trainBatchAsync.mockImplementation(async (run) => {
        locked = true;
        try { await run(); } finally { locked = false; }
    });
    fake.learnRecordedBatchAsync.mockResolvedValueOnce(true).mockImplementationOnce(async () => {
        active = false;
        return false;
    });
    const progress = jest.fn(async (_progress: RecordedEpochProgress) => { expect(locked).toBe(false); });
    const saveBest = jest.fn();
    await replay.finish(() => active, { onProgress: progress, onBestCheckpoint: saveBest });

    expect(fake.learnRecordedBatchAsync).toHaveBeenCalledTimes(2);
    expect(progress.mock.calls.map(([status]) => status.completedBatches)).toEqual([0, 1]);
    expect(fake.predictRecordedPlanAsync).not.toHaveBeenCalled();
    expect(saveBest).not.toHaveBeenCalled();
});

it('saves only improving checkpoints and reports the best even when the final epoch regresses', async () => {
    const { fake, replay, frame, validation } = setup(true, 1, 3);
    await replay.consume({ observation: frame(1000) });
    await replay.consume({ observation: frame(1100) });
    await validation();
    const prediction = (pedal: number, gear: number) => [{ timeSeconds: 0, action: { pedal, steering: 0, gear } }];
    fake.predictRecordedPlanAsync.mockResolvedValueOnce(prediction(-1, -1))
        .mockResolvedValueOnce(prediction(0.5, 3)).mockResolvedValueOnce(prediction(1, 5));

    const saved: [number, number][] = [];
    const report = jest.fn();
    await replay.finish(undefined, { onProgress: report, onBestCheckpoint: ({ epoch }) => { saved.push([epoch, fake.steps]); } });

    expect(saved).toEqual([[1, 1], [2, 2]]);
    expect(report).toHaveBeenLastCalledWith(expect.objectContaining({ epoch: 3, phase: 'complete', best: expect.objectContaining({ epoch: 2 }) }));
});

it('compares a resumed run against its starting checkpoint on the same holdout', async () => {
    const { fake, replay, frame, validation } = setup(true, 1, 2);
    fake.steps = 12;
    await replay.consume({ observation: frame(1000) });
    await replay.consume({ observation: frame(1100) });
    await validation();
    const evaluatedAt: number[] = [];
    fake.predictRecordedPlanAsync.mockImplementation(async () => {
        evaluatedAt.push(fake.steps);
        return [{ timeSeconds: 0, action: { pedal: 0.5, steering: 0.2, gear: fake.steps === 12 ? 3 : -1 } }];
    });
    const report = jest.fn();
    const saveBest = jest.fn();

    await replay.finish(undefined, { onProgress: report, onBestCheckpoint: saveBest });

    expect(evaluatedAt).toEqual([12, 13, 14]);
    expect(saveBest).not.toHaveBeenCalled();
    expect(report).toHaveBeenLastCalledWith(expect.objectContaining({ epoch: 2, best: expect.objectContaining({ epoch: 0 }) }));
});

it('discards a validation in progress when stopped and keeps the previous best', async () => {
    const { fake, replay, frame, validation } = setup(true, 1, 3);
    await replay.consume({ observation: frame(1000) });
    await replay.consume({ observation: frame(1100) });
    await validation();
    let active = true;
    fake.predictRecordedPlanAsync.mockResolvedValueOnce([{ timeSeconds: 0, action: { pedal: -1, steering: -1, gear: -1 } }]);
    fake.predictRecordedPlanAsync.mockImplementationOnce(async () => {
        active = false;
        return [{ timeSeconds: 0, action: { pedal: 0.5, steering: 0, gear: 3 } }];
    });
    const report = jest.fn();
    const saveBest = jest.fn();
    await replay.finish(() => active, { onProgress: report, onBestCheckpoint: saveBest });

    expect(fake.learnRecordedBatchAsync).toHaveBeenCalledTimes(2);
    expect(saveBest).toHaveBeenCalledTimes(1);
    expect(report).toHaveBeenLastCalledWith(expect.objectContaining({ epoch: 2, phase: 'validation', best: expect.objectContaining({ epoch: 1 }) }));
});

it('never uses a partition boundary as a target or recurrent history', async () => {
    const { fake, replay, frame, learned } = setup(true, 1);
    await replay.consume({ observation: frame(1000) });
    await replay.consume({ observation: frame(1100) });
    await replay.consume({ observation: frame(1200) }, undefined, undefined, undefined, 'validation');
    await replay.consume({ observation: frame(1300) }, undefined, undefined, undefined, 'validation');
    await replay.finish();

    expect(learned().map(([input, targets]) => [input.recurrent!.capturedAt, targets.length])).toEqual([[1000, 1]]);
    expect(fake.predictRecordedPlanAsync).toHaveBeenCalledWith(expect.objectContaining({ recordedHistory: [], recurrent: expect.objectContaining({ capturedAt: 1200 }) }));
});

it('builds identical recorded model inputs when only the car’s XYZ coordinates change', () => {
    const config = cloneConfig();
    const { live, observation, referenceLap, circuitMap } = trainingFixture();
    const featuresAt = (x: number, y: number, z: number) => {
        const session = parseRecordedDrivingSession([0, 0.1].map(time => JSON.stringify({ ...live.currentTelemetry,
            Graphics_analyst_session_time: time, Graphics_car_coordinates: Array(60).fill({ x, y, z }),
        })).join('\n'), 'acc');
        const memory = new DrivingMemory(config, true);
        const inputs = session.rows.map(row => memory.encode(readRecordedDrivingObservation(session, row,
            observation.vision, referenceLap, 50, config, circuitMap).observation!));
        return assembleDrivingInput(inputs[1], config, -Infinity, inputs[1].recordedHistory).features;
    };
    expect(featuresAt(500000, -375, 17)).toEqual(featuresAt(-123, 4, 98700));
});

it('keeps zero-weight origins in recurrent history and uses their controls for other plans', async () => {
    const { fake, frame, finish, learned } = setup();
    fake.configuration.recordedSamplingWeights = { ...emptyRecordedSamplingWeights(), Unlabeled: 100 };
    const frames = [frame(1000), frame(1100),
        frame(1200, { controls: { throttle: 0.4, brake: 0, steering: 0 } }), frame(1300)];
    const labels = [undefined, 'Hairpin', undefined, 'Hairpin'];
    const replay = new RecordedDrivingReplay(fake as unknown as DrivingPolicy, true, fake.configuration.recordedSamplingWeights);

    for (let index = 0; index < frames.length; index++) {
        await replay.consume({ observation: frames[index] }, undefined, labels[index]);
    }
    expect(fake.learnRecordedPlanAsync).not.toHaveBeenCalled();
    await finish(replay);
    expect(learned().map(([input]) => input.recurrent?.capturedAt)).toEqual([1000, 1200]);
    expect(learned()[1][0].recurrent?.historyTimes).toEqual([1100, 1000, null]);
    const targets = learned()[0][1];
    expect(targets.map(({ step }) => step)).toEqual([0, 1, 2]);
    expect(targets[1].action.pedal).toBe(0.4);
    expect(replay.progress.samples).toBe(4);
});

it('learns next-sample controls and target gear from the earlier observation', async () => {
    const { fake, replay, frame, finish, learned } = setup();
    const first = frame(1000, { gear: 3 });
    const second = frame(1100, { gear: 4, controls: { throttle: 0, brake: 0.6, steering: -0.4 } });
    const third = frame(1200, { gear: 3, controls: { throttle: 0.15, brake: 0, steering: 0.25 } });
    await replay.consume({ observation: first });
    expect(fake.learnRecordedPlanAsync).not.toHaveBeenCalled();
    await replay.consume({ observation: second });
    await replay.consume({ observation: third });
    expect(fake.learnRecordedPlanAsync).not.toHaveBeenCalled();
    await finish();
    expect(fake.learnRecordedPlanAsync).toHaveBeenCalledTimes(2);
    const [[firstInput, firstTargets], [secondInput, secondTargets]] = learned();
    expect(firstInput.recurrent?.capturedAt).toBe(first.capturedAt);
    expect(secondInput.recurrent?.capturedAt).toBe(second.capturedAt);
    expect(firstInput.features.slice(0, 9)).toEqual(new Array(9).fill(0));
    expect(secondInput.features.slice(0, 3)).toEqual([1, 1 / 3, first.speed / fake.configuration.observation.speedScale]);
    expect(firstInput.vision.slice(0, 3)).toEqual([null, null, null]);
    expect(secondInput.recordedHistory?.[0].vision).toEqual(first.vision);
    expect(secondInput.recordedHistory?.[0].vision).not.toBe(first.vision);
    expect(firstInput.recordedHistory).toEqual([]);
    expect(secondInput.recordedHistory).toEqual([{ capturedAt: first.capturedAt, features: first.features, vision: first.vision }]);
    expect(secondInput.vision[0]).toBeNull();
    const brake = { action: { pedal: -0.6, steering: -0.4, gear: 4 }, gearWeight: 1 };
    const accelerate = { action: { pedal: 0.15, steering: 0.25, gear: 3 }, gearWeight: 1 };
    expect(firstTargets).toEqual([{ step: 0, ...brake }, { step: 1, ...accelerate }]);
    expect(secondTargets).toEqual([{ step: 0, ...accelerate }]);
    expect(replay.progress.samples).toBe(3);
});

it('labels immediate and future recorded targets with brake throughout pedal overlap', async () => {
    const { fake, replay, frame, finish, learned } = setup(true, 6);
    const pedals = [[0.6, 0], [0.7, 0.2], [0.7, 0.2], [0.8, 0.1], [0.8, 0], [0, 0]];
    for (let i = 0; i < pedals.length; i++) {
        const [throttle, brake] = pedals[i];
        await replay.consume({ observation: frame(1000 + i * 100, { controls: { throttle, brake, steering: 0 } }) });
    }
    expect(fake.learnRecordedPlanAsync).not.toHaveBeenCalled();
    await replay.consume({ error: 'Missing recorded frame.' });

    await replay.consume({ observation: frame(2000) });
    await replay.consume({ observation: frame(2100, { controls: { throttle: 0.6, brake: 0.1, steering: 0 } }) });
    await finish();
    const groupedTargets = learned().map(([, targets]) => targets);
    expect(groupedTargets.map(([target]) => target.action.pedal)).toEqual([-0.2, -0.2, -0.1, 0.8, 0, -0.1]);
    expect(groupedTargets[0].map(({ action }) => action.pedal)).toEqual([-0.2, -0.2, -0.1, 0.8]);
    expect(groupedTargets[2].map(({ action }) => action.pedal)).toEqual([-0.1, 0.8, 0]);

    expect(groupedTargets[5]).toEqual([
        expect.objectContaining({ step: 0, action: expect.objectContaining({ pedal: -0.1 }) }),
    ]);
});

it('keeps steering unwind to zero in immediate and delayed targets', async () => {
    const { replay, frame, finish, learned } = setup(true, 3);
    const steering = [0, -0.06, 0, 0.001];
    for (let index = 0; index < steering.length; index++) {
        await replay.consume({ observation: frame(1000 + index * 100,
            { controls: { throttle: 0, brake: 0, steering: steering[index] } }) });
    }
    await finish();
    const groupedTargets = learned().map(([, targets]) => targets);
    expect(groupedTargets.map(([target]) => target.action.steering)).toEqual([-0.06, 0, 0.001]);
    expect(groupedTargets[0]).toEqual([
        expect.objectContaining({ step: 0 }),
        expect.objectContaining({ step: 1, action: expect.objectContaining({ steering: 0 }) }),
        expect.objectContaining({ step: 2, action: expect.objectContaining({ steering: 0.001 }) }),
    ]);
});

it('learns absolute gears when the gear repeats or changes by multiple steps', async () => {
    const { replay, frame, finish, learned } = setup(true, 4);
    const gears = [3, 4, 3, 6, 6];
    for (let index = 0; index < gears.length; index++) await replay.consume({ observation: frame(1000 + index * 100, { gear: gears[index] }) });
    await finish();
    expect(learned().map(([, [{ action, gearWeight }]]) => [action.gear, gearWeight]))
        .toEqual([[4, 1], [3, 1], [6, 1], [6, 1]]);
});

it.each([
    { gears: [3, 0, 0, 4], targets: [0, 0, 4] },
    { gears: [2, 0, 1], targets: [0, 1] },
    { gears: [-1, 0, 1], targets: [0, 1] },
    { gears: [1, 0, -1], targets: [0, -1] },
    { gears: [3, undefined, 0, -2, 11, 10], targets: [null, 0, null, null, 10] },
    { gears: [1, 0, 2], targets: [0], times: [0, 0.1, 2] },
])('learns $targets from a recording with gears $gears and masks invalid gear labels only', async ({ gears, targets, times = gears.map((_, i) => i / 10) }) => {
    const { fake, replay, finish, learned } = setup(true, targets.length);
    const fixture = trainingFixture();
    const session = parseRecordedDrivingSession(gears.map((gear, index) => JSON.stringify({ ...fixture.live.currentTelemetry,
        Graphics_analyst_session_time: times[index], Physics_gear: gear === undefined ? undefined : gear + 1 })).join('\n'), 'acc');

    for (let index = 0; index < gears.length; index++) {
        const result = readRecordedDrivingObservation(session, session.rows[index], fixture.observation.vision,
            fixture.referenceLap, 50, fake.configuration, fixture.circuitMap);
        const gear = gears[index];
        expect(result.observation).toMatchObject({ gear: gear ?? 0, gearAvailable: gear !== undefined && gear >= -1 });
        await replay.consume(result);
    }

    await finish();
    expect(learned().map(([, [{ action, gearWeight }]]) => ({ action, gearWeight }))).toEqual(
        targets.map((gear) => ({ action: { pedal: fixture.observation.controls.throttle, steering: fixture.observation.controls.steering,
            gear: gear ?? 1 }, gearWeight: gear === null ? 0 : 1 })));
    expect(replay.progress.samples).toBe(targets.length + 1);
});

it.each(['gap', 'capture gap above tolerance', 'session', 'reference', 'position', 'duplicate clock', 'telemetry still at the prior frame', 'range start'])(
    'keeps the preceding targets available for batching and resets history at %s', async (kind) => {
        const { fake, replay, frame, finish, learned } = setup();
        await replay.consume({ observation: frame(1000) });
        const previous = frame(1100);
        if (kind === 'telemetry still at the prior frame') previous.measuredAt = 1050;
        await replay.consume({ observation: previous });
        const timestamps: Record<string, number> = { gap: 3000, 'capture gap above tolerance': 1301, 'duplicate clock': 1100 };
        const at = timestamps[kind] ?? 1200;
        const changed = frame(at);
        if (kind === 'session') changed.session = 'new-recorded-session';
        if (kind === 'reference') changed.reference = { ...changed.reference };
        if (kind === 'position') changed.normalizedPosition = 0.55;
        if (kind === 'telemetry still at the prior frame') changed.measuredAt = previous.capturedAt;
        if (kind === 'range start') replay.startRange();
        await replay.consume({ observation: changed });
        expect(fake.learnRecordedPlanAsync).not.toHaveBeenCalled();
        await replay.consume({ observation: { ...changed, capturedAt: at + 100, measuredAt: at + 100 } });
        expect(fake.learnRecordedPlanAsync).not.toHaveBeenCalled();
        await finish();
        expect(fake.learnRecordedPlanAsync).toHaveBeenCalledTimes(2);
        expect(fake.learnRecordedBatchAsync).toHaveBeenCalledTimes(1);
        expect(learned()[1][0].vision.slice(0, 3)).toEqual([null, null, null]);
        expect(learned().map(([, targets]) => targets.map(({ step }) => step))).toEqual([[0], [0]]);
    });

it('labels a recorded plan slot with an action exactly 100 ms late', async () => {
    const { replay, frame, finish, learned } = setup();
    await replay.consume({ observation: frame(1000) });
    await replay.consume({ observation: frame(1100) });
    await replay.consume({ observation: frame(1300, { gear: 4, controls: { throttle: 0, brake: 0.6, steering: -0.4 } }) });
    await finish();

    const [, targets] = learned()[0];
    const brake = { action: { pedal: -0.6, steering: -0.4, gear: 4 }, gearWeight: 1 };
    expect(targets.slice(1)).toEqual([{ step: 1, ...brake }, { step: 2, ...brake }]);
});

it('keeps history and future targets across missing lap position samples', async () => {
    const { replay, frame, finish, learned } = setup();
    await replay.consume({ observation: frame(1000, { normalizedPosition: 0.25 }) });
    await replay.consume({ observation: frame(1100, { normalizedPosition: null }) });
    await replay.consume({ observation: frame(1200, { normalizedPosition: 0.75 }) });
    await finish();
    expect(replay.progress).toMatchObject({ samples: 3, skipped: 0 });
    const calls = learned();
    expect(calls.map(([, targets]) => targets.map(({ step }) => step))).toEqual([[0, 1], [0]]);
    expect(calls[1][0].recurrent?.historyTimes).toEqual([1000, null, null]);
});

it('counts invalid inputs and incompatible samples as skipped and does not bridge them', async () => {
    const { fake, replay, frame, finish } = setup();
    await replay.consume({ observation: frame(1000) });
    await replay.consume({ observation: frame(1100) });
    await replay.consume({ error: 'Telemetry gap.' });
    expect(replay.progress).toMatchObject({ samples: 1, skipped: 1, lastError: 'Telemetry gap.' });
    fake.matches.mockReturnValueOnce(false);
    await replay.consume({ observation: frame(1200) });
    expect(replay.progress.skipped).toBe(2);
    expect(replay.progress.lastError).toMatch(/do not match/);
    await replay.consume({ observation: frame(1300) });
    expect(fake.learnRecordedPlanAsync).not.toHaveBeenCalled();
    await replay.consume({ observation: frame(1400) });
    expect(replay.progress.samples).toBe(2);
    expect(fake.learnRecordedPlanAsync).not.toHaveBeenCalled();
    await finish();
    expect(fake.learnRecordedPlanAsync).toHaveBeenCalledTimes(2);
});

it('includes later action errors in evaluation metrics when partial plans are flushed', async () => {
    const { fake, replay, frame } = setup(false);
    const recorded = { gear: 3, controls: { throttle: 0.5, brake: 0, steering: 0.2 } };
    fake.predictRecordedPlanAsync.mockResolvedValueOnce(fake.planTimes.map((timeSeconds, step) => ({
        timeSeconds, action: step === 1 ? { pedal: -0.7, steering: -0.4, gear: 4 } : { pedal: 0.5, steering: 0.2, gear: 3 },
    })));

    await replay.consume({ observation: frame(1000, { gear: 3, controls: { throttle: 0.3, brake: 0, steering: 0 } }) });
    await replay.consume({ observation: frame(1100, recorded) });
    await replay.consume({ observation: frame(1200, recorded) });
    expect(replay.progress.samples).toBe(2);
    expect(replay.evaluationMetrics).toMatchObject({ samples: 0, actionTargets: 0, score: null });
    expect(fake.predictRecordedPlanAsync.mock.calls.map(([input]) => input.recurrent?.capturedAt)).toEqual([1000, 1100]);
    expect(fake.decideAsync).not.toHaveBeenCalled();
    expect(fake.trainBatchAsync).not.toHaveBeenCalled();

    await replay.finish();
    expect(fake.learnRecordedPlanAsync).not.toHaveBeenCalled();
    expect(replay.evaluationMetrics).toMatchObject({ samples: 2, actionTargets: 3 });
    expect(replay.evaluationMetrics?.pedalError).toBeCloseTo(0.4);
    expect(replay.evaluationMetrics?.steeringError).toBeCloseTo(0.2);
    expect(replay.evaluationMetrics?.gearAccuracy).toBeCloseTo(2 / 3);
    expect(replay.evaluationMetrics?.score).toBeCloseTo(1.9 / 9);
    expect(replay.diagnostics).toMatchObject({ totalPlans: 2, completePlans: 0, matchingPlans: 0,
        byStep: [{ actionTargets: 2, matchedActions: 2 }, { actionTargets: 1, matchedActions: 0 }, { actionTargets: 0 }, { actionTargets: 0 }] });
});

it('reports later action errors and keeps complete plans within their labeled clip', async () => {
    const { replay, frame } = setup(false);
    for (let index = 0; index < 8; index++) {
        const clipId = index < 5 ? 'first' : 'second';
        const controls = index === 3 ? { throttle: 0, brake: 0.5, steering: 0.2 } : { throttle: 0.5, brake: 0, steering: 0.2 };
        await replay.consume({ observation: frame(1000 + index * 100, { controls, gear: 3 }) }, undefined, 'Chicane', clipId);
    }
    await replay.finish();
    await replay.finish();

    expect(replay.diagnostics).toMatchObject({ totalPlans: 6, completePlans: 1, matchingPlans: 0,
        byStep: [
            { actionTargets: 6, pedalBias: 1 / 6 },
            { actionTargets: 4, pedalBias: 0.25 },
            { actionTargets: 2, pedalBias: 0.5 },
            { actionTargets: 1, pedalBias: 0, matchedActions: 1 },
        ] });
});

it('measures the full distance between opposite signed commands', async () => {
    const { fake, replay, frame } = setup(false);
    fake.planTimes.splice(1);
    fake.predictRecordedPlanAsync.mockResolvedValueOnce([{ timeSeconds: 0, action: { pedal: -0.8, steering: 0, gear: 3 } }]);
    await replay.consume({ observation: frame(1000, { controls: { throttle: 0.1, brake: 0, steering: 0 } }) });
    await replay.consume({ observation: frame(1100, { controls: { throttle: 0.5, brake: 0, steering: 0 } }) });
    expect(replay.evaluationMetrics?.pedalError).toBeCloseTo(1.3);
    expect(replay.evaluationMetrics?.steeringError).toBe(0);
});

it('ignores an inference that completes after cancellation', async () => {
    const { fake, replay, frame } = setup(false);
    let finish!: (value: PlannedAction[]) => void;
    fake.predictRecordedPlanAsync.mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
    let active = true;
    await replay.consume({ observation: frame(1000) });
    const work = replay.consume({ observation: frame(1100) }, () => active);
    active = false;
    finish([{ timeSeconds: 0, action: { pedal: 1, steering: 1, gear: 2 } }]);
    await work;
    expect(replay.progress).toEqual({ samples: 0, skipped: 0 });
    expect(replay.evaluationMetrics).toMatchObject({ samples: 0, actionTargets: 0, score: null });
    expect(replay.diagnostics).toMatchObject({ totalPlans: 0, completePlans: 0, matchingPlans: 0 });
});

it('rejects missing held-out samples before making any optimizer updates', async () => {
    const { fake, replay, frame } = setup();
    await replay.consume({ observation: frame(1000) });
    await replay.consume({ observation: frame(1100) });
    await expect(replay.finish()).rejects.toThrow(/separate consecutive.*validation/);
    expect(fake.learnRecordedPlanAsync).not.toHaveBeenCalled();
});

it('checks the full replay update budget against the remaining learning steps', async () => {
    const { fake, replay, frame, validation } = setup(true, 4, 2, 3);
    fake.steps = Number.MAX_SAFE_INTEGER - 23;
    await replay.consume({ observation: frame(1000) });
    await replay.consume({ observation: frame(1100) });
    await validation();

    await expect(replay.finish()).rejects.toThrow(/maximum learning step count/);
    expect(fake.learnRecordedBatchAsync).not.toHaveBeenCalled();
});

it('does not fit samples after stopping during collection', async () => {
    const { fake, replay, frame } = setup(true, 1);
    await replay.consume({ observation: frame(1000) });
    await replay.consume({ observation: frame(1100) });
    const active = false;
    await replay.consume({ observation: frame(1200, { controls: { throttle: 0, brake: 0.5, steering: -0.4 } }) }, () => active);
    await replay.finish(() => active);
    expect(fake.learnRecordedPlanAsync).not.toHaveBeenCalled();
    expect(replay.progress.samples).toBe(1);
});
