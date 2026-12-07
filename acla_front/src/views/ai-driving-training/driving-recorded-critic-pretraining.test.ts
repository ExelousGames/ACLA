import { DrivingBlockedMotionMonitor } from './driving-blocked-motion';
import { DrivingControlChanges } from './driving-control-changes';
import { cloneConfig } from './driving-model-config';
import { drivingReward, readDrivingObservationMetadata, type DrivingObservation } from './driving-observation';
import { assembleDrivingInput } from './driving-policy-input';
import { DrivingPolicy, type RecordedCriticTransition } from './driving-policy';
import { RecordedCriticPretraining } from './driving-recorded-critic-pretraining';
import { parseRecordedDrivingSession, readRecordedDrivingObservation } from './recorded-driving-session';
import { trainingFixture } from './training-fixtures';

function setup(batchSize = 2, epochCount = 1) {
    const configuration = cloneConfig();
    configuration.recordedBatchSize = batchSize;
    configuration.recordedEpochCount = epochCount;
    const policy = {
        configuration, criticPretrainingSteps: 0,
        matches: jest.fn(() => true),
        trainBatchAsync: jest.fn(async (run: () => Promise<void>) => run()),
        pretrainRecordedCriticsAsync: jest.fn(async (_batch: readonly RecordedCriticTransition[], active: () => boolean) => active()),
    };
    const replay = new RecordedCriticPretraining(policy as unknown as DrivingPolicy, () => 0.999);
    const { observation } = trainingFixture();
    const frame = (at: number, overrides: Partial<DrivingObservation> = {}): DrivingObservation => ({
        ...observation, capturedAt: at, measuredAt: at, ...overrides,
    });
    const learned = () => policy.pretrainRecordedCriticsAsync.mock.calls.flatMap(([batch]) => batch)
        .sort((a, b) => a.input.recurrent!.capturedAt - b.input.recurrent!.capturedAt);
    return { replay, policy, frame, learned };
}

it('pairs the driving reward with human controls and uses the next human action inside each clip', async () => {
    const { replay, policy, frame, learned } = setup();
    const first = frame(1000, { normalizedPosition: 0.25 });
    const second = frame(1100, { normalizedPosition: 0.251, controls: { throttle: 0, brake: 0.6, steering: 0.2 }, gear: 2 });
    const third = frame(1200, { measuredAt: 1190, normalizedPosition: 0.252,
        controls: { throttle: 0.5, brake: 0, steering: -0.1 }, gear: 3, offTrack: true });
    [first, second, third].forEach(observation => replay.consume({ observation }));
    expect(policy.pretrainRecordedCriticsAsync).not.toHaveBeenCalled();

    const changes = new DrivingControlChanges();
    const blocked = new DrivingBlockedMotionMonitor();
    blocked.observe(first);
    const reward = (previous: DrivingObservation, current: DrivingObservation) => {
        blocked.observe(current);
        return drivingReward(previous, current, policy.configuration, undefined,
            changes.record(previous.controls, current.controls, current.measuredAt - previous.measuredAt),
            blocked.penaltyBetween(previous.measuredAt, current.measuredAt)).total;
    };
    const firstReward = reward(first, second);
    const secondReward = reward(second, third);
    expect(replay.progress).toEqual({ samples: 2, skipped: 0,
        meanReward: (firstReward + secondReward) / 2, totalReward: firstReward + secondReward });

    await replay.finish();
    const [initial, terminal] = learned();
    expect(initial).toMatchObject({ elapsedSeconds: 0.1, action: { pedal: -0.6, steering: 0.2, gear: 1 }, reward: firstReward });
    expect(initial.input.recordedHistory).toEqual([]);
    expect(initial.next).toMatchObject({ action: { pedal: 0.5, steering: -0.1, gear: 1 } });
    expect(initial.next?.input).toBe(terminal.input);
    expect(terminal.input.recordedHistory).toEqual([expect.objectContaining({ capturedAt: 1000 })]);
    expect(terminal.input.recordedHistory?.[0].vision).toBe(initial.input.vision.at(-1));
    expect(terminal).toMatchObject({ elapsedSeconds: 0.09, action: initial.next?.action, reward: secondReward });
    expect(terminal.next).toBeUndefined();
});

it('ends bootstrap at clip boundaries, missing gear and telemetry gaps', async () => {
    const { replay, frame, learned } = setup(3);
    [1000, 1100].forEach(at => replay.consume({ observation: frame(at) }));
    replay.startRange();
    [1200, 1300].forEach(at => replay.consume({ observation: frame(at) }));
    replay.consume({ observation: frame(1400, { gearAvailable: false }) });
    [1700, 1800].forEach(at => replay.consume({ observation: frame(at) }));
    await replay.finish();

    expect(replay.progress).toMatchObject({ samples: 3, skipped: 2 });
    const transitions = learned();
    expect(transitions.map(({ input }) => input.recurrent?.capturedAt)).toEqual([1000, 1200, 1700]);
    expect(transitions.every(({ next, input }) => !next && input.recordedHistory?.length === 0)).toBe(true);
});

it('omits neutral actions from critic training while retaining the shift frames as observations', async () => {
    const { replay, frame, learned } = setup(3);
    [3, 3, 0, 0, 4, 4].forEach((gear, index) => replay.consume({ observation: frame(1000 + index * 100, { gear }) }));
    await replay.finish();

    expect(replay.progress).toMatchObject({ samples: 3, skipped: 2 });
    const transitions = learned();
    expect(transitions.map(({ input, action, next }) => [input.recurrent?.capturedAt, action.gear, next?.action.gear]))
        .toEqual([[1000, 1, undefined], [1300, 1, 1], [1400, 1, undefined]]);
    expect(transitions[1].input.recordedHistory?.map(({ capturedAt }) => capturedAt)).toContain(1200);
});

it.each([-1, 1])('pretrains critics on a shift from neutral to gear %i at the start of a clip', async (gear) => {
    const { replay, frame, learned } = setup();
    replay.consume({ observation: frame(1000, { gear: 0 }) });
    replay.consume({ observation: frame(1100, { gear }) });
    await replay.finish();

    expect(replay.progress).toMatchObject({ samples: 1, skipped: 0 });
    expect(learned().map(({ input, action }) => [input.recurrent?.capturedAt, action.gear])).toEqual([[1000, gear]]);
});

it.each([-1, 1])('fits dynamics from measured neutral into gear %i and skips neutral targets', async (gear) => {
    const { observation, live, referenceLap, circuitMap } = trainingFixture();
    const config = cloneConfig();
    config.network.hiddenUnits = 3;
    config.recordedBatchSize = 2;
    config.recordedEpochCount = 1;
    const policy = new DrivingPolicy(observation.context, observation.features.length, () => 0.5, config);
    const initial = policy.checkpoint();
    const fit = jest.spyOn(policy, 'trainRecordedDynamicsAsync');
    const pretrain = jest.spyOn(policy, 'pretrainRecordedCriticsAsync');
    const replay = new RecordedCriticPretraining(policy, () => 0.999, 'dynamics-only');
    const consume = (at: number, gear?: number) => {
        const telemetry = { ...live, receivedAt: at,
            currentTelemetry: { ...live.currentTelemetry, Physics_gear: gear === undefined ? undefined : gear + 1 } };
        replay.consume(readDrivingObservationMetadata(telemetry, { capturedAt: at, telemetry }, referenceLap, 50, at, config, circuitMap));
    };
    consume(1000, 0);
    consume(1100, gear);
    consume(1200, 0);
    replay.startRange();
    consume(1300);
    consume(1400, 8);
    consume(1500, 9);
    await replay.finish();

    expect(replay.progress).toMatchObject({ samples: 2, skipped: 2 });
    expect(fit).toHaveBeenCalledTimes(1);
    expect(fit.mock.calls[0][0].map(({ input, action, next }) => [input.gear, action.gear, next.gear]).sort())
        .toEqual([[0, gear, gear], [8, 1, 9]]);
    expect(pretrain).not.toHaveBeenCalled();
    const { dynamics, ...fixedModel } = policy.checkpoint().model;
    expect(dynamics?.steps).toBe(2);
    expect(fixedModel).toEqual(initial.model);
});

it('scores and trains on identical data when only the recorded car XYZ changes', async () => {
    const { live, observation, referenceLap, circuitMap } = trainingFixture();
    const collect = async (x: number, y: number, z: number) => {
        const { replay, policy, learned } = setup();
        const config = policy.configuration;
        const times = [0, 0.1, 0.2];
        const session = parseRecordedDrivingSession(times.map(time => JSON.stringify({ ...live.currentTelemetry,
            Graphics_analyst_session_time: time, Graphics_car_coordinates: Array(60).fill({ x, y, z }),
        })).join('\n'), 'acc');
        for (const row of session.rows) {
            replay.consume(readRecordedDrivingObservation(session, row, observation.vision, referenceLap, 50, config, circuitMap));
        }
        await replay.finish();
        const features = (input: RecordedCriticTransition['input']) =>
            assembleDrivingInput(input, config, -Infinity, input.recordedHistory).features;
        return learned().map(({ action, reward, input, next }) => ({ action, reward, input: features(input),
            ...(next && { next: { input: features(next.input), action: next.action } }) }));
    };

    expect(await collect(500000, -375, 17)).toEqual(await collect(-123, 4, 98700));
});

it('reports each completed batch and stops before committing more updates after cancellation', async () => {
    const { replay, frame, policy } = setup(1, 2);
    [1000, 1100, 1200].forEach(at => replay.consume({ observation: frame(at) }));
    let active = true;
    const progress = jest.fn(({ completedBatches }) => { if (completedBatches === 1) active = false; });
    await replay.finish(() => active, progress);
    expect(progress.mock.calls.map(([status]) => status.completedBatches)).toEqual([0, 1]);
    expect(policy.trainBatchAsync).toHaveBeenCalledTimes(1);
    expect(policy.pretrainRecordedCriticsAsync).toHaveBeenCalledTimes(1);
});

it('visits every scored transition in each epoch and trains the smaller final batch', async () => {
    const { replay, frame, policy } = setup(2, 2);
    [1000, 1100, 1200, 1300].forEach(at => replay.consume({ observation: frame(at) }));

    await replay.finish();

    const batches = policy.pretrainRecordedCriticsAsync.mock.calls.map(([batch]) =>
        batch.map(({ input }) => input.recurrent!.capturedAt));
    expect(batches).toEqual([[1000, 1100], [1200], [1000, 1100], [1200]]);
});
