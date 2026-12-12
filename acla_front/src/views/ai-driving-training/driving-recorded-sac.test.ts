import { DrivingBlockedMotionMonitor } from './driving-blocked-motion';
import { DrivingControlChanges } from './driving-control-changes';
import { cloneConfig, DRIVING_HISTORY_FRAMES, emptyRecordedSamplingWeights, type RecordedSamplingWeights } from './driving-model-config';
import { drivingReward, type DrivingObservation } from './driving-observation';
import type { DrivingPolicy, RecordedSacTransition } from './driving-policy';
import { assembleDrivingInput } from './driving-policy-input';
import { prepareRecordedSac } from './driving-prepare-recorded-sac';
import type { PreparedRecordedInput, PreparedRecordedSamples, PreparedRecordedTarget } from './driving-prepared-samples';
import type { RecordedEpochPartition } from './driving-recorded-epochs';
import { archiveRecordedVisionFrame, type ArchivedDrivingVisionFrame } from './driving-recorded-input-archive';
import { RecordedSacTraining } from './driving-recorded-sac';
import type { DrivingVisionFrame } from './driving-vision-frame';
import { isConsecutiveRecordedObservation } from './recorded-driving-replay';
import { parseRecordedDrivingSession, readRecordedDrivingObservation } from './recorded-driving-session';
import { trainingFixture } from './training-fixtures';

function setup(batchSize = 2, samplingWeights?: RecordedSamplingWeights) {
    const configuration = cloneConfig();
    configuration.recordedBatchSize = batchSize;
    if (samplingWeights) configuration.recordedSamplingWeights = samplingWeights;
    const sacBatches: (readonly RecordedSacTransition[])[][] = [];
    const policy = {
        configuration, steps: 0,
        trainBatchAsync: jest.fn(async (run: () => Promise<void>) => run()),
        trainRecordedSacAsync: jest.fn(async (batch: readonly RecordedSacTransition[], active: () => boolean,
            remaining?: AsyncIterable<readonly RecordedSacTransition[]>) => {
            const decoded = [batch];
            if (remaining) for await (const chunk of remaining) decoded.push(chunk);
            if (!active()) return false;
            sacBatches.push(decoded);
            return true;
        }),
    };
    const { observation } = trainingFixture();
    const frame = (at: number, overrides: Partial<DrivingObservation> = {}): DrivingObservation => ({
        ...observation, capturedAt: at, measuredAt: at, ...overrides,
    });
    const dataset: PreparedRecordedSamples = { frames: [], partitions: [], samples: [], labels: [...observation.vision.classNames] };
    const inputs = new Map<number, PreparedRecordedInput>();
    const consecutive = new Set<number>();
    const archive = new WeakMap<DrivingVisionFrame, ArchivedDrivingVisionFrame>();
    const add = (capture: DrivingObservation, { clipId, clipLabel, partition = 'train' }: {
        clipId?: string; clipLabel?: string; partition?: RecordedEpochPartition;
    } = {}) => {
        const index = dataset.frames.length;
        const previous = dataset.frames[index - 1];
        const { vision, ...metadata } = capture;
        if (!archive.has(vision)) archive.set(vision, archiveRecordedVisionFrame(vision));
        const linked = previous && previous.clipId === clipId && previous.observation && isConsecutiveRecordedObservation(
            previous.observation, metadata, configuration,
        );
        if (linked) consecutive.add(index);
        dataset.frames.push({ recordingId: 'recording', sourceId: 'source', clipId, clipLabel, videoSeconds: capture.capturedAt / 1000,
            startsRange: !linked, historyOnly: false, observation: metadata, vision: archive.get(vision) });
        dataset.partitions.push(partition);
        const prior = linked && dataset.partitions[index - 1] === partition ? inputs.get(index - 1) : undefined;
        inputs.set(index, { frame: index, history: prior ? [...prior.history, prior.frame].slice(-DRIVING_HISTORY_FRAMES) : [] });
    };
    const window = (index: number, targets: readonly (number | PreparedRecordedTarget)[]) => {
        const output = targets.map((target, step) => typeof target === 'number' ? { step, frame: target } : target);
        dataset.samples.push({ partition: dataset.partitions[index]!, input: inputs.get(index)!,
            startSeconds: dataset.frames[index].videoSeconds, endSeconds: dataset.frames[output[output.length - 1].frame].videoSeconds,
            targets: output });
    };
    const prepare = () => prepareRecordedSac(dataset, configuration, inputs, consecutive);
    const training = () => new RecordedSacTraining(policy as unknown as DrivingPolicy, dataset, () => 0.999);
    const learned = () => sacBatches.flat(2).sort((a, b) => a.input.recurrent!.capturedAt - b.input.recurrent!.capturedAt);
    return { policy, frame, add, window, prepare, training, dataset, learned, train: policy.trainRecordedSacAsync, sacBatches };
}

it('prepares human action, motion and discounted reward for the selected windows', async () => {
    const { policy, frame, add, window, prepare, training, dataset, learned } = setup();
    const first = frame(1000, { normalizedPosition: 0.25 });
    const second = frame(1100, { normalizedPosition: 0.251, controls: { throttle: 0, brake: 0.6, steering: 0.2 }, gear: 2 });
    const third = frame(1200, { measuredAt: 1190, normalizedPosition: 0.252,
        controls: { throttle: 0.5, brake: 0, steering: -0.1 }, gear: 3, offTrack: true });
    [first, second, third].forEach(observation => add(observation));
    window(0, [1, 2]);
    window(1, [2]);
    prepare();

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
    const { discount, discountIntervalSeconds } = policy.configuration.learning;
    const discounted = firstReward + Math.pow(discount, 0.1 / discountIntervalSeconds) * secondReward;
    expect(dataset.samples[0].sac?.reward).toBeCloseTo(discounted);
    expect(dataset.samples[0].sac?.elapsedSeconds).toBeCloseTo(0.19);
    expect(policy.trainRecordedSacAsync).not.toHaveBeenCalled();

    await training().trainSacEpoch();
    const [initial, terminal] = learned();
    expect(initial.reward).toBeCloseTo(discounted);
    expect(initial.action).toEqual({ pedal: -0.6, steering: 0.2, gear: 1 });
    expect(initial.input.history).toEqual([]);
    expect(initial.plan?.map(({ action }) => action)).toEqual([initial.action, terminal.action]);
    expect(initial.plan?.[1].input).toBe(terminal.input);
    expect(initial.next).toBeUndefined();
    expect(terminal.input.history).toEqual([{ capturedAt: 1000, vision: initial.input.vision }]);
    expect(terminal).toMatchObject({ elapsedSeconds: 0.09, action: { pedal: 0.5, steering: -0.1, gear: 1 }, reward: secondReward });
    expect(terminal.next).toBeUndefined();
});

it('stops the prepared critic return at clip, telemetry and partition boundaries', async () => {
    const { add, frame, learned, prepare, training, window } = setup(5);
    [1000, 1100].forEach(at => add(frame(at), { clipId: 'first' }));
    [1200, 1300, 1600, 1700].forEach(at => add(frame(at), { clipId: 'second' }));
    [1800, 1900].forEach(at => add(frame(at), { clipId: 'second', partition: 'validation' }));
    for (const origin of [0, 2, 4, 6]) window(origin, [origin + 1]);
    prepare();
    await training().trainSacEpoch();

    const transitions = learned();
    expect(transitions.map(({ input }) => input.recurrent?.capturedAt)).toEqual([1000, 1200, 1600]);
    expect(transitions.every(({ next, elapsedSeconds }) => !next && elapsedSeconds === 0.1)).toBe(true);
});

it('leaves an unmeasured gear slot empty and keeps later prepared targets at their original steps', async () => {
    const { add, frame, prepare, training, learned, window } = setup(3);
    [3, 3, 0, 0, 4, 4].forEach((gear, index) => add(frame(1000 + index * 100, { gear })));
    window(0, [1, 2, 3, 4, 5]);
    window(1, [2, 3, 4, 5]);
    window(3, [4, 5]);
    prepare();

    const replay = training();
    expect(replay.progress).toMatchObject({ samples: 2, skipped: 1 });
    await replay.trainSacEpoch();
    const [beforeNeutral, afterNeutral] = learned();
    expect(beforeNeutral.next).toBeUndefined();
    expect(beforeNeutral.plan?.map(({ step, input }) => [step, input.recurrent!.capturedAt]))
        .toEqual([[0, 1000], [3, 1300], [4, 1400]]);
    expect(beforeNeutral.plan?.[1].input).toBe(afterNeutral.input);
    expect(afterNeutral.input.history.map(({ capturedAt }) => capturedAt)).toContain(1200);
});

it.each([-1, 1])('retains a shift from neutral into gear %i at the start of a prepared window', async (gear) => {
    const { add, frame, learned, prepare, training, window } = setup();
    add(frame(1000, { gear: 0 }));
    add(frame(1100, { gear }));
    window(0, [1]);
    prepare();
    await training().trainSacEpoch();
    expect(learned().map(({ input, action }) => [input.recurrent!.capturedAt, action.gear])).toEqual([[1000, gear]]);
});

it('scores and trains on identical data when only the recorded car XYZ changes', async () => {
    const { live, observation, referenceLap, circuitMap } = trainingFixture();
    const collect = async (x: number, y: number, z: number) => {
        const { add, policy, learned, prepare, training, window } = setup();
        const config = policy.configuration;
        config.segmentationLabels = [...observation.vision.classNames];
        const times = [0, 0.1, 0.2];
        const session = parseRecordedDrivingSession(times.map(time => JSON.stringify({ ...live.currentTelemetry,
            Graphics_analyst_session_time: time, Graphics_car_coordinates: Array(60).fill({ x, y, z }),
        })).join('\n'), 'acc');
        for (const row of session.rows) {
            add(readRecordedDrivingObservation(session, row, observation.vision, referenceLap, 50, config, circuitMap).observation!);
        }
        window(0, [1, 2]);
        prepare();
        await training().trainSacEpoch();
        const features = (input: RecordedSacTransition['input']) => assembleDrivingInput(input, config).features;
        return learned().map(({ action, reward, input, next, plan }) => ({ action, reward, input: features(input),
            ...(next && { next: { input: features(next.input), action: next.action } }),
            ...(plan && { plan: plan.map((step) => ({ ...step, input: features(step.input) })) }) }));
    };
    expect(await collect(500000, -375, 17)).toEqual(await collect(-123, 4, 98700));
});

it('trains every supplied forecast step and never adds other candidate origins or targets', async () => {
    const { add, frame, policy, prepare, training, dataset, sacBatches, window } = setup(9);
    const horizon = policy.configuration.actions.planTimesSeconds.length;
    for (let index = 0; index <= horizon + 42; index++) {
        const speed = 100 + index;
        add(frame(1000 + index * 100, { speed, localVelocity: [0, 0, speed / 3.6],
            controls: { throttle: index / 100, brake: 0, steering: -index / 100 } }));
    }
    for (let index = 0; index <= 40; index += 5) {
        window(index, Array.from({ length: horizon }, (_, step) => index + step + 1));
    }
    prepare();
    const expectedReward = dataset.samples[0].sac?.reward;
    const replay = training();
    expect(replay.trainingSamples).toBe(9);
    const progress = jest.fn();
    await replay.trainSacEpoch(undefined, progress);
    expect(progress.mock.calls).toEqual([[1]]);
    expect(sacBatches[0].map(chunk => chunk.length)).toEqual([8, 1]);
    expect(policy.trainBatchAsync).toHaveBeenCalledTimes(1);
    const transitions = sacBatches[0].flat().sort((a, b) => a.input.recurrent!.capturedAt - b.input.recurrent!.capturedAt);
    expect(transitions.map(({ input }) => input.recurrent!.capturedAt))
        .toEqual([1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]);
    const first = transitions[0];
    expect(first.reward).toBe(expectedReward);
    expect(first.plan?.map(({ step, input, speedKmh, localVelocity, action }) =>
        ({ step, capturedAt: input.recurrent!.capturedAt, speedKmh, localVelocity, action })))
        .toEqual(Array.from({ length: horizon }, (_, step) => {
            const speed = 101 + step;
            return { step, capturedAt: 1000 + step * 100, speedKmh: speed, localVelocity: [0, 0, speed / 3.6],
                action: { pedal: (step + 1) / 100, steering: -(step + 1) / 100, gear: 1 } };
        }));
    expect(first.input).toBe(first.plan?.[0].input);
    expect(first.elapsedSeconds).toBeCloseTo(5.1);
    expect(first.next?.input.recurrent?.capturedAt).toBe(6100);

    await replay.trainSacEpoch();
    expect(sacBatches.map(chunks => chunks.flat().length)).toEqual([9, 9]);
});

it('uses the last selected target for the critic return and keeps the immediate critic action separate', async () => {
    const { add, frame, dataset, learned, policy, prepare, training, window } = setup();
    const { learning } = policy.configuration;
    learning.discount = 0.25;
    learning.discountIntervalSeconds = 0.2;
    const measuredTimes = [1000, 1080, 1190, 1280, 1390];
    measuredTimes.forEach((measuredAt, index) => add(frame(1000 + index * 100,
        { measuredAt, controls: { throttle: index / 4, brake: 0, steering: 0 }, offTrack: index === 3 })));
    window(0, [{ step: 0, frame: 2 }]);
    prepare();

    const reward = dataset.samples[0].sac?.reward;
    expect(reward).toBeDefined();
    dataset.frames[2].observation!.controls = { throttle: 1, brake: 0, steering: -1 };
    await training().trainSacEpoch();
    const [first] = learned();
    expect(first.action.pedal).toBe(0.25);
    expect(first.plan).toMatchObject([{ step: 0, action: { pedal: 0.5, steering: 0 } }]);
    expect(first.elapsedSeconds).toBeCloseTo(0.19);
    expect(first.next?.input.recurrent?.capturedAt).toBe(1200);
    expect(first.reward).toBe(reward);
});

it('reports completed batches and stops committing updates after cancellation', async () => {
    const { add, frame, policy, prepare, train, training, window } = setup(1);
    [1000, 1100, 1200].forEach(at => add(frame(at)));
    window(0, [1]);
    window(1, [2]);
    prepare();
    let active = true;
    const progress = jest.fn(() => { active = false; });
    await training().trainSacEpoch(() => active, progress);
    expect(progress.mock.calls).toEqual([[1]]);
    expect(policy.trainBatchAsync).toHaveBeenCalledTimes(1);
    expect(train).toHaveBeenCalledTimes(1);
});

it('visits every eligible prepared example each epoch and trains the smaller final batch', async () => {
    const { add, frame, prepare, train, training, window } = setup();
    [1000, 1100, 1200, 1300].forEach(at => add(frame(at)));
    [0, 1, 2].forEach(index => window(index, [3]));
    prepare();
    const replay = training();
    await replay.trainSacEpoch();
    await replay.trainSacEpoch();

    const batches = train.mock.calls.map(([batch]) => batch.map(({ input, next }) =>
        [input.recurrent!.capturedAt, next?.input.recurrent!.capturedAt] as const));
    expect(batches.map(batch => batch.length)).toEqual([2, 1, 2, 1]);
    const epoch = [[1000, undefined], [1100, undefined], [1200, undefined]];
    expect(batches.slice(0, 2).flat().sort(([a], [b]) => a - b)).toEqual(epoch);
    expect(batches.slice(2).flat().sort(([a], [b]) => a - b)).toEqual(epoch);
});

it('uses the saved category proportions to mix SAC batches and excludes zero-weight origins', async () => {
    const weights = { ...emptyRecordedSamplingWeights(), Warmup: 75, Hairpin: 25 };
    const { add, frame, train, prepare, training, window } = setup(4, weights);
    [' warmup ', 'Hairpin', undefined].forEach((clipLabel, clip) => {
        for (let offset = 0; offset <= 4; offset++) add(frame((clip + 1) * 1000 + offset * 100), { clipLabel, clipId: String(clip) });
        for (let offset = 0; offset < 4; offset++) window(clip * 5 + offset, [clip * 5 + 4]);
    });
    prepare();
    await training().trainSacEpoch();

    const categoryGroups = train.mock.calls.map(([batch]) => batch
        .map(({ input }) => Math.floor(input.recurrent!.capturedAt / 1000)).sort());
    expect(categoryGroups).toEqual([[1, 1, 1, 2], [1, 2, 2, 2]]);
});

it('reports when there are no prepared examples with a positive sampling weight', async () => {
    const { add, frame, prepare, train, training, window } = setup(4, { ...emptyRecordedSamplingWeights(), Warmup: 100 });
    [1000, 1100].forEach(at => add(frame(at)));
    window(0, [1]);
    prepare();

    await expect(training().trainSacEpoch()).rejects.toThrow(/positive sampling weight/i);
    expect(train).not.toHaveBeenCalled();
});
