import { cloneConfig } from './driving-model-config';
import { drivingReward, type DrivingObservationMetadata } from './driving-observation';
import { prepareRecordedTraining } from './driving-prepare-recorded-training';
import { readPreparedRecordedInput, type PreparedRecordedSamples } from './driving-prepared-samples';
import type { RecordedEpochPartition } from './driving-recorded-epochs';
import { archiveRecordedVisionFrame } from './driving-recorded-input-archive';
import { parseRecordedDrivingSession, readRecordedDrivingObservation } from './recorded-driving-session';
import { trainingFixture } from './training-fixtures';

const HORIZON = 51;

function nativeCaptures() {
    const config = cloneConfig();
    config.actions.planTimesSeconds = [0, 0.1];
    config.learning.discount = 0.64;
    config.learning.discountIntervalSeconds = 0.2;
    const { observation: { vision, ...observation } } = trainingFixture();
    const archived = archiveRecordedVisionFrame(vision);
    const prepared: PreparedRecordedSamples = { frames: [], labels: [...vision.classNames], partitions: [], samples: [{
        partition: 'train', input: { frame: 3, history: [0, 1, 2] }, startSeconds: 0.075, endSeconds: 0.275,
        targets: [{ step: 0, frame: 7 }, { step: 1, frame: 11 }],
    }] };
    // 40 FPS video paired with 100 ms policy origins.
    for (let index = 0; index < 16; index++) {
        const at = index * 25;
        const historyOnly = index % 4 !== 3;
        const { session, context, centerlineKey } = observation;
        const features = observation.features.slice();
        features[3] = index / 16;
        const history = { capturedAt: at, measuredAt: at, session, context, centerlineKey, features };
        prepared.frames.push({ recordingId: 'recording', sourceId: 'source', clipId: 'corner', telemetryIndex: 100 + index,
            videoSeconds: at / 1000, startsRange: index === 0, historyOnly, vision: archived,
            ...(historyOnly ? { history } : { observation: { ...observation, ...history,
                normalizedPosition: 0.25 + index / 2000, offTrack: index === 11 } }) });
        prepared.partitions.push('train');
    }
    const consecutive = new Set([7, 11, 15]);
    return { config, prepared, consecutive, train: () => prepareRecordedTraining(prepared, config, consecutive, 'qr-sac')[0] };
}

it('scores only recorded driving regardless of outcome', () => {
    const { train, config, prepared: { frames } } = nativeCaptures();
    const first = drivingReward(frames[3].observation!, frames[7].observation!, config).total;
    const second = drivingReward(frames[7].observation!, frames[11].observation!, config);
    expect(second.offTrack).toBeLessThan(0);
    const neutral = train();
    expect(neutral.reward).toBeCloseTo(first + 0.8 * second.total);
    expect(neutral.discount).toBe(0);
    for (const outcome of ['success', 'failed'] as const) {
        frames.forEach(frame => Object.assign(frame, { clipOutcome: outcome }));
        expect(train()).toStrictEqual(neutral);
    }
});

it.each(['qr-sac', 'iql'] as const)('uses only the origin observation and ends %s returns inside a continuing clip', async method => {
    const { config, prepared, consecutive } = nativeCaptures();
    const { frames } = prepared;
    const train = () => prepareRecordedTraining(prepared, config, consecutive, method)[0];
    const sample = train();
    expect(sample).not.toHaveProperty('next');
    expect(sample.discount).toBe(0);
    expect(sample.stepDiscounts).toEqual([0.8, 0]);
    expect(sample.input).toEqual({ frame: 3, history: [0, 1, 2] });
    const input = await readPreparedRecordedInput(frames, sample.input);
    expect(input.history.map(frame => frame.capturedAt)).toEqual([0, 25, 50]);
    expect(input.history.map(frame => frame.features[3])).toEqual([0, 1 / 16, 2 / 16]);
    expect(input.features[3]).toBe(3 / 16);
    expect(input.recurrent?.capturedAt).toBe(75);

    // The last target is frame 11. The next measured frame is still in this training clip.
    frames[15].observation = { ...frames[15].observation!, offTrack: true, speed: 0,
        controls: { throttle: 0, brake: 1, steering: -1 } };
    expect(train()).toStrictEqual(sample);
    consecutive.delete(15);
    expect(train()).toStrictEqual(sample);
});

it.each(['qr-sac', 'iql'] as const)('keeps the starting gear for each %s actor interval separate from critic rewards', method => {
    const { config, prepared, consecutive } = nativeCaptures();
    const train = () => prepareRecordedTraining(prepared, config, consecutive, method)[0];
    const before = train();
    prepared.frames[3].observation!.gear = 4;
    prepared.frames[7].observation!.gear = 1;
    const after = train();
    expect(after.plan.map(step => step.measuredGear)).toEqual([4, 1]);
    expect(after.plan.map(step => step.action.gear)).toEqual([1, 1]);
    expect(after.stepRewards).toEqual(before.stepRewards);
    expect(after.reward).toEqual(before.reward);
    prepared.frames[3].observation!.gearAvailable = false;
    expect(train().plan[0].measuredGear).toBe(0);
});

it.each(['qr-sac', 'iql'] as const)('keeps reversals and steering with pedals out of %s step and plan critic targets', method => {
    const { config, prepared, consecutive } = nativeCaptures();
    prepared.samples[0].targets.push({ step: 2, frame: 15 });
    config.actions.planTimesSeconds.push(0.2);
    const train = () => prepareRecordedTraining(prepared, config, consecutive, method)[0];
    const before = train();
    [3, 7, 11, 15].forEach((frame, i) => {
        prepared.frames[frame].observation!.controls = { steering: i % 2 ? 1 : -1, throttle: i % 2, brake: 0 };
    });
    const after = train();
    expect(after.plan).toHaveLength(3);
    expect(after.plan).not.toEqual(before.plan);
    expect(after.stepRewards).toEqual(before.stepRewards);
    expect(after.reward).toEqual(before.reward);
});

it.each(['qr-sac', 'iql'] as const)('keeps the interval and plan returns aligned for %s, including intermediate telemetry', method => {
    const { config, prepared, consecutive } = nativeCaptures();
    const { frames } = prepared;
    const reward = (from: number, to: number) => drivingReward(frames[from].observation!, frames[to].observation!, config).total;
    const train = () => prepareRecordedTraining(prepared, config, consecutive, method)[0];
    const complete = train();
    expect(complete.stepDiscounts).toEqual([0.8, 0]);
    expect(complete.stepRewards).toEqual([reward(3, 7), reward(7, 11)]);
    expect(complete.reward).toBeCloseTo(reward(3, 7) + 0.8 * reward(7, 11));

    prepared.samples[0].targets = [{ step: 0, frame: 11 }, { step: 1, frame: 15 }];
    const terminal = train();
    expect(terminal).not.toHaveProperty('next');
    expect(terminal.discount).toBe(0);
    expect(terminal.stepDiscounts).toEqual([0.64, 0]);
    expect(terminal.stepRewards).toEqual([reward(3, 7) + 0.8 * reward(7, 11), reward(11, 15)]);
    expect(terminal.reward).toBeCloseTo(terminal.stepRewards[0] + 0.64 * terminal.stepRewards[1]);
});

it.each(['missing vision', 'skipped frame', 'next clip', 'validation', 'capture gap', 'end of range', 'new session'])(
    'preserves a complete return despite %s near the sample boundary', boundary => {
        const { train, prepared: { frames, partitions }, consecutive } = nativeCaptures();
        const { reward, plan } = train();
        if (boundary === 'missing vision') frames[9].vision = undefined;
        if (boundary === 'skipped frame') frames[9].telemetryIndex = 107;
        if (boundary === 'next clip') frames[15].clipId = 'other';
        if (boundary === 'validation') partitions[15] = 'validation';
        if (boundary === 'capture gap') consecutive.delete(15);
        if (boundary === 'end of range') frames[12].startsRange = true;
        if (boundary === 'new session') frames[15].observation!.session = 'other';
        const terminal = train();
        expect(terminal).toMatchObject({ reward, plan, discount: 0, stepDiscounts: [0.8, 0] });
        expect(terminal).not.toHaveProperty('next');
    },
);

it('stops before held-out history and excludes its following rewards and controls', () => {
    const { train, config, prepared: { frames, partitions } } = nativeCaptures();
    partitions[9] = 'validation';
    const transition = train();
    expect(transition.reward).toBeCloseTo(drivingReward(frames[3].observation!, frames[7].observation!, config).total);
    expect(transition.plan).toHaveLength(1);
    expect(transition.stepRewards).toEqual([transition.reward]);
    expect(transition.stepDiscounts).toEqual([0]);
    expect(transition.discount).toBe(0);
    expect(transition).not.toHaveProperty('next');
});

function fixture() {
    const config = cloneConfig();
    const { observation: { vision, ...observation } } = trainingFixture();
    const prepared: PreparedRecordedSamples = { frames: [], labels: [...vision.classNames], partitions: [], samples: [] };
    const consecutive = new Set<number>();
    function add(recordingId: string, overrides: (step: number) => Partial<DrivingObservationMetadata>,
        { partition = 'train', clipLabel, sourceId = recordingId }: {
            partition?: RecordedEpochPartition; clipLabel?: string; sourceId?: string;
        } = {}) {
        const first = prepared.frames.length;
        for (let index = 0; index <= HORIZON; index++) {
            const at = index * 100;
            const frame = first + index;
            const metadata = { ...observation, capturedAt: at, measuredAt: at, session: recordingId,
                normalizedPosition: 0.25 + index / 2000, offTrack: false, ...overrides(index) };
            prepared.frames.push({ recordingId, sourceId, clipId: recordingId, clipLabel, videoSeconds: at / 1000,
                startsRange: index === 0, historyOnly: false, observation: metadata });
            prepared.partitions.push(partition);
            if (index) consecutive.add(frame);
        }
        const sample = { partition, input: { frame: first, history: [] }, startSeconds: 0, endSeconds: HORIZON / 10,
            targets: Array.from({ length: HORIZON }, (_, step) => ({ step, frame: first + step + 1 })) };
        prepared.samples.push(sample);
        return sample;
    }
    return { add, config, consecutive, prepared, train: () => prepareRecordedTraining(prepared, config, consecutive, 'qr-sac') };
}

function controls(index: number, release: number): Pick<DrivingObservationMetadata, 'controls'> {
    const brake = index === 0 ? 0 : index === 1 ? 0.4 : index < release ? 0.8 : 0;
    return { controls: { brake, throttle: index > release ? 0.5 : 0, steering: index <= 20 ? index / 40 : (HORIZON - index) / 62 } };
}

it('ranks the same measured full plans and prefixes for imitation and reinforcement learning, excluding validation', () => {
    const { add, prepared, config, consecutive, train } = fixture();
    add('complete', index => controls(index, 21));
    const gap = add('gap', index => controls(index, 32));
    consecutive.delete(gap.input.frame + HORIZON - 1);
    add('held-out', index => controls(index, 21), { partition: 'validation' });
    const expected = train().map(({ reward, discount, stepRewards, stepDiscounts, ...sample }) => sample);
    const demonstrations = prepareRecordedTraining(prepared, config, consecutive, 'direct-imitation');
    expect(demonstrations.map(sample => sample.plan.length)).toEqual([51, 49]);
    expect(demonstrations).toEqual(expected);
    expect(demonstrations.map(sample => sample.rank).sort((a, b) => a - b)).toEqual([1, 10]);
});

it('ranks equal totals by rising rewards and falling penalties over the full telemetry clock', () => {
    const { add, train } = fixture();
    for (const late of [true, false]) {
        add('reward ' + late, i => ({ normalizedPosition: (late ? Math.max(0, i - 26) : Math.min(i, 25)) / 1000 }),
            { clipLabel: 'Straight' });
        add('penalty ' + late, i => ({ normalizedPosition: null, offTrack: late ? i > 26 : i <= 25 }),
            { clipLabel: 'Hairpin' });
    }
    const [rising, deteriorating, falling, recovering] = train();
    const sum = (values: readonly number[]) => values.reduce((a, b) => a + b, 0);
    expect(sum(rising.stepRewards)).toBeCloseTo(sum(falling.stepRewards));
    expect(sum(deteriorating.stepRewards)).toBeCloseTo(sum(recovering.stepRewards));
    expect([rising.rank, falling.rank, deteriorating.rank, recovering.rank]).toEqual([10, 1, 1, 10]);
});

it('uses intermediate measurements and the last step for ranking before applying any weights', () => {
    const { add, train, config } = fixture();
    config.recordedSamplingWeights.Warmup = 0;
    for (const hit of [20, HORIZON, -1]) {
        const sample = add('penalty at ' + hit, i => ({ offTrack: i === hit }), { clipLabel: 'Warmup' });
        sample.targets = [{ step: 0, frame: sample.input.frame + 1 }, { step: 1, frame: sample.input.frame + HORIZON }];
    }
    expect(train().map(sample => sample.rank)).toEqual([5, 1, 10]);
});

it('uses telemetry seconds for rate and gives the same score when a constant rate is sampled unevenly', () => {
    const { add, config, train } = fixture();
    config.learning.discount = 1;
    for (const [name, times] of [['even', [0, 100, 200]], ['uneven', [0, 25, 200]], ['faster', [0, 50, 100]]] as const) {
        const sample = add(name, i => ({ measuredAt: times[i] ?? i * 100, normalizedPosition: null, offTrack: i > 0 }));
        sample.targets.length = 2;
    }
    const [even, uneven, faster] = train();
    expect(even.score).toBeCloseTo(even.reward + even.reward / 0.2);
    expect(uneven.score).toBe(even.score);
    expect(faster.score).toBeCloseTo(faster.reward + faster.reward / 0.1);
});

it('scores control penalties separately from discounted critic targets', () => {
    const { add, train, config } = fixture();
    for (const steer of [0.9, 0]) add('steer ' + steer, () => ({ controls: { steering: steer, brake: 0, throttle: 1 } }));
    const [costly, smooth] = train();
    expect(costly.reward).toBe(smooth.reward);
    expect([costly.rank, smooth.rank]).toEqual([1, 10]);
    config.learning.discount = 0.5;
    expect(train().map(sample => sample.score)).toEqual([costly.score, smooth.score]);
});

it.each(['qr-sac', 'iql'] as const)('scores steady progress through the final %s plan step despite speed changes', method => {
    const { add, prepared, config, consecutive } = fixture();
    config.learning.discount = 1;
    // Each interval advances 0.001 lap at 0.01 lap/s, earning half of the distance bonus.
    const progress = 0.25 * 100 * 0.001 * 0.5;
    // After 3 seconds the speed rises by 1 km/h every 100 ms.
    add('late acceleration', index => {
        const speed = 80 + Math.max(0, index - 30);
        return { normalizedPosition: 0.4 + index / 1000, speed, localVelocity: [0, speed / 3.6, 0], offTrack: null };
    });
    const [sample] = prepareRecordedTraining(prepared, config, consecutive, method);
    expect(sample.stepRewards).toHaveLength(HORIZON);
    sample.stepRewards.forEach(reward => expect(reward).toBeCloseTo(progress, 8));
    expect(sample.reward).toBeCloseTo(HORIZON * progress, 8);
});

it.each(['qr-sac', 'iql'] as const)('rewards on-track progress at 60 km/h throughout a %s plan', method => {
    const { add, prepared, config, consecutive } = fixture();
    config.learning.discount = 1;
    add('on track', index => ({
        normalizedPosition: 0.05 + index / 1000, aggression: 100, speed: 60, localVelocity: [0, 60 / 3.6, 0],
    }));
    const [sample] = prepareRecordedTraining(prepared, config, consecutive, method);
    // Each 100 ms earns 0.1 on track and 0.0125 for progress.
    const expected = 0.1 + 0.0125;
    expect(sample.stepRewards).toHaveLength(HORIZON);
    sample.stepRewards.forEach(reward => expect(reward).toBeCloseTo(expected, 8));
    expect(sample.reward).toBeCloseTo(HORIZON * expected, 8);
});

it.each(['qr-sac', 'iql'] as const)('keeps all 51 %s interval targets and stops a measured prefix before held-out frames', method => {
    const { add, prepared, config, consecutive } = fixture();
    add('complete', index => ({ offTrack: index === HORIZON }));
    const split = add('split', index => ({ offTrack: index === HORIZON }));
    prepared.partitions[split.input.frame + HORIZON] = 'validation';
    const [complete, prefix] = prepareRecordedTraining(prepared, config, consecutive, method);
    expect(complete.stepRewards).toHaveLength(HORIZON);
    expect(complete.stepRewards[HORIZON - 1]).toBeLessThan(0);
    expect(prefix.stepRewards).toEqual(complete.stepRewards.slice(0, -1));
    for (const sample of [complete, prefix]) {
        expect(sample.plan).toHaveLength(sample.stepRewards.length);
        expect(sample.stepDiscounts).toHaveLength(sample.plan.length);
        expect(sample.stepDiscounts[sample.plan.length - 1]).toBe(0);
        expect(sample.discount).toBe(0);
        expect(sample).not.toHaveProperty('next');
    }
});

it('preserves measured braking and steering through the final step of each complete plan', () => {
    const { add, train } = fixture();
    add('early', index => controls(index, 21));
    add('held', index => controls(index, 32));
    const [early, held] = train();
    expect(early.plan).toHaveLength(HORIZON);
    expect(held.plan).toHaveLength(HORIZON);
    expect(early.plan.map(({ step }) => step)).toEqual(Array.from({ length: HORIZON }, (_, index) => index));
    expect(early.plan.slice(0, 20)).toEqual(held.plan.slice(0, 20));
    expect(held.plan[0].action.pedal).toBe(-0.4);
    expect(held.plan[20].action.pedal).toBe(-0.8);
    expect(early.plan[20].action.pedal).toBe(0);
    expect(held.plan[31].action.pedal).toBe(0);
    expect(held.plan[50].action).toEqual({ pedal: 0.5, steering: 0, gear: 1 });
});

it('keeps measured prefixes and stops at telemetry gaps, missing directions or the end of the clip', () => {
    const { add, consecutive, train } = fixture();
    const kept = add('valid', index => ({
        ...controls(index, 32), gear: index === 6 || index === 7 ? 0 : index < 6 ? 3 : 4,
    }));
    add('short', index => controls(index, 21)).targets.pop();
    const gap = add('gap', index => controls(index, 21));
    consecutive.delete(gap.input.frame + HORIZON - 1);
    add('validation', index => controls(index, 21), { partition: 'validation' });
    add('missing gear', index => ({ ...controls(index, 21), gearAvailable: index !== HORIZON }));
    add('centerline update', index => ({ ...controls(index, 21), centerlineKey: index < HORIZON ? 'old-map' : 'new-map' }));
    const learned = train();
    expect(learned.map(({ plan }) => plan.length)).toEqual([51, 50, 49, 50, 50]);
    const [maneuver] = learned;
    expect(maneuver.input).toEqual(kept.input);
    expect(maneuver.plan.slice(4, 8).map(({ action }) => action.gear)).toEqual([1, 1, 1, 1]);
});

it('keeps training features and complete plan targets identical when only car XYZ changes', () => {
    const { live, circuitMap, observation } = trainingFixture();
    function collect(x: number, y: number, z: number) {
        const { add, config, prepared, train } = fixture();
        const offsets = [21, 32];
        for (const release of offsets) {
            const session = parseRecordedDrivingSession(Array.from({ length: HORIZON + 1 }, (_, index) => {
                const speed = release === 21 && index === HORIZON ? 5 : 30;
                const command = controls(index, release).controls;
                return JSON.stringify({ ...live.currentTelemetry, Graphics_analyst_session_time: index / 10,
                    Graphics_player_car_id: 4, Graphics_car_id: Array.from({ length: 60 }, (_, slot) => slot),
                    Graphics_car_coordinates: Array.from({ length: 60 }, () => ({ x, y, z })),
                    Physics_local_velocity_y: speed, Physics_speed_kmh: speed * 3.6, Physics_gas: command.throttle,
                    Physics_brake: command.brake, Physics_steer_angle: command.steering });
            }).join('\n'), 'acc');
            add(session.id, index => readRecordedDrivingObservation(session, session.rows[index], observation.vision, circuitMap,
                config.aggression, config, { requireVision: false }).observation!);
        }
        return train().map(({ input, clipId, ...maneuver }) => ({ ...maneuver, features: prepared.frames[input.frame].observation!.features }));
    }
    const original = collect(1, 2, 3);
    expect(original).toHaveLength(2);
    expect(original.every(({ plan }) => plan.length === HORIZON)).toBe(true);
    expect(collect(500000, -375, 98700)).toEqual(original);
});

