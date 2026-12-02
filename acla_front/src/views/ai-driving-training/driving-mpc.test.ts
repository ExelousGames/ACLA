import { DrivingDynamicsModel, readDrivingDynamicsState } from './driving-mpc';
import { DEFAULT_DRIVING_CONFIG, DRIVING_MAX_GEAR, drivingFeatureSizes, drivingObservationInputs } from './driving-model-config';
import type { DrivingAction } from './driving-observation';

const config = DEFAULT_DRIVING_CONFIG;
const controls: DrivingAction = { pedal: 0, steering: 0, gear: 2 };
const actorPlan = [0, 0.1, 0.2, 0.3, 0.4, 0.5].map((timeSeconds) => ({ timeSeconds, action: { ...controls } }));
const drivingLimits = { maxGear: 2, currentGear: 2 };

function readyCheckpoint() {
    const checkpoint = new DrivingDynamicsModel(config).checkpoint();
    checkpoint.steps = 64;
    checkpoint.minControl = [-1, -1];
    checkpoint.maxControl = [1, 1];
    return checkpoint;
}

function observation(values: Record<string, number[]> = {}) {
    const sizes = drivingFeatureSizes(config);
    const features = config.observation.features.flatMap((name) => values[name] ?? Array<number>(sizes[name]).fill(0));
    expect(features).toHaveLength(drivingObservationInputs(config));
    return { features };
}

it('learns from observed actions and variable-duration transitions before refining a plan', () => {
    const model = new DrivingDynamicsModel(config);
    const input = observation();
    expect(model.plan(input, actorPlan, { maxGear: 2, currentGear: 2 })).toBeUndefined();
    expect(model.observe(input, controls, input, 0, 0)).toBe(false);
    for (let index = 0; index < 400; index++) {
        const steering = (index % 2 ? 1 : -1) * (0.2 + (index % 9) / 15);
        const elapsed = index % 3 === 0 ? 0.05 : 0.15;
        const yaw = ((index * 11) % 17 - 8) * 0.05;
        const current = observation({ yawRate: [yaw] });
        const next = observation({ yawRate: [yaw + steering * elapsed] });
        expect(model.observe(current, { ...controls, steering }, next, steering * 4 * elapsed, elapsed)).toBe(true);
    }
    expect(model.ready).toBe(true);
    expect(model.steps).toBe(400);
    const actions = model.plan(input, actorPlan, { maxGear: 2, currentGear: 2 });
    expect(actions?.[0].steering).toBeGreaterThan(0);
    expect(actions).toHaveLength(actorPlan.length);
    expect(actions?.every(({ gear }) => gear === 2)).toBe(true);
    expect(actorPlan[0].action).toEqual(controls);

    const checkpoint = model.checkpoint();
    const restored = new DrivingDynamicsModel(config, readDrivingDynamicsState(checkpoint, config));
    checkpoint.outputWeights[0][0] = NaN;
    expect(() => readDrivingDynamicsState(checkpoint, config)).toThrow(/learned driving dynamics checkpoint/);
    expect(restored.plan(input, actorPlan, { maxGear: 2, currentGear: 2 })).toEqual(actions);
    expect(model.checkpoint()).toEqual(restored.checkpoint());
});

it('fits ordered acknowledged controls using only the measured final state and aggregate reward', () => {
    const seed = new DrivingDynamicsModel(config).checkpoint();
    const motionSize = seed.outputWeights.length - 1;
    const speed = 3, yaw = 9;
    const steeringColumn = motionSize + 5;
    seed.outputWeights[yaw][steeringColumn] = 1;
    seed.outputWeights[speed][yaw] = 1;
    seed.outputWeights[motionSize][yaw] = 1;
    const first = { action: { ...controls, steering: 0.5 }, durationSeconds: 0.05 };
    const second = { action: { ...controls, steering: -1 }, durationSeconds: 0.025 };
    const input = observation();

    // Both schedules average to zero steering but have different measured
    // speed and rewards. The two samples are exact fits in their original order.
    const ordered = new DrivingDynamicsModel(config, seed);
    const following = observation({ speed: [0.0625] });
    expect(ordered.observeCommands(input, [first, second], following, 0.0625)).toBe(true);
    expect(ordered.checkpoint()).toMatchObject({ steps: 1, rewardErrorSquared: 0, minControl: [0, -1], maxControl: [0, 0.5],
        inputWeights: seed.inputWeights, outputWeights: seed.outputWeights });
    const reversed = new DrivingDynamicsModel(config, seed);
    expect(reversed.observeCommands(input, [second, first], observation({ speed: [-0.125] }), -0.125)).toBe(true);
    expect(reversed.checkpoint().outputWeights).toEqual(seed.outputWeights);

    // The state endpoint still matches. A reward correction at the second
    // command can train the first command's earlier effect on yaw.
    const delayed = new DrivingDynamicsModel(config, seed);
    expect(delayed.observeCommands(input, [first, second], following, 0)).toBe(true);
    expect(delayed.checkpoint().outputWeights[yaw][steeringColumn]).toBeLessThan(1);
    expect(delayed.checkpoint().rewardErrorSquared).toBeGreaterThan(0);
});

it('reuses the single-control fit for repeated holds and rejects invalid control spans', () => {
    const input = observation(), next = observation({ yawRate: [0.2] });
    const repeated = new DrivingDynamicsModel(config), direct = new DrivingDynamicsModel(config);
    expect(repeated.observeCommands(input, [{ action: controls, durationSeconds: 0.05 },
        { action: controls, durationSeconds: 0.05 }], next, 0.25)).toBe(true);
    expect(direct.observe(input, controls, next, 0.25, 0.1)).toBe(true);
    expect(repeated.checkpoint()).toEqual(direct.checkpoint());
    expect(repeated.observeCommands(input, [{ action: controls, durationSeconds: Infinity }], next, 0.25)).toBe(false);
    expect(repeated.observeCommands(input, [{ action: { ...controls, gear: 11 }, durationSeconds: 0.1 }], next, 0.25)).toBe(false);
    expect(repeated.observeCommands(input, [{ action: controls, durationSeconds: config.runtime.maxTransitionSeconds + 0.1 }], next, 0.25)).toBe(false);
    expect(repeated.checkpoint()).toEqual(direct.checkpoint());
});

it('learns to choose and hold a better gear from acknowledged mixed-gear intervals', async () => {
    const model = new DrivingDynamicsModel(config);
    const input = observation({ rpm: [0.6] });
    for (let index = 0; index < 800; index++) {
        const shift = index % 2 === 0;
        const gear = shift ? 3 : 2;
        const commands = [{ action: controls, durationSeconds: 0.02 }, { action: { ...controls, gear }, durationSeconds: 0.08 }];
        expect(model.observeCommands(input, commands, input, shift ? 0.4 : -0.4, 2, gear)).toBe(true);
    }
    const checkpoint = model.checkpoint();
    expect(checkpoint.forwardShiftSamples?.[1]).toEqual([0, 400]);
    const restored = new DrivingDynamicsModel(config, checkpoint);
    const limits = { maxGear: 3, currentGear: 2 };
    const plan = await restored.planTrainingAsync(input, actorPlan, limits, () => true);
    expect(plan?.map(({ gear }) => gear)).toEqual([3, 3, 3, 3, 3, 3]);
    expect(restored.plan(input, actorPlan, limits)?.[0].gear).toBe(3);
    expect(restored.plan(input, actorPlan, drivingLimits)?.[0]?.gear ?? 2).toBe(2);
    expect(actorPlan.every(({ action }) => action.gear === 2)).toBe(true);
    const pending = { action: { ...controls, gear: 3 }, durationSeconds: 0.1 };
    expect(restored.observeCommands(input, [pending], input, 0, 2, 2)).toBe(true);
    expect(restored.checkpoint().forwardShiftSamples?.[1]).toEqual([0, 400]);
    expect(() => readDrivingDynamicsState({ ...checkpoint, forwardShiftSamples: [[0, -1]] }, config)).toThrow(/dynamics checkpoint/);
});

it('uses distinct measured high gears and can hold or downshift when the learned reward favors it', () => {
    const checkpoint = readyCheckpoint();
    const samples = Array.from({ length: DRIVING_MAX_GEAR }, (): [number, number] => [0, 0]);
    samples[7][1] = 4;
    samples[8][0] = 4;
    samples[9][0] = 4;
    checkpoint.forwardShiftSamples = samples;
    const motionSize = checkpoint.outputWeights.length - 1;
    checkpoint.outputWeights[motionSize][motionSize + 6] = -2;
    const model = new DrivingDynamicsModel(config, checkpoint);
    const input = observation({ gear: [1] });
    expect(model.encode(input, 9)?.motion).not.toEqual(model.encode(input, 10)?.motion);
    const highPlan = actorPlan.map((step) => ({ ...step, action: { ...step.action, gear: 9 } }));
    expect(model.plan(input, highPlan, { maxGear: 10, currentGear: 8 })?.[0].gear).toBe(8);
    expect(model.plan(input, highPlan, { maxGear: 10, currentGear: 9 })?.[0].gear).toBe(8);
    expect(model.plan(input, highPlan, { maxGear: 10, currentGear: 10 })).toBeUndefined();
});

it('accounts for the immediate cost and later reward of a shift over the training horizon', () => {
    const checkpoint = readyCheckpoint();
    const samples = Array.from({ length: DRIVING_MAX_GEAR }, (): [number, number] => [0, 0]);
    samples[1][1] = 4;
    checkpoint.forwardShiftSamples = samples;
    const motionSize = checkpoint.outputWeights.length - 1;
    const measuredGear = 7, targetGear = motionSize + 6;
    checkpoint.outputWeights[measuredGear][measuredGear] = -1;
    checkpoint.outputWeights[measuredGear][targetGear] = 1;
    checkpoint.outputWeights[motionSize][measuredGear] = 3;
    checkpoint.outputWeights[motionSize][targetGear] = -1;
    const model = new DrivingDynamicsModel(config, checkpoint);
    const limits = { maxGear: 3, currentGear: 2 };
    const input = observation();

    expect(model.plan(input, actorPlan.slice(0, 1), limits)).toBeUndefined();
    expect(model.plan(input, actorPlan, { ...limits, interpolate: true })?.[0].gear).toBe(3);
});

it('allows a first control change that only improves predicted reward in a later state', () => {
    const checkpoint = readyCheckpoint();
    const modelInput = observation();
    const motionSize = checkpoint.outputWeights.length - 1;
    const yaw = 9;
    const steering = motionSize + 5;
    checkpoint.outputWeights[yaw][steering] = 0.5;
    checkpoint.outputWeights[motionSize][yaw] = 2;
    const model = new DrivingDynamicsModel(config, checkpoint);
    const actions = model.plan(modelInput, actorPlan, { maxGear: 2, currentGear: 2 });
    expect(actions?.[0].steering).toBeGreaterThan(0);
    expect(actions?.[3].steering).toBeGreaterThan(0);
    expect(actions?.[actorPlan.length - 1]).toEqual(controls);
    // No delayed gain is available when the shift cuts the rollout after the first step.
    const shiftAtNextKnot = actorPlan.map((step, index) => index === 0 ? step : { ...step, action: { ...step.action, gear: 3 } });
    const shifted = model.plan(modelInput, shiftAtNextKnot, { maxGear: 3, currentGear: 2 });
    expect(shifted?.[0]).toEqual(controls);
    expect(shifted?.[1]).toEqual(shiftAtNextKnot[1].action);
    expect(shifted?.[2].steering).toBeGreaterThan(0);
    expect(shifted?.map(({ gear }) => gear)).toEqual(shiftAtNextKnot.map(({ action }) => action.gear));

    // Immediate predicted reward now drops when the first control turns in,
    // even though the later predicted states would make up for the loss.
    checkpoint.outputWeights[motionSize][steering] = -0.02;
    const riskier = new DrivingDynamicsModel(config, checkpoint).plan(modelInput, actorPlan, { maxGear: 2, currentGear: 2 });
    expect(riskier?.[0].steering ?? 0).toBe(0);
});

it('keeps throttle refinements and gears within execution limits', () => {
    const checkpoint = readyCheckpoint();
    const motionSize = checkpoint.outputWeights.length - 1;
    checkpoint.outputWeights[motionSize][motionSize + 4] = 1;
    const model = new DrivingDynamicsModel(config, checkpoint);
    const input = observation();
    expect(model.plan(input, actorPlan, drivingLimits)?.[0].pedal).toBeGreaterThan(0);
    expect(model.plan(input, actorPlan, { ...drivingLimits, throttleLimited: true })).toBeUndefined();
    expect(model.plan(input, actorPlan, { maxGear: 1, currentGear: 2 })).toBeUndefined();
    for (const currentGear of [1, undefined]) {
        const plan = model.plan(input, actorPlan, { maxGear: 2, currentGear });
        expect(plan?.[0]).toEqual(controls);
        expect(plan?.[1].pedal).toBeGreaterThan(0);
    }
});

it('refines all 51 default steps, including the final hold and a singleton hold', () => {
    const checkpoint = readyCheckpoint();
    const motionSize = checkpoint.outputWeights.length - 1;
    checkpoint.outputWeights[motionSize][motionSize + 5] = 1;
    const model = new DrivingDynamicsModel(config, checkpoint);
    const input = observation();
    const fullPlan = config.actions.planTimesSeconds.map((timeSeconds) => ({ timeSeconds, action: { ...controls } }));
    const trainingLimits = { ...drivingLimits, interpolate: true };
    const actions = model.plan(input, fullPlan, trainingLimits);
    expect(actions).toHaveLength(51);
    expect(actions?.every(({ steering }) => steering > 0)).toBe(true);
    expect(actions?.[50].steering).toBeGreaterThan(0);
    expect(model.plan(input, actorPlan.slice(0, 1), trainingLimits)?.[0].steering).toBeGreaterThan(0);
});

it('scores the preceding interpolated span before changing a later knot', () => {
    const checkpoint = readyCheckpoint();
    const motionSize = checkpoint.outputWeights.length - 1;
    const yaw = 9, steering = motionSize + 5;
    checkpoint.outputWeights[yaw][steering] = 0.5;
    checkpoint.outputWeights[motionSize][yaw] = 2;
    checkpoint.outputWeights[motionSize][steering] = -0.02;
    const model = new DrivingDynamicsModel(config, checkpoint);
    const input = observation();
    const firstTwo = actorPlan.slice(0, 2);

    // A held final command can take an immediate reward with no later state.
    expect(model.plan(input, firstTwo, drivingLimits)?.[1].steering).toBeLessThan(0);
    // Moving either knot in training must also account for the ramp and the
    // state it produces. Both directions regress one of the scored substeps.
    expect(model.plan(input, firstTwo, { ...drivingLimits, interpolate: true })).toBeUndefined();
});

it('forecasts a final held training command until a late plan refresh', () => {
    const checkpoint = readyCheckpoint();
    const motionSize = checkpoint.outputWeights.length - 1;
    const yaw = 9;
    checkpoint.outputWeights[yaw][motionSize + 5] = 0.5;
    checkpoint.outputWeights[motionSize][yaw] = 2;
    const input = observation();
    const singleton = actorPlan.slice(0, 1);
    const model = new DrivingDynamicsModel(config, checkpoint);

    expect(model.plan(input, singleton, drivingLimits)).toBeUndefined();
    expect(model.plan(input, singleton, { ...drivingLimits, interpolate: true })?.[0].steering).toBeGreaterThan(0);
});

it('yields during training forecasts and cancels a stale search', async () => {
    const checkpoint = readyCheckpoint();
    const motionSize = checkpoint.outputWeights.length - 1;
    checkpoint.outputWeights[motionSize][motionSize + 5] = 1;
    const model = new DrivingDynamicsModel(config, checkpoint);
    const input = observation();
    const expected = model.plan(input, actorPlan, { ...drivingLimits, interpolate: true });
    expect(expected).toBeDefined();
    let active = true, time = 0;
    const clock = jest.spyOn(performance, 'now').mockImplementation(() => (time += 8));
    try {
        const stale = model.planTrainingAsync(input, actorPlan, drivingLimits, () => active);
        active = false;
        await expect(stale).resolves.toBeUndefined();
        await expect(model.planTrainingAsync(input, actorPlan, drivingLimits, () => true)).resolves.toEqual(expected);
    } finally { clock.mockRestore(); }
});

it.each([false, true])('vetoes training actions for a causal penalty beyond evaluation lookahead (through a shift=%s)', (shift) => {
    const checkpoint = readyCheckpoint();
    const motionSize = checkpoint.outputWeights.length - 1;
    const steering = motionSize + 5;
    checkpoint.outputWeights[0][steering] = 1;
    for (let state = 0; state < 5; state++) {
        checkpoint.outputWeights[state][state] = -1;
        if (state > 0) checkpoint.outputWeights[state][state - 1] = 1;
    }
    // Steering is immediately rewarding but becomes costly at the fifth
    // forecast substep; the latent motion must survive a scheduled shift.
    checkpoint.outputWeights[motionSize][steering] = 1;
    checkpoint.outputWeights[motionSize][4] = -2;
    const plan = actorPlan.map((step, index) => shift && index >= 2 ? { ...step, action: { ...step.action, gear: 3 } } : step);
    const model = new DrivingDynamicsModel(config, checkpoint);
    const input = observation();
    const limits = { ...drivingLimits, maxGear: 3 };

    expect(model.plan(input, plan, limits)?.[0].steering).toBeGreaterThan(0);
    expect(model.plan(input, plan, { ...limits, interpolate: true })?.[0].steering ?? 0).toBe(0);
});

it('carries the selected state forward when refining later knots', () => {
    const checkpoint = readyCheckpoint();
    const motionSize = checkpoint.outputWeights.length - 1;
    const yaw = 9;
    checkpoint.outputWeights[yaw][motionSize + 5] = 0.5;
    checkpoint.outputWeights[motionSize][yaw] = 2;
    const model = new DrivingDynamicsModel(config, checkpoint);
    // The first improvement saturates the useful yaw range. Starting every
    // subsequent search from this same initial observation would keep turning.
    const actions = model.plan(observation({ yawRate: [0.95] }), actorPlan, drivingLimits);
    expect(actions?.[0].steering).toBeGreaterThan(0);
    expect(actions?.slice(1)).toEqual(actorPlan.slice(1).map(({ action }) => action));
});

it('does not use a reward first predicted beyond the 400 ms window', () => {
    const checkpoint = readyCheckpoint();
    const motionSize = checkpoint.outputWeights.length - 1;
    // Four state transitions separate a steering change from the reward rate.
    checkpoint.outputWeights[0][motionSize + 5] = 1;
    for (let state = 0; state < 4; state++) {
        checkpoint.outputWeights[state][state] = -1;
        if (state > 0) checkpoint.outputWeights[state][state - 1] = 1;
    }
    checkpoint.outputWeights[motionSize][3] = 2;
    const model = new DrivingDynamicsModel(config, checkpoint);
    expect(model.plan(observation(), actorPlan, drivingLimits)).toBeUndefined();
});

it('ignores memory and all reserved position-related feature slots', () => {
    const model = new DrivingDynamicsModel(config);
    const baseline = model.encode(observation({ speed: [0.25] }));
    const poisoned = observation({ speed: [0.25], position: [31, -24], referenceSpeed: [NaN], targetSpeed: [Infinity] });
    poisoned.features.unshift(NaN, Infinity, -Infinity);
    expect(model.encode(poisoned)).toEqual(baseline);
});
