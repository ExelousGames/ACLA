import { mockDrivingGpu } from './driving-gpu-test-model';
import { DrivingGpuModel } from './driving-gpu-model';
import { DrivingTrainingLoop } from './driving-training-loop';
import { DrivingPolicy, PlanStepCredit, PolicyDecision } from './driving-policy';
import { drivingControllerAction, type DrivingObservation, NEUTRAL, ObservationResult, readDrivingObservation } from './driving-observation';
import { circuitMapFixture, trainingFixture } from './training-fixtures';
import { normalizedAggression, referenceSpeedTargets } from './driving-reference';
import { ManualControls } from './driving-control';
import { DrivingControlOutput } from './driving-control-output';
import { DrivingMemory, DrivingPolicyInput } from './driving-memory';
import { cloneConfig, DRIVING_GEAR_COUNT, DRIVING_MIN_GEAR, drivingGearIndex } from './driving-model-config';
import { DrivingImpactMonitor } from './driving-impact-monitor';

// Keep these control/ownership tests on a short plan and learning cadence. The
// production collection window and multi-step replay targets are covered in driving-rollout.test.ts.
jest.mock('./driving-model-defaults.json', () => {
    const config = jest.requireActual('./driving-model-defaults.json');
    return { ...config, learning: { ...config.learning, sequenceSeconds: 0.001, explorationPlanIntervalSeconds: 0.1 },
        network: { ...config.network, hiddenUnits: 3, cameraProjectionUnits: 8 } };
});

const flush = async () => { for (let i = 0; i < 40; i++) await Promise.resolve(); };
beforeEach(() => {
    jest.useFakeTimers();
    mockDrivingGpu();
    jest.spyOn(DrivingPolicy.prototype, 'initializeGpu');
});
afterEach(() => { jest.restoreAllMocks(); jest.useRealTimers(); });

/** Observe acknowledged reward attribution before SAC builds full Bellman targets
 * and randomly resamples historical transitions. Keep real training running so
 * ownership, cancellation and weight checks remain covered. */
function collectedTransitions(policy: DrivingPolicy) {
    const transitions = jest.fn<void, [PolicyDecision, number, DrivingPolicyInput, number, PlanStepCredit[]]>();
    const learn = (jest.isMockFunction(policy.learnSequenceAsync)
        ? jest.mocked(policy.learnSequenceAsync).getMockImplementation()! : policy.learnSequenceAsync).bind(policy);
    jest.spyOn(policy, 'learnSequenceAsync').mockImplementation(async (sequence, next, active) => {
        for (const interval of sequence) {
            for (const sample of interval.samples) {
                transitions(sample.decision, interval.reward * sample.rewardShare, interval.next ?? next,
                    (interval.endedAt - interval.startedAt) / 1000, sample.credits);
            }
        }
        await learn(sequence, next, active);
    });
    return transitions;
}

it.each([true, false])('scores off-track penalties and on-track rewards once per fresh observation and includes them in learning (training=%s)', async (train) => {
    const run = setup();
    const learn = collectedTransitions(run.policy);
    await run.loop.start(run.policy, train); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200, offTrack: true } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    const reward = run.loop.state.reward!;
    expect(reward.offTrack).toBe(-1);
    expect(reward.onTrack).toBe(0);
    expect(reward.total).toBeCloseTo(-2);
    expect(run.loop.state.episodeReward).toBe(reward.total);
    expect(learn).toHaveBeenCalledTimes(train ? 1 : 0);
    expect(learn.mock.calls.slice(-1)).toEqual(train ? [[expect.anything(), reward.total, expect.anything(), 0.2, expect.any(Array)]] : []);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.episodeReward).toBe(reward.total);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1400, normalizedPosition: 0.252, offTrack: false } }, 1400);
    jest.advanceTimersByTime(100); await flush();
    const onTrackReward = run.loop.state.reward!;
    expect(onTrackReward.offTrack).toBe(0);
    expect(onTrackReward.onTrack).toBeCloseTo(0.2);
    expect(onTrackReward.total).toBeCloseTo(0.141);
    expect(run.loop.state.episodeReward).toBeCloseTo(reward.total + onTrackReward.total);
    expect(learn).toHaveBeenCalledTimes(train ? 2 : 0);
    expect(learn.mock.calls.slice(-1)).toEqual(train ? [[expect.anything(), onTrackReward.total, expect.anything(), 0.2, expect.any(Array)]] : []);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.episodeReward).toBeCloseTo(reward.total + onTrackReward.total);
    expect(learn).toHaveBeenCalledTimes(train ? 2 : 0);
    await run.loop.stop();
});

it('requires GPU initialization before applying AI controls and reports initialization failures', async () => {
    const run = setup();
    jest.spyOn(run.policy, 'initializeGpu').mockRejectedValue(new Error('GPU unavailable'));
    await expect(run.loop.start(run.policy, true)).rejects.toThrow('GPU unavailable');
    expect(run.loop.state.mode).toBe('idle');
    expect(run.controller.apply).not.toHaveBeenCalled();
});

it('learns live dynamics on adjacent observations while keeping SAC frozen', async () => {
    const run = setup();
    const before = run.policy.checkpoint();
    const learnSac = jest.spyOn(run.policy, 'learnSequenceAsync');
    const observeDynamics = jest.spyOn(run.policy, 'observeDynamicsSequence');
    const gear = 1;
    const infer = run.policy.decideAsync.bind(run.policy);
    jest.spyOn(run.policy, 'decideAsync').mockImplementation(async (...args) => {
        const decision = await infer(...args);
        decision.explorationGearAt = undefined;
        decision.plan.forEach((step, index) => {
            step.action = { pedal: index === 0 ? 0.2 : 0.6, steering: 0.1, gear };
        });
        return decision;
    });
    await run.loop.start(run.policy, true, 'dynamics-only'); await flush();
    run.input({ observation: run.fixture.observation }, 1100);
    jest.advanceTimersByTime(20); await flush();
    for (const capturedAt of [1200, 1400]) {
        run.input({ observation: { ...run.fixture.observation, capturedAt,
            controls: { throttle: 0, brake: 0.7, steering: -0.6 } } }, capturedAt);
        jest.advanceTimersByTime(100); await flush();
    }
    await run.loop.finishTraining();
    expect(learnSac).not.toHaveBeenCalled();
    expect(observeDynamics).toHaveBeenCalledTimes(2);
    const [first] = observeDynamics.mock.calls[0];
    const [second] = observeDynamics.mock.calls[1];
    expect(first).toMatchObject({ elapsedSeconds: 0.2, spans: [
        { action: { pedal: 0.2, steering: 0.1, gear }, durationSeconds: 0.1 },
        { action: { pedal: 0.6, steering: 0.1, gear }, durationSeconds: 0.1 },
    ] });
    expect(first.next).toBe(second.input);
    const { dynamics, ...fixedModel } = (await run.policy.checkpointAsync()).model;
    expect(dynamics?.steps).toBe(2);
    expect(fixedModel).toEqual(before.model);
});

it.each([[true, 30, 0, 0, 0], [false, 30, 0, 0, 0], [true, 30, 23, 0, 0], [false, 30, 23, 0, 0],
    [true, 10 / 3.6, 0, 0, 0], [false, 10 / 3.6, 0, 0, 0], [true, 30, 24, -6, 0.4], [false, 30, 36, 6, 0.4]] as const)(
    'scores an impact once and passes its penalty to AI learning (training=%s, from=%s, forward=%s, right=%s, steering=%s)', async (train, initial, forward, right, steering) => {
    const run = setup();
    const learn = collectedTransitions(run.policy);
    run.input({ observation: { ...run.fixture.observation, speed: initial * 3.6,
        localVelocity: [0, initial, 0], controls: { ...run.fixture.observation.controls, steering } } }, 1000);
    await run.loop.start(run.policy, train); await flush();
    const afterImpact = { ...run.fixture.observation, capturedAt: 1200, speed: Math.hypot(right, forward) * 3.6,
        localVelocity: [right, forward, 0] as [number, number, number], controls: { ...run.fixture.observation.controls, steering } };
    run.input({ observation: afterImpact }, 1200);
    jest.advanceTimersByTime(100); await flush();
    const reward = run.loop.state.reward!;
    if (initial === 30 && forward === 0) expect(reward.impact).toBe(-5);
    else expect(reward.impact).toBeLessThan(-0.4);
    expect(reward.impactEstimate.detected).toBe(true);
    expect(run.loop.state.episodeReward).toBe(reward.total);
    expect(learn).toHaveBeenCalledTimes(train ? 1 : 0);
    if (train) expect(learn).toHaveBeenLastCalledWith(expect.anything(), reward.total, expect.anything(), 0.2, expect.any(Array));
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.episodeReward).toBe(reward.total);
    run.input({ observation: { ...afterImpact, capturedAt: 1400 } }, 1400);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.reward!.impact).toBe(0);
    expect(run.loop.state.episodeReward).toBeCloseTo(reward.total + run.loop.state.reward!.total);
    await run.loop.stop();
});

it.each([[true, 20], [false, 20], [true, 80], [false, 80]] as const)(
    'scores a telemetry impact between slow AI images once (training=%s, speed=%s km/h)', async (train, kph) => {
    const monitor = new DrivingImpactMonitor();
    const run = setup(false, (previous, current) => monitor.between(previous, current));
    const speed = kph / 3.6;
    const initial = { ...run.fixture.observation, speed: kph, localVelocity: [0, speed, 0] as [number, number, number] };
    const observe = (at: number, forward = speed, right = 0) => monitor.observe({ ...run.fixture.live, receivedAt: at,
        currentTelemetry: { ...run.fixture.live.currentTelemetry, Physics_local_velocity_x: right, Physics_local_velocity_y: forward } });
    observe(1000);
    run.input({ observation: initial }, 1000);
    const learn = collectedTransitions(run.policy);
    await run.loop.start(run.policy, train); await flush();
    observe(1100, speed * 0.6, speed * 0.3);
    for (const at of [1200, 1400, 1600, 1800]) observe(at);
    run.input({ observation: { ...initial, capturedAt: 1800 } }, 1800);
    jest.advanceTimersByTime(100); await flush();
    const reward = run.loop.state.reward!;
    expect(reward.impactEstimate.detected).toBe(true);
    expect(reward.impact).toBeLessThan(0);
    expect(run.loop.state.episodeReward).toBe(reward.total);
    expect(learn).toHaveBeenCalledTimes(train ? 1 : 0);
    if (train) expect(learn).toHaveBeenLastCalledWith(expect.anything(), reward.total, expect.anything(), 0.8, expect.any(Array));
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.episodeReward).toBe(reward.total);
    observe(2000);
    run.input({ observation: { ...initial, capturedAt: 2000 } }, 2000);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.reward!.impact).toBe(0);
    await run.loop.stop();
});

it('cancels a start while the GPU is initializing', async () => {
    const run = setup();
    let ready!: () => void;
    jest.spyOn(run.policy, 'initializeGpu').mockImplementation(() => new Promise<void>((resolve) => { ready = resolve; }));
    const starting = run.loop.start(run.policy, true);
    await run.loop.stop();
    ready(); await starting; await flush();
    expect(run.loop.state.mode).toBe('idle');
    expect(run.controller.apply.mock.calls.every(([action]) => action === NEUTRAL)).toBe(true);
});

it.each([true, false])('waits for fresh inputs after GPU startup without taking human control (training=%s)', async (train) => {
    const run = setup(true);
    run.manual.mockResolvedValue({ action: NEUTRAL, toggleControl: false });
    run.loop.startManual(); await flush();
    const initialize = jest.mocked(run.policy.initializeGpu).getMockImplementation()!;
    jest.mocked(run.policy.initializeGpu).mockImplementationOnce(async () => {
        await initialize.call(run.policy);
        run.input({ error: 'Waiting for fresh, running live telemetry.', waitingForFreshInputs: true }, 2000);
    });
    const starting = run.loop.start(run.policy, train); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'manual', source: 'manual' });
    run.input({ observation: { ...run.fixture.observation, capturedAt: 2100 } }, 2100);
    jest.advanceTimersByTime(50); await starting; await flush();
    expect(run.loop.state).toMatchObject({ mode: train ? 'training' : 'evaluation', source: 'manual' });
    await run.loop.stop();
});

it('cancels startup while waiting for fresh inputs and never starts when they arrive later', async () => {
    const run = setup();
    run.input({ error: 'Waiting for fresh, running live telemetry.', waitingForFreshInputs: true }, 2000);
    const starting = run.loop.start(run.policy, true); await flush();
    expect(run.controller.apply).not.toHaveBeenCalled();
    await run.loop.stop();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 2100 } }, 2100);
    jest.advanceTimersByTime(50); await starting; await flush();
    expect(run.loop.state).toMatchObject({ mode: 'idle', source: null });
    expect(run.controller.apply.mock.calls.every(([action]) => action === NEUTRAL)).toBe(true);
});

it('times out startup when fresh inputs never arrive and permits another start', async () => {
    const run = setup();
    run.input({ error: 'Waiting for fresh, running live telemetry.', waitingForFreshInputs: true }, 2000);
    const starting = run.loop.start(run.policy, false);
    const failed = expect(starting).rejects.toThrow('Waiting for fresh, running live telemetry.');
    await flush();
    for (let elapsed = 0; elapsed < 5000; elapsed += 50) {
        jest.advanceTimersByTime(50); await flush();
    }
    await failed;
    expect(run.loop.state.mode).toBe('idle');
    expect(run.controller.apply).not.toHaveBeenCalled();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 7100 } }, 7100);
    await run.loop.start(run.policy, false); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'evaluation', source: 'ai' });
    await run.loop.stop();
});

it.each(['stop', 'handoff'] as const)('discards an asynchronous GPU decision after %s', async (boundary) => {
    const run = setup();
    run.loop.setProfilingEnabled(true);
    await run.policy.initializeGpu();
    const decision = await run.policy.decideAsync(new DrivingMemory().encode(run.fixture.observation), false);
    let ready!: () => void;
    jest.spyOn(run.policy, 'decideAsync').mockImplementation(() => new Promise((resolve) => { ready = () => resolve(decision); }));
    const release = jest.spyOn(run.policy, 'releaseDecision');
    await run.loop.start(run.policy, false); await flush();
    jest.advanceTimersByTime(80); await flush();
    expect(run.loop.getModelTimingSnapshot()).toMatchObject({ state: 'processing', currentStage: 'inference', stageElapsedMs: 80 });
    if (boundary === 'stop') await run.loop.stop();
    else run.loop.setControlSource('manual');
    const interrupted = run.loop.getModelTimingSnapshot();
    expect(interrupted).toMatchObject({ state: 'incomplete', currentStage: null, stages: { inference: 80 } });
    const count = run.controller.apply.mock.calls.length;
    ready(); await flush();
    expect(run.loop.getModelTimingSnapshot()).toEqual(interrupted);
    expect(run.controller.apply.mock.calls).toHaveLength(count);
    expect(release).toHaveBeenCalledWith(decision);
    expect(run.loop.state.plan).toBeNull();
    await run.loop.stop();
});

it('keeps the training sample alive until pending GPU backprop finishes after Stop', async () => {
    const run = setup();
    run.loop.setProfilingEnabled(true);
    await run.loop.start(run.policy, true); await flush();
    let finish!: () => void;
    const learn = jest.spyOn(run.policy, 'learnAsync').mockImplementation(() => new Promise<void>((resolve) => { finish = resolve; }));
    const sequences = jest.spyOn(run.policy, 'learnSequenceAsync');
    const release = jest.spyOn(run.policy, 'releaseDecision');
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(200); await flush();
    const sample = sequences.mock.calls[0][0][0].samples[0].decision;
    expect(learn.mock.calls[0][0].input).toBe(sample.input);
    expect(run.loop.getModelTimingSnapshot()).toMatchObject({ state: 'processing', currentStage: 'learning' });
    await run.loop.stop();
    const interrupted = run.loop.getModelTimingSnapshot();
    expect(interrupted).toMatchObject({ state: 'incomplete', currentStage: null });
    expect(release).not.toHaveBeenCalledWith(sample);
    finish(); await flush();
    expect(release).toHaveBeenCalledWith(sample);
    expect(sequences).toHaveBeenCalledTimes(1);
    expect(run.loop.getModelTimingSnapshot()).toEqual(interrupted);
    expect(run.loop.state).toMatchObject({ mode: 'idle', action: NEUTRAL, plan: null });
});

it('publishes five-second evaluation plans, keeps inferring and refreshes after four seconds', async () => {
    const run = setup();
    run.policy.configuration.runtime.inferencePlanTolerance = 0.4;
    const infer = run.policy.decideAsync.bind(run.policy);
    const decide = jest.spyOn(run.policy, 'decideAsync').mockImplementation(async (...args) => holdGear(await infer(...args)));
    const train = jest.spyOn(run.policy, 'trainBatchAsync');
    run.loop.start(run.policy, false); await flush();
    const plan = run.loop.state.plan!;
    expect(plan.map(({ timeSeconds }) => timeSeconds)).toEqual(Array.from({ length: 51 }, (_, step) => step / 10));
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining(drivingControllerAction(plan[0].action)));
    run.input({ observation: run.fixture.observation }, 1100);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.plan).toBe(plan);
    expect(decide).toHaveBeenCalledTimes(1);
    for (let capturedAt = 1200; capturedAt <= 6400; capturedAt += 200) {
        run.input({ observation: { ...run.fixture.observation, capturedAt } }, capturedAt);
        jest.advanceTimersByTime(200); await flush();
        if (capturedAt < 5000) expect(run.loop.state.plan).toBe(plan);
        if (capturedAt === 5000) expect(run.loop.state.plan).not.toBe(plan);
    }
    expect(decide).toHaveBeenCalledTimes(28);
    expect(run.controller.apply).toHaveBeenLastCalledWith(run.loop.state.action);
    expect(train).not.toHaveBeenCalled();
    await run.loop.stop();
    expect(run.loop.state.plan).toBeNull();
});

it.each(['stop', 'handoff', 'invalid', 'gap'] as const)('discards unfinished plan training after %s', async (boundary) => {
    const run = setup();
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1);
    const learn = jest.spyOn(run.policy, 'learnSequenceAsync');
    run.loop.start(run.policy, true); await flush();
    for (const capturedAt of [1200, 1400]) {
        run.input({ observation: { ...run.fixture.observation, capturedAt } }, capturedAt);
        jest.advanceTimersByTime(200); await flush();
    }
    expect(learn).toHaveBeenCalled();
    if (boundary === 'stop') await run.loop.stop();
    if (boundary === 'handoff') { run.loop.setControlSource('manual'); run.loop.setControlSource('ai'); }
    if (boundary === 'invalid') {
        run.input({ error: 'Camera disconnected.' }, 1500);
        jest.advanceTimersByTime(100); await flush();
    }
    expect(run.loop.state.plan).toEqual(boundary === 'gap' ? expect.any(Array) : null);
    const restartAt = boundary === 'gap' ? 3000 : 1800;
    learn.mockClear();
    run.input({ observation: { ...run.fixture.observation, capturedAt: restartAt } }, restartAt);
    if (boundary === 'stop') run.loop.start(run.policy, true);
    jest.advanceTimersByTime(200); await flush();
    for (const capturedAt of [restartAt + 200, restartAt + 400]) {
        run.input({ observation: { ...run.fixture.observation, capturedAt } }, capturedAt);
        jest.advanceTimersByTime(200); await flush();
    }
    const intervals = learn.mock.calls.flatMap(([sequence]) => sequence);
    expect(intervals.length).toBeGreaterThan(0);
    expect(intervals.every(({ startedAt }) => startedAt >= restartAt)).toBe(true);
    await run.loop.stop();
});

function recentHistory(observation: DrivingObservation) {
    return [60, 40, 20].map((age) => ({ ...observation,
        capturedAt: observation.capturedAt - age, measuredAt: observation.measuredAt - age }));
}

function setup(withManual = false, readImpact?: ConstructorParameters<typeof DrivingTrainingLoop>[5]) {
    const fixture = trainingFixture();
    let input: ObservationResult = { observation: fixture.observation, historicalObservations: recentHistory(fixture.observation) };
    let now = 1000;
    const controller = { connect: jest.fn(), disconnect: jest.fn(), apply: jest.fn().mockResolvedValue(undefined) };
    const publish = jest.fn();
    // Use a reproducible high draw in tests that enable random exploration.
    const policy = new DrivingPolicy(fixture.observation.context, fixture.observation.features.length, () => 0.98);
    const manual = jest.fn<Promise<ManualControls | null>, []>().mockResolvedValue(null);
    const loop = new DrivingTrainingLoop(new DrivingControlOutput(controller), () => input, publish, () => now, withManual ? manual : undefined, readImpact);
    return { fixture, controller, policy, loop, publish, manual,
        input: (next: ObservationResult, time: number, measuredAt = next.observation?.capturedAt) => {
            if (next.observation) {
                const observation = { ...next.observation, measuredAt: measuredAt! };
                input = { ...next, observation, historicalObservations: 'historicalObservations' in next
                    ? next.historicalObservations : recentHistory(observation) };
            } else input = next;
            now = time;
        } };
}

function holdGear(decision: PolicyDecision) {
    delete decision.explorationGearAt;
    for (const point of decision.plan) {
        point.action.gear = 1;
    }
    return decision;
}

it('publishes motion forecasts and aligns measured speed and local velocity across all live plan steps', async () => {
    const run = setup();
    run.policy.configuration.learning.explorationPlanIntervalSeconds = 5;
    const sequences = jest.spyOn(run.policy, 'learnSequenceAsync');
    const infer = run.policy.decideAsync.bind(run.policy);
    const decide = jest.spyOn(run.policy, 'decideAsync').mockImplementationOnce(async (...args) => {
        const decision = await infer(...args);
        decision.plan.forEach((step, index) => {
            step.speedKmh = 90 + index;
            step.localVelocity = [-index, 25 + index, 1];
        });
        return decision;
    });
    await run.loop.start(run.policy, true); await flush();
    const original: PolicyDecision = await decide.mock.results[0].value;
    expect(run.loop.state.plan).toEqual(original.plan.map(({ timeSeconds, action, speedKmh, localVelocity }) =>
        ({ timeSeconds, action, speedKmh, localVelocity })));
    const { observation } = run.fixture;
    for (let second = 1; second <= 5; second++) {
        const capturedAt = observation.capturedAt + second * 1000;
        run.input({ observation: { ...observation, capturedAt, speed: observation.speed + second * 10,
            localVelocity: [1 - second, 30 + second * 2, second * 0.5] } }, capturedAt);
        jest.advanceTimersByTime(100); await flush();
    }
    await run.loop.finishTraining();

    const targets = sequences.mock.calls.flatMap(([sequence]) => sequence.flatMap(({ samples }) =>
        samples.filter(({ decision }) => decision === original).flatMap(({ planStates }) => planStates ?? [])));
    expect(targets).toHaveLength(original.plan.length);
    targets.forEach(({ step, speedKmh, localVelocity }, index) => {
        const time = original.plan[index].timeSeconds;
        expect(step).toBe(index);
        expect(speedKmh).toBeCloseTo(observation.speed + time * 10);
        expect(localVelocity[0]).toBeCloseTo(1 - time);
        expect(localVelocity[1]).toBeCloseTo(30 + time * 2);
        expect(localVelocity[2]).toBeCloseTo(time * 0.5);
    });
});

it('resets exploration on starts, control handoffs, missing inputs and stops', async () => {
    const run = setup();
    const reset = jest.spyOn(run.policy, 'resetExploration');
    await run.loop.start(run.policy, true); await flush();
    expect(reset).toHaveBeenCalled();
    reset.mockClear();
    run.loop.setControlSource('manual'); await flush();
    expect(reset).toHaveBeenCalled();
    reset.mockClear();
    run.loop.setControlSource('ai'); await flush();
    expect(reset).toHaveBeenCalled();
    reset.mockClear();
    run.input({ error: 'Camera unavailable' }, 1200);
    jest.advanceTimersByTime(100); await flush();
    expect(reset).toHaveBeenCalled();
    reset.mockClear();
    await run.loop.stop();
    expect(reset).toHaveBeenCalled();
    reset.mockClear();
    run.input({ observation: run.fixture.observation }, 1400);
    await run.loop.start(run.policy, true); await flush();
    expect(reset).toHaveBeenCalled();
    await run.loop.stop();
});

it.each(['learning', 'learningWait', 'inference'] as const)('collects overlapping consequence windows during pending %s', async (stage) => {
    const run = setup();
    run.policy.configuration.learning.sequenceSeconds = 0.4;
    // In the learning cases, collect all three windows on the same active plan.
    run.policy.configuration.learning.explorationPlanIntervalSeconds = stage === 'inference' ? 0.1 : 1;
    const sequences = jest.spyOn(run.policy, 'learnSequenceAsync');
    const infer = run.policy.decideAsync.bind(run.policy);
    const decide = jest.spyOn(run.policy, 'decideAsync').mockImplementation(async (...args) => holdGear(await infer(...args)));
    await run.loop.start(run.policy, true); await flush();
    const firstDecision = await decide.mock.results[0].value;
    let finish!: () => void;
    if (stage === 'learning') {
        const learn = run.policy.learnAsync.bind(run.policy);
        jest.spyOn(run.policy, 'learnAsync').mockImplementationOnce(async (...args) => {
            await learn(...args);
            await new Promise<void>((resolve) => { finish = resolve; });
        });
    } else if (stage === 'learningWait') {
        const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
        jest.mocked(gpu.finishTraining).mockImplementationOnce(() => new Promise<void>((resolve) => { finish = resolve; }));
    } else {
        const infer = run.policy.decideAsync.bind(run.policy);
        decide.mockImplementationOnce(async (...args) => {
            const decision = await infer(...args);
            await new Promise<void>((resolve) => { finish = resolve; });
            return decision;
        });
    }
    const frame = async (capturedAt: number) => {
        run.input({ observation: { ...run.fixture.observation, capturedAt,
            normalizedPosition: 0.25 + (capturedAt - 1000) / 1e6, offTrack: true } }, capturedAt);
        jest.advanceTimersByTime(100); await flush();
    };
    for (const at of [1200, 1400, 1600, 1800]) {
        await frame(at);
        expect(run.loop.state.reward?.offTrack).toBe(-1);
    }
    expect(sequences).toHaveBeenCalledTimes(stage === 'inference' ? 0 : 1);
    const firstBatch = sequences.mock.calls[0]?.[0];
    expect(firstBatch?.map(({ startedAt, endedAt }) => [startedAt, endedAt])).toEqual(
        stage === 'inference' ? undefined : [[1000, 1200], [1200, 1400]]);
    const collectedReward = run.loop.state.episodeReward;
    finish(); await flush();
    // Even without a new camera frame, the completed windows are available.
    for (let tick = 0; tick < 2; tick++) { jest.advanceTimersByTime(20); await flush(); }
    expect(sequences).toHaveBeenCalledTimes(3);
    expect(sequences.mock.calls.map(([sequence]) => sequence.map(({ startedAt, endedAt }) => [startedAt, endedAt]))).toEqual([
        [[1000, 1200], [1200, 1400]], [[1200, 1400], [1400, 1600]], [[1400, 1600], [1600, 1800]],
    ]);
    expect(run.loop.state.episodeReward).toBe(collectedReward); // Repeated polls never duplicate reward.
    expect(sequences.mock.calls[1][0][0].samples[0].decision).toBe(firstDecision);
    expect(sequences.mock.calls.every(([sequence]) => sequence[1].samples.length === 0)).toBe(true);
    expect(sequences.mock.calls[0][1]).not.toBe(sequences.mock.calls[1][1]);
    for (const [sequence] of sequences.mock.calls) {
        // An old plan may still execute, but SAC observes the current state pair.
        expect(sequence[0].input).toBeDefined();
        expect(sequence[0].next).toBe(sequence[1].input);
        expect(sequence[0].next).not.toBe(sequence[1].next);
        expect(sequence[0].nextGears).toEqual({ max: 1 });
        expect(sequence[0].terminal).toBe(false);
    }
    expect(sequences.mock.calls[1][0][0].input).not.toBe(firstDecision.input);
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    expect(gpu.replay).toHaveBeenCalled(); // Collected actions replay against each batch's frozen weights.
    await run.loop.stop();
});

it('keeps scoring fresh consequences during evaluation inference without changing weights', async () => {
    const run = setup();
    const learn = jest.spyOn(run.policy, 'learnSequenceAsync');
    await run.loop.start(run.policy, false); await flush();
    const before = await run.policy.checkpointAsync();
    const infer = run.policy.decideAsync.bind(run.policy);
    let finish!: () => void;
    jest.spyOn(run.policy, 'decideAsync').mockImplementationOnce(async (...args) => {
        const decision = await infer(...args);
        await new Promise<void>((resolve) => { finish = resolve; });
        return decision;
    });
    for (const at of [1200, 1400, 1600, 1800]) {
        run.input({ observation: { ...run.fixture.observation, capturedAt: at, offTrack: true } }, at);
        jest.advanceTimersByTime(100); await flush();
        expect(run.loop.state.reward?.offTrack).toBe(-1);
    }
    expect(run.loop.state.episodeReward).toBeCloseTo(-8);
    expect(learn).not.toHaveBeenCalled();
    finish(); await flush();
    expect(await run.policy.checkpointAsync()).toEqual(before);
    await run.loop.stop();
});

it('uses telemetry time for each consequence horizon despite changing camera timestamp offsets', async () => {
    const run = setup();
    run.policy.configuration.learning.sequenceSeconds = 3;
    const sequences = jest.spyOn(run.policy, 'learnSequenceAsync');
    const learn = collectedTransitions(run.policy);
    await run.loop.start(run.policy, true); await flush();
    for (const [now, capturedAt, measuredAt] of [[2000, 1900, 1900], [3000, 3000, 2900], [4000, 4000, 3900]]) {
        run.input({ observation: { ...run.fixture.observation, capturedAt } }, now, measuredAt);
        jest.advanceTimersByTime(100); await flush();
    }
    // The camera has advanced three seconds, but telemetry only 2.9 seconds.
    expect(sequences).not.toHaveBeenCalled();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 4050 } }, 4100, 4000);
    jest.advanceTimersByTime(100); await flush();
    expect(sequences).toHaveBeenCalledTimes(1);
    expect(sequences.mock.calls[0][0].map(({ startedAt, endedAt }) => [startedAt, endedAt])).toEqual([
        [1000, 1900], [1900, 2900], [2900, 3900], [3900, 4000],
    ]);
    expect(learn).toHaveBeenCalledTimes(1);
    expect(learn.mock.calls[0][3]).toBe(0.9);
    expect(learn.mock.calls[0][4].map(({ appliedAt }) => appliedAt)).toEqual([1000]);
    await run.loop.stop();
});

it('keeps collecting across a long GPU wait and provides full recent windows without a false input gap', async () => {
    const run = setup();
    run.policy.configuration.learning.sequenceSeconds = 0.4;
    run.policy.configuration.reward.timingWeight = 0;
    run.policy.configuration.reward.steeringChangeWeight = 0;
    run.policy.configuration.reward.throttleChangeWeight = 0;
    run.policy.configuration.reward.brakeChangeWeight = 0;
    const batches = jest.spyOn(run.policy, 'learnSequenceAsync');
    await run.loop.start(run.policy, true); await flush();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    let finish!: () => void;
    jest.mocked(gpu.finishTraining).mockImplementationOnce(() => new Promise<void>((resolve) => { finish = resolve; }));
    for (let at = 1200; at <= 3400; at += 200) {
        run.input({ observation: { ...run.fixture.observation, capturedAt: at, offTrack: true } }, at);
        jest.advanceTimersByTime(100); await flush();
        expect(run.loop.state.reward?.offTrack).toBe(-1);
    }
    expect(batches).toHaveBeenCalledTimes(1);
    expect(run.loop.state.episodeReward).toBe(-12);
    finish(); await flush();
    for (let tick = 0; tick < 3; tick++) { jest.advanceTimersByTime(20); await flush(); }
    expect(batches.mock.calls.map(([sequence]) => [sequence[0].startedAt, sequence[sequence.length - 1].endedAt])).toEqual([
        [1000, 1400], [2600, 3000], [2800, 3200], [3000, 3400],
    ]);
    expect(run.loop.state.mode).toBe('training');
    expect(run.loop.state.episodeReward).toBe(-12);
    await run.loop.stop();
});

it.each([true, false])('reuses learned weights in a new game, car and map after stopping (training=%s)', async (train) => {
    const run = setup();
    await run.loop.start(run.policy, true); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    expect(run.policy.steps).toBeGreaterThan(0);
    await run.loop.stop();
    const saved = await run.policy.checkpointAsync();
    run.policy.dispose();
    run.policy = DrivingPolicy.restore(JSON.parse(JSON.stringify(saved)));
    const fixture = trainingFixture(2000);
    const live = { ...fixture.live, game: 'iracing' as const, currentTelemetry: { ...fixture.live.currentTelemetry,
        Static_car_model: 'MX5', Static_track: 'spa' } };
    const lap = { ...fixture.referenceLap, game: 'iracing', car: 'MX5', track: 'spa' };
    const input = readDrivingObservation(live, { ...fixture.vision, telemetry: live }, lap, 50, 2000, run.policy.configuration, circuitMapFixture(lap));
    expect(input.error).toBeUndefined();
    run.input(input, 2000);
    await run.loop.start(run.policy, train); await flush();
    expect(run.loop.state.mode).toBe(train ? 'training' : 'evaluation');
    expect(run.loop.state.action).not.toEqual(NEUTRAL);
    expect(run.loop.state.reward).toBeNull();
    expect(await run.policy.checkpointAsync()).toEqual(saved);
    run.input({ observation: { ...input.observation!, capturedAt: 2200 } }, 2200);
    jest.advanceTimersByTime(100); await flush();
    expect(run.policy.steps).toBe(saved.model.steps + (train ? 1 : 0));
    expect(run.loop.state.reward).not.toBeNull();
    await run.loop.stop();
    const continued = await run.policy.checkpointAsync();
    expect(continued.model.gruWeights).toEqual(train ? expect.not.arrayContaining(saved.model.gruWeights) : saved.model.gruWeights);
    const reopened = DrivingPolicy.restore(JSON.parse(JSON.stringify(continued)));
    expect(reopened.matches(run.fixture.observation)).toBe(true);
    expect(reopened.matches(input.observation!)).toBe(true);
    expect(reopened.steps).toBe(run.policy.steps);
});

async function plannedDecision(run: ReturnType<typeof setup>, direction = 1) {
    await run.policy.initializeGpu();
    const { observation } = run.fixture;
    const decision = await run.policy.decideAsync(new DrivingMemory(run.policy.configuration).encode(observation, recentHistory(observation)), false);
    decision.plan.forEach((slot, step) => {
        slot.action = { pedal: Math.min(0.98, 0.2 + step * 0.02), steering: direction * Math.min(0.98, (step + 1) * 0.02), gear: 1 };
        slot.latent = [Math.atanh(slot.action.pedal), Math.atanh(slot.action.steering)];
        // Model these direct action edits as deterministic policy outputs by default.
        Object.defineProperty(slot, 'means', { get: () => [Math.atanh(slot.action.pedal), Math.atanh(slot.action.steering)] });
        Object.defineProperty(slot, 'gearProbabilities', {
            get: () => Array.from({ length: DRIVING_GEAR_COUNT }, (_, index) => Number(index === drivingGearIndex(slot.action.gear))),
        });
    });
    return decision;
}

it.each([true, false])('uses current speed to limit extra throttle on an active plan during training (training=%s)', async (train) => {
    const run = setup(), { observation } = run.fixture;
    run.policy.configuration.learning.throttleExplorationSpeedLimitKmh = 120;
    const decision = await plannedDecision(run);
    decision.plan = decision.plan.map((point, step) => ({ ...point,
        means: [Math.atanh([0.1, 0.2, -0.1][step] ?? 0.2), point.means[1]] }));
    decision.plan[3].action.pedal = -0.4;
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    await run.loop.start(run.policy, train); await flush();
    expect(run.loop.state.action.throttle).toBeCloseTo(0.2);

    const updateSpeed = async (speed: number, time: number) => {
        run.input({ observation, telemetry: { ...observation, speed, measuredAt: time } }, time);
        jest.advanceTimersByTime(20); await flush();
    };
    await updateSpeed(120, 1050);
    expect(run.loop.state.action.throttle).toBeCloseTo(train ? 0.15 : 0.21);
    expect(run.loop.state.action.steering).toBeCloseTo(0.03);
    expect(run.controller.apply).toHaveBeenLastCalledWith(run.loop.state.action);
    await updateSpeed(130, 1200);
    expect(run.loop.state.action.throttle).toBeCloseTo(train ? 0 : 0.24);
    expect(run.loop.state.action.brake).toBe(0);
    await updateSpeed(130, 1300);
    expect(run.loop.state.action.brake).toBeCloseTo(0.4);
    await updateSpeed(119, 1400);
    expect(run.loop.state.action.throttle).toBeCloseTo(0.28);
    expect(decide).toHaveBeenCalledTimes(1);
    await run.loop.stop();
});

it.each([true, false])('plans drive direction with either live mode and keeps measured gear for MPC (training=%s)', async (train) => {
    const run = setup(), observation = { ...run.fixture.observation, gear: 4 };
    const decide = jest.spyOn(run.policy, 'decideAsync');
    run.input({ observation }, 1000);
    await run.loop.start(run.policy, train); await flush();

    expect(decide).toHaveBeenCalledWith(expect.anything(), train, { max: 1 }, { throttleLimited: false, currentGear: observation.gear });
    for (const point of (await decide.mock.results[0].value).plan) {
        expect([-1, 1]).toContain(point.action.gear);
        expect(point.gearProbabilities).toHaveLength(DRIVING_GEAR_COUNT);
    }
    await run.loop.stop();
});

it('keeps an agreeing evaluation plan clock while inference continues', async () => {
    const run = setup(), first = await plannedDecision(run), confirmation = await plannedDecision(run);
    run.policy.configuration.runtime.inferencePlanTolerance = 0.4;
    confirmation.plan.forEach((point, step) => {
        point.action = { ...first.plan[Math.min(step + 2, first.plan.length - 1)].action };
    });
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first).mockResolvedValueOnce(confirmation);
    await run.loop.start(run.policy, false); await flush();
    const published = run.loop.state.plan;
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(20); await flush();
    expect(decide).toHaveBeenCalledTimes(2);
    expect(run.loop.state.plan).toBe(published);
    expect(confirmation.gpu.released).toBe(true);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1300);
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(first.plan[3].action));
    await run.loop.stop();
});

it.each([0, 0.01])('replaces the active plan with zero tolerance and a steering difference of %s', async (difference) => {
    const run = setup();
    const first = await plannedDecision(run), replacement = await plannedDecision(run);
    first.plan.forEach((point) => { point.action = { ...point.action, pedal: 0.2, steering: 0 }; });
    replacement.plan.forEach((point) => { point.action = { ...point.action, pedal: 0.2, steering: difference }; });
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first).mockResolvedValueOnce(replacement);
    await run.loop.start(run.policy, false); await flush();
    const published = run.loop.state.plan;

    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state.plan).not.toBe(published);
    expect(run.loop.state.plan?.[0].action).toEqual(replacement.plan[0].action);
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining(drivingControllerAction(replacement.plan[0].action)));
    await run.loop.stop();
});

it.each(['pedal', 'steering'] as const)('refreshes early when %s alone reaches the configured average difference threshold', async (axis) => {
    const run = setup();
    run.policy.configuration.runtime.inferencePlanTolerance = 0.25;
    const first = await plannedDecision(run), smallChange = await plannedDecision(run), replacement = await plannedDecision(run);
    first.plan.forEach((point) => { point.action = { ...point.action, pedal: 0, steering: 0 }; });
    smallChange.plan.forEach((point, step) => {
        point.action = { ...point.action, pedal: step % 2 ? 0.4 : 0.08, steering: step % 2 ? -0.08 : -0.4 };
    });
    replacement.plan.forEach((point) => { point.action = { ...point.action, pedal: 0, steering: 0, [axis]: 0.25 }; });
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first).mockResolvedValueOnce(smallChange).mockResolvedValueOnce(replacement);
    await run.loop.start(run.policy, false); await flush();
    const published = run.loop.state.plan;

    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state.plan).toBe(published);
    expect(smallChange.gpu.released).toBe(true);

    run.input({ observation: { ...run.fixture.observation, capturedAt: 1400 } }, 1400);
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state.plan).not.toBe(published);
    expect(run.controller.apply).toHaveBeenLastCalledWith({ ...drivingControllerAction(replacement.plan[0].action),
        shiftUp: false, shiftDown: false });
    await run.loop.stop();
});

it('refreshes evaluation when only a later gear decision changes', async () => {
    const run = setup();
    run.policy.configuration.runtime.inferencePlanTolerance = 0.4;
    run.policy.configuration.learning.explorationPlanIntervalSeconds = 2;
    const first = await plannedDecision(run), replacement = await plannedDecision(run);
    first.plan.forEach((point) => { point.action = { ...point.action, pedal: 0.2, steering: 0.1 }; });
    replacement.plan.forEach((point) => { point.action = { ...point.action, pedal: 0.2, steering: 0.1 }; });
    replacement.plan[25].action.gear = -1;
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first).mockResolvedValueOnce(replacement);
    await run.loop.start(run.policy, false); await flush();
    const published = run.loop.state.plan;

    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(20); await flush();

    expect(run.loop.state.plan).not.toBe(published);
    expect(run.loop.state.plan?.[25]).toMatchObject({ timeSeconds: 2.5, action: replacement.plan[25].action });
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining(drivingControllerAction(replacement.plan[0].action)));
    await run.loop.stop();
});

it.each([0, 8])('keeps the active plan when the same target gear changes move to different times (candidate first change at step %s)', async (candidateStep) => {
    const run = setup();
    run.fixture.observation.gear = 1;
    run.policy.configuration.runtime.inferencePlanTolerance = 0.4;
    const first = await plannedDecision(run), confirmation = await plannedDecision(run);
    first.plan.slice(4, 10).forEach((point) => { point.action.gear = -1; });
    confirmation.plan.slice(candidateStep, 12).forEach((point) => { point.action.gear = -1; });
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first).mockResolvedValueOnce(confirmation);
    await run.loop.start(run.policy, false); await flush();
    const published = run.loop.state.plan;

    const observation = { ...run.fixture.observation, capturedAt: 1200 };
    run.input({ observation }, 1200);
    jest.advanceTimersByTime(20); await flush();
    expect(decide).toHaveBeenCalledTimes(2);
    expect(run.loop.state.plan).toBe(published);
    expect(confirmation.gpu.released).toBe(true);
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining({ shiftDown: false }));

    run.input({ observation }, 1400);
    jest.advanceTimersByTime(20); await flush();
    expect(run.controller.apply).toHaveBeenLastCalledWith({ ...drivingControllerAction(first.plan[4].action), shiftUp: false, shiftDown: true });
    await run.loop.stop();
});

it('keeps a retimed gear target pending when inference finishes before the next control tick', async () => {
    const run = setup();
    run.fixture.observation.gear = 1;
    run.policy.configuration.runtime.inferencePlanTolerance = 0.4;
    const first = await plannedDecision(run), confirmation = await plannedDecision(run);
    first.plan.slice(4).forEach((point) => { point.action.gear = -1; });
    confirmation.plan.slice(8).forEach((point) => { point.action.gear = -1; });
    let finish!: (decision: PolicyDecision) => void;
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first)
        .mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
    await run.loop.start(run.policy, false); await flush();
    const published = run.loop.state.plan;

    const observation = { ...run.fixture.observation, capturedAt: 1200 };
    run.input({ observation }, 1200);
    jest.advanceTimersByTime(20); await flush();
    // Cross the shift's scheduled time without running another control tick.
    run.input({ observation }, 1410);
    finish(confirmation); await flush();

    expect(run.loop.state.plan).toBe(published);
    expect(confirmation.gpu.released).toBe(true);
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining({ shiftDown: false }));
    jest.advanceTimersByTime(20); await flush();
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining({ shiftDown: true }));
    await run.loop.stop();
});

it('keeps a live plan until the configured interval even when exploration would change the controls', async () => {
    const run = setup();
    run.policy.configuration.learning.explorationPlanIntervalSeconds = 0.6;
    const first = await plannedDecision(run), replacement = await plannedDecision(run);
    first.plan = first.plan.map((point) => ({ ...point, means: [0, 0], latent: [0, 0], action: { ...point.action, pedal: 0, steering: 0 } }));
    replacement.plan = replacement.plan.map((point) => ({ ...point, means: [0, 0],
        latent: [0, Math.atanh(0.5)], action: { ...point.action, pedal: 0, steering: 0.5 } }));
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first).mockResolvedValueOnce(replacement);
    await run.loop.start(run.policy, true); await flush();
    const published = run.loop.state.plan;

    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(20); await flush();
    expect(decide).toHaveBeenCalledTimes(1);
    expect(run.loop.state.plan).toBe(published);

    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1600);
    jest.advanceTimersByTime(20); await flush();

    expect(decide).toHaveBeenCalledTimes(2);
    expect(run.loop.state.plan).not.toBe(published);
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining(drivingControllerAction(replacement.plan[0].action)));
    await run.loop.stop();
});

it('executes and learns a blocked-forward reverse plan before the next warmup plan is due', async () => {
    const run = setup(), { observation } = run.fixture;
    jest.spyOn(Math, 'random').mockReturnValue(0.75);
    Object.assign(run.policy.configuration.learning, {
        randomExplorationEnabled: false, explorationPlanIntervalSeconds: 10,
        reverseExplorationEnabled: true, reverseExplorationDurationSeconds: 0.8, reverseSteeringExploration: 0.25,
    });
    const first = await plannedDecision(run);
    first.plan.forEach(({ action }) => { action.gear = 1; });
    const reverseCandidate = await plannedDecision(run);
    reverseCandidate.explorationGearAt = () => 1;
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first).mockResolvedValueOnce(reverseCandidate);
    const learn = collectedTransitions(run.policy);
    const sample = (at: number, throttle: number, speed = 4) => ({
        ...observation, capturedAt: at, measuredAt: at, gear: 1, speed,
        localVelocity: [0, speed / 3.6, 0] as [number, number, number],
        gForce: [0, 0, 0] as [number, number, number],
        controls: { throttle, brake: 0, steering: 0 },
    });
    const tick = async (at: number, throttle = 0.3, speed?: number) => {
        const telemetry = sample(at, throttle, speed);
        run.input({ observation: telemetry, telemetry }, at);
        run.loop.recordTelemetry(telemetry);
        jest.advanceTimersByTime(20); await flush();
    };
    run.input({ observation: sample(1000, 0.3) }, 1000);
    await run.loop.start(run.policy, true); await flush();
    const generalPlan = run.loop.state.plan;
    for (const at of [1050, 1150, 1250, 1350, 1450, 1550]) await tick(at);
    expect(run.loop.state.plan).toBe(generalPlan);
    expect(run.loop.state.action.shiftDown).toBe(false);

    await tick(1600, 0.3, 0);
    const reversePlan = run.loop.state.plan;
    const reverseAction = { gear: -1, pedal: 0.35, steering: 0.125 };
    expect(reversePlan?.map(({ timeSeconds, action }) => ({ timeSeconds, action })))
        .toEqual(run.policy.planTimes.map((timeSeconds) => ({ timeSeconds, action: reverseAction })));
    expect(run.loop.state.action).toMatchObject({ ...drivingControllerAction(reverseAction), shiftDown: true, shiftUp: false });

    // The reverse interval runs from the first acknowledged command.
    for (const at of [1700, 1880, 2000, 2200, 2380]) await tick(at, 0.35);
    expect(run.loop.state.plan).toBe(reversePlan);
    expect(decide).toHaveBeenCalledTimes(2);
    expect(run.loop.state.action).toMatchObject({ ...drivingControllerAction(reverseAction), shiftUp: false });
    const credits = learn.mock.calls.flatMap(([, , , , actions]) => actions);
    expect(credits).toEqual(expect.arrayContaining([
        expect.objectContaining({ action: reverseAction }),
    ]));

    await tick(2400, 0.35);
    expect(decide).toHaveBeenCalledTimes(3);
    expect(run.loop.state.plan).not.toBe(reversePlan);
    expect(run.loop.state.plan?.[0].action.gear).toBe(1);
    expect(run.loop.state.action).toMatchObject({ brake: 0, shiftUp: false });
    await run.loop.stop();
});

it.each([0, 0.03])('starts and ends reverse exploration from a live stop at %s km/h between camera frames', async (speed) => {
    const run = setup();
    const observation = { ...run.fixture.observation, capturedAt: 1000, gear: 1 };
    Object.assign(run.policy.configuration.learning, {
        randomExplorationEnabled: false, reverseExplorationEnabled: true, reverseExplorationDurationSeconds: 0.1,
        explorationPlanIntervalSeconds: 0.5,
    });
    const first = await plannedDecision(run);
    const next = await plannedDecision(run);
    const resumed = await plannedDecision(run);
    first.plan.forEach(({ action }) => { action.gear = 1; });
    resumed.plan.forEach(({ action }) => { action.gear = 1; });
    const decide = jest.spyOn(run.policy, 'decideAsync')
        .mockResolvedValueOnce(first).mockResolvedValueOnce(next).mockResolvedValueOnce(resumed);
    run.input({ observation }, 1000);
    await run.loop.start(run.policy, true); await flush();
    expect(run.loop.state.plan?.[0].action.gear).toBe(1);

    const tick = async (at: number, measuredSpeed = speed) => {
        const telemetry = { ...observation, measuredAt: at, speed: measuredSpeed,
            localVelocity: [0, measuredSpeed / 3.6, 0] as [number, number, number],
            controls: { throttle: 0.3, brake: 0, steering: 0 } };
        run.input({ observation, telemetry }, at);
        run.loop.recordTelemetry(telemetry);
        jest.advanceTimersByTime(20); await flush();
    };

    await tick(1100);
    expect(decide).toHaveBeenCalledTimes(2);
    expect(run.loop.state.plan?.[0].action.gear).toBe(DRIVING_MIN_GEAR);
    expect(run.loop.state.action.shiftDown).toBe(true);

    await tick(1180);
    expect(decide).toHaveBeenCalledTimes(2);
    await tick(1200);
    expect(decide).toHaveBeenCalledTimes(3);
    expect(run.loop.state.plan?.[0].action.gear).toBe(1);
    await tick(1220);
    expect(decide).toHaveBeenCalledTimes(3);

    // An ordinary plan must wait for a fresh image when its interval elapses.
    await tick(1450, 4);
    await tick(1700, 4);
    expect(decide).toHaveBeenCalledTimes(3);
    await run.loop.stop();
});

it.each(['disabled', 'evaluation'] as const)('skips blocked-forward reverse exploration (%s)', async (state) => {
    const run = setup(), { observation } = run.fixture;
    Object.assign(run.policy.configuration.learning, {
        randomExplorationEnabled: false, reverseExplorationEnabled: state !== 'disabled', explorationPlanIntervalSeconds: 10,
    });
    await run.loop.start(run.policy, state !== 'evaluation'); await flush();
    for (const at of [1100, 1200, 1300, 1400, 1500, 1600]) {
        const telemetry = { ...observation, measuredAt: at, capturedAt: at, gear: 1, speed: 0,
            localVelocity: [0, 0, 0] as [number, number, number], gForce: [0, 0, 0] as [number, number, number],
            controls: { throttle: 0.3, brake: 0, steering: 0 } };
        run.input({ observation: telemetry, telemetry }, at);
        run.loop.recordTelemetry(telemetry);
        jest.advanceTimersByTime(20); await flush();
    }
    expect(run.loop.state.plan?.[0].action.gear).toBe(1);
    await run.loop.stop();
});

it('learns from executed controls and replaces the SAC plan at the warmup interval', async () => {
    const run = setup(), { observation } = run.fixture;
    observation.gear = -1;
    const targetGear = 1;
    Object.assign(run.policy.configuration.learning, {
        randomExplorationEnabled: false, explorationPlanIntervalSeconds: 0.6,
        throttleExplorationSpeedLimitKmh: 120,
    });
    const plan = await plannedDecision(run), replacement = await plannedDecision(run);
    const initial = { pedal: 0.25, steering: -0.2, gear: observation.gear };
    const middle = { pedal: -0.4, steering: 0.3, gear: targetGear };
    const late = { pedal: 0.75, steering: -0.5, gear: targetGear };
    const final = { pedal: 0.35, steering: 0.1, gear: targetGear };
    const preferred = Math.atanh(0.1);
    plan.plan = plan.plan.map((point) => ({ ...point, means: [preferred, 0],
        action: point.timeSeconds < 0.2 ? initial : point.timeSeconds < 0.4 ? middle : point.timeSeconds < 5 ? late : final }));
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(plan).mockResolvedValue(replacement);
    const learn = collectedTransitions(run.policy);
    const tick = async (time: number, gear: number, speed = 119) => {
        run.input({ observation: { ...observation, capturedAt: time, gear, speed } }, time);
        jest.advanceTimersByTime(20); await flush();
    };
    run.input({ observation: { ...observation, speed: 119 } }, 1000);
    await run.loop.start(run.policy, true); await flush();
    expect(decide).toHaveBeenCalledWith(expect.anything(), true, { max: targetGear },
        { throttleLimited: false, currentGear: observation.gear });
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(initial));
    expect(run.loop.state.plan?.at(-1)).toMatchObject({ timeSeconds: 5, action: final });
    const published = run.loop.state.plan;

    await tick(1200, observation.gear);
    expect(run.loop.state.action).toMatchObject({ ...drivingControllerAction(middle), shiftUp: true });
    await tick(1300, targetGear);
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(middle));
    await tick(1400, targetGear, 121);
    expect(run.loop.state.action).toMatchObject(drivingControllerAction({ ...late, pedal: 0.1 }));
    await tick(1500, targetGear);
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(late));
    await tick(1599, targetGear);
    expect(decide).toHaveBeenCalledTimes(1);
    expect(run.loop.state.plan).toBe(published);

    await tick(1600, targetGear);
    expect(decide).toHaveBeenCalledTimes(2);
    expect(run.loop.state.plan).not.toBe(published);
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(replacement.plan[0].action));
    const credits = learn.mock.calls.filter(([decision]) => decision === plan).flatMap(([, , , , actions]) => actions);
    expect(credits).toEqual(expect.arrayContaining([middle, { ...late, pedal: 0.1 }, late]
        .map((action) => expect.objectContaining({ action }))));
    expect(credits).not.toContainEqual(expect.objectContaining({ action: final }));
    await run.loop.stop();
});

it('waits for gear telemetry to shift on an MPC plan', async () => {
    const run = setup(), { observation } = run.fixture;
    const decision = await plannedDecision(run);
    decision.mpcPlan = true;
    decision.plan[0].action.gear = -1;
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    run.input({ observation: { ...observation, gearAvailable: false } }, 1000);

    await run.loop.start(run.policy, true); await flush();
    expect(decide).toHaveBeenCalledWith(expect.anything(), true, { max: 1 },
        { throttleLimited: false, currentGear: undefined });
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(decision.plan[0].action));
    expect(run.loop.state.action).toMatchObject({ shiftUp: false, shiftDown: false });
    await run.loop.stop();
});

it('publishes the full MPC preview and applies only its first action before replanning in evaluation', async () => {
    const run = setup(), { observation } = run.fixture;
    run.policy.configuration.learning.explorationPlanIntervalSeconds = 2;
    run.policy.configuration.runtime.inferencePlanTolerance = 0.5;
    const first = await plannedDecision(run), replacement = await plannedDecision(run);
    first.mpcPlan = true;
    replacement.mpcPlan = true;
    const firstAction = { ...first.plan[0].action, steering: 0.1 };
    first.plan[0].action = firstAction;
    first.plan[1].action = { ...firstAction, steering: 0.45 };
    const finalStep = first.plan[first.plan.length - 1];
    finalStep.action = { ...firstAction, steering: -0.6 };
    replacement.plan = first.plan.map((step) => ({ ...step, action: { ...step.action } }));
    replacement.plan[0].action.steering = 0.12;
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first).mockResolvedValueOnce(replacement);
    run.input({ observation }, 1000);
    await run.loop.start(run.policy, false); await flush();
    expect(run.loop.state.plan).toHaveLength(first.plan.length);
    expect(run.loop.state.plan?.at(-1)).toMatchObject({ timeSeconds: finalStep.timeSeconds, action: finalStep.action,
        speedKmh: finalStep.speedKmh, localVelocity: finalStep.localVelocity });

    run.input({ observation: { ...observation, capturedAt: 1050, measuredAt: 1050 } }, 1050);
    jest.advanceTimersByTime(20); await flush();
    expect(decide).toHaveBeenCalledTimes(1);
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(firstAction));

    run.input({ observation: { ...observation, capturedAt: 1100, measuredAt: 1100 } }, 1100);
    jest.advanceTimersByTime(20); await flush();
    expect(decide).toHaveBeenCalledTimes(2);
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(replacement.plan[0].action));
    await run.loop.stop();
});

it('executes and learns timed MPC controls until the replacement is acknowledged in training', async () => {
    const run = setup(), { observation } = run.fixture;
    run.policy.configuration.learning.explorationMode = 'mpc';
    run.policy.configuration.learning.explorationPlanIntervalSeconds = 0.35;
    const first = await plannedDecision(run), replacement = await plannedDecision(run, -1);
    first.mpcPlan = replacement.mpcPlan = true;
    const actualGear = observation.gear;
    const targetGear = 1;
    const automaticUpshift = actualGear + 1;
    first.plan.forEach(({ action }) => { action.gear = targetGear; });
    let finishInference!: (decision: PolicyDecision) => void;
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first)
        .mockImplementationOnce(() => new Promise((resolve) => { finishInference = resolve; }));
    const dynamics = jest.spyOn(run.policy, 'observeDynamicsSequence');
    const sac = collectedTransitions(run.policy);
    let measuredGear = actualGear;
    const tick = async (at: number, offTrack = false) => {
        const { live, vision, referenceLap, circuitMap } = run.fixture;
        const telemetry = { ...live, receivedAt: at, currentTelemetry: { ...live.currentTelemetry, Physics_gear: measuredGear + 1 } };
        const measured = readDrivingObservation(telemetry, { ...vision, capturedAt: at, telemetry }, referenceLap,
            50, at, run.policy.configuration, circuitMap).observation!;
        run.input({ observation: { ...measured, offTrack } }, at);
        jest.advanceTimersByTime(20); await flush();
        return run.loop.state.reward!.total;
    };
    let acknowledgeFirst!: (value: undefined) => void;
    run.controller.apply.mockImplementationOnce(() => new Promise((resolve) => { acknowledgeFirst = resolve; }));
    await run.loop.start(run.policy, true); await flush();
    run.input({ observation }, 1050);
    acknowledgeFirst(undefined); await flush();
    const published = run.loop.state.plan;
    expect(published).toHaveLength(first.plan.length);

    await tick(1050);
    expect(dynamics).not.toHaveBeenCalled();
    const rewards = [await tick(1100)];
    expect(run.loop.state.action.throttle).toBeCloseTo(0.21);
    expect(run.loop.state.action.steering).toBeCloseTo(0.03);
    measuredGear = automaticUpshift;
    rewards.push(await tick(1250));
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(first.plan[2].action));

    rewards.push(await tick(1399));
    expect(decide).toHaveBeenCalledTimes(1);
    expect(run.loop.state.plan).toBe(published);
    rewards.push(await tick(1400)); // 350 ms after the first controller acknowledgement.
    expect(decide).toHaveBeenCalledTimes(2);
    expect(run.loop.state.plan).toBe(published);
    rewards.push(await tick(1450, true));
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(first.plan[4].action));
    rewards.push(await tick(1475));
    expect(run.loop.state.plan).toBe(published);

    finishInference(replacement); await flush();
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(replacement.plan[0].action));
    expect(run.loop.state.plan).not.toBe(published);
    rewards.push(await tick(1525));
    await run.loop.finishTraining();

    const transitions = dynamics.mock.calls.map(([transition]) => transition);
    expect(transitions.map(({ reward }) => reward)).toEqual(rewards);
    expect(transitions.map(({ elapsedSeconds }) => elapsedSeconds)).toEqual([0.05, 0.15, 0.149, 0.001, 0.05, 0.025, 0.05]);
    expect(transitions[0]).toMatchObject({ currentGear: actualGear, nextGear: actualGear });
    expect(transitions[1]).toMatchObject({ currentGear: actualGear, nextGear: automaticUpshift });
    expect(transitions[2]).toMatchObject({ currentGear: automaticUpshift, nextGear: automaticUpshift });
    expect(transitions.slice(0, 6).every(({ spans }) => spans.every(({ action }) => action.gear === targetGear))).toBe(true);
    expect(transitions[1].spans[0].action.steering).toBeCloseTo(0.03);
    expect(transitions.flatMap(({ spans }) => spans).some(({ action }) => action.steering === first.plan[1].action.steering)).toBe(false);
    expect(transitions[5].spans).toEqual([{ action: first.plan[4].action, durationSeconds: 0.025 }]);
    expect(transitions[6].spans).toEqual([{ action: replacement.plan[0].action, durationSeconds: 0.05 }]);
    const outgoingCredits = sac.mock.calls.filter(([decision]) => decision === first).flatMap(([, , , , credits]) => credits);
    expect(outgoingCredits).toEqual(expect.arrayContaining([expect.objectContaining({ step: 4, action: first.plan[4].action })]));
    expect(outgoingCredits.some(({ step }) => step > 4)).toBe(false);
});

it('starts a fresh gear interval on replacement and switches at its plan-relative boundary', async () => {
    const run = setup(), { observation } = run.fixture;
    observation.gear = -1;
    run.policy.configuration.learning.explorationMode = 'random';
    run.policy.configuration.learning.gearExplorationUpdateHz = 1 / 0.35;
    await run.policy.initializeGpu();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    const input = new DrivingMemory(run.policy.configuration).encode(observation);
    const first = await gpu.forward(input);
    const replacement = await gpu.forward(input);
    const gear = -1, nextGear = 1;
    const outputs = (initialGear: number, laterGear: number) => [...run.policy.planTimes.flatMap((_, step) => {
        const logits = Array(DRIVING_GEAR_COUNT).fill(0);
        logits[drivingGearIndex(step === 0 ? initialGear : laterGear)] = 20;
        return [0, 0, ...logits];
    }), 0];
    first.outputs = outputs(gear, nextGear);
    replacement.outputs = outputs(nextGear, gear);
    jest.mocked(gpu.forward).mockResolvedValueOnce(first).mockResolvedValueOnce(replacement);

    await run.loop.start(run.policy, true); await flush();
    expect(run.loop.state.plan?.slice(0, 5).map(({ action }) => action.gear)).toEqual([gear, gear, gear, gear, nextGear]);

    const fresh = { ...observation, capturedAt: 1200 };
    const tick = async (time: number, measuredGear: number) => {
        run.input({ observation: fresh, telemetry: { ...fresh, gear: measuredGear, measuredAt: time } }, time);
        jest.advanceTimersByTime(20); await flush();
    };
    await tick(1200, gear);
    expect(run.loop.state.plan?.slice(0, 5).map(({ action }) => action.gear)).toEqual([nextGear, nextGear, nextGear, nextGear, gear]);
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining({ shiftUp: true, shiftDown: false }));
    await tick(1350, nextGear);
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining({ shiftUp: false, shiftDown: false }));
    await tick(1549, nextGear);
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining({ shiftUp: false, shiftDown: false }));
    await tick(1550, nextGear);
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining({ shiftUp: false, shiftDown: true }));
    await run.loop.stop();
});

it('schedules live plans from the first acknowledgement and uses the latest unused frame', async () => {
    const run = setup();
    run.policy.configuration.learning.explorationPlanIntervalSeconds = 0.6;
    const first = await plannedDecision(run), replacement = await plannedDecision(run);
    for (const decision of [first, replacement]) {
        decision.plan.forEach((point) => { point.action = { ...point.action, pedal: 0.2, steering: 0.1 }; });
    }
    let acknowledge!: () => void;
    run.controller.apply.mockImplementationOnce(() => new Promise<void>((resolve) => { acknowledge = resolve; }));
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first).mockResolvedValueOnce(replacement);
    const learn = collectedTransitions(run.policy);
    await run.loop.start(run.policy, true); await flush();
    run.input({ observation: run.fixture.observation }, 1100);
    acknowledge(); await flush();
    const published = run.loop.state.plan;
    expect(published?.[0].action).toEqual(first.plan[0].action);

    const tick = async (capturedAt: number, time = capturedAt) => {
        run.input({ observation: { ...run.fixture.observation, capturedAt } }, time);
        jest.advanceTimersByTime(20); await flush();
    };
    await tick(1300);
    await tick(1500);
    await tick(1500, 1699);
    expect(run.loop.state.plan).toBe(published);
    expect(decide).toHaveBeenCalledTimes(1);
    expect(learn).toHaveBeenCalled();
    expect(learn.mock.calls.every(([decision]) => decision === first)).toBe(true);

    await tick(1500, 1700);
    expect(decide).toHaveBeenCalledTimes(2);
    expect(decide.mock.calls[1][0].recurrent?.capturedAt).toBe(1500);
    expect(run.loop.state.plan).not.toBe(published);
    expect(run.loop.state.plan?.[0].action).toEqual(replacement.plan[0].action);

    await tick(1500, 2300);
    expect(decide).toHaveBeenCalledTimes(2);
    await run.loop.stop();
});

it('measures four seconds from the first acknowledgement and waits for pending inference', async () => {
    const run = setup();
    run.policy.configuration.runtime.inferencePlanTolerance = 0.4;
    run.policy.configuration.runtime.maxTransitionSeconds = 5;
    const first = await plannedDecision(run), confirmation = await plannedDecision(run), replacement = await plannedDecision(run);
    for (const decision of [first, confirmation, replacement]) {
        decision.plan.forEach((point) => { point.action = { ...point.action, pedal: 0.2, steering: 0.1 }; });
    }
    let finish!: (decision: PolicyDecision) => void, acknowledge!: () => void;
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first).mockResolvedValueOnce(confirmation)
        .mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
    run.controller.apply.mockImplementationOnce(() => new Promise<void>((resolve) => { acknowledge = resolve; }));
    await run.loop.start(run.policy, false); await flush();
    run.input({ observation: run.fixture.observation }, 1400);
    acknowledge(); await flush();
    const published = run.loop.state.plan;

    run.input({ observation: { ...run.fixture.observation, capturedAt: 5300 } }, 5300);
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state.plan).toBe(published);
    expect(confirmation.gpu.released).toBe(true);

    const latest = { observation: { ...run.fixture.observation, capturedAt: 5399 } };
    run.input(latest, 5399);
    jest.advanceTimersByTime(20); await flush();
    run.input(latest, 5400);
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state.plan).toBe(published);

    finish(replacement); await flush();
    expect(run.loop.state.plan).not.toBe(published);
    expect(run.loop.state.plan?.[0].action).toEqual(replacement.plan[0].action);
    await run.loop.stop();
});

it.each([true, false].flatMap((train) => [-1, 1].map((direction) => ({ train, direction }))))(
    'preserves full steering across speed changes during pending inference (training=$train, direction=$direction)', async ({ train, direction }) => {
        const run = setup();
        const decision = await plannedDecision(run);
        const requested = { throttle: 0.7, brake: 0, steering: direction, shiftUp: false, shiftDown: false };
        decision.plan.forEach((slot) => { slot.action = { ...slot.action, pedal: requested.throttle, steering: direction }; });
        let finish!: (value: typeof decision) => void;
        const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision)
            .mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
        run.input({ observation: { ...run.fixture.observation, speed: 0 } }, 1000);
        await run.loop.start(run.policy, train); await flush();
        expect(run.controller.apply).toHaveBeenLastCalledWith(requested);
        run.input({ observation: { ...run.fixture.observation, capturedAt: 1100, speed: 100 } }, 1100);
        jest.advanceTimersByTime(20); await flush();
        expect(decide).toHaveBeenCalledTimes(2);
        expect(run.loop.state.action).toEqual(requested);
        for (const [at, speed] of [[1120, 200], [1140, 300], [1160, 50], [1180, 0]]) {
            // Telemetry changes while the camera frame and inference remain pending.
            run.input({ observation: { ...run.fixture.observation, capturedAt: 1100, speed } }, at);
            jest.advanceTimersByTime(20); await flush();
            expect(run.loop.state.action).toEqual(requested);
            expect(run.controller.apply).toHaveBeenLastCalledWith(run.loop.state.action);
        }
        expect(decision.plan.every(({ action }) => action.steering === direction)).toBe(true);
        run.input({ observation: { ...run.fixture.observation, capturedAt: 1100, speed: 200 } }, 1200);
        jest.advanceTimersByTime(20); await flush();
        finish(decision); await flush();
        expect(run.controller.apply).toHaveBeenLastCalledWith(requested);
        await run.loop.stop();
    });

it('records uncapped controls for reward credit while retaining the sampled policy actions', async () => {
    const run = setup();
    const decision = await plannedDecision(run);
    decision.plan.forEach((slot) => {
        slot.action.steering = 0.8;
        slot.latent[1] = Math.atanh(0.8);
    });
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    const learn = collectedTransitions(run.policy);
    run.input({ observation: { ...run.fixture.observation, speed: 200 } }, 1000);
    await run.loop.start(run.policy, true); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1100, speed: 200 } }, 1100);
    jest.advanceTimersByTime(20); await flush();
    expect(learn).toHaveBeenCalled();
    expect(learn.mock.calls[0][4].every(({ action }) => action?.steering === 0.8)).toBe(true);
    expect(decision.plan[0].action.steering).toBe(0.8);
    expect(decision.plan[0].latent[1]).toBe(Math.atanh(0.8));
    await run.loop.stop();
});

it.each([true, false])('interpolates due slots, skips missed slots and holds the final controls (training=%s)', async (train) => {
    const run = setup();
    const decision = await plannedDecision(run);
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    await run.loop.start(run.policy, train); await flush();
    for (const [at, position] of [[1099, 0.99], [1100, 1], [1200, 2], [1380, 3.8], [4000, 30], [4500, 35], [6000, 50], [6500, 50]]) {
        run.input({ observation: run.fixture.observation }, at);
        jest.advanceTimersByTime(100); await flush();
        expect(run.loop.state.action.throttle).toBeCloseTo(Math.min(0.98, 0.2 + position * 0.02));
        expect(run.loop.state.action.steering).toBeCloseTo(Math.min(0.98, (position + 1) * 0.02));
        expect(run.controller.apply).toHaveBeenLastCalledWith(run.loop.state.action);
    }
    expect(decide).toHaveBeenCalledTimes(1);
    expect(run.controller.apply.mock.calls.some(([action]) => action.steering === decision.plan[4].action.steering)).toBe(false);
    await run.loop.stop();
    expect(decision.gpu.released).toBe(true);
});

it.each([true, false])('interpolates signed pedal and steering every 20 ms with manual polling=%s', async (withManual) => {
    const run = setup(withManual);
    run.fixture.observation.gear = -1;
    const decision = await plannedDecision(run);
    decision.plan[0].action = { pedal: 0.8, steering: -0.8, gear: -1 };
    decision.plan[1].action = { pedal: -0.8, steering: 0.8, gear: 1 };
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    await run.loop.start(run.policy, false); await flush();
    for (let elapsed = 20; elapsed <= 100; elapsed += 20) {
        run.input({ observation: run.fixture.observation }, 1000 + elapsed);
        jest.advanceTimersByTime(20); await flush();
        const action = run.loop.state.action, progress = elapsed / 100;
        const pedal = 0.8 - 1.6 * progress;
        expect(action.throttle).toBeCloseTo(Math.max(0, pedal));
        expect(action.brake).toBeCloseTo(Math.max(0, -pedal));
        expect(action.throttle * action.brake).toBe(0);
        expect(action.steering).toBeCloseTo(-0.8 + 1.6 * progress);
        expect(action.shiftUp).toBe(elapsed === 100);
        expect(action.shiftDown).toBe(false);
        expect(run.controller.apply).toHaveBeenLastCalledWith(action);
    }
    expect(run.controller.apply).toHaveBeenCalledTimes(6);
    expect(run.loop.state.plan?.[0].action).toEqual(decision.plan[0].action);
    await run.loop.stop();
});

it('uses configured knot times and does not repeat a shift while interpolating from unchanged telemetry', async () => {
    const run = setup();
    run.fixture.observation.gear = -1;
    run.policy.configuration.actions.planTimesSeconds = [0, 0.2, 1];
    const decision = await plannedDecision(run);
    decision.plan[0].action.steering = -1;
    decision.plan[0].action.gear = -1;
    decision.plan[1].action = { pedal: 1, steering: 1, gear: 1 };
    decision.plan[2].action = { ...decision.plan[2].action, steering: -1, gear: -1 };
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    await run.loop.start(run.policy, false); await flush();
    for (const [at, steering, shiftUp] of [[1100, 0, false], [1200, 1, true], [1300, 0.75, false],
        [1600, 0, false], [1800, -0.5, false], [2200, -1, false]] as const) {
        run.input({ observation: run.fixture.observation }, at);
        jest.advanceTimersByTime(20); await flush();
        expect(run.loop.state.action.steering).toBeCloseTo(steering);
        expect(run.loop.state.action.shiftUp).toBe(shiftUp);
    }
    await run.loop.stop();
});

it('credits analog interpolation throughout the slot and credits the current target gear once', async () => {
    const run = setup();
    const decision = await plannedDecision(run);
    decision.plan[1].action.gear = -1;
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    const learn = collectedTransitions(run.policy);
    await run.loop.start(run.policy, true); await flush();
    for (const at of [1020, 1040, 1060, 1080]) {
        run.input({ observation: run.fixture.observation }, at);
        jest.advanceTimersByTime(20); await flush();
    }
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1100 } }, 1100);
    jest.advanceTimersByTime(20); await flush();
    expect(learn).toHaveBeenCalledTimes(5);
    expect(learn.mock.calls.map(([sample]) => sample)).toEqual(Array(5).fill(decision));
    expect(learn.mock.calls.map(([, , , elapsed]) => elapsed)).toEqual(Array(5).fill(0.1));
    expect(learn.mock.calls.reduce((sum, [, reward]) => sum + reward, 0)).toBeCloseTo(run.loop.state.reward!.total);
    const credits = learn.mock.calls.flatMap(([, , , , segment]) => segment);
    const weight = (step: number) => credits.filter((credit) => credit.step === step)
        .reduce((sum, credit) => sum + credit.weight, 0) / 5; // Equal 20 ms segments.
    expect(weight(0)).toBeCloseTo(0.6);
    expect(weight(1)).toBeCloseTo(0.4);
    expect(credits.filter(({ gearWeight, weight }) => (gearWeight ?? weight) > 0)).toEqual([
        expect.objectContaining({ step: 0, appliedAt: 1000, gear: 1, gearWeight: 1 }),
    ]);
    expect(credits.filter(({ step }) => step === 1).every(({ gearWeight }) => gearWeight === 0)).toBe(true);
    expect(credits.find(({ appliedAt }) => appliedAt === 1040)?.action?.steering).toBeCloseTo(0.028);
    await run.loop.stop();
});

it('starts interpolation at the first acknowledgement and credits a delayed command only after acknowledgement', async () => {
    const run = setup();
    const decision = await plannedDecision(run);
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    const learn = collectedTransitions(run.policy);
    let acknowledge!: () => void;
    run.controller.apply.mockImplementationOnce(() => new Promise<void>((resolve) => { acknowledge = resolve; }));
    await run.loop.start(run.policy, true); await flush();
    run.input({ observation: run.fixture.observation }, 1100);
    acknowledge(); await flush();
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(decision.plan[0].action));
    run.controller.apply.mockImplementationOnce(() => new Promise<void>((resolve) => { acknowledge = resolve; }));
    run.input({ observation: run.fixture.observation }, 1120);
    jest.advanceTimersByTime(20); await flush();
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining({ steering: 0.024 }));
    run.input({ observation: run.fixture.observation }, 1160);
    acknowledge(); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(20); await flush();
    expect(learn).toHaveBeenCalledTimes(2);
    expect(learn.mock.calls.map(([, , , elapsed]) => elapsed)).toEqual([0.2, 0.2]);
    const total = run.loop.state.reward!.total;
    expect(learn.mock.calls[0][1]).toBeCloseTo(total * 0.6);
    expect(learn.mock.calls[1][1]).toBeCloseTo(total * 0.4);
    const credits = learn.mock.calls.flatMap(([, , , , segment]) => segment);
    expect(credits.map(({ appliedAt }) => appliedAt)).toEqual([1100, 1160, 1160]);
    expect(learn.mock.calls[0][4].map(({ step, weight }) => [step, weight])).toEqual([[0, 1]]);
    // The second command used the 1120 ms interpolation position but only earns
    // its 40 ms acknowledged share of reward after the write completes at 1160.
    expect(learn.mock.calls[1][4].find(({ step }) => step === 1)?.weight).toBeCloseTo(0.2);
    await run.loop.stop();
});

it.each(['learning', 'inference'] as const)('advances the new plan during learning and the old plan during inference (pending=%s)', async (stage) => {
    const run = setup();
    const first = await plannedDecision(run), second = await plannedDecision(run, -1);
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first);
    await run.loop.start(run.policy, true); await flush();
    let finish!: () => void;
    if (stage === 'learning') {
        jest.spyOn(run.policy, 'learnAsync').mockImplementationOnce((decision) => {
            expect(decision.input).toEqual(first.input);
            expect(run.loop.state.plan?.[0].action).toEqual(second.plan[0].action);
            return new Promise<void>((resolve) => { finish = resolve; });
        });
        decide.mockResolvedValueOnce(second);
    } else decide.mockImplementationOnce(() => new Promise((resolve) => { finish = () => resolve(second); }));
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    if (stage === 'learning') expect(run.loop.state.plan?.[0].action).toEqual(second.plan[0].action);
    for (const at of [1500, 1550, 2000]) {
        const position = (at - (stage === 'learning' ? 1200 : 1000)) / 100;
        run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, at);
        jest.advanceTimersByTime(100); await flush();
        expect(run.loop.state.action.throttle).toBeCloseTo(0.2 + position * 0.02);
        expect(run.loop.state.action.steering).toBeCloseTo((stage === 'learning' ? -1 : 1) * (position + 1) * 0.02);
        expect(run.controller.apply).toHaveBeenLastCalledWith(run.loop.state.action);
    }
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 2100);
    finish(); await flush();
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining(drivingControllerAction(second.plan[stage === 'learning' ? 8 : 0].action)));
    expect(run.loop.state.plan?.[0].action).toEqual(second.plan[0].action);
    expect(first.gpu.released).toBe(true); // Later consequences replay the saved input with updated weights.
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 2199);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.action.steering).toBeCloseTo(stage === 'learning' ? -0.2198 : -0.0398);
    expect(run.loop.state.action.throttle).toBeCloseTo(stage === 'learning' ? 0.3998 : 0.2198);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 2200);
    jest.advanceTimersByTime(100); await flush();
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining(drivingControllerAction(second.plan[stage === 'learning' ? 10 : 1].action)));
    await run.loop.stop();
});

it('rewards every executed slot by acknowledged duration and excludes a skipped slot', async () => {
    const run = setup(), config = cloneConfig();
    config.actions.planTimesSeconds = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1, config);
    const decision = await plannedDecision(run);
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    const learn = collectedTransitions(run.policy);
    await run.loop.start(run.policy, true); await flush();
    for (const at of [1100, 1200, 1400, 1500, 1600]) {
        run.input({ observation: run.fixture.observation }, at);
        jest.advanceTimersByTime(100); await flush();
    }
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1800 } }, 1800);
    jest.advanceTimersByTime(100); await flush();
    expect(learn).toHaveBeenCalledTimes(6);
    expect(learn.mock.calls.map(([sample]) => sample)).toEqual(Array(6).fill(decision));
    expect(learn.mock.calls.map(([, , , elapsed]) => elapsed)).toEqual(Array(6).fill(0.8));
    const shares = [0.125, 0.125, 0.25, 0.125, 0.125, 0.25];
    learn.mock.calls.forEach(([, reward], index) => expect(reward).toBeCloseTo(run.loop.state.reward!.total * shares[index]));
    expect(learn.mock.calls.flatMap(([, , , , credits]) => credits.map(({ step, weight, gear, gearWeight }) => [step, weight, gear, gearWeight])))
        .toEqual([0, 1, 2, 4, 5, 6].map((step) => [step, 1, 1, 1]));
    await run.loop.stop();
});

it.each([true, false].flatMap((train) => [20, 100].map((pollMs) => ({ train, pollMs }))))(
    'scores steering and pedal reversals between camera frames (training=$train, poll=$pollMs ms)', async ({ train, pollMs }) => {
    const run = setup(), first = await plannedDecision(run), second = await plannedDecision(run);
    const held = { steering: 0.4, pedal: 0.8 };
    first.plan.forEach((slot, step) => { slot.action = { ...slot.action, ...(step === 1 ? { steering: -0.4, pedal: -0.6 } : held) }; });
    second.plan.forEach((slot) => { slot.action = { ...slot.action, ...held }; });
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first).mockResolvedValue(second);
    const learn = collectedTransitions(run.policy);
    await run.loop.start(run.policy, train); await flush();
    for (let at = 1000 + pollMs; at < 1400; at += pollMs) {
        run.input({ observation: run.fixture.observation }, at);
        jest.advanceTimersByTime(pollMs); await flush();
        const steering = at < 1100 ? 0.4 - 0.8 * (at - 1000) / 100
            : at < 1200 ? -0.4 + 0.8 * (at - 1100) / 100 : 0.4;
        expect(run.loop.state.action.steering).toBeCloseTo(steering);
    }
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1400 } }, 1400);
    jest.advanceTimersByTime(100); await flush();
    const reward = run.loop.state.reward!;
    expect(reward.steeringChange).toBeCloseTo(-0.032);
    const throttlePenalty = pollMs === 20 ? -0.0536 : -0.032;
    const brakePenalty = pollMs === 20 ? -0.0792 : -0.036;
    expect(reward.throttleChange).toBeCloseTo(throttlePenalty);
    expect(reward.brakeChange).toBeCloseTo(brakePenalty);
    expect(reward.total).toBeCloseTo(-2 - 0.032 + throttlePenalty + brakePenalty);
    expect(run.loop.state.episodeReward).toBe(reward.total);
    expect(learn).toHaveBeenCalledTimes(train ? 400 / pollMs : 0);
    if (train) {
        expect(learn.mock.calls.reduce((sum, [, value]) => sum + value, 0)).toBeCloseTo(reward.total);
        for (const [, value] of learn.mock.calls) expect(value).toBeCloseTo(reward.total * pollMs / 400);
    }
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.reward).toBe(reward);
    expect(run.loop.state.episodeReward).toBe(reward.total);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1600 } }, 1600);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.reward!.steeringChange).toBe(0);
    expect(run.loop.state.reward!.throttleChange).toBe(0);
    expect(run.loop.state.reward!.brakeChange).toBe(0);
    expect(run.loop.state.action.steering).toBe(0.4);
    expect(decide).toHaveBeenCalledTimes(3);
    await run.loop.stop();
});

it.each([
    { turn: 'none', steeringCost: 0, throttleCost: 0 },
    { turn: 'on replacement', steeringCost: -0.032, throttleCost: -0.006 },
    { turn: 'just before replacement', steeringCost: -0.018, throttleCost: -0.004 },
])('tracks steering and throttle across a plan replacement (reversal=$turn)', async ({ turn, steeringCost, throttleCost }) => {
    const run = setup(), first = await plannedDecision(run), second = await plannedDecision(run);
    const tail = turn === 'just before replacement' ? { steering: -0.1, pedal: 0.2 } : { steering: 0.4, pedal: 0.7 };
    const points = [{ steering: -0.4, pedal: 0.1 }, { steering: -0.1, pedal: 0.3 }, { steering: 0.2, pedal: 0.5 }];
    first.plan.forEach((slot, i) => { slot.action = { ...slot.action, ...(points[i] ?? tail) }; });
    const replacement = turn === 'none' ? { steering: 0.8, pedal: 0.9 } : { steering: -0.4, pedal: -0.5 };
    second.plan.forEach((slot) => { slot.action = { ...slot.action, ...replacement }; });
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first);
    await run.loop.start(run.policy, true); await flush();
    let finish!: () => void;
    decide.mockImplementationOnce(() => new Promise((resolve) => { finish = () => resolve(second); }));
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.reward!.steeringChange).toBe(0);
    expect(run.loop.state.reward!.throttleChange).toBe(0);
    expect(run.loop.state.reward!.brakeChange).toBe(0);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1300);
    jest.advanceTimersByTime(100); await flush();
    finish(); await flush();
    expect(run.loop.state.action.steering).toBe(replacement.steering);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1500 } }, 1500);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.reward!.steeringChange).toBeCloseTo(steeringCost, 8);
    expect(run.loop.state.reward!.throttleChange).toBeCloseTo(throttleCost, 8);
    expect(run.loop.state.reward!.brakeChange).toBeCloseTo(turn === 'none' ? 0 : -1.25, 8);
    await run.loop.stop();
});

it.each([0.001, 0.8])('splits outgoing plan credit during inference including tails after an update (sequence=%s)', async (sequenceSeconds) => {
    const run = setup();
    run.policy.configuration.learning.sequenceSeconds = sequenceSeconds;
    const first = await plannedDecision(run), second = await plannedDecision(run, -1);
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first);
    const learn = collectedTransitions(run.policy);
    await run.loop.start(run.policy, true); await flush();
    let finish!: () => void;
    decide.mockImplementationOnce(() => new Promise((resolve) => { finish = () => resolve(second); }));
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1500);
    jest.advanceTimersByTime(100); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1600);
    finish(); await flush();
    learn.mockClear();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1800, normalizedPosition: 0.252 } }, 1800);
    jest.advanceTimersByTime(100); await flush();
    const total = run.loop.state.reward!.total;
    if (sequenceSeconds === 0.8) {
        expect(learn).toHaveBeenCalledTimes(1); // The tail's own horizon has not matured.
        run.loop.setControlSource('manual'); await flush(); // Close its partial window.
    }
    expect(learn).toHaveBeenCalledTimes(sequenceSeconds === 0.8 ? 4 : 3);
    expect(learn.mock.calls.map(([decision]) => decision)).toEqual(sequenceSeconds === 0.8
        ? [first, first, first, second] : [first, first, second]);
    const tails = learn.mock.calls.slice(-3, -1);
    expect(tails[0][1]).toBeCloseTo(total / 2);
    expect(tails[1][1]).toBeCloseTo(total / 6);
    expect(tails.map(([, , , elapsed]) => elapsed)).toEqual([0.6, 0.6]);
    expect(tails.map(([, , , , credits]) => credits.map(({ step, weight }) => [step, weight])))
        .toEqual([[[2, 1]], [[5, 1]]]);
    const last = learn.mock.calls[learn.mock.calls.length - 1];
    expect(last[1]).toBeCloseTo(total / 3);
    expect(last[4].map(({ step, weight }) => [step, weight])).toEqual([[0, 1]]);
    expect(first.gpu.released).toBe(true);
    await run.loop.stop();
});

it.each([true, false])('credits each target gear knot even when a pulse spans several knots (training=%s)', async (train) => {
    const run = setup(), config = cloneConfig();
    run.fixture.observation.gear = 0;
    config.actions.planTimesSeconds = [0, 0.02, 0.04, 0.06, 0.08];
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1, config);
    const decision = await plannedDecision(run), targets = [1, 1, -1, -1, 1];
    decision.plan.forEach((slot, step) => { slot.action.gear = targets[step]; });
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    const learn = collectedTransitions(run.policy);
    await run.loop.start(run.policy, train); await flush();
    expect(run.loop.state.action).toMatchObject({ shiftUp: true, shiftDown: false });
    for (let step = 1; step < targets.length; step++) {
        run.input({ observation: run.fixture.observation }, 1000 + step * 20);
        jest.advanceTimersByTime(20); await flush();
        expect(run.loop.state.action).toMatchObject({ shiftUp: true, shiftDown: false });
    }
    run.input({ observation: run.fixture.observation }, 1180);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.action).toMatchObject({ shiftUp: false, shiftDown: false });
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(20); await flush();
    expect(learn).toHaveBeenCalledTimes(train ? 6 : 0);
    if (train) {
        expect(learn.mock.calls.map(([sample]) => sample)).toEqual(Array(6).fill(decision));
        expect(learn.mock.calls.map(([, , , elapsed]) => elapsed)).toEqual(Array(6).fill(0.2));
        expect(learn.mock.calls.reduce((sum, [, reward]) => sum + reward, 0)).toBeCloseTo(run.loop.state.reward!.total);
        const credits = learn.mock.calls.flatMap(([, , , , segment]) => segment);
        expect(credits.map(({ gear }) => gear)).toEqual([...targets, targets[4]]);
        expect(credits.map(({ gearWeight }) => gearWeight)).toEqual([1, 1, 1, 1, 1, 0]);
    }
    await run.loop.stop();
});

it.each([true, false])('uses a replacement target after releasing the previous pulse (training=%s)', async (train) => {
    const run = setup();
    run.fixture.observation.gear = 0;
    run.policy.configuration.actions.shiftPulseMs = 200;
    const first = await plannedDecision(run), second = await plannedDecision(run);
    second.plan.forEach(({ action }) => { action.gear = -1; action.pedal = -0.6; });
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValue(first).mockResolvedValueOnce(first).mockResolvedValueOnce(second);
    await run.loop.start(run.policy, train); await flush();
    const observation = { ...run.fixture.observation, capturedAt: 1100, gear: 1 };
    const tick = async (time: number) => {
        run.input({ observation, telemetry: { ...observation, measuredAt: time } }, time);
        jest.advanceTimersByTime(20); await flush();
    };
    await tick(1100);
    expect(decide).toHaveBeenCalledTimes(2);
    expect(run.loop.state.plan?.[0].action.gear).toBe(-1);
    expect(run.loop.state.action).toMatchObject({ brake: 0.6, shiftUp: true, shiftDown: false });
    await tick(1200);
    expect(run.loop.state.action).toMatchObject({ shiftUp: false, shiftDown: false });
    await tick(1220);
    expect(run.loop.state.action).toMatchObject({ shiftUp: false, shiftDown: true });
    await run.loop.stop();
});

it.each([[1, 'shiftUp'], [-1, 'shiftDown']] as const)('credits direction %s once even when its pulse overlaps a replacement plan', async (targetGear, paddle) => {
    const run = setup(), config = cloneConfig();
    run.fixture.observation.gear = 0;
    config.actions.planTimesSeconds = [0, 0.2];
    config.actions.shiftPulseMs = 160;
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1, config);
    const first = await plannedDecision(run), hold = await plannedDecision(run, -1);
    hold.plan.forEach((point) => { point.action.pedal = -0.6; });
    first.plan[0].action.gear = targetGear;
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first).mockResolvedValueOnce(hold);
    const learn = collectedTransitions(run.policy);
    const { observation } = run.fixture;
    const tick = async (at: number, capturedAt: number, measuredAt: number) => {
        run.input({ observation: { ...observation, capturedAt } }, at, measuredAt);
        jest.advanceTimersByTime(20); await flush();
    };

    await run.loop.start(run.policy, true); await flush();
    await tick(1020, 1000, 1000);
    await tick(1100, 1100, 1010); // Telemetry cuts through the first acknowledged press.
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining({ ...drivingControllerAction(hold.plan[0].action), [paddle]: true }));
    await tick(1120, 1100, 1010);
    await tick(1140, 1140, 1130);

    const credits = learn.mock.calls.flatMap(([decision, , , , entries]) =>
        entries.filter(({ step }) => step === 0).map((credit) => [decision, credit] as const));
    expect(credits.map(([decision, { appliedAt, gear, gearWeight, action }]) =>
        [decision === hold ? 'replacement' : 'original', appliedAt, gear, gearWeight, action!.gear])).toEqual([
        ['original', 1000, targetGear, 1, targetGear],
        ['original', 1000, targetGear, 0, targetGear],
        ['original', 1020, targetGear, 0, targetGear],
        ['replacement', 1100, 1, 1, 1],
        ['replacement', 1120, 1, 0, 1],
    ]);
    await tick(1160, 1140, 1130);
    const writes = run.controller.apply.mock.calls;
    expect(writes[writes.length - 1][0][paddle]).toBe(false);
    expect(writes.filter(([action], index) => action[paddle] && !writes[index - 1]?.[0][paddle])).toHaveLength(1);
    await run.loop.stop();
});

it('finishes an in-flight plan write and releases its paddle before shifting with the replacement plan', async () => {
    const run = setup();
    run.fixture.observation.gear = -1;
    const first = await plannedDecision(run), second = await plannedDecision(run, -1);
    first.plan.forEach(({ action }, step) => { action.gear = step === 5 ? 1 : -1; });
    second.plan.forEach(({ action }) => { action.gear = -1; });
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first);
    await run.loop.start(run.policy, true); await flush();
    let ready!: () => void, acknowledge!: () => void;
    decide.mockImplementationOnce(() => new Promise((resolve) => { ready = () => resolve(second); }));
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    run.controller.apply.mockImplementationOnce(() => new Promise<void>((resolve) => { acknowledge = resolve; }));
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1500);
    jest.advanceTimersByTime(100); await flush();
    expect(run.controller.apply).toHaveBeenLastCalledWith({ ...drivingControllerAction(first.plan[5].action), shiftUp: true, shiftDown: false });
    ready(); await flush();
    expect(run.loop.state.plan?.[0].action).toEqual(first.plan[0].action);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1700);
    acknowledge(); await flush();
    expect(run.loop.state.plan?.[0].action).toEqual(second.plan[0].action);
    expect(run.controller.apply).toHaveBeenLastCalledWith({ ...drivingControllerAction(second.plan[0].action), shiftUp: true, shiftDown: false });
    const observation = { ...run.fixture.observation, capturedAt: 1200 };
    run.input({ observation, telemetry: { ...observation, measuredAt: 1800, gear: 1 } }, 1800);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.action).toMatchObject({ shiftUp: false, shiftDown: false });
    run.input({ observation, telemetry: { ...observation, measuredAt: 1820, gear: 1 } }, 1820);
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state.action).toMatchObject({ shiftUp: false, shiftDown: true });
    await run.loop.stop();
});

it('does not re-press a released paddle when a new output arrives during its acknowledgement', async () => {
    const run = setup();
    run.fixture.observation.gear = -1;
    const first = await plannedDecision(run), second = await plannedDecision(run, -1);
    first.plan.forEach(({ action }, step) => { action.gear = step === 5 ? 1 : -1; });
    second.plan.forEach(({ action }) => { action.gear = -1; });
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first);
    await run.loop.start(run.policy, true); await flush();
    let ready!: () => void, acknowledge!: () => void;
    decide.mockImplementationOnce(() => new Promise((resolve) => { ready = () => resolve(second); }));
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1500);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.action.shiftUp).toBe(true);
    run.controller.apply.mockImplementationOnce(() => new Promise<void>((resolve) => { acknowledge = resolve; }));
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1600);
    jest.advanceTimersByTime(100); await flush();
    ready(); await flush();
    acknowledge(); await flush();
    expect(run.controller.apply).toHaveBeenLastCalledWith({ ...drivingControllerAction(second.plan[0].action), shiftUp: false, shiftDown: false });
    expect(run.controller.apply.mock.calls.filter(([action]) => action.shiftUp)).toHaveLength(1);
    await run.loop.stop();
});

it('keeps model inference and GPU training active with profiling disabled', async () => {
    const run = setup();
    const decide = jest.spyOn(run.policy, 'decideAsync');
    const learn = jest.spyOn(run.policy, 'learnSequenceAsync');
    const trainBatch = jest.spyOn(run.policy, 'trainBatchAsync');
    await run.loop.start(run.policy, true); await flush();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(200); await flush();
    expect(decide).toHaveBeenCalledTimes(2);
    expect(learn).toHaveBeenCalledTimes(1);
    expect(trainBatch).toHaveBeenCalledWith(expect.any(Function), undefined);
    expect(gpu.finishTraining).toHaveBeenCalled();
    expect(run.loop.getModelTimingSnapshot()).toBeUndefined();
    await run.loop.stop();
});

it('starts profiling at the next model cycle after re-enabling during an in-flight inference', async () => {
    const run = setup();
    run.loop.setProfilingEnabled(true);
    const decide = run.policy.decideAsync.bind(run.policy);
    let finishInference!: () => void;
    jest.spyOn(run.policy, 'decideAsync').mockImplementationOnce(async (...args) => {
        await new Promise<void>((resolve) => { finishInference = resolve; });
        return decide(...args);
    });
    await run.loop.start(run.policy, false); await flush();
    expect(run.loop.getModelTimingSnapshot()).toMatchObject({ currentStage: 'inference' });

    run.loop.setProfilingEnabled(false);
    expect(run.loop.getModelTimingSnapshot()).toBeUndefined();
    run.loop.setProfilingEnabled(true);
    finishInference(); await flush();
    expect(run.loop.state.plan).not.toBeNull();
    expect(run.loop.getModelTimingSnapshot()).toBeUndefined();

    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(200); await flush();
    expect(run.loop.getModelTimingSnapshot()).toMatchObject({ capturedAt: 1200, state: 'complete' });
    run.loop.setProfilingEnabled(false);
    expect(run.loop.getModelTimingSnapshot()).toBeUndefined();
    await run.loop.stop();
});

it.each([true, false])('profiles model work on fresh AI cycles and retains it while waiting (training=%s)', async (train) => {
    const run = setup();
    run.loop.setProfilingEnabled(true);
    run.policy.configuration.runtime.inferencePlanTolerance = 0.4;
    let elapsed = 0;
    jest.spyOn(performance, 'now').mockImplementation(() => elapsed);
    const encode = DrivingMemory.prototype.encode;
    jest.spyOn(DrivingMemory.prototype, 'encode').mockImplementation(function (this: DrivingMemory, ...args) {
        elapsed += 2;
        return encode.apply(this, args);
    });
    const decide = run.policy.decideAsync.bind(run.policy);
    jest.spyOn(run.policy, 'decideAsync').mockImplementation(async (...args) => { elapsed += 7; return holdGear(await decide(...args)); });
    const learn = run.policy.trainBatchAsync.bind(run.policy);
    jest.spyOn(run.policy, 'trainBatchAsync').mockImplementation(async (trainBatch, onSubmitted) => { elapsed += 11; await learn(trainBatch, onSubmitted); });
    run.controller.apply.mockImplementation(async () => { elapsed += 3; });
    expect(run.loop.getModelTimingSnapshot()).toBeUndefined();
    await run.loop.start(run.policy, train); await flush();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    jest.mocked(gpu.finishTraining).mockImplementation(async () => {
        elapsed += 17;
        expect(run.loop.getModelTimingSnapshot()).toMatchObject({ currentStage: 'learningWait', stageElapsedMs: 17,
            stages: { learning: 11 }, historyLength: 3 });
    });
    const first = run.loop.getModelTimingSnapshot();
    expect(first).toMatchObject({ capturedAt: 1000, training: train, source: 'ai', state: 'complete', currentStage: null,
        stages: { inference: 7, control: 3 }, totalMs: 10, historyLength: 3 });
    expect(first?.stages.learning).toBeUndefined();
    expect(first?.stages.learningWait).toBeUndefined();
    jest.advanceTimersByTime(200); await flush();
    expect(run.loop.getModelTimingSnapshot()).toEqual(first);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(200); await flush();
    const second = run.loop.getModelTimingSnapshot();
    expect(second).toMatchObject({ capturedAt: 1200, state: 'complete', totalMs: train ? 38 : 7, historyLength: 3 });
    expect(second?.stages.control).toBe(train ? 3 : 0); // Evaluation keeps the agreeing plan.
    expect(second?.stages.learning).toBe(train ? 11 : undefined);
    expect(second?.stages.learningWait).toBe(train ? 17 : undefined);
    run.input({ error: 'Waiting for a fresh image.' }, 1300);
    jest.advanceTimersByTime(200); await flush();
    expect(run.loop.getModelTimingSnapshot()).toEqual(second);
    await run.loop.stop();
    expect(run.loop.getModelTimingSnapshot()).toEqual(second);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1400 } }, 1400);
    await run.loop.start(run.policy, false); await flush();
    expect(run.loop.getModelTimingSnapshot()).toMatchObject({ capturedAt: 1400, training: false, state: 'complete' });
    expect(run.loop.getModelTimingSnapshot()?.stages.learning).toBeUndefined();
    expect(run.loop.getModelTimingSnapshot()?.stages.learningWait).toBeUndefined();
    expect(run.loop.getModelTimingSnapshot()?.historyLength).toBe(3);
    await run.loop.stop();
});

it('retains separate CPU and wait timings when GPU completion fails', async () => {
    const run = setup();
    run.loop.setProfilingEnabled(true);
    let elapsed = 0;
    jest.spyOn(performance, 'now').mockImplementation(() => elapsed);
    await run.loop.start(run.policy, true); await flush();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    jest.mocked(gpu.finishTraining).mockImplementation(async () => { elapsed += 19; throw new Error('GPU lost'); });
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(200); await flush();
    expect(run.loop.getModelTimingSnapshot()).toMatchObject({ state: 'incomplete', currentStage: null,
        stages: { learning: 0, learningWait: 19 }, totalMs: 19, historyLength: 3 });
    expect(run.loop.getModelTimingSnapshot()?.stages.inference).toBe(0); // Inference preceded the failed learning wait.
    expect(run.loop.state).toMatchObject({ mode: 'idle', status: 'GPU lost' });
});

it('keeps a failed model cycle incomplete and clears its running stage', async () => {
    const run = setup();
    run.loop.setProfilingEnabled(true);
    jest.spyOn(run.policy, 'decideAsync').mockRejectedValue(new Error('GPU lost'));
    await run.loop.start(run.policy, false); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'idle', status: 'GPU lost' });
    expect(run.loop.getModelTimingSnapshot()).toMatchObject({ state: 'incomplete', currentStage: null,
        stages: { inference: expect.any(Number) } });
    expect(run.loop.getModelTimingSnapshot()?.stages.control).toBeUndefined();
});

it.each([true, false])('scores progress once per fresh frame without reference-line rewards (training=%s)', async (train) => {
    const run = setup();
    const config = cloneConfig();
    config.reward.progressWeight = 200;
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1, config);
    const learn = collectedTransitions(run.policy);
    run.input({ observation: run.fixture.observation }, 1000);
    run.loop.start(run.policy, train); await flush();
    let episodeReward = 0;
    for (let index = 0; index < 10; index++) {
        const capturedAt = 1200 + index * 200;
        run.input({ observation: { ...run.fixture.observation, capturedAt,
            normalizedPosition: 0.25 + (capturedAt - 1000) / 100000 } }, capturedAt);
        jest.advanceTimersByTime(200); await flush();
        expect(run.loop.state.reward?.progress).toBeCloseTo(0.05);
        expect(run.loop.state.reward).not.toHaveProperty('line');
        expect(run.loop.state.reward).not.toHaveProperty('approach');
        const scored = run.loop.state.reward!;
        expect(scored.total).toBeCloseTo(scored.timing + 0.05 + scored.steeringChange + scored.throttleChange + scored.brakeChange);
        episodeReward += run.loop.state.reward!.total;
        expect(run.loop.state.episodeReward).toBeCloseTo(episodeReward);
        expect(learn.mock.calls.slice(-1)).toEqual(train ? [[expect.anything(), run.loop.state.reward!.total,
            expect.objectContaining({ features: expect.any(Array), history: expect.any(Array) }), 0.2, expect.any(Array)]] : []);
        const reward = run.loop.state.reward;
        jest.advanceTimersByTime(100); await flush();
        expect(run.loop.state.reward).toBe(reward); // Repeated images do not count reward again.
    }
    expect(learn).toHaveBeenCalledTimes(train ? 10 : 0);
    await run.loop.stop();
});

it.each(['stop', 'handoff', 'invalid', 'gap'] as const)('does not score progress or steering changes across %s', async (boundary) => {
    const run = setup();
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1);
    let steering = 0.4;
    const infer = run.policy.decideAsync.bind(run.policy);
    jest.spyOn(run.policy, 'decideAsync').mockImplementation(async (...args) => {
        const decision = await infer(...args);
        decision.plan.forEach((point) => { point.action.steering = steering; });
        return decision;
    });
    run.input({ observation: run.fixture.observation }, 1000);
    run.loop.start(run.policy, false); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200,
        normalizedPosition: 0.252 } }, 1200);
    jest.advanceTimersByTime(200); await flush();
    expect(run.loop.state.reward?.progress).toBeCloseTo(0.025);
    const episodeReward = run.loop.state.episodeReward;
    if (boundary === 'stop') await run.loop.stop();
    if (boundary === 'handoff') {
        run.loop.setControlSource('manual');
        run.loop.setControlSource('ai');
        await flush();
    }
    if (boundary === 'invalid') {
        run.input({ error: 'Camera disconnected.' }, 1300);
        jest.advanceTimersByTime(100); await flush();
    }
    const restartAt = boundary === 'gap' ? 2800 : 1400;
    steering = -0.4;
    run.input({ observation: { ...run.fixture.observation, capturedAt: restartAt } }, restartAt);
    if (boundary === 'stop') run.loop.start(run.policy, false);
    jest.advanceTimersByTime(200); await flush();
    expect(run.loop.state.episodeReward).toBe(boundary === 'stop' ? 0 : episodeReward);
    run.input({ observation: { ...run.fixture.observation, capturedAt: restartAt + 200,
        normalizedPosition: 0.252 } }, restartAt + 200);
    jest.advanceTimersByTime(200); await flush();
    expect(run.loop.state.reward?.progress).toBeCloseTo(0.025);
    expect(run.loop.state.reward?.steeringChange).toBe(0);
    await run.loop.stop();
});

it.each([true, false])('learns and reports reward without a yaw reversal penalty (training=%s)', async (train) => {
    const run = setup();
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1);
    const learn = collectedTransitions(run.policy);
    run.loop.start(run.policy, train); await flush();
    for (const [capturedAt, yaw] of [[1200, 0.3], [1400, -0.3], [1600, 0.3]]) {
        run.input({ observation: { ...run.fixture.observation, capturedAt, yawRate: yaw } }, capturedAt);
        jest.advanceTimersByTime(200); await flush();
        const reward = run.loop.state.reward!;
        expect(reward).not.toHaveProperty('instability');
        expect(reward.progress).toBe(0);
        expect(reward.timing).toBeCloseTo(-1);
        expect(reward.total).toBeCloseTo(reward.timing + reward.steeringChange + reward.throttleChange + reward.brakeChange);
    }
    const reward = run.loop.state.reward!;
    expect(learn).toHaveBeenCalledTimes(train ? 3 : 0);
    expect(learn.mock.calls[learn.mock.calls.length - 1]?.[1]).toBe(train ? reward.total : undefined);
    await run.loop.stop();
});

it.each([true, false])('passes three history frames to decisions and critic learning (training=%s)', async (train) => {
    const run = setup();
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1);
    const decide = jest.spyOn(run.policy, 'decideAsync');
    const learn = collectedTransitions(run.policy);
    const captures = [...recentHistory(run.fixture.observation), run.fixture.observation];
    const publish = (observation: DrivingObservation) => {
        run.input({ observation, historicalObservations: captures.slice(-3) }, observation.capturedAt);
        captures.push(observation);
    };
    run.loop.start(run.policy, train); await flush();
    const first: PolicyDecision = await decide.mock.results[0].value;
    expect(first.input.history.map(({ capturedAt }) => capturedAt)).toEqual([940, 960, 980]);
    for (let capturedAt = 1200; capturedAt <= 6000; capturedAt += 200) {
        const features = run.fixture.observation.features.slice();
        features[3] = capturedAt / 10000;
        const vision = { ...run.fixture.observation.vision, features: run.fixture.observation.vision.features.slice() };
        vision.features[0] = capturedAt / 10000;
        publish({ ...run.fixture.observation, capturedAt, measuredAt: capturedAt, features, vision });
        jest.advanceTimersByTime(200); await flush();
    }
    const current = decide.mock.calls[decide.mock.calls.length - 1][0];
    expect(current.history.map(({ capturedAt }) => capturedAt)).toEqual([5400, 5600, 5800]);
    expect(current.history.map(({ vision }) => vision.features[0])).toEqual(
        Array.from(new Float32Array([0.54, 0.56, 0.58])));
    current.history.forEach((frame) => expect(frame).not.toHaveProperty('features'));
    expect(current.features[3]).toBe(0.6);
    expect(learn).toHaveBeenCalledTimes(train ? 25 : 0);
    expect(learn.mock.calls[0]?.[0]).toBe(train ? first : undefined);
    expect(learn.mock.calls[learn.mock.calls.length - 1]?.[2]).toEqual(train ? current : undefined);
    publish({ ...run.fixture.observation, capturedAt: 6200, measuredAt: 6200 });
    jest.advanceTimersByTime(200); await flush();
    const next = decide.mock.calls[decide.mock.calls.length - 1][0];
    expect(next.history.map(({ capturedAt }) => capturedAt)).toEqual([5600, 5800, 6000]);
    expect(next.history[0].vision.features[0]).toBeCloseTo(0.56);
    await run.loop.stop();
});

it.each(['stop', 'handoff', 'invalid', 'gap'] as const)('discards history after %s', async (boundary) => {
    const run = setup(true);
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1);
    const decide = jest.spyOn(run.policy, 'decideAsync');
    run.loop.start(run.policy, false); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(200); await flush();
    expect(decide.mock.calls[decide.mock.calls.length - 1][0].history).toHaveLength(3);
    if (boundary === 'stop') await run.loop.stop();
    if (boundary === 'handoff') {
        run.loop.setControlSource('manual');
        run.loop.setControlSource('ai');
        await flush();
    }
    if (boundary === 'invalid') {
        run.input({ error: 'Camera disconnected.' }, 1300);
        jest.advanceTimersByTime(100); await flush();
    }
    const capturedAt = boundary === 'gap' ? 2800 : 1400;
    const observations = Array.from({ length: 4 }, (_, i) => ({ ...run.fixture.observation,
        capturedAt: capturedAt + i * 200, measuredAt: capturedAt + i * 200 }));
    const previousCount = decide.mock.calls.length;
    run.input({ observation: observations[0], historicalObservations: [] }, capturedAt);
    if (boundary === 'stop') run.loop.start(run.policy, false);
    jest.advanceTimersByTime(200); await flush();
    expect(decide).toHaveBeenCalledTimes(previousCount);
    expect(run.loop.state.action).toEqual(NEUTRAL);
    for (let i = 1; i < observations.length; i++) {
        run.input({ observation: observations[i], historicalObservations: observations.slice(0, i) }, observations[i].capturedAt);
        jest.advanceTimersByTime(200); await flush();
        expect(decide).toHaveBeenCalledTimes(previousCount + Number(i === 3));
    }
    expect(decide.mock.calls[previousCount][0].history.map((frame) => frame.capturedAt))
        .toEqual(observations.slice(0, 3).map((frame) => frame.capturedAt));
    await run.loop.stop();
});

it.each(['inference', 'learning'] as const)('applies physical takeover while AI %s is still pending', async (stage) => {
    const run = setup(true);
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1);
    run.manual.mockResolvedValue({ action: NEUTRAL, toggleControl: false });
    let finish!: () => void;
    if (stage === 'inference') {
        await run.policy.initializeGpu();
        const decision = await run.policy.decideAsync(new DrivingMemory().encode(run.fixture.observation), false);
        jest.spyOn(run.policy, 'decideAsync').mockImplementationOnce(() => new Promise((resolve) => { finish = () => resolve(decision); }));
    }
    await run.loop.start(run.policy, true); await flush();
    if (stage === 'learning') {
        jest.spyOn(run.policy, 'learnAsync').mockImplementationOnce(() => new Promise<void>((resolve) => { finish = resolve; }));
        run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
        jest.advanceTimersByTime(50); await flush();
    }
    const action = { throttle: 0, brake: 1, steering: -0.6 };
    run.manual.mockResolvedValue({ action, toggleControl: false });
    jest.advanceTimersByTime(50); await flush();
    expect(run.loop.state).toMatchObject({ source: 'manual', action, plan: null, finishingHandoff: true });
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining(action));
    run.loop.setControlSource('ai');
    expect(run.loop.state.source).toBe('manual');
    const currentAction = { ...action, steering: 0.3 };
    run.manual.mockResolvedValue({ action: currentAction, toggleControl: false });
    jest.advanceTimersByTime(50); await flush();
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining(currentAction));
    const writes = run.controller.apply.mock.calls.length;
    finish(); await flush();
    expect(run.controller.apply).toHaveBeenCalledTimes(writes);
    expect(run.loop.state).toMatchObject({ source: 'manual', action: currentAction, plan: null, finishingHandoff: false });
    await run.loop.stop();
});

it('waits for the first physical takeover command to be acknowledged before submitting buffered training', async () => {
    const run = setup(true);
    run.policy.configuration.learning.sequenceSeconds = 1;
    run.manual.mockResolvedValue({ action: NEUTRAL, toggleControl: false });
    const learn = jest.spyOn(run.policy, 'learnSequenceAsync');
    await run.loop.start(run.policy, true); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    expect(learn).not.toHaveBeenCalled();

    const action = { steering: -0.45, throttle: 0.2, brake: 0.6, shiftUp: false, shiftDown: false };
    let acknowledge!: () => void;
    run.controller.apply.mockResolvedValueOnce(undefined)
        .mockImplementationOnce(() => new Promise<void>((resolve) => { acknowledge = resolve; }));
    const writes = run.controller.apply.mock.calls.length;
    run.manual.mockResolvedValue({ action, toggleControl: false });
    jest.advanceTimersByTime(20); await flush();
    expect(run.controller.apply.mock.calls.slice(writes)).toEqual([[NEUTRAL], [action]]);
    expect(run.loop.state.source).toBe('manual');
    expect(learn).not.toHaveBeenCalled();

    acknowledge(); await flush();
    expect(run.loop.state).toMatchObject({ source: 'manual', action });
    expect(learn).toHaveBeenCalledTimes(1);
    await run.loop.stop();
});

it.each(['takeover', 'Stop', 'Stop during takeover'])('finishes the in-flight, queued and partial exploration batches on %s', async (end) => {
    const run = setup(true);
    run.policy.configuration.learning.sequenceSeconds = 0.4;
    run.manual.mockResolvedValue({ action: NEUTRAL, toggleControl: false });
    const sequences = jest.spyOn(run.policy, 'learnSequenceAsync');
    await run.loop.start(run.policy, true); await flush();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    let finishFirst!: () => void, finishLast!: () => void;
    jest.mocked(gpu.finishTraining)
        .mockImplementationOnce(() => new Promise<void>((resolve) => { finishFirst = resolve; }))
        .mockResolvedValueOnce(undefined)
        .mockImplementationOnce(() => new Promise<void>((resolve) => { finishLast = resolve; }));
    for (const capturedAt of [1200, 1400, 1600]) {
        run.input({ observation: { ...run.fixture.observation, capturedAt } }, capturedAt);
        jest.advanceTimersByTime(100); await flush();
    }
    expect(sequences).toHaveBeenCalledTimes(1);
    const action = { ...NEUTRAL, brake: 1 };
    if (end !== 'Stop') {
        run.manual.mockResolvedValue({ action, toggleControl: false });
        jest.advanceTimersByTime(20); await flush();
        expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining(action));
    }
    const stopped = end === 'takeover' ? undefined : run.loop.finishTraining();
    if (stopped) expect(run.loop.finishTraining()).toBe(stopped);
    await flush();
    expect(run.controller.apply).toHaveBeenLastCalledWith(stopped ? NEUTRAL : expect.objectContaining(action));
    const writes = run.controller.apply.mock.calls.length;
    const publications = run.publish.mock.calls.length;
    run.input({ error: 'Camera disconnected.' }, 1700);
    jest.advanceTimersByTime(100); await flush();
    finishFirst(); await flush();
    expect(sequences.mock.calls.map(([sequence]) => sequence.map(({ startedAt, endedAt }) => [startedAt, endedAt])))
        .toEqual([[[1000, 1200], [1200, 1400]], [[1200, 1400], [1400, 1600]], [[1400, 1600]]]);
    expect(run.loop.state.source).toBe(stopped ? null : 'manual');
    expect(run.controller.apply).toHaveBeenCalledTimes(writes + Number(!stopped));
    finishLast(); await flush();
    await stopped;
    expect(run.loop.state).toMatchObject({ source: stopped ? null : 'manual', steps: run.policy.steps,
        action: stopped ? NEUTRAL : action, mode: stopped ? 'idle' : 'training' });
    jest.advanceTimersByTime(50); await flush();
    if (stopped) {
        expect(run.controller.apply).toHaveBeenCalledTimes(writes);
        expect(run.publish.mock.calls.slice(publications).some(([state]) => state.source === 'manual')).toBe(false);
    } else expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining({ brake: 1 }));
    await run.loop.stop();
});

it.each(['stop', 'disconnect', 'learning failure'] as const)('releases human control while AI learning drains on %s', async (reason) => {
    const run = setup(true);
    run.policy.configuration.learning.sequenceSeconds = 1;
    run.manual.mockResolvedValue({ action: NEUTRAL, toggleControl: false });
    await run.loop.start(run.policy, true); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    let finish!: () => void, fail!: (error: Error) => void;
    jest.mocked(gpu.finishTraining).mockImplementationOnce(() => new Promise<void>((resolve, reject) => {
        finish = resolve; fail = reject;
    }));
    const action = { ...NEUTRAL, brake: 1 };
    run.manual.mockResolvedValue({ action, toggleControl: false });
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'training', source: 'manual', action, finishingHandoff: true });
    const publications = run.publish.mock.calls.length;
    if (reason === 'stop') await run.loop.stop();
    if (reason === 'disconnect') {
        run.manual.mockRejectedValue(new Error('Mapped controller disconnected.'));
        jest.advanceTimersByTime(50); await flush();
    }
    if (reason === 'learning failure') fail(new Error('Learning failed.'));
    else finish();
    await flush();
    expect(run.loop.state).toMatchObject({ mode: 'idle', source: null, action: NEUTRAL });
    expect(run.publish.mock.calls.slice(publications).some(([state]) => state.source === 'manual')).toBe(false);
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
});

it('drives with human input alone and requires an armed AI before returning control', async () => {
    const run = setup(true);
    const manual = { action: { throttle: 0.6, brake: 0, steering: -0.3 }, toggleControl: true };
    run.manual.mockResolvedValue(manual);
    run.input({ error: 'No camera or telemetry.' }, 1000);
    run.loop.startManual(); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'manual', source: 'manual', action: manual.action });
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining(manual.action));
    expect(() => run.loop.setControlSource('ai')).toThrow(/Start training/);
    expect(run.policy.steps).toBe(0);
    run.input({ observation: run.fixture.observation }, 1100);
    run.loop.start(run.policy, true); await flush();
    // Starting training must not steal control, even with the toggle button already held.
    expect(run.loop.state).toMatchObject({ mode: 'training', source: 'manual' });
    run.manual.mockResolvedValue({ ...manual, toggleControl: false });
    jest.advanceTimersByTime(50); await flush();
    run.manual.mockResolvedValue(manual);
    jest.advanceTimersByTime(50); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'training', source: 'ai', action: NEUTRAL });
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(50); await flush();
    expect(run.loop.state.action).not.toEqual(NEUTRAL);
    await run.loop.stop();
});

it('keeps human control through observation loss without processing live inputs for learning', async () => {
    const run = setup(true);
    const decide = jest.spyOn(run.policy, 'decideAsync');
    const learn = jest.spyOn(run.policy, 'trainBatchAsync');
    const manual = { action: { throttle: 0.6, brake: 0, steering: 0.1 }, toggleControl: false };
    run.manual.mockResolvedValue(manual);
    run.loop.startManual(); await flush();
    await run.loop.start(run.policy, true); await flush();
    const before = await run.policy.checkpointAsync();
    const telemetry = { ...run.fixture.observation, measuredAt: 1100, sampleIndex: 2 };
    run.loop.recordTelemetry(telemetry);
    run.input({ error: 'Camera disconnected.', telemetry }, 1100);
    jest.advanceTimersByTime(50); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'training', source: 'manual', action: manual.action });
    expect(run.loop.state.status).toContain('learning off');
    expect(() => run.loop.setControlSource('ai')).toThrow('Camera disconnected');
    run.manual.mockResolvedValue({ ...manual, toggleControl: true, action: { ...manual.action, throttle: 0, brake: 0.8 } });
    jest.advanceTimersByTime(50); await flush();
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining({ throttle: 0, brake: 0.8 }));
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(50); await flush();
    expect(run.loop.state.source).toBe('manual'); // Recovery does not auto-resume AI.
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1400 } }, 1400);
    jest.advanceTimersByTime(50); await flush();
    expect(run.loop.state).toMatchObject({ reward: null, episodeReward: 0, steps: 0 });
    expect(run.loop.getModelTimingSnapshot()).toBeUndefined();
    expect(decide).not.toHaveBeenCalled();
    expect(learn).not.toHaveBeenCalled();
    await run.loop.finishTraining();
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
    expect(learn).not.toHaveBeenCalled();
    expect(await run.policy.checkpointAsync()).toEqual(before);
});

it.each([{ steering: -0.2 }, { throttle: 0.5 }, { brake: 1 }])(
    'accepts takeover from %j on the same tick that AI observations disappear', async (axis) => {
    const run = setup(true);
    run.loop.start(run.policy, true); await flush();
    const manual = { action: { ...NEUTRAL, ...axis }, toggleControl: false };
    run.manual.mockResolvedValue(manual);
    run.input({ error: 'Telemetry disconnected.' }, 1100);
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state).toMatchObject({ source: 'manual', mode: 'training', action: manual.action });
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining(manual.action));
    expect(run.policy.steps).toBe(0);
    await run.loop.stop();
});

it('revokes an AI plan while its first output acknowledgement is still pending', async () => {
    const run = setup(true);
    const manual = { action: { throttle: 0, brake: 1, steering: -0.2 }, toggleControl: false };
    let acknowledge!: () => void;
    run.controller.apply.mockImplementationOnce(() => new Promise<void>((resolve) => { acknowledge = resolve; }));
    run.loop.start(run.policy, true); await flush();
    expect(acknowledge).toBeDefined();
    run.manual.mockResolvedValue(manual);
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state).toMatchObject({ source: 'manual', action: NEUTRAL, plan: null });
    acknowledge(); await flush();
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining(manual.action));
    expect(run.loop.state).toMatchObject({ source: 'manual', action: manual.action, plan: null });
    expect(run.policy.steps).toBe(0);
    await run.loop.stop();
});

it('latches a brief physical input while an active AI plan command awaits acknowledgment', async () => {
    const run = setup(true);
    run.manual.mockResolvedValue({ action: NEUTRAL, toggleControl: false });
    await run.loop.start(run.policy, false); await flush();
    expect(run.loop.state.plan).not.toBeNull();

    let acknowledge!: () => void;
    run.controller.apply.mockImplementationOnce(() => new Promise<void>((resolve) => { acknowledge = resolve; }));
    run.input({ observation: run.fixture.observation }, 1020);
    jest.advanceTimersByTime(20); await flush();
    expect(acknowledge).toBeDefined();
    const writes = run.controller.apply.mock.calls.length;

    const action = { steering: 0, throttle: 0, brake: 0.65, shiftUp: false, shiftDown: false };
    run.manual.mockResolvedValueOnce({ action, toggleControl: false });
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state.source).toBe('manual');
    expect(run.loop.state.plan).toBeNull();
    expect(run.controller.apply).toHaveBeenCalledTimes(writes);
    jest.advanceTimersByTime(20); await flush();

    acknowledge(); await flush();
    expect(run.controller.apply.mock.calls.slice(writes, writes + 2)).toEqual([[NEUTRAL], [action]]);
    expect(run.loop.state.source).toBe('manual');
    await run.loop.stop();
});

it('releases standalone human control when the controller disappears', async () => {
    const run = setup(true);
    run.manual.mockResolvedValue({ action: { throttle: 1, brake: 0, steering: 1 }, toggleControl: false });
    run.loop.startManual(); await flush();
    run.manual.mockRejectedValue(new Error('Mapped controller disconnected.'));
    jest.advanceTimersByTime(50); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'idle', source: null, action: NEUTRAL });
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
});

it.each([true, false])('routes manual control through vJoy between images without learning (training=%s)', async (train) => {
    const run = setup(true);
    run.loop.setProfilingEnabled(true);
    const learn = jest.spyOn(run.policy, 'trainBatchAsync');
    const decide = jest.spyOn(run.policy, 'decideAsync');
    const manual = { action: { throttle: 0.8, brake: 0.1, steering: -0.6 }, toggleControl: false };
    const before = (await run.policy.checkpointAsync());
    await run.loop.start(run.policy, train); await flush();
    const timing = run.loop.getModelTimingSnapshot();
    const tick = async (capturedAt: number, time = capturedAt) => {
        run.input({ observation: { ...run.fixture.observation, capturedAt } }, time);
        jest.advanceTimersByTime(100); await flush();
    };
    run.manual.mockResolvedValue(manual);
    await tick(1000, 1100); // Takeover must work without waiting for the next image.
    expect(run.loop.state).toMatchObject({ source: 'manual', action: manual.action, reward: null });
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining(manual.action));
    expect(learn).not.toHaveBeenCalled();
    await tick(1200); // First frame wholly under manual ownership.
    await tick(1300);
    expect(learn).not.toHaveBeenCalled();
    run.manual.mockResolvedValue({ ...manual, action: { ...manual.action, steering: 0.4 } });
    await tick(1300, 1350);
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining({ steering: 0.4 }));
    expect(decide).toHaveBeenCalledTimes(1);
    expect(run.loop.getModelTimingSnapshot()).toEqual(timing);
    run.loop.setControlSource('ai');
    await tick(1300, 1400);
    expect(learn).not.toHaveBeenCalled();
    expect(run.loop.state).toMatchObject({ source: 'ai', action: NEUTRAL });
    await tick(1500);
    expect(run.loop.state.action).not.toEqual(NEUTRAL);
    expect(decide).toHaveBeenCalledTimes(2);
    const [firstInputAfterReturn] = decide.mock.calls[1];
    expect(firstInputAfterReturn.recurrent?.capturedAt).toBe(1500);
    expect(firstInputAfterReturn.history.map(({ capturedAt }) => capturedAt)).toEqual([1440, 1460, 1480]);
    expect(learn).not.toHaveBeenCalled(); // No mixed-driver transition on return either.
    expect(await run.policy.checkpointAsync()).toEqual(before);
    await run.loop.stop();
});

it('waits for fresh AI inputs after acknowledging neutral on return from human control', async () => {
    const run = setup(true);
    const decide = jest.spyOn(run.policy, 'decideAsync');
    const learn = jest.spyOn(run.policy, 'trainBatchAsync');
    run.manual.mockResolvedValue({ action: { throttle: 0.6, brake: 0, steering: -0.3 }, toggleControl: false });
    run.loop.startManual(); await flush();
    await run.loop.start(run.policy, true); await flush();

    let acknowledge!: () => void;
    run.controller.apply.mockImplementationOnce(() => new Promise<void>((resolve) => { acknowledge = resolve; }));
    run.loop.setControlSource('ai');
    await flush();
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1100 } }, 1100);
    jest.advanceTimersByTime(100); await flush();
    expect(decide).not.toHaveBeenCalled();

    acknowledge(); await flush();
    jest.advanceTimersByTime(100); await flush();
    expect(decide).not.toHaveBeenCalled();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    expect(decide).toHaveBeenCalledTimes(1);
    const [input] = decide.mock.calls[0];
    expect(input.recurrent?.capturedAt).toBe(1200);
    expect(input.history.map(({ capturedAt }) => capturedAt)).toEqual([1140, 1160, 1180]);
    expect(learn).not.toHaveBeenCalled();
    await run.loop.stop();
});

it.each([true, false])('collects delayed AI observations across repeated handoffs (training=%s)', async (train) => {
    const run = setup(true);
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1);
    const learn = collectedTransitions(run.policy);
    const trainBatch = jest.spyOn(run.policy, 'trainBatchAsync');
    const frame = async (capturedAt: number, time = capturedAt) => {
        const paired = { ...run.fixture.live, receivedAt: capturedAt, sampleIndex: capturedAt,
            currentTelemetry: { ...run.fixture.live.currentTelemetry, Physics_speed_kmh: 100 + capturedAt / 1000 } };
        const input = readDrivingObservation({ ...paired, receivedAt: time },
            { ...run.fixture.vision, capturedAt, telemetry: paired }, run.fixture.referenceLap, 50, time, undefined, circuitMapFixture(run.fixture.referenceLap));
        expect(input.error).toBeUndefined();
        run.input(input, time);
        jest.advanceTimersByTime(50); await flush();
        return input.observation!;
    };
    const initial = (await run.policy.checkpointAsync());
    run.loop.start(run.policy, train); await flush();
    let time = 2000;
    for (const source of ['manual', 'ai', 'manual', 'ai'] as const) {
        run.input({ observation: { ...run.fixture.observation, capturedAt: time } }, time);
        run.loop.setControlSource(source);
        if (source === 'manual') run.manual.mockResolvedValue({ action: { throttle: 0.6, brake: 0, steering: 0.1 }, toggleControl: false });
        await flush();
        const steps = run.policy.steps;
        const retainedTransitions = learn.mock.calls.length;
        const completedBatches = trainBatch.mock.calls.length;
        const replaySize = (newTransitions: number) => Math.min(run.policy.configuration.learning.replayBatchSize,
            run.policy.configuration.learning.replayCapacity, retainedTransitions + newTransitions);
        await frame(time + 100);
        expect(run.policy.steps).toBe(steps); // Never learn across the ownership change.
        if (source === 'manual') {
            for (const [capturedAt, acknowledgedAt] of [[time + 300, time + 1200], [time + 1100, time + 2000],
                [time + 1900, time + 2800], [time + 2900, time + 2900]]) await frame(capturedAt, acknowledgedAt);
            expect(run.policy.steps).toBe(steps);
            expect(trainBatch).toHaveBeenCalledTimes(completedBatches);
            expect(run.loop.state).toMatchObject({ mode: train ? 'training' : 'evaluation', source, reward: null });
            time += 5000;
            continue;
        }
        await frame(time + 300, time + 1200);
        expect(run.policy.steps).toBe(steps + (train ? replaySize(1) : 0));
        const beforeDelayed = await run.policy.checkpointAsync();
        // An image predating the latest acknowledgement still describes the
        // outgoing plan. Collection must retain it instead of inventing a gap.
        await frame(time + 1100, time + 2000);
        expect(run.loop.state.reward).not.toBeNull();
        expect(learn.mock.calls.slice(-1)[0]?.[3]).toBe(train ? 0.8 : undefined);
        await frame(time + 1900, time + 2800);
        expect(run.loop.state).toMatchObject({ mode: train ? 'training' : 'evaluation', source,
            reward: expect.any(Object) });
        expect(await run.policy.checkpointAsync()).toEqual(train ? expect.not.objectContaining(beforeDelayed) : beforeDelayed);
        expect(run.controller.apply).toHaveBeenLastCalledWith(run.loop.state.action);
        expect(run.loop.state.action).not.toEqual(NEUTRAL);
        await frame(time + 2900);
        expect(run.policy.steps).toBe(steps + (train ? [1, 2, 4, 7].reduce((sum, count) => sum + replaySize(count), 0) : 0));
        expect(learn.mock.calls.slice(-7).map(([, , , elapsed]) => elapsed)).toEqual(train ? [0.2, 0.8, 0.8, 0.8, 1, 1, 1] : []);
        time += 5000;
    }
    expect((await run.policy.checkpointAsync())).toEqual(train ? expect.not.objectContaining(initial) : initial);
    expect(learn).toHaveBeenCalledTimes(train ? 14 : 0);
    await run.loop.stop();
});

it.each([1500, 1501])('only skips a fresh transition beyond the 1.5-second limit (gap=%s ms)', async (gap) => {
    const run = setup();
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1);
    run.loop.start(run.policy, true); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1000 + gap } }, 1000 + gap);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'training', steps: gap === 1500 ? 1 : 0 });
    await run.loop.stop();
});

it.each((['ai', 'manual'] as const).flatMap((source) =>
    ['session', 'reference', 'telemetry', 'capture', 'range', 'camera', 'context', 'features'].map((fault) => ({ source, fault }))))(
    'preserves $fault validation across a long gap under $source control', async ({ source, fault }) => {
    const run = setup(true);
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1);
    if (source === 'manual') run.manual.mockResolvedValue({ action: { throttle: 0.5, brake: 0, steering: 0 }, toggleControl: false });
    run.loop.start(run.policy, true); await flush();
    if (source === 'manual') run.loop.setControlSource(source);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1100 } }, 1100);
    jest.advanceTimersByTime(50); await flush();
    const before = (await run.policy.checkpointAsync());
    const next = trainingFixture(2800, 50, fault === 'reference' ? undefined : run.fixture.referenceLap);
    if (fault === 'session') {
        next.live.sessionGeneration++;
        next.vision.telemetry!.sessionGeneration++;
    }
    if (fault === 'telemetry') next.live.receivedAt = 2299;
    if (fault === 'capture') next.vision.capturedAt = 1299;
    if (fault === 'range') next.vision.telemetry = { ...next.vision.telemetry!,
        currentTelemetry: { ...next.vision.telemetry!.currentTelemetry, Physics_gas: 2 } };
    if (fault === 'camera') delete next.vision.vision;
    const input = readDrivingObservation(next.live, next.vision, next.referenceLap, 50, 2800, undefined, circuitMapFixture(next.referenceLap));
    if (fault === 'context') input.observation!.context = { ...input.observation!.context, car: 'different' };
    if (fault === 'features') input.observation!.features[0] = NaN;
    run.input(input, 2800);
    jest.advanceTimersByTime(50); await flush();
    expect((await run.policy.checkpointAsync())).toEqual(before);
    const expectedAction = source === 'ai' ? NEUTRAL : expect.objectContaining({ throttle: 0.5, brake: 0, steering: 0 });
    expect(run.loop.state).toMatchObject({ mode: 'training', source, action: expectedAction });
    expect(run.loop.state.status).toContain(source === 'ai' ? 'retrying' : 'learning off');
    expect(run.controller.apply).toHaveBeenLastCalledWith(expectedAction);
    expect(() => run.loop.setControlSource('ai')).toThrow();
    expect(run.loop.state.status).toMatch(/session changed|reference changed|changed during this episode|fresh, running live telemetry|fresh Track Vision|valid ranges|segmentation and (relative )?depth|vision observation|matching model inputs|Invalid policy observation/);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 3000 } }, 3000);
    jest.advanceTimersByTime(50); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'training', source });
    expect(run.loop.state.action).not.toEqual(NEUTRAL);
    expect((await run.policy.checkpointAsync())).toEqual(before);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 3100 } }, 3100);
    jest.advanceTimersByTime(50); await flush();
    expect(run.policy.steps).toBe(before.model.steps + (source === 'ai' ? 2 : 0));
    await run.loop.stop();
});

it('releases vJoy when physical input disappears, including while AI owns the output', async () => {
    const run = setup(true);
    run.loop.start(run.policy, true); await flush();
    run.manual.mockRejectedValue(new Error('Mapped controller disconnected.'));
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'idle', action: NEUTRAL });
    expect(run.loop.state.status).toContain('Mapped controller disconnected');
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
    expect(run.policy.steps).toBe(0);
});

it('cancels a pending physical input read when Stop is pressed', async () => {
    const run = setup(true);
    let resolve!: (input: ManualControls) => void;
    run.manual.mockImplementation(() => new Promise((done) => { resolve = done; }));
    await run.loop.start(run.policy, true);
    await run.loop.stop();
    resolve({ action: { throttle: 1, brake: 0, steering: 1 }, toggleControl: false });
    await flush();
    expect(run.controller.apply).toHaveBeenCalledTimes(1);
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
    expect(run.policy.steps).toBe(0);
});

it('pulses each human paddle pull once until released and pressed again', async () => {
    const run = setup(true);
    const input = { action: { throttle: 0.4, brake: 0, steering: 0, shiftUp: true }, toggleControl: false };
    run.manual.mockResolvedValue(input);
    run.loop.start(run.policy, true); await flush();
    expect(run.loop.state.action.shiftUp).toBe(true);
    run.input({ observation: run.fixture.observation }, 1100);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.action.shiftUp).toBe(false);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1600 } }, 1600);
    jest.advanceTimersByTime(100); await flush();
    expect(run.controller.apply.mock.calls.filter(([action]) => action.shiftUp)).toHaveLength(1);
    run.manual.mockResolvedValue({ ...input, action: { ...input.action, shiftUp: false } });
    jest.advanceTimersByTime(100); await flush();
    run.manual.mockResolvedValue(input);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.action.shiftUp).toBe(true);
    await run.loop.stop();
});

it('releases a due paddle pulse without waiting for the next physical sample', async () => {
    const run = setup(true);
    const input = { action: { ...NEUTRAL, shiftUp: true }, toggleControl: false };
    run.manual.mockResolvedValue(input);
    run.loop.startManual(); await flush();
    expect(run.loop.state.action.shiftUp).toBe(true);
    let resolve!: (input: ManualControls) => void;
    run.manual.mockImplementationOnce(() => new Promise((done) => { resolve = done; }));
    run.input({ observation: run.fixture.observation }, 1200);
    jest.advanceTimersByTime(50); await flush();
    expect(resolve).toBeDefined();
    expect(run.controller.apply).toHaveBeenLastCalledWith({ ...NEUTRAL, shiftUp: false, shiftDown: false });
    await run.loop.stop();
    resolve(input); await flush();
});

it.each((['manual', 'training', 'evaluation'] as const).flatMap((mode) =>
    (['shiftUp', 'shiftDown'] as const).map((key) => ({ mode, key }))))(
    'accepts rapid repeated and alternating human paddles without cooldown in $mode, starting with $key', async ({ mode, key }) => {
    const run = setup(true);
    const pressed = { throttle: 0.4, brake: 0, steering: 0.002, shiftUp: false, shiftDown: false, [key]: true };
    const released = { ...pressed, shiftUp: false, shiftDown: false };
    run.manual.mockResolvedValue({ action: released, toggleControl: false });
    run.loop.startManual(); await flush();
    if (mode !== 'manual') { await run.loop.start(run.policy, mode === 'training'); await flush(); }
    const interval = mode === 'manual' ? 50 : 20;
    let at = 1000;
    const poll = async (action: typeof pressed) => {
        at += interval;
        run.input({ observation: run.fixture.observation }, at);
        run.manual.mockResolvedValue({ action, toggleControl: false });
        jest.advanceTimersByTime(interval); await flush();
    };
    await poll(pressed);
    expect(run.controller.apply).toHaveBeenLastCalledWith(pressed);
    await poll(released);
    await poll(pressed);
    expect(run.controller.apply.mock.calls.slice(-2)).toEqual([[released], [pressed]]);
    const opposite = { ...released, [key === 'shiftUp' ? 'shiftDown' : 'shiftUp']: true };
    await poll(opposite);
    expect(run.controller.apply.mock.calls.slice(-2)).toEqual([[released], [opposite]]);
    for (let elapsed = 0; elapsed < 200; elapsed += interval) await poll(opposite);
    expect(run.controller.apply).toHaveBeenLastCalledWith(released);
    const edges = run.controller.apply.mock.calls.filter(([action], index, calls) =>
        (action.shiftUp && !calls[index - 1]?.[0].shiftUp) || (action.shiftDown && !calls[index - 1]?.[0].shiftDown));
    expect(edges.map(([action]) => action)).toEqual([pressed, pressed, opposite]);
    expect(run.controller.apply.mock.calls.every(([action]) => !(action.shiftUp && action.shiftDown))).toBe(true);
    await run.loop.stop();
});

it('accepts a human paddle immediately after taking over during an AI shift pulse', async () => {
    const run = setup(true);
    run.fixture.observation.gear = 0;
    const decision = await plannedDecision(run);
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    run.manual.mockResolvedValue({ action: NEUTRAL, toggleControl: false });
    await run.loop.start(run.policy, true); await flush();
    expect(run.loop.state.action.shiftUp).toBe(true);
    const action = { ...NEUTRAL, brake: 0.5, shiftUp: false, shiftDown: true };
    run.input({ observation: run.fixture.observation }, 1020);
    run.manual.mockResolvedValue({ action, toggleControl: false });
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state).toMatchObject({ source: 'manual', action });
    expect(run.controller.apply).toHaveBeenLastCalledWith(action);
    await run.loop.stop();
});

it('does not learn from a failed manual write or a handover across a session boundary', async () => {
    const run = setup(true);
    const learn = jest.spyOn(run.policy, 'trainBatchAsync');
    run.manual.mockResolvedValue({ action: { throttle: 1, brake: 0, steering: 1 }, toggleControl: false });
    run.loop.start(run.policy, true); await flush();
    run.controller.apply.mockRejectedValueOnce(new Error('Write failed.'));
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1100 } }, 1100);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.mode).toBe('idle');
    expect(learn).not.toHaveBeenCalled();
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
    run.loop.start(run.policy, true); await flush();
    run.manual.mockResolvedValue({ action: { throttle: 1, brake: 0, steering: 1 }, toggleControl: false });
    run.loop.setControlSource('ai'); await flush();
    run.input({ observation: { ...run.fixture.observation, session: 'new-session', capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'training', source: 'ai', action: NEUTRAL });
    expect(run.loop.state.status).toContain('Live session changed');
    expect(learn).not.toHaveBeenCalled();
    await run.loop.stop();
});

it('waits for the effect of an acknowledged action and learns only once per new captured image', async () => {
    const run = setup();
    const learn = collectedTransitions(run.policy);
    run.loop.start(run.policy, true);
    await flush();
    jest.advanceTimersByTime(100); await flush();
    expect(run.policy.steps).toBe(0);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200, normalizedPosition: 0.252 } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    expect(run.policy.steps).toBe(1);
    const reward = run.loop.state.reward!;
    expect(reward.timing).toBeCloseTo(-0.084);
    expect(reward.progress).toBeGreaterThan(0);
    expect(reward.total).toBeCloseTo(-0.059 + reward.steeringChange + reward.throttleChange + reward.brakeChange);
    const next = { ...run.fixture.observation, capturedAt: 1200, measuredAt: 1200 };
    expect(learn).toHaveBeenLastCalledWith(expect.anything(), reward.total,
        new DrivingMemory().encode(next, recentHistory(next)), 0.2, expect.any(Array));
    expect(run.loop.state.episodeReward).toBe(reward.total);
    jest.advanceTimersByTime(100); await flush();
    expect(run.policy.steps).toBe(1);
    await run.loop.stop();
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
    expect(run.loop.state.mode).toBe('idle');
});

it.each([true, false].flatMap((train) => [0.248, 0.25].map((normalizedPosition) => ({ train, normalizedPosition }))))(
    'includes backward or low-speed progress penalties in learning and episode totals (training=$train, position=$normalizedPosition)',
    async ({ train, normalizedPosition }) => {
    const run = setup();
    const learn = collectedTransitions(run.policy);
    run.loop.start(run.policy, train); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200, normalizedPosition,
        speed: normalizedPosition === 0.25 ? 0.5 : run.fixture.observation.speed } }, 1200);
    jest.advanceTimersByTime(200); await flush();
    const reward = run.loop.state.reward!;
    expect(reward.progress).toBeLessThan(0);
    expect(reward.timing).toBeCloseTo(normalizedPosition === 0.25 ? -1 : -1.004, 6);
    expect(reward.total).toBeCloseTo(reward.progress + reward.timing + reward.steeringChange + reward.throttleChange + reward.brakeChange);
    expect(run.loop.state.episodeReward).toBe(reward.total);
    expect(learn.mock.calls.slice(-1)).toEqual(train ? [[expect.anything(), reward.total,
        expect.objectContaining({ features: expect.any(Array), history: expect.any(Array) }), 0.2, expect.any(Array)]] : []);
    await run.loop.stop();
});

it.each([true, false].flatMap((train) => [40, 160].map((speed) => ({ train, speed }))))(
    'accumulates the speed gap across scored observations (training=$train, speed=$speed)', async ({ train, speed }) => {
    const run = setup();
    const observation = { ...run.fixture.observation, speed };
    run.input({ observation }, 1000);
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1);
    const learn = collectedTransitions(run.policy);
    run.loop.start(run.policy, train); await flush();
    let episodeReward = 0;
    const throttles = [0.3, 0.5, 0.5, 0.3, 0.3, 0.3];
    const corrections = [1, 2, 1, 0, 0, 1];
    const direction = speed < 100 ? 1 : -1;
    let previousGap = Math.abs(speed - 100);
    for (let index = 0; index < throttles.length; index++) {
        const capturedAt = 1200 + index * 200;
        run.input({ observation: { ...observation, capturedAt, normalizedPosition: 0.252 + index * 0.002,
            speed: speed + direction * corrections[index], controls: { ...observation.controls, throttle: throttles[index] } } }, capturedAt);
        jest.advanceTimersByTime(200); await flush();
        const reward = run.loop.state.reward!;
        const gap = Math.abs(speed + direction * corrections[index] - (99.2 - index * 0.8));
        expect(reward.timing).toBeCloseTo(-(previousGap + gap) / 200);
        previousGap = gap;
        expect(reward.progress).toBeGreaterThan(0);
        episodeReward += reward.total;
        expect(run.loop.state.episodeReward).toBeCloseTo(episodeReward);
        expect(learn.mock.calls.slice(-1)).toEqual(train ? [[expect.anything(), reward.total,
            expect.objectContaining({ features: expect.any(Array), history: expect.any(Array) }), 0.2, expect.any(Array)]] : []);
    }
    expect(learn).toHaveBeenCalledTimes(train ? throttles.length : 0);
    await run.loop.stop();
});

it.each([true, false])('retries invalid inputs and resumes only from fresh data without losing progress (training=%s)', async (train) => {
    const run = setup();
    run.loop.start(run.policy, train); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    const before = (await run.policy.checkpointAsync());
    const episodeReward = run.loop.state.episodeReward;
    for (const time of [1300, 1400, 5000]) {
        run.input({ error: 'Telemetry disconnected.' }, time);
        jest.advanceTimersByTime(100); await flush();
        expect(run.loop.state).toMatchObject({ mode: train ? 'training' : 'evaluation', source: 'ai',
            action: NEUTRAL, reward: null, episodeReward, steps: before.model.steps });
        expect(run.loop.state.status).toContain('waiting for valid inputs; retrying: Telemetry disconnected.');
        expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
        expect((await run.policy.checkpointAsync())).toEqual(before);
    }
    // Neither an old image nor telemetry measured before neutralization can resume AI.
    run.input({ observation: { ...run.fixture.observation, capturedAt: 4900 } }, 5100);
    jest.advanceTimersByTime(100); await flush();
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 5200 } }, 5200, 4900);
    jest.advanceTimersByTime(100); await flush();
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
    expect(run.loop.state.status).toContain('retrying');
    expect((await run.policy.checkpointAsync())).toEqual(before);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 5300 } }, 5300);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.action).not.toEqual(NEUTRAL);
    expect(run.loop.state.status).not.toContain('retrying');
    expect(run.loop.state.episodeReward).toBe(episodeReward);
    expect((await run.policy.checkpointAsync())).toEqual(before); // No learning across the interrupted transition.
    run.input({ observation: { ...run.fixture.observation, capturedAt: 5400 } }, 5400);
    jest.advanceTimersByTime(100); await flush();
    expect(run.policy.steps).toBe(before.model.steps + (train ? 2 : 0));
    expect((await run.policy.checkpointAsync())).toEqual(train ? expect.not.objectContaining(before) : before);
    await run.loop.stop();
});

it.each((['ai', 'manual'] as const).flatMap((source) => [true, false].map((train) => ({ source, train }))))(
    'handles a lap-position jump under $source control (training=$train)', async ({ source, train }) => {
    const run = setup(true);
    const manual = { action: { throttle: 0.3, brake: 0, steering: 0.1 }, toggleControl: false };
    if (source === 'manual') {
        run.manual.mockResolvedValue(manual);
        run.loop.startManual(); await flush();
    }
    run.loop.start(run.policy, train); await flush();
    const before = (await run.policy.checkpointAsync());
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1050, normalizedPosition: 0.5 } }, 1050);
    jest.advanceTimersByTime(50); await flush();
    expect(run.loop.state).toMatchObject({ mode: train ? 'training' : 'evaluation', source,
        action: source === 'ai' ? NEUTRAL : manual.action, reward: null });
    expect(run.loop.state.status).toContain(source === 'ai' ? 'Lap position jumped' : 'learning off');
    expect((await run.policy.checkpointAsync())).toEqual(before);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1150 } }, 1150);
    jest.advanceTimersByTime(50); await flush();
    expect(run.loop.state.status).not.toContain('Lap position jumped');
    expect(run.loop.state.action).not.toEqual(NEUTRAL);
    expect((await run.policy.checkpointAsync())).toEqual(before);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1250 } }, 1250);
    jest.advanceTimersByTime(50); await flush();
    expect(run.policy.steps).toBe(train && source === 'ai' ? 1 : 0);
    expect((await run.policy.checkpointAsync())).toEqual(train && source === 'ai' ? expect.not.objectContaining(before) : before);
    await run.loop.stop();
});

it('does not learn during evaluation, and waits on session changes', async () => {
    const run = setup();
    const before = (await run.policy.checkpointAsync());
    run.loop.start(run.policy, false); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    expect((await run.policy.checkpointAsync())).toEqual(before);
    run.input({ observation: { ...run.fixture.observation, session: 'different', capturedAt: 1400 } }, 1400);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.mode).toBe('evaluation');
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
    expect((await run.policy.checkpointAsync())).toEqual(before);
    await run.loop.stop();
});

it.each(['stop', 'manual'] as const)('honors %s while a retry neutralization is awaiting acknowledgement', async (next) => {
    const run = setup(true);
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1);
    run.loop.start(run.policy, true); await flush();
    let acknowledge!: () => void;
    run.controller.apply.mockImplementationOnce(() => new Promise<void>((resolve) => { acknowledge = resolve; }));
    run.input({ error: 'Invalid camera pixels.' }, 1100);
    jest.advanceTimersByTime(50); await flush();
    const stopped = next === 'stop' ? run.loop.stop() : undefined;
    if (next === 'manual') run.loop.setControlSource('manual');
    acknowledge(); await flush();
    await stopped;
    const manual = { action: { throttle: 0.2, brake: 0.5, steering: 0.1 }, toggleControl: false };
    run.manual.mockResolvedValue(manual);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    const count = run.controller.apply.mock.calls.length;
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state).toMatchObject(next === 'stop'
        ? { mode: 'idle', source: null, action: NEUTRAL }
        : { mode: 'training', source: 'manual', action: manual.action });
    expect(run.controller.apply.mock.calls.slice(count)).toEqual(next === 'stop'
        ? [] : expect.arrayContaining([[expect.objectContaining(manual.action)]]));
    expect(run.controller.apply).toHaveBeenLastCalledWith(next === 'stop' ? NEUTRAL : expect.objectContaining(manual.action));
    expect(run.policy.steps).toBe(0);
    await run.loop.stop();
});

it('does not resume after Stop races with an in-flight controller acknowledgement', async () => {
    const run = setup();
    let acknowledge!: () => void;
    run.controller.apply.mockImplementationOnce(() => new Promise<void>((resolve) => { acknowledge = resolve; }));
    run.loop.start(run.policy, true);
    await flush();
    const stopped = run.loop.stop();
    acknowledge(); await flush();
    await stopped;
    expect(run.loop.state.mode).toBe('idle');
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
    expect(run.policy.steps).toBe(0);
});

it.each([true, false])('starts and continues without position-model output (training=%s)', async (train) => {
    const run = setup();
    const { referenceLap } = run.fixture;
    const observationAt = (capturedAt: number) => {
        const { live, vision } = trainingFixture(capturedAt, 50, referenceLap);
        live.currentTelemetry.Graphics_normalized_car_position = 0.25 + (capturedAt - 1000) / 100000;
        delete vision.position;
        return readDrivingObservation(live, vision, referenceLap, 50, capturedAt, undefined, circuitMapFixture(referenceLap));
    };
    const learn = collectedTransitions(run.policy);
    run.input(observationAt(1000), 1000);
    await run.loop.start(run.policy, train); await flush();
    // Holding 108 km/h leaves average gaps of 8.4 and 9.2 km/h over the intervals.
    for (const [capturedAt, timing] of [[1200, -0.084], [1400, -0.092]]) {
        run.input(observationAt(capturedAt), capturedAt);
        jest.advanceTimersByTime(100); await flush();
        expect(run.loop.state.mode).toBe(train ? 'training' : 'evaluation');
        expect(run.loop.state.reward?.progress).toBeCloseTo(0.025);
        expect(run.loop.state.reward?.timing).toBeCloseTo(timing, 8);
        expect(run.controller.apply).toHaveBeenLastCalledWith(run.loop.state.action);
        expect(run.loop.state.action).not.toEqual(NEUTRAL);
    }
    expect(learn).toHaveBeenCalledTimes(train ? 2 : 0);
    expect(run.policy.steps).toBe(train ? 3 : 0); // The second batch replays both transitions.
    await run.loop.stop();
});

it('stops cleanly on hardware failure', async () => {
    const run = setup();
    run.controller.apply.mockRejectedValue(new Error('Driver disconnected.'));
    run.loop.start(run.policy, true); await flush();
    expect(run.loop.state.mode).toBe('idle');
    expect(run.loop.state.status).toContain('Driver disconnected');
});

it.each([[-1, 1, 'shiftUp'], [1, -1, 'shiftDown']] as const)(
    'changes direction %s → %s one confirmed step at a time with no fresh image', async (initial, target, key) => {
    const run = setup(), observation = { ...run.fixture.observation, gear: initial };
    const decision = await plannedDecision(run);
    decision.plan.forEach(({ action }) => { action.gear = target; });
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    run.input({ observation }, 1000);
    await run.loop.start(run.policy, false); await flush();
    const buttons = () => run.loop.state.action;
    expect(buttons()[key]).toBe(true);

    const tick = async (time: number, gear?: number, gearAvailable = true) => {
        run.input({ observation,
            ...(gear !== undefined && { telemetry: { ...observation, gear, gearAvailable, measuredAt: time } }) }, time);
        jest.advanceTimersByTime(20); await flush();
    };

    // An unchanged camera pair is not confirmation, even once the pulse ends.
    await tick(1100);
    expect(buttons()).toMatchObject({ shiftUp: false, shiftDown: false });
    await tick(1300);
    expect(buttons()).toMatchObject({ shiftUp: false, shiftDown: false });
    await tick(1320, initial, false);
    expect(buttons()).toMatchObject({ shiftUp: false, shiftDown: false });

    const intermediate = initial + Math.sign(target - initial);
    await tick(1340, intermediate);
    expect(buttons()[key]).toBe(true);
    await tick(1440, target);
    await tick(1460, target);
    await tick(1720, target);
    expect(buttons()).toMatchObject({ shiftUp: false, shiftDown: false });
    expect(decide).toHaveBeenCalledTimes(1);
    const writes = run.controller.apply.mock.calls;
    expect(writes.filter(([action], i) => action[key] && !writes[i - 1]?.[0][key])).toHaveLength(2);
    expect(writes.every(([action]) => !(action.shiftUp && action.shiftDown))).toBe(true);
    await run.loop.stop();
});

it('keeps the forward direction through automatic shifts and a transient neutral reading', async () => {
    const run = setup();
    const observation = { ...run.fixture.observation, gear: 4 };
    const decision = await plannedDecision(run);
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    run.input({ observation }, 1000);
    await run.loop.start(run.policy, false); await flush();
    expect(run.loop.state.action).toMatchObject({ shiftUp: false, shiftDown: false });

    for (const [measuredAt, gear] of [[1100, 0], [1120, 0], [1200, 5], [1220, 3]]) {
        run.input({ observation, telemetry: { ...observation, measuredAt, gear } }, measuredAt);
        jest.advanceTimersByTime(20); await flush();
        expect(run.loop.state.action).toMatchObject({ shiftUp: false, shiftDown: false });
    }
    expect(run.loop.state.plan?.[0].action.gear).toBe(1);
    await run.loop.stop();
});

it('lets the automatic gearbox reach first before requesting reverse', async () => {
    const run = setup();
    const observation = { ...run.fixture.observation, gear: 4 };
    const decision = await plannedDecision(run);
    decision.plan.forEach(({ action }) => { action.gear = -1; });
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    run.input({ observation }, 1000);
    await run.loop.start(run.policy, false); await flush();
    expect(run.loop.state.action).toMatchObject({ shiftUp: false, shiftDown: false });
    for (const [measuredAt, gear, shiftDown] of [[1100, 0, false], [1120, 2, false], [1200, 1, true],
        [1300, 0, false], [1320, 0, true], [1420, -1, false]] as const) {
        run.input({ observation, telemetry: { ...observation, measuredAt, gear } }, measuredAt);
        jest.advanceTimersByTime(20); await flush();
        expect(run.loop.state.action).toMatchObject({ shiftUp: false, shiftDown });
    }
    await run.loop.stop();
});

it('retries a missed shift only after a delay and with a fresh gear reading', async () => {
    const run = setup();
    run.fixture.observation.gear = 0;
    const decision = await plannedDecision(run);
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    const { observation } = run.fixture;
    const tick = async (at: number, measuredAt: number, gear: number) => {
        run.input({ observation, telemetry: { ...observation, measuredAt, gear } }, at);
        jest.advanceTimersByTime(20); await flush();
    };
    await run.loop.start(run.policy, false); await flush();
    expect(run.loop.state.action.shiftUp).toBe(true);
    await tick(1100, 1000, 0);
    await tick(1200, 1200, 0);
    expect(run.loop.state.action.shiftUp).toBe(false);
    await tick(1250, 1250, 0);
    expect(run.loop.state.action.shiftUp).toBe(true);
    await tick(1350, 1350, 1);
    await tick(1370, 1370, 1);
    expect(run.loop.state.action.shiftUp).toBe(false);
    await run.loop.stop();
});

it('stops if releasing a learned paddle fails, without learning from unacknowledged output', async () => {
    const run = setup();
    run.fixture.observation.gear = 0;
    const decision = await plannedDecision(run);
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    run.loop.start(run.policy, true); await flush();
    expect(run.loop.state.action.shiftUp).toBe(true);
    run.controller.apply.mockRejectedValueOnce(new Error('Shift release failed.'));
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1100 } }, 1100);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'idle', status: 'Shift release failed.', action: NEUTRAL });
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
    expect(run.policy.steps).toBe(0);
});

it('does not send another action when Stop races with a paddle release', async () => {
    const run = setup();
    run.fixture.observation.gear = 0;
    run.loop.start(run.policy, true); await flush();
    expect(run.loop.state.action.shiftUp).toBe(true);
    let acknowledge!: () => void;
    run.controller.apply.mockImplementationOnce(() => new Promise<void>((resolve) => { acknowledge = resolve; }));
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1100 } }, 1100);
    jest.advanceTimersByTime(100);
    await flush();
    const stopped = run.loop.stop();
    acknowledge(); await flush();
    await stopped;
    expect(run.loop.state).toMatchObject({ mode: 'idle', action: NEUTRAL });
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
    expect(run.policy.steps).toBe(0);
});

it.each([true, false])('attributes reward to the action’s aggression while the next policy input follows the live slider (training=%s)', async (train) => {
    const run = setup();
    const observation = { ...run.fixture.observation, speed: 100 };
    const withAggression = (aggression: number, capturedAt: number, position: number) => {
        const speedTargets = referenceSpeedTargets(observation.reference, position, aggression);
        return { ...observation, aggression, capturedAt, normalizedPosition: position, speedTargets,
            features: [...observation.features.slice(0, -3), normalizedAggression(aggression), speedTargets.reference / 360, speedTargets.target / 360] };
    };
    run.policy = new DrivingPolicy(observation.context, observation.features.length, () => 0.1);
    const before = (await run.policy.checkpointAsync());
    const learn = collectedTransitions(run.policy);
    const decide = jest.spyOn(run.policy, 'decideAsync');
    run.input({ observation: withAggression(0, 1000, 0.25) }, 1000);
    let acknowledge!: () => void;
    run.controller.apply.mockImplementationOnce(() => new Promise<void>((resolve) => { acknowledge = resolve; }));
    run.loop.start(run.policy, train);
    await flush();
    const sent = run.controller.apply.mock.calls[0][0];
    expect(sent).toMatchObject(drivingControllerAction((await decide.mock.results[0].value).plan[0].action));
    expect(sent.brake).not.toBe(1); // Targets never replace policy commands.
    run.input({ observation: withAggression(100, 1000, 0.25) }, 1100);
    acknowledge(); await flush();
    jest.advanceTimersByTime(100); await flush();
    expect(learn).not.toHaveBeenCalled();
    const next = withAggression(100, 1200, 0.252);
    run.input({ observation: { ...next, speed: 99.2, controls: { ...NEUTRAL, throttle: 0, brake: 1 } } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.reward!.speedComparison).toMatchObject({ aggression: 0 });
    expect(run.loop.state.reward!.speedComparison?.target).toBeCloseTo(99.2);
    expect(run.loop.state.reward!.speedComparison?.targetAcceleration).toBeCloseTo(-0.8 / 0.72);
    expect(run.loop.state.reward!.timing).toBeCloseTo(0);
    const latest = { ...next, measuredAt: next.capturedAt };
    expect(decide).toHaveBeenLastCalledWith(new DrivingMemory().encode(latest, recentHistory(latest)), train,
        expect.anything(), { throttleLimited: false, currentGear: observation.gear });
    expect(learn).toHaveBeenCalledTimes(train ? 1 : 0);
    expect(learn.mock.calls[0]?.[0].input.features.slice(-3)[0]).toBe(train ? -1 : undefined);
    expect((await run.policy.checkpointAsync())).toEqual(train ? expect.not.objectContaining(before) : before);
    const last = withAggression(100, 1400, 0.254);
    run.input({ observation: last }, 1400);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.reward!.speedComparison?.aggression).toBe(100);
    expect(run.loop.state.reward!.speedComparison?.target).toBeCloseTo(147.6);
    expect(run.loop.state.reward!.timing).toBeCloseTo(-0.486);
    expect(run.policy.steps).toBe(train ? 3 : 0);
    expect((await run.policy.checkpointAsync())).toEqual(train ? expect.not.objectContaining(before) : before);
    await run.loop.stop();
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
});

it('continues AI inference across a missing lap position and the following valid sample', async () => {
    const run = setup();
    const decide = jest.spyOn(run.policy, 'decideAsync');
    await run.loop.start(run.policy, false); await flush();
    const { observation } = run.fixture;
    run.input({ observation: { ...observation, capturedAt: 1200, normalizedPosition: null, speedTargets: null } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state).toMatchObject({ source: 'ai', reward: { speedComparison: null } });
    run.input({ observation: { ...observation, capturedAt: 1400, normalizedPosition: 0.75 } }, 1400);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state).toMatchObject({ source: 'ai', reward: { speedComparison: null } });
    expect(decide).toHaveBeenCalledTimes(3);
    await run.loop.stop();
});

it('waits for both the image and measured pedals to follow acknowledgement', async () => {
    const run = setup();
    run.loop.start(run.policy, true); await flush();
    const freshImage = { ...run.fixture.observation, capturedAt: 1200, normalizedPosition: 0.252 };
    run.input({ observation: freshImage }, 1200, 1000);
    jest.advanceTimersByTime(100); await flush();
    expect(run.policy.steps).toBe(0);
    run.input({ observation: freshImage }, 1300, 1200);
    jest.advanceTimersByTime(100); await flush();
    expect(run.policy.steps).toBe(1);
    jest.advanceTimersByTime(100); await flush();
    expect(run.policy.steps).toBe(1);
    await run.loop.stop();
});

it.each([true, false])('waits with neutral controls on a reference change before reusing an image (training=%s)', async (train) => {
    const run = setup();
    run.loop.start(run.policy, train); await flush();
    run.input({ observation: { ...run.fixture.observation, reference: trainingFixture().observation.reference } }, 1000);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state).toMatchObject({ mode: train ? 'training' : 'evaluation', action: NEUTRAL });
    expect(run.loop.state.status).toMatch(/reference changed/);
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
    expect(run.policy.steps).toBe(0);
    await run.loop.stop();
});

it('blocks starting but waits during an active episode when reference data is unavailable', async () => {
    const run = setup();
    run.input({ error: 'Live Map needs a reference lap with usable raw XYZ coordinates, normalized positions, throttle and brake.' }, 1000);
    await expect(run.loop.start(run.policy, true)).rejects.toThrow(/reference lap/);
    expect(run.controller.apply).not.toHaveBeenCalled();
    run.input({ observation: run.fixture.observation }, 1000);
    run.loop.start(run.policy, true); await flush();
    run.input({ error: 'Live Map has no reference lap selected.' }, 1200);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.mode).toBe('training');
    expect(run.loop.state.status).toContain('retrying');
    expect(run.policy.steps).toBe(0);
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
    await run.loop.stop();
});
