import { mockDrivingGpu } from './driving-gpu-test-model';
import { DrivingGpuModel } from './driving-gpu-model';
import { DrivingTrainingLoop } from './driving-training-loop';
import { DrivingPolicy, PolicyDecision } from './driving-policy';
import { drivingControllerAction, type DrivingObservation, NEUTRAL, ObservationResult, readDrivingObservation } from './driving-observation';
import { circuitMapFixture, trainingFixture } from './training-fixtures';
import { ManualControls } from './driving-control';
import { DrivingControlOutput } from './driving-control-output';
import { DrivingMemory } from './driving-memory';
import { cloneConfig, DRIVING_GEAR_COUNT, drivingGearIndex } from './driving-model-config';
import { DrivingImpactMonitor } from './driving-impact-monitor';

jest.mock('./driving-model-defaults.json', () => {
    const config = jest.requireActual('./driving-model-defaults.json');
    return { ...config,
        network: { ...config.network, hiddenUnits: 3, cameraProjectionUnits: 8 } };
});

const flush = async () => { for (let i = 0; i < 40; i++) await Promise.resolve(); };
beforeEach(() => {
    jest.useFakeTimers();
    mockDrivingGpu();
    jest.spyOn(DrivingPolicy.prototype, 'initializeGpu');
});
afterEach(() => { jest.restoreAllMocks(); jest.useRealTimers(); });

it.each(['standard', 'dynamics-only'])('rejects obsolete live training requests before taking control (%s)', async (mode) => {
    const run = setup();
    // Simulate a caller using the former JavaScript API.
    // @ts-expect-error Live training is no longer part of the supported API.
    await expect(run.loop.start(run.policy, true, mode)).rejects.toThrow(/only for recorded sessions/);
    expect(run.policy.initializeGpu).not.toHaveBeenCalled();
    expect(run.controller.apply).not.toHaveBeenCalled();
    expect(run.loop.state.mode).toBe('idle');
});

it.each(['stop', 'invalid', 'handoff', 'gap'] as const)('keeps live weights frozen across %s and full rollout windows', async (boundary) => {
    const run = setup();
    const { policy, loop, fixture } = run;
    policy.configuration.learning.sequenceSeconds = 3;
    const infer = jest.spyOn(policy, 'decideAsync');
    const train = jest.spyOn(policy, 'trainBatchAsync');
    const dynamics = jest.spyOn(policy, 'observeDynamicsSequence');
    await loop.start(policy); await flush();
    const before = await policy.checkpointAsync();
    const frame = async (at: number) => {
        run.input({ observation: { ...fixture.observation, capturedAt: at, offTrack: at === 3000 } }, at);
        jest.advanceTimersByTime(100); await flush();
    };
    await frame(2000);
    await frame(3000);
    expect(loop.state.reward?.offTrack).toBeLessThan(0);
    if (boundary === 'stop') {
        await loop.stop();
        await loop.start(policy); await flush();
    } else if (boundary === 'invalid') {
        run.input({ error: 'Camera disconnected.' }, 3500);
        jest.advanceTimersByTime(100); await flush();
    } else if (boundary === 'handoff') {
        loop.setControlSource('manual');
        loop.setControlSource('ai'); await flush();
    }
    for (let at = boundary === 'gap' ? 5000 : 4000; at <= 10000; at += 1000) await frame(at);
    expect(loop.state).toMatchObject({ mode: 'evaluation', source: 'ai', steps: before.model.steps });
    expect(infer.mock.calls.length).toBeGreaterThan(5);
    expect(infer.mock.calls.every(([, explore]) => !explore)).toBe(true);
    expect((await Promise.all(infer.mock.results.map(({ value }) => value))).every(({ gpu }) => gpu.released)).toBe(true);
    await loop.stop();
    expect(train).not.toHaveBeenCalled();
    expect(dynamics).not.toHaveBeenCalled();
    expect(await policy.checkpointAsync()).toEqual(before);
});

it('scores off-track penalties and on-track rewards once per fresh observation', async () => {
    const run = setup();
    await run.loop.start(run.policy); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200, normalizedPosition: 0.252, offTrack: true } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    const reward = run.loop.state.reward!;
    expect(reward.offTrack).toBe(-1);
    expect(reward.onTrack).toBe(0);
    expect(reward.steeringPedal).toBe(0);
    expect(reward.total).toBeCloseTo(0.025 - 1, 6);
    expect(run.loop.state.episodeReward).toBe(reward.total);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.episodeReward).toBe(reward.total);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1400, normalizedPosition: 0.254, offTrack: false } }, 1400);
    jest.advanceTimersByTime(100); await flush();
    const onTrackReward = run.loop.state.reward!;
    expect(onTrackReward.offTrack).toBe(0);
    expect(onTrackReward.onTrack).toBeCloseTo(0.2);
    expect(onTrackReward.total).toBeCloseTo(0.025 + 0.2, 6);
    expect(run.loop.state.episodeReward).toBeCloseTo(reward.total + onTrackReward.total);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.episodeReward).toBeCloseTo(reward.total + onTrackReward.total);
    await run.loop.stop();
});

it.each([[-1, 1, 0], [0, -1, 0], [1, -1, 0], [2, 1, 0], [2, -1, -1], [4, -1, -1]])(
    'scores time in gear %i while direction %i is requested', async (gear, requested, rate) => {
    const run = setup();
    const observation = { ...run.fixture.observation, gear };
    run.input({ observation }, 1000);
    const decision = await plannedDecision(run);
    decision.plan.forEach(({ action }) => { action.gear = requested; });
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValue(decision);
    const dynamics = jest.spyOn(run.policy, 'observeDynamicsSequence');
    await run.loop.start(run.policy); await flush();

    for (const [capturedAt, measuredAt, seconds] of [[1150, 1100, 0.1], [1450, 1350, 0.25]]) {
        run.input({ observation: { ...observation, capturedAt } }, capturedAt, measuredAt);
        jest.advanceTimersByTime(20); await flush();
        const reward = run.loop.state.reward!;
        expect(reward.highGearReverse).toBeCloseTo(rate * seconds);
        expect(reward.total).toBeCloseTo(reward.progress + rate * seconds);
        const total = run.loop.state.episodeReward;
        expect(dynamics).not.toHaveBeenCalled();
        jest.advanceTimersByTime(20); await flush();
        expect(run.loop.state.episodeReward).toBe(total);
    }
    await run.loop.stop();
});

it('scores only the overlap of an acknowledged reverse request and higher gears between paired frames', async () => {
    const run = setup();
    const { observation } = run.fixture;
    const decision = await plannedDecision(run);
    decision.plan.slice(1).forEach(({ action }) => { action.gear = -1; });
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    await run.loop.start(run.policy); await flush();
    run.input({ observation }, 1100);
    jest.advanceTimersByTime(20); await flush();

    for (const [measuredAt, gear, gearAvailable = true] of [
        [1150, 0], [1180, 2], [1200, 3, false], [1250, 1], [1320, -1], [1450, 2],
    ] as const) {
        run.loop.recordTelemetry({ ...observation, measuredAt, gear, gearAvailable });
    }
    run.input({ observation: { ...observation, gear: -1, capturedAt: 1500 } }, 1500, 1400);
    jest.advanceTimersByTime(20); await flush();
    const reward = run.loop.state.reward!;
    // Third gear from 1100 to 1150 and second from 1180 to 1200. The 1450 reading belongs to the next frame.
    expect(reward.highGearReverse).toBeCloseTo(-0.07);
    expect(reward.total).toBeCloseTo(reward.progress - 0.07);
    run.input({ observation: { ...observation, gear: 2, capturedAt: 1650 } }, 1650, 1600);
    jest.advanceTimersByTime(20); await flush();
    // The new forward plan took over at 1500, despite the 1400 telemetry timestamp.
    expect(run.loop.state.reward?.highGearReverse).toBeCloseTo(-0.05);
    await run.loop.stop();
});

it('requires GPU initialization before applying AI controls and reports initialization failures', async () => {
    const run = setup();
    jest.spyOn(run.policy, 'initializeGpu').mockRejectedValue(new Error('GPU unavailable'));
    await expect(run.loop.start(run.policy)).rejects.toThrow('GPU unavailable');
    expect(run.loop.state.mode).toBe('idle');
    expect(run.controller.apply).not.toHaveBeenCalled();
});

it.each([[30, 0, 0, 0], [30, 23, 0, 0], [10 / 3.6, 0, 0, 0], [30, 24, -6, 0.4], [30, 36, 6, 0.4]] as const)(
    'scores an impact once (from=%s, forward=%s, right=%s, steering=%s)', async (initial, forward, right, steering) => {
    const run = setup();
    run.input({ observation: { ...run.fixture.observation, speed: initial * 3.6,
        localVelocity: [0, initial, 0], controls: { ...run.fixture.observation.controls, steering } } }, 1000);
    await run.loop.start(run.policy); await flush();
    const afterImpact = { ...run.fixture.observation, capturedAt: 1200, speed: Math.hypot(right, forward) * 3.6,
        localVelocity: [right, forward, 0] as [number, number, number], controls: { ...run.fixture.observation.controls, steering } };
    run.input({ observation: afterImpact }, 1200);
    jest.advanceTimersByTime(100); await flush();
    const reward = run.loop.state.reward!;
    if (initial === 30 && forward === 0) expect(reward.impact).toBe(-5);
    else expect(reward.impact).toBeLessThan(-0.4);
    expect(reward.impactEstimate.detected).toBe(true);
    expect(run.loop.state.episodeReward).toBe(reward.total);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.episodeReward).toBe(reward.total);
    run.input({ observation: { ...afterImpact, capturedAt: 1400 } }, 1400);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.reward!.impact).toBe(0);
    expect(run.loop.state.episodeReward).toBeCloseTo(reward.total + run.loop.state.reward!.total);
    await run.loop.stop();
});

it.each([20, 80])('scores a telemetry impact between slow AI images once (speed=%s km/h)', async (kph) => {
    const monitor = new DrivingImpactMonitor();
    const run = setup(false, (previous, current) => monitor.between(previous, current));
    const speed = kph / 3.6;
    const initial = { ...run.fixture.observation, speed: kph, localVelocity: [0, speed, 0] as [number, number, number] };
    const observe = (at: number, forward = speed, right = 0) => monitor.observe({ ...run.fixture.live, receivedAt: at,
        currentTelemetry: { ...run.fixture.live.currentTelemetry, Physics_local_velocity_x: right, Physics_local_velocity_y: forward } });
    observe(1000);
    run.input({ observation: initial }, 1000);
    await run.loop.start(run.policy); await flush();
    observe(1100, speed * 0.6, speed * 0.3);
    for (const at of [1200, 1400, 1600, 1800]) observe(at);
    run.input({ observation: { ...initial, capturedAt: 1800 } }, 1800);
    jest.advanceTimersByTime(100); await flush();
    const reward = run.loop.state.reward!;
    expect(reward.impactEstimate.detected).toBe(true);
    expect(reward.impact).toBeLessThan(0);
    expect(run.loop.state.episodeReward).toBe(reward.total);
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
    const starting = run.loop.start(run.policy);
    await run.loop.stop();
    ready(); await starting; await flush();
    expect(run.loop.state.mode).toBe('idle');
    expect(run.controller.apply.mock.calls.every(([action]) => action === NEUTRAL)).toBe(true);
});

it('waits for fresh inputs after GPU startup without taking human control', async () => {
    const run = setup(true);
    run.manual.mockResolvedValue({ action: NEUTRAL, toggleControl: false });
    run.loop.startManual(); await flush();
    const initialize = jest.mocked(run.policy.initializeGpu).getMockImplementation()!;
    jest.mocked(run.policy.initializeGpu).mockImplementationOnce(async () => {
        await initialize.call(run.policy);
        run.input({ error: 'Waiting for fresh, running live telemetry.', waitingForFreshInputs: true }, 2000);
    });
    const starting = run.loop.start(run.policy); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'manual', source: 'manual' });
    run.input({ observation: { ...run.fixture.observation, capturedAt: 2100 } }, 2100);
    jest.advanceTimersByTime(50); await starting; await flush();
    expect(run.loop.state).toMatchObject({ mode: 'evaluation', source: 'manual' });
    await run.loop.stop();
});

it('cancels startup while waiting for fresh inputs and never starts when they arrive later', async () => {
    const run = setup();
    run.input({ error: 'Waiting for fresh, running live telemetry.', waitingForFreshInputs: true }, 2000);
    const starting = run.loop.start(run.policy); await flush();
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
    const starting = run.loop.start(run.policy);
    const failed = expect(starting).rejects.toThrow('Waiting for fresh, running live telemetry.');
    await flush();
    for (let elapsed = 0; elapsed < 5000; elapsed += 50) {
        jest.advanceTimersByTime(50); await flush();
    }
    await failed;
    expect(run.loop.state.mode).toBe('idle');
    expect(run.controller.apply).not.toHaveBeenCalled();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 7100 } }, 7100);
    await run.loop.start(run.policy); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'evaluation', source: 'ai' });
    await run.loop.stop();
});

it('discards an asynchronous GPU decision after Stop', async () => {
    const run = setup();
    run.loop.setProfilingEnabled(true);
    await run.policy.initializeGpu();
    const decision = await run.policy.decideAsync(new DrivingMemory().encode(run.fixture.observation), false);
    let ready!: () => void;
    jest.spyOn(run.policy, 'decideAsync').mockImplementation(() => new Promise((resolve) => { ready = () => resolve(decision); }));
    const release = jest.spyOn(run.policy, 'releaseDecision');
    await run.loop.start(run.policy); await flush();
    jest.advanceTimersByTime(80); await flush();
    expect(run.loop.getModelTimingSnapshot()).toMatchObject({ state: 'processing', currentStage: 'inference', stageElapsedMs: 80 });
    await run.loop.stop();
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

it('publishes five-second evaluation plans, keeps inferring and refreshes after four seconds', async () => {
    const run = setup();
    run.policy.configuration.runtime.inferencePlanTolerance = 0.4;
    const infer = run.policy.decideAsync.bind(run.policy);
    const decide = jest.spyOn(run.policy, 'decideAsync').mockImplementation(async (...args) => holdGear(await infer(...args)));
    const train = jest.spyOn(run.policy, 'trainBatchAsync');
    run.loop.start(run.policy); await flush();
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

it.each([0, 250])('publishes the full motion forecast after a %d ms observation delay', async (delay) => {
    const run = setup();
    const { observation } = run.fixture;
    const infer = run.policy.decideAsync.bind(run.policy);
    const decide = jest.spyOn(run.policy, 'decideAsync').mockImplementationOnce(async (...args) => {
        const decision = await infer(...args);
        decision.plan.forEach((step, index) => {
            step.speedKmh = 90 + index;
            step.localVelocity = [-index, 25 + index, 1];
        });
        return decision;
    });
    run.input({ observation }, observation.capturedAt + delay);
    await run.loop.start(run.policy); await flush();
    const original: PolicyDecision = await decide.mock.results[0].value;
    expect(run.loop.state.plan).toEqual(original.plan.map(({ timeSeconds, action, speedKmh, localVelocity }) =>
        ({ timeSeconds, action, speedKmh, localVelocity })));
    await run.loop.stop();
});

it('preserves exploration through handoffs and resets it on starts, missing inputs and stops', async () => {
    const run = setup();
    const reset = jest.spyOn(run.policy, 'resetExploration');
    await run.loop.start(run.policy, 'random'); await flush();
    expect(reset).toHaveBeenCalled();
    reset.mockClear();
    run.loop.setControlSource('manual'); await flush();
    run.loop.setControlSource('ai'); await flush();
    expect(reset).not.toHaveBeenCalled();
    run.input({ error: 'Camera unavailable' }, 1200);
    jest.advanceTimersByTime(100); await flush();
    expect(reset).toHaveBeenCalled();
    reset.mockClear();
    await run.loop.stop();
    expect(reset).toHaveBeenCalled();
    reset.mockClear();
    run.input({ observation: run.fixture.observation }, 1400);
    await run.loop.start(run.policy); await flush();
    expect(reset).toHaveBeenCalled();
    await run.loop.stop();
});

it('keeps scoring fresh consequences during evaluation inference without changing weights', async () => {
    const run = setup();
    const learn = jest.spyOn(run.policy, 'learnSequenceAsync');
    await run.loop.start(run.policy); await flush();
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
        expect(run.loop.state.reward?.total).toBeCloseTo(-1, 6);
    }
    expect(run.loop.state.episodeReward).toBeCloseTo(-4, 6);
    expect(learn).not.toHaveBeenCalled();
    finish(); await flush();
    expect(await run.policy.checkpointAsync()).toEqual(before);
    await run.loop.stop();
});

it('reuses saved weights in a new game, car and map after stopping', async () => {
    const run = setup();
    await run.loop.start(run.policy); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    expect(run.policy.steps).toBe(0);
    await run.loop.stop();
    const saved = await run.policy.checkpointAsync();
    run.policy.dispose();
    run.policy = DrivingPolicy.restore(JSON.parse(JSON.stringify(saved)));
    const fixture = trainingFixture(2000);
    const live = { ...fixture.live, game: 'iracing' as const, currentTelemetry: { ...fixture.live.currentTelemetry,
        Static_car_model: 'MX5', Static_track: 'spa' } };
    const circuitMap = { ...fixture.circuitMap, game: 'iracing' as const, source_track_key: 'spa' };
    const input = readDrivingObservation(live, { ...fixture.vision, telemetry: live }, circuitMap, 50, 2000, run.policy.configuration);
    expect(input.error).toBeUndefined();
    run.input(input, 2000);
    await run.loop.start(run.policy); await flush();
    expect(run.loop.state.mode).toBe('evaluation');
    expect(run.loop.state.action).not.toEqual(NEUTRAL);
    expect(run.loop.state.reward).toBeNull();
    expect(await run.policy.checkpointAsync()).toEqual(saved);
    run.input({ observation: { ...input.observation!, capturedAt: 2200 } }, 2200);
    jest.advanceTimersByTime(100); await flush();
    expect(run.policy.steps).toBe(saved.model.steps);
    expect(run.loop.state.reward).not.toBeNull();
    await run.loop.stop();
    const continued = await run.policy.checkpointAsync();
    expect(continued.model.gruWeights).toEqual(saved.model.gruWeights);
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

it.each([
    { lead: undefined, initialThrottle: 0.25, initialSteering: 0.07, laterThrottle: 0.27, laterSteering: 0.09 },
    { lead: 100, initialThrottle: 0.23, initialSteering: 0.05, laterThrottle: 0.25, laterSteering: 0.07 },
])('starts partway through the full plan using the paired frame age and forecast lead of $lead ms', async ({
    lead, initialThrottle, initialSteering, laterThrottle, laterSteering,
}) => {
    const run = setup(), { observation } = run.fixture;
    const decision = await plannedDecision(run);
    decision.forecastLeadMs = lead;
    let finishInference!: (value: PolicyDecision) => void;
    jest.spyOn(run.policy, 'decideAsync')
        .mockImplementationOnce(() => new Promise((resolve) => { finishInference = resolve; }));

    run.input({ observation }, 1100, 990);
    await run.loop.start(run.policy); await flush();
    run.input({ observation }, 1250, 990);
    finishInference(decision); await flush();

    expect(run.loop.state.plan?.map(({ timeSeconds }) => timeSeconds)).toEqual(run.policy.planTimes);
    expect(run.loop.state.action.throttle).toBeCloseTo(initialThrottle, 5);
    expect(run.loop.state.action.steering).toBeCloseTo(initialSteering, 5);
    expect(run.controller.apply).toHaveBeenLastCalledWith(run.loop.state.action);

    run.input({ observation }, 1350, 990);
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state.action.throttle).toBeCloseTo(laterThrottle, 5);
    expect(run.loop.state.action.steering).toBeCloseTo(laterSteering, 5);
    await run.loop.stop();
});

it('keeps the full plan through delayed pairs and joins its replacement at the due step', async () => {
    const run = setup();
    const { observation, live, vision, circuitMap } = run.fixture;
    const first = await plannedDecision(run), replacement = await plannedDecision(run, -1);
    replacement.forecastLeadMs = 100;
    let finish!: (decision: PolicyDecision) => void;
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first)
        .mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
    const learn = jest.spyOn(run.policy, 'learnSequenceAsync');
    const dynamics = jest.spyOn(run.policy, 'observeDynamicsSequence');
    await run.loop.start(run.policy); await flush();
    const published = run.loop.state.plan;
    run.publish.mockClear();
    run.controller.apply.mockClear();

    const history = recentHistory(observation);
    let last = observation;
    const tick = async (capturedAt: number, now: number) => {
        const telemetry = { ...live, receivedAt: capturedAt };
        const input = readDrivingObservation(telemetry, { ...vision, capturedAt, telemetry },
            circuitMap, 50, now, run.policy.configuration);
        expect(input.error).toBeUndefined();
        if (capturedAt > last.capturedAt) {
            history.shift();
            history.push(last);
            last = input.observation!;
        }
        run.input({ ...input, historicalObservations: history }, now);
        jest.advanceTimersByTime(20); await flush();
    };
    // Re-reading the same pair after both former age limits still advances control.
    await tick(1000, 2600);
    expect(decide).toHaveBeenCalledTimes(1);
    expect(run.loop.state.action.steering).toBeCloseTo(0.34);
    // Slow consecutive captures cannot supply a continuous reward interval.
    await tick(3000, 3100);
    expect(decide.mock.calls[1][0].history.map((frame) => frame.capturedAt)).toEqual([960, 980, 1000]);
    await tick(3000, 4650);
    expect(run.loop.state.plan).toBe(published);
    await tick(4700, 4750);
    expect(run.loop.state.plan).toBe(published);
    expect(learn).not.toHaveBeenCalled();
    expect(dynamics).not.toHaveBeenCalled();
    expect(run.loop.state.reward).toBeNull();
    finish(replacement); await flush();

    // (4750 - 3000 - 100) ms places the command halfway between steps 16 and 17.
    expect(run.loop.state.action.steering).toBeCloseTo(-0.35);
    expect(run.loop.state.action.throttle).toBeCloseTo(0.53);
    expect(run.loop.state.plan?.map(({ action }) => action)).toEqual(replacement.plan.map(({ action }) => action));
    expect(run.publish.mock.calls.every(([state]) => state.plan?.length === first.plan.length)).toBe(true);
    expect(run.controller.apply.mock.calls.every(([action]) => action.throttle > 0)).toBe(true);
    await run.loop.stop();
});

it('publishes the full plan and holds its final command when inference finishes after the last step', async () => {
    const run = setup(), { observation } = run.fixture;
    const decision = await plannedDecision(run);
    let finishInference!: (value: PolicyDecision) => void;
    jest.spyOn(run.policy, 'decideAsync')
        .mockImplementationOnce(() => new Promise((resolve) => { finishInference = resolve; }));
    const release = jest.spyOn(run.policy, 'releaseDecision');

    await run.loop.start(run.policy); await flush();
    run.input({ observation }, 6250);
    finishInference(decision); await flush();

    expect(release).toHaveBeenCalledWith(decision);
    expect(run.loop.state.plan?.map(({ timeSeconds }) => timeSeconds)).toEqual(run.policy.planTimes);
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(decision.plan[decision.plan.length - 1].action));
    await run.loop.stop();
});

it('samples full plans in random mode across a handoff without training or retaining GPU decisions', async () => {
    const run = setup(), { loop, policy } = run;
    const decide = jest.spyOn(policy, 'decideAsync');
    const learn = jest.spyOn(policy, 'learnSequenceAsync');
    const train = jest.spyOn(policy, 'trainBatchAsync');
    const dynamics = jest.spyOn(policy, 'observeDynamicsSequence');
    await policy.initializeGpu();
    const before = await policy.checkpointAsync();
    await loop.start(policy, 'random'); await flush();
    expect(loop.state).toMatchObject({ mode: 'exploration', status: expect.stringMatching(/random exploration.*learning off/i) });
    expect(loop.state.plan?.map(({ timeSeconds }) => timeSeconds)).toEqual(policy.planTimes);
    expect(decide).toHaveBeenCalledWith(expect.anything(), 'random', { max: 1 }, expect.anything());
    const first: PolicyDecision = await decide.mock.results[0].value;
    expect(first.explorationGearAt).toBeDefined();
    expect(first.plan.some(({ means, latent }) => latent.some((value, axis) => value !== means[axis]))).toBe(true);
    loop.setControlSource('manual');
    loop.setControlSource('ai'); await flush();
    for (let at = 1500; at <= 7000; at += 500) {
        run.input({ observation: { ...run.fixture.observation, capturedAt: at } }, at);
        jest.advanceTimersByTime(20); await flush();
    }
    expect(loop.state).toMatchObject({ source: 'ai', mode: 'exploration', steps: before.model.steps });
    expect(decide.mock.calls.length).toBeGreaterThan(5);
    expect(decide.mock.calls.every(([, mode]) => mode === 'random')).toBe(true);
    expect((await Promise.all(decide.mock.results.map(({ value }) => value))).every(({ gpu }) => gpu.released)).toBe(true);
    await loop.stop();
    expect(learn).not.toHaveBeenCalled();
    expect(train).not.toHaveBeenCalled();
    expect(dynamics).not.toHaveBeenCalled();
    expect(await policy.checkpointAsync()).toEqual(before);
});

it('queues fast random forecasts and keeps each sampled command for a full step across swaps', async () => {
    const run = setup();
    run.policy.configuration.runtime.inferencePlanTolerance = 0.5;
    const first = await plannedDecision(run), older = await plannedDecision(run), latest = await plannedDecision(run, -1);
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first)
        .mockResolvedValueOnce(older).mockResolvedValueOnce(latest);
    await run.loop.start(run.policy, 'random'); await flush();
    const original = run.loop.state.plan;
    const tick = async (capturedAt: number, now = capturedAt) => {
        run.input({ observation: { ...run.fixture.observation, capturedAt } }, now);
        jest.advanceTimersByTime(20); await flush();
    };
    await tick(1020);
    expect(decide).toHaveBeenCalledTimes(2);
    await tick(1020, 1040);
    expect(decide).toHaveBeenCalledTimes(2);
    await tick(1060);
    expect(decide.mock.calls.map(([input]) => input.recurrent?.capturedAt)).toEqual([1000, 1020, 1060]);
    await tick(1060, 1099);
    expect(run.loop.state.plan).toBe(original);
    expect(run.controller.apply.mock.calls.every(([action]) => action.steering === first.plan[0].action.steering)).toBe(true);
    expect(older.gpu.released).toBe(true);
    await tick(1060, 1100);
    expect(run.loop.state.plan?.map(({ action }) => action)).toEqual(latest.plan.map(({ action }) => action));
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(latest.plan[0].action));
    // This forecast's second knot is due at 1160, only 60 ms after the swap.
    await tick(1060, 1199);
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(latest.plan[0].action));
    await tick(1060, 1200);
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(latest.plan[1].action));
    await tick(1060, 1450);
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(latest.plan[3].action));
    expect(decide).toHaveBeenCalledTimes(3);
    await run.loop.stop();
});

it('holds every random pedal and steering sample without blending across the entire plan', async () => {
    const run = setup();
    const decision = await plannedDecision(run);
    decision.plan.forEach(({ action }, step) => {
        action.pedal = step % 2 ? 0.7 : -0.8;
        action.steering = step % 2 ? -0.9 : 0.6;
    });
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    await run.loop.start(run.policy, 'random'); await flush();
    for (const { action, timeSeconds } of decision.plan) {
        for (const offset of [0, 80]) {
            run.input({ observation: run.fixture.observation }, 1000 + timeSeconds * 1000 + offset);
            jest.advanceTimersByTime(20); await flush();
            expect(run.loop.state.action).toMatchObject(drivingControllerAction(action));
        }
    }
    await run.loop.stop();
});

it('holds random actions on a nonuniform timeline and starts the hold at acknowledgement', async () => {
    const run = setup();
    run.policy.configuration.actions.planTimesSeconds = [0, 0.2, 0.5];
    const decision = await plannedDecision(run);
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    let acknowledge!: () => void;
    run.controller.apply.mockImplementationOnce(() => new Promise<void>((resolve) => { acknowledge = resolve; }));
    await run.loop.start(run.policy, 'random'); await flush();
    run.input({ observation: run.fixture.observation }, 1050);
    acknowledge(); await flush();
    for (const [at, step] of [[1249, 0], [1250, 1], [1549, 1], [1550, 2], [1800, 2]]) {
        run.input({ observation: run.fixture.observation }, at);
        jest.advanceTimersByTime(20); await flush();
        expect(run.loop.state.action).toMatchObject(drivingControllerAction(decision.plan[step].action));
    }
    await run.loop.stop();
});

it('holds a random plan for four seconds and swaps to the latest forecast with its sampled direction', async () => {
    const run = setup();
    run.fixture.observation.gear = 1;
    run.policy.configuration.runtime.inferencePlanSwapIntervalSeconds = 4;
    const first = await plannedDecision(run), older = await plannedDecision(run), latest = await plannedDecision(run, -1);
    latest.forecastLeadMs = 100;
    latest.explorationGearAt = elapsed => elapsed < 0.35 ? 1 : -1;
    latest.plan.slice(4).forEach(({ action }) => { action.gear = -1; });
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first)
        .mockResolvedValueOnce(older).mockResolvedValueOnce(latest);
    await run.loop.start(run.policy, 'random'); await flush();
    const original = run.loop.state.plan;
    const tick = async (capturedAt: number, now = capturedAt) => {
        run.input({ observation: { ...run.fixture.observation, capturedAt } }, now);
        jest.advanceTimersByTime(20); await flush();
    };
    await tick(1100);
    await tick(4550);
    await tick(4550, 4999);
    expect(decide).toHaveBeenCalledTimes(3);
    expect(run.loop.state.plan).toBe(original);
    expect(run.loop.state.action.steering).toBeCloseTo(first.plan[39].action.steering);
    expect(run.loop.state.action.shiftDown).toBe(false);

    // The newest forecast is 350 ms old. Its sampled direction changes between steps 3 and 4.
    await tick(4550, 5000);
    expect(run.loop.state.plan?.map(({ action }) => action)).toEqual(latest.plan.map(({ action }) => action));
    expect(run.loop.state.action.steering).toBeCloseTo(latest.plan[3].action.steering);
    expect(run.loop.state.action.shiftDown).toBe(true);
    await run.loop.stop();
});

it('uses a sampled drive direction between forecast knots at the gear sampling boundary', async () => {
    const run = setup(), observation = { ...run.fixture.observation, gear: 1 };
    const decision = await plannedDecision(run);
    decision.explorationGearAt = (elapsed) => elapsed < 0.35 ? 1 : -1;
    decision.plan.slice(4).forEach(({ action }) => { action.gear = -1; });
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    run.input({ observation }, 1000);
    await run.loop.start(run.policy, 'random'); await flush();
    for (const at of [1349, 1350]) {
        run.input({ observation, telemetry: { ...observation, measuredAt: at } }, at);
        jest.advanceTimersByTime(20); await flush();
        expect(run.loop.state.action.shiftDown).toBe(at === 1350);
    }
    await run.loop.stop();
});

it.each([false, 'random'] as const)('limits only extra exploration throttle at speed (mode %s)', async (mode) => {
    const run = setup(), { observation } = run.fixture;
    run.policy.configuration.learning.throttleExplorationSpeedLimitKmh = 120;
    const decision = await plannedDecision(run);
    decision.plan = decision.plan.map((point, step) => ({ ...point,
        means: [Math.atanh([0.1, 0.2, -0.1][step] ?? 0.2), point.means[1]] }));
    decision.plan[3].action.pedal = -0.4;
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    await run.loop.start(run.policy, mode); await flush();
    expect(run.loop.state.action.throttle).toBeCloseTo(0.2);

    const updateSpeed = async (speed: number, time: number) => {
        run.input({ observation, telemetry: { ...observation, speed, measuredAt: time } }, time);
        jest.advanceTimersByTime(20); await flush();
    };
    await updateSpeed(120, 1050);
    expect(run.loop.state.action.throttle).toBeCloseTo(mode === 'random' ? 0.1 : 0.21);
    expect(run.loop.state.action.steering).toBeCloseTo(mode === 'random' ? 0.02 : 0.03);
    expect(run.controller.apply).toHaveBeenLastCalledWith(run.loop.state.action);
    await updateSpeed(130, 1200);
    expect(run.loop.state.action.throttle).toBeCloseTo(mode === 'random' ? 0 : 0.24);
    expect(run.loop.state.action.brake).toBe(0);
    await updateSpeed(130, 1300);
    expect(run.loop.state.action.brake).toBeCloseTo(0.4);
    await updateSpeed(119, 1400);
    expect(run.loop.state.action.throttle).toBeCloseTo(0.28);
    expect(decide).toHaveBeenCalledTimes(1);
    await run.loop.stop();
});

it('plans drive direction and keeps measured gear for MPC', async () => {
    const run = setup(), observation = { ...run.fixture.observation, gear: 4 };
    const decide = jest.spyOn(run.policy, 'decideAsync');
    run.input({ observation }, 1000);
    await run.loop.start(run.policy); await flush();

    expect(decide).toHaveBeenCalledWith(expect.anything(), false, { max: 1 }, { throttleLimited: false, currentGear: observation.gear });
    for (const point of (await decide.mock.results[0].value).plan) {
        expect([-1, 1]).toContain(point.action.gear);
        expect(point.gearProbabilities).toHaveLength(DRIVING_GEAR_COUNT);
    }
    await run.loop.stop();
});

it('uses capture-time telemetry for MPC and the latest gear for controller output', async () => {
    const run = setup();
    const { live, vision, circuitMap, observation } = run.fixture;
    const latest = { ...live, receivedAt: 3000, currentTelemetry: { ...live.currentTelemetry,
        Physics_speed_kmh: 150, Physics_gear: 2 } };
    const input = readDrivingObservation(latest, vision, circuitMap, 50, 3000, run.policy.configuration);
    const decision = await plannedDecision(run);
    decision.mpcPlan = true;
    decision.plan = decision.plan.map(point => ({ ...point, means: [Math.atanh(0.1), 0],
        action: { pedal: 0.6, gear: -1, steering: 0.25 } }));
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);

    run.input(input, 3000);
    await run.loop.start(run.policy); await flush();
    expect(decide).toHaveBeenCalledWith(expect.objectContaining({ features: observation.features }), false, { max: 1 },
        { throttleLimited: false, currentGear: observation.gear });
    expect(run.loop.state.action.throttle).toBeCloseTo(0.6);
    expect(run.loop.state.action.shiftDown).toBe(true);
    await run.loop.stop();
});

it('swaps to the newest completed forecast on the control clock while another prediction is pending', async () => {
    const run = setup();
    run.policy.configuration.runtime.inferencePlanSwapIntervalSeconds = 0.5;
    run.policy.configuration.runtime.inferencePlanTolerance = 2;
    const first = await plannedDecision(run), superseded = await plannedDecision(run);
    const latest = await plannedDecision(run, -1), pending = await plannedDecision(run);
    superseded.plan[10].action.gear = -1; // A direction disagreement must not trigger an early swap.
    latest.forecastLeadMs = 100;
    let acknowledge!: () => void, finish!: (decision: PolicyDecision) => void;
    run.controller.apply.mockImplementationOnce(() => new Promise<void>((resolve) => { acknowledge = resolve; }));
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first)
        .mockResolvedValueOnce(superseded).mockResolvedValueOnce(latest)
        .mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
    await run.loop.start(run.policy); await flush();
    run.input({ observation: run.fixture.observation }, 1100);
    acknowledge(); await flush();
    const original = run.loop.state.plan;
    const tick = async (capturedAt: number, now = capturedAt) => {
        run.input({ observation: { ...run.fixture.observation, capturedAt } }, now);
        jest.advanceTimersByTime(20); await flush();
    };
    await tick(1200);
    await tick(1300);
    await tick(1400);
    expect(decide).toHaveBeenCalledTimes(4);
    expect(superseded.gpu.released).toBe(true);
    expect(latest.gpu.released).toBe(true);
    await tick(1400, 1599);
    expect(run.loop.state.plan).toBe(original);

    // The interval began at acknowledgement (1100). The new forecast began at 1300 + 100.
    await tick(1400, 1600);
    expect(run.loop.state.plan?.map(({ action }) => action)).toEqual(latest.plan.map(({ action }) => action));
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(latest.plan[2].action));
    expect(run.controller.apply).toHaveBeenLastCalledWith(run.loop.state.action);
    const active = run.loop.state.plan;
    finish(pending); await flush();
    await tick(1400, 2099);
    expect(run.loop.state.plan).toBe(active);
    await tick(1400, 2100);
    expect(run.loop.state.plan?.map(({ action }) => action)).toEqual(pending.plan.map(({ action }) => action));
    await run.loop.stop();
});

it.each([false, true])('continues the active plan past the interval until a prediction is ready (MPC=%s)', async (mpc) => {
    const run = setup();
    run.policy.configuration.runtime.inferencePlanSwapIntervalSeconds = 0.3;
    const first = await plannedDecision(run), late = await plannedDecision(run, -1);
    if (mpc) first.mpcPlan = late.mpcPlan = true;
    late.forecastLeadMs = 150;
    let finish!: (decision: PolicyDecision) => void;
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first)
        .mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
    await run.loop.start(run.policy); await flush();
    const observation = { ...run.fixture.observation, capturedAt: 1050 };
    run.input({ observation }, 1050);
    jest.advanceTimersByTime(20); await flush();
    run.input({ observation }, 1400);
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(first.plan[4].action));
    finish(late); await flush();
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(late.plan[2].action));
    await run.loop.stop();
});

it('discards the queued prediction on input loss and starts the recovered plan immediately', async () => {
    const run = setup();
    run.policy.configuration.runtime.inferencePlanSwapIntervalSeconds = 0.5;
    const first = await plannedDecision(run), queued = await plannedDecision(run, -1), recovered = await plannedDecision(run);
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first).mockResolvedValueOnce(queued).mockResolvedValueOnce(recovered);
    await run.loop.start(run.policy); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1100 } }, 1100);
    jest.advanceTimersByTime(20); await flush();
    run.input({ error: 'Camera disconnected.' }, 1200);
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state).toMatchObject({ action: NEUTRAL, plan: null });
    const observation = { ...run.fixture.observation, capturedAt: 1400 };
    run.input({ observation }, 1400);
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(recovered.plan[0].action));
    run.input({ observation }, 1900);
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(recovered.plan[5].action));
    await run.loop.stop();
});

it('keeps an agreeing evaluation plan clock while inference continues', async () => {
    const run = setup(), first = await plannedDecision(run), confirmation = await plannedDecision(run);
    run.policy.configuration.runtime.inferencePlanTolerance = 0.4;
    confirmation.plan.forEach((point, step) => {
        point.action = { ...first.plan[Math.min(step + 2, first.plan.length - 1)].action };
    });
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first).mockResolvedValueOnce(confirmation);
    await run.loop.start(run.policy); await flush();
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
    await run.loop.start(run.policy); await flush();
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
    await run.loop.start(run.policy); await flush();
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
    const first = await plannedDecision(run), replacement = await plannedDecision(run);
    first.plan.forEach((point) => { point.action = { ...point.action, pedal: 0.2, steering: 0.1 }; });
    replacement.plan.forEach((point) => { point.action = { ...point.action, pedal: 0.2, steering: 0.1 }; });
    replacement.plan[25].action.gear = -1;
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first).mockResolvedValueOnce(replacement);
    await run.loop.start(run.policy); await flush();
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
    await run.loop.start(run.policy); await flush();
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
    await run.loop.start(run.policy); await flush();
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

it.each([
    { mode: false, reverse: true, interval: 0 },
    { mode: 'random', reverse: false, interval: 0 },
    { mode: 'random', reverse: true, interval: 0 },
    { mode: 'random', reverse: true, interval: 4 },
] as const)('only reverses for a forward block with both opt-ins (mode $mode, reverse $reverse, interval $interval)', async ({ mode, reverse, interval }) => {
    const run = setup(), { observation } = run.fixture;
    run.policy.configuration.runtime.inferencePlanSwapIntervalSeconds = interval;
    Object.assign(run.policy.configuration.learning, {
        reverseExplorationEnabled: reverse,
        reverseExplorationDurationSeconds: 0.3, reverseSteeringExploration: 0.25,
    });
    const decision = await plannedDecision(run);
    decision.explorationGearAt = () => 1;
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValue(decision);
    jest.spyOn(Math, 'random').mockReturnValue(0.75);
    await run.loop.start(run.policy, mode); await flush();
    // A fresh frame during a reverse maneuver cannot preempt its duration.
    let capturedAt = observation.capturedAt;
    const tick = async (at: number) => {
        const telemetry = { ...observation, measuredAt: at, gear: 1, speed: 0,
            localVelocity: [0, 0, 0] as [number, number, number], gForce: [0, 0, 0] as [number, number, number],
            controls: { throttle: 0.3, brake: 0, steering: 0 } };
        run.input({ observation: { ...observation, capturedAt }, telemetry }, at);
        run.loop.recordTelemetry(telemetry);
        jest.advanceTimersByTime(20); await flush();
    };
    await tick(1100);
    const reversing = mode === 'random' && reverse;
    if (reversing) {
        const action = { gear: -1, pedal: 0.35, steering: 0.125 };
        expect(run.loop.state.plan?.map((point) => point.action)).toEqual(run.policy.planTimes.map(() => action));
        expect(run.loop.state.action).toMatchObject({ ...drivingControllerAction(action), shiftDown: true });
        capturedAt = 1200;
    } else {
        expect(run.loop.state.action.shiftDown).toBe(false);
    }
    await tick(1200);
    await tick(1399);
    expect(decide).toHaveBeenCalledTimes(reversing ? 2 : 1);
    await tick(1400);
    await tick(1450);
    expect(decide).toHaveBeenCalledTimes(reversing ? 3 : 1);
    expect(run.loop.state.plan?.map(({ action }) => action.gear)).toEqual(run.policy.planTimes.map(() => 1));
    await run.loop.stop();
});

it('waits for gear telemetry to shift on an MPC plan', async () => {
    const run = setup(), { observation } = run.fixture;
    const decision = await plannedDecision(run);
    decision.mpcPlan = true;
    decision.plan[0].action.gear = -1;
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    run.input({ observation: { ...observation, gearAvailable: false } }, 1000);

    await run.loop.start(run.policy); await flush();
    expect(decide).toHaveBeenCalledWith(expect.anything(), false, { max: 1 },
        { throttleLimited: false, currentGear: undefined });
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(decision.plan[0].action));
    expect(run.loop.state.action).toMatchObject({ shiftUp: false, shiftDown: false });
    await run.loop.stop();
});

it('selects the elapsed action of the full MPC preview and holds it until replanning in evaluation', async () => {
    const run = setup(), { observation } = run.fixture;
    run.policy.configuration.runtime.inferencePlanTolerance = 0.5;
    const first = await plannedDecision(run), replacement = await plannedDecision(run);
    first.mpcPlan = true;
    replacement.mpcPlan = true;
    const elapsedAction = { ...first.plan[2].action, steering: 0.45 };
    first.plan[2].action = elapsedAction;
    const finalStep = first.plan[first.plan.length - 1];
    finalStep.action = { ...elapsedAction, steering: -0.6 };
    replacement.plan = first.plan.map((step) => ({ ...step, action: { ...step.action } }));
    replacement.plan[0].action.steering = 0.12;
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first).mockResolvedValueOnce(replacement);
    run.input({ observation }, 1250);
    await run.loop.start(run.policy); await flush();
    expect(run.loop.state.plan).toHaveLength(first.plan.length);
    expect(run.loop.state.plan?.at(-1)).toMatchObject({ timeSeconds: finalStep.timeSeconds, action: finalStep.action,
        speedKmh: finalStep.speedKmh, localVelocity: finalStep.localVelocity });
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(elapsedAction));

    run.input({ observation: { ...observation, capturedAt: 1300 } }, 1350);
    jest.advanceTimersByTime(20); await flush();
    expect(decide).toHaveBeenCalledTimes(1);
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(elapsedAction));

    run.input({ observation: { ...observation, capturedAt: 1350 } }, 1350);
    jest.advanceTimersByTime(20); await flush();
    expect(decide).toHaveBeenCalledTimes(2);
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(replacement.plan[0].action));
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
    await run.loop.start(run.policy); await flush();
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

it.each([-1, 1])('preserves full steering across speed changes during pending inference (direction=%s)', async (direction) => {
        const run = setup();
        const decision = await plannedDecision(run);
        const requested = { throttle: 0.7, brake: 0, steering: direction, shiftUp: false, shiftDown: false };
        decision.plan.forEach((slot) => { slot.action = { ...slot.action, pedal: requested.throttle, steering: direction }; });
        let finish!: (value: typeof decision) => void;
        const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision)
            .mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
        run.input({ observation: { ...run.fixture.observation, speed: 0 } }, 1000);
        await run.loop.start(run.policy); await flush();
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

it('interpolates due slots, skips missed slots and holds the final controls', async () => {
    const run = setup();
    const decision = await plannedDecision(run);
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    await run.loop.start(run.policy); await flush();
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
    await run.loop.start(run.policy); await flush();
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
    await run.loop.start(run.policy); await flush();
    for (const [at, steering, shiftUp] of [[1100, 0, false], [1200, 1, true], [1300, 0.75, false],
        [1600, 0, false], [1800, -0.5, false], [2200, -1, false]] as const) {
        run.input({ observation: run.fixture.observation }, at);
        jest.advanceTimersByTime(20); await flush();
        expect(run.loop.state.action.steering).toBeCloseTo(steering);
        expect(run.loop.state.action.shiftUp).toBe(shiftUp);
    }
    await run.loop.stop();
});

it('advances the old plan during pending inference', async () => {
    const run = setup();
    const first = await plannedDecision(run), second = await plannedDecision(run, -1);
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first);
    await run.loop.start(run.policy); await flush();
    let finish!: () => void;
    decide.mockImplementationOnce(() => new Promise((resolve) => { finish = () => resolve(second); }));
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    for (const at of [1500, 1550, 2000]) {
        const position = (at - 1000) / 100;
        run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, at);
        jest.advanceTimersByTime(100); await flush();
        expect(run.loop.state.action.throttle).toBeCloseTo(0.2 + position * 0.02);
        expect(run.loop.state.action.steering).toBeCloseTo((position + 1) * 0.02);
        expect(run.controller.apply).toHaveBeenLastCalledWith(run.loop.state.action);
    }
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 2100);
    finish(); await flush();
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining(drivingControllerAction(second.plan[9].action)));
    expect(run.loop.state.plan?.[0].action).toEqual(second.plan[0].action);
    expect(first.gpu.released).toBe(true);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 2199);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.action.steering).toBeCloseTo(-0.2198);
    expect(run.loop.state.action.throttle).toBeCloseTo(0.3998);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 2200);
    jest.advanceTimersByTime(100); await flush();
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining(drivingControllerAction(second.plan[10].action)));
    await run.loop.stop();
});

it.each([20, 100])('scores steering and repeated pedal reversals between camera frames (poll=%s ms)', async (pollMs) => {
    const run = setup(), first = await plannedDecision(run), second = await plannedDecision(run);
    const braking = { steering: 0.4, pedal: -0.6 };
    const points = [{ steering: 0.4, pedal: 0.8 }, { steering: -0.4, pedal: -0.6 }, { steering: 0.4, pedal: 0.8 }];
    first.plan.forEach((slot, step) => { slot.action = { ...slot.action, ...(points[step] ?? braking) }; });
    second.plan.forEach((slot) => { slot.action = { ...slot.action, ...braking }; });
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first).mockResolvedValue(second);
    await run.loop.start(run.policy); await flush();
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
    // Only the second reversal charges, for the 100 ms sweep from -0.6 to 0.8.
    const pedalPenalty = -((0.8 + 0.6) ** 2) * 0.05;
    expect(reward.pedalChange).toBeCloseTo(pedalPenalty);
    expect(reward.steeringPedal).toBe(0);
    expect(reward.total).toBeCloseTo(-0.032 + pedalPenalty, 6);
    expect(run.loop.state.episodeReward).toBe(reward.total);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.reward).toBe(reward);
    expect(run.loop.state.episodeReward).toBe(reward.total);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1600 } }, 1600);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.reward!.steeringChange).toBe(0);
    expect(run.loop.state.reward!.pedalChange).toBe(0);
    expect(run.loop.state.action.steering).toBe(0.4);
    expect(decide).toHaveBeenCalledTimes(3);
    await run.loop.stop();
});

it.each([
    { turn: 'none', pedals: [-0.6, -0.3, 0, 0.3, 0.9], steeringCost: 0, pedalCost: 0 },
    { turn: 'first on replacement', pedals: [-0.6, -0.3, 0, 0.3, -0.5], steeringCost: -0.032, pedalCost: 0 },
    { turn: 'repeat on replacement', pedals: [-0.6, -0.3, -0.5, -0.8, 0.4], steeringCost: -0.032, pedalCost: -0.0065 },
    { turn: 'repeat before replacement', pedals: [-0.6, -0.3, -0.5, 0, 0.4], steeringCost: -0.018, pedalCost: -0.002 },
])('tracks steering and signed pedal movement across a plan replacement (reversal=$turn)', async ({ turn, pedals, steeringCost, pedalCost }) => {
    const run = setup(), first = await plannedDecision(run), second = await plannedDecision(run);
    const steering = [-0.4, -0.1, 0.2, turn === 'repeat before replacement' ? -0.1 : 0.4];
    first.plan.forEach((slot, step) => {
        const index = Math.min(step, 3);
        slot.action = { ...slot.action, pedal: pedals[index], steering: steering[index] };
    });
    const replacement = { steering: turn === 'none' ? 0.8 : -0.4, pedal: pedals[4] };
    second.plan.forEach((slot) => { slot.action = { ...slot.action, ...replacement }; });
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first);
    await run.loop.start(run.policy); await flush();
    let finish!: () => void;
    decide.mockImplementationOnce(() => new Promise((resolve) => { finish = () => resolve(second); }));
    run.input({ observation: run.fixture.observation }, 1100);
    jest.advanceTimersByTime(100); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.reward!.steeringChange).toBe(0);
    expect(run.loop.state.reward!.pedalChange).toBe(0);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1300);
    jest.advanceTimersByTime(100); await flush();
    finish(); await flush();
    expect(run.loop.state.action.steering).toBe(replacement.steering);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1500 } }, 1500);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.reward!.steeringChange).toBeCloseTo(steeringCost, 8);
    expect(run.loop.state.reward!.pedalChange).toBeCloseTo(pedalCost, 8);
    await run.loop.stop();
});

it('holds the gear pulse while the plan spans multiple knots', async () => {
    const run = setup(), config = cloneConfig();
    run.fixture.observation.gear = 0;
    config.actions.planTimesSeconds = [0, 0.02, 0.04, 0.06, 0.08];
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1, config);
    const decision = await plannedDecision(run), targets = [1, 1, -1, -1, 1];
    decision.plan.forEach((slot, step) => { slot.action.gear = targets[step]; });
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    await run.loop.start(run.policy); await flush();
    expect(run.loop.state.action).toMatchObject({ shiftUp: true, shiftDown: false });
    for (let step = 1; step < targets.length; step++) {
        run.input({ observation: run.fixture.observation }, 1000 + step * 20);
        jest.advanceTimersByTime(20); await flush();
        expect(run.loop.state.action).toMatchObject({ shiftUp: true, shiftDown: false });
    }
    for (let at = 1100; at <= 1180; at += 20) {
        run.input({ observation: run.fixture.observation }, at);
        jest.advanceTimersByTime(20); await flush();
    }
    expect(run.loop.state.action).toMatchObject({ shiftUp: false, shiftDown: false });
    await run.loop.stop();
});

it('uses a replacement target after releasing the previous pulse', async () => {
    const run = setup();
    run.fixture.observation.gear = 0;
    run.policy.configuration.actions.shiftPulseMs = 200;
    const first = await plannedDecision(run), second = await plannedDecision(run);
    second.plan.forEach(({ action }) => { action.gear = -1; action.pedal = -0.6; });
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValue(first).mockResolvedValueOnce(first).mockResolvedValueOnce(second);
    await run.loop.start(run.policy); await flush();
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

it.each([[1, 'shiftUp'], [-1, 'shiftDown']] as const)('pulses direction %s once even when its pulse overlaps a replacement plan', async (targetGear, paddle) => {
    const run = setup(), config = cloneConfig();
    run.fixture.observation.gear = 0;
    config.actions.planTimesSeconds = [0, 0.2];
    config.actions.shiftPulseMs = 160;
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1, config);
    const first = await plannedDecision(run), hold = await plannedDecision(run, -1);
    hold.plan.forEach((point) => { point.action.pedal = -0.6; });
    first.plan[0].action.gear = targetGear;
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first).mockResolvedValueOnce(hold);
    const { observation } = run.fixture;
    const tick = async (at: number, capturedAt: number, measuredAt: number) => {
        run.input({ observation: { ...observation, capturedAt } }, at, measuredAt);
        jest.advanceTimersByTime(20); await flush();
    };

    await run.loop.start(run.policy); await flush();
    await tick(1020, 1000, 1000);
    await tick(1100, 1100, 1010); // Telemetry cuts through the first acknowledged press.
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining({ ...drivingControllerAction(hold.plan[0].action), [paddle]: true }));
    await tick(1120, 1100, 1010);
    await tick(1140, 1140, 1130);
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
    await run.loop.start(run.policy); await flush();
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
    expect(run.controller.apply).toHaveBeenLastCalledWith({ ...drivingControllerAction(second.plan[5].action), shiftUp: true, shiftDown: false });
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
    await run.loop.start(run.policy); await flush();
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
    expect(run.controller.apply).toHaveBeenLastCalledWith({ ...drivingControllerAction(second.plan[4].action), shiftUp: false, shiftDown: false });
    expect(run.controller.apply.mock.calls.filter(([action]) => action.shiftUp)).toHaveLength(1);
    await run.loop.stop();
});

it('keeps model inference active without GPU training with profiling disabled', async () => {
    const run = setup();
    const decide = jest.spyOn(run.policy, 'decideAsync');
    const learn = jest.spyOn(run.policy, 'learnSequenceAsync');
    const trainBatch = jest.spyOn(run.policy, 'trainBatchAsync');
    await run.loop.start(run.policy); await flush();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(200); await flush();
    expect(decide).toHaveBeenCalledTimes(2);
    expect(learn).not.toHaveBeenCalled();
    expect(trainBatch).not.toHaveBeenCalled();
    expect(gpu.finishTraining).not.toHaveBeenCalled();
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
    await run.loop.start(run.policy); await flush();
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

it('profiles model work on fresh AI cycles and retains it while waiting', async () => {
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
    run.controller.apply.mockImplementation(async () => { elapsed += 3; });
    expect(run.loop.getModelTimingSnapshot()).toBeUndefined();
    await run.loop.start(run.policy); await flush();
    const first = run.loop.getModelTimingSnapshot();
    expect(first).toMatchObject({ capturedAt: 1000, source: 'ai', state: 'complete', currentStage: null,
        stages: { inference: 7, control: 3 }, totalMs: 10, historyLength: 3 });
    expect(first?.stages).toEqual({ inference: 7, control: 3 });
    jest.advanceTimersByTime(200); await flush();
    expect(run.loop.getModelTimingSnapshot()).toEqual(first);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(200); await flush();
    const second = run.loop.getModelTimingSnapshot();
    expect(second).toMatchObject({ capturedAt: 1200, state: 'complete', totalMs: 7, historyLength: 3 });
    expect(second?.stages).toEqual({ inference: 7, control: 0 }); // Evaluation keeps the agreeing plan.
    run.input({ error: 'Waiting for a fresh image.' }, 1300);
    jest.advanceTimersByTime(200); await flush();
    expect(run.loop.getModelTimingSnapshot()).toEqual(second);
    await run.loop.stop();
    expect(run.loop.getModelTimingSnapshot()).toEqual(second);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1400 } }, 1400);
    await run.loop.start(run.policy); await flush();
    expect(run.loop.getModelTimingSnapshot()).toMatchObject({ capturedAt: 1400, state: 'complete' });
    expect(run.loop.getModelTimingSnapshot()?.historyLength).toBe(3);
    await run.loop.stop();
});

it('keeps a failed model cycle incomplete and clears its running stage', async () => {
    const run = setup();
    run.loop.setProfilingEnabled(true);
    jest.spyOn(run.policy, 'decideAsync').mockRejectedValue(new Error('GPU lost'));
    await run.loop.start(run.policy); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'idle', status: 'GPU lost' });
    expect(run.loop.getModelTimingSnapshot()).toMatchObject({ state: 'incomplete', currentStage: null,
        stages: { inference: expect.any(Number) } });
    expect(run.loop.getModelTimingSnapshot()?.stages.control).toBeUndefined();
});

it('scores progress once per fresh frame without reference-line rewards', async () => {
    const run = setup();
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1);
    run.input({ observation: run.fixture.observation }, 1000);
    run.loop.start(run.policy); await flush();
    let episodeReward = 0;
    for (let index = 0; index < 10; index++) {
        const capturedAt = 1200 + index * 200;
        run.input({ observation: { ...run.fixture.observation, capturedAt,
            normalizedPosition: 0.25 + (capturedAt - 1000) / 100000 } }, capturedAt);
        jest.advanceTimersByTime(200); await flush();
        expect(run.loop.state.reward?.progress).toBeCloseTo(0.025);
        expect(run.loop.state.reward).not.toHaveProperty('line');
        expect(run.loop.state.reward).not.toHaveProperty('approach');
        const scored = run.loop.state.reward!;
        expect(scored.total).toBeCloseTo(0.025 + scored.steeringChange + scored.pedalChange);
        episodeReward += run.loop.state.reward!.total;
        expect(run.loop.state.episodeReward).toBeCloseTo(episodeReward);
        const reward = run.loop.state.reward;
        jest.advanceTimersByTime(100); await flush();
        expect(run.loop.state.reward).toBe(reward); // Repeated images do not count reward again.
    }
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
    run.loop.start(run.policy); await flush();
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
    if (boundary === 'stop') run.loop.start(run.policy);
    jest.advanceTimersByTime(200); await flush();
    expect(run.loop.state.episodeReward).toBe(boundary === 'stop' ? 0 : episodeReward);
    run.input({ observation: { ...run.fixture.observation, capturedAt: restartAt + 200,
        normalizedPosition: 0.252 } }, restartAt + 200);
    jest.advanceTimersByTime(200); await flush();
    expect(run.loop.state.reward?.progress).toBeCloseTo(0.025);
    expect(run.loop.state.reward?.steeringChange).toBe(0);
    await run.loop.stop();
});

it('reports reward without a yaw reversal penalty', async () => {
    const run = setup();
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1);
    run.loop.start(run.policy); await flush();
    for (const [capturedAt, yaw] of [[1200, 0.3], [1400, -0.3], [1600, 0.3]]) {
        run.input({ observation: { ...run.fixture.observation, capturedAt, yawRate: yaw } }, capturedAt);
        jest.advanceTimersByTime(200); await flush();
        const reward = run.loop.state.reward!;
        expect(reward).not.toHaveProperty('instability');
        expect(reward.progress).toBe(0);
        expect(reward.total).toBeCloseTo(reward.steeringChange + reward.pedalChange);
    }
    await run.loop.stop();
});

it('passes three history frames to decisions', async () => {
    const run = setup();
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1);
    const decide = jest.spyOn(run.policy, 'decideAsync');
    const captures = [...recentHistory(run.fixture.observation), run.fixture.observation];
    const publish = (observation: DrivingObservation) => {
        run.input({ observation, historicalObservations: captures.slice(-3) }, observation.capturedAt);
        captures.push(observation);
    };
    run.loop.start(run.policy); await flush();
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
    expect(current.history.map(({ features }) => features[3])).toEqual([0.54, 0.56, 0.58]);
    expect(current.features[3]).toBe(0.6);
    publish({ ...run.fixture.observation, capturedAt: 6200, measuredAt: 6200 });
    jest.advanceTimersByTime(200); await flush();
    const next = decide.mock.calls[decide.mock.calls.length - 1][0];
    expect(next.history.map(({ capturedAt }) => capturedAt)).toEqual([5600, 5800, 6000]);
    expect(next.history[0].vision.features[0]).toBeCloseTo(0.56);
    expect(next.history.map(({ features }) => features[3])).toEqual([0.56, 0.58, 0.6]);
    await run.loop.stop();
});

it.each(['stop', 'invalid', 'gap'] as const)('waits for consecutive history after %s with missing predecessors', async (boundary) => {
    const run = setup(true);
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1);
    const decide = jest.spyOn(run.policy, 'decideAsync');
    run.loop.start(run.policy); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(200); await flush();
    expect(decide.mock.calls[decide.mock.calls.length - 1][0].history).toHaveLength(3);
    if (boundary === 'stop') await run.loop.stop();
    if (boundary === 'invalid') {
        run.input({ error: 'Camera disconnected.' }, 1300);
        jest.advanceTimersByTime(100); await flush();
    }
    const capturedAt = boundary === 'gap' ? 2800 : 1400;
    const observations = Array.from({ length: 4 }, (_, i) => ({ ...run.fixture.observation,
        capturedAt: capturedAt + i * 200, measuredAt: capturedAt + i * 200 }));
    const previousCount = decide.mock.calls.length;
    run.input({ observation: observations[0], historicalObservations: [] }, capturedAt);
    if (boundary === 'stop') run.loop.start(run.policy);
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

it('discards in-flight Kestrel plans and pre-placement history across a CSP reset', async () => {
    const run = setup();
    const { loop, policy, controller, fixture } = run;
    const observation = { ...fixture.observation, context: { ...fixture.observation.context, game: 'ac' } };
    run.input({ observation }, 1000);
    await loop.start(policy, 'random'); await flush();
    expect(loop.drivingAC).toBe(true);
    let finish!: () => void;
    const decide = policy.decideAsync.bind(policy);
    const infer = jest.spyOn(policy, 'decideAsync').mockImplementationOnce(async (...args) => {
        const decision = await decide(...args);
        await new Promise<void>(resolve => { finish = resolve; });
        return decision;
    });
    run.input({ observation: { ...observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    expect(infer).toHaveBeenCalledTimes(1);
    // A paddle release due while neutral is pending must not reapply the old pedals.
    loop.state.action = { ...NEUTRAL, throttle: 0.8, shiftUp: true };
    let acknowledge!: () => void;
    controller.apply.mockImplementationOnce(() => new Promise<void>(resolve => { acknowledge = resolve; }));
    const neutral = loop.suspendForPlacement();
    jest.advanceTimersByTime(100); await flush();
    acknowledge();
    expect(await neutral).toBe(true);
    await flush();
    expect(controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
    const writes = controller.apply.mock.calls.length;
    finish(); await flush();
    jest.advanceTimersByTime(100); await flush();
    expect(controller.apply).toHaveBeenCalledTimes(writes);
    expect(loop.state).toMatchObject({ plan: null, reward: null, mode: 'exploration', source: 'ai' });
    loop.resumeAfterPlacement();
    for (const capturedAt of [1220, 1320]) {
        run.input({ observation: { ...observation, capturedAt, normalizedPosition: 0.85 } }, capturedAt);
        jest.advanceTimersByTime(100); await flush();
        expect(loop.drivingAC).toBe(capturedAt === 1320);
    }
    expect(infer).toHaveBeenCalledTimes(2);
    expect(loop.state.plan).toHaveLength(policy.configuration.actions.planTimesSeconds.length);
    await loop.stop();
});

it('finishes pending inference during physical takeover without sending its controls', async () => {
    const run = setup(true);
    run.loop.setProfilingEnabled(true);
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1);
    run.manual.mockResolvedValue({ action: NEUTRAL, toggleControl: false });
    let finish!: () => void;
    await run.policy.initializeGpu();
    const decision = await run.policy.decideAsync(new DrivingMemory().encode(run.fixture.observation), false);
    jest.spyOn(run.policy, 'decideAsync').mockImplementationOnce(() => new Promise((resolve) => { finish = () => resolve(decision); }));
    await run.loop.start(run.policy); await flush();
    const action = { throttle: 0, brake: 1, steering: -0.6 };
    run.manual.mockResolvedValue({ action, toggleControl: false });
    jest.advanceTimersByTime(50); await flush();
    expect(run.loop.state).toMatchObject({ source: 'manual', action, plan: null });
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining(action));
    const currentAction = { ...action, steering: 0.3 };
    run.manual.mockResolvedValue({ action: currentAction, toggleControl: false });
    jest.advanceTimersByTime(50); await flush();
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining(currentAction));
    const writes = run.controller.apply.mock.calls.length;
    finish(); await flush();
    expect(run.controller.apply).toHaveBeenCalledTimes(writes);
    expect(run.loop.state).toMatchObject({ source: 'manual', action: currentAction, planScore: decision.planScore });
    expect(run.loop.state.plan?.map(({ action }) => action)).toEqual(decision.plan.map(({ action }) => action));
    expect(run.loop.getModelTimingSnapshot()).toMatchObject({ state: 'complete', stages: { inference: 100 } });
    expect(run.loop.getModelTimingSnapshot()?.stages.control).toBeUndefined();
    expect(decision.gpu.released).toBe(true);
    await run.loop.stop();
});

it('drives with human input alone and requires an armed AI before returning control', async () => {
    const run = setup(true);
    const manual = { action: { throttle: 0.6, brake: 0, steering: -0.3 }, toggleControl: true };
    run.manual.mockResolvedValue(manual);
    run.input({ error: 'No camera or telemetry.' }, 1000);
    run.loop.startManual(); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'manual', source: 'manual', action: manual.action });
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining(manual.action));
    expect(() => run.loop.setControlSource('ai')).toThrow(/Run a trained model/);
    expect(run.policy.steps).toBe(0);
    run.input({ observation: run.fixture.observation }, 1100);
    run.loop.start(run.policy); await flush();
    // Starting a model must not steal control, even with the toggle button already held.
    expect(run.loop.state).toMatchObject({ mode: 'evaluation', source: 'manual' });
    run.manual.mockResolvedValue({ ...manual, toggleControl: false });
    jest.advanceTimersByTime(50); await flush();
    run.manual.mockResolvedValue(manual);
    jest.advanceTimersByTime(50); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'evaluation', source: 'ai', action: NEUTRAL });
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(50); await flush();
    expect(run.loop.state.action).not.toEqual(NEUTRAL);
    await run.loop.stop();
});

it('keeps human control through observation loss and resumes planning without learning', async () => {
    const run = setup(true);
    const decide = jest.spyOn(run.policy, 'decideAsync');
    const learn = jest.spyOn(run.policy, 'trainBatchAsync');
    const manual = { action: { throttle: 0.6, brake: 0, steering: 0.1 }, toggleControl: false };
    run.manual.mockResolvedValue(manual);
    run.loop.startManual(); await flush();
    await run.loop.start(run.policy); await flush();
    const before = await run.policy.checkpointAsync();
    const telemetry = { ...run.fixture.observation, measuredAt: 1100, sampleIndex: 2 };
    run.loop.recordTelemetry(telemetry);
    run.input({ error: 'Camera disconnected.', telemetry }, 1100);
    jest.advanceTimersByTime(50); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'evaluation', source: 'manual', action: manual.action, plan: null });
    expect(decide).toHaveBeenCalledTimes(1);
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
    expect(decide.mock.calls.map(([input]) => input.recurrent?.capturedAt)).toEqual([1000, 1200, 1400]);
    expect(run.loop.state.plan).toHaveLength(run.policy.planTimes.length);
    expect(learn).not.toHaveBeenCalled();
    await run.loop.stop();
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
    expect(learn).not.toHaveBeenCalled();
    expect(await run.policy.checkpointAsync()).toEqual(before);
});

it('keeps human output live when background inference fails and retries on the next frame', async () => {
    const run = setup(true);
    const action = { ...NEUTRAL, brake: 0.5, shiftDown: false, shiftUp: false };
    run.manual.mockResolvedValue({ action, toggleControl: false });
    const decide = jest.spyOn(run.policy, 'decideAsync').mockRejectedValueOnce(new Error('Prediction failed.'));
    await run.loop.start(run.policy, 'random'); await flush();
    expect(() => run.loop.setControlSource('ai')).toThrow('Prediction failed.');
    run.manual.mockResolvedValue({ action, toggleControl: true });
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'exploration', source: 'manual', action, plan: null });
    expect(run.loop.state.status).toContain('Prediction failed.');
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(20); await flush();
    expect(decide).toHaveBeenCalledTimes(2);
    expect(run.loop.state.plan).toHaveLength(run.policy.planTimes.length);
    expect(run.loop.state.status).not.toContain('Prediction failed.');
    expect(run.controller.apply.mock.calls).toEqual([[action], [action], [action]]);
    run.loop.setControlSource('ai'); await flush();
    expect(run.loop.state.source).toBe('ai');
    await run.loop.stop();
});

it.each([{ steering: -0.2 }, { throttle: 0.5 }, { brake: 1 }])(
    'accepts takeover from %j on the same tick that AI observations disappear', async (axis) => {
    const run = setup(true);
    run.loop.start(run.policy); await flush();
    const manual = { action: { ...NEUTRAL, ...axis }, toggleControl: false };
    run.manual.mockResolvedValue(manual);
    run.input({ error: 'Telemetry disconnected.' }, 1100);
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state).toMatchObject({ source: 'manual', mode: 'evaluation', action: manual.action });
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining(manual.action));
    expect(run.policy.steps).toBe(0);
    await run.loop.stop();
});

it('revokes the pending AI write while retaining its plan for the human driver', async () => {
    const run = setup(true);
    const manual = { action: { throttle: 0, brake: 1, steering: -0.2 }, toggleControl: false };
    let acknowledge!: () => void;
    run.controller.apply.mockImplementationOnce(() => new Promise<void>((resolve) => { acknowledge = resolve; }));
    run.loop.start(run.policy); await flush();
    expect(acknowledge).toBeDefined();
    run.manual.mockResolvedValue(manual);
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state).toMatchObject({ source: 'manual', action: NEUTRAL, plan: null });
    acknowledge(); await flush();
    expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining(manual.action));
    expect(run.loop.state).toMatchObject({ source: 'manual', action: manual.action });
    expect(run.loop.state.plan).toHaveLength(run.policy.planTimes.length);
    expect(run.policy.steps).toBe(0);
    await run.loop.stop();
});

it('latches a brief physical input while an active AI plan command awaits acknowledgment', async () => {
    const run = setup(true);
    run.manual.mockResolvedValue({ action: NEUTRAL, toggleControl: false });
    await run.loop.start(run.policy); await flush();
    const original = run.loop.state.plan;
    expect(original).not.toBeNull();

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
    expect(run.loop.state.plan).toBe(original);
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

it('routes manual control through vJoy between images without learning', async () => {
    const run = setup(true);
    run.loop.setProfilingEnabled(true);
    const learn = jest.spyOn(run.policy, 'trainBatchAsync');
    const decide = jest.spyOn(run.policy, 'decideAsync');
    const manual = { action: { throttle: 0.8, brake: 0.1, steering: -0.6 }, toggleControl: false };
    const before = (await run.policy.checkpointAsync());
    await run.loop.start(run.policy); await flush();
    const episode = decide.mock.calls[0][0].recurrent?.episode;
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
    expect(decide.mock.calls.map(([input]) => input.recurrent?.capturedAt)).toEqual([1000, 1200, 1300]);
    expect(run.loop.getModelTimingSnapshot()).toMatchObject({ source: 'manual', state: 'complete', capturedAt: 1300 });
    expect(run.loop.getModelTimingSnapshot()?.stages.control).toBeUndefined();
    const plan = run.loop.state.plan;
    run.loop.setControlSource('ai');
    await tick(1300, 1400);
    expect(learn).not.toHaveBeenCalled();
    expect(run.loop.state.source).toBe('ai');
    expect(run.loop.state.plan).toBe(plan);
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(plan![1].action));
    await tick(1500);
    expect(run.loop.state.action).not.toEqual(NEUTRAL);
    expect(decide).toHaveBeenCalledTimes(4);
    const [firstInputAfterReturn] = decide.mock.calls[3];
    expect(decide.mock.calls.every(([input]) => input.recurrent?.episode === episode)).toBe(true);
    expect(firstInputAfterReturn.recurrent?.capturedAt).toBe(1500);
    expect(firstInputAfterReturn.history.map(({ capturedAt }) => capturedAt)).toEqual([1440, 1460, 1480]);
    expect(learn).not.toHaveBeenCalled(); // No mixed-driver transition on return either.
    expect(await run.policy.checkpointAsync()).toEqual(before);
    await run.loop.stop();
});

it.each([false, 'random'] as const)('returns at the step due after neutral acknowledgement without another frame (mode %s)', async (mode) => {
    const run = setup(true);
    const first = await plannedDecision(run), latest = await plannedDecision(run, -1);
    latest.forecastLeadMs = 100;
    if (mode === 'random') latest.explorationGearAt = (elapsed) => elapsed >= 0.3 ? -1 : 1;
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first).mockResolvedValueOnce(latest);
    const learn = jest.spyOn(run.policy, 'trainBatchAsync');
    const manual = { action: { throttle: 0.6, brake: 0, steering: -0.3 }, toggleControl: false };
    run.manual.mockResolvedValue(manual);
    run.loop.startManual(); await flush();
    await run.loop.start(run.policy, mode); await flush();
    expect(run.loop.state.plan?.map(({ action }) => action)).toEqual(first.plan.map(({ action }) => action));
    expect(run.controller.apply.mock.calls.every(([action]) => action.throttle === 0.6 && action.steering === -0.3)).toBe(true);

    let acknowledge!: () => void;
    run.controller.apply.mockImplementationOnce(() => new Promise<void>((resolve) => { acknowledge = resolve; }));
    if (mode === 'random') {
        run.manual.mockResolvedValue({ ...manual, toggleControl: true });
        jest.advanceTimersByTime(20);
    } else run.loop.setControlSource('ai');
    await flush();
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
    const count = run.controller.apply.mock.calls.length;
    const observation = { ...run.fixture.observation, gear: 1, capturedAt: 1100 };
    run.input({ observation }, 1100);
    jest.advanceTimersByTime(100); await flush();
    expect(decide.mock.calls.map(([, explore]) => explore)).toEqual([mode, mode]);
    expect(run.loop.state.plan?.map(({ action }) => action)).toEqual(latest.plan.map(({ action }) => action));
    expect(run.controller.apply).toHaveBeenCalledTimes(count);

    // At 1550 the forecast from 1100 + 100 is halfway between steps 3 and 4.
    run.input({ observation }, 1550);
    acknowledge(); await flush();
    expect(run.loop.state).toMatchObject({ source: 'ai', reward: null, action: { brake: 0, shiftDown: mode === 'random' } });
    expect(run.loop.state.action.throttle).toBeCloseTo(mode === 'random' ? 0.26 : 0.27);
    expect(run.loop.state.action.steering).toBeCloseTo(mode === 'random' ? -0.08 : -0.09);
    expect(run.controller.apply).toHaveBeenLastCalledWith(run.loop.state.action);
    expect(decide).toHaveBeenCalledTimes(2);
    expect(learn).not.toHaveBeenCalled();
    await run.loop.stop();
});

it.each([false, 'random'] as const)('continues timed plan swaps under human control while a newer forecast is pending (mode %s)', async (mode) => {
    const run = setup(true);
    run.policy.configuration.runtime.inferencePlanSwapIntervalSeconds = 0.5;
    const first = await plannedDecision(run), queued = await plannedDecision(run, -1), pending = await plannedDecision(run);
    let finish!: (decision: PolicyDecision) => void;
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(first).mockResolvedValueOnce(queued)
        .mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
    await run.loop.start(run.policy, mode); await flush();
    const original = run.loop.state.plan;
    const action = { throttle: 0, brake: 0.7, steering: -0.4, shiftUp: false, shiftDown: false };
    run.manual.mockResolvedValue({ action, toggleControl: false });
    const tick = async (capturedAt: number, now = capturedAt) => {
        run.input({ observation: { ...run.fixture.observation, capturedAt }, historicalObservations: undefined }, now);
        jest.advanceTimersByTime(20); await flush();
    };
    await tick(1200);
    const writes = run.controller.apply.mock.calls.length;
    await tick(1300);
    expect(decide.mock.calls[2][0].history.map(({ capturedAt }) => capturedAt)).toEqual([980, 1000, 1200]);
    await tick(1300, 1499);
    expect(run.loop.state.plan).toBe(original);
    await tick(1300, 1500);
    const swapped = run.loop.state.plan;
    expect(swapped?.map(({ action }) => action)).toEqual(queued.plan.map(({ action }) => action));
    expect(run.loop.state).toMatchObject({ source: 'manual', action, reward: null });
    expect(run.controller.apply.mock.calls.slice(writes)).toEqual([[action], [action], [action]]);

    await tick(1300, 1700);
    run.loop.setControlSource('ai'); await flush();
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(queued.plan[5].action));
    finish(pending); await flush();
    expect(run.loop.state.plan).toBe(swapped);
    await tick(1300, 2000);
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(pending.plan[7].action));
    expect(decide).toHaveBeenCalledTimes(3);
    await run.loop.stop();
});

it.each(['stop', 'invalid', 'takeover'] as const)('keeps a pending handback from sending AI commands after %s', async (interrupt) => {
    const run = setup(true);
    const decision = await plannedDecision(run);
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    run.manual.mockResolvedValue({ action: { ...NEUTRAL, throttle: 0.6 }, toggleControl: false });
    await run.loop.start(run.policy); await flush();
    expect(run.loop.state.plan).not.toBeNull();
    let acknowledge!: () => void;
    run.controller.apply.mockClear().mockImplementationOnce(() => new Promise<void>((resolve) => { acknowledge = resolve; }));
    run.loop.setControlSource('ai'); await flush();
    const stopped = interrupt === 'stop' ? run.loop.stop() : undefined;
    if (interrupt === 'invalid') run.input({ error: 'Camera disconnected.' }, 1100);
    if (interrupt === 'takeover') run.manual.mockResolvedValue({ action: { ...NEUTRAL, brake: 1 }, toggleControl: false });
    jest.advanceTimersByTime(20); await flush();
    acknowledge(); await flush();
    await stopped;
    if (interrupt === 'takeover') {
        expect(run.loop.state).toMatchObject({ source: 'manual', action: { brake: 1 } });
        expect(run.controller.apply).toHaveBeenLastCalledWith(expect.objectContaining({ brake: 1 }));
    } else expect(run.loop.state).toMatchObject({ source: stopped ? null : 'ai', action: NEUTRAL, plan: null });
    expect(run.controller.apply.mock.calls.every(([action]) => action.throttle === 0 && action.steering === 0)).toBe(true);
    await run.loop.stop();
});

it('reselects the due MPC command on handback and holds it until replanning', async () => {
    const run = setup(true);
    const decision = await plannedDecision(run);
    decision.mpcPlan = true;
    const decide = jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    await run.loop.start(run.policy); await flush();
    run.manual.mockResolvedValue({ action: { ...NEUTRAL, steering: -0.6 }, toggleControl: false });
    run.input({ observation: run.fixture.observation }, 1100);
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state.source).toBe('manual');
    run.input({ observation: run.fixture.observation }, 1450);
    run.loop.setControlSource('ai'); await flush();
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(decision.plan[4].action));
    run.input({ observation: run.fixture.observation }, 1700);
    jest.advanceTimersByTime(20); await flush();
    expect(run.loop.state.action).toMatchObject(drivingControllerAction(decision.plan[4].action));
    expect(decide).toHaveBeenCalledTimes(1);
    await run.loop.stop();
});

it('collects delayed AI observations across repeated handoffs', async () => {
    const run = setup(true);
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1);
    const trainBatch = jest.spyOn(run.policy, 'trainBatchAsync');
    const frame = async (capturedAt: number, time = capturedAt) => {
        const paired = { ...run.fixture.live, receivedAt: capturedAt, sampleIndex: capturedAt,
            currentTelemetry: { ...run.fixture.live.currentTelemetry, Physics_speed_kmh: 100 + capturedAt / 1000 } };
        const input = readDrivingObservation({ ...paired, receivedAt: time },
            { ...run.fixture.vision, capturedAt, telemetry: paired }, run.fixture.circuitMap, 50, time);
        expect(input.error).toBeUndefined();
        run.input(input, time);
        jest.advanceTimersByTime(50); await flush();
        return input.observation!;
    };
    const initial = (await run.policy.checkpointAsync());
    run.loop.start(run.policy); await flush();
    let time = 2000;
    for (const source of ['manual', 'ai', 'manual', 'ai'] as const) {
        run.input({ observation: { ...run.fixture.observation, capturedAt: time } }, time);
        run.loop.setControlSource(source);
        if (source === 'manual') run.manual.mockResolvedValue({ action: { throttle: 0.6, brake: 0, steering: 0.1 }, toggleControl: false });
        await flush();
        const steps = run.policy.steps;
        await frame(time + 100);
        expect(run.policy.steps).toBe(steps); // Never learn across the ownership change.
        if (source === 'manual') {
            for (const [capturedAt, acknowledgedAt] of [[time + 300, time + 1200], [time + 1100, time + 2000],
                [time + 1900, time + 2800], [time + 2900, time + 2900]]) await frame(capturedAt, acknowledgedAt);
            expect(run.policy.steps).toBe(steps);
            expect(trainBatch).not.toHaveBeenCalled();
            expect(run.loop.state).toMatchObject({ mode: 'evaluation', source, reward: null });
            time += 5000;
            continue;
        }
        await frame(time + 300, time + 1200);
        const beforeDelayed = await run.policy.checkpointAsync();
        // An image predating the latest acknowledgement still describes the
        // outgoing plan. Collection must retain it instead of inventing a gap.
        await frame(time + 1100, time + 2000);
        expect(run.loop.state.reward).not.toBeNull();
        await frame(time + 1900, time + 2800);
        expect(run.loop.state).toMatchObject({ mode: 'evaluation', source,
            reward: expect.any(Object) });
        expect(await run.policy.checkpointAsync()).toEqual(beforeDelayed);
        expect(run.controller.apply).toHaveBeenLastCalledWith(run.loop.state.action);
        expect(run.loop.state.action).not.toEqual(NEUTRAL);
        await frame(time + 2900);
        expect(run.policy.steps).toBe(steps);
        time += 5000;
    }
    expect((await run.policy.checkpointAsync())).toEqual(initial);
    expect(trainBatch).not.toHaveBeenCalled();
    await run.loop.stop();
});

it.each([1500, 1501])('only skips a fresh transition beyond the 1.5-second limit (gap=%s ms)', async (gap) => {
    const run = setup();
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1);
    run.loop.start(run.policy); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1000 + gap } }, 1000 + gap);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'evaluation', steps: 0, reward: gap === 1500 ? expect.any(Object) : null });
    await run.loop.stop();
});

it.each((['ai', 'manual'] as const).flatMap((source) =>
    ['session', 'centerline', 'telemetry', 'capture', 'range', 'camera', 'context', 'features'].map((fault) => ({ source, fault }))))(
    'preserves $fault validation across a long gap under $source control', async ({ source, fault }) => {
    const run = setup(true);
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1);
    if (source === 'manual') run.manual.mockResolvedValue({ action: { throttle: 0.5, brake: 0, steering: 0 }, toggleControl: false });
    run.loop.start(run.policy); await flush();
    if (source === 'manual') run.loop.setControlSource(source);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1100 } }, 1100);
    jest.advanceTimersByTime(50); await flush();
    const before = (await run.policy.checkpointAsync());
    const next = trainingFixture(2800, 50, fault === 'centerline' ? { ...circuitMapFixture(), id: 'different' } : run.fixture.circuitMap);
    if (fault === 'session') {
        next.live.sessionGeneration++;
        next.vision.telemetry!.sessionGeneration++;
    }
    if (fault === 'telemetry') next.live.receivedAt = NaN;
    if (fault === 'capture') next.vision.capturedAt = NaN;
    if (fault === 'range') next.vision.telemetry = { ...next.vision.telemetry!,
        currentTelemetry: { ...next.vision.telemetry!.currentTelemetry, Physics_gas: 2 } };
    if (fault === 'camera') delete next.vision.vision;
    const input = readDrivingObservation(next.live, next.vision, next.circuitMap, 50, 2800);
    if (fault === 'context') input.observation!.context = { ...input.observation!.context, car: 'different' };
    if (fault === 'features') input.observation!.features[0] = NaN;
    run.input(input, 2800);
    jest.advanceTimersByTime(50); await flush();
    expect((await run.policy.checkpointAsync())).toEqual(before);
    const expectedAction = source === 'ai' ? NEUTRAL : expect.objectContaining({ throttle: 0.5, brake: 0, steering: 0 });
    expect(run.loop.state).toMatchObject({ mode: 'evaluation', source, action: expectedAction });
    expect(run.loop.state.status).toContain(source === 'ai' ? 'retrying' : 'learning off');
    expect(run.controller.apply).toHaveBeenLastCalledWith(expectedAction);
    expect(() => run.loop.setControlSource('ai')).toThrow();
    expect(run.loop.state.status).toMatch(/session changed|centerline changed|changed during this episode|fresh, running live telemetry|fresh Track Vision|valid ranges|segmentation and (relative )?depth|vision observation|matching model inputs|Invalid policy observation/);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 3000 } }, 3000);
    jest.advanceTimersByTime(50); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'evaluation', source });
    expect(run.loop.state.action).not.toEqual(NEUTRAL);
    expect((await run.policy.checkpointAsync())).toEqual(before);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 3100 } }, 3100);
    jest.advanceTimersByTime(50); await flush();
    expect(run.policy.steps).toBe(before.model.steps);
    await run.loop.stop();
});

it('releases vJoy when physical input disappears, including while AI owns the output', async () => {
    const run = setup(true);
    run.loop.start(run.policy); await flush();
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
    await run.loop.start(run.policy);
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
    run.loop.start(run.policy); await flush();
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

it.each((['manual', 'evaluation'] as const).flatMap((mode) =>
    (['shiftUp', 'shiftDown'] as const).map((key) => ({ mode, key }))))(
    'accepts rapid repeated and alternating human paddles without cooldown in $mode, starting with $key', async ({ mode, key }) => {
    const run = setup(true);
    const pressed = { throttle: 0.4, brake: 0, steering: 0.002, shiftUp: false, shiftDown: false, [key]: true };
    const released = { ...pressed, shiftUp: false, shiftDown: false };
    run.manual.mockResolvedValue({ action: released, toggleControl: false });
    run.loop.startManual(); await flush();
    if (mode !== 'manual') { await run.loop.start(run.policy); await flush(); }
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
    await run.loop.start(run.policy); await flush();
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
    run.loop.start(run.policy); await flush();
    run.controller.apply.mockRejectedValueOnce(new Error('Write failed.'));
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1100 } }, 1100);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.mode).toBe('idle');
    expect(learn).not.toHaveBeenCalled();
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
    run.loop.start(run.policy); await flush();
    run.manual.mockResolvedValue({ action: { throttle: 1, brake: 0, steering: 1 }, toggleControl: false });
    run.loop.setControlSource('ai'); await flush();
    run.input({ observation: { ...run.fixture.observation, session: 'new-session', capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'evaluation', source: 'ai', action: NEUTRAL });
    expect(run.loop.state.status).toContain('Live session changed');
    expect(learn).not.toHaveBeenCalled();
    await run.loop.stop();
});

it('scores each newly captured image once without updating the policy', async () => {
    const run = setup();
    run.loop.start(run.policy);
    await flush();
    jest.advanceTimersByTime(100); await flush();
    expect(run.policy.steps).toBe(0);
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200, normalizedPosition: 0.252 } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    expect(run.policy.steps).toBe(0);
    const reward = run.loop.state.reward!;
    expect(reward.progress).toBeCloseTo(0.025);
    expect(reward.total).toBeCloseTo(0.025 + reward.steeringChange + reward.pedalChange, 6);
    expect(run.loop.state.episodeReward).toBe(reward.total);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.episodeReward).toBe(reward.total);
    await run.loop.stop();
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
    expect(run.loop.state.mode).toBe('idle');
});

it.each([0.248, 0.25])('includes backward or low-speed progress penalties in episode totals (position=%s)', async (normalizedPosition) => {
    const run = setup();
    run.loop.start(run.policy); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200, normalizedPosition,
        speed: normalizedPosition === 0.25 ? 0.5 : run.fixture.observation.speed } }, 1200);
    jest.advanceTimersByTime(200); await flush();
    const reward = run.loop.state.reward!;
    expect(reward.progress).toBeLessThan(0);
    expect(reward.total).toBeCloseTo(reward.progress + reward.steeringChange + reward.pedalChange);
    expect(run.loop.state.episodeReward).toBe(reward.total);
    await run.loop.stop();
});

it.each([40, 80, 120, 160])('scores steering with either pedal independently of the speed gap (speed=%s)', async (speed) => {
    const run = setup();
    const observation = { ...run.fixture.observation, speed };
    run.input({ observation }, 1000);
    run.policy = new DrivingPolicy(run.fixture.observation.context, run.fixture.observation.features.length, () => 0.1);
    run.loop.start(run.policy); await flush();
    let episodeReward = 0;
    const samples = [
        { steering: 0.5, throttle: 0.4, brake: 0, penalty: -0.02 },
        { steering: -0.5, throttle: 0, brake: 0.6, penalty: -0.03 },
        { steering: -0.5, throttle: 0, brake: 0, penalty: 0 },
        { steering: 0, throttle: 0.8, brake: 0, penalty: 0 },
    ];
    for (let index = 0; index < samples.length; index++) {
        const { penalty, ...controls } = samples[index];
        const capturedAt = 1200 + index * 200;
        run.input({ observation: { ...observation, capturedAt, normalizedPosition: 0.252 + index * 0.002, controls } }, capturedAt);
        jest.advanceTimersByTime(200); await flush();
        const reward = run.loop.state.reward!;
        expect(reward.steeringPedal).toBeCloseTo(penalty, 6);
        expect(reward.progress).toBeCloseTo(0.025);
        const total = penalty + 0.025 + reward.steeringChange + reward.pedalChange;
        expect(reward.total).toBeCloseTo(total);
        episodeReward += total;
        expect(run.loop.state.episodeReward).toBeCloseTo(episodeReward);
    }
    await run.loop.stop();
});

it('retries invalid inputs and resumes only from fresh data without losing progress', async () => {
    const run = setup();
    run.loop.start(run.policy); await flush();
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1200 } }, 1200);
    jest.advanceTimersByTime(100); await flush();
    const before = (await run.policy.checkpointAsync());
    const episodeReward = run.loop.state.episodeReward;
    for (const time of [1300, 1400, 5000]) {
        run.input({ error: 'Telemetry disconnected.' }, time);
        jest.advanceTimersByTime(100); await flush();
        expect(run.loop.state).toMatchObject({ mode: 'evaluation', source: 'ai',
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
    expect(run.policy.steps).toBe(before.model.steps);
    expect((await run.policy.checkpointAsync())).toEqual(before);
    await run.loop.stop();
});

it.each(['ai', 'manual'] as const)('handles a lap-position jump under %s control', async (source) => {
    const run = setup(true);
    const manual = { action: { throttle: 0.3, brake: 0, steering: 0.1 }, toggleControl: false };
    if (source === 'manual') {
        run.manual.mockResolvedValue(manual);
        run.loop.startManual(); await flush();
    }
    run.loop.start(run.policy); await flush();
    const before = (await run.policy.checkpointAsync());
    run.input({ observation: { ...run.fixture.observation, capturedAt: 1050, normalizedPosition: 0.5 } }, 1050);
    jest.advanceTimersByTime(50); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'evaluation', source,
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
    expect(run.policy.steps).toBe(0);
    expect((await run.policy.checkpointAsync())).toEqual(before);
    await run.loop.stop();
});

it('does not learn during evaluation, and waits on session changes', async () => {
    const run = setup();
    const before = (await run.policy.checkpointAsync());
    run.loop.start(run.policy); await flush();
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
    run.loop.start(run.policy); await flush();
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
        : { mode: 'evaluation', source: 'manual', action: manual.action });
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
    run.loop.start(run.policy);
    await flush();
    const stopped = run.loop.stop();
    acknowledge(); await flush();
    await stopped;
    expect(run.loop.state.mode).toBe('idle');
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
    expect(run.policy.steps).toBe(0);
});

it('starts and continues without position-model output', async () => {
    const run = setup();
    const { circuitMap } = run.fixture;
    const observationAt = (capturedAt: number) => {
        const { live, vision } = trainingFixture(capturedAt, 50, circuitMap);
        live.currentTelemetry.Graphics_normalized_car_position = 0.25 + (capturedAt - 1000) / 100000;
        delete vision.position;
        return readDrivingObservation(live, vision, circuitMap, 50, capturedAt);
    };
    run.input(observationAt(1000), 1000);
    await run.loop.start(run.policy); await flush();
    for (const capturedAt of [1200, 1400]) {
        run.input(observationAt(capturedAt), capturedAt);
        jest.advanceTimersByTime(100); await flush();
        expect(run.loop.state.mode).toBe('evaluation');
        expect(run.loop.state.reward?.progress).toBeCloseTo(0.025);
        expect(run.loop.state.reward?.steeringPedal).toBe(0);
        expect(run.controller.apply).toHaveBeenLastCalledWith(run.loop.state.action);
        expect(run.loop.state.action).not.toEqual(NEUTRAL);
    }
    expect(run.policy.steps).toBe(0);
    await run.loop.stop();
});

it('stops cleanly on hardware failure', async () => {
    const run = setup();
    run.controller.apply.mockRejectedValue(new Error('Driver disconnected.'));
    run.loop.start(run.policy); await flush();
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
    await run.loop.start(run.policy); await flush();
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
    await run.loop.start(run.policy); await flush();
    expect(run.loop.state.action).toMatchObject({ shiftUp: false, shiftDown: false });

    for (const [measuredAt, gear] of [[1100, 0], [1120, 0], [1200, 5], [1220, 3], [1240, 2], [1260, 1]]) {
        run.input({ observation, telemetry: { ...observation, measuredAt, gear } }, measuredAt);
        jest.advanceTimersByTime(20); await flush();
        expect(run.loop.state.action).toMatchObject({ shiftUp: false, shiftDown: false });
    }
    expect(run.loop.state.plan?.[0].action.gear).toBe(1);
    await run.loop.stop();
});

it('pulses down from fourth to reverse, ignoring transient neutral between forward gears', async () => {
    const run = setup();
    const observation = { ...run.fixture.observation, gear: 4 };
    const decision = await plannedDecision(run);
    decision.plan.forEach(({ action }) => { action.gear = -1; });
    jest.spyOn(run.policy, 'decideAsync').mockResolvedValueOnce(decision);
    run.input({ observation }, 1000);
    await run.loop.start(run.policy); await flush();
    expect(run.loop.state.action).toMatchObject({ shiftUp: false, shiftDown: true });
    for (const [measuredAt, gear, shiftDown] of [
        [1100, 0, false], [1120, 0, false], [1140, 3, true],
        [1240, 0, false], [1260, 2, true], [1360, 0, false], [1380, 1, true],
        [1480, 0, false], [1500, 0, true], [1600, -1, false], [1620, -1, false],
    ] as const) {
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
    await run.loop.start(run.policy); await flush();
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
    run.loop.start(run.policy); await flush();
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
    run.loop.start(run.policy); await flush();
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

it('uses the action’s original penalty percentage when moving from aggressive to cautious', async () => {
    const run = setup();
    const { observation, circuitMap } = run.fixture;
    const withAggression = (aggression: number, capturedAt: number, position: number) => {
        const { live, vision } = trainingFixture(capturedAt, aggression, circuitMap);
        Object.assign(live.currentTelemetry, { Graphics_normalized_car_position: position,
            Physics_gas: 0, Physics_brake: 1, Physics_steer_angle: -0.5 });
        return readDrivingObservation(live, vision, circuitMap, aggression, capturedAt).observation!;
    };
    run.policy = new DrivingPolicy(observation.context, observation.features.length, () => 0.1);
    const before = (await run.policy.checkpointAsync());
    const learn = jest.spyOn(run.policy, 'trainBatchAsync');
    const decide = jest.spyOn(run.policy, 'decideAsync');
    run.input({ observation: withAggression(0, 1000, 0.25) }, 1000);
    let acknowledge!: () => void;
    run.controller.apply.mockImplementationOnce(() => new Promise<void>((resolve) => { acknowledge = resolve; }));
    run.loop.start(run.policy);
    await flush();
    const sent = run.controller.apply.mock.calls[0][0];
    expect(sent).toMatchObject(drivingControllerAction((await decide.mock.results[0].value).plan[0].action));
    expect(sent.brake).not.toBe(1); // Measured controls never replace policy commands.
    run.input({ observation: withAggression(100, 1000, 0.25) }, 1100);
    acknowledge(); await flush();
    jest.advanceTimersByTime(100); await flush();
    expect(learn).not.toHaveBeenCalled();
    const next = withAggression(100, 1200, 0.252);
    run.input({ observation: next }, 1200);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.reward!.steeringPedal).toBe(0);
    expect(next.features.slice(-1)).toEqual([1]);
    expect(decide).toHaveBeenLastCalledWith(new DrivingMemory().encode(next, recentHistory(next)), false,
        expect.anything(), { throttleLimited: false, currentGear: observation.gear });
    expect(learn).not.toHaveBeenCalled();
    expect((await run.policy.checkpointAsync())).toEqual(before);
    const last = withAggression(100, 1400, 0.254);
    run.input({ observation: last }, 1400);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.reward!.steeringPedal).toBeCloseTo(-0.1);
    expect(run.policy.steps).toBe(0);
    expect((await run.policy.checkpointAsync())).toEqual(before);
    await run.loop.stop();
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
});

it('holds neutral without lap progress and resumes inference once the centerline can be sampled', async () => {
    const run = setup();
    const decide = jest.spyOn(run.policy, 'decideAsync');
    await run.loop.start(run.policy); await flush();
    const { live, vision, circuitMap } = trainingFixture(1200);
    vision.telemetry = { ...live, currentTelemetry: { ...live.currentTelemetry, Graphics_normalized_car_position: undefined } };
    run.input(readDrivingObservation(live, vision, circuitMap, 50, 1200), 1200);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state).toMatchObject({ source: 'ai', reward: null, action: NEUTRAL });
    expect(decide).toHaveBeenCalledTimes(1);
    run.input({ observation: trainingFixture(1400, 50, circuitMap).observation }, 1400);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state).toMatchObject({ source: 'ai', reward: null });
    expect(decide).toHaveBeenCalledTimes(2);
    await run.loop.stop();
});

it('waits for both the image and measured pedals to follow acknowledgement', async () => {
    const run = setup();
    run.loop.start(run.policy); await flush();
    const freshImage = { ...run.fixture.observation, capturedAt: 1200, normalizedPosition: 0.252 };
    run.input({ observation: freshImage }, 1200, 1000);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.reward).toBeNull();
    run.input({ observation: freshImage }, 1300, 1200);
    jest.advanceTimersByTime(100); await flush();
    const reward = run.loop.state.reward;
    expect(reward).not.toBeNull();
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.reward).toBe(reward);
    await run.loop.stop();
});

it('waits with neutral controls on a centerline change before reusing an image', async () => {
    const run = setup();
    run.loop.start(run.policy); await flush();
    const changed = trainingFixture(1000, 50, { ...run.fixture.circuitMap, id: 'different' });
    run.input({ observation: { ...run.fixture.observation, centerlineKey: changed.observation.centerlineKey } }, 1000);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state).toMatchObject({ mode: 'evaluation', action: NEUTRAL });
    expect(run.loop.state.status).toMatch(/centerline changed/);
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
    expect(run.policy.steps).toBe(0);
    await run.loop.stop();
});

it('blocks starting but waits during an active episode when the centerline is unavailable', async () => {
    const run = setup();
    const missing = readDrivingObservation(run.fixture.live, run.fixture.vision, null, 50, 1000);
    run.input(missing, 1000);
    await expect(run.loop.start(run.policy)).rejects.toThrow(/centerline/i);
    expect(run.controller.apply).not.toHaveBeenCalled();
    run.input({ observation: run.fixture.observation }, 1000);
    run.loop.start(run.policy); await flush();
    run.input(missing, 1200);
    jest.advanceTimersByTime(100); await flush();
    expect(run.loop.state.mode).toBe('evaluation');
    expect(run.loop.state.status).toContain('retrying');
    expect(run.policy.steps).toBe(0);
    expect(run.controller.apply).toHaveBeenLastCalledWith(NEUTRAL);
    await run.loop.stop();
});
