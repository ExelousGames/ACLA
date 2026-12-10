import { DrivingPolicy, readTrainingDocument } from './driving-policy';
import { DrivingGpuModel } from './driving-gpu-model';
import { mockDrivingGpu } from './driving-gpu-test-model';
import { DrivingMemory } from './driving-memory';
import { DrivingDynamicsModel } from './driving-mpc';
import { circuitMapFixture, trainingFixture } from './training-fixtures';
import { cloneConfig, DRIVING_GEAR_COUNT, DRIVING_FORWARD_TARGET, DRIVING_MIN_GEAR, drivingGearIndex } from './driving-model-config';
import { readDrivingObservation } from './driving-observation';
import { encodeDrivingPlanState, type DrivingPlanState } from './driving-plan-state';

beforeEach(() => { mockDrivingGpu(); });
afterEach(() => { jest.restoreAllMocks(); });

function setup(draw: number | (() => number) = 0.7, learning: Partial<ReturnType<typeof cloneConfig>['learning']> = {}) {
    const { observation } = trainingFixture(), config = cloneConfig();
    Object.assign(config.learning, { explorationMode: 'random' }, learning);
    config.network.hiddenUnits = 3;
    return { observation, input: new DrivingMemory(config).encode(observation),
        policy: new DrivingPolicy(observation.context, observation.features.length, typeof draw === 'number' ? () => draw : draw, config) };
}
const gears = { max: DRIVING_FORWARD_TARGET };
const reverseOnly = [1, ...Array(DRIVING_GEAR_COUNT - 1).fill(0)];
const action = { pedal: -0.1, steering: -0.3, gear: 1 };
const planState = (step: number): DrivingPlanState => ({ speedKmh: 75 + step, localVelocity: [-2 - step / 10, 20 + step / 5, 0.2 - step / 10] });
const demonstration = { action, ...planState(0) };
const explorationFrequencies = (frequency: number) => ({ pedalExplorationUpdateHz: frequency,
    steeringExplorationUpdateHz: frequency, gearExplorationUpdateHz: frequency });

it('requires GPU initialization for every prediction and learning entry point', async () => {
    const { policy, input } = setup();
    await expect(policy.decideAsync(input, false)).rejects.toThrow(/Initialize.*GPU/);
    await expect(policy.predictRecordedPlanAsync(input)).rejects.toThrow(/Initialize.*GPU/);
    await expect(policy.learnAsync({} as any, 1, input, 0.2, [])).rejects.toThrow(/Initialize.*GPU/);
    await expect(policy.learnDemonstrationAsync(input, demonstration)).rejects.toThrow(/Initialize.*GPU/);
    await expect(policy.learnPlannedActionsAsync(input, [])).rejects.toThrow(/Initialize.*GPU/);
    await expect(policy.pretrainRecordedCriticsAsync([{ input, action, reward: 1, elapsedSeconds: 0.2 }], () => true))
        .rejects.toThrow(/Initialize.*GPU/);
    await expect(policy.trainRecordedSacAsync([{ input, action, reward: 1, elapsedSeconds: 0.2 }], () => true))
        .rejects.toThrow(/Initialize.*GPU/);
    const train = jest.fn(async () => undefined);
    await expect(policy.trainBatchAsync(train)).rejects.toThrow(/Initialize.*GPU/);
    expect(train).not.toHaveBeenCalled();
    expect(policy.steps).toBe(0);
    for (const retired of ['decide', 'learn', 'learnDemonstration', 'learnPlannedActions', 'lstm', 'cameraEncoder']) {
        expect(policy).not.toHaveProperty(retired);
    }
});

it('pretrains both SAC critics on recorded controls and persists a separate sample count', async () => {
    const { policy, input } = setup(), before = policy.checkpoint();
    await policy.initializeGpu();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    const endpoint = { input, action: { ...action, gear: -1 } };
    const terminal = { ...endpoint, reward: -1, elapsedSeconds: 0.1 };
    const bootstrapped = { input, action, reward: 0.5, elapsedSeconds: 0.2, next: endpoint };
    await expect(policy.pretrainRecordedCriticsAsync([bootstrapped, terminal], () => true)).resolves.toBe(true);
    expect(gpu.learnRecordedCriticTransition).toHaveBeenNthCalledWith(1, bootstrapped);
    expect(gpu.learnRecordedCriticTransition).toHaveBeenNthCalledWith(2, terminal);
    expect(gpu.endSequence).toHaveBeenCalledWith(true);

    const after = await policy.checkpointAsync();
    const { criticPretrainingSteps, sac: { criticWeights, targetCriticWeights, ...fixedSac }, ...fixedModel } = after.model;
    const { sac: { criticWeights: initialCritics, targetCriticWeights: initialTargets, ...initialFixedSac }, ...initialFixedModel } = before.model;
    expect(criticPretrainingSteps).toBe(2);
    expect(fixedModel).toEqual(initialFixedModel);
    expect(fixedSac).toEqual(initialFixedSac);
    criticWeights.forEach((row, i) => expect(row).not.toEqual(initialCritics[i]));
    targetCriticWeights.forEach((row, i) => expect(row).not.toEqual(initialTargets[i]));
    expect(readTrainingDocument(JSON.parse(JSON.stringify(after)))).toEqual(after);
    expect(DrivingPolicy.restore(before).criticPretrainingSteps).toBe(0);
});

it('discards all recorded critic gradients if a batch is interrupted or invalid', async () => {
    const { policy, input } = setup(), before = policy.checkpoint();
    await policy.initializeGpu();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    const sample = { input, action, reward: 1, elapsedSeconds: 0.2 };
    let checks = 0;
    await expect(policy.pretrainRecordedCriticsAsync([sample], () => ++checks < 3)).resolves.toBe(false);
    expect(gpu.learnRecordedCriticTransition).toHaveBeenCalledTimes(1);
    expect(gpu.endSequence).toHaveBeenLastCalledWith(false);
    await expect(policy.pretrainRecordedCriticsAsync([sample, { ...sample, reward: Infinity }], () => true))
        .rejects.toThrow(/Invalid recorded critic transition/);
    expect(gpu.endSequence).toHaveBeenLastCalledWith(false);
    expect(await policy.checkpointAsync()).toEqual(before);
});

it('commits recorded SAC actor and critic learning together and discards canceled or invalid batches', async () => {
    const { policy, input } = setup(), before = policy.checkpoint();
    await policy.initializeGpu();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    const sample = { input, action, reward: 1, elapsedSeconds: 0.2 };
    const next = { input, action: { ...action, gear: -1 } };
    const nonterminal = { ...sample, next };
    let checks = 0;

    await expect(policy.trainRecordedSacAsync([sample], () => ++checks < 3)).resolves.toBe(false);
    expect(gpu.endSequence).toHaveBeenLastCalledWith(false);
    await expect(policy.trainRecordedSacAsync([sample, { ...sample, reward: Infinity }], () => true))
        .rejects.toThrow(/Invalid recorded SAC transition/);
    expect(gpu.endSequence).toHaveBeenLastCalledWith(false);
    expect(await policy.checkpointAsync()).toEqual(before);

    jest.mocked(gpu.learnRecordedSacTransition).mockClear();
    await expect(policy.trainRecordedSacAsync([nonterminal, sample], () => true)).resolves.toBe(true);
    expect(gpu.learnRecordedSacTransition).toHaveBeenCalledTimes(2);
    expect(gpu.learnRecordedSacTransition).toHaveBeenNthCalledWith(1, nonterminal);
    expect(gpu.learnRecordedSacTransition).toHaveBeenNthCalledWith(2, sample);
    expect(gpu.endSequence).toHaveBeenLastCalledWith(true);
    expect(gpu.learnRecordedCriticTransition).not.toHaveBeenCalled();
    const after = await policy.checkpointAsync();
    expect(after.model.steps).toBe(2);
    expect(after.model.criticPretrainingSteps).toBeUndefined();
    expect(after.model.outputWeights).not.toEqual(before.model.outputWeights);
    expect(after.model.sac.logStds).not.toEqual(before.model.sac.logStds);
    expect(after.model.sac.criticWeights).not.toEqual(before.model.sac.criticWeights);
    expect(after.model.sac.targetCriticWeights).not.toEqual(before.model.sac.targetCriticWeights);
    expect(readTrainingDocument(JSON.parse(JSON.stringify(after)))).toEqual(after);
});

it('persists recorded dynamics updates without initializing or changing SAC', async () => {
    const { policy, input } = setup(), before = policy.checkpoint();
    const encoded = policy.encodeDynamicsObservation(input)!;
    const transition = { input: encoded, next: encoded, action, reward: 0.5, elapsedSeconds: 0.1 };
    let checks = 0;
    await expect(policy.trainRecordedDynamicsAsync([transition], () => ++checks < 3)).resolves.toBe(false);
    expect(await policy.checkpointAsync()).toEqual(before);

    await expect(policy.trainRecordedDynamicsAsync([transition, transition], () => true)).resolves.toBe(true);
    expect(DrivingGpuModel.create).not.toHaveBeenCalled();
    const after = await policy.checkpointAsync();
    const { dynamics, ...fixedModel } = after.model;
    expect(fixedModel).toEqual(before.model);
    expect(dynamics?.steps).toBe(2);
    expect(dynamics?.outputWeights.some((row) => row.some((weight) => weight !== 0))).toBe(true);
    expect(readTrainingDocument(JSON.parse(JSON.stringify(after)))).toEqual(after);
    expect(() => DrivingPolicy.restore({ ...after, model: { ...after.model, dynamics: { ...dynamics, steps: -1 } } }))
        .toThrow(/dynamics checkpoint/);
});

it('uploads initialized weights once and releases the CPU seed after GPU initialization', async () => {
    const { policy } = setup(), seed = policy.checkpoint();
    await Promise.all([policy.initializeGpu(), policy.initializeGpu()]);
    expect(DrivingGpuModel.create).toHaveBeenCalledTimes(1);
    expect(DrivingGpuModel.create).toHaveBeenCalledWith(policy.configuration, seed.model);
    expect(policy).toHaveProperty('initialWeights', undefined);
    expect(() => policy.checkpoint()).toThrow(/awaited/);
    expect(await policy.checkpointAsync()).toEqual(seed);
});

it('decodes held-out future predictions without changing training weights, steps or exploration', async () => {
    const { policy, input } = setup();
    const initial = policy.checkpoint();
    await policy.initializeGpu();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    const reset = jest.spyOn(policy, 'resetExploration');
    const gearLogits = Array.from({ length: DRIVING_GEAR_COUNT }, (_, index) => index === drivingGearIndex(-1) ? 2 : 0);
    jest.mocked(gpu.predictRecorded).mockResolvedValueOnce(Float32Array.from([
        ...policy.planTimes.flatMap((_, step) => [Math.atanh(-0.5), Math.atanh(0.3), ...gearLogits,
            ...encodeDrivingPlanState(policy.configuration, planState(step))]), 0,
    ]));

    const plan = await policy.predictRecordedPlanAsync(input);
    expect(plan.map(({ timeSeconds }) => timeSeconds)).toEqual(Array.from({ length: 51 }, (_, step) => (step + 1) / 10));
    plan.forEach(({ action, speedKmh, localVelocity }, step) => {
        expect(action.pedal).toBeCloseTo(-0.5);
        expect(action.steering).toBeCloseTo(0.3);
        expect(action.gear).toBe(-1);
        expect(speedKmh).toBeCloseTo(planState(step).speedKmh, 4);
        expect(localVelocity).toHaveLength(3);
        localVelocity.forEach((value, axis) => expect(value).toBeCloseTo(planState(step).localVelocity[axis], 4));
    });
    expect(gpu.predictRecorded).toHaveBeenCalledWith(input);
    expect(gpu.forward).not.toHaveBeenCalled();
    expect(reset).not.toHaveBeenCalled();
    expect(await policy.checkpointAsync()).toEqual(initial);
    policy.dispose();
});

it.each([[20, 0.1], [200, 0.2]])('starts recorded forecasts one replay interval ahead with a %i ms live interval', (interval, lead) => {
    const { observation } = trainingFixture();
    const config = cloneConfig();
    config.runtime.controlIntervalMs = interval;
    config.actions.planTimesSeconds = [0, 0.1, 0.5];
    const policy = new DrivingPolicy(observation.context, observation.features.length, () => 0.7, config);
    expect(policy.planTimes).toEqual([0, 0.1, 0.5]);
    expect(policy.recordedForecastTimes).toHaveLength(3);
    policy.recordedForecastTimes.forEach((time, step) => expect(time).toBeCloseTo(policy.planTimes[step] + lead));
    policy.dispose();
});

it('creates and restores 51 action slots spanning five seconds at 100 ms intervals', async () => {
    const { policy, input } = setup();
    const checkpoint = policy.checkpoint();
    expect(checkpoint.configuration.actions.planTimesSeconds).toEqual(Array.from({ length: 51 }, (_, step) => step / 10));
    expect(checkpoint.model.outputWeights).toHaveLength(51 * (2 + DRIVING_GEAR_COUNT + 4) + 1);
    const restored = DrivingPolicy.restore(JSON.parse(JSON.stringify(checkpoint)));
    await restored.initializeGpu();
    const decision = await restored.decideAsync(input, false);
    expect(decision.plan.map(({ timeSeconds }) => timeSeconds)).toEqual(Array.from({ length: 51 }, (_, step) => step / 10));
    expect(Number.isFinite(decision.value)).toBe(true);
    restored.releaseDecision(decision);
    restored.dispose();
    policy.dispose();
});

it('rejects checkpoints with retired maneuver experience', () => {
    const { observation, policy } = setup();
    const checkpoint = policy.checkpoint();
    const legacy = { ...checkpoint, model: { ...checkpoint.model, maneuverExperience: [{
        carTrack: JSON.stringify([observation.context.car, observation.context.map]), blocked: false,
        features: Array(15).fill(0), name: 'baseline', score: 1.4,
    }] } };

    expect(() => readTrainingDocument(legacy)).toThrow(/checkpoint/);
    policy.dispose();
});

it('fails without a GPU and permits an explicit initialization retry', async () => {
    const { policy, input } = setup();
    jest.mocked(DrivingGpuModel.create).mockRejectedValueOnce(new Error('Hardware GPU unavailable'));
    await expect(policy.initializeGpu()).rejects.toThrow('Hardware GPU unavailable');
    await expect(policy.decideAsync(input, false)).rejects.toThrow(/Initialize/);
    await policy.initializeGpu();
    await expect(policy.decideAsync(input, false)).resolves.toHaveProperty('gpu');
});

it.each([0.1, 0.7, 0.95])('decodes GPU outputs, samples controls and preserves execution masks (draw=%s)', async (draw) => {
    const { policy, input } = setup(draw);
    await policy.initializeGpu();
    const decision = await policy.decideAsync(input, true, { max: DRIVING_MIN_GEAR });
    expect(decision.input).toBe(input);
    expect(decision.plan.map((step) => step.timeSeconds)).toEqual(policy.planTimes);
    expect(decision.plan[0].gearProbabilities).toEqual(reverseOnly);
    expect(decision.plan[0].gears).toEqual({ max: DRIVING_MIN_GEAR });
    expect(decision.plan[0].action.gear).toBe(DRIVING_MIN_GEAR);
    decision.plan.forEach(({ means, latent }) => expect(latent).not.toEqual(means));
    decision.plan.forEach(({ action: result }) => {
        expect(Math.abs(result.pedal)).toBeLessThanOrEqual(1);
        expect(Math.abs(result.steering)).toBeLessThanOrEqual(1);
        expect(result.gear).toBe(DRIVING_MIN_GEAR);
    });
    expect(decision).not.toHaveProperty('sequence');
    policy.releaseDecision(decision);
    expect(decision.gpu.released).toBe(true);
});

it.each([-100, -0.7, 0, 0.4, 100])(
    'decodes the signed pedal output for every plan slot (latent=%s)', async (pedalLatent) => {
    const { policy, input } = setup();
    await policy.initializeGpu();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    const prediction = await gpu.forward(input);
    const gearLogits = Array.from({ length: DRIVING_GEAR_COUNT }, (_, index) => index === drivingGearIndex(1) ? 4 : 0);
    prediction.outputs = [...policy.planTimes.flatMap((_, step) => [pedalLatent, Math.atanh(-0.3), ...gearLogits,
        ...encodeDrivingPlanState(policy.configuration, planState(step))]), 0.75];
    jest.mocked(gpu.forward).mockResolvedValueOnce(prediction);
    const decision = await policy.decideAsync(input, false);
    expect(decision.value).toBe(0.75);
    decision.plan.forEach(({ action: result, means, latent, speedKmh, localVelocity }, step) => {
        expect(result.pedal).toBe(Math.tanh(pedalLatent));
        expect(result.steering).toBeCloseTo(-0.3);
        expect(result.gear).toBe(1);
        expect(means).toEqual([pedalLatent, Math.atanh(-0.3)]);
        expect(latent).toEqual(means);
        expect(speedKmh).toBeCloseTo(planState(step).speedKmh);
        expect(localVelocity).toHaveLength(3);
        localVelocity.forEach((value, axis) => expect(value).toBeCloseTo(planState(step).localVelocity[axis]));
    });
    policy.releaseDecision(decision);
});

it.each([-1, 1])('predicts and learns direction %s', async (gear) => {
    const { policy, input } = setup();
    await policy.initializeGpu();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    const prediction = await gpu.forward(input);
    const logits = Array(DRIVING_GEAR_COUNT).fill(0);
    logits[drivingGearIndex(gear)] = 4;
    prediction.outputs = [...policy.planTimes.flatMap(() => [0, 0, ...logits, 0, 0, 0, 0]), 0];
    jest.mocked(gpu.forward).mockResolvedValueOnce(prediction);
    const decision = await policy.decideAsync(input, false);
    expect(decision.plan.every((step) => step.action.gear === gear)).toBe(true);
    expect(decision.plan[0].gearProbabilities).toHaveLength(2);
    await policy.learnDemonstrationAsync(input, { ...demonstration, action: decision.plan[0].action });
    expect(gpu.learnTargets).toHaveBeenCalledWith(input, [{ ...demonstration, step: 0, action: { pedal: 0, steering: 0, gear } }], 'standard');
    policy.releaseDecision(decision);
});

it('explores each control independently while keeping fresh-model movements small and favoring forward', async () => {
    let seed = 42;
    let now = 1000;
    jest.spyOn(Date, 'now').mockImplementation(() => now);
    const random = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
    const { policy, input } = setup(random);
    await policy.initializeGpu();
    // Keep the exploration test independent of the number of initialized critic weights.
    seed = 42;
    const pedal: number[] = [], steering: number[] = [], choices = Array(DRIVING_GEAR_COUNT).fill(0);
    for (let i = 0; i < 300; i++) {
        const decision = await policy.decideAsync(input, true);
        for (const { action } of decision.plan) {
            pedal.push(action.pedal);
            steering.push(action.steering);
            choices[drivingGearIndex(action.gear)]++;
        }
        policy.releaseDecision(decision);
        now += 5100;
    }
    for (const axis of [pedal, steering]) {
        const rms = Math.sqrt(axis.reduce((sum, value) => sum + value * value, 0) / axis.length);
        const changes = axis.slice(1).map((value, i) => value - axis[i]);
        const movement = Math.sqrt(changes.reduce((sum, value) => sum + value * value, 0) / changes.length);
        expect(rms).toBeGreaterThan(0.04);
        expect(rms).toBeLessThan(0.06);
        expect(movement).toBeLessThan(0.09);
        expect(axis.some((value) => value > 0)).toBe(true);
        expect(axis.some((value) => value < 0)).toBe(true);
    }
    const average = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;
    const pedalMean = average(pedal), steeringMean = average(steering);
    const covariance = average(pedal.map((value, i) => (value - pedalMean) * (steering[i] - steeringMean)));
    const variance = (values: number[], mean: number) => average(values.map((value) => (value - mean) ** 2));
    expect(Math.abs(covariance / Math.sqrt(variance(pedal, pedalMean) * variance(steering, steeringMean)))).toBeLessThan(0.05);
    expect(choices[drivingGearIndex(1)] / pedal.length).toBeGreaterThan(0.8);
    expect(choices.every((count) => count > 0)).toBe(true);
    policy.dispose();
});

it.each([0.1, 2.5, 10])('shares smooth analog exploration at %s Hz across overlapping plans', async (frequency) => {
    const clock = jest.spyOn(Date, 'now').mockReturnValue(1000);
    let seed = 42;
    const random = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
    const { policy, input } = setup(random, explorationFrequencies(frequency));
    await policy.initializeGpu();
    const first = await policy.decideAsync(input, true);
    clock.mockReturnValue(1100);
    const replacement = await policy.decideAsync(input, true);
    replacement.plan.slice(0, -1).forEach((step, i) => {
        step.latent.forEach((value, axis) => expect(value).toBeCloseTo(first.plan[i + 1].latent[axis], 10));
        expect(step.variances).toEqual(first.plan[i + 1].variances);
    });
    [first, replacement].forEach((decision) => policy.releaseDecision(decision));
    policy.dispose();
});

it('holds a sampled gear target through each plan interval and starts with a fresh draw on replacement', async () => {
    const clock = jest.spyOn(Date, 'now').mockReturnValue(1000);
    let draw = 0.001;
    const { policy, input } = setup(() => draw, { gearExplorationUpdateHz: 2.5 });
    await policy.initializeGpu();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    const outputs = [...policy.planTimes.flatMap((_, step) => {
        const logits = new Array(DRIVING_GEAR_COUNT).fill(0);
        if (step > 0) logits[drivingGearIndex(step === 4 ? -1 : 1)] = 8;
        return [0, 0, ...logits, 0, 0, 0, 0];
    }), 0];
    const firstPrediction = await gpu.forward(input);
    const replacementPrediction = await gpu.forward(input);
    jest.mocked(gpu.forward)
        .mockResolvedValueOnce({ ...firstPrediction, outputs })
        .mockResolvedValueOnce({ ...replacementPrediction, outputs });

    const first = await policy.decideAsync(input, true);
    draw = 0.999;
    clock.mockReturnValue(1200);
    const replacement = await policy.decideAsync(input, true);

    expect(first.plan.slice(0, 5).map(({ action }) => action.gear)).toEqual([-1, -1, -1, -1, -1]);
    expect(replacement.plan.slice(0, 5).map(({ action }) => action.gear)).toEqual([1, 1, 1, 1, -1]);
    expect(replacement.plan[1].gearProbabilities[drivingGearIndex(1)]).toBeGreaterThan(0.99);
    expect(replacement.plan[0].latent).toEqual(first.plan[2].latent);
    policy.releaseDecision(first); policy.releaseDecision(replacement); policy.dispose();
});

it.each(['pedalExplorationUpdateHz', 'steeringExplorationUpdateHz', 'gearExplorationUpdateHz'] as const)
('respects the selected control refresh frequency: %s', async (key) => {
    jest.spyOn(Date, 'now').mockReturnValue(1000);
    const baseline = setup(0.98, explorationFrequencies(0.1));
    const adjusted = setup(0.98, { ...explorationFrequencies(0.1), [key]: 2.5 });
    await baseline.policy.initializeGpu();
    await adjusted.policy.initializeGpu();
    const first = await baseline.policy.decideAsync(baseline.input, true);
    const changed = await adjusted.policy.decideAsync(adjusted.input, true);
    const changedControl = ['pedalExplorationUpdateHz', 'steeringExplorationUpdateHz', 'gearExplorationUpdateHz'].indexOf(key);
    changed.plan[2].latent.forEach((value, axis) => {
        if (axis === changedControl) expect(value).not.toBe(first.plan[2].latent[axis]);
        else expect(value).toBe(first.plan[2].latent[axis]);
    });
    baseline.policy.releaseDecision(first); adjusted.policy.releaseDecision(changed);
    baseline.policy.dispose(); adjusted.policy.dispose();
});

it('updates predictions and gear availability while retaining overlapping analog exploration', async () => {
    const clock = jest.spyOn(Date, 'now').mockReturnValue(1000);
    const { policy, input } = setup(0.98, explorationFrequencies(1));
    const seed = policy.checkpoint();
    await policy.initializeGpu();
    const first = await policy.decideAsync(input, true);
    expect(first.plan[0].action.gear).toBe(1);
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    const outputs = seed.model.outputWeights.map((row) => row[policy.configuration.network.hiddenUnits]);
    outputs.splice(0, 2, 0.4, -0.3);
    jest.mocked(gpu.forward).mockResolvedValueOnce({ pass: { released: false } as any, outputs, logStds: seed.model.sac.logStds });
    clock.mockReturnValue(1100);
    const next = await policy.decideAsync(input, true, { max: -1 });
    expect(next.plan[0].means).toEqual([0.4, -0.3]);
    next.plan[0].latent.forEach((value, axis) => expect(value - next.plan[0].means[axis])
        .toBeCloseTo(first.plan[1].latent[axis] - first.plan[1].means[axis], 10));
    expect(next.plan[0].action.pedal).not.toBe(first.plan[0].action.pedal);
    expect(next.plan[0].action.gear).toBe(-1);
    expect(next.plan[0].gearProbabilities).toEqual(reverseOnly);
    policy.releaseDecision(first); policy.releaseDecision(next); policy.dispose();
});

it('uses no random exploration during evaluation and starts fresh when training resumes', async () => {
    const clock = jest.spyOn(Date, 'now').mockReturnValue(1000);
    const random = jest.fn(() => 0.98);
    const { policy, input } = setup(random, explorationFrequencies(1));
    await policy.initializeGpu();
    const first = await policy.decideAsync(input, true);
    random.mockClear().mockReturnValue(0.5);
    clock.mockReturnValue(1100);
    const evaluation = await policy.decideAsync(input, false);
    evaluation.plan.forEach((step) => expect(step.latent).toEqual(step.means));
    expect(random).not.toHaveBeenCalled();
    clock.mockReturnValue(1200);
    const resumed = await policy.decideAsync(input, true);
    expect(resumed.plan[0].latent).not.toEqual(first.plan[0].latent);
    expect(resumed.plan[0].action.gear).toBe(1);
    [first, evaluation, resumed].forEach((decision) => policy.releaseDecision(decision));
    policy.dispose();
});

it('uses deterministic SAC while MPC warms up and refines the plan when dynamics are ready', async () => {
    const random = jest.fn(() => 0.7);
    const { policy, input } = setup(random, { explorationMode: 'mpc', randomExplorationEnabled: true });
    await policy.initializeGpu();
    const options = { throttleLimited: true, currentGear: 1 };
    random.mockClear();
    const warmup = await policy.decideAsync(input, true, gears, options);
    expect(warmup.mpcPlan).toBeUndefined();
    expect(warmup.explorationGearAt).toBeUndefined();
    warmup.plan.forEach((step) => expect(step.latent).toEqual(step.means));
    expect(random).not.toHaveBeenCalled();
    jest.spyOn(DrivingDynamicsModel.prototype, 'ready', 'get').mockReturnValue(true);
    const refinedActions = warmup.plan.map(({ action }) => action);
    const last = refinedActions.length - 1;
    refinedActions[0] = { ...refinedActions[0], pedal: -0.35 };
    refinedActions[last] = { ...refinedActions[last], steering: -0.2 };
    const trainingPlanner = jest.spyOn(DrivingDynamicsModel.prototype, 'planTrainingAsync').mockResolvedValue(refinedActions);
    const evaluationPlanner = jest.spyOn(DrivingDynamicsModel.prototype, 'plan').mockReturnValue(refinedActions);
    const training = await policy.decideAsync(input, true, gears, options);
    const evaluation = await policy.decideAsync(input, false, gears, options);
    expect(trainingPlanner).toHaveBeenCalledWith(input, warmup.plan, options, expect.any(Function));
    expect(evaluationPlanner).toHaveBeenCalledWith(input, warmup.plan, options);
    expect(random).not.toHaveBeenCalled();
    for (const decision of [training, evaluation]) {
        expect(decision.mpcPlan).toBe(true);
        expect(decision.explorationGearAt).toBeUndefined();
        expect(decision.plan).toEqual(warmup.plan.map((step, index) => ({ ...step, action: refinedActions[index] })));
    }
    [warmup, training, evaluation].forEach((decision) => policy.releaseDecision(decision));
    policy.dispose();
});

it('uses the SAC plan on the MPC schedule when the dynamics model finds no improvement', async () => {
    const { policy, input } = setup(0.7, { explorationMode: 'mpc' });
    await policy.initializeGpu();
    const actor = await policy.decideAsync(input, false, gears);
    jest.spyOn(DrivingDynamicsModel.prototype, 'ready', 'get').mockReturnValue(true);
    const plan = jest.spyOn(DrivingDynamicsModel.prototype, 'planTrainingAsync').mockResolvedValue(undefined);
    const fallback = await policy.decideAsync(input, true, gears);
    expect(fallback.mpcPlan).toBe(true);
    expect(fallback.plan).toEqual(actor.plan);
    expect(plan).toHaveBeenCalledWith(input, actor.plan, {}, expect.any(Function));
    policy.releaseDecision(actor);
    policy.releaseDecision(fallback);
    policy.dispose();
});

it.each([true, false])('keeps training in random mode after dynamics are ready (sampling enabled=%s)', async (randomExplorationEnabled) => {
    const { policy, input } = setup(0.98, { explorationMode: 'random', randomExplorationEnabled });
    await policy.initializeGpu();
    jest.spyOn(DrivingDynamicsModel.prototype, 'ready', 'get').mockReturnValue(true);
    const trainingPlanner = jest.spyOn(DrivingDynamicsModel.prototype, 'planTrainingAsync');
    const planner = jest.spyOn(DrivingDynamicsModel.prototype, 'plan').mockReturnValue(undefined);

    const training = await policy.decideAsync(input, true, gears);
    expect(training.mpcPlan).toBeUndefined();
    expect(Boolean(training.explorationGearAt)).toBe(randomExplorationEnabled);
    const { latent, means } = training.plan[0];
    expect(latent.some((value, index) => value !== means[index])).toBe(randomExplorationEnabled);
    expect(planner).not.toHaveBeenCalled();
    expect(trainingPlanner).not.toHaveBeenCalled();

    const evaluation = await policy.decideAsync(input, false, gears);
    expect(evaluation.mpcPlan).toBe(true);
    expect(evaluation.explorationGearAt).toBeUndefined();
    expect(planner).toHaveBeenCalledTimes(1);
    [training, evaluation].forEach((decision) => policy.releaseDecision(decision));
    policy.dispose();
});

it.each(['pedalExplorationSigma', 'steeringExplorationSigma'] as const)
('changes only the selected control exploration across the action plan: %s', async (key) => {
    const baseline = setup(0.99), adjusted = setup(0.99, { [key]: 0.2 });
    await baseline.policy.initializeGpu();
    await adjusted.policy.initializeGpu();
    const original = await baseline.policy.decideAsync(baseline.input, true);
    const changed = await adjusted.policy.decideAsync(adjusted.input, true);
    const changedAxis = ['pedalExplorationSigma', 'steeringExplorationSigma'].indexOf(key);
    changed.plan.forEach((step, index) => {
        const before = original.plan[index];
        expect(step.means).toEqual(before.means);
        step.latent.forEach((value, axis) => {
            const scale = axis === changedAxis ? 4 : 1;
            expect(value - step.means[axis]).toBeCloseTo((before.latent[axis] - before.means[axis]) * scale, 10);
        });
        expect(step.action.gear).toBe(before.action.gear);
    });
    const evaluation = await adjusted.policy.decideAsync(adjusted.input, false);
    evaluation.plan.forEach((step) => expect(step.latent).toEqual(step.means));
    baseline.policy.releaseDecision(original);
    adjusted.policy.releaseDecision(changed);
    adjusted.policy.releaseDecision(evaluation);
    baseline.policy.dispose(); adjusted.policy.dispose();
});

it('does not restore old exploration when inference finishes after an episode reset', async () => {
    const random = jest.fn(() => 0.7);
    const { policy, input } = setup(random);
    await policy.initializeGpu();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    const prediction = await gpu.forward(input);
    let finish!: (value: typeof prediction) => void;
    jest.mocked(gpu.forward).mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
    random.mockClear();
    const pending = policy.decideAsync(input, true);
    policy.resetExploration();
    finish(prediction);
    const stale = await pending;
    expect(random).not.toHaveBeenCalled();
    stale.plan.forEach((step) => expect(step.latent).toEqual(step.means));
    const fresh = await policy.decideAsync(input, true);
    expect(random).toHaveBeenCalled();
    policy.releaseDecision(stale); policy.releaseDecision(fresh); policy.dispose();
});

it('uses actor exploration at every plan step with restored critic weights', async () => {
    jest.spyOn(Date, 'now').mockReturnValue(1000);
    jest.spyOn(Math, 'random').mockReturnValue(0.98);
    const { policy, input } = setup(0.98);
    const checkpoint = policy.checkpoint();
    checkpoint.model.sac.criticWeights.forEach((row) => row.fill(1));
    const restored = DrivingPolicy.restore(checkpoint);
    await policy.initializeGpu(); await restored.initializeGpu();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[1].value;
    const available = { max: -1 };
    const fresh = await policy.decideAsync(input, true, available);
    const loaded = await restored.decideAsync(input, true, available);
    expect(gpu.forward).toHaveBeenLastCalledWith(input);
    expect(loaded.plan).toEqual(fresh.plan);
    loaded.plan.forEach(({ latent, means }) => expect(latent).not.toEqual(means));
    expect(loaded.plan[0].gearProbabilities).toEqual(reverseOnly);
    policy.releaseDecision(fresh); restored.releaseDecision(loaded);
    policy.dispose(); restored.dispose();
});

it('learns the executed control after weights change without using old latents or variances', async () => {
    const { policy, input } = setup();
    await policy.initializeGpu();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    const decision = await policy.decideAsync(input, true);
    const original = [...decision.plan[0].variances!];
    policy.releaseDecision(decision);
    const next = { ...input, features: input.features.map(() => 0) };
    const changed = await policy.decideAsync(next, true);
    expect(changed.plan[0].variances).not.toEqual(original);
    const executed = { pedal: -0.2, steering: -0.1, gear: 1 };
    await policy.learnAsync(decision, 1, next, 0.2, [{ step: 0, weight: 1, gear: executed.gear, gears, action: executed }]);
    expect(gpu.replay).toHaveBeenCalledWith(input);
    expect(gpu.learnTransition).toHaveBeenCalledWith(expect.anything(), next,
        expect.objectContaining({ actions: [expect.objectContaining({ action: executed })] }));
    expect(jest.mocked(gpu.learnTransition).mock.calls[0][2].actions[0]).not.toHaveProperty('latent');
    expect(jest.mocked(gpu.learnTransition).mock.calls[0][2].actions[0]).not.toHaveProperty('variances');
    policy.releaseDecision(changed); policy.dispose();
});

it.each([[0.001, -1], [0.02, 1], [0.5, 1], [0.999, 1]])('samples reverse or forward from the categorical distribution (draw=%s)', async (draw, choice) => {
    const { policy, input } = setup(draw);
    await policy.initializeGpu();
    const decision = await policy.decideAsync(input, true);
    for (const step of decision.plan) {
        expect(step.gearProbabilities[drivingGearIndex(1)]).toBeGreaterThan(0.8);
        expect(step.action.gear).toBe(choice);
    }
    policy.releaseDecision(decision);
    policy.dispose();
});

it('sends raw demonstration and delayed targets straight to GPU learning without inference readback', async () => {
    const { policy, input } = setup();
    await policy.initializeGpu();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    await policy.learnDemonstrationAsync(input, demonstration);
    const targets = [{ step: 6, action, ...planState(6) }];
    await policy.learnPlannedActionsAsync(input, targets);
    expect(gpu.learnTargets).toHaveBeenNthCalledWith(1, input, [{ ...demonstration, step: 0 }], 'standard');
    expect(gpu.learnTargets).toHaveBeenNthCalledWith(2, input, targets, 'standard');
    expect(gpu.forward).not.toHaveBeenCalled();
    expect(gpu.weights).not.toHaveBeenCalled();
    expect(policy.steps).toBe(1);
});

it('rejects neutral as a demonstrated target gear', async () => {
    const { policy, input } = setup();
    await policy.initializeGpu();
    await expect(policy.learnDemonstrationAsync(input, { ...demonstration, action: { ...action, gear: 0 } }))
        .rejects.toThrow('Invalid demonstration action.');
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    expect(gpu.learnTargets).not.toHaveBeenCalled();
});

it('sends both recorded target types to the recorded loss, including neutral steering', async () => {
    const { policy, input } = setup();
    await policy.initializeGpu();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    const neutralSteering = { ...demonstration, action: { ...action, steering: 0 } };
    const future = [{ step: 2, action, ...planState(2) }];
    await policy.learnDemonstrationAsync(input, neutralSteering, 'recorded');
    await policy.learnPlannedActionsAsync(input, future, 'recorded');
    expect(gpu.learnTargets).toHaveBeenNthCalledWith(1, input,
        [{ step: 0, ...neutralSteering }], 'recorded');
    expect(gpu.learnTargets).toHaveBeenNthCalledWith(2, input, future, 'recorded');
    expect(policy.steps).toBe(1);
});

it('counts a grouped recorded plan once', async () => {
    const { policy, input } = setup();
    await policy.initializeGpu();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    const targets = [0, 1, 8].map((step) => ({ step, action, ...planState(step) }));
    await policy.learnRecordedPlanAsync(input, targets);
    expect(gpu.learnTargets).toHaveBeenCalledTimes(1);
    expect(gpu.learnTargets).toHaveBeenCalledWith(input, targets, 'recorded');
    expect(policy.steps).toBe(1);
});

it('commits recorded optimizer batches together and rolls back interrupted sample counts', async () => {
    const { policy, input } = setup();
    await policy.initializeGpu();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    const sample = { input, targets: [{ step: 0, ...demonstration }] };
    const batch = [sample, sample];

    expect(await policy.learnRecordedBatchAsync(batch, () => policy.steps < 1)).toBe(false);
    expect(gpu.endSequence).toHaveBeenLastCalledWith(false);
    const cancelled = await policy.checkpointAsync();
    expect(cancelled.model.steps).toBe(0);

    jest.mocked(gpu.endSequence).mockImplementationOnce(() => { throw new Error('GPU submission failed'); });
    await expect(policy.learnRecordedBatchAsync(batch, () => true)).rejects.toThrow('GPU submission failed');
    expect(policy.steps).toBe(0);

    expect(await policy.learnRecordedBatchAsync(batch, () => true)).toBe(true);
    expect(gpu.beginRecordedSequence).toHaveBeenCalledTimes(3);
    expect(gpu.endSequence).toHaveBeenLastCalledWith(true);
    const committed = await policy.checkpointAsync();
    expect(committed.model.steps).toBe(2);
    expect(committed.model.gruWeights[0][0]).not.toBe(cancelled.model.gruWeights[0][0]);
});

it('rejects checkpoints with obsolete fitted heads', () => {
    const { policy } = setup();
    policy.steps = 37;
    const checkpoint = policy.checkpoint();
    const oldCheckpoint = { ...checkpoint, model: { ...checkpoint.model,
        recordedControlHeads: [{ featureEncoding: 'vehicle-motion-v1' }],
        recordedShiftHeads: [{ featureEncoding: 'vehicle-shift-v1' }],
    } };
    expect(() => readTrainingDocument(oldCheckpoint)).toThrow(/checkpoint/);
});

it.each([false, true])('sends reward and every executed plan slot to GPU actor/critic learning (terminal=%s)', async (terminal) => {
    const { policy, input } = setup();
    await policy.initializeGpu();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    const decision = await policy.decideAsync(input, true, gears);
    const credits = [0, 2, 6].map((step) => ({ step, weight: 1 / 3, gear: decision.plan[step].action.gear, gears: decision.plan[step].gears }));
    await policy.learnAsync(decision, 0.8, input, 0.3, credits, terminal);
    expect(gpu.replay).toHaveBeenCalledWith(decision.input);
    expect(gpu.learnTransition).toHaveBeenCalledWith(jest.mocked(gpu.replay).mock.results[0].value, input, expect.objectContaining({
        reward: 0.8, elapsedSeconds: 0.3, terminal, nextGears: { max: DRIVING_FORWARD_TARGET },
        actions: credits.map((credit) => ({ ...credit, action: decision.plan[credit.step].action })),
    }));
    expect(gpu.forward).toHaveBeenCalledTimes(1);
    expect(gpu.weights).not.toHaveBeenCalled();
    expect(policy.steps).toBe(1);
});

it('rejects invalid targets and transitions before submitting GPU learning', async () => {
    const { policy, input } = setup();
    await policy.initializeGpu();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    for (const step of [-1, 0.5, policy.planTimes.length]) {
        await expect(policy.learnPlannedActionsAsync(input, [{ step, ...demonstration }])).rejects.toThrow(/plan step/);
    }
    for (const invalid of [{ ...action, pedal: NaN }, { ...action, pedal: -2 }, { ...action, steering: -2 },
        ...[-2, 2, 2.5, 10].map((gear) => ({ ...action, gear }))]) {
        await expect(policy.learnDemonstrationAsync(input, { ...demonstration, action: invalid })).rejects.toThrow(/demonstration/);
    }
    for (const state of [{ ...planState(2), speedKmh: -1 }, { ...planState(2), speedKmh: NaN },
        { ...planState(2), localVelocity: [0, Infinity, 0] as [number, number, number] }]) {
        await expect(policy.learnRecordedPlanAsync(input, [{ step: 2, action, ...state }])).rejects.toThrow(/motion target/);
    }
    const decision = await policy.decideAsync(input, false);
    for (const [reward, elapsed] of [[NaN, 0.2], [1, 0], [1, -1], [1, Infinity]]) {
        await expect(policy.learnAsync(decision, reward, input, elapsed, [])).rejects.toThrow(/transition/);
    }
    await policy.learnPlannedActionsAsync(input, []);
    expect(gpu.learnTargets).not.toHaveBeenCalled();
    expect(gpu.learnTransition).not.toHaveBeenCalled();
    expect(policy.steps).toBe(0);
});

it('waits once for GPU batch completion before allowing a checkpoint readback', async () => {
    const { policy, input } = setup();
    await policy.initializeGpu();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    let finish!: () => void;
    const submitted = jest.fn(() => {
        expect(gpu.learnTargets).toHaveBeenCalledTimes(1);
        expect(gpu.finishTraining).not.toHaveBeenCalled();
    });
    jest.mocked(gpu.finishTraining).mockImplementation(() => new Promise<void>((resolve) => { finish = resolve; }));
    const batch = policy.trainBatchAsync(async () => { await policy.learnDemonstrationAsync(input, demonstration); }, submitted);
    const saved = policy.checkpointAsync();
    for (let i = 0; i < 10; i++) await Promise.resolve();
    expect(gpu.finishTraining).toHaveBeenCalledTimes(1);
    expect(submitted).toHaveBeenCalledTimes(1);
    expect(gpu.weights).not.toHaveBeenCalled();
    finish(); await batch;
    expect((await saved).model.steps).toBe(1);
    expect(gpu.weights).toHaveBeenCalledTimes(1);
});

it('does not report submission or enter the GPU wait when batch preparation fails', async () => {
    const { policy } = setup();
    await policy.initializeGpu();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    const submitted = jest.fn();
    await expect(policy.trainBatchAsync(async () => { throw new Error('Submission failed'); }, submitted))
        .rejects.toThrow('Submission failed');
    expect(submitted).not.toHaveBeenCalled();
    expect(gpu.finishTraining).not.toHaveBeenCalled();
    await expect(policy.checkpointAsync()).resolves.toHaveProperty('model');
});

it('propagates GPU failures and never switches to CPU computation', async () => {
    const { policy, input } = setup();
    await policy.initializeGpu();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    jest.mocked(gpu.forward).mockRejectedValue(new Error('GPU lost'));
    await expect(policy.decideAsync(input, false)).rejects.toThrow('GPU lost');
    jest.mocked(gpu.learnTargets).mockImplementation(() => { throw new Error('GPU lost'); });
    await expect(policy.learnDemonstrationAsync(input, demonstration)).rejects.toThrow('GPU lost');
    expect(policy.steps).toBe(0);
    policy.dispose();
    await expect(policy.decideAsync(input, false)).rejects.toThrow(/released/);
    await expect(policy.initializeGpu()).rejects.toThrow(/released/);
});

it('disposes a GPU that finishes initialization after the policy was disposed', async () => {
    const { policy } = setup();
    let finish!: (gpu: DrivingGpuModel) => void;
    jest.mocked(DrivingGpuModel.create).mockImplementation(() => new Promise((resolve) => { finish = resolve; }));
    const initializing = policy.initializeGpu();
    policy.dispose();
    const gpu = { dispose: jest.fn() } as unknown as DrivingGpuModel;
    finish(gpu);
    await expect(initializing).rejects.toThrow(/released/);
    expect(gpu.dispose).toHaveBeenCalledTimes(1);
});

it('matches checkpoint context regardless of key order and isolates exported seed weights', () => {
    const { policy, observation } = setup(), saved = policy.checkpoint();
    const { game, car, map } = saved.model.context;
    saved.model.context = { map, car, game };
    const restored = DrivingPolicy.restore(saved);
    expect(restored.matches(observation)).toBe(true);
    expect(restored.checkpoint()).toEqual(saved);
    saved.model.gruWeights[0][0] = 4;
    expect(restored.checkpoint().model.gruWeights[0][0]).not.toBe(4);
});

it.each([
    { game: 'iracing', car: 'GT3', map: 'monza' },
    { game: 'acc', car: 'MX5', map: 'monza' },
    { game: 'acc', car: 'GT3', map: 'spa' },
    { game: 'iracing', car: 'MX5', map: 'spa' },
] as const)('accepts live inputs for $game / $car / $map after restoring an existing checkpoint', (context) => {
    const { policy } = setup(), fixture = trainingFixture();
    const saved = policy.checkpoint();
    saved.model.steps = 10;
    const restored = DrivingPolicy.restore(JSON.parse(JSON.stringify(saved)));
    const live = { ...fixture.live, game: context.game, currentTelemetry: { ...fixture.live.currentTelemetry,
        Static_car_model: context.car, Static_track: context.map } };
    const lap = { ...fixture.referenceLap, game: context.game, car: context.car, track: context.map };
    const result = readDrivingObservation(live, { ...fixture.vision, telemetry: live }, lap, 50, 1000, restored.configuration, circuitMapFixture(lap));
    expect(result.error).toBeUndefined();
    expect(result.observation!.context).toEqual(context);
    expect(result.observation!.features).not.toEqual(fixture.observation.features);
    expect(restored.inputMismatches(result.observation!)).toEqual([]);
    expect(restored.matches(result.observation!)).toBe(true);
    expect(restored.checkpoint()).toEqual(saved);
});

it('rejects incompatible input layouts and invalid checkpoint dimensions', () => {
    const { policy, observation } = setup();
    expect(policy.matches({ ...observation, features: observation.features.slice(1) })).toBe(false);
    expect(policy.matches({ ...observation, featureEncoding: 'different' })).toBe(false);
    const saved = policy.checkpoint();
    saved.model.outputWeights.pop();
    expect(() => DrivingPolicy.restore(saved)).toThrow(/checkpoint/);
});

it('uses learned SAC standard deviations while preserving deterministic controls', async () => {
    const { policy, input } = setup(0.7);
    const checkpoint = policy.checkpoint();
    checkpoint.model.sac.logStds.fill(Math.log(0.2));
    const restored = DrivingPolicy.restore(checkpoint);
    await restored.initializeGpu();
    const sampled = await restored.decideAsync(input, true);
    const fixed = await restored.decideAsync(input, false);
    expect(sampled.plan[0].latent).not.toEqual(sampled.plan[0].means);
    expect(sampled.plan[0].variances![0]).toBeGreaterThanOrEqual(0.04);
    expect(fixed.plan[0].latent).toEqual(fixed.plan[0].means);
    expect(fixed.plan[0].variances![0]).toBeCloseTo(0.04);
    restored.releaseDecision(sampled); restored.releaseDecision(fixed); restored.dispose();
});

it('keeps exploration controls effective on a trained SAC checkpoint without changing weights', async () => {
    jest.spyOn(Math, 'random').mockReturnValue(0.7);
    const { policy, input } = setup();
    const checkpoint = policy.checkpoint();
    checkpoint.model.sac.logStds.fill(Math.log(0.1));
    const baseline = DrivingPolicy.restore(checkpoint);
    checkpoint.configuration.learning.pedalExplorationSigma *= 2;
    const changed = DrivingPolicy.restore(checkpoint);
    expect(changed.checkpoint().model).toEqual(baseline.checkpoint().model);
    await baseline.initializeGpu(); await changed.initializeGpu();
    const first = await baseline.decideAsync(input, true), second = await changed.decideAsync(input, true);
    expect(second.plan[0].latent[0] - second.plan[0].means[0]).toBeCloseTo(2 * (first.plan[0].latent[0] - first.plan[0].means[0]));
    expect(second.plan[0].latent.slice(1)).toEqual(first.plan[0].latent.slice(1));
    baseline.releaseDecision(first); changed.releaseDecision(second);
    baseline.dispose(); changed.dispose();
});

it('bounds replay, retains adjacent states and executed actions, and discards cancelled additions', async () => {
    const { policy, input } = setup(0, { replayCapacity: 2, replayBatchSize: 2 });
    await policy.initializeGpu();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    const decision = await policy.decideAsync(input, false);
    policy.releaseDecision(decision);
    const next = { ...input, features: input.features.map(() => 0.2) };
    const endpoint = { ...input, features: input.features.map(() => 0.9) };
    const executed = { pedal: -0.1, steering: 0.2, gear: 1 };
    const interval = (reward: number) => ({ startedAt: 1000, endedAt: 1200, reward, input: next, next: input,
        samples: [{ decision, rewardShare: 1, credits: [{ step: 0, weight: 1, gear: executed.gear, gears, action: executed }] }] });
    await policy.learnSequenceAsync([interval(1)], endpoint);
    expect(gpu.replay).toHaveBeenLastCalledWith(next);
    expect(gpu.learnTransition).toHaveBeenLastCalledWith(expect.anything(), input, expect.objectContaining({
        reward: 1, elapsedSeconds: 0.2, actions: [expect.objectContaining({ action: executed })],
    }));
    executed.pedal = 0.9;
    await policy.learnSequenceAsync([interval(2)], endpoint);
    const calls = jest.mocked(gpu.learnTransition).mock.calls;
    expect(calls[calls.length - 2][2].actions[0].action.pedal).toBe(-0.1);
    await policy.learnSequenceAsync([interval(3)], endpoint);
    expect(calls.slice(-2).map((call: Parameters<DrivingGpuModel['learnTransition']>) => call[2].reward)).toEqual([2, 3]);
    const before = await policy.checkpointAsync();
    let checks = 0;
    await policy.learnSequenceAsync([interval(99)], endpoint, () => ++checks <= 2);
    expect(await policy.checkpointAsync()).toEqual(before);
    await policy.learnSequenceAsync([interval(4)], endpoint);
    expect(calls.slice(-2).map((call: Parameters<DrivingGpuModel['learnTransition']>) => call[2].reward)).toEqual([3, 4]);
    policy.dispose();
});

it('trains measured motion at later plan steps from the originating observation', async () => {
    const { policy, input } = setup();
    await policy.initializeGpu();
    const gpu = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    const decision = await policy.decideAsync(input, false);
    policy.releaseDecision(decision);
    const later = { ...input, features: input.features.map(() => 0.2) };
    const planStates = [9, 25, 50].map((step) => ({ step, ...planState(step) }));
    await policy.learnSequenceAsync([{ startedAt: 1000, endedAt: 1600, reward: 1, input: later, next: later,
        samples: [{ decision, rewardShare: 1, credits: [], planStates }] }], later);

    expect(gpu.learnTransition).toHaveBeenCalledWith(expect.anything(), later, expect.objectContaining({
        actions: [], originInput: input, planStates,
    }));
    policy.dispose();
});

it('lets a controller task run between live replay samples after the time budget expires', async () => {
    const { policy, input } = setup(0, { replayCapacity: 2, replayBatchSize: 2 });
    await policy.initializeGpu();
    const decision = await policy.decideAsync(input, false);
    policy.releaseDecision(decision);
    const interval = (reward: number, startedAt: number) => ({ startedAt, endedAt: startedAt + 200, reward, input, next: input,
        samples: [{ decision, rewardShare: 1, credits: [{ step: 0, weight: 1, gear: action.gear, gears, action }] }] });
    await policy.learnSequenceAsync([interval(1, 1000)], input);

    const clock = jest.spyOn(performance, 'now').mockReturnValue(0);
    const order: string[] = [];
    const learn = policy.learnAsync.bind(policy);
    jest.spyOn(policy, 'learnAsync')
        .mockImplementationOnce((...args) => {
            const encoded = learn(...args);
            clock.mockReturnValue(10);
            setTimeout(() => order.push('controller'), 0);
            return encoded;
        })
        .mockImplementationOnce(async (...args) => {
            order.push('second sample');
            await learn(...args);
        });
    await policy.learnSequenceAsync([interval(2, 1200)], input);
    expect(order).toEqual(['controller', 'second sample']);
    expect(policy.steps).toBe(3);
    policy.dispose();
});

it.each([1, 4])('recomputes live replay weights by acknowledged action time (batch size %s)', async (replayBatchSize) => {
    const { policy, input } = setup(0, { replayCapacity: 4, replayBatchSize, sequenceSeconds: 1 });
    await policy.initializeGpu();
    const gpu: DrivingGpuModel = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    const decision = await policy.decideAsync(input, false);
    policy.releaseDecision(decision);
    const learn = jest.mocked(gpu.learnTransition);

    const train = async (reward: number, startedAt: number, sampleStartedAt?: number, appliedAt?: number) => {
        learn.mockClear();
        await policy.learnSequenceAsync([{ startedAt, endedAt: startedAt + 150, reward, input, next: input,
            samples: [{ decision, startedAt: sampleStartedAt, rewardShare: 1,
                credits: [{ step: 0, weight: 1, gear: action.gear, gears, action, appliedAt }] }] }], input);
        return Object.fromEntries(learn.mock.calls.map(([, , target]) => [target.reward, target.sampleWeight] as const));
    };
    const expectWeights = (weights: Record<number, number | undefined>, fullBatch: Record<number, number>) => {
        expect(weights).toEqual(replayBatchSize === 1 ? { 1: fullBatch[1] } : fullBatch);
    };

    expectWeights(await train(1, 1000, 1050, 1000), { 1: 1 });
    // The sample start is the fallback for an action without an acknowledgement time.
    expectWeights(await train(2, 1950, 2000), { 1: 0.5, 2: 1 });
    // The held action's later telemetry timestamp does not make it a newer command.
    expectWeights(await train(3, 2500, 2550, 1000), { 1: 0.5, 2: 1, 3: 0.5 });
    // Fall back to the interval start when neither the action nor the sample supplies a timestamp.
    expectWeights(await train(4, 3000), { 1: 0.25, 2: 0.5, 3: 0.25, 4: 1 });
    policy.dispose();
});

it('keeps the live recency reference across replay eviction and cancelled training', async () => {
    const { policy, input } = setup(0, { replayCapacity: 1, replayBatchSize: 1, sequenceSeconds: 1 });
    await policy.initializeGpu();
    const gpu: DrivingGpuModel = await jest.mocked(DrivingGpuModel.create).mock.results[0].value;
    const decision = await policy.decideAsync(input, false);
    policy.releaseDecision(decision);

    const train = async (appliedAt: number, active?: () => boolean) => {
        await policy.learnSequenceAsync([{ startedAt: 7000, endedAt: 7100, reward: 1, input, next: input,
            samples: [{ decision, rewardShare: 1,
                credits: [{ step: 0, weight: 1, gear: action.gear, gears, action, appliedAt }] }] }], input, active);
    };
    const expectWeight = (sampleWeight: number) => expect(gpu.learnTransition).toHaveBeenLastCalledWith(
        expect.anything(), input, expect.objectContaining({ sampleWeight }));

    await train(5000);
    expectWeight(1);
    // A late sample evicts the newest action from the replay buffer by arrival order.
    await train(4000);
    expectWeight(0.5);
    let checks = 0;
    await train(6000, () => ++checks <= 2);
    expect(gpu.endSequence).toHaveBeenLastCalledWith(false);
    await train(4000);
    expectWeight(0.5);
    policy.dispose();
});
