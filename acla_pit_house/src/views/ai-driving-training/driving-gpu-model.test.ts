import { DrivingGpuModel, GpuPolicyPass } from './driving-gpu-model';
import { DrivingPolicy } from './driving-policy';
import { drivingGruStateWidth } from './driving-gru-shaders';
import { cloneConfig, DRIVING_ANALOG_AXES, drivingPolicyInputs, drivingObservationInputs } from './driving-model-config';
import { iqlHiddenFloats } from './driving-iql-shaders';
import { drivingPlanStateTargetStride } from './driving-learning-shaders';
import { DRIVING_PLAN_STATE_OUTPUTS, DRIVING_QR_QUANTILES, drivingMotionControlWeightRows, drivingPlanControlCount,
    drivingPlanOutputCount, drivingQrCriticWeightCount, drivingQrPlanCriticWeightCount, drivingQrStepUnits } from './driving-plan-state';
import { drivingVisionInputs } from './driving-vision-frame';

function deferred<T>() {
    let resolve!: (value: T) => void, reject!: (error: Error) => void;
    const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
    return { promise, resolve, reject };
}

const models: DrivingGpuModel[] = [];
const gpuDescriptor = Object.getOwnPropertyDescriptor(navigator, 'gpu');
afterEach(() => {
    models.splice(0).forEach((model) => model.dispose());
    if (gpuDescriptor) Object.defineProperty(navigator, 'gpu', gpuDescriptor);
    else Reflect.deleteProperty(navigator, 'gpu');
});

async function setup({ legacyMotion = false, hiddenUnits = 2, random = Math.random, features = ['vision', 'speed', 'centerline'] } = {}) {
    Object.assign(globalThis, { GPUBufferUsage: { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, STORAGE: 128 }, GPUMapMode: { READ: 1 } });
    const lost = deferred<Pick<GPUDeviceLostInfo, 'reason' | 'message'>>();
    const mapping = jest.fn(() => Promise.resolve());
    const compute = { setPipeline: jest.fn(), setBindGroup: jest.fn(), dispatchWorkgroups: jest.fn(), end: jest.fn() };
    const device = {
        limits: { maxStorageBufferBindingSize: 128 * 1024 * 1024 },
        lost: lost.promise, addEventListener: jest.fn(), destroy: jest.fn(),
        createBuffer: jest.fn(({ size, usage }: GPUBufferDescriptor) => ({ size, usage,
            destroy: jest.fn(), mapAsync: jest.fn(() => mapping()), unmap: jest.fn(),
            getMappedRange: jest.fn(() => new ArrayBuffer(size)) })),
        createShaderModule: jest.fn(),
        createComputePipelineAsync: jest.fn(async ({ label }: GPUComputePipelineDescriptor) => ({ label, getBindGroupLayout: jest.fn(() => ({})) })),
        createBindGroup: jest.fn((descriptor) => descriptor),
        createCommandEncoder: jest.fn(() => ({ beginComputePass: () => compute, clearBuffer: jest.fn(),
            copyBufferToBuffer: jest.fn(), finish: jest.fn(() => ({})) })),
        queue: { writeBuffer: jest.fn(), submit: jest.fn(), onSubmittedWorkDone: jest.fn(async () => undefined) },
    };
    Object.defineProperty(navigator, 'gpu', { configurable: true,
        value: { requestAdapter: async () => ({ requestDevice: async () => device }) } });
    const config = cloneConfig();
    config.segmentationLabels = ['asphalt road', 'grass', 'car', 'alternative road', 'directly drivable'];
    config.network.hiddenUnits = hiddenUnits;
    config.network.cameraProjectionUnits = 32;
    config.observation.features = features;
    const state = new DrivingPolicy({ game: 'acc', car: 'GT3', map: 'monza' }, drivingObservationInputs(config), () => 0.6, config).checkpoint().model;
    if (legacyMotion) state.motionControlWeights = Array.from({ length: drivingMotionControlWeightRows(config) },
        () => Array(drivingPlanControlCount(config)).fill(0));
    const model = await DrivingGpuModel.create(config, state, random);
    models.push(model);
    const input = (historyCount = 3, distinct = false) => {
        const features = new Array<number>(drivingObservationInputs(config)).fill(0);
        const frame = { classNames: config.segmentationLabels, features: new Float32Array(drivingVisionInputs(config.segmentationLabels.length)) };
        const visionAt = (value: number) => distinct ? { ...frame, features: frame.features.slice().fill(value) } : frame;
        const history = Array.from({ length: historyCount }, (_, i) => ({
            capturedAt: 50 * (i + 1), features: features.slice(), vision: visionAt((i + 1) / (historyCount + 1)),
        }));
        return { features, vision: visionAt(1), history };
    };
    const allocations = () => [device.createBuffer.mock.calls.length, device.createBindGroup.mock.calls.length];
    const buffers = () => device.createBuffer.mock.results.filter(({ type }) => type === 'return').map(({ value }) => value);
    const groups = (name: string) => compute.setPipeline.mock.calls.flatMap(([pipeline], i) =>
        pipeline.label === 'Driving ' + name ? [compute.dispatchWorkgroups.mock.calls[i][1]] : []);
    return { model, device, config, input, allocations, buffers, mapping, lost, compute, groups };
}

it('pairs each projected frame with its capture-time telemetry in chronological order', async () => {
    const { model, device, config, input, compute } = await setup();
    const sample = input(3, true);
    sample.history.forEach(({ features }, i) => { features[0] = (i + 1) / 16; });
    sample.features[0] = 0.25;
    device.queue.writeBuffer.mockClear();
    const { pass, outputs } = await model.forward(sample);
    expect(outputs).toHaveLength(drivingPlanOutputCount(config));
    expect(pass.steps).toBe(4);
    expect(pass.vision).toHaveLength(4);
    const uploaded = device.queue.writeBuffer.mock.calls
        .filter(([buffer]) => pass.vision.some(({ projection }) => projection.input === buffer))
        .map(([, , values]) => values);
    expect(uploaded).toEqual([...sample.history.map(({ vision }) => vision.features), sample.vision.features]);
    const offsets = device.queue.writeBuffer.mock.calls
        .filter(([buffer]) => pass.vision.some(({ offset }) => offset === buffer))
        .map(([, , values]) => values[0]);
    const width = drivingPolicyInputs(config);
    expect(offsets).toEqual(Array.from({ length: 4 }, (_, step) => 2 + step * width));
    const [, , recurrentInput] = device.queue.writeBuffer.mock.calls.find(([buffer]) => buffer === pass.features);
    const speedColumn = 2 + config.network.cameraProjectionUnits;
    expect(Array.from({ length: pass.steps }, (_, step) => recurrentInput[step * width + speedColumn]))
        .toEqual([0.0625, 0.125, 0.1875, 0.25]);
    expect(compute.setPipeline.mock.calls.map(([pipeline]) => pipeline.label).filter((label) => label.startsWith('Driving camera')))
        .toEqual(Array.from({ length: 4 }, () => ['Driving cameraConvolve', 'Driving cameraProject', 'Driving cameraNormalize']).flat());
    model.release(pass);
});

const motion = { speedKmh: 180, localVelocity: [-25, 12.5, 50] as [number, number, number] };
const normalizedMotion = [0.5, -0.25, 0.125, 0.5];
const transition = { reward: 1, elapsedSeconds: 0.2, terminal: false,
    nextGears: { max: -1 },
    actions: [{ step: 0, weight: 0.25, action: { pedal: -0.2, steering: -0.2, gear: -1 }, gear: -1, gears: { max: 1 } },
        { step: 2, weight: 0.75, action: { pedal: -0.4, steering: -0.4, gear: 1 }, gear: 1, gears: { max: 1 } }] };

it('builds a fresh recurrent state from the supplied window for every live prediction', async () => {
    const { model, input, device, config } = await setup();
    const episode = {};
    const frame = (capturedAt: number, historyCount: number) => ({
        ...input(historyCount), recurrent: { episode, capturedAt },
    });
    const sample = frame(450, 2);
    for (const [observation, steps] of [[frame(200, 0), 1], [sample, 3], [sample, 3]] as const) {
        device.createCommandEncoder.mockClear();
        const { pass } = await model.forward(observation);
        expect(pass.steps).toBe(steps);
        const [{ value: commands }] = device.createCommandEncoder.mock.results;
        expect(commands.clearBuffer).toHaveBeenCalledWith(pass.states, 0, config.network.hiddenUnits * 4);
        model.release(pass);
    }
});

it('uses the same consecutive history for live and held-out evaluations and forecasts motion from generated controls', async () => {
    const { model, input, device, compute } = await setup({ legacyMotion: true });
    const episode = {};
    const sample = { ...input(3, true), recurrent: { episode, capturedAt: 200 } };
    device.queue.writeBuffer.mockClear();
    await model.predictRecorded(sample);
    const count = device.queue.writeBuffer.mock.calls.find(([, , values]) => values instanceof Uint32Array);
    expect(Array.from(count?.[2] ?? [])).toEqual([4]);
    const pipelines = compute.setPipeline.mock.calls.map(([pipeline]) => pipeline.label);
    const generated = compute.setBindGroup.mock.calls[pipelines.indexOf('Driving planForecastActions')][1];
    const forecast = compute.setBindGroup.mock.calls[pipelines.indexOf('Driving planMotionForecast')][1];
    expect(forecast.entries[0].resource.buffer).toBe(generated.entries[1].resource.buffer);

    const live = await model.forward(sample);
    expect(live.pass.steps).toBe(4);
    model.release(live.pass);
});

it.each(['qr-sac', 'iql'] as const)('scores the complete proposed plan with the current %s twins', async (method) => {
    const { model, input, device, config, compute, mapping, buffers } = await setup();
    const plan = config.actions.planTimesSeconds.map((_, step, steps) => ({ step, ...motion,
        action: step === steps.length - 1 ? { pedal: -0.75, steering: 0.25, gear: -1 } : { pedal: 0.5, steering: 0, gear: 1 },
    }));
    const sample = { input: input(), plan, reward: 1, discount: 0, stepRewards: plan.map(() => 1), stepDiscounts: plan.map(() => 0) };
    if (method === 'iql') {
        model.beginRecordedIqlSequence([1, 1, 1, 1, 1, 1]);
        model.learnRecordedIql(sample);
    } else {
        model.beginRecordedQrSacSequence([1, 1, 1, 1, 1, 1]);
        model.learnRecordedQrSac(sample);
    }
    model.endSequence(true);
    const { pass } = await model.forward(input(2), true);
    await expect(model.planConsequence(pass, plan.slice(0, -1), method)).rejects.toThrow('all control steps');
    mapping.mockImplementationOnce(async () => {
        const readback = buffers().find(buffer => (buffer.usage & GPUBufferUsage.MAP_READ) && buffer.size === 8)!;
        readback.getMappedRange.mockReturnValueOnce(new Float32Array([3, -1.25]).buffer);
    });
    await expect(model.planConsequence(pass, plan, method)).resolves.toBe(-1.25);
    const bindings = (name: string) => {
        const index = compute.setPipeline.mock.calls.findIndex(([pipeline]) => pipeline.label === 'Driving ' + name);
        return compute.setBindGroup.mock.calls[index][1].entries.map(({ resource }: { resource: GPUBufferBinding }) => resource.buffer);
    };
    const prefix = method === 'iql' ? 'iql' : 'qr';
    const [weights, features, means] = bindings(prefix + 'PlanScore');
    expect(weights).toBe(bindings(prefix + 'Hidden')[0]);
    const stateBytes = config.network.hiddenUnits * 4;
    const [{ value: commands }] = device.createCommandEncoder.mock.results.slice(-1);
    expect(commands.copyBufferToBuffer).toHaveBeenCalledWith(pass.states, 3 * drivingGruStateWidth * stateBytes, features, 0, stateBytes);
    expect(device.queue.writeBuffer).toHaveBeenCalledWith(features, stateBytes,
        new Float32Array([...plan.slice(1).flatMap(() => [0.5, 0, 0, 1]), -0.75, 0.25, 1, 0]));
    expect(means.size).toBe(8);
    model.release(pass);
    await expect(model.planConsequence(pass, plan, method)).rejects.toThrow('released');
});

it('uploads direction indices and current/next availability for sparse SAC credits', async () => {
    const { model, input, device } = await setup();
    const { pass } = await model.forward(input());
    device.queue.writeBuffer.mockClear();
    model.learnTransition(pass, input(), { ...transition, terminal: true });
    const data = device.queue.writeBuffer.mock.calls.map(([, , values]) => values)
        .filter((values): values is Float32Array => values instanceof Float32Array && values.length === 16);
    expect(data).toHaveLength(2);
    expect(Array.from(data[0].slice(0, 12))).toEqual(Array.from(new Float32Array(
        [1, 0.2, 1, 0, 0.25, 0.25, 0.25, 2, 1, -0.2, -0.2, 0])));
    expect(Array.from(data[1].slice(0, 12))).toEqual(Array.from(new Float32Array(
        [1, 0.2, 1, 0, 0.75, 0.75, 0.75, 2, 1, -0.4, -0.4, 1])));
    expect(data.every((values) => Array.from(values.slice(12)).every(Number.isFinite))).toBe(true);
    model.release(pass);
});

it.each([
    { analog: [0.25, 0.75], gear: [1, 0], critic: [0.25, 0.75] },
    { analog: [0, 0], gear: [1, 0.5], critic: [2 / 3, 1 / 3] },
])('applies live sample recency to actor and critic coefficients (%j)', async ({ analog, gear, critic }) => {
    const { model, input, device } = await setup();
    const { pass } = await model.forward(input());
    const actions = transition.actions.map((action, i) => ({ ...action, weight: analog[i], gearWeight: gear[i] }));
    const sampleWeight = 0.5;
    device.queue.writeBuffer.mockClear();
    model.learnTransition(pass, input(), { ...transition, terminal: true, actions, sampleWeight });
    const data = device.queue.writeBuffer.mock.calls.map(([, , values]) => values)
        .filter((values): values is Float32Array => values instanceof Float32Array && values.length === 16);
    expect(data.map((values) => values.slice(4, 7))).toEqual(analog.map((weight, i) =>
        Float32Array.from([weight, gear[i], critic[i]], (value) => value * sampleWeight)));
    model.release(pass);
});

it('trains measured live motion at the original plan input, independently of SAC control credits', async () => {
    const { model, input, device, config, compute } = await setup();
    const { pass } = await model.forward(input(0));
    const plans = config.actions.planTimesSeconds.length;
    device.queue.writeBuffer.mockClear();
    compute.setPipeline.mockClear();
    model.learnTransition(pass, input(0), { ...transition, actions: [], terminal: true, originInput: input(3),
        planStates: [{ step: plans - 1, ...motion }] });
    const values = device.queue.writeBuffer.mock.calls.map(([, , data]) => data);
    const target = values.find((data) => data instanceof Float32Array && data.length === plans * drivingPlanStateTargetStride);
    expect(Array.from(target)).toEqual([...new Array((plans - 1) * drivingPlanStateTargetStride).fill(0), 1, ...normalizedMotion]);
    expect(values.some((data) => data instanceof Uint32Array && data[0] === 4)).toBe(true);
    const shaders = compute.setPipeline.mock.calls.map(([{ label }]) => label);
    expect(shaders).toContain('Driving planStateGradient');
    expect(shaders).not.toContain('Driving sacSample');
    model.release(pass);
});

async function runImitationBatch({ commit, trainEncoder, short }: { commit: boolean; trainEncoder: boolean; short: boolean }) {
    const { model, input, device, config, compute } = await setup();
    const slots = config.actions.planTimesSeconds.length;
    const outputRows = drivingPlanOutputCount(config);
    const motionRows = slots * DRIVING_PLAN_STATE_OUTPUTS;
    expect(slots).toBe(51);
    const measuredSteps = short ? 5 : slots;
    const plan = Array.from({ length: measuredSteps }, (_, step) => ({ step, ...motion,
        speedKmh: step === measuredSteps - 1 ? 270 : motion.speedKmh,
        action: { pedal: step === measuredSteps - 1 ? 0.5 : -0.5, steering: 0.25, gear: step === 0 ? -1 : 1 },
    }));
    const sample = input(2);
    sample.features[0] = 0.125;
    const calibration = [0.5, 0.25, 0.25, 0.125, 0.25, 0.5] as const;
    model.beginRecordedImitationSequence(calibration, trainEncoder);
    expect(() => model.learnRecordedImitation({ input: sample, plan: [] })).toThrow('requires measured steps');
    expect(compute.setPipeline).not.toHaveBeenCalled();
    model.learnRecordedImitation({ input: sample, plan });
    model.endSequence(commit);

    const dispatches = () => compute.setPipeline.mock.calls.map(([{ label }], index) => ({
        name: label.slice('Driving '.length),
        buffers: compute.setBindGroup.mock.calls[index][1].entries.map(({ resource }: { resource: GPUBufferBinding }) => resource.buffer) as GPUBuffer[],
        groups: compute.dispatchWorkgroups.mock.calls[index].slice(0, 2),
    }));
    const forShader = (name: string) => dispatches().filter((dispatch) => dispatch.name === name);
    const [controlOutput, motionOutput] = forShader('output');
    const [gradient] = forShader('recordedImitationGradient');
    const [forecast] = forShader('recordedMotionGradient');
    expect(controlOutput.groups).toEqual([Math.ceil(outputRows / 64), 1]);
    expect(motionOutput.groups).toEqual([Math.ceil(motionRows / 64), 1]);
    expect(gradient.buffers[0]).toBe(controlOutput.buffers[3]);
    expect(forecast.buffers.slice(0, 2)).toEqual([motionOutput.buffers[3], gradient.buffers[1]]);
    expect(forShader('qrActorGradient')).toHaveLength(0);
    expect(forShader('qrCriticGradient')).toHaveLength(0);
    expect(forShader('sacTargetUpdate')).toHaveLength(0);
    expect(forShader('output')).toHaveLength(2);
    expect(forShader('decodeRecordedPlan')).toHaveLength(0);
    expect(forShader('sacSample')).toHaveLength(0);

    const measured = new Float32Array(outputRows);
    measured.set([measuredSteps, ...plan.flatMap(({ action, speedKmh }) => [
        action.pedal, action.steering, Number(action.gear === -1), Number(action.gear === 1),
        (speedKmh / config.observation.speedScale - 0.125) / 0.25, -2, 0.5, 1,
    ])]);
    expect(device.queue.writeBuffer).toHaveBeenCalledWith(gradient.buffers[1], 0, measured);
    expect(device.queue.writeBuffer).toHaveBeenCalledWith(gradient.buffers[2], 0, new Float32Array(calibration));
    const weightGradients = forShader('outputWeightGradient');
    const controlGradient = weightGradients.find(({ buffers }) => buffers[2] === gradient.buffers[3]);
    const motionGradient = weightGradients.find(({ buffers }) => buffers[2] === forecast.buffers[2]);
    expect(controlGradient?.groups).toEqual([Math.ceil(outputRows * (config.network.hiddenUnits + 1) / 64), 1]);
    expect(motionGradient?.groups).toEqual([Math.ceil(motionRows * (config.network.hiddenUnits + 1) / 64), 1]);
    const hidden = forShader('recordedPlanHiddenGradient');
    expect(hidden.map(({ buffers }) => buffers.slice(0, 4))).toEqual(trainEncoder ? [[
        controlOutput.buffers[0], motionOutput.buffers[0], gradient.buffers[3], forecast.buffers[2],
    ]] : []);
    expect(forShader('gruWeightGradient')).toHaveLength(Number(trainEncoder));
    const norms = dispatches().filter(({ name }) => name.startsWith('gradientGlobalNorm'));
    expect(norms.map(({ name }) => name)).toEqual(commit ? ['gradientGlobalNormRecordedImitation'] : []);
    expect(forShader('advanceRecordedAdam')).toHaveLength(Number(commit));
    expect(forShader('applyRecordedAdam')).toHaveLength(commit ? (trainEncoder ? 4 : 1) : 0);
    expect(forShader('applyRecordedControlsAdam')).toHaveLength(Number(commit));
    expect(forShader('applyRecordedAdamNorm')).toHaveLength(commit && trainEncoder ? 2 : 0);
    expect(forShader('recordedAdamStepNorm')).toHaveLength(Number(commit));
    const weights = await model.weights();
    expect(weights.recordedMotionWeights?.length).toBe(commit ? motionRows : undefined);
    expect(weights.recordedPlanCalibration).toEqual(commit ? calibration : undefined);

    return { model, sample, forShader, controlOutput, motionOutput, gradient, device, slots, outputRows };
}

it('discards a cancelled imitation batch before publishing the recorded plan', async () => {
    const { model, sample } = await runImitationBatch({ commit: false, trainEncoder: false, short: false });
    await expect(model.predictRecorded(sample, true)).rejects.toThrow('has not been trained');
});

it.each([
    { trainEncoder: true, short: false }, { trainEncoder: false, short: false }, { trainEncoder: false, short: true },
])('trains shared controls and recorded motion from measured steps (trainEncoder=$trainEncoder, short=$short)', async (settings) => {
    const { model, sample, forShader, controlOutput, motionOutput, gradient, device, slots, outputRows } =
        await runImitationBatch({ commit: true, ...settings });
    expect(await model.predictRecorded(sample, true)).toHaveLength(outputRows);
    const [replayControls, replayMotion] = forShader('output').slice(-2);
    const [decoder] = forShader('decodeRecordedPlan');
    expect(replayControls.buffers[0]).toBe(controlOutput.buffers[0]);
    expect(replayMotion.buffers[0]).toBe(motionOutput.buffers[0]);
    expect(decoder.buffers).toEqual([replayMotion.buffers[3], decoder.buffers[1], gradient.buffers[2], replayControls.buffers[3]]);
    expect(device.queue.writeBuffer).toHaveBeenCalledWith(decoder.buffers[1], 0, new Float32Array([0.125, 0, 0, 0]));
    expect(forShader('planMotionForecast')).toHaveLength(0);

    const live = await model.forward(sample);
    expect(forShader('output').slice(-1)[0].buffers[0]).toBe(controlOutput.buffers[0]);
    const [recordedOptimizer] = forShader('applyRecordedControlsAdam');
    expect(recordedOptimizer.buffers[0]).toBe(controlOutput.buffers[0]);
    model.learnTransition(live.pass, sample, { ...transition, terminal: true,
        actions: [{ ...transition.actions[1], step: slots - 1 }] });
    const liveOptimizer = forShader('applyGradient').find(({ buffers }) => buffers[0] === controlOutput.buffers[0]);
    expect(liveOptimizer?.buffers[1]).toBe(recordedOptimizer.buffers[1]);
    model.release(live.pass);
});

it.each(['imitation', 'qr-sac', 'iql'])('packs %s samples across decode chunks and commits once per update', async method => {
    const { input, device, config, compute, groups } = await setup();
    config.recordedBatchSize = 9;
    config.recordedGpuBatchSize = 5;
    const policy = new DrivingPolicy({ game: 'acc', car: 'GT3', map: 'monza' }, drivingObservationInputs(config), () => 0.6, config);
    await policy.initializeGpu();
    const samples = Array.from({ length: 9 }, (_, index) => ({
        input: input(index % 4, true),
        plan: config.actions.planTimesSeconds.slice(0, index === 0 ? 2 : undefined).map((_, step) => ({
            step, ...motion, action: { pedal: index / 10, steering: -0.25, gear: 1 },
        })),
        reward: index, discount: 0,
    })).map(sample => ({ ...sample, stepRewards: sample.plan.map(({ step }) => step === 0 ? sample.reward : 0),
        stepDiscounts: sample.plan.map(({ step }) => step + 1 === sample.plan.length ? 0 : 1) }));
    const buffers = (name: string, binding: number) => compute.setPipeline.mock.calls.flatMap(([pipeline], i) =>
        pipeline.label === 'Driving ' + name ? [compute.setBindGroup.mock.calls[i][1].entries[binding].resource.buffer] : []);
    const values = (buffer: GPUBuffer) => device.queue.writeBuffer.mock.calls
        .filter(([destination]) => destination === buffer).map(([, , data]) => data);
    const remaining = async function* () {
        expect(groups('recordedMotionGradient')).toEqual([5]);
        expect(groups('advanceRecordedAdam')).toEqual([]);
        yield samples.slice(8);
    };
    device.queue.submit.mockClear();
    const initial = samples.slice(0, 8);
    const committed = method === 'qr-sac'
        ? await policy.trainRecordedQrSacAsync(initial, () => true, remaining)
        : method === 'iql' ? await policy.trainRecordedIqlAsync(initial, () => true, remaining)
            : await policy.trainRecordedImitationAsync(initial, () => true, remaining);
    expect(committed).toBe(true);
    expect(policy.steps).toBe(9);
    expect(device.queue.submit).toHaveBeenCalledTimes(4); // Reset, two GPU batches, one optimizer update.
    expect(groups('recordedMotionGradient')).toEqual([5, 4]);
    expect(groups('recordedImitationGradient')).toEqual(method === 'imitation' ? [5, 4] : []);
    expect(groups('qrLoss')).toEqual(method === 'qr-sac' ? [5, 4] : []);
    expect(groups('qrActorGradient')).toEqual(method === 'qr-sac' ? [5, 4] : []);
    expect(groups('sacSpreadBackward')).toEqual(method === 'qr-sac' ? [5, 4] : []);
    expect(groups('applyQrSpreadAdam')).toEqual(method === 'qr-sac' ? [1] : []);
    if (method === 'qr-sac') {
        const rows = config.actions.planTimesSeconds.length * DRIVING_ANALOG_AXES;
        const [weights] = buffers('applyQrSpreadAdam', 0);
        expect(weights.size).toBe(rows * (config.network.hiddenUnits + 1) * 4);
        expect(buffers('sacSpreadBackward', 0)).toEqual([weights, weights]);
        expect(buffers('sacSpreadBackward', 1)).toEqual(buffers('qrSample', 1));
        expect(buffers('sacSpreadBackward', 2)).toEqual(buffers('qrActorGradient', 5));
        expect(buffers('sacSpreadBackward', 3)).toEqual(buffers('recordedPlanHiddenGradient', 4));
    }
    expect(groups('iqlActorGradient')).toEqual(method === 'iql' ? [5, 4] : []);
    expect(groups('iqlLoss')).toEqual(method === 'iql' ? [5, 4] : []);
    expect(groups('iqlEncoderGradient')).toEqual(method === 'iql' ? [5, 4] : []);
    expect(groups('recordedPlanHiddenGradient')).toEqual([5, 4]);
    expect(groups('advanceRecordedAdam')).toEqual([1]);
    // Every method uses just the current observation and its history.
    const frames = Array.from(new Set(buffers('cameraConvolve', 0)));
    expect(frames).toHaveLength(4);
    for (const frame of frames) expect(values(frame)).toHaveLength(9);
    const count = buffers(method === 'imitation' ? 'gradientGlobalNormRecordedImitation' : 'gradientGlobalNormRecordedRl', 1)[0];
    expect(values(count)).toEqual([new Uint32Array([9])]);
    const lengths = buffers('gruWeightGradient', 4);
    expect(lengths.map(buffer => buffer.size)).toEqual([5 * 4, 4 * 4]);
    expect(values(lengths[0])).toEqual([new Uint32Array([1, 2, 3, 4, 1])]);
    expect(values(lengths[1])).toEqual([new Uint32Array([2, 3, 4, 1])]);
    const targets = values(buffers('recordedMotionGradient', 1)[0]);
    const stride = drivingPlanOutputCount(config);
    expect(targets.map(data => data.length)).toEqual([5 * stride, 4 * stride]);
    expect(targets[0][0]).toBe(2);
    expect(targets[0][stride - 1]).toBe(0);
    expect(targets[0][stride]).toBe(config.actions.planTimesSeconds.length);
    expect(targets[1][1]).toBe(0.5);
    policy.dispose();
});

it('discards new IQL critics and actor gradients when the first update is canceled', async () => {
    const { model, input, groups, mapping } = await setup();
    model.beginRecordedIqlSequence([1, 1, 1, 1, 1, 1]);
    model.learnRecordedIql({ input: input(), plan: [{ step: 0, ...motion, action: { pedal: 0.5, steering: 0.25, gear: 1 } }],
        reward: 1, discount: 0, stepRewards: [1], stepDiscounts: [0] });
    model.endSequence(false);
    expect(groups('iqlActorGradient')).toEqual([1]);
    expect(groups('iqlCriticGradient')).toEqual([1]);
    expect(groups('advanceRecordedAdam')).toEqual([]);
    expect(mapping).not.toHaveBeenCalled();
    expect((await model.weights()).iql).toBeUndefined();
});

it('splits IQL projections at the GPU binding limit while keeping one optimizer update', async () => {
    const { model, input, device, config, groups } = await setup({ hiddenUnits: 32 });
    const bytes = iqlHiddenFloats(config) * 4;
    device.limits.maxStorageBufferBindingSize = 2.5 * bytes;
    config.recordedGpuBatchSize = 5;
    const sample = { input: input(0), plan: [{ step: 0, ...motion, action: { pedal: 0.5, steering: 0.25, gear: 1 } }],
        reward: 1, discount: 0, stepRewards: [1], stepDiscounts: [0] };
    model.beginRecordedIqlSequence([1, 1, 1, 1, 1, 1]);
    for (let i = 0; i < 5; i++) model.learnRecordedIql(sample);
    model.endSequence(true);
    expect(groups('iqlHidden')).toEqual([2, 2, 1]);
    expect(groups('iqlDeltas')).toEqual([2, 2, 1]);
    expect(groups('advanceRecordedAdam')).toEqual([1]);
    expect(groups('sacTargetUpdate')).toEqual([1]);
});

it.each(['qr-sac', 'iql'] as const)('packs the current overlap rate and discounted reverse costs for the %s actor', async method => {
    const { model, input, device, config, compute } = await setup({ features: ['vision', 'gear', 'centerline'] });
    config.aggression = 75;
    config.recordedGpuBatchSize = 2;
    const times = config.actions.planTimesSeconds;
    const sample = (gears: (number | undefined)[]) => {
        const observation = input();
        observation.features[0] = 3 / config.observation.gearScale;
        const plan = gears.map((measuredGear, step) => ({ step, measuredGear, ...motion, action: { pedal: 0, steering: 0, gear: 1 } }));
        return { input: observation, plan, reward: 0, discount: 0, stepRewards: gears.map(() => 0), stepDiscounts: gears.map(() => 0) };
    };
    const short = sample([undefined, 0, 1, -1, 2]);
    const full = sample(times.map((_, i) => i === times.length - 1 ? 4 : 1));
    const calibration = [1, 1, 1, 1, 1, 1] as const;
    if (method === 'iql') {
        model.beginRecordedIqlSequence(calibration);
        model.learnRecordedIql(short);
        model.learnRecordedIql(full);
    } else {
        model.beginRecordedQrSacSequence(calibration);
        model.learnRecordedQrSac(short);
        model.learnRecordedQrSac(full);
    }
    model.endSequence(true);
    const pipeline = method === 'iql' ? 'Driving iqlActorGradient' : 'Driving qrActorGradient';
    const index = compute.setPipeline.mock.calls.findIndex(([{ label }]) => label === pipeline);
    const origins = compute.setBindGroup.mock.calls[index][1].entries[method === 'iql' ? 4 : 6].resource.buffer;
    const { discount, discountIntervalSeconds } = config.learning;
    const cost = (time: number) => 0.1 * discount ** (time / discountIntervalSeconds);
    expect(device.queue.writeBuffer).toHaveBeenCalledWith(origins, 0, new Float32Array([
        0, 0, short.plan.length, 0.75, cost(0), 0, 0, 0, cost(times[4]), ...Array(times.length - short.plan.length).fill(0),
        0, 0, full.plan.length, 0.75, ...Array(times.length - 1).fill(0), cost(times[times.length - 1]),
    ]));
});

it('uses recorded returns and a single actor plan for IQL without drawing random controls', async () => {
    const random = jest.fn(() => 0.25);
    const { model, input, device, config, compute, groups } = await setup({ random });
    config.recordedGpuBatchSize = 2;
    const plan = config.actions.planTimesSeconds.map((_, step) => ({ step, ...motion,
        action: { pedal: 0.5, steering: 0.25, gear: 1 },
    }));
    model.beginRecordedIqlSequence([1, 1, 1, 1, 1, 1]);
    random.mockClear(); // Exclude network initialization.
    model.learnRecordedIql({ input: input(), plan: plan.slice(0, 2), reward: 1, discount: 0,
        stepRewards: [2, -2], stepDiscounts: [0.5, 0] });
    model.learnRecordedIql({ input: input(), plan, reward: 5, discount: 0,
        stepRewards: plan.map(({ step }) => step === plan.length - 1 ? 5 : 0),
        stepDiscounts: plan.map(({ step }) => step === plan.length - 1 ? 0 : 1) });
    model.endSequence(true);
    expect(groups('qrSample')).toEqual([]);
    expect(groups('applyQrSpreadAdam')).toEqual([]);
    expect(groups('sacTargetUpdate')).toEqual([1]);
    expect(groups('recordedImitationGradient')).toEqual([]);
    expect(groups('iqlActorGradient')).toEqual([2]);
    expect(groups('output')).toEqual([2, 2]); // Current controls and motion only.
    const bindings = (name: string): GPUBuffer[] => {
        const call = compute.setBindGroup.mock.calls.find((_, i) => compute.setPipeline.mock.calls[i][0].label === 'Driving ' + name)!;
        return call[1].entries.map(({ resource }: GPUBindGroupEntry) => (resource as GPUBufferBinding).buffer);
    };
    expect(random).not.toHaveBeenCalled();
    const [outputs, measured, policy] = bindings('iqlPolicyPlan');
    expect(outputs).toBe(bindings('output')[3]);
    expect(measured).toBe(bindings('recordedMotionGradient')[1]);
    expect(policy.size).toBe(2 * plan.length * 4 * Float32Array.BYTES_PER_ELEMENT);
    const [online, targets, states, replay, actorPlan, hidden] = bindings('iqlHidden');
    expect(states.size).toBe(2 * config.network.hiddenUnits * 4);
    expect(replay).toBe(measured);
    expect(actorPlan).toBe(policy);
    expect(online.size).toBe(3 * targets.size / 2); // Online Q1, Q2 and V vs. target Q1 and Q2.
    expect(bindings('sacTargetUpdate').slice(0, 2)).toEqual([online, targets]);
    expect(bindings('iqlValues').slice(0, 3)).toEqual([online, targets, hidden]);
    expect(bindings('iqlCriticGradient').slice(0, 3)).toEqual([states, measured, hidden]);
    const actor = bindings('iqlActorGradient');
    expect(actor.slice(0, 4)).toEqual([online, policy, bindings('iqlDeltas')[3], bindings('recordedPlanHiddenGradient')[2]]);
    const origins = device.queue.writeBuffer.mock.calls.find(([buffer]) => buffer === actor[4])[2];
    expect([origins[2], origins[4 + plan.length + 2]]).toEqual([2, plan.length]);
    const timing = device.queue.writeBuffer.mock.calls.find(([buffer]) => buffer === actor[5])[2];
    expect(Array.from(timing.slice(0, 2))).toEqual([100, 1]);
    expect(timing[2 * plan.length - 1]).toBeCloseTo(config.learning.discount ** (5 / config.learning.discountIntervalSeconds));
    const transition = bindings('iqlLoss')[1];
    const [, , intervals] = device.queue.writeBuffer.mock.calls.find(([buffer]) => buffer === transition);
    const row = 2 * (plan.length + 1);
    expect(intervals).toHaveLength(2 * row);
    expect(intervals.slice(0, row)).toEqual(new Float32Array([1, 0, 2, 0.5, -2, 0, ...Array(row - 6).fill(0)]));
    expect(intervals.slice(row, row + 4)).toEqual(new Float32Array([5, 0, 0, 1]));
    expect(intervals.slice(-2)).toEqual(new Float32Array([5, 0]));
});

it('drops pending and submitted samples on cancellation and flushes a smaller next update', async () => {
    const { model, input, config, groups } = await setup();
    config.recordedGpuBatchSize = 3;
    const calibration = [1, 1, 1, 1, 1, 1] as const;
    const sample = { input: input(1), plan: [{ step: 0, ...motion, action: { pedal: 0.5, steering: 0.25, gear: 1 } }] };
    model.beginRecordedImitationSequence(calibration, false);
    for (let i = 0; i < 4; i++) model.learnRecordedImitation(sample);
    model.endSequence(false);
    expect(groups('recordedImitationGradient')).toEqual([3]);
    expect(groups('advanceRecordedAdam')).toEqual([]);
    model.beginRecordedImitationSequence(calibration, false);
    model.learnRecordedImitation(sample);
    model.learnRecordedImitation(sample);
    model.endSequence(true);
    expect(groups('recordedImitationGradient')).toEqual([3, 2]);
    expect(groups('advanceRecordedAdam')).toEqual([1]);
    expect(groups('gruWeightGradient')).toEqual([]);
});

it.each([[1, 1], [51, 128], [64, 256]])('packs independent QR networks for %i steps with %i hidden units', (steps, hidden) => {
    const config = cloneConfig();
    config.network.hiddenUnits = hidden;
    config.actions.planTimesSeconds = Array.from({ length: steps }, (_, i) => i / 10);
    const size = (controls: number, units: number) => (hidden + 4 * controls + 1) * units + DRIVING_QR_QUANTILES * (units + 1);
    const plan = size(steps, hidden);
    const stepSizes = config.actions.planTimesSeconds.map((_, i) => size(i + 1, Math.min(hidden, 16)));
    expect(drivingQrPlanCriticWeightCount(config)).toBe(plan);
    expect(drivingQrCriticWeightCount(config)).toBe(stepSizes.reduce((sum, n) => sum + n, plan));
});

it('keeps QR-SAC actor gradients separate and resets optimizer history across imitation and IQL', async () => {
    const { model, input, device, config, compute } = await setup();
    const calibration = [0.5, 0.25, 0.25, 0.125, 0.25, 0.5] as const;
    const plan = config.actions.planTimesSeconds.map((_, step) => ({ step, ...motion,
        action: { pedal: 0.5, steering: 0.25, gear: 1 },
    }));
    const sample = input();
    model.beginRecordedQrSacSequence(calibration);
    model.learnRecordedQrSac({ input: sample, plan, reward: 1, discount: 0,
        stepRewards: plan.map(({ step }) => Number(step === plan.length - 1)),
        stepDiscounts: plan.map(({ step }) => step === plan.length - 1 ? 0 : 1) });
    model.learnRecordedQrSac({ input: sample, plan: plan.slice(0, 3), reward: -1, discount: 0,
        stepRewards: [1, -2, -4], stepDiscounts: [0.5, 0.5, 0.5] });
    model.endSequence(true);

    const pipelines = compute.setPipeline.mock.calls.map(([{ label }]) => label);
    const bindings = (name: string) => compute.setBindGroup.mock.calls[pipelines.indexOf('Driving ' + name)][1]
        .entries.map(({ resource }: { resource: GPUBufferBinding }) => resource.buffer) as GPUBuffer[];
    expect(pipelines).not.toContain('Driving recordedImitationGradient');
    expect(pipelines).toContain('Driving qrCriticGradient');
    expect(pipelines).toContain('Driving sacTargetUpdate');
    const actor = bindings('qrActorGradient');
    const forecast = bindings('recordedMotionGradient');
    expect(bindings('recordedPlanHiddenGradient').slice(2, 4)).toEqual([actor[4], forecast[2]]);
    const transitionBuffer = bindings('qrLoss')[2];
    const heads = plan.length + 1;
    expect(transitionBuffer.size).toBe((2 * heads + 3 * plan.length) * 4);
    const returns = device.queue.writeBuffer.mock.calls
        .filter(([buffer]) => buffer === transitionBuffer)
        .map(([, , data]) => data.slice(0, 2 * heads));
    expect(returns[0]).toEqual(new Float32Array([1, 0, ...plan.slice(1).flatMap(() => [0, 1]), 1, 0]));
    expect(returns[1]).toEqual(new Float32Array([-1, 0, 1, 0.5, -2, 0.5, -4, 0, ...Array(2 * heads - 8).fill(0)]));
    const [online, targets, states, , hidden] = bindings('qrHidden');
    expect(online.size).toBe(2 * drivingQrCriticWeightCount(config) * 4);
    expect(targets.size).toBe(online.size);
    expect(states.size).toBe(2 * config.network.hiddenUnits * 4);
    expect(hidden.size).toBe(6 * (config.network.hiddenUnits + plan.length * drivingQrStepUnits(config)) * 4);
    expect(bindings('qrLoss')[0].size).toBe(6 * heads * DRIVING_QR_QUANTILES * 4);
    expect(bindings('qrLoss')[4]).toBe(forecast[1]);
    expect(bindings('qrDeltas')[4]).toBe(forecast[1]);
    expect(compute.dispatchWorkgroups.mock.calls[pipelines.indexOf('Driving qrLoss')]).toEqual([heads, 1]);
    expect(compute.dispatchWorkgroups.mock.calls[pipelines.indexOf('Driving qrCriticGradient')][1]).toBe(2 * heads);
    expect(actor).not.toContain(transitionBuffer);
    const clears = () => device.createCommandEncoder.mock.results.flatMap(({ value }) =>
        value.clearBuffer.mock.calls.map(([buffer]: [GPUBuffer]) => buffer));
    expect(clears().filter(buffer => buffer === actor[4])).toHaveLength(2);
    const [, , , first, second, decay] = bindings('applyRecordedActorAdam');
    expect(clears()).not.toContain(first);
    device.queue.writeBuffer.mockClear();
    model.beginRecordedImitationSequence(calibration, true);
    model.learnRecordedImitation({ input: sample, plan });
    model.endSequence(true);
    expect(clears()).toEqual(expect.arrayContaining([first, second]));
    expect(device.queue.writeBuffer).toHaveBeenCalledWith(decay, 0, new Float32Array([1, 1]));

    // Do not carry imitation momentum into a IQL actor update.
    device.createCommandEncoder.mockClear();
    device.queue.writeBuffer.mockClear();
    model.beginRecordedIqlSequence(calibration);
    model.learnRecordedIql({ input: sample, plan, reward: 1, discount: 0,
        stepRewards: plan.map(() => 1), stepDiscounts: plan.map(() => 0) });
    model.endSequence(true);
    expect(clears()).toEqual(expect.arrayContaining([first, second]));
    expect(device.queue.writeBuffer).toHaveBeenCalledWith(decay, 0, new Float32Array([1, 1]));
});

it('retains distinct interpolation actions instead of replacing them with a plan endpoint', async () => {
    const { model, input, device } = await setup();
    const { pass } = await model.forward(input());
    const analog = { step: 1, weight: 0.25, gearWeight: 0, action: { pedal: -0.4, steering: -0.4, gear: -1 },
        gear: -1, gears: { max: -1 } };
    device.queue.writeBuffer.mockClear();
    model.learnTransition(pass, input(), { ...transition, terminal: true, actions: [analog,
        { ...analog, action: { pedal: 0.8, steering: 0.2, gear: -1 }, weight: 0.5, gearWeight: 0.5, gears: { max: 1 } }, analog] });
    const data = device.queue.writeBuffer.mock.calls.map(([, , values]) => values)
        .filter((values): values is Float32Array => values instanceof Float32Array && values.length === 16);
    expect(data).toHaveLength(3);
    expect(data.map((values) => values[3])).toEqual([0, 0, 0]);
    expect(data.map((values) => values[5])).toEqual([0, 0.5, 0]);
    expect(data.map((values) => Array.from(values.slice(7, 9)))).toEqual([[2, 1], [2, 1], [2, 1]]);
    expect(data.map((values) => values[11])).toEqual([0, 0, 0]);
    expect(Array.from(data[1].slice(9, 12))).toEqual(Array.from(new Float32Array([0.8, 0.2, 0])));
    expect(Array.from(data[0].slice(9, 12))).toEqual(Array.from(data[2].slice(9, 12)));
    model.release(pass);
});

it('reuses buffers and bind groups across predictions, training, history lengths and vision sharing', async () => {
    const { model, input, allocations, device } = await setup();
    const tick = async () => {
        const { pass } = await model.forward(input(3, true));
        model.learnTransition(pass, input(3, true), transition);
        model.learnTransition(pass, input(0), { ...transition, terminal: true });
        model.release(pass);
        await model.weights();
    };
    await tick(); await tick(); // Both pass workspaces have now served both roles.
    const warmed = allocations();
    await tick(); await tick();
    expect(allocations()).toEqual(warmed);
    expect(device.queue.onSubmittedWorkDone).not.toHaveBeenCalled();
});

it('keeps retained decisions exclusive and ignores stale duplicate releases', async () => {
    const { model, input, device } = await setup();
    const first = (await model.forward(input())).pass;
    device.queue.writeBuffer.mockClear();
    const training = model.replay(input(3, true));
    model.learnTransition(training, input(), { ...transition, terminal: true });
    model.release(training);
    const second = (await model.forward(input())).pass;
    const retained = [first.features, first.states, first.count, first.outputs,
        ...first.vision.flatMap(({ offset, projection }) => [offset, ...Object.values(projection)])];
    expect(device.queue.writeBuffer.mock.calls.some(([buffer]) => retained.includes(buffer))).toBe(false);
    expect(second.features).not.toBe(first.features);
    model.release(first);
    const third = (await model.forward(input())).pass;
    expect(third.features).toBe(first.features);
    expect(third).not.toBe(first);
    model.release(first);
    const fourth = (await model.forward(input())).pass;
    expect(fourth.features).not.toBe(third.features);
    expect(fourth.features).not.toBe(second.features);
    expect(() => model.learnTransition(first, input(), transition)).toThrow(/already released/);
    [second, third, fourth].forEach((pass) => model.release(pass));
});

it('holds each staging buffer until its readback is copied and unmapped', async () => {
    const { model, input, mapping, buffers } = await setup();
    const firstMap = deferred<void>(), secondMap = deferred<void>();
    mapping.mockImplementationOnce(() => firstMap.promise).mockImplementationOnce(() => secondMap.promise);
    const first = model.forward(input()), second = model.forward(input());
    const staging = buffers().filter((buffer) => buffer.usage & GPUBufferUsage.MAP_READ);
    expect(staging).toHaveLength(2);
    expect(staging.every((buffer) => buffer.unmap.mock.calls.length === 0)).toBe(true);
    secondMap.resolve(); model.release((await second).pass);
    const third = await model.forward(input());
    expect(staging[0].mapAsync).toHaveBeenCalledTimes(1);
    expect(staging[1].mapAsync).toHaveBeenCalledTimes(2);
    model.release(third.pass);
    firstMap.resolve(); model.release((await first).pass);
    expect(staging[0].destroy).toHaveBeenCalledTimes(1); // Only one idle readback per size.
    expect(staging[1].destroy).not.toHaveBeenCalled();
});

it('retires a failed readback and recovers without leaking the forward lease', async () => {
    const { model, input, mapping, buffers } = await setup();
    mapping.mockRejectedValueOnce(new Error('mapping failed'));
    await expect(model.forward(input())).rejects.toThrow('mapping failed');
    const failed = buffers().find((buffer) => buffer.usage & GPUBufferUsage.MAP_READ)!;
    expect(failed.destroy).toHaveBeenCalledTimes(1);
    const { pass } = await model.forward(input()); model.release(pass);
    expect(failed.mapAsync).toHaveBeenCalledTimes(1);
    model.dispose();
    expect(buffers().every((buffer) => buffer.destroy.mock.calls.length === 1)).toBe(true);
});

it('retires partial workspaces when allocation fails', async () => {
    const { model, input, device, buffers } = await setup();
    const create = device.createBuffer.getMockImplementation()!;
    device.createBuffer.mockImplementationOnce(create).mockImplementationOnce(() => { throw new Error('allocation failed'); });
    await expect(model.forward(input())).rejects.toThrow('allocation failed');
    const partial = buffers().slice(-1)[0];
    expect(partial.destroy).toHaveBeenCalledTimes(1);
    const { pass } = await model.forward(input()); model.release(pass);
    model.dispose();
    expect(buffers().every((buffer) => buffer.destroy.mock.calls.length === 1)).toBe(true);
});

it('bounds idle forward workspaces after a burst of retained decisions', async () => {
    const { model, input, buffers, allocations } = await setup();
    const passes: GpuPolicyPass[] = [];
    for (let i = 0; i < 5; i++) passes.push((await model.forward(input())).pass);
    passes.forEach((pass) => model.release(pass));
    expect(buffers().filter((buffer) => !buffer.destroy.mock.calls.length && passes.some((pass) => pass.features === buffer))).toHaveLength(3);
    const before = allocations()[0];
    for (let i = 0; i < 3; i++) model.release((await model.forward(input())).pass);
    expect(allocations()[0]).toBe(before);
    model.dispose();
    expect(buffers().every((buffer) => buffer.destroy.mock.calls.length === 1)).toBe(true);
});

it.each(['dispose', 'device loss'])('does not recycle resources after %s during a pending map', async (failure) => {
    const { model, input, mapping, lost, device, buffers } = await setup();
    const retained = (await model.forward(input())).pass;
    model.learnTransition(retained, input(), { ...transition, terminal: true });
    const pending = deferred<void>();
    mapping.mockImplementationOnce(() => pending.promise);
    const prediction = model.forward(input());
    if (failure === 'dispose') model.dispose();
    else { lost.resolve({ reason: 'destroyed', message: 'test loss' }); await Promise.resolve(); }
    pending.resolve();
    await expect(prediction).rejects.toThrow(failure === 'dispose' ? /released/ : /GPU lost/);
    model.release(retained);
    await expect(model.forward(input())).rejects.toThrow();
    model.dispose(); model.dispose(); model.release(retained);
    expect(device.destroy).toHaveBeenCalledTimes(1);
    expect(buffers().every((buffer) => buffer.destroy.mock.calls.length === 1)).toBe(true);
});
