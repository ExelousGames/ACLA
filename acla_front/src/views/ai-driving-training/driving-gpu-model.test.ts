import { DrivingGpuModel, GpuPolicyPass } from './driving-gpu-model';
import { DrivingPolicy } from './driving-policy';
import { cloneConfig, drivingPolicyInputs, drivingMemorySlots, drivingObservationInputs } from './driving-model-config';
import { drivingMemoryInputs, drivingMemorySlotInputs } from './driving-memory';
import { drivingDemonstrationTargetStride, drivingRecordedTargetStride } from './driving-learning-shaders';
import { DRIVING_VISION_INPUTS } from './driving-vision-frame';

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

async function setup() {
    Object.assign(globalThis, { GPUBufferUsage: { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, STORAGE: 128 }, GPUMapMode: { READ: 1 } });
    const lost = deferred<Pick<GPUDeviceLostInfo, 'reason' | 'message'>>();
    const mapping = jest.fn(() => Promise.resolve());
    const compute = { setPipeline: jest.fn(), setBindGroup: jest.fn(), dispatchWorkgroups: jest.fn(), end: jest.fn() };
    const device = {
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
    config.network.hiddenUnits = 2;
    config.network.cameraProjectionUnits = 32;
    config.observation.features = ['vision', 'speed', 'centerline']; config.memory.features = ['vision', 'speed', 'centerline'];
    config.memory.windowMs = 400;
    const state = new DrivingPolicy({ game: 'acc', car: 'GT3', map: 'monza' }, drivingObservationInputs(config), () => 0.6, config).checkpoint().model;
    const model = await DrivingGpuModel.create(config, state);
    models.push(model);
    const input = (history = true, distinct = false) => {
        const bins = drivingMemorySlots(config), slot = drivingMemorySlotInputs(config);
        const features = new Array(drivingObservationInputs(config) + drivingMemoryInputs(config)).fill(0);
        const frame = { features: new Float32Array(DRIVING_VISION_INPUTS) };
        const vision = Array.from({ length: bins + 1 }, (_, i) => i < bins && !history ? null
            : distinct ? { features: frame.features.slice().fill((i + 1) / (bins + 1)) } : frame);
        for (let i = 0; i < bins; i++) { features[i * slot] = Number(history); features[i * slot + 1] = (i + 1) / bins; }
        return { features, vision };
    };
    const allocations = () => [device.createBuffer.mock.calls.length, device.createBindGroup.mock.calls.length];
    const buffers = () => device.createBuffer.mock.results.filter(({ type }) => type === 'return').map(({ value }) => value);
    return { model, device, config, input, allocations, buffers, mapping, lost, compute };
}

it('projects each history frame in chronological order and never uploads RGB', async () => {
    const { model, device, config, input, compute } = await setup();
    const sample = input(true, true);
    device.queue.writeBuffer.mockClear();
    const { pass } = await model.forward(sample);
    expect(pass.steps).toBe(3);
    expect(pass.vision).toHaveLength(3);
    const uploaded = device.queue.writeBuffer.mock.calls
        .filter(([buffer]) => pass.vision.some(({ projection }) => projection.input === buffer))
        .map(([, , values]) => values);
    expect(uploaded).toEqual([sample.vision[1]!.features, sample.vision[0]!.features, sample.vision[2]!.features]);
    const offsets = device.queue.writeBuffer.mock.calls
        .filter(([buffer]) => pass.vision.some(({ offset }) => offset === buffer))
        .map(([, , values]) => values[0]);
    expect(offsets).toEqual([2, 2 + drivingPolicyInputs(config), 2 + 2 * drivingPolicyInputs(config)]);
    expect(compute.setPipeline.mock.calls.map(([pipeline]) => pipeline.label).filter((label) => label.startsWith('Driving camera')))
        .toEqual(Array.from({ length: 3 }, () => ['Driving cameraProject', 'Driving cameraNormalize']).flat());
    model.release(pass);
});

const targets = [{ step: 0, action: { pedal: -0.1, steering: -0.3, gear: 1 } }];
const transition = { reward: 1, elapsedSeconds: 0.2, terminal: false,
    nextGears: { max: -1 },
    actions: [{ step: 0, weight: 0.25, action: { pedal: -0.2, steering: -0.2, gear: -1 }, gear: -1, gears: { max: 1 } },
        { step: 2, weight: 0.75, action: { pedal: -0.4, steering: -0.4, gear: 1 }, gear: 1, gears: { max: 1 } }] };

it('queues predictions in episode order and does not remember a failed capture', async () => {
    const { model, input, mapping } = await setup();
    const episode = {};
    const frame = (capturedAt: number, historyTimes: [number, number] | [null, null]) => ({
        ...input(historyTimes[0] !== null), recurrent: { episode, capturedAt, historyTimes },
    });
    const firstMap = deferred<void>();
    mapping.mockImplementationOnce(() => firstMap.promise);
    const first = model.forward(frame(200, [null, null]));
    const second = model.forward(frame(450, [200, 50]));
    expect(mapping).toHaveBeenCalledTimes(1);
    firstMap.resolve();
    model.release((await first).pass);
    const next = (await second).pass;
    expect(next.steps).toBe(1);
    model.release(next);
    const duplicate = (await model.forward(frame(450, [200, 50]))).pass;
    expect(duplicate.steps).toBe(0);
    model.release(duplicate);

    mapping.mockRejectedValueOnce(new Error('Readback failed'));
    await expect(model.forward(frame(600, [450, 200]))).rejects.toThrow('Readback failed');
    const afterFailure = (await model.forward(frame(700, [600, 450]))).pass;
    expect(afterFailure.steps).toBe(2);
    model.release(afterFailure);
});

it('evaluates recorded history from a fresh state without updating the recurrent cache', async () => {
    const { model, config, input, device } = await setup();
    const episode = {};
    const first = { ...input(false), recurrent: { episode, capturedAt: 100, historyTimes: [null, null] } };
    model.release((await model.forward(first)).pass);

    const second = { ...input(), recurrent: { episode, capturedAt: 200, historyTimes: [100, 0] },
        recordedHistory: [{ capturedAt: 100, features: first.features.slice(-drivingObservationInputs(config)), vision: first.vision[2]! }] };
    device.queue.writeBuffer.mockClear();
    await model.predictRecorded(second);
    const count = device.queue.writeBuffer.mock.calls.find(([, , values]) => values instanceof Uint32Array);
    expect(Array.from(count?.[2] ?? [])).toEqual([2]);

    const sequential = await model.forward(second);
    expect(sequential.pass.steps).toBe(1);
    model.release(sequential.pass);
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

it('uploads four directional targets with equal slot weights and masks unknown gear labels', async () => {
    const { model, input, device, config, compute } = await setup();
    const finalStep = config.actions.planTimesSeconds.length - 1;
    device.queue.writeBuffer.mockClear();
    model.learnTargets(input(), [
        { step: 0, action: { pedal: 0, steering: 0, gear: -1 } },
        { step: 1, action: { pedal: -0.75, steering: 0.125, gear: 1 } },
        { step: finalStep, action: { pedal: 0.5, steering: -0.25, gear: 1 }, gearWeight: 0 },
    ], false, 'recorded');
    const stride = drivingRecordedTargetStride;
    const target = device.queue.writeBuffer.mock.calls.map(([, , values]) => values).find((values) =>
        values instanceof Float32Array && values.length === config.actions.planTimesSeconds.length * stride);
    expect(Array.from(target.slice(0, 3 * stride))).toEqual([
        1, 0, 0, 0, 0, 0, 1,
        1, 0, 0.75, 0.125, 0, 1, 1,
        0, 0, 0, 0, 0, 0, 0,
    ]);
    expect(Array.from(target.slice(finalStep * stride))).toEqual([1, 0.5, 0, 0, 0.25, 1, 0]);
    expect(compute.setPipeline.mock.calls.map(([{ label }]) => label)).toContain('Driving recordedDemonstrationGradient');
});

it('retains signed action targets and the standard imitation shader outside recorded training', async () => {
    const { model, input, device, config, compute } = await setup();
    device.queue.writeBuffer.mockClear();
    model.learnTargets(input(), [{ step: 0, action: { pedal: -0.75, steering: 0.125, gear: 1 } }]);
    const stride = drivingDemonstrationTargetStride;
    const target = device.queue.writeBuffer.mock.calls.map(([, , values]) => values).find((values) =>
        values instanceof Float32Array && values.length === config.actions.planTimesSeconds.length * stride);
    expect(Array.from(target.slice(0, stride))).toEqual([1, -0.75, 0.125, 1, 1]);
    expect(compute.setPipeline.mock.calls.map(([{ label }]) => label)).toContain('Driving demonstrationGradient');
});

it('uses recorded behavior at both critic states and only dispatches critic weight updates', async () => {
    const { model, input, device, compute, mapping } = await setup();
    const current = { input: input(), action: { pedal: -0.5, steering: 0.25, gear: 1 } };
    const next = { input: input(false), action: { pedal: 0.75, steering: -0.25, gear: -1 } };
    model.beginRecordedCriticSequence();
    model.learnRecordedCriticTransition({ ...current, reward: 1, elapsedSeconds: 0.25, next });
    model.learnRecordedCriticTransition({ ...next, reward: -2, elapsedSeconds: 0.5 });
    model.endSequence(true);

    const uploaded = device.queue.writeBuffer.mock.calls.map(([, , values]) => values)
        .filter((values): values is Float32Array => values instanceof Float32Array && values.length === 15);
    expect(uploaded.map((values) => Array.from(values))).toEqual([
        [1, 0.25, 0, 0, 0, 0, 1, 0, 0, -0.5, 0.25, 1, 0.75, -0.25, 0],
        [-2, 0.5, 1, 0, 0, 0, 1, 0, 0, 0.75, -0.25, 0, 0, 0, 0],
    ]);
    const recordedCriticForwards = compute.setPipeline.mock.calls.flatMap(([{ label }], index) =>
        label === 'Driving sacRecordedCriticForward' ? [compute.dispatchWorkgroups.mock.calls[index][0]] : []);
    expect(recordedCriticForwards).toEqual([4, 2]);
    const labels = compute.setPipeline.mock.calls.map(([{ label }]) => label);
    expect(labels.filter((label) => label.startsWith('Driving sac'))).toEqual([
        'Driving sacRecordedCriticForward', 'Driving sacRecordedCriticLoss', 'Driving sacCriticWeightGradient',
        'Driving sacRecordedCriticForward', 'Driving sacRecordedCriticLoss', 'Driving sacCriticWeightGradient',
        'Driving sacTargetUpdate',
    ]);
    expect(labels).not.toContain('Driving output');
    expect(labels.filter((label) => label === 'Driving applyGradient')).toHaveLength(1);
    expect(mapping).not.toHaveBeenCalled();
    const [, normBindings] = compute.setBindGroup.mock.calls[labels.indexOf('Driving gradientGlobalNorm')];
    const sampleCount = normBindings.entries[1].resource.buffer;
    expect(device.queue.writeBuffer).toHaveBeenCalledWith(sampleCount, 0, new Uint32Array([2]));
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
        const { pass } = await model.forward(input(true, true));
        model.learnTransition(pass, input(true, true), transition);
        model.learnTransition(pass, input(false), { ...transition, terminal: true });
        model.learnTargets(input(true, true), targets);
        model.learnTargets(input(false), targets);
        model.learnTargets(input(), targets);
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
    model.learnTargets(input(true, true), targets);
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
    model.learnTargets(input(), targets);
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
