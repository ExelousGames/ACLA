// Run: npx electron scripts/check-driving-gpu.cjs
// Add --soak for 1,000 training cycles each on default and saturated models.
// Add --target-gears for the direction distributions, SAC, and recorded direction target checks.
// Real hardware WGSL gradients, training, checkpoint and latency checks. No simulator controls.
const { app, BrowserWindow } = require('electron');
const fs = require('fs');
const path = require('path');
const http = require('http');
const ts = require('typescript');
const root = path.resolve(__dirname, '../src');
const modules = new Map();
function bundleModule(id) {
    if (modules.has(id)) return;
    modules.set(id, '');
    const filename = ['.ts', '.tsx', '.json', '.js'].map(extension => path.join(root, id + extension)).find(fs.existsSync);
    if (!filename) throw new Error(`Cannot bundle ${id}`);
    let code = filename.endsWith('.json') ? `module.exports = ${fs.readFileSync(filename, 'utf8')};`
        : ts.transpileModule(fs.readFileSync(filename, 'utf8'), {
            compilerOptions: { target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
        }).outputText;
    code = code.replace(/require\("([^"]+)"\)/g, (_, name) => {
        const resolved = name.startsWith('.') ? path.posix.normalize(path.posix.join(path.posix.dirname(id), name)) : name;
        const dependency = resolved.replace(/\.json$/, '');
        bundleModule(dependency);
        return `require(${JSON.stringify(dependency)})`;
    });
    modules.set(id, code);
}
bundleModule('views/ai-driving-training/driving-policy');
bundleModule('views/ai-driving-training/driving-memory');
const bundle = `const modules = {${Array.from(modules, ([id, code]) => `${JSON.stringify(id)}: function(require, module, exports) {\n${code}\n}`).join(',')}}, cache = {};
function require(id) { if (!cache[id]) { const module = cache[id] = { exports: {} }; modules[id](require, module, module.exports); } return cache[id].exports; }`;
const server = http.createServer((_req, res) => res.end('<!doctype html><title>Driving GPU checks</title>'));

async function checks(soakIterations, targetGearsOnly) {
    const { DrivingPolicy } = require('views/ai-driving-training/driving-policy');
    const { cloneConfig: cloneModelConfig, DEFAULT_DRIVING_CONFIG, DRIVING_ANALOG_AXES, DRIVING_GEAR_COUNT, DRIVING_FORWARD_TARGET, DRIVING_HISTORY_FRAMES, DRIVING_MIN_GEAR,
        drivingCameraInputs, drivingGearIndex: gearIndex, drivingGearFromIndex,
        drivingObservationInputs, drivingPolicyInputs } = require('views/ai-driving-training/driving-model-config');
    const { sacPolicySampleFloats } = require('views/ai-driving-training/driving-sac-shaders');
    const { drivingPlanOutputCount, drivingPlanStepOutputCount } = require('views/ai-driving-training/driving-plan-state');
    const { DRIVING_CAMERA_CONV_HEIGHT, DRIVING_CAMERA_CONV_OUTPUTS, DRIVING_CAMERA_CONV_WIDTH,
        DRIVING_CAMERA_FILTERS, DRIVING_CAMERA_KERNEL_SIZE, DRIVING_VISION_HEIGHT, DRIVING_VISION_WIDTH,
        drivingCameraConvInputs, drivingVisionInputs } = require('views/ai-driving-training/driving-vision-frame');
    const classNames = ['grass', 'track', 'curb', 'white line', 'pit lane', 'car', 'sky', 'car pack', 'fence'];
    const DRIVING_VISION_CHANNELS = classNames.length + 1;
    const DRIVING_VISION_INPUTS = drivingVisionInputs(classNames.length);
    const DRIVING_CAMERA_CONV_INPUTS = drivingCameraConvInputs(classNames.length);
    const cloneConfig = (source = { ...DEFAULT_DRIVING_CONFIG, segmentationLabels: classNames }) => cloneModelConfig(source);
    const encoderWeightKeys = ['cameraConvolutionWeights', 'cameraProjectionWeights', 'cameraNormWeights', 'gruWeights', 'gruNormWeights'];
    const allWeightKeys = [...encoderWeightKeys, 'outputWeights'];
    const actionOutputs = DEFAULT_DRIVING_CONFIG.actions.outputs.length;
    const planStride = drivingPlanStepOutputCount(DEFAULT_DRIVING_CONFIG);
    const controlRows = (step, start = 0) => [step * planStride + start, step * planStride + actionOutputs];
    const motionRows = (step) => [step * planStride + actionOutputs, (step + 1) * planStride];
    const planMotion = { speedKmh: 144, localVelocity: [-20, 15, 40] };
    const idleMotion = { speedKmh: 0, localVelocity: [0, 0, 0] };
    const demonstrationTarget = (action, motion = planMotion) => ({ action, ...motion });
    const normalizedMotion = ({ speedKmh, localVelocity }, { observation }) =>
        [speedKmh / observation.speedScale, ...localVelocity.map(v => v / observation.velocityScale)];
    const gearRow = gear => DRIVING_ANALOG_AXES + gearIndex(gear);
    // Exercise the optional unnormalized encoder as well as the default encoder.
    const unnormalizedConfig = (source) => {
        const config = cloneConfig(source);
        config.network.cameraLayerNorm = config.network.gruLayerNorm = false;
        config.learning.gradientNormLimit = 1e6;
        return config;
    };
    const assert = (condition, label) => { if (!condition) throw new Error(label); };
    const errors = [];
    let readbacks = 0;
    let bufferAllocations = 0, bindGroupAllocations = 0;
    const createBuffer = GPUDevice.prototype.createBuffer, createBindGroup = GPUDevice.prototype.createBindGroup;
    GPUDevice.prototype.createBuffer = function (...args) { bufferAllocations++; return createBuffer.apply(this, args); };
    GPUDevice.prototype.createBindGroup = function (...args) { bindGroupAllocations++; return createBindGroup.apply(this, args); };
    const allocations = () => [bufferAllocations, bindGroupAllocations];
    const mapAsync = GPUBuffer.prototype.mapAsync;
    GPUBuffer.prototype.mapAsync = function (...args) { readbacks++; return mapAsync.apply(this, args); };
    const withoutReadbacks = async (label, train) => {
        const before = readbacks;
        await train();
        assert(readbacks === before, `${label}: learning must not read GPU buffers back to the CPU`);
    };
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    assert(adapter && !adapter.info.isFallbackAdapter, 'A hardware GPU is required');
    const close = (a, b, label, tolerance = 0.00003) => {
        assert(a.length === b.length, `${label}: shape`);
        let maximum = 0;
        for (let i = 0; i < a.length; i++) maximum = Math.max(maximum, Math.abs(a[i] - b[i]));
        assert(Number.isFinite(maximum) && maximum < tolerance, `${label}: max error ${maximum}`);
        return maximum;
    };
    const compare = (a, b, label) => {
        assert(a.model.steps === b.model.steps, `${label}: steps`);
        assert(a.model.criticPretrainingSteps === b.model.criticPretrainingSteps, `${label}: recorded critic steps`);
        for (const key of allWeightKeys) {
            if (!a.model[key] && !b.model[key]) continue;
            close(a.model[key].flat(2), b.model[key].flat(2), `${label}/${key}`);
        }
        for (const key of ['logStds', 'criticWeights', 'targetCriticWeights']) close(a.model.sac[key].flat(), b.model.sac[key].flat(), `${label}/sac/${key}`);
        for (const key of Object.keys(a.model.sac.targetEncoder)) close(a.model.sac.targetEncoder[key].flat(2), b.model.sac.targetEncoder[key].flat(2), `${label}/sac/targetEncoder/${key}`);
    };
    const changed = (a, b) => {
        const prior = b.flat(2);
        return a.flat(2).some((value, i) => value !== prior[i]);
    };
    const finite = (checkpoint) => {
        for (const key of allWeightKeys) {
            if (!checkpoint.model[key]) continue;
            assert(checkpoint.model[key].flat(2).every(Number.isFinite), `Finite ${key}`);
        }
        assert([checkpoint.model.sac.logStds, checkpoint.model.sac.criticWeights,
            checkpoint.model.sac.targetCriticWeights, ...Object.values(checkpoint.model.sac.targetEncoder)]
            .flat(3).every(Number.isFinite), 'Finite SAC parameters and targets');
    };
    const predict = async (policy, input, gears) => {
        const decision = await policy.decideAsync(input, false, gears);
        policy.releaseDecision(decision);
        return decision;
    };
    const assertTrained = (before, after, label) => {
        assert(changed(before.model.cameraConvolutionWeights, after.model.cameraConvolutionWeights), `${label}: convolution`);
        assert(changed(before.model.cameraProjectionWeights, after.model.cameraProjectionWeights), `${label}: spatial projection`);
        const h = after.configuration.network.hiddenUnits;
        for (let gate = 0; gate < 3; gate++) {
            assert(changed(before.model.gruWeights.slice(gate * h, (gate + 1) * h),
                after.model.gruWeights.slice(gate * h, (gate + 1) * h)), `${label}: GRU gate ${gate}`);
        }
        finite(after);
    };
    const create = async (config, checkpoint) => {
        let seed = 42;
        const random = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
        const policy = checkpoint ? DrivingPolicy.restore(checkpoint)
            : new DrivingPolicy({ game: 'acc', car: 'GT3', map: 'monza' }, drivingObservationInputs(config), random, config);
        await policy.initializeGpu();
        policy.gpu.random = () => 0.61;
        policy.gpu.device.addEventListener('uncapturederror', event => errors.push(event.error.message));
        return policy;
    };
    const makeInput = (config, frame = 0, includeHistory = true, distinct = false) => {
        const features = Array.from({ length: drivingObservationInputs(config) }, (_, i) => Math.sin(i * 0.7) * 0.2);
        const frameFeatures = Float32Array.from({ length: DRIVING_VISION_INPUTS }, (_, i) => ((i * 17 + frame * 31) % 256) / 255);
        const vision = { classNames, features: frameFeatures };
        const history = includeHistory ? Array.from({ length: DRIVING_HISTORY_FRAMES }, (_, index) => ({
            capturedAt: 100 * (index + 1),
            vision: distinct ? { classNames, features: Float32Array.from(frameFeatures,
                (value, i) => (value + (index * 19 + i % 7) / 255) % 1) } : vision,
        })) : [];
        return { features, vision, history };
    };
    const reverseOnly = { max: DRIVING_MIN_GEAR }, bothDirections = { max: DRIVING_FORWARD_TARGET };
    const action = { pedal: 0.7, steering: -0.3, gear: DRIVING_FORWARD_TARGET };
    const credits = (decision, steps = decision.plan.map((_, step) => step)) => steps.map(step =>
        ({ step, weight: 1 / steps.length, action: decision.plan[step].action, gear: decision.plan[step].action.gear, gears: decision.plan[step].gears }));

    const explorationConfig = unnormalizedConfig();
    explorationConfig.learning.explorationMode = 'random';
    explorationConfig.network.hiddenUnits = 1;
    explorationConfig.network.cameraProjectionUnits = 1;
    const explorationSeed = new DrivingPolicy({ game: 'acc', car: 'GT3', map: 'monza' },
        drivingObservationInputs(explorationConfig), () => 0.5, explorationConfig).checkpoint();
    explorationSeed.model.gruWeights[2][drivingPolicyInputs(explorationConfig) + 1] = 0.5;
    const freshExploration = await create(explorationConfig, explorationSeed);
    explorationSeed.model.sac.criticWeights = [
        [0.75, -1, 0.5, -1, 1, 0, 2, 0.1],
        [-0.5, -2, 0.25, -0.5, 0.5, 0, 1, -0.2],
    ];
    const restoredExploration = await create(explorationConfig, explorationSeed);
    freshExploration.random = restoredExploration.random = () => 0.98;
    const explorationInput = makeInput(explorationConfig, 0, false), beforeExploration = readbacks;
    const freshPlan = await freshExploration.decideAsync(explorationInput, true);
    const restoredPlan = await restoredExploration.decideAsync(explorationInput, true);
    assert(JSON.stringify(freshPlan.plan) === JSON.stringify(restoredPlan.plan), 'Restored critic weights do not change the sampled plan');
    assert(readbacks === beforeExploration + 2, 'Each exploration plan uses one actor readback');
    freshExploration.releaseDecision(freshPlan); restoredExploration.releaseDecision(restoredPlan);
    freshExploration.dispose(); restoredExploration.dispose();

    // Check the production kernels against a CPU oracle, including gate inputs
    // beyond the GPU tanh overflow threshold and a nonzero previous hidden state.
    const activationConfig = unnormalizedConfig();
    activationConfig.network.hiddenUnits = 1;
    activationConfig.network.cameraProjectionUnits = 1;
    const activationPolicy = await create(activationConfig), activationGpu = activationPolicy.gpu;
    const activationInputs = drivingPolicyInputs(activationConfig), columns = activationInputs + 2;
    const gateWeights = new Array(3 * columns).fill(0);
    for (let gate = 0; gate < 3; gate++) gateWeights[gate * columns] = 1;
    const hiddenWeights = [0.25, -0.5, 0.75];
    hiddenWeights.forEach((weight, gate) => { gateWeights[gate * columns + activationInputs] = weight; });
    const weights = activationGpu.upload(gateWeights), features = activationGpu.buffer(activationInputs * 4);
    const states = activationGpu.buffer(10 * 4), upstream = activationGpu.buffer(4), deltas = activationGpu.buffer(4 * 4);
    const sigmoid = x => 1 / (1 + Math.exp(-x));
    const activationValues = [-1e30, -1000, -100, -89, -88, -50, -10, -1, -0.001, 0, 0.001, 1, 10, 50, 88, 89, 100, 1000, 1e30];
    let activationCases = 0;
    for (const value of activationValues) {
        for (const previousHidden of [-1, 0, 1]) {
            const initial = new Float32Array(10); initial[0] = previousHidden;
            const dh = 0.125;
            activationGpu.device.queue.writeBuffer(features, 0, new Float32Array([value]));
            activationGpu.device.queue.writeBuffer(states, 0, initial);
            activationGpu.device.queue.writeBuffer(upstream, 0, new Float32Array([dh]));
            const commands = activationGpu.device.createCommandEncoder();
            activationGpu.dispatch(commands, 'forward', [weights, features, states, activationGpu.times[0]], 1);
            activationGpu.dispatch(commands, 'gateGradient', [states, upstream, deltas, activationGpu.times[0]], 1);
            activationGpu.dispatch(commands, 'resetGradient', [states, deltas, activationGpu.times[0]], 1);
            activationGpu.dispatch(commands, 'recurrentGradient', [weights, deltas, upstream, activationGpu.times[0]], 1);
            activationGpu.device.queue.submit([commands.finish()]);
            const actual = await activationGpu.download([states, deltas, upstream]);
            const x = Math.fround(value);
            const update = sigmoid(x + hiddenWeights[0] * previousHidden);
            const reset = sigmoid(x + hiddenWeights[1] * previousHidden);
            const recurrence = hiddenWeights[2] * previousHidden;
            const candidate = Math.tanh(x + reset * recurrence);
            close(Array.from(actual.slice(5, 10)), [update * previousHidden + (1 - update) * candidate,
                update, reset, candidate, recurrence], `Finite GRU activations at input ${value}, previous hidden ${previousHidden}`);
            const dUpdate = dh * (previousHidden - candidate) * update * (1 - update);
            const dCandidate = dh * (1 - update) * (1 - candidate * candidate);
            const dReset = dCandidate * recurrence * reset * (1 - reset);
            const dRecurrence = dCandidate * reset;
            const dHidden = dh * update + hiddenWeights[0] * dUpdate + hiddenWeights[1] * dReset + hiddenWeights[2] * dRecurrence;
            close(Array.from(actual.slice(10)), [dUpdate, dReset, dCandidate, dRecurrence, dHidden],
                `Finite GRU gradients at input ${value}, previous hidden ${previousHidden}`);
            activationCases++;
        }
    }
    activationPolicy.dispose();

    const results = [];
    for (const layout of ['default', 'custom', 'boundary']) {
        const config = unnormalizedConfig();
        config.learning.explorationMode = 'random';
        if (layout !== 'default') {
            config.observation.features = ['vision', 'speed', 'controls', 'centerline'];
            config.network.hiddenUnits = 7;
            config.actions.planTimesSeconds = [0, 0.5];
            config.learning.discount = 0.8;
            config.learning.discountIntervalSeconds = 0.3;
            config.learning.criticGradientLimit = 0.4;
            config.learning.policyGradientLimit = 0.7;
            config.learning.demonstrationGradientLimit = 0.5;
            config.learning.actorRate = 0.002;
            config.learning.criticRate = 0.003;
            config.learning.demonstrationRate = 0.004;
            config.learning.shiftTemperature = 0.5;
            config.learning.pedalExplorationSigma = 0.4;
            config.learning.steeringExplorationSigma = 0.8;
        }
        if (layout === 'boundary') {
            config.actions.planTimesSeconds = Array.from({ length: 32 }, (_, i) => i * 0.5);
            config.learning.actionEpsilon = 1e-9;
            config.learning.discount = 0;
        }
        const gpu = await create(config), input = makeInput(config), next = makeInput(config, 1);
        const initial = await gpu.checkpointAsync();
        gpu.gpu.device.pushErrorScope('validation');
        for (const retired of ['decide', 'learn', 'learnDemonstration', 'learnPlannedActions', 'gru', 'cameraEncoder']) {
            assert(!(retired in gpu), `Retired CPU implementation must be absent: ${retired}`);
        }
        for (const sample of [makeInput(config, 3, false), input]) {
            const a = await predict(gpu, sample, bothDirections), b = await predict(gpu, sample, bothDirections);
            close([a.value, ...a.plan.flatMap(step => step.means)], [b.value, ...b.plan.flatMap(step => step.means)], 'deterministic prediction');
            assert(a.plan.every(({ action, gearProbabilities }) => gearProbabilities.length === 2 && gearProbabilities.every(p => p > 0)
                && (action.gear === -1 || action.gear === 1)), 'Reverse and forward are the only direction targets');
            const reverse = await predict(gpu, sample, reverseOnly);
            close(reverse.plan[0].gearProbabilities, [1, 0], 'A reverse-only mask excludes forward');
        }
        await withoutReadbacks('demonstration', () => gpu.learnDemonstrationAsync(input, demonstrationTarget(action)));
        const demonstration = await gpu.checkpointAsync();
        assertTrained(initial, demonstration, 'demonstration');
        close(initial.model.outputWeights.slice(planStride).flat(), demonstration.model.outputWeights.slice(planStride).flat(), 'Only the demonstrated slot learns');
        await withoutReadbacks('distinct historical images', () => gpu.learnDemonstrationAsync(makeInput(config, 5, true, true), demonstrationTarget(action)));
        gpu.random = () => 0.99;
        for (const [reward, terminal, available] of [[0.8, false, bothDirections], [-20, false, reverseOnly],
            [20, true, reverseOnly], [-0.6, true, bothDirections]]) {
            const before = await gpu.checkpointAsync(), decision = await gpu.decideAsync(input, true, available);
            const following = terminal ? { features: [], vision: [] } : next;
            const executed = [0, decision.plan.length - 1];
            await withoutReadbacks('SAC', () => gpu.learnAsync(decision, reward, following, 0.35, credits(decision, executed), terminal));
            gpu.releaseDecision(decision);
            const after = await gpu.checkpointAsync();
            assertTrained(before, after, 'SAC');
            after.model.sac.criticWeights.forEach((rows, index) =>
                assert(changed(before.model.sac.criticWeights[index], rows), `SAC critic ${index} learns`));
            for (const key of ['criticWeights', 'targetCriticWeights']) assert(changed(before.model.sac[key], after.model.sac[key]), `SAC ${key} updates`);
            for (let step = 0; step < decision.plan.length; step++) {
                const from = before.model.outputWeights.slice(...controlRows(step));
                const to = after.model.outputWeights.slice(...controlRows(step));
                if (executed.includes(step)) assert(changed(from, to), `Executed plan slot ${step} receives reward`);
                else close(from.flat(), to.flat(), `Unexecuted slot ${step} receives no reward`);
            }
            if (available.max === reverseOnly.max) close(before.model.outputWeights.slice(DRIVING_ANALOG_AXES, actionOutputs).flat(), after.model.outputWeights.slice(DRIVING_ANALOG_AXES, actionOutputs).flat(), 'A single available gear receives no categorical gradient');
        }
        for (const [pedal, steering, gear] of [[-1, -1, DRIVING_MIN_GEAR], [1, 1, DRIVING_FORWARD_TARGET]]) {
            await withoutReadbacks('boundary demonstration', () => gpu.learnDemonstrationAsync(input,
                demonstrationTarget({ pedal, steering, gear })));
            finite(await gpu.checkpointAsync());
        }
        const targets = [{ step: 1, ...demonstrationTarget(action) }], finalSlot = config.actions.planTimesSeconds.length - 1;
        const beforePlan = await gpu.checkpointAsync();
        await withoutReadbacks('delayed targets', () => gpu.learnPlannedActionsAsync(input, [{ step: finalSlot, ...demonstrationTarget(action) }]));
        const afterPlan = await gpu.checkpointAsync();
        assertTrained(beforePlan, afterPlan, 'delayed target');
        assert(afterPlan.model.steps === beforePlan.model.steps, 'Delayed targets do not count transitions');
        close(beforePlan.model.outputWeights.slice(0, finalSlot * planStride).flat(), afterPlan.model.outputWeights.slice(0, finalSlot * planStride).flat(), 'Earlier slots receive no delayed gradient');
        assert(afterPlan.model.outputWeights.slice(...motionRows(finalSlot)).every((row, axis) =>
            changed(row, beforePlan.model.outputWeights[motionRows(finalSlot)[0] + axis])), 'All four delayed motion heads learn');
        close(beforePlan.model.outputWeights.slice(-1).flat(), afterPlan.model.outputWeights.slice(-1).flat(), 'No critic gradient from demonstrations');
        const twin = await create(config, afterPlan), finalTarget = { step: finalSlot, ...demonstrationTarget({ pedal: -0.9, steering: 0.4, gear: 1 }) };
        await gpu.learnPlannedActionsAsync(input, [{ step: finalSlot, ...demonstrationTarget(action, idleMotion) }, finalTarget]);
        await twin.learnPlannedActionsAsync(input, [finalTarget]);
        compare(await gpu.checkpointAsync(), await twin.checkpointAsync(), 'Duplicate target slots use the last target'); twin.dispose();
        const unchanged = await gpu.checkpointAsync(), bufferCount = gpu.gpu.buffers.size;
        await withoutReadbacks('empty targets', () => gpu.learnPlannedActionsAsync(input, []));
        for (const invalid of [[{ step: -1, ...demonstrationTarget(action) }], [{ step: 0, ...demonstrationTarget({ ...action, pedal: NaN }) }],
            [{ step: 0, ...demonstrationTarget({ ...action, gear: 0 }) }],
            [{ step: 0, ...demonstrationTarget({ ...action, gear: DRIVING_MIN_GEAR - 1 }) }],
            [{ step: 0, ...demonstrationTarget({ ...action, gear: DRIVING_FORWARD_TARGET + 1 }) }]]) {
            let rejected = false;
            try { await gpu.learnPlannedActionsAsync(input, invalid); } catch { rejected = true; }
            assert(rejected, 'Invalid targets must be rejected');
        }
        compare(unchanged, await gpu.checkpointAsync(), 'Invalid targets preserve weights');
        assert(gpu.gpu.buffers.size === bufferCount, 'Invalid targets must not leak buffers');
        let pendingCheckpoint;
        await gpu.trainBatchAsync(async () => {
            const beforeReadbacks = readbacks;
            await gpu.learnDemonstrationAsync(input, demonstrationTarget(action));
            pendingCheckpoint = gpu.checkpointAsync();
            await gpu.learnPlannedActionsAsync(input, targets);
            await gpu.learnPlannedActionsAsync(next, targets);
            assert(readbacks === beforeReadbacks, 'Checkpoint waits until the batch is complete');
        });
        const checkpoint = await gpu.checkpointAsync();
        compare(checkpoint, await pendingCheckpoint, 'Whole-batch checkpoint');
        const restored = await create(config, checkpoint);
        close((await predict(gpu, input)).plan.flatMap(step => step.means),
            (await predict(restored, input)).plan.flatMap(step => step.means), 'Checkpoint reload'); restored.dispose();
        const timing = [];
        if (layout === 'default') {
            const samples = Array.from({ length: 7 }, (_, i) => makeInput(config, i, true, true));
            let warmedAllocations, warmedBuffers;
            for (let iteration = 0; iteration < 2; iteration++) {
                const start = performance.now(), beforeReadbacks = readbacks;
                await withoutReadbacks('Full training tick', () => gpu.trainBatchAsync(async () => {
                    await gpu.learnDemonstrationAsync(samples[0], demonstrationTarget(action));
                    for (const sample of samples.slice(1)) await gpu.learnPlannedActionsAsync(sample, targets);
                }));
                await predict(gpu, next);
                assert(readbacks === beforeReadbacks + 1, 'Only the control decision reads back during a training tick');
                timing.push(performance.now() - start);
                if (iteration === 0) { warmedAllocations = allocations(); warmedBuffers = gpu.gpu.buffers.size; }
                else {
                    assert(gpu.gpu.buffers.size === warmedBuffers, 'GPU buffers remain bounded across ticks');
                    assert(allocations().every((count, i) => count === warmedAllocations[i]),
                        'Warmed training ticks reuse all temporary GPU buffers and bind groups');
                }
            }
        }
        const validation = await gpu.gpu.device.popErrorScope(); assert(!validation, validation?.message);
        gpu.gpu.device.destroy(); await gpu.gpu.device.lost;
        for (const operation of [() => gpu.decideAsync(input, false), () => gpu.learnDemonstrationAsync(input, demonstrationTarget(action))]) {
            let lost = false; try { await operation(); } catch (error) { lost = /GPU lost/.test(error.message); }
            assert(lost, 'Device loss must fail without a CPU path');
        }
        gpu.dispose(); gpu.dispose();
        results.push({ layout, millisecondsPerTick: timing });
    }

    // Check backpropagation against finite differences of an objective evaluated
    // by real GPU forward passes. No second model or CPU training algorithm.
    const config = unnormalizedConfig();
    config.observation.features = ['vision', 'speed', 'centerline'];
    config.network.hiddenUnits = 2;
    config.network.cameraProjectionUnits = 32;
    config.learning.demonstrationRate = 0.05;

    // Independent Bellman oracle: zero online Q heads and constant target Qs
    // isolate the minimum, elapsed-time discount, terminal mask and Polyak step.
    const sacConfig = cloneConfig(config);
    sacConfig.learning.entropyTemperature = 1e-12;
    sacConfig.learning.criticGradientLimit = 100;
    sacConfig.actions.planTimesSeconds = [0, 0.1, 0.2];
    const sacSeed = new DrivingPolicy({ game: 'acc', car: 'GT3', map: 'monza' }, drivingObservationInputs(sacConfig), () => 0.6, sacConfig).checkpoint();
    sacSeed.model.sac.criticWeights.forEach(row => row.fill(0));
    sacSeed.model.sac.targetCriticWeights.forEach((row, i) => { row.fill(0); row[row.length - 1] = 2 + i * 2; });
    const sacInput = makeInput(sacConfig), sacNext = makeInput(sacConfig, 1);
    const sacAction = { pedal: 0.4, steering: -0.2, gear: -1 };
    const sacCredit = { step: 0, weight: 1, gear: -1, gears: reverseOnly, action: sacAction };
    const directSac = async (policy, next, terminal, actions = [sacCredit], reward = 0.25, sampleWeight) => {
        const pass = policy.gpu.replay(sacInput);
        try { policy.gpu.learnTransition(pass, next, { reward, elapsedSeconds: 0.4, terminal, actions,
            nextGears: reverseOnly, sampleWeight }); }
        finally { policy.gpu.release(pass); }
        await policy.gpu.finishTraining();
    };
    for (const terminal of [true, false]) {
        const policy = await create(sacConfig, sacSeed), before = await policy.checkpointAsync();
        await withoutReadbacks('SAC Bellman target', () => directSac(policy, terminal ? undefined : sacNext, terminal));
        const after = await policy.checkpointAsync();
        const target = 0.25 + (terminal ? 0 : 2 * sacConfig.learning.discount ** (0.4 / sacConfig.learning.discountIntervalSeconds));
        for (let q = 0; q < 2; q++) {
            const weights = after.model.sac.criticWeights[q], expected = sacConfig.learning.criticRate * target;
            close(weights.slice(-1), [expected], `SAC twin critic ${q} Bellman oracle (terminal=${terminal})`, 0.0000002);
            close(after.model.sac.targetCriticWeights[q], before.model.sac.targetCriticWeights[q].map((old, i) =>
                old * (1 - sacConfig.learning.targetTau) + weights[i] * sacConfig.learning.targetTau), 'Polyak critic targets', 0.000001);
        }
        close(before.model.outputWeights.flat(), after.model.outputWeights.flat(), 'Reward does not directly weight old actor actions', 1e-10);
        close(before.model.sac.logStds, after.model.sac.logStds, 'Zero Q and entropy leave actor deviation unchanged', 1e-10);
        finite(after); policy.dispose();
    }

    const recordedCriticSeed = JSON.parse(JSON.stringify(sacSeed));
    const hidden = sacConfig.network.hiddenUnits, outputStart = hidden * (hidden + actionOutputs + 1);
    const nextRecordedAction = { pedal: 0.8, steering: 0.1, gear: 1 };
    recordedCriticSeed.model.sac.criticWeights.forEach((row, q) => { row[outputStart] = 0.5 + q * 0.1; });
    recordedCriticSeed.model.sac.targetCriticWeights.forEach((row, q) => {
        row[hidden] = 0.5;
        row[hidden + gearRow(nextRecordedAction.gear)] = 0.25;
        row[outputStart] = 1;
        row[row.length - 1] = q + 0.1;
    });
    for (const terminal of [true, false]) {
        const policy = await create(sacConfig, recordedCriticSeed), before = await policy.checkpointAsync();
        const sample = { input: sacInput, action: sacAction, reward: 0.25, elapsedSeconds: 0.4,
            ...(terminal ? {} : { next: { input: sacNext, action: nextRecordedAction } }) };
        await withoutReadbacks('Recorded critic pretraining', () => policy.trainBatchAsync(async () => {
            assert(await policy.pretrainRecordedCriticsAsync([sample], () => true), 'Recorded critic batch commits');
        }));
        const after = await policy.checkpointAsync();
        const nextQ = Math.tanh(0.5 * nextRecordedAction.pedal + 0.25) + 0.1;
        const target = sample.reward + (terminal ? 0 : nextQ * sacConfig.learning.discount ** (sample.elapsedSeconds / sacConfig.learning.discountIntervalSeconds));
        const delta = sacConfig.learning.criticRate * target;
        after.model.sac.criticWeights.forEach((row, q) => {
            const inputDelta = delta * before.model.sac.criticWeights[q][outputStart];
            close([row.at(-1), row[hidden], row[hidden + 1], row[hidden + gearRow(sacAction.gear)]],
                [delta, inputDelta * sacAction.pedal, inputDelta * sacAction.steering, inputDelta],
                `Recorded critic ${q} fits human action and observed return (terminal=${terminal})`, 1e-7);
            close(after.model.sac.targetCriticWeights[q], before.model.sac.targetCriticWeights[q]
                .map((old, i) => old + sacConfig.learning.targetTau * (row[i] - old)),
            'Recorded pretraining updates target critics', 1e-7);
        });
        const { criticPretrainingSteps, sac: { criticWeights, targetCriticWeights, ...fixedSac }, ...fixedModel } = after.model;
        const { sac: { criticWeights: initialQ, targetCriticWeights: initialTargetQ, ...beforeSac }, ...beforeModel } = before.model;
        assert(criticPretrainingSteps === 1, 'The recorded critic sample count is saved separately');
        assert(JSON.stringify(fixedModel) === JSON.stringify(beforeModel) && JSON.stringify(fixedSac) === JSON.stringify(beforeSac),
            'Recorded critic pretraining keeps the actor and encoders fixed');
        await policy.trainBatchAsync(async () => {
            let checks = 0;
            assert(!await policy.pretrainRecordedCriticsAsync([sample], () => ++checks < 3), 'Interrupted critic batch is discarded');
        });
        compare(after, await policy.checkpointAsync(), 'Recorded critic cancellation');
        finite(after); policy.dispose();
    }

    // Different behavior actions change Q regression, while fresh-policy actor
    // gradients are identical for the same current state, weights and noise.
    const actionSeed = JSON.parse(JSON.stringify(sacSeed));
    actionSeed.model.outputWeights[0][sacConfig.network.hiddenUnits] = 0.5;
    actionSeed.model.sac.criticWeights.forEach(row => {
        row[sacConfig.network.hiddenUnits] = 0.4;
        row[sacConfig.network.hiddenUnits * (sacConfig.network.hiddenUnits + actionOutputs + 1)] = 0.7;
    });
    const lowAction = await create(sacConfig, actionSeed), highAction = await create(sacConfig, actionSeed);
    await directSac(lowAction, sacNext, true, [{ ...sacCredit, action: { ...sacAction, pedal: 0.1 } }]);
    await directSac(highAction, sacNext, true, [{ ...sacCredit, action: { ...sacAction, pedal: 0.9 } }]);
    const lowAfter = await lowAction.checkpointAsync(), highAfter = await highAction.checkpointAsync();
    close(lowAfter.model.outputWeights.flat(), highAfter.model.outputWeights.flat(), 'Actor uses current samples independent of replay action', 1e-9);
    close(lowAfter.model.sac.logStds, highAfter.model.sac.logStds, 'SAC deviation gradient uses current samples', 1e-9);
    assert(changed(actionSeed.model.outputWeights, lowAfter.model.outputWeights), 'Current actor sample exercises Q policy improvement');
    assert(changed(lowAfter.model.sac.criticWeights, highAfter.model.sac.criticWeights), 'Critics consume actual replay controls');

    for (const terminal of [true, false]) {
        const policy = await create(sacConfig, actionSeed), before = await policy.checkpointAsync();
        const sample = { input: sacInput, action: sacAction, reward: 0.25, elapsedSeconds: 0.4,
            ...(terminal ? {} : { next: { input: sacNext, action: nextRecordedAction } }) };
        await withoutReadbacks('Recorded SAC actor and critic training', () => policy.trainBatchAsync(async () => {
            assert(await policy.trainRecordedSacAsync([sample], () => true), 'Recorded SAC batch commits');
        }));
        const after = await policy.checkpointAsync(), currentQ = Math.tanh(0.4 * sacAction.pedal) * 0.7;
        const target = sample.reward + (terminal ? 0 : 2 * sacConfig.learning.discount ** (sample.elapsedSeconds / sacConfig.learning.discountIntervalSeconds));
        after.model.sac.criticWeights.forEach((row, q) => {
            close(row.slice(-1), [sacConfig.learning.criticRate * (target - currentQ)],
                `Recorded SAC twin critic ${q} Bellman oracle (terminal=${terminal})`, 1e-7);
            close(after.model.sac.targetCriticWeights[q], before.model.sac.targetCriticWeights[q]
                .map((old, i) => old + sacConfig.learning.targetTau * (row[i] - old)), 'Recorded SAC updates target critics', 1e-7);
        });
        assert(changed(before.model.outputWeights, after.model.outputWeights) && changed(before.model.sac.logStds, after.model.sac.logStds),
            'Recorded SAC improves the actor and its learned spread');
        assert(after.model.steps === 1 && after.model.criticPretrainingSteps === undefined, 'Recorded SAC counts complete learning steps');
        await policy.trainBatchAsync(async () => {
            let checks = 0;
            assert(!await policy.trainRecordedSacAsync([sample], () => ++checks < 3), 'Interrupted recorded SAC batch is discarded');
        });
        compare(after, await policy.checkpointAsync(), 'Recorded SAC cancellation');
        finite(after); policy.dispose();
    }
    lowAction.dispose(); highAction.dispose();

    const olderAction = await create(sacConfig, actionSeed);
    const olderWeight = 0.25;
    await withoutReadbacks('SAC live sample recency', () => directSac(olderAction, sacNext, true,
        [{ ...sacCredit, action: { ...sacAction, pedal: 0.1 } }], 0.25, olderWeight));
    const olderAfter = await olderAction.checkpointAsync();
    const weightedUpdate = (before, after) => before.flat().map((value, i) => value + (after[i] - value) * olderWeight);
    close(olderAfter.model.outputWeights.flat(), weightedUpdate(actionSeed.model.outputWeights, lowAfter.model.outputWeights.flat()),
        'Live replay recency scales the actor update', 1e-7);
    close(olderAfter.model.sac.criticWeights.flat(), weightedUpdate(actionSeed.model.sac.criticWeights, lowAfter.model.sac.criticWeights.flat()),
        'Live replay recency scales the critic update', 1e-7);
    olderAction.dispose();

    // Shift all Q scores with their output biases. Reverse and forward select
    // different critics, and both critics prefer less brake.
    const pedalGradients = [];
    for (const offset of [0, -4]) {
        const seed = JSON.parse(JSON.stringify(sacSeed)), h = sacConfig.network.hiddenUnits;
        seed.model.outputWeights.slice(0, actionOutputs).forEach(row => row.fill(0));
        seed.model.outputWeights[0][h] = -0.4;
        seed.model.sac.criticWeights.forEach((row, q) => {
            row[h] = q === 0 ? 0.5 : 1;
            row[h + gearRow(1)] = q === 0 ? 1 : -0.25;
            row[h * (h + actionOutputs + 1)] = 1;
            row[row.length - 1] = offset + q * 0.25;
        });
        seed.model.sac.targetCriticWeights = seed.model.sac.criticWeights.map(row => row.slice());
        const policy = await create(sacConfig, seed), gpu = policy.gpu;
        await directSac(policy, sacNext, true, [{ ...sacCredit, gears: bothDirections }]);
        pedalGradients.push(Array.from(await gpu.download([gpu.training.get('outputGradient'), gpu.training.get('logStdGradient')])));
        policy.dispose();
    }
    close(pedalGradients[0], pedalGradients[1], 'Adding a constant to every Q score preserves the actor gradient', 1e-7);
    assert(pedalGradients[0][0] > 0, 'The actor follows the critics toward releasing the brake');
    const noise = Math.sqrt(-2 * Math.log(0.61)) * Math.cos(2 * Math.PI * 0.61);
    const pedalObjective = (mean, logStd) => {
        const brake = -Math.tanh(mean + Math.exp(logStd) * noise);
        const first = Math.min(Math.tanh(-0.5 * brake), Math.tanh(-brake) + 0.25);
        const second = Math.min(Math.tanh(1 - 0.5 * brake), Math.tanh(-0.25 - brake) + 0.25);
        return (first + second) / 2;
    };
    const pedalLogStd = Math.log(sacConfig.learning.pedalExplorationSigma), delta = 1e-4;
    const expectedPedalGradients = [pedalObjective(-0.4 + delta, pedalLogStd) - pedalObjective(-0.4 - delta, pedalLogStd),
        pedalObjective(-0.4, pedalLogStd + delta) - pedalObjective(-0.4, pedalLogStd - delta)]
        .map(value => value / (2 * delta) * sacConfig.learning.actorRate / sacConfig.learning.demonstrationRate);
    close([pedalGradients[0][0], pedalGradients[0][sacSeed.model.outputWeights.length]],
        expectedPedalGradients, 'Signed pedal mean and log deviation follow finite differences of the twin-Q objective', 1e-7);
    assert(pedalGradients[0][gearRow(-1)] > 0 && pedalGradients[0][gearRow(1)] < 0,
        'Direction gradient favors reverse over forward');

    const entropySeed = JSON.parse(JSON.stringify(sacSeed));
    entropySeed.configuration.learning.entropyTemperature = 0.02;
    const entropyPolicy = await create(entropySeed.configuration, entropySeed);
    await directSac(entropyPolicy, sacNext, true);
    const entropyAfter = await entropyPolicy.checkpointAsync();
    assert(changed(entropySeed.model.sac.logStds, entropyAfter.model.sac.logStds), 'SAC learns exploration deviation from entropy');
    finite(entropyAfter); entropyPolicy.dispose();

    // Check the signed policy density, action Jacobian, and entropy gradients
    // with different configured spreads for pedal and steering.
    const distributionConfig = cloneConfig(sacConfig);
    distributionConfig.learning.pedalExplorationSigma = 0.1;
    const distribution = await create(distributionConfig), distributionGpu = distribution.gpu;
    const outputValues = new Array(drivingPlanOutputCount(distributionConfig)).fill(0);
    outputValues.splice(0, DRIVING_ANALOG_AXES, 0, 0.1);
    const distributionOutputs = distributionGpu.upload(outputValues);
    const distributionStds = distributionGpu.upload(new Array(distributionConfig.actions.planTimesSeconds.length * DRIVING_ANALOG_AXES).fill(Math.log(0.05)));
    const distributionTransition = distributionGpu.upload([0, 0.2, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, -1, -0.5, -1, -0.5]);
    const distributionSamples = distributionGpu.buffer(2 * sacPolicySampleFloats * 4), sampleCommands = distributionGpu.device.createCommandEncoder();
    distributionGpu.dispatch(sampleCommands, 'sacSample', [distributionOutputs, distributionOutputs, distributionStds, distributionTransition, distributionSamples], 2);
    distributionGpu.device.queue.submit([sampleCommands.finish()]);
    const measuredSamples = await distributionGpu.download([distributionSamples]);
    const [signedPedal, steering] = [Math.tanh(-0.1), Math.tanh(0.075)];
    const [pedalJacobian, steeringJacobian] = [1 - signedPedal ** 2, 1 - steering ** 2];
    const expectedLogp = -0.5 - 0.125 - Math.log(0.1 * 0.05 * 2 * Math.PI * pedalJacobian * steeringJacobian);
    const expectedSample = [signedPedal, steering, expectedLogp, pedalJacobian, steeringJacobian,
        pedalJacobian * -0.1, steeringJacobian * -0.025, 2 * signedPedal, 2 * steering,
        2 * signedPedal * -0.1 - 1, 2 * steering * -0.025 - 1, 1, ...Array(DRIVING_GEAR_COUNT - 1).fill(0)];
    close(Array.from(measuredSamples.slice(0, sacPolicySampleFloats)), expectedSample, 'Signed pedal density, action Jacobian and entropy gradient');
    close(Array.from(measuredSamples.slice(sacPolicySampleFloats)), expectedSample, 'Next actor distribution matches current sampler');
    distribution.dispose();

    // Fit a critic from an observed outcome, then check policy improvement at
    // every horizon. The other critic is optimistic and favors the opposite pedal.
    for (const reward of [-1, 1]) {
        const seed = JSON.parse(JSON.stringify(sacSeed)), h = sacConfig.network.hiddenUnits;
        seed.configuration.learning.explorationMode = 'random';
        seed.configuration.learning.criticRate = 0.1;
        seed.configuration.learning.actorRate = 0.05;
        seed.model.outputWeights.forEach(row => row.fill(0));
        const [lower, optimistic] = seed.model.sac.criticWeights;
        lower[h] = 0.8;
        lower[h + 1] = -0.5;
        lower[h + gearRow(1)] = 0.6;
        optimistic[h] = -1;
        optimistic[h * (h + actionOutputs + 1)] = 1;
        optimistic[optimistic.length - 1] = 3;
        const policy = await create(seed.configuration, seed);
        const forward = { ...sacCredit, gear: 1, gears: bothDirections, action: { ...sacAction, gear: 1 } };
        await directSac(policy, sacNext, true, [forward], reward);
        const replay = policy.gpu.replay(sacNext);
        const steps = sacConfig.actions.planTimesSeconds;
        policy.gpu.learnTransition(replay, sacNext, { reward, elapsedSeconds: 0.4, terminal: true,
            actions: steps.map((_, step) => ({ ...forward, step, weight: 1 / steps.length })), nextGears: bothDirections, originInput: sacInput });
        policy.gpu.release(replay);
        const learned = await policy.checkpointAsync();
        policy.random = () => 0.98;
        const decision = await policy.decideAsync(sacInput, true, bothDirections);
        decision.plan.forEach(({ means, latent }, step) => {
            assert(reward * means[0] > 0 && reward * means[1] < 0, `Outcome steers preferred controls at step ${step}`);
            const rows = learned.model.outputWeights.slice(...controlRows(step, DRIVING_ANALOG_AXES));
            assert(reward * rows[gearIndex(1)][h] > 0 && reward * rows[gearIndex(-1)][h] < 0,
                `Outcome steers the two directions at step ${step}`);
            assert(reward * (learned.model.sac.logStds[step * DRIVING_ANALOG_AXES] - Math.fround(Math.log(0.05))) < 0,
                `Outcome changes exploration spread at step ${step}`);
            assert(latent.every((value, axis) => value !== means[axis]), `Learned step ${step} still explores`);
        });
        policy.releaseDecision(decision); policy.dispose();
    }

    const blended = await create(config), blendedInput = makeInput(config);
    const blendedDecision = await blended.decideAsync(blendedInput, true, bothDirections);
    const analog = { step: 1, weight: 0.25, gearWeight: 0, gear: -1, gears: reverseOnly, action: sacAction };
    const beforeAnalogOnly = await blended.checkpointAsync();
    await blended.learnAsync(blendedDecision, 1, blendedInput, 0.2, [analog], true);
    const afterAnalogOnly = await blended.checkpointAsync();
    assert(changed(beforeAnalogOnly.model.outputWeights.slice(planStride, planStride + DRIVING_ANALOG_AXES), afterAnalogOnly.model.outputWeights.slice(planStride, planStride + DRIVING_ANALOG_AXES)),
        'Interpolated future analog controls receive an SAC update');
    close(beforeAnalogOnly.model.outputWeights.slice(...controlRows(1, DRIVING_ANALOG_AXES)).flat(), afterAnalogOnly.model.outputWeights.slice(...controlRows(1, DRIVING_ANALOG_AXES)).flat(),
        'Interpolation gives no gradient to an unexecuted future gear choice');
    blended.releaseDecision(blendedDecision); blended.dispose();

    // Multi-step returns use the observed horizon endpoint even after their
    // GPU decisions are released. Interrupted batches cannot commit any weights.
    const sequencePolicy = await create(config), sequenceSeed = await sequencePolicy.checkpointAsync();
    const sequenceInputs = [0, 1, 2, 3].map(frame => makeInput(config, frame));
    const sequenceTimes = [1000, 1500, 3000, 4500], sequenceRewards = [0.2, 0.4, -2];
    const sequence = [];
    for (let i = 0; i < 3; i++) {
        const decision = await sequencePolicy.decideAsync(sequenceInputs[i], true, bothDirections);
        sequencePolicy.releaseDecision(decision);
        sequence.push({ startedAt: sequenceTimes[i], endedAt: sequenceTimes[i + 1], reward: sequenceRewards[i],
            input: sequenceInputs[i], next: sequenceInputs[i + 1], nextGears: bothDirections,
            samples: [{ decision, credits: credits(decision, [0, 2, 6]), rewardShare: 1 }] });
    }
    compare(await sequencePolicy.checkpointAsync(), sequenceSeed, 'Collection keeps every layer fixed');
    await withoutReadbacks('SAC replay batch', () => sequencePolicy.trainBatchAsync(() => sequencePolicy.learnSequenceAsync(sequence, sequenceInputs[3])));
    const sequenceResult = await sequencePolicy.checkpointAsync();
    assert(sequenceResult.model.steps > 0, 'Replay counts committed learning samples');
    assert(changed(sequenceSeed.model.sac.criticWeights, sequenceResult.model.sac.criticWeights), 'Delayed replay trains twin critics');
    const beforeCancel = await sequencePolicy.checkpointAsync();
    let activeChecks = 0;
    await sequencePolicy.trainBatchAsync(() => sequencePolicy.learnSequenceAsync(sequence, sequenceInputs[3], () => ++activeChecks < 3));
    compare(await sequencePolicy.checkpointAsync(), beforeCancel, 'Interrupted sequence commits no weights or steps');
    sequencePolicy.dispose();

    // Verify signed pedal targets at full brake, full throttle, and coast,
    // against independently calculated output-bias updates on the real GPU.
    const pedalSeed = new DrivingPolicy({ game: 'acc', car: 'GT3', map: 'monza' }, drivingObservationInputs(config), () => 0.6, config).checkpoint();
    pedalSeed.model.outputWeights.forEach(row => row.fill(0));
    const pedals = await create(config, pedalSeed), pedalInput = makeInput(config);
    for (const pedal of [-1, -0.7, 0, 0.7, 1]) {
        pedals.gpu.device.queue.writeBuffer(pedals.gpu.outputWeights, 0, new Float32Array(pedalSeed.model.outputWeights.flat()));
        const targetAction = { pedal, steering: -0.3, gear: 1 };
        await pedals.learnPlannedActionsAsync(pedalInput, [0, 1].map(step => ({ step, ...demonstrationTarget(targetAction, idleMotion), gearWeight: 0 })));
        const saved = await pedals.checkpointAsync();
        const limit = 1 - config.learning.actionEpsilon;
        const expected = config.learning.demonstrationRate * Math.atanh(Math.max(-limit, Math.min(limit, pedal)));
        close([saved.model.outputWeights[0][2], saved.model.outputWeights[planStride][2]], [expected, expected],
            'Signed immediate and delayed pedal targets');
        close([saved.model.outputWeights[1][2], saved.model.outputWeights[planStride + 1][2]],
            [config.learning.demonstrationRate * Math.atanh(-0.3), config.learning.demonstrationRate * Math.atanh(-0.3)], 'Steering learns independently');
        close(saved.model.outputWeights.slice(DRIVING_ANALOG_AXES, actionOutputs).flat(), pedalSeed.model.outputWeights.slice(DRIVING_ANALOG_AXES, actionOutputs).flat(), 'Missing gear labels leave logits unchanged');
    }
    pedals.dispose();

    const liveMotion = await create(config, pedalSeed);
    const liveMotionSlot = config.actions.planTimesSeconds.length - 1;
    const motionDecision = await predict(liveMotion, pedalInput);
    await withoutReadbacks('Measured live motion', () => liveMotion.learnAsync(motionDecision, 0, pedalInput, 0.1,
        [], true, bothDirections, pedalInput, 0.5, [{ step: liveMotionSlot, ...planMotion }]));
    const liveMotionWeights = (await liveMotion.checkpointAsync()).model.outputWeights;
    const [motionStart, motionEnd] = motionRows(liveMotionSlot);
    close(liveMotionWeights.slice(0, motionStart).flat(), pedalSeed.model.outputWeights.slice(0, motionStart).flat(),
        'Measured live motion does not train controls or earlier slots');
    close(liveMotionWeights.slice(motionStart, motionEnd).map(row => row[config.network.hiddenUnits]),
        normalizedMotion(planMotion, config).map(value => value * 0.5 * config.learning.demonstrationRate),
        'Measured live motion trains all four late-slot forecasts');
    liveMotion.dispose();

    // Check the separate recorded control gradients on the real GPU, including
    // the last slot's target stride and recovery from wrong saturation.
    const recordedSeed = JSON.parse(JSON.stringify(pedalSeed));
    recordedSeed.configuration.learning.weightLimit = 100;
    // A wrong-way saturated target clips the combined gradient at the signed logit.
    const recordedGradientLimit = 2.5;
    recordedSeed.configuration.learning.demonstrationGradientLimit = recordedGradientLimit;
    const biasColumn = config.network.hiddenUnits;
    const finalRecordedSlot = config.actions.planTimesSeconds.length - 1;
    const recordedCases = [
        { step: 0, action: { pedal: -1, steering: 0, gear: -1 },
            means: [25, 0.4] },
        { step: 1, action: { pedal: 0.7, steering: 0.3, gear: 1 }, gearWeight: 0,
            means: [-25, -25] },
        { step: 4, action: { pedal: 0.65, steering: -0.3, gear: 1 }, gearWeight: 0,
            means: [0.3, -0.8] },
        { step: 5, action: { pedal: -0.65, steering: 0.3, gear: 1 }, gearWeight: 0,
            means: [-0.3, 0.8] },
        { step: 6, action: { pedal: 0.4, steering: -0.65, gear: 1 }, gearWeight: 0,
            means: [0, 0] },
        { step: finalRecordedSlot, action: { pedal: -0.35, steering: -0.2, gear: 1 },
            means: [0.7, 0.2] },
    ].map(target => ({ ...target, ...planMotion }));
    for (const { step, means } of recordedCases) {
        means.forEach((value, axis) => { recordedSeed.model.outputWeights[step * planStride + axis][biasColumn] = value; });
    }
    const recorded = await create(recordedSeed.configuration, recordedSeed);
    const standardTarget = { step: 2, ...demonstrationTarget({ pedal: 0.7, steering: -0.3, gear: 1 }), gearWeight: 0 };
    await withoutReadbacks('Recorded analog update', () => recorded.trainBatchAsync(async () => {
        recorded.gpu.learnTargets(pedalInput, [recordedCases[0]], 'recorded');
        recorded.gpu.learnTargets(pedalInput, [standardTarget]);
        recorded.gpu.learnTargets(pedalInput, recordedCases.slice(1), 'recorded');
    }));
    const recordedAfter = await recorded.checkpointAsync();
    const clipRecordedGradient = (gradient) => Math.max(-recordedGradientLimit, Math.min(recordedGradientLimit, gradient));
    const logCosh = (value) => Math.abs(value) + Math.log1p(Math.exp(-2 * Math.abs(value))) - Math.LN2;
    const directionLoss = (logit, target) =>
        logCosh(Math.max(logit, 0)) - target * logit + target * logCosh(Math.min(logit, 0));
    const directionGradient = (logit, target) => {
        const epsilon = 1e-4;
        return (directionLoss(logit - epsilon, target) - directionLoss(logit + epsilon, target)) / (2 * epsilon);
    };
    const recordedGradient = (logit, target) =>
        clipRecordedGradient(directionGradient(logit, Math.max(target, 0)) - directionGradient(-logit, Math.max(-target, 0)));
    const expectedRecordedBias = ({ action, means }, scale = 1) => [action.pedal, action.steering]
        .map((value, axis) => means[axis] + config.learning.demonstrationRate * scale * recordedGradient(means[axis], value));
    const analogBias = (model, step) => model.outputWeights.slice(step * planStride, step * planStride + DRIVING_ANALOG_AXES)
        .map((row) => row[biasColumn]);
    for (const target of recordedCases) {
        close(analogBias(recordedAfter.model, target.step), expectedRecordedBias(target), `Recorded directional finite differences at slot ${target.step}`);
        close(recordedAfter.model.outputWeights.slice(...motionRows(target.step)).map(row => row[biasColumn]),
            normalizedMotion(target, config).map(value => value * config.learning.demonstrationRate), `Recorded speed and local velocity gradients at slot ${target.step}`);
    }
    const expectedGearGradient = (target) => Array.from({ length: DRIVING_GEAR_COUNT }, (_, i) =>
        clipRecordedGradient((Number(i === gearIndex(target)) - 1 / DRIVING_GEAR_COUNT) / config.learning.shiftTemperature)
            * config.learning.demonstrationRate);
    close(recordedAfter.model.outputWeights.slice(DRIVING_ANALOG_AXES, actionOutputs).map((row) => row[biasColumn]),
        expectedGearGradient(-1),
        'Recorded reverse uses the categorical cross-entropy derivative');
    close(recordedAfter.model.outputWeights.slice(...controlRows(1, DRIVING_ANALOG_AXES)).map((row) => row[biasColumn]),
        Array(DRIVING_GEAR_COUNT).fill(0), 'The recorded gear mask leaves logits unchanged');
    close(recordedAfter.model.outputWeights.slice(...controlRows(finalRecordedSlot, DRIVING_ANALOG_AXES))
        .map((row) => row[biasColumn]), expectedGearGradient(1),
        'Recorded forward uses the categorical cross-entropy derivative');
    close(analogBias(recordedAfter.model, standardTarget.step), [standardTarget.action.pedal, standardTarget.action.steering]
        .map((value) => config.learning.demonstrationRate * Math.atanh(value)), 'The standard objective remains distinct on the same GPU');
    close(analogBias(recordedAfter.model, 3), [0, 0], 'Recorded objective skips absent plan targets');
    recorded.dispose();

    const linkedRecorded = await create(recordedSeed.configuration, recordedSeed);
    const delayedGear = { ...recordedCases[1], gearWeight: 1 };
    const linkedTargets = [recordedCases[0], delayedGear, ...recordedCases.slice(2)];
    await linkedRecorded.trainBatchAsync(async () => linkedRecorded.gpu.learnTargets(pedalInput,
        [...linkedTargets, delayedGear], 'recorded'));
    const linkedWeights = (await linkedRecorded.checkpointAsync()).model;
    for (const target of linkedTargets) {
        close(analogBias(linkedWeights, target.step), expectedRecordedBias(target),
            `Uniform recorded analog weight at slot ${target.step}`);
    }
    close(linkedWeights.outputWeights.slice(...controlRows(1, DRIVING_ANALOG_AXES)).map((row) => row[biasColumn]),
        expectedGearGradient(1),
        'Delayed recorded forward uses the same weight as immediate direction targets');
    linkedRecorded.dispose();

    if (targetGearsOnly) {
        assert(errors.length === 0, errors.join('\n'));
        return { adapter: { vendor: adapter.info.vendor, architecture: adapter.info.architecture },
            checks: 'Reverse and forward distributions, twin-Q SAC gradients, recorded SAC, critic pretraining, and live and recorded per-step motion targets passed', results };
    }

    const clippedRecordedSeed = JSON.parse(JSON.stringify(recordedSeed));
    clippedRecordedSeed.configuration.learning.gradientNormLimit = 0.05;
    const clippedRecorded = await create(clippedRecordedSeed.configuration, clippedRecordedSeed);
    await clippedRecorded.trainBatchAsync(async () => clippedRecorded.gpu.learnTargets(pedalInput, [recordedCases[0]], 'recorded'));
    const recordedDiagnostics = await clippedRecorded.trainingDiagnosticsAsync();
    assert(recordedDiagnostics?.finite && recordedDiagnostics.clipScale > 0 && recordedDiagnostics.clipScale < 1,
        'Recorded objective uses global gradient clipping');
    close(analogBias((await clippedRecorded.checkpointAsync()).model, 0), expectedRecordedBias(recordedCases[0], recordedDiagnostics.clipScale),
        'Global clipping scales the recorded steering and brake update together');

    clippedRecorded.dispose();

    const adamRecorded = await create(clippedRecordedSeed.configuration, clippedRecordedSeed);
    const adamReference = await create(clippedRecordedSeed.configuration, clippedRecordedSeed);
    const runAdam = async (policy, target, commit = true, invalid = false) => {
        const gpu = policy.gpu;
        await policy.trainBatchAsync(async () => {
            gpu.beginRecordedSequence();
            gpu.learnTargets(pedalInput, [target], 'recorded');
            gpu.learnTargets(pedalInput, [target], 'recorded');
            if (invalid) gpu.device.queue.writeBuffer(gpu.parameters()[0].gradient, 0, new Float32Array([NaN]));
            gpu.endSequence(commit);
        });
    };
    await withoutReadbacks('Recorded Adam training batch', () => runAdam(adamRecorded, recordedCases[0]));
    await runAdam(adamReference, recordedCases[0]);
    const firstAdam = await adamRecorded.checkpointAsync(), firstAdamStats = await adamRecorded.trainingDiagnosticsAsync();
    close(analogBias(firstAdam.model, 0), [25, 0.4].map(value => value - clippedRecordedSeed.configuration.learning.demonstrationRate),
        'First Adam step debiases both moment estimates');
    assert(firstAdamStats.finite && firstAdamStats.samples === 2 && firstAdamStats.clipScale < 0.5 && firstAdamStats.updateNorm > 0,
        'Recorded Adam averages and clips its training gradient');
    close([firstAdamStats.learningRate], [clippedRecordedSeed.configuration.learning.demonstrationRate], 'Recorded Adam reports its configured rate');
    await runAdam(adamRecorded, delayedGear, false);
    compare(await adamRecorded.checkpointAsync(), firstAdam, 'Cancelled recorded batch commits no weights');
    await runAdam(adamRecorded, delayedGear, true, true);
    compare(await adamRecorded.checkpointAsync(), firstAdam, 'Nonfinite recorded batch commits no weights');
    const invalidAdam = await adamRecorded.trainingDiagnosticsAsync();
    assert(!invalidAdam.finite && invalidAdam.updateNorm === 0, 'Nonfinite recorded batch reports no update');
    await runAdam(adamRecorded, delayedGear);
    await runAdam(adamReference, delayedGear);
    compare(await adamRecorded.checkpointAsync(), await adamReference.checkpointAsync(),
        'Cancelled and nonfinite batches leave both Adam moments and bias correction unchanged');
    adamRecorded.dispose(); adamReference.dispose();

    // Check the recorded Adam guard across workgroups in a full-size policy head.
    const fullHeadPolicy = await create(cloneConfig());
    const fullHeadGpu = fullHeadPolicy.gpu;
    const headParameter = fullHeadGpu.parameters('recorded-imitation').find(({ weights }) => weights === fullHeadGpu.outputWeights);
    const headWidth = DEFAULT_DRIVING_CONFIG.network.hiddenUnits + 1;
    const planSlots = DEFAULT_DRIVING_CONFIG.actions.planTimesSeconds.length;
    const steeringIndices = [0, Math.floor(planSlots / 2), planSlots - 1]
        .map(slot => (slot * planStride + 2) * headWidth - 1);
    const expectedBias = steeringIndices.map(() => DEFAULT_DRIVING_CONFIG.network.initialActionBias[1]);
    const expectedFirst = steeringIndices.map(() => 0);
    const expectedSecond = steeringIndices.map(() => 0);
    const headGradients = [[-4, 5, -3], [7, -2, 5], [3, 6, -4]];
    for (const [i, gradients] of headGradients.entries()) {
        const step = i + 1;
        steeringIndices.forEach((index, j) => fullHeadGpu.device.queue.writeBuffer(headParameter.gradient, index * 4,
            new Float32Array([gradients[j]])));
        const commands = fullHeadGpu.device.createCommandEncoder();
        fullHeadGpu.applyGradients(commands, 126, 'recorded-imitation');
        fullHeadGpu.device.queue.submit([commands.finish()]);
        const stats = await fullHeadGpu.trainingDiagnostics();
        assert(stats.finite && stats.learningRate > 0 && stats.clipScale > 0, 'Full-size recorded Adam guard should permit the update');
        const [firstBuffer, secondBuffer] = fullHeadGpu.recordedAdamMoments.get(headParameter.weights);
        const weights = await fullHeadGpu.download([headParameter.weights]);
        const first = await fullHeadGpu.download([firstBuffer]);
        const second = await fullHeadGpu.download([secondBuffer]);
        steeringIndices.forEach((_, j) => {
            const gradient = gradients[j] * stats.clipScale;
            expectedFirst[j] = 0.9 * expectedFirst[j] + 0.1 * gradient;
            expectedSecond[j] = 0.999 * expectedSecond[j] + 0.001 * gradient * gradient;
            expectedBias[j] += stats.learningRate * expectedFirst[j] / (1 - 0.9 ** step)
                / (Math.sqrt(expectedSecond[j] / (1 - 0.999 ** step)) + 1e-8);
        });
        close(steeringIndices.map(index => first[index]), expectedFirst, `Full-size recorded Adam first moments at step ${step}`, 1e-7);
        close(steeringIndices.map(index => second[index]), expectedSecond, `Full-size recorded Adam second moments at step ${step}`, 1e-10);
        close(steeringIndices.map(index => weights[index]), expectedBias, `Full-size recorded Adam steering biases at step ${step}`, 1e-7);
    }
    fullHeadPolicy.dispose();

    // Give every input column in the first GRU row the same synthetic gradient.
    const inputGradients = new Float32Array(drivingPolicyInputs(DEFAULT_DRIVING_CONFIG)).fill(1);
    const inputBytes = inputGradients.byteLength;
    for (const [mode, label] of [['recorded-imitation', 'Recorded imitation'], ['live', 'Live SAC'], ['recorded-sac', 'Recorded SAC']]) {
        const unityPolicy = await create(cloneConfig());
        const unityGpu = unityPolicy.gpu;
        const gruParameter = unityGpu.parameters(mode).find(({ weights }) => weights === unityGpu.gruWeights);
        const beforeGru = await unityGpu.download([gruParameter.weights], undefined, inputBytes);
        unityGpu.device.queue.writeBuffer(gruParameter.gradient, 0, inputGradients);
        const unityCommands = unityGpu.device.createCommandEncoder();
        unityGpu.applyGradients(unityCommands, 1, mode);
        unityGpu.device.queue.submit([unityCommands.finish()]);
        const { gradientNorm, clipScale, learningRate } = await unityGpu.trainingDiagnostics();
        close([gradientNorm], [Math.sqrt(inputGradients.length)], `${label} GRU gradients use unit gains before clipping`);
        const afterGru = await unityGpu.download([gruParameter.weights], undefined, inputBytes);
        const scaledStep = learningRate * clipScale;
        const expectedGruStep = mode === 'recorded-imitation' ? scaledStep / (clipScale + 1e-8) : scaledStep;
        close(afterGru.map((weight, i) => weight - beforeGru[i]), inputGradients.map(() => expectedGruStep),
            `${label} applies a unit gain to every GRU input column`, 1e-7);
        unityPolicy.dispose();
    }

    // Train contradictory controls together so a constant policy cannot pass.
    const nativeConfig = unnormalizedConfig();
    nativeConfig.network.hiddenUnits = 3;
    nativeConfig.network.cameraProjectionUnits = 1;
    nativeConfig.observation.features = ['vision', 'localVelocity', 'centerline'];
    nativeConfig.actions.planTimesSeconds = [0];
    nativeConfig.learning.demonstrationRate = 0.02;
    nativeConfig.learning.gradientNormLimit = 1;
    const nativeSeed = new DrivingPolicy({ game: 'acc', car: 'GT3', map: 'monza' },
        drivingObservationInputs(nativeConfig), () => 0.5, nativeConfig).checkpoint();
    const nativeHidden = nativeConfig.network.hiddenUnits;
    nativeSeed.model.gruWeights.forEach(row => row.fill(0));
    nativeSeed.model.outputWeights.forEach(row => row.fill(0));
    nativeSeed.model.outputWeights[gearRow(1)][nativeHidden] = 0.05;
    for (let j = 0; j < nativeHidden; j++) {
        nativeSeed.model.gruWeights[j][drivingPolicyInputs(nativeConfig) + nativeHidden] = -2;
        nativeSeed.model.gruWeights[2 * nativeHidden + j][2 + drivingCameraInputs(nativeConfig) + j] = 2;
    }
    const nativePolicy = await create(nativeConfig, nativeSeed);
    const nativeBatch = [
        { pedal: 0.7, steering: -0.65, gear: -1 },
        { pedal: -0.7, steering: 0.65, gear: 1 },
        { pedal: 0, steering: 0, gear: 1 },
    ].map((action, cue) => {
        const input = makeInput(nativeConfig, 0, false);
        input.features.fill(0);
        input.features.splice(0, 3, ...Array.from({ length: 3 }, (_, j) => j === cue ? 1 : -1));
        input.history = [{ capturedAt: 1000, vision: input.vision }];
        return { input, targets: [{ step: 0, ...demonstrationTarget(action) }] };
    });
    const nativePredictions = () => Promise.all(nativeBatch.map(async ({ input }) => (await predict(nativePolicy, input)).plan[0]));
    const nativeBefore = await nativePredictions();
    const nativeBatches = 32;
    await withoutReadbacks('Recorded GRU learns distinct control contexts', async () => {
        for (let i = 0; i < nativeBatches; i++) {
            await nativePolicy.trainBatchAsync(async () => {
                await nativePolicy.learnRecordedBatchAsync(nativeBatch, () => true);
            });
        }
    });
    const nativeAfter = await nativePredictions(), nativeWeights = await nativePolicy.checkpointAsync();
    const recurrentWeights = model => model.gruWeights.map(row => row.slice(drivingPolicyInputs(nativeConfig), -1));
    assert(changed(recurrentWeights(nativeSeed.model), recurrentWeights(nativeWeights.model)), 'Recorded batch trains the GRU recurrent weights');
    assert(nativeWeights.model.steps === nativeBatches * nativeBatch.length, 'Recorded batch counts each committed origin');
    const totalAnalogError = predictions => predictions.reduce((sum, { action }, i) => {
        const target = nativeBatch[i].targets[0].action;
        return sum + Math.abs(action.pedal - target.pedal) + Math.abs(action.steering - target.steering);
    }, 0);
    const analogErrorBefore = totalAnalogError(nativeBefore), analogErrorAfter = totalAnalogError(nativeAfter);
    assert(analogErrorAfter < 0.7 * analogErrorBefore,
        `Recorded batch reduces native analog error across opposing commands (${analogErrorBefore} → ${analogErrorAfter})`);
    assert(nativeAfter[0].action.pedal > 0.2 && nativeAfter[0].action.steering < -0.2
        && nativeAfter[1].action.pedal < -0.2 && nativeAfter[1].action.steering > 0.2,
        'Native actions distinguish throttle, braking, and both steering directions');
    assert(nativeBefore.every(({ action }) => action.gear === 1)
        && nativeAfter.every(({ action }, i) => action.gear === nativeBatch[i].targets[0].action.gear),
        'Native direction logits learn reverse and forward targets on distinct inputs');
    nativePolicy.dispose();

    // Compare reused storage with a newly restored GPU for every update. Vary
    // history length and capture sharing to expose stale state/gradient contents.
    const reused = await create(config);
    for (let iteration = 0; iteration < 4; iteration++) {
        const sample = makeInput(config, iteration, iteration % 2 === 0, iteration === 2);
        const fresh = await create(config, await reused.checkpointAsync());
        const held = await reused.decideAsync(sample, false), expected = await fresh.decideAsync(sample, false);
        const replay = makeInput(config, iteration + 1, true, true);
        await reused.learnDemonstrationAsync(replay, demonstrationTarget(action));
        await fresh.learnDemonstrationAsync(replay, demonstrationTarget(action));
        await reused.learnAsync(held, 0.4, replay, 0.2, credits(held), iteration % 2 === 0);
        await fresh.learnAsync(expected, 0.4, replay, 0.2, credits(expected), iteration % 2 === 0);
        reused.releaseDecision(held); fresh.releaseDecision(expected);
        compare(await reused.checkpointAsync(), await fresh.checkpointAsync(), 'Reused workspace versus fresh GPU');
        fresh.dispose();
    }
    reused.dispose();
    const seedPolicy = new DrivingPolicy({ game: 'acc', car: 'GT3', map: 'monza' }, drivingObservationInputs(config), () => 0.6, config);
    const seed = seedPolicy.checkpoint();
    seed.model.cameraConvolutionWeights.forEach((row, filter) => {
        for (let i = 0; i < DRIVING_CAMERA_CONV_INPUTS; i++) row[i] = Math.sin((filter + 1) * (i + 1)) * 0.06;
    });
    seed.model.outputWeights.forEach((row, index) => {
        row[0] = 0.1; row[1] = -0.05;
        if (index % planStride === actionOutputs) row[2] = 0.5;
    });
    const gpu = await create(config, seed), input = makeInput(config, 1, true, true);
    const target = { pedal: Math.tanh(0.4), steering: Math.tanh(0.15), gear: -1 };
    const objective = async () => {
        const decision = await predict(gpu, input);
        const [point] = decision.plan;
        const means = point.means;
        return -0.5 * means.reduce((sum, mean, i) => sum + (mean - [0.4, 0.15][i]) ** 2, 0)
            - 0.5 * normalizedMotion(point, config).reduce((sum, value, i) => sum + (value - normalizedMotion(planMotion, config)[i]) ** 2, 0)
            + Math.log(point.gearProbabilities[gearIndex(target.gear)]);
    };
    const before = await gpu.checkpointAsync(), coordinates = [];
    for (const row of [0, DRIVING_CAMERA_FILTERS - 1]) {
        for (const column of [0, DRIVING_CAMERA_CONV_INPUTS - 1, DRIVING_CAMERA_CONV_INPUTS]) coordinates.push({
            key: 'cameraConvolutionWeights', row, column, buffer: gpu.gpu.cameraConvolutionWeights,
            index: row * (DRIVING_CAMERA_CONV_INPUTS + 1) + column, value: before.model.cameraConvolutionWeights[row][column] });
    }
    for (const row of [0, 31]) {
        for (const column of [0, 7, 24, DRIVING_CAMERA_CONV_OUTPUTS - 1, DRIVING_CAMERA_CONV_OUTPUTS]) coordinates.push({
            key: 'cameraProjectionWeights', row, column, buffer: gpu.gpu.cameraProjectionWeights,
            index: row * (DRIVING_CAMERA_CONV_OUTPUTS + 1) + column, value: before.model.cameraProjectionWeights[row][column] });
    }
    const inputs = drivingPolicyInputs(config), h = config.network.hiddenUnits;
    for (let gate = 0; gate < 3; gate++) {
        const row = gate * h;
        for (const column of [0, inputs, inputs + 1, inputs + h]) coordinates.push({ key: 'gruWeights', row, column,
            buffer: gpu.gpu.gruWeights, index: row * (inputs + h + 1) + column, value: before.model.gruWeights[row][column] });
    }
    // Check all direction logits and all four motion rows.
    for (let row = 0; row < planStride; row++) for (const column of [0, h]) coordinates.push({ key: 'outputWeights', row, column,
        buffer: gpu.gpu.outputWeights, index: row * (h + 1) + column, value: before.model.outputWeights[row][column] });
    for (const coordinate of coordinates) {
        const epsilon = 0.01;
        gpu.gpu.device.queue.writeBuffer(coordinate.buffer, coordinate.index * 4, new Float32Array([coordinate.value + epsilon]));
        const plus = await objective();
        gpu.gpu.device.queue.writeBuffer(coordinate.buffer, coordinate.index * 4, new Float32Array([coordinate.value - epsilon]));
        const minus = await objective();
        gpu.gpu.device.queue.writeBuffer(coordinate.buffer, coordinate.index * 4, new Float32Array([coordinate.value]));
        coordinate.derivative = (plus - minus) / (2 * epsilon);
    }
    await withoutReadbacks('Finite-difference update', () => gpu.learnDemonstrationAsync(input, demonstrationTarget(target)));
    const after = await gpu.checkpointAsync();
    let maxDerivativeError = 0;
    for (const coordinate of coordinates) {
        const rows = after.model[coordinate.key];
        const actual = (rows[coordinate.row][coordinate.column] - coordinate.value) / config.learning.demonstrationRate;
        const error = Math.abs(actual - coordinate.derivative);
        assert(error < 0.00005 + Math.abs(coordinate.derivative) * 0.02,
            `Finite differences ${coordinate.key}/${coordinate.row}/${coordinate.column}: ${actual} vs ${coordinate.derivative}`);
        maxDerivativeError = Math.max(maxDerivativeError, error);
    }
    assert(coordinates.some(({ key, derivative }) => key === 'cameraConvolutionWeights' && Math.abs(derivative) > 1e-5),
        'Finite differences exercise convolution weights');
    gpu.dispose();

    // Spatial and temporal regressions exercise the same GPU kernels used by training.
    const spatialSeed = JSON.parse(JSON.stringify(seed));
    const spatialConfig = spatialSeed.configuration;
    const spatialColumns = [0, DRIVING_VISION_WIDTH - 1, DRIVING_VISION_INPUTS - 1];
    const kernelSize = DRIVING_CAMERA_KERNEL_SIZE;
    const filterPixels = DRIVING_CAMERA_CONV_WIDTH * DRIVING_CAMERA_CONV_HEIGHT;
    const encodedColumns = [0, DRIVING_CAMERA_CONV_WIDTH - 1, 2 * filterPixels - 1];
    spatialSeed.model.cameraConvolutionWeights.forEach(row => row.fill(0));
    spatialSeed.model.cameraConvolutionWeights[0][0] = 1;
    spatialSeed.model.cameraConvolutionWeights[0][kernelSize - 1] = 1;
    spatialSeed.model.cameraConvolutionWeights[1][DRIVING_CAMERA_CONV_INPUTS - 1] = 1;
    spatialSeed.model.cameraProjectionWeights.forEach(row => row.fill(0));
    encodedColumns.forEach((column, row) => { spatialSeed.model.cameraProjectionWeights[row][column] = 1; });
    const spatial = await create(spatialConfig, spatialSeed);
    const projectedVision = async (column) => {
        const sample = makeInput(spatialConfig, 0, false), features = new Float32Array(DRIVING_VISION_INPUTS);
        features[column] = 0.75;
        sample.vision = { classNames, features };
        const { pass } = await spatial.gpu.forward(sample);
        try { return (await spatial.gpu.download([pass.features])).slice(2, 5); }
        finally { spatial.gpu.release(pass); }
    };
    const projectedCell = Math.tanh(0.75);
    close(await projectedVision(spatialColumns[0]), [projectedCell, 0, 0], 'Left track cell reaches its learned projection');
    close(await projectedVision(spatialColumns[1]), [0, projectedCell, 0], 'The same class on the right is distinguished from the left');
    close(await projectedVision(spatialColumns[2]), [0, 0, projectedCell], 'Relative depth reaches its learned projection');
    // The candidate reads the first projected cell and the current speed with update = 0.5.
    spatialSeed.model.gruWeights.forEach(row => row.fill(0));
    spatialSeed.model.gruWeights[2 * h][2] = 1;
    spatialSeed.model.gruWeights[2 * h][2 + drivingCameraInputs(config)] = 1;
    spatialSeed.model.outputWeights.forEach(row => row.fill(0));
    spatialSeed.model.outputWeights[0][0] = 1;
    spatial.gpu.device.queue.writeBuffer(spatial.gpu.gruWeights, 0, new Float32Array(spatialSeed.model.gruWeights.flat()));
    spatial.gpu.device.queue.writeBuffer(spatial.gpu.outputWeights, 0, new Float32Array(spatialSeed.model.outputWeights.flat()));
    const advanceHidden = (previous, input) => (previous + Math.tanh(input)) / 2;
    const visionAt = value => {
        const features = new Float32Array(DRIVING_VISION_INPUTS);
        features[0] = value;
        return { classNames, features };
    };
    const recurrentSample = (speed, history = []) => {
        const sample = makeInput(spatialConfig, 0, false);
        sample.features.fill(0);
        sample.features[0] = speed;
        sample.vision = visionAt(0);
        sample.history = history.map((value, index) => ({
            capturedAt: (index + 1) * 100, vision: visionAt(value),
        }));
        return sample;
    };
    const liveOutput = async sample => {
        const { pass, outputs } = await spatial.gpu.forward(sample);
        spatial.gpu.release(pass);
        return outputs[0];
    };
    const checkReplay = async (sample, sequence, label) => {
        const pass = spatial.gpu.replay(sample);
        try {
            assert(pass.steps === sequence.length, `${label} processes the full replay sequence`);
            const [seed] = await spatial.gpu.download([pass.states]);
            const [output] = await spatial.gpu.download([pass.outputs]);
            close([seed, output], [0, sequence.reduce(advanceHidden, 0)], label);
        } finally { spatial.gpu.release(pass); }
    };
    await liveOutput(recurrentSample(-0.6));
    const currentSpeed = 0.4, priorPixels = [0.7, 0.2, 0.1];
    const recurrentFeatures = [...priorPixels.map(Math.tanh), currentSpeed];
    const supplied = recurrentSample(currentSpeed, priorPixels);
    const expected = recurrentFeatures.reduce(advanceHidden, 0);
    close([await liveOutput(supplied)], [expected], 'Live prediction uses historical vision and current telemetry');
    const reordered = await liveOutput(recurrentSample(currentSpeed, [...priorPixels].reverse()));
    assert(Math.abs(reordered - expected) > 0.001, 'Vision history order affects predictions with the same current observation');
    const injectedTelemetry = { ...supplied, history: supplied.history.map(frame => ({ ...frame, features: supplied.features })) };
    close([await liveOutput(injectedTelemetry)], [expected], 'Historical telemetry does not affect predictions');
    await checkReplay(supplied, recurrentFeatures, 'Replay uses the same bounded history as inference');
    close([await liveOutput(recurrentSample(0.9))], [advanceHidden(0, 0.9)], 'A new prediction starts with zero hidden state');
    close([(await spatial.gpu.predictRecorded(supplied))[0]], [expected],
        'Held-out evaluation uses the same consecutive frames as live prediction');
    await checkReplay(recurrentSample(0.8), [0.8], 'Replay with empty history uses the current observation');
    spatial.dispose();

    for (const visionHistory of [true, false]) {
        const c = cloneConfig(config);
        const policy = await create(c), sample = makeInput(c, 0, visionHistory);
        sample.vision = { classNames, features: new Float32Array(DRIVING_VISION_INPUTS) };
        const start = await policy.checkpointAsync();
        await policy.learnDemonstrationAsync(sample, demonstrationTarget(action));
        const finish = await policy.checkpointAsync();
        for (const key of ['cameraConvolutionWeights', 'cameraProjectionWeights']) {
            assert(changed(start.model[key].map(row => row.slice(0, -1)),
                finish.model[key].map(row => row.slice(0, -1))) === visionHistory, `${key} uses historical vision gradients when present`);
        }
        policy.dispose();
    }
    for (const variant of ['zero-rates', 'large-logits']) {
        const c = cloneConfig(config);
        if (variant === 'zero-rates') { c.learning.actorRate = c.learning.criticRate = c.learning.demonstrationRate = 0; }
        else c.learning.weightLimit = 2000;
        const document = new DrivingPolicy(seed.model.context, drivingObservationInputs(c), () => 0.6, c).checkpoint();
        const gear = -1;
        if (variant === 'large-logits') {
            document.model.outputWeights[gearRow(gear)].fill(0);
            document.model.outputWeights[gearRow(gear)][c.network.hiddenUnits] = 1000;
        }
        const policy = await create(c, document), sample = makeInput(c), start = await policy.checkpointAsync();
        if (variant === 'large-logits') assert((await predict(policy, sample)).plan[0].gearProbabilities[gearIndex(gear)] === 1, 'Large logits remain stable');
        await policy.learnDemonstrationAsync(sample, demonstrationTarget({ pedal: -1, steering: -1, gear }));
        if (variant === 'zero-rates') {
            const decision = await policy.decideAsync(sample, true);
            await policy.learnAsync(decision, 2, sample, 0.2, credits(decision)); policy.releaseDecision(decision);
            await policy.learnPlannedActionsAsync(sample, [{ step: 1, ...demonstrationTarget(action) }]);
        }
        const finish = await policy.checkpointAsync(); finite(finish);
        if (variant === 'zero-rates') {
            for (const key of allWeightKeys) if (start.model[key])
                close(start.model[key].flat(2), finish.model[key].flat(2), 'Zero learning rates', 1e-12);
            assert(finish.model.steps === 2, 'Count completed transitions with zero rates');
        } else close(start.model.outputWeights.slice(DRIVING_ANALOG_AXES, actionOutputs).flat(), finish.model.outputWeights.slice(DRIVING_ANALOG_AXES, actionOutputs).flat(), 'Stable large logits');
        policy.dispose();
    }
    // Independent CPU forward oracle and numerical derivatives exercise both
    // normalizers through the production GPU path, including vision history.
    const normalizedConfig = cloneConfig();
    normalizedConfig.observation.features = ['vision', 'speed', 'centerline'];
    normalizedConfig.network.hiddenUnits = 4;
    normalizedConfig.network.cameraProjectionUnits = 16;
    normalizedConfig.actions.planTimesSeconds = [0, 0.1, 0.2];
    normalizedConfig.learning.demonstrationRate = 0.05;
    normalizedConfig.learning.gradientNormLimit = 1e6;
    const normH = normalizedConfig.network.hiddenUnits, normInputs = drivingPolicyInputs(normalizedConfig);
    const normalized = await create(normalizedConfig);
    const normalizedSeed = await normalized.checkpointAsync();
    normalizedSeed.model.outputWeights.forEach((row, r) => row.forEach((_value, c) => {
        if (c < normH) row[c] = Math.sin(1 + r * 0.7 + c) * 0.2;
        else if (r % planStride === actionOutputs) row[c] = 0.9;
    }));
    // Give the reset gate a visible effect and start both encoders at the same weights.
    for (let unit = 0; unit < normH; unit++) {
        const row = 2 * normH + unit, column = normInputs + (unit + 1) % normH;
        normalizedSeed.model.gruWeights[row][column] = 0.25;
        normalizedSeed.model.sac.targetEncoder.gruWeights[row][column] = 0.25;
    }
    normalized.dispose();
    const normalizedPolicy = await create(normalizedConfig, normalizedSeed);
    const normalizedInput = makeInput(normalizedConfig, 2, true, true);
    const norm = (values, gain, bias) => {
        const mean = values.reduce((a, b) => a + b, 0) / values.length;
        const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length;
        return values.map((value, i) => (value - mean) / Math.sqrt(variance + normalizedConfig.network.layerNormEpsilon) * gain[i] + bias[i]);
    };
    const normalizedPass = await normalizedPolicy.gpu.forward(normalizedInput);
    const normalizedFeatures = await normalizedPolicy.gpu.download([normalizedPass.pass.features]);
    for (const { offset: location, projection } of normalizedPass.pass.vision) {
        const input = await normalizedPolicy.gpu.download([projection.input]);
        const encoded = [];
        for (const filter of normalizedSeed.model.cameraConvolutionWeights) {
            for (let row = 0; row < DRIVING_VISION_HEIGHT; row += kernelSize) {
                for (let column = 0; column < DRIVING_VISION_WIDTH; column += kernelSize) {
                    let sum = filter.at(-1), weight = 0;
                    for (let channel = 0; channel < DRIVING_VISION_CHANNELS; channel++) {
                        const base = channel * DRIVING_VISION_HEIGHT * DRIVING_VISION_WIDTH;
                        for (let y = row; y < row + kernelSize; y++) {
                            for (let x = column; x < column + kernelSize; x++) {
                                sum += filter[weight++] * input[base + y * DRIVING_VISION_WIDTH + x];
                            }
                        }
                    }
                    encoded.push(Math.tanh(sum));
                }
            }
        }
        close(await normalizedPolicy.gpu.download([projection.encoded]), encoded, 'Vision convolution CPU oracle');
        const features = [...encoded, 1];
        const raw = normalizedSeed.model.cameraProjectionWeights.map(row => row.reduce((sum, value, i) => sum + value * features[i], 0));
        const offset = new Uint32Array((await normalizedPolicy.gpu.download([location])).buffer)[0];
        close(Array.from(normalizedFeatures.slice(offset, offset + raw.length)),
            norm(raw, ...normalizedSeed.model.cameraNormWeights), 'Vision projection and LayerNorm CPU oracle', 0.00003);
    }
    const normGate = (sums, gate) => norm(sums,
        ...normalizedSeed.model.gruNormWeights.map(row => row.slice(gate * normH, (gate + 1) * normH)));
    const [updateRows, resetRows, candidateRows] = [0, 1, 2].map(gate =>
        normalizedSeed.model.gruWeights.slice(gate * normH, (gate + 1) * normH));
    const dot = (row, vector) => vector.reduce((sum, value, i) => sum + value * row[i], 0);
    const gpuStates = await normalizedPolicy.gpu.download([normalizedPass.pass.states]);
    let oracleHidden = new Array(normH).fill(0);
    for (let t = 0; t < normalizedPass.pass.steps; t++) {
        const features = normalizedFeatures.slice(t * normInputs, (t + 1) * normInputs);
        const vector = [...features, ...oracleHidden, 1];
        const update = normGate(updateRows.map(row => dot(row, vector)), 0).map(sigmoid);
        const reset = normGate(resetRows.map(row => dot(row, vector)), 1).map(sigmoid);
        const recurrence = candidateRows.map(row => dot(row.slice(normInputs, normInputs + normH), oracleHidden));
        const candidate = normGate(candidateRows.map((row, unit) =>
            dot(row, features) + row[normInputs + normH] + reset[unit] * recurrence[unit]), 2).map(Math.tanh);
        oracleHidden = oracleHidden.map((value, unit) => update[unit] * value + (1 - update[unit]) * candidate[unit]);
        const stateOffset = (t + 1) * 5 * normH;
        close(gpuStates.slice(stateOffset, stateOffset + 5 * normH),
            [...oracleHidden, ...update, ...reset, ...candidate, ...recurrence], `Normalized GRU CPU oracle at step ${t}`);
    }
    const expectedOutputs = normalizedSeed.model.outputWeights.map(row => dot(row, [...oracleHidden, 1]));
    close(normalizedPass.outputs, expectedOutputs, 'Normalized GRU output CPU oracle');
    normalizedPolicy.gpu.release(normalizedPass.pass);
    const normalizedTarget = { pedal: Math.tanh(0.4), steering: Math.tanh(-0.2), gear: 1 };
    const normalizedGearlessTarget = { step: 0, ...demonstrationTarget(normalizedTarget), gearWeight: 0 };
    const normalizedObjective = async () => {
        const decision = await predict(normalizedPolicy, normalizedInput, reverseOnly);
        const [point] = decision.plan;
        return -0.5 * point.means.reduce((sum, value, i) => sum + (value - [0.4, -0.2][i]) ** 2, 0)
            - 0.5 * normalizedMotion(point, normalizedConfig).reduce((sum, value, i) => sum + (value - normalizedMotion(planMotion, normalizedConfig)[i]) ** 2, 0);
    };
    const normBefore = await normalizedPolicy.checkpointAsync(), normCoordinates = [];
    const addCoordinates = (key, rows, buffer, rowIndices, columns) => {
        for (const row of rowIndices) for (const column of columns) normCoordinates.push({ key, row, column,
            buffer, index: row * rows[0].length + column, value: rows[row][column] });
    };
    addCoordinates('cameraConvolutionWeights', normBefore.model.cameraConvolutionWeights, normalizedPolicy.gpu.cameraConvolutionWeights,
        [0, 7], [0, DRIVING_CAMERA_CONV_INPUTS - 1, DRIVING_CAMERA_CONV_INPUTS]);
    addCoordinates('cameraProjectionWeights', normBefore.model.cameraProjectionWeights, normalizedPolicy.gpu.cameraProjectionWeights,
        [0, 15], [0, 17, normBefore.model.cameraProjectionWeights[0].length - 1]);
    for (let gate = 0; gate < 3; gate++) addCoordinates('gruWeights', normBefore.model.gruWeights,
        normalizedPolicy.gpu.gruWeights, [gate * normH], [2, normInputs, normInputs + 1, normInputs + normH]);
    for (let unit = 1; unit < normH; unit++) {
        addCoordinates('gruWeights', normBefore.model.gruWeights, normalizedPolicy.gpu.gruWeights,
            [2 * normH + unit], [normInputs + (unit + 1) % normH]);
    }
    for (const key of ['cameraNormWeights', 'gruNormWeights']) addCoordinates(key, normBefore.model[key], normalizedPolicy.gpu[key],
        [0, 1], key === 'cameraNormWeights' ? [0, 7, 15] : [0, normH, 2 * normH]);
    addCoordinates('outputWeights', normBefore.model.outputWeights, normalizedPolicy.gpu.outputWeights, [0, 1, 2, ...Array.from({ length: planStride - actionOutputs }, (_, i) => actionOutputs + i)], [0, normH]);
    for (const coordinate of normCoordinates) {
        const epsilon = 0.002;
        normalizedPolicy.gpu.device.queue.writeBuffer(coordinate.buffer, coordinate.index * 4, new Float32Array([coordinate.value + epsilon]));
        const plus = await normalizedObjective();
        normalizedPolicy.gpu.device.queue.writeBuffer(coordinate.buffer, coordinate.index * 4, new Float32Array([coordinate.value - epsilon]));
        const minus = await normalizedObjective();
        normalizedPolicy.gpu.device.queue.writeBuffer(coordinate.buffer, coordinate.index * 4, new Float32Array([coordinate.value]));
        coordinate.derivative = (plus - minus) / (2 * epsilon);
    }
    await withoutReadbacks('Normalized finite-difference update', () => normalizedPolicy.learnPlannedActionsAsync(normalizedInput, [normalizedGearlessTarget]));
    const normAfter = await normalizedPolicy.checkpointAsync();
    let normalizedDerivativeError = 0;
    for (const coordinate of normCoordinates) {
        const rows = normAfter.model[coordinate.key];
        const actual = (rows[coordinate.row][coordinate.column] - coordinate.value) / normalizedConfig.learning.demonstrationRate;
        const error = Math.abs(actual - coordinate.derivative);
        assert(error < 0.0002 + Math.abs(coordinate.derivative) * 0.03,
            `Normalized finite differences ${coordinate.key}/${coordinate.row}/${coordinate.column}: ${actual} vs ${coordinate.derivative}`);
        normalizedDerivativeError = Math.max(normalizedDerivativeError, error);
    }
    for (const key of allWeightKeys) {
        assert(normCoordinates.some(coordinate => coordinate.key === key && Math.abs(coordinate.derivative) > 1e-5),
            `Normalized derivative fixture exercises ${key}`);
        assert(changed(normBefore.model[key], normAfter.model[key]), `Normalized update trains ${key}`);
    }
    assert(normCoordinates.some(({ key, column, derivative }) => key === 'gruNormWeights'
        && column === normH && Math.abs(derivative) > 1e-5), 'Normalized finite differences exercise the reset gate');
    assert(normCoordinates.some(({ key, row, column, derivative }) => key === 'gruWeights'
        && row >= 2 * normH && column === normInputs + (row + 1) % normH && Math.abs(derivative) > 1e-5),
        'Normalized finite differences exercise cross-unit candidate recurrence');
    const normalizedReload = await create(normalizedConfig, JSON.parse(JSON.stringify(normAfter)));
    close((await predict(normalizedPolicy, normalizedInput)).plan.flatMap(point => point.means),
        (await predict(normalizedReload, normalizedInput)).plan.flatMap(point => point.means), 'Normalized checkpoint reload');
    normalizedReload.dispose(); normalizedPolicy.dispose();

    const flattenWeights = checkpoint => [...allWeightKeys.flatMap(key => checkpoint.model[key]?.flat(2) ?? []),
        ...checkpoint.model.sac.criticWeights.flat(), ...checkpoint.model.sac.logStds];
    const normOf = values => Math.sqrt(values.reduce((sum, value) => sum + value * value, 0));
    const deltaFrom = (before, after) => {
        const initial = flattenWeights(before);
        return flattenWeights(after).map((value, i) => value - initial[i]);
    };
    const clippingSeed = JSON.parse(JSON.stringify(normBefore));
    clippingSeed.configuration.learning.gradientNormLimit = 0.05;
    const clipped = await create(clippingSeed.configuration, clippingSeed);
    await withoutReadbacks('Global clipped update', () => clipped.learnPlannedActionsAsync(normalizedInput, [normalizedGearlessTarget]));
    const clippedAfter = await clipped.checkpointAsync(), clippedDiagnostics = await clipped.gpu.trainingDiagnostics();
    const unclippedDelta = deltaFrom(normBefore, normAfter), clippedDelta = deltaFrom(clippingSeed, clippedAfter);
    const clipScale = Math.min(1, clippingSeed.configuration.learning.gradientNormLimit * normalizedConfig.learning.demonstrationRate / normOf(unclippedDelta));
    assert(clipScale < 0.9, 'Global clipping fixture exceeds the threshold');
    close(clippedDelta, unclippedDelta.map(value => value * clipScale), 'Global clipping preserves full-parameter update direction', 0.0000003);
    assert(normOf(clippedDelta) <= normalizedConfig.learning.demonstrationRate * clippingSeed.configuration.learning.gradientNormLimit + 0.000002,
        'Global clipping bounds the full accumulated parameter update');
    close([clippedDiagnostics.gradientNorm, clippedDiagnostics.clipScale, clippedDiagnostics.updateNorm],
        [normOf(unclippedDelta) / normalizedConfig.learning.demonstrationRate, clipScale, normOf(clippedDelta)], 'Clipping diagnostics', 0.00003);
    clipped.dispose();

    // SAC replay batches average their contributions before one global clip.
    const sequenceClipped = await create(clippingSeed.configuration, clippingSeed), clipSequence = [];
    for (let i = 0; i < 4; i++) {
        const decision = await sequenceClipped.decideAsync(normalizedInput, true, reverseOnly);
        sequenceClipped.releaseDecision(decision);
        clipSequence.push({ startedAt: i * 100, endedAt: (i + 1) * 100, reward: 3,
            input: normalizedInput, next: normalizedInput, nextGears: reverseOnly,
            samples: [{ decision, credits: credits(decision), rewardShare: 1 }] });
    }
    await withoutReadbacks('Clipped sequence commit', () => sequenceClipped.trainBatchAsync(() => sequenceClipped.learnSequenceAsync(clipSequence, normalizedInput)));
    const clippedSequenceResult = await sequenceClipped.checkpointAsync(), sequenceDiagnostics = await sequenceClipped.gpu.trainingDiagnostics();
    const sequenceUnclipped = await create(normalizedConfig, normBefore);
    await sequenceUnclipped.trainBatchAsync(() => sequenceUnclipped.learnSequenceAsync(clipSequence, normalizedInput));
    const sequenceDelta = deltaFrom(normBefore, await sequenceUnclipped.checkpointAsync());
    const sequenceNorm = normOf(sequenceDelta) / normalizedConfig.learning.demonstrationRate;
    const sequenceClipScale = Math.min(1, clippingSeed.configuration.learning.gradientNormLimit / sequenceNorm);
    assert(sequenceClipScale < 0.9, 'Sequence clipping fixture exceeds the threshold');
    close(deltaFrom(clippingSeed, clippedSequenceResult), sequenceDelta.map(value => value * sequenceClipScale),
        'Sequence clipping preserves the average gradient direction', 0.0000003);
    close([sequenceDiagnostics.gradientNorm, sequenceDiagnostics.clipScale], [sequenceNorm, sequenceClipScale / sequenceDiagnostics.samples],
        'Sequence diagnostics report the average gradient norm', 0.00003);
    assert(normOf(deltaFrom(clippingSeed, clippedSequenceResult)) <= normalizedConfig.learning.demonstrationRate * clippingSeed.configuration.learning.gradientNormLimit + 0.000002,
        'Sequence global clip covers all accumulated replays');
    assert(sequenceDiagnostics.samples === 4, 'Sequence diagnostics count all accumulated replays');
    sequenceClipped.dispose(); sequenceUnclipped.dispose();

    // Equal plan targets add their full trunk gradients and retain each head's contribution.
    const planSumSeed = JSON.parse(JSON.stringify(normBefore));
    for (let step = 1; step < normalizedConfig.actions.planTimesSeconds.length; step++) {
        for (let row = 0; row < planStride; row++) planSumSeed.model.outputWeights[step * planStride + row] = planSumSeed.model.outputWeights[row].slice();
    }
    const oneHead = await create(normalizedConfig, planSumSeed), allHeads = await create(normalizedConfig, planSumSeed);
    const equalTargets = normalizedConfig.actions.planTimesSeconds.map((_time, step) => ({ ...normalizedGearlessTarget, step }));
    await oneHead.learnPlannedActionsAsync(normalizedInput, equalTargets.slice(0, 1));
    await allHeads.learnPlannedActionsAsync(normalizedInput, equalTargets);
    const oneHeadAfter = await oneHead.checkpointAsync(), allHeadsAfter = await allHeads.checkpointAsync();
    for (const key of allWeightKeys.filter(key => key !== 'outputWeights')) {
        const initial = planSumSeed.model[key].flat(2);
        close(allHeadsAfter.model[key].flat(2).map((value, i) => value - initial[i]),
            oneHeadAfter.model[key].flat(2).map((value, i) => (value - initial[i]) * equalTargets.length),
            `Plan targets sum trunk gradients/${key}`, 0.0000003);
    }
    for (const { step } of equalTargets) {
        close(allHeadsAfter.model.outputWeights.slice(step * planStride, (step + 1) * planStride).flat(),
            oneHeadAfter.model.outputWeights.slice(0, planStride).flat(),
            `Plan loss preserves each active head contribution/${step}`, 0.0000003);
    }
    oneHead.dispose(); allHeads.dispose();

    const invalidGradientPolicy = await create(normalizedConfig, normBefore);
    const invalidGpu = invalidGradientPolicy.gpu, invalidParameters = invalidGpu.parameters();
    for (const invalid of [Infinity, -Infinity, NaN, 0]) {
        const clear = invalidGpu.device.createCommandEncoder();
        invalidParameters.forEach(({ gradient }) => clear.clearBuffer(gradient));
        invalidGpu.device.queue.submit([clear.finish()]);
        invalidGpu.device.queue.writeBuffer(invalidParameters[0].gradient, 0, new Float32Array([invalid]));
        if (invalid !== 0) invalidGpu.device.queue.writeBuffer(invalidParameters[1].gradient, 0, new Float32Array([1]));
        const apply = invalidGpu.device.createCommandEncoder();
        invalidGpu.applyGradients(apply, 1); invalidGpu.device.queue.submit([apply.finish()]);
        compare(await invalidGradientPolicy.checkpointAsync(), normBefore, 'Nonfinite or zero global gradient preserves every parameter');
        const diagnostic = await invalidGpu.trainingDiagnostics();
        assert(diagnostic.updateNorm === 0 && diagnostic.finite === (invalid === 0), 'Invalid and zero gradient diagnostics');
        assert(diagnostic.clipScale === (invalid === 0 ? 1 : 0), 'Nonfinite gradient rejects the entire commit');
    }
    invalidGradientPolicy.dispose();
    const normalization = { finiteDifferences: normCoordinates.length, maxDerivativeError: normalizedDerivativeError,
        clipping: clippedDiagnostics, sequenceClipping: sequenceDiagnostics };
    const constantSeed = JSON.parse(JSON.stringify(normBefore));
    constantSeed.configuration.learning.weightLimit = 2000;
    for (const key of ['cameraProjectionWeights', 'gruWeights']) constantSeed.model[key].forEach(row => {
        row.fill(0); row[row.length - 1] = 1000;
    });
    const constantPolicy = await create(constantSeed.configuration, constantSeed);
    const constantPass = await constantPolicy.gpu.forward(normalizedInput);
    const constantFeatures = await constantPolicy.gpu.download([constantPass.pass.features]);
    for (let t = 0; t < constantPass.pass.steps; t++) close(Array.from(constantFeatures.slice(t * normInputs + 2,
        t * normInputs + 2 + normalizedConfig.network.cameraProjectionUnits)), new Array(16).fill(0), 'Zero-variance camera normalization');
    close(constantPass.outputs, constantSeed.model.outputWeights.map(row => row[normH]), 'Large constant gate sums normalize before nonlinearities');
    constantPolicy.gpu.release(constantPass.pass);
    await withoutReadbacks('Zero-variance normalization backward', () => constantPolicy.learnPlannedActionsAsync(normalizedInput, [normalizedGearlessTarget]));
    const constantAfter = await constantPolicy.checkpointAsync(); finite(constantAfter);
    assert(changed(constantSeed.model.gruNormWeights, constantAfter.model.gruNormWeights), 'Zero-variance gates retain trainable bias gradients');
    constantPolicy.dispose();

    const productionConfig = cloneConfig(), productionPolicy = await create(productionConfig);
    const productionSample = makeInput(productionConfig), productionBefore = await productionPolicy.checkpointAsync();
    await withoutReadbacks('Default 256-feature normalized training', () => productionPolicy.learnDemonstrationAsync(productionSample, demonstrationTarget(action)));
    const productionAfter = await productionPolicy.checkpointAsync();
    assertTrained(productionBefore, productionAfter, 'Default normalized model');
    for (const key of ['cameraNormWeights', 'gruNormWeights']) assert(changed(productionBefore.model[key], productionAfter.model[key]), `Default normalized model trains ${key}`);
    normalization.defaultClipping = await productionPolicy.gpu.trainingDiagnostics();
    productionPolicy.dispose();
    const soak = [];
    if (soakIterations) for (const variant of ['default', 'saturated']) {
        const c = cloneConfig();
        if (variant === 'saturated') {
            c.network.cameraLayerNorm = c.network.gruLayerNorm = false;
            c.network.cameraProjectionUnits = 32; c.network.hiddenUnits = 2;
            c.observation.features = ['vision', 'speed', 'centerline'];
        }
        let policy = await create(c);
        if (variant === 'saturated') {
            const saturated = await policy.checkpointAsync(); policy.dispose();
            // Amplify camera features beyond the tanh overflow threshold.
            saturated.model.cameraConvolutionWeights.forEach(row => row.fill(1));
            saturated.model.cameraProjectionWeights.forEach(row => row.fill(1));
            saturated.model.gruWeights.forEach(row => row.fill(0));
            saturated.model.gruWeights[2][2] = -1;
            saturated.model.gruWeights[3][2] = 1;
            saturated.model.gruWeights[4][2] = 1;
            saturated.model.gruWeights[5][2] = -1;
            policy = await create(c, saturated);
        }
        const samples = Array.from({ length: 6 }, (_, i) => makeInput(c, i, true, i % 2 === 1 && variant === 'default'));
        const initial = await policy.checkpointAsync(), started = performance.now();
        let checkpointReloads = 0, checkedDecisions = 0, maxCameraFeature = 0, maxHidden = 0;
        const checkDecision = async (sample) => {
            const decision = await policy.decideAsync(sample, true);
            assert([decision.value, ...decision.plan.flatMap(step => [...step.means, ...step.latent, ...step.gearProbabilities,
                step.action.pedal, step.action.steering])].every(Number.isFinite), `${variant}: finite decision`);
            checkedDecisions++;
            return decision;
        };
        for (let iteration = 0; iteration < soakIterations; iteration++) {
            const sample = samples[iteration % samples.length], next = samples[(iteration + 1) % samples.length];
            const decision = await checkDecision(sample);
            if (iteration === 0 && variant === 'saturated') {
                const features = await policy.gpu.download([decision.gpu.features]);
                const states = await policy.gpu.download([decision.gpu.states]);
                maxCameraFeature = Math.max(...features.map(Math.abs));
                for (let t = 1; t <= decision.gpu.steps; t++) {
                    for (let unit = 0; unit < c.network.hiddenUnits; unit++) {
                        maxHidden = Math.max(maxHidden, Math.abs(states[t * 5 * c.network.hiddenUnits + unit]));
                    }
                }
                assert(maxCameraFeature > 100 && maxHidden > 0.9 && maxHidden <= 1,
                    'Stress fixture reaches large camera features and bounded saturated GRU hidden states');
            }
            const target = { pedal: iteration % 3 ? 1 : -1,
                steering: Math.sin(iteration * 0.1), gear: drivingGearFromIndex(iteration % DRIVING_GEAR_COUNT) };
            try {
                await withoutReadbacks('Soak training', () => policy.trainBatchAsync(async () => {
                    await policy.learnAsync(decision, (iteration % 21) - 10, next, 0.2, credits(decision), iteration % 17 === 0);
                    await policy.learnDemonstrationAsync(sample, demonstrationTarget(target));
                    await policy.learnPlannedActionsAsync(sample, [{ step: c.actions.planTimesSeconds.length - 1, ...demonstrationTarget(target) }]);
                }));
            } finally { policy.releaseDecision(decision); }
            if ((iteration + 1) % 100 === 0) {
                const checkpoint = await policy.checkpointAsync(); finite(checkpoint);
                assert(checkpoint.model.steps === (iteration + 1) * 2, 'Every soak cycle records both learning steps');
                if ((iteration + 1) % 500 === 0) {
                    const restored = await create(c, JSON.parse(JSON.stringify(checkpoint)));
                    close((await predict(policy, next)).plan.flatMap(step => step.means),
                        (await predict(restored, next)).plan.flatMap(step => step.means), 'Soak checkpoint reload');
                    policy.dispose(); policy = restored; checkpointReloads++;
                }
                console.log(`Training soak ${variant}: ${iteration + 1}/${soakIterations} cycles, finite predictions and weights`);
            }
        }
        policy.releaseDecision(await checkDecision(samples[0]));
        const final = await policy.checkpointAsync(); finite(final);
        if (variant === 'default') assertTrained(initial, final, 'Default soak trains every layer');
        else assert(changed(initial.model.outputWeights, final.model.outputWeights), 'Saturated model continues learning');
        soak.push({ variant, cycles: soakIterations, trainingUpdates: soakIterations * 3, checkedDecisions, checkpointReloads,
            maxCameraFeature, maxHidden, seconds: (performance.now() - started) / 1000 });
        policy.dispose();
    }
    assert(errors.length === 0, errors.join('\n'));
    return { adapter: { vendor: adapter.info.vendor, architecture: adapter.info.architecture },
        checks: 'GPU-only prediction and learning, zero intermediate readbacks, convolution/projection/GRU/output finite differences, spatial and semantic input ordering, all layers and gates train, historical vision gradients, masks, terminal/clipped transitions, delayed plans, checkpoint reload/synchronization, custom layouts/rates, allocation-free warmed ticks, reused versus fresh workspaces, bounded buffers and device loss passed',
        activationCases, sequenceChecks: 'Three-frame history for inference and replay, independent predictions, adjacent-state replay, clipped double-Q Bellman targets, elapsed discount, terminal masks, Polyak targets, current-policy actor samples, learned entropy, and interrupted-batch rollback passed',
        nativeRecorded: { batches: nativeBatches, analogErrorBefore, analogErrorAfter,
            gears: nativeAfter.map(({ action }) => action.gear) },
        normalization, soak, finiteDifferences: { weightsChecked: coordinates.length, maxDerivativeError }, results };
}

app.whenReady().then(async () => {
    let window;
    try {
        await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
        window = new BrowserWindow({ show: false, webPreferences: { contextIsolation: true, nodeIntegration: false, backgroundThrottling: false } });
        window.webContents.on('console-message', (_event, _level, message) => process.stderr.write(message + '\n'));
        await window.loadURL(`http://127.0.0.1:${server.address().port}/`);
        const run = await window.webContents.executeJavaScript(`(async () => { ${bundle}
            try { return { result: await (${checks.toString()})(${process.argv.includes('--soak') ? 1000 : 0}, ${process.argv.includes('--target-gears')}) }; }
            catch (error) { return { error: error.stack || String(error) }; }
        })()`);
        if (run.error) process.stderr.write(run.error + '\n');
        else process.stdout.write(JSON.stringify(run.result, null, 2) + '\n');
        app.exit(run.error ? 1 : 0);
    } catch (error) { process.stderr.write(String(error.stack || error) + '\n'); app.exit(1); }
    finally { server.close(); window?.destroy(); }
});
