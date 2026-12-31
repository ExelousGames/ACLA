// Run: npx electron scripts/check-driving-gpu.cjs
// Add --soak for 1,000 training cycles each on default and saturated models.
// Add --target-gears for direction distributions, recorded training, and motion forecast checks.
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
bundleModule('views/ai-driving-training/driving-plan-costs');
const bundle = `const modules = {${Array.from(modules, ([id, code]) => `${JSON.stringify(id)}: function(require, module, exports) {\n${code}\n}`).join(',')}}, cache = {};
function require(id) { if (!cache[id]) { const module = cache[id] = { exports: {} }; modules[id](require, module, module.exports); } return cache[id].exports; }`;
const server = http.createServer((_req, res) => res.end('<!doctype html><title>Driving GPU checks</title>'));

async function checks(soakIterations, targetGearsOnly) {
    const { DrivingPolicy } = require('views/ai-driving-training/driving-policy');
    const { drivingPlanCosts, drivingPlanOrigin, planCostTiming } = require('views/ai-driving-training/driving-plan-costs');
    const { cloneConfig: cloneModelConfig, DEFAULT_DRIVING_CONFIG, DRIVING_ANALOG_AXES, DRIVING_CRITIC_RETURN_SCALE,
        DRIVING_GEAR_COUNT, DRIVING_FORWARD_TARGET, DRIVING_HISTORY_FRAMES, DRIVING_MIN_GEAR,
        drivingCameraInputs, drivingGearIndex: gearIndex, drivingGearFromIndex,
        drivingObservationInputs, drivingPolicyInputs } = require('views/ai-driving-training/driving-model-config');
    const { sacPolicySampleFloats } = require('views/ai-driving-training/driving-sac-shaders');
    const { drivingGruStateWidth } = require('views/ai-driving-training/driving-gru-shaders');
    const { DRIVING_QR_QUANTILES, drivingQrCriticWeightCount, drivingQrPlanCriticWeightCount, drivingQrStepUnits,
        drivingMotionControlWeightRows, drivingPlanOutputCount, drivingPlanStepOutputCount } = require('views/ai-driving-training/driving-plan-state');
    const { DRIVING_CAMERA_CONV_HEIGHT, DRIVING_CAMERA_CONV_OUTPUTS, DRIVING_CAMERA_CONV_WIDTH,
        DRIVING_CAMERA_FILTERS, DRIVING_CAMERA_KERNEL_SIZE, DRIVING_VISION_HEIGHT, DRIVING_VISION_WIDTH,
        drivingCameraConvInputs, drivingVisionInputs } = require('views/ai-driving-training/driving-vision-frame');
    const classNames = ['asphalt road', 'curb', 'grass', 'car', 'other', 'fence', 'car pack', 'sand', 'sky', 'car interior',
        'white line', 'dash line', 'forest', 'buildings', 'overhead truss structure', 'back mirror', 'destoryable', 'wrong way sign',
        'alternative road', 'directly drivable'];
    const DRIVING_VISION_CHANNELS = classNames.length + 1;
    const DRIVING_VISION_INPUTS = drivingVisionInputs(classNames.length);
    const DRIVING_CAMERA_CONV_INPUTS = drivingCameraConvInputs(classNames.length);
    const cloneConfig = (source = { ...DEFAULT_DRIVING_CONFIG, segmentationLabels: classNames }) => cloneModelConfig(source);
    const encoderWeightKeys = ['cameraConvolutionWeights', 'cameraProjectionWeights', 'cameraNormWeights', 'gruWeights', 'gruNormWeights'];
    const allWeightKeys = [...encoderWeightKeys, 'outputWeights', 'recordedMotionWeights', 'recordedCriticWeights', 'motionControlWeights'];
    const actionOutputs = DEFAULT_DRIVING_CONFIG.actions.outputs.length;
    const planStride = drivingPlanStepOutputCount(DEFAULT_DRIVING_CONFIG);
    const controlRows = (step, start = 0) => [step * planStride + start, step * planStride + actionOutputs];
    const motionRows = (step) => [step * planStride + actionOutputs, (step + 1) * planStride];
    const planMotion = { speedKmh: 144, localVelocity: [-20, 15, 40] };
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
    // Older checkpoints only stored the per-step biases, equivalent to a zero projection.
    const spreadWeights = ({ model, configuration }) => model.sac.logStdWeights ??
        model.sac.logStds.map(() => Array(configuration.network.hiddenUnits).fill(0));
    const compare = (a, b, label) => {
        assert(a.algorithm === b.algorithm, `${label}: algorithm`);
        assert(a.model.steps === b.model.steps, `${label}: steps`);
        assert(a.model.criticPretrainingSteps === b.model.criticPretrainingSteps, `${label}: recorded critic steps`);
        for (const key of allWeightKeys) {
            if (!a.model[key] && !b.model[key]) continue;
            close(a.model[key].flat(2), b.model[key].flat(2), `${label}/${key}`);
        }
        for (const key of ['logStds', 'criticWeights', 'targetCriticWeights']) close(a.model.sac[key].flat(), b.model.sac[key].flat(), `${label}/sac/${key}`);
        close(spreadWeights(a).flat(), spreadWeights(b).flat(), `${label}/sac/logStdWeights`);
        for (const key of Object.keys(a.model.sac.targetEncoder)) close(a.model.sac.targetEncoder[key].flat(2), b.model.sac.targetEncoder[key].flat(2), `${label}/sac/targetEncoder/${key}`);
        assert(!!a.model.iql === !!b.model.iql, `${label}: IQL state`);
        if (a.model.iql) for (const key of ['qWeights', 'targetQWeights', 'valueWeights']) {
            close(a.model.iql[key].flat(), b.model.iql[key].flat(), `${label}/iql/${key}`);
        }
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
        assert([checkpoint.model.sac.logStds, spreadWeights(checkpoint), checkpoint.model.sac.criticWeights,
            checkpoint.model.sac.targetCriticWeights, ...Object.values(checkpoint.model.sac.targetEncoder)]
            .flat(3).every(Number.isFinite), 'Finite SAC parameters and targets');
        if (checkpoint.model.iql) assert(Object.values(checkpoint.model.iql).flat(2).every(Number.isFinite), 'Finite IQL parameters and targets');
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
            features: features.map(value => value * (index + 1) / (DRIVING_HISTORY_FRAMES + 1)),
            vision: distinct ? { classNames, features: Float32Array.from(frameFeatures,
                (value, i) => (value + (index * 19 + i % 7) / 255) % 1) } : vision,
        })) : [];
        return { features, vision, history };
    };
    const reverseOnly = { max: DRIVING_MIN_GEAR }, bothDirections = { max: DRIVING_FORWARD_TARGET };
    const action = { pedal: 0.7, steering: -0.3, gear: DRIVING_FORWARD_TARGET };
    const credits = (decision, steps = decision.plan.map((_, step) => step)) => steps.map(step =>
        ({ step, weight: 1 / steps.length, action: decision.plan[step].action, gear: decision.plan[step].action.gear, gears: decision.plan[step].gears }));
    const planValues = decision => decision.plan.flatMap(step =>
        [...step.means, ...step.gearProbabilities, step.speedKmh, ...step.localVelocity]);
    const motionTargets = config => config.actions.planTimesSeconds.map((_, step) => ({ step, ...planMotion }));
    const trainMotion = (policy, input, targets = motionTargets(policy.configuration)) =>
        policy.learnAsync({ input, plan: [] }, 0, input, 0.1, [], true, bothDirections, input, 1, targets);
    const recordedPlan = (config, actionTaken = action) => motionTargets(config).map((target, i, steps) => ({
        ...target, action: actionTaken, measuredGear: i === 1 ? 4 : i === steps.length - 1 ? 2 : 1,
    }));
    const recordedTransition = (config, input, plan = recordedPlan(config)) => ({ input, plan });
    const derivative = (parameters, index, objective) => {
        const original = parameters[index], epsilon = 1e-6;
        parameters[index] = original + epsilon;
        const plus = objective();
        parameters[index] = original - epsilon;
        const minus = objective();
        parameters[index] = original;
        return (plus - minus) / (2 * epsilon);
    };
    // Exercise steering and pedal costs in the tail while preserving ordinary small controls earlier.
    const alternateTail = (gpu, config) => {
        const h = config.network.hiddenUnits, n = config.actions.planTimesSeconds.length;
        for (let step = n - 6; step < n; step++) {
            const sign = step % 2 ? -1 : 1;
            [0.9, -0.85, 0.18, -0.18].forEach((value, axis) => {
                const bias = (step * planStride + axis) * (h + 1) + h;
                gpu.device.queue.writeBuffer(gpu.outputWeights, bias * 4, new Float32Array([sign * value]));
            });
        }
    };
    const actorCosts = (config, item, actions) => {
        // Integrate the expected reverse charge (one point per second) over the measured steps.
        const times = config.actions.planTimesSeconds;
        let highGearReverse = 0;
        const plan = item.plan.map(({ step, measuredGear }) => {
            const row = step * actionOutputs;
            if (measuredGear > 1) {
                const { elapsedMs, factor } = planCostTiming(config, times[step], times[step - 1]);
                highGearReverse += actions[row + 2] * factor * elapsedMs / 1000;
            }
            return { timeSeconds: times[step],
                action: { pedal: actions[row], steering: actions[row + 1], gear: DRIVING_FORWARD_TARGET } };
        });
        const costs = drivingPlanCosts(plan, config, drivingPlanOrigin(config, item.input.features));
        return { ...costs, highGearReverse, total: costs.total + highGearReverse };
    };
    const assertCostCoverage = costs => {
        for (const name of ['steeringChange', 'pedalChange', 'reversalHz', 'highGearReverse']) {
            assert(costs[name] > 0, 'Alternating tail exercises ' + name);
        }
    };
    // The live path must agree with the independently checked whole-plan replay heads.
    const checkPlanScore = async (gpu, item, method, expected) => {
        const pass = gpu.replay(item.input);
        try {
            const score = await gpu.planConsequence(pass, item.plan, method);
            close([score], [expected], method + ' full-plan inference');
        } finally { gpu.release(pass); }
    };
    const trainRecorded = (policy, transitions) => policy.trainRecordedImitationAsync(transitions, () => true);
    const rewardedTransition = ({ input, plan }, gamma) => {
        const stepRewards = plan.map(({ step }) => 0.1 * Math.sin(step + 1));
        const stepDiscounts = plan.map(({ step }) => step === plan.length - 1 ? 0 : gamma ?? 0.98 + 0.01 * (step % 2));
        const reward = stepRewards.reduceRight((total, r, step) => r + stepDiscounts[step] * total, 0);
        return { input, plan, reward, discount: 0, stepRewards, stepDiscounts };
    };
    // Compare complete updates across different GPU batch sizes, including a decode chunk boundary
    // within the first GPU batch and a smaller second batch with reused buffers.
    for (const normalized of [true, false]) {
        const config = normalized ? cloneConfig() : unnormalizedConfig();
        config.network.hiddenUnits = 16;
        config.network.cameraProjectionUnits = 16;
        config.recordedBatchSize = 5;
        const examples = Array.from({ length: config.recordedBatchSize }, (_, i) => {
            const input = makeInput(config, i, i % 2 === 1, true);
            const plan = recordedPlan(config, { pedal: 0.1 * i, steering: 0.6 - i * 0.2, gear: i === 1 ? -1 : 1 });
            return { input, plan: i % 3 ? plan : plan.slice(0, 7) };
        });
        const serial = await create({ ...config, recordedGpuBatchSize: 1 });
        const batched = await create({ ...config, recordedGpuBatchSize: 3 });
        // Repeat QR-SAC so the batched sampler also sees a learned, nonzero spread projection.
        for (const method of ['trainRecordedImitationAsync', 'trainRecordedQrSacAsync', 'trainRecordedQrSacAsync', 'trainRecordedIqlAsync']) {
            const batch = method === 'trainRecordedImitationAsync' ? examples : examples.map(item => rewardedTransition(item));
            const remaining = async function* () { yield batch.slice(2); };
            for (const policy of [serial, batched]) {
                await withoutReadbacks(method, () => policy[method](batch.slice(0, 2), () => true, remaining));
                const diagnostics = await policy.trainingDiagnosticsAsync();
                assert(diagnostics.finite && diagnostics.samples === examples.length, method + ' counts the entire update');
            }
            compare(await serial.checkpointAsync(), await batched.checkpointAsync(), method + ' GPU batch equivalence');
            close(planValues(await predict(serial, examples[1].input)), planValues(await predict(batched, examples[1].input)),
                method + ' GPU batch full-plan predictions');
        }
        serial.dispose();
        batched.dispose();
    }
    console.log('Recorded GPU batches match single-sample training for all three methods, with and without normalization.');
    // Check the recorded training path on the hardware adapter, including the distributional backup.
    {
        const config = cloneConfig();
        const h = 24; // Exercise different widths for plan and step networks.
        config.network.hiddenUnits = h;
        config.network.cameraProjectionUnits = 16;
        config.learning.steeringExplorationSigma = 0.08;
        const input = makeInput(config);
        const sample = rewardedTransition(recordedTransition(config, input));
        const n = sample.plan.length, M = DRIVING_QR_QUANTILES;
        const policy = await create(config);
        alternateTail(policy.gpu, config);
        let seed = 9;
        policy.gpu.random = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
        const fresh = await policy.checkpointAsync();
        const fit = (item, active = () => true) => policy.trainRecordedQrSacAsync([item], active);
        let checks = 0;
        assert(!await fit(sample, () => ++checks < 3), 'Cancel QR-SAC before commit');
        compare(fresh, await policy.checkpointAsync(), 'Canceled QR-SAC leaves the original model intact');
        await withoutReadbacks('Recorded QR-SAC', () => fit(sample));
        const saved = await policy.checkpointAsync();
        const { criticWeights, targetCriticWeights, logStds, logStdWeights } = saved.model.sac;
        assert(saved.algorithm === 'qr-sac' && saved.model.steps === 1, 'QR-SAC checkpoint');
        assert(criticWeights.length === 2 && criticWeights.every(row => row.length === drivingQrCriticWeightCount(config)), 'Twin plan and step critics');
        assert(changed(criticWeights, targetCriticWeights), 'Target critics move more slowly');
        assert(changed(logStds, fresh.model.sac.logStds), 'Policy spread learns');
        assert(logStdWeights?.length === n * DRIVING_ANALOG_AXES &&
            logStdWeights.every(row => row.length === h && row.some(w => w !== 0)), 'QR-SAC learns spread weights for every control and step');
        assertTrained(fresh, saved, 'QR-SAC encoder');
        for (const { step } of sample.plan) {
            const [start, end] = controlRows(step);
            assert(changed(fresh.model.outputWeights.slice(start, end), saved.model.outputWeights.slice(start, end)), 'Full QR-SAC actor step ' + step);
        }
        const read = name => policy.gpu.download([policy.gpu.training.get(name)]);
        // Rebuild each MLP independently from the saved weights and the sampled controls.
        let size = 0;
        const networks = Array.from({ length: n + 1 }, (_, head) => {
            const units = head ? drivingQrStepUnits(config) : h, width = h + (head || n) * actionOutputs + 1;
            const base = size, readout = base + units * width;
            size = readout + M * (units + 1);
            for (const q of [0, 1]) {
                assert(criticWeights[q].slice(base, size).some((v, i) => v !== targetCriticWeights[q][base + i]),
                    'QR-SAC trains critic ' + q + ' at head ' + head);
            }
            return { base, readout, units, width };
        });
        assert(size === criticWeights[0].length && networks[1].base === drivingQrPlanCriticWeightCount(config), 'QR-SAC network layout');
        const { entropyTemperature: alpha, shiftTemperature, policyGradientLimit } = config.learning;
        const clip = g => Math.max(-policyGradientLimit, Math.min(policyGradientLimit, g));
        const checkLoss = async item => {
            const [states, values, errors, plans, control, spread, gradients, projection] = await Promise.all(
                ['qrStates', 'qrValues', 'qrErrors', 'qrPlans', 'recordedControlOutputGradient', 'logStdGradient',
                    'qrCriticGradient', 'logStdWeightGradient'].map(read));
            assert(states.length === 2 * h && plans.length === 2 * n * 8, 'QR-SAC uses only the origin and its replay and policy plans');
            const measured = item.plan.length;
            const mean = (head, pair) => {
                const start = (head * 6 + pair) * M;
                return values.slice(start, start + M).reduce((sum, x) => sum + x, 0) / M;
            };
            const dq = Array.from({ length: n }, () => [0, 0, 0]);
            const encoder = new Float64Array(h);
            for (let head = 0; head <= measured; head++) {
                const label = head ? 'QR-SAC step ' + (head - 1) : 'QR-SAC plan';
                const { base, readout, units, width } = networks[head];
                const scale = head ? 0.5 / n : 0.5;
                const reward = head ? item.stepRewards[head - 1] : item.reward;
                // Only an interior step can use another action's entropy and target distribution.
                const backups = Array(M).fill(reward);
                if (head > 0 && head < measured) {
                    const lower = mean(head + 1, 5) < mean(head + 1, 4) ? 5 : 4;
                    const start = (6 * (head + 1) + lower) * M;
                    const logP = plans[(n + head) * 8 + 7];
                    for (let i = 0; i < M; i++) backups[i] += item.stepDiscounts[head - 1] * (values[start + i] - alpha * logP);
                }
                const expected = Array.from({ length: 2 * M }, (_, index) => {
                    const tau = (index % M + 0.5) / M;
                    let g = 0;
                    for (let i = 0; i < M; i++) {
                        const residual = backups[i] - values[head * 6 * M + index];
                        g += (residual < 0 ? 1 - tau : tau) * Math.max(-1, Math.min(1, residual));
                    }
                    return scale * g / (M * M);
                });
                const winner = mean(head, 3) < mean(head, 2) ? 1 : 0;
                const advantage = scale * (mean(head, 2 + winner) - Math.min(mean(head, 0), mean(head, 1)));
                const stride = 2 * M + 2;
                close(errors.slice(head * stride, (head + 1) * stride), [...expected, winner, advantage], label + ' Huber derivatives and actor baseline', 1e-6);
                for (let step = 0; step < (head || measured); step++) dq[step][2] += advantage;
                for (let pair = 0; pair < 6; pair++) {
                    const target = pair >= 4, q = pair % 2;
                    if (target && head <= 1) continue;
                    const weights = (target ? targetCriticWeights : criticWeights)[q];
                    const state = target ? h : 0;
                    const features = Array.from(states.slice(state, state + h));
                    for (let step = 0; step < (head || n); step++) {
                        const slot = target ? Number(step === head - 1) : Math.floor(pair / 2);
                        const start = (slot * n + step) * 8;
                        features.push(...plans.slice(start, start + actionOutputs));
                    }
                    const hidden = Array.from({ length: units }, (_, u) => {
                        const row = base + u * width;
                        return Math.tanh(features.reduce((sum, x, i) => sum + x * weights[row + i], weights[row + width - 1]));
                    });
                    const quantiles = Array.from({ length: M }, (_, j) => {
                        const row = readout + j * (units + 1);
                        return hidden.reduce((sum, x, u) => sum + x * weights[row + u], weights[row + units]);
                    });
                    const start = (6 * head + pair) * M;
                    close(values.slice(start, start + M), quantiles, label + ' distribution ' + pair);
                    if (pair < 2) {
                        const biases = quantiles.map((_, j) => gradients[q * size + readout + j * (units + 1) + units]);
                        close(biases, expected.slice(q * M, (q + 1) * M), label + ' critic readout ' + q, 1e-7);
                        const delta = hidden.map((x, u) => (1 - x * x) * quantiles.reduce((sum, _, j) =>
                            sum + expected[q * M + j] * weights[readout + j * (units + 1) + u], 0));
                        delta.forEach((g, u) => {
                            for (let i = 0; i < h; i++) encoder[i] += g * weights[base + u * width + i];
                        });
                        const col = h + ((head || measured) - 1) * actionOutputs + 1;
                        close(delta.map((_, u) => gradients[q * size + base + u * width + col]), delta.map(g => g * features[col]),
                            label + ' critic steering projection ' + q, 1e-7);
                    } else if (pair === 2 + winner) {
                        // Each control receives gradients from the plan and all prefixes containing it.
                        hidden.forEach((x, u) => {
                            const delta = scale * (1 - x * x) * quantiles.reduce((sum, _, j) =>
                                sum + weights[readout + j * (units + 1) + u], 0) / M;
                            for (let step = 0; step < (head || measured); step++) {
                                const col = base + u * width + h + actionOutputs * step;
                                for (let axis = 0; axis < 2; axis++) dq[step][axis] += delta * weights[col + axis];
                            }
                        });
                    }
                }
            }
            // Differentiate the expected reverse charge even when the sampled direction is forward.
            const actions = item.plan.flatMap(({ step }) => {
                const row = (n + step) * 8;
                return [plans[row], plans[row + 1], plans[row + 6], 1 - plans[row + 6]];
            });
            const costs = () => actorCosts(config, item, actions).total;
            if (measured === n) assertCostCoverage(actorCosts(config, item, actions));
            for (const { step } of item.plan) {
                const [a, b, reverse, , da, db, p] = plans.slice((n + step) * 8, (n + step + 1) * 8);
                const dc = [0, 1, 2].map(axis => derivative(actions, step * actionOutputs + axis, costs));
                const [ga, gb] = [a, b].map((x, i) => (dq[step][i] - dc[i]) * (1 - x * x) - 2 * alpha / n * x);
                const entropy = p * (1 - p) * Math.log(Math.max(1e-30, 1 - p) / Math.max(1e-30, p));
                const gear = clip(((reverse - p) * dq[step][2] + alpha / n * entropy - dc[2] * p * (1 - p)) / shiftTemperature);
                const [start, end] = controlRows(step);
                close(control.slice(start, end), [clip(ga), clip(gb), gear, -gear], 'QR-SAC actor step ' + step, 1e-6);
                close(spread.slice(2 * step, 2 * step + 2), [clip(ga * da + alpha / n), clip(gb * db + alpha / n)], 'QR-SAC spread step ' + step, 1e-6);
            }
            assert(control.slice(measured * planStride).every(x => x === 0) && spread.slice(2 * measured).every(x => x === 0),
                'QR-SAC masks unmeasured actor steps');
            const hidden = [...states.slice(0, h), 1];
            close(projection, Array.from(spread).flatMap(g => hidden.map(x => g * x)),
                'QR-SAC spread gradient includes hidden features and bias at every step', 1e-7);
            assert(errors.slice((measured + 1) * (2 * M + 2)).every(x => x === 0), 'QR-SAC masks unmeasured returns');
            if (measured < n) for (const q of [0, 1]) {
                assert(gradients.slice(q * size + networks[measured + 1].base, (q + 1) * size).every(x => x === 0),
                    'QR-SAC masks unmeasured critic ' + q);
            }
            // The GRU consumes its upstream buffer during training. Rerun just the critic contribution in isolation.
            const gpu = policy.gpu, commands = gpu.device.createCommandEncoder();
            const upstream = gpu.scratch(gpu.training, 'checkQrEncoderGradient', h * 4);
            commands.clearBuffer(upstream);
            gpu.dispatch(commands, 'qrEncoderGradient', [gpu.criticWeights, gpu.training.get('qrDeltas'), upstream], Math.ceil(h / 64));
            close(await gpu.download([upstream], commands), encoder, 'QR-SAC encoder gradient across all critics', 1e-6);
            return { values, control, plans, states };
        };
        const inspect = async item => {
            seed = 137;
            policy.gpu.beginRecordedQrSacSequence(saved.model.recordedPlanCalibration);
            let result;
            try {
                policy.gpu.learnRecordedQrSac(item);
                result = await checkLoss(item);
            } finally { policy.gpu.endSequence(false); }
            if (item.plan.length === n) {
                const mean = twin => result.values.slice(twin * M, (twin + 1) * M).reduce((sum, x) => sum + x, 0) / M;
                await checkPlanScore(policy.gpu, item, 'qr-sac', Math.min(mean(0), mean(1)));
            }
            return result;
        };
        // Hold actor noise and rewards fixed. Only the plan and final prefix see a changed final action.
        const left = await inspect(sample);
        // Repeat the QR-SAC draws in live exploration. Both control axes must agree over the entire plan.
        seed = 137;
        policy.random = policy.gpu.random;
        const live = await policy.decideAsync(input, 'random');
        policy.releaseDecision(live);
        const scales = [config.learning.pedalExplorationSigma, config.learning.steeringExplorationSigma];
        const expectedSpread = logStdWeights.map((row, i) =>
            Math.exp(row.reduce((sum, w, j) => Math.fround(sum + w * left.states[j]), logStds[i])) * scales[i % DRIVING_ANALOG_AXES] / 0.05);
        close(live.plan.flatMap(step => step.variances.map(Math.sqrt)), expectedSpread, 'Live spread follows the learned QR-SAC projection', 1e-7);
        live.plan.forEach(({ means, latent, action }, step) => {
            const row = (n + step) * 8;
            close([action.pedal, action.steering], left.plans.slice(row, row + 2), 'Live and QR-SAC controls at step ' + step, 1e-6);
            close(latent.map((x, i) => x - means[i]), left.plans.slice(row + 4, row + 6), 'Live and QR-SAC noise at step ' + step, 1e-6);
        });
        const right = await inspect({ ...sample, plan: sample.plan.map(item => item.step === n - 1
            ? { ...item, action: { ...item.action, steering: 0.8 } } : item) });
        for (let head = 0; head <= n; head++) {
            const start = head * 6 * M;
            const different = left.values.slice(start, start + 2 * M).some((v, i) => Math.abs(v - right.values[start + i]) > 1e-5);
            assert(different === (head === 0 || head === n), 'QR-SAC causal replay inputs at head ' + head);
        }
        const analog = ({ control }) => sample.plan.flatMap(({ step }) =>
            Array.from(control.slice(step * planStride, step * planStride + DRIVING_ANALOG_AXES)));
        close(analog(left), analog(right), 'Recorded steering is never an analog actor target');
        // Check every interior backup even when the cumulative discount underflows.
        for (const gamma of [1, 0.1, 1e-8]) await inspect(rewardedTransition(sample, gamma));
        for (const steps of [3, 1]) await inspect(rewardedTransition({ input, plan: sample.plan.slice(0, steps) }));
        await inspect(sample);
        await fit(sample);
        const terminal = await policy.checkpointAsync();
        assert(changed(terminal.model.sac.criticWeights, criticWeights), 'Terminal rewards train the critics');
        const checkTargets = (before, after, label) => {
            before.model.sac.targetCriticWeights.forEach((row, q) => {
                const targets = after.model.sac.targetCriticWeights[q], online = after.model.sac.criticWeights[q];
                assert(targets.length === size && online.length === size, label + ' complete QR-SAC row ' + q);
                close(targets.slice(0, row.length), row.map((v, i) => v + config.learning.targetTau * (online[i] - v)),
                    label + ' target twin ' + q, 1e-6);
            });
        };
        checkTargets(saved, terminal, 'QR-SAC');
        // A plan-only checkpoint must retain both twins until the first successful update.
        const legacy = JSON.parse(JSON.stringify(saved));
        delete legacy.model.sac.logStdWeights;
        for (const key of ['criticWeights', 'targetCriticWeights']) {
            legacy.model.sac[key] = legacy.model.sac[key].map(row => row.slice(0, networks[1].base));
        }
        const upgrade = await create(config, legacy);
        checks = 0;
        assert(!await upgrade.trainRecordedQrSacAsync([sample], () => ++checks < 3), 'Cancel QR-SAC upgrade');
        compare(legacy, await upgrade.checkpointAsync(), 'Canceled upgrade preserves plan-only critics');
        await withoutReadbacks('Upgrade plan-only critics', () => upgrade.trainRecordedQrSacAsync([sample], () => true));
        const upgraded = await upgrade.checkpointAsync();
        checkTargets(legacy, upgraded, 'Upgrade QR-SAC');
        legacy.model.sac.criticWeights.forEach((row, q) => close(row, upgraded.model.sac.criticWeights[q].slice(0, row.length),
            'Upgrade preserves online plan critic ' + q, 1.1 * config.learning.criticRate));
        upgrade.dispose();
        const restored = await create(config, JSON.parse(JSON.stringify(terminal)));
        const fixed = await predict(restored, input);
        close(planValues(await predict(policy, input)), planValues(fixed), 'QR-SAC checkpoint reload');
        const sampled = await restored.decideAsync(input, 'random');
        restored.releaseDecision(sampled);
        close(planValues(sampled), planValues(fixed), 'Exploration preserves recorded forecasts and actor means');
        assert(sampled.forecastLeadMs === fixed.forecastLeadMs && sampled.explorationGearAt,
            'Exploration uses the recorded forecast timing and sampled directions');
        assert(sampled.plan.every(({ action }, i) => Number.isFinite(action.pedal) && Number.isFinite(action.steering)
            && (action.pedal !== fixed.plan[i].action.pedal || action.steering !== fixed.plan[i].action.steering)),
            'Exploration varies controls throughout the plan');
        compare(terminal, await restored.checkpointAsync(), 'Exploration keeps QR-SAC weights fixed');
        await restored.trainRecordedQrSacAsync([sample], () => true);
        const continued = await restored.checkpointAsync();
        assert(continued.algorithm === 'qr-sac' && continued.model.steps === 3, 'Resume QR-SAC');
        finite(continued);
        const noDemoSeed = JSON.parse(JSON.stringify(terminal));
        noDemoSeed.configuration.learning.demonstrationRate = 0;
        const noDemos = await create(config, noDemoSeed);
        await noDemos.trainRecordedQrSacAsync([sample], () => true);
        compare(continued, await noDemos.checkpointAsync(), 'QR-SAC is independent of the imitation learning rate');
        noDemos.dispose();

        await trainRecorded(restored, [recordedTransition(config, input)]);
        const imitation = await restored.checkpointAsync();
        assert(imitation.algorithm === 'direct-imitation' && imitation.model.steps === 4, 'Switch from QR-SAC to imitation');
        assert(JSON.stringify(imitation.model.sac) === JSON.stringify(continued.model.sac),
            'Imitation preserves QR critics, target weights and policy spread');
        for (const { step } of sample.plan) {
            const [start, end] = controlRows(step);
            assert(changed(continued.model.outputWeights.slice(start, end), imitation.model.outputWeights.slice(start, end)),
                'Full imitation update after QR-SAC at step ' + step);
        }
        const resumed = await create(config, JSON.parse(JSON.stringify(imitation)));
        compare(imitation, await resumed.checkpointAsync(), 'Reload imitation with retained quantile critics');
        await resumed.trainRecordedQrSacAsync([sample], () => true);
        const switchedBack = await resumed.checkpointAsync();
        assert(switchedBack.algorithm === 'qr-sac' && switchedBack.model.steps === 5
            && changed(switchedBack.model.sac.criticWeights, imitation.model.sac.criticWeights), 'Resume QR-SAC after imitation');
        resumed.dispose();
        policy.dispose();
        restored.dispose();
        console.log('Recorded QR-SAC passed for all plan and step critics, quantiles, actor gradients, masked prefixes, upgrades and resume.');
    }
    // Exercise both horizon limits and the largest saved network with both training methods.
    for (const steps of [1, 64]) {
        const config = cloneConfig();
        config.actions.planTimesSeconds = Array.from({ length: steps }, (_, i) => i / 10);
        config.network.hiddenUnits = steps === 1 ? 3 : 256;
        config.observation.categoryBits = 32;
        config.recordedGpuBatchSize = 4;
        const policy = await create(config);
        let seed = 117;
        policy.gpu.random = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
        const input = makeInput(config);
        const sample = rewardedTransition(recordedTransition(config, input));
        if (steps === 64) await policy.trainRecordedIqlAsync([sample], () => true);
        const batch = Array.from({ length: 4 }, (_, i) => i === 0 ? sample
            : rewardedTransition({ input, plan: sample.plan.slice(0, i) }));
        await withoutReadbacks('QR-SAC horizon limits', () => policy.trainRecordedQrSacAsync(batch, () => true));
        const stats = await policy.trainingDiagnosticsAsync();
        assert(stats.finite && stats.samples === batch.length, 'Finite QR-SAC update at ' + steps + ' steps');
        const decision = await predict(policy, input);
        assert(decision.plan.length === steps && planValues(decision).every(Number.isFinite), 'Full QR-SAC prediction at ' + steps + ' steps');
        const saved = await policy.checkpointAsync();
        const bytes = JSON.stringify(saved).length; // All labels and metadata in this fixture are ASCII.
        assert(bytes <= 128 * 1024 * 1024, 'QR-SAC checkpoint fits the desktop file limit');
        console.log('QR-SAC ' + steps + '-step checkpoint ' + (bytes / 1024 / 1024).toFixed(1) + ' MiB');
        policy.dispose();
    }
    {
        const config = cloneConfig();
        const h = 16;
        config.network.hiddenUnits = config.network.cameraProjectionUnits = h;
        config.learning.policyGradientLimit = 0.03;
        const input = makeInput(config);
        const sample = rewardedTransition(recordedTransition(config, input));
        const n = sample.plan.length, heads = n + 1;
        const policy = await create(config);
        alternateTail(policy.gpu, config);
        let seed = 137, checks = 0;
        policy.gpu.random = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
        const fresh = await policy.checkpointAsync();
        assert(!await policy.trainRecordedIqlAsync([sample], () => ++checks < 3), 'Cancel IQL before commit');
        compare(fresh, await policy.checkpointAsync(), 'Canceled IQL leaves no critic state');
        await withoutReadbacks('Recorded IQL', () => policy.trainRecordedIqlAsync([sample], () => true));
        const saved = await policy.checkpointAsync();
        assert(saved.algorithm === 'iql' && saved.model.steps === 1, 'IQL checkpoint');
        assert(JSON.stringify(saved.model.sac) === JSON.stringify(fresh.model.sac), 'IQL preserves SAC critics and exploration');
        assertTrained(fresh, saved, 'IQL encoder');
        for (const { step } of sample.plan) {
            const [start, end] = controlRows(step);
            assert(changed(fresh.model.outputWeights.slice(start, end), saved.model.outputWeights.slice(start, end)), 'IQL controls at step ' + step);
        }
        assert(saved.model.recordedMotionWeights.every(row => row[h] !== 0), 'IQL learns all recorded motion targets');
        const resumed = await create(config, JSON.parse(JSON.stringify(saved)));
        compare(saved, await resumed.checkpointAsync(), 'IQL checkpoint reload');
        close(planValues(await predict(policy, input)), planValues(await predict(resumed, input)), 'IQL full-plan reload');
        policy.dispose();

        // Independently evaluate every Q and V readout against the pre-update parameters.
        const { qWeights, valueWeights, targetQWeights } = saved.model.iql;
        const networks = [...qWeights, ...valueWeights, ...targetQWeights];
        const gpu = resumed.gpu;
        gpu.random = () => { throw new Error('IQL must not sample random plans after initialization'); };
        const checkLoss = async item => {
            const read = name => gpu.download([gpu.training.get(name)]);
            const [states, values, errors, control, logits, gradients, plan] = await Promise.all([read('iqlStates'), read('iqlValues'),
                read('iqlErrors'), read('recordedControlOutputGradient'), gpu.download([gpu.recordedCurrent.get('outputs')]),
                read('iqlCriticGradient'), read('iqlPolicyPlan')]);
            const measured = item.plan.flatMap(({ action: a }) => [a.pedal, a.steering, Number(a.gear < 0), Number(a.gear > 0)]);
            assert(states.length === h && values.length === 7 * heads, 'IQL evaluates only the origin and its prefixes');
            const evaluate = (channel, head, actions = measured) => {
                const count = channel === 2 ? Math.max(0, head - 1) : head || item.plan.length;
                const weights = networks[channel], width = h + actionOutputs * n + 1;
                const row = h * width + head * (h + 1);
                let result = weights[row + h];
                for (let unit = 0; unit < h; unit++) {
                    const base = unit * width;
                    let sum = weights[base + width - 1];
                    for (let j = 0; j < h; j++) sum += states[j] * weights[base + j];
                    for (let j = 0; j < count * actionOutputs; j++) sum += actions[j] * weights[base + h + j];
                    result += weights[row + unit] * Math.tanh(sum);
                }
                return result;
            };
            const outputs = Array.from(logits);
            const { shiftTemperature, policyGradientLimit } = config.learning;
            const policyPlan = () => item.plan.flatMap(({ step }) => {
                const row = step * planStride;
                const reverse = 1 / (1 + Math.exp((outputs[row + 3] - outputs[row + 2]) / shiftTemperature));
                return [Math.tanh(outputs[row]), Math.tanh(outputs[row + 1]), reverse, 1 - reverse];
            });
            const predicted = policyPlan();
            if (item.plan.length === n) assertCostCoverage(actorCosts(config, item, predicted));
            close(plan.slice(0, predicted.length), predicted, 'IQL actor plan');
            assert(plan.slice(predicted.length).every(x => x === 0), 'IQL masks the unmeasured plan tail');
            const backups = [];
            for (let j = 0; j <= item.plan.length; j++) {
                const label = j ? 'IQL step ' + (j - 1) : 'IQL whole plan';
                close(networks.map((_, channel) => values[channel * heads + j]), networks.map((_, channel) => evaluate(channel, j)), label);
                let backup = j ? item.stepRewards[j - 1] : item.reward;
                if (j > 0 && j < item.plan.length) backup += item.stepDiscounts[j - 1] * values[2 * heads + j + 1];
                backups.push(backup);
                const scale = j ? 0.5 / n : 0.5;
                const advantage = Math.min(values[3 * heads + j], values[4 * heads + j]) - values[2 * heads + j];
                close([errors[j], errors[heads + j], errors[2 * heads + j]], [(backup - values[j]) * scale,
                    (backup - values[heads + j]) * scale, advantage * (advantage > 0 ? 0.7 : 0.3) * scale], label + ' Q and expectile gradients');
                const q = [evaluate(0, j, predicted), evaluate(1, j, predicted)];
                close([values[5 * heads + j], values[6 * heads + j]], q, label + ' policy Q');
                close([errors[3 * heads + j], errors[4 * heads + j]], q[0] <= q[1] ? [scale, 0] : [0, scale], label + ' lower policy Q');
            }
            // Perturb each policy logit and rescore every affected prefix and the whole plan.
            const actorObjective = () => {
                const actions = policyPlan();
                const lower = head => Math.min(evaluate(0, head, actions), evaluate(1, head, actions));
                return 0.5 * lower(0) + 0.5 / n * item.plan.reduce((sum, { step }) => sum + lower(step + 1), 0)
                    - actorCosts(config, item, actions).total;
            };
            for (const { step } of item.plan) {
                const [start, end] = controlRows(step);
                const expected = Array.from({ length: actionOutputs }, (_, axis) => {
                    const gradient = derivative(outputs, start + axis, actorObjective);
                    return Math.max(-policyGradientLimit, Math.min(policyGradientLimit, gradient));
                });
                close(control.slice(start, end), expected, 'IQL actor gradients at step ' + step, 1e-5);
            }
            assert(control.slice(item.plan.length * planStride).every(x => x === 0), 'IQL masks unmeasured actor steps');
            for (let channel = 0; channel < 5; channel++) {
                assert(errors.slice(channel * heads + item.plan.length + 1, (channel + 1) * heads).every(x => x === 0), 'IQL masks missing returns');
            }
            // Differentiate both Q losses and the expectile loss with detached targets.
            for (let channel = 0; channel < 3; channel++) {
                const weights = networks[channel];
                const objective = () => backups.reduce((sum, backup, j) => {
                    const target = channel === 2 ? Math.min(values[3 * heads + j], values[4 * heads + j]) : backup;
                    const residual = target - evaluate(channel, j);
                    const weight = channel === 2 ? (residual > 0 ? 0.7 : 0.3) : 1;
                    return sum - (j ? 0.5 / n : 0.5) * 0.5 * weight * residual ** 2;
                }, 0);
                const last = item.plan.length, width = h + actionOutputs * n + 1;
                const indices = [0, h, h + (last - 1) * actionOutputs + 1, h * width, h * width + last * (h + 1)];
                const derivatives = indices.map(index => derivative(weights, index, objective));
                close(indices.map(i => gradients[channel * weights.length + i]), derivatives, 'IQL network ' + channel + ' gradients', 1e-5);
            }
            return { control, replayQ: values.slice(0, 2 * heads) };
        };
        const checkItem = async item => {
            gpu.beginRecordedIqlSequence(saved.model.recordedPlanCalibration);
            let result;
            try {
                gpu.learnRecordedIql(item);
                result = await checkLoss(item);
            } finally { gpu.endSequence(false); }
            if (item.plan.length === n) {
                await checkPlanScore(gpu, item, 'iql', Math.min(result.replayQ[0], result.replayQ[heads]));
            }
            return result;
        };
        // Hold the state and weights fixed while changing every recorded control.
        const baseline = await checkItem(sample);
        const altered = await checkItem({ ...sample, plan: recordedPlan(config, { pedal: -0.8, steering: 0.9, gear: DRIVING_MIN_GEAR }) });
        assert(baseline.replayQ.some((q, i) => Math.abs(q - altered.replayQ[i]) > 1e-5), 'IQL critics evaluate the recorded controls');
        close(baseline.control, altered.control, 'IQL actor gradients are independent of recorded controls', 1e-7);
        for (const gamma of [1, 0.1]) await checkItem(rewardedTransition(sample, gamma));
        // Reuse buffers from a full plan to catch stale terminal or unmeasured gradients.
        for (const steps of [5, 1]) await checkItem(rewardedTransition({ input, plan: sample.plan.slice(0, steps) }));
        compare(saved, await resumed.checkpointAsync(), 'Inspecting IQL gradients leaves the checkpoint unchanged');
        await resumed.trainRecordedIqlAsync([sample], () => true);
        const updated = await resumed.checkpointAsync();
        for (const key of Object.keys(saved.model.iql)) assert(changed(saved.model.iql[key], updated.model.iql[key]), 'Resume IQL ' + key);
        updated.model.iql.targetQWeights.forEach((row, q) => close(row, targetQWeights[q].map((old, i) =>
            old + config.learning.targetTau * (updated.model.iql.qWeights[q][i] - old)), 'IQL target update ' + q, 1e-6));
        const noDemoSeed = JSON.parse(JSON.stringify(saved));
        noDemoSeed.configuration.learning.demonstrationRate = 0;
        const noDemos = await create(config, noDemoSeed);
        await noDemos.trainRecordedIqlAsync([sample], () => true);
        compare(updated, await noDemos.checkpointAsync(), 'IQL is independent of the imitation learning rate');
        noDemos.dispose();
        await trainRecorded(resumed, [sample]);
        const imitation = await resumed.checkpointAsync();
        assert(imitation.algorithm === 'direct-imitation' && JSON.stringify(imitation.model.iql) === JSON.stringify(updated.model.iql),
            'Imitation preserves IQL critics and values');
        // With flat critics, only the analytic costs should move the controls.
        const freshOptimizer = await create(config, JSON.parse(JSON.stringify(imitation)));
        freshOptimizer.gpu.device.queue.writeBuffer(freshOptimizer.gpu.iql.online, 0, new Float32Array(2 * qWeights[0].length));
        gpu.device.queue.writeBuffer(gpu.iql.online, 0, new Float32Array(2 * qWeights[0].length));
        await resumed.trainRecordedIqlAsync([sample], () => true);
        await freshOptimizer.trainRecordedIqlAsync([sample], () => true);
        const flat = await resumed.checkpointAsync();
        compare(flat, await freshOptimizer.checkpointAsync(), 'No imitation momentum reaches the IQL actor');
        freshOptimizer.dispose();
        assert(flat.model.iql.qWeights.flat().some(x => x !== 0), 'Flat IQL critics learn from recorded returns');
        // The final reversal charges the preceding movement, independent of the size of the last jump.
        const peak = (n - 2) * planStride + 1;
        assert(Math.abs(flat.model.outputWeights[peak][h]) < Math.abs(imitation.model.outputWeights[peak][h]),
            'Calculated costs reduce the last steering peak even with flat critics');
        const finalSteering = (n - 1) * planStride + 1;
        assert(flat.model.outputWeights[finalSteering][h] === imitation.model.outputWeights[finalSteering][h],
            'The final steering jump alone adds no gradient');
        for (const { step, measuredGear } of sample.plan) {
            const [start, end] = controlRows(step, DRIVING_ANALOG_AXES);
            if (measuredGear > 1) {
                assert(flat.model.outputWeights[start][h] < imitation.model.outputWeights[start][h]
                    && flat.model.outputWeights[start + 1][h] > imitation.model.outputWeights[start + 1][h],
                    'Reverse cost favors forward with flat critics at step ' + step);
            } else {
                assert(!changed(imitation.model.outputWeights.slice(start, end), flat.model.outputWeights.slice(start, end)),
                    'First gear leaves direction logits unchanged with flat critics at step ' + step);
            }
        }
        resumed.dispose();
        console.log('Recorded IQL passed for plan and step backups, expectiles, masked prefixes and critic-driven actor gradients.');
    }
    const motionObjective = async (policy, input, targets) => {
        const { outputs, pass } = await policy.gpu.forward(input);
        policy.gpu.release(pass);
        let squaredError = 0;
        for (const { step, ...motion } of targets) {
            const [start] = motionRows(step);
            normalizedMotion(motion, policy.configuration).forEach((target, axis) => {
                squaredError += (outputs[start + axis] - target) ** 2;
            });
        }
        return -0.5 * squaredError;
    };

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
            activationGpu.dispatch(commands, 'gateGradient', [states, upstream, deltas, activationGpu.times[0], activationGpu.times[1]], 1);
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
            config.learning.discount = 0;
        }
        const gpu = await create(config), input = makeInput(config), next = makeInput(config, 1);
        const initial = await gpu.checkpointAsync();
        gpu.gpu.device.pushErrorScope('validation');
        for (const retired of ['decide', 'learn', 'gru', 'cameraEncoder']) {
            assert(!(retired in gpu), `Retired CPU implementation must be absent: ${retired}`);
        }
        for (const sample of [makeInput(config, 3, false), input]) {
            const a = await predict(gpu, sample, bothDirections), b = await predict(gpu, sample, bothDirections);
            close([a.value, ...planValues(a)], [b.value, ...planValues(b)], 'Deterministic full-plan prediction');
            assert(a.plan.every(({ action, gearProbabilities }) => gearProbabilities.length === 2 && gearProbabilities.every(p => p > 0)
                && (action.gear === -1 || action.gear === 1)), 'Reverse and forward are the only direction targets');
            const reverse = await predict(gpu, sample, reverseOnly);
            reverse.plan.forEach(({ gearProbabilities }, step) =>
                close(gearProbabilities, [1, 0], `A reverse-only mask excludes forward at slot ${step}`));
        }
        await withoutReadbacks('Full-plan motion forecasts', async () => {
            await trainMotion(gpu, input);
            await trainMotion(gpu, input);
        });
        const motion = await gpu.checkpointAsync();
        assertTrained(initial, motion, 'Full-plan motion forecasts');
        for (const { step } of motionTargets(config)) {
            close(initial.model.outputWeights.slice(...controlRows(step)).flat(),
                motion.model.outputWeights.slice(...controlRows(step)).flat(), `Motion forecasts preserve controls at slot ${step}`);
            assert(changed(initial.model.outputWeights.slice(...motionRows(step)), motion.model.outputWeights.slice(...motionRows(step))),
                `Motion forecasts train slot ${step}`);
        }
        await withoutReadbacks('Distinct historical images', () => trainMotion(gpu, makeInput(config, 5, true, true)));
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
            const beforeSpread = spreadWeights(before), afterSpread = spreadWeights(after);
            for (let step = 0; step < decision.plan.length; step++) {
                const from = before.model.outputWeights.slice(...controlRows(step));
                const to = after.model.outputWeights.slice(...controlRows(step));
                if (executed.includes(step)) assert(changed(from, to), `Executed plan slot ${step} receives reward`);
                else close(from.flat(), to.flat(), `Unexecuted slot ${step} receives no reward`);
                const start = step * DRIVING_ANALOG_AXES, end = start + DRIVING_ANALOG_AXES;
                assert(changed(beforeSpread.slice(start, end), afterSpread.slice(start, end)) === executed.includes(step),
                    `SAC trains spread only at credited step ${step}`);
            }
            if (available.max === reverseOnly.max) close(before.model.outputWeights.slice(DRIVING_ANALOG_AXES, actionOutputs).flat(), after.model.outputWeights.slice(DRIVING_ANALOG_AXES, actionOutputs).flat(), 'A single available gear receives no categorical gradient');
        }
        for (const [pedal, steering, gear] of [[-1, -1, DRIVING_MIN_GEAR], [1, 1, DRIVING_FORWARD_TARGET]]) {
            await withoutReadbacks('Boundary recorded controls', () =>
                trainRecorded(gpu, [recordedTransition(config, input, recordedPlan(config, { pedal, steering, gear }))]));
            finite(await gpu.checkpointAsync());
        }
        const finalSlot = config.actions.planTimesSeconds.length - 1;
        const lateMotion = [{ step: finalSlot, ...planMotion }];
        const beforePlan = await gpu.checkpointAsync();
        await withoutReadbacks('Delayed motion targets', () => trainMotion(gpu, input, lateMotion));
        const afterPlan = await gpu.checkpointAsync();
        assertTrained(beforePlan, afterPlan, 'delayed target');
        assert(afterPlan.model.steps === beforePlan.model.steps + 1, 'Delayed motion counts one measured transition');
        close(beforePlan.model.outputWeights.slice(0, finalSlot * planStride).flat(), afterPlan.model.outputWeights.slice(0, finalSlot * planStride).flat(), 'Earlier slots receive no delayed gradient');
        assert(afterPlan.model.outputWeights.slice(...motionRows(finalSlot)).every((row, axis) =>
            changed(row, beforePlan.model.outputWeights[motionRows(finalSlot)[0] + axis])), 'All four delayed motion heads learn');
        close(beforePlan.model.sac.criticWeights.flat(), afterPlan.model.sac.criticWeights.flat(), 'Measured motion leaves both critics fixed');
        const unchanged = await gpu.checkpointAsync(), bufferCount = gpu.gpu.buffers.size;
        await withoutReadbacks('Empty targets', () => trainMotion(gpu, input, []));
        const fullPlan = recordedPlan(config), planStep = fullPlan[finalSlot];
        const replaceFinal = step => [...fullPlan.slice(0, -1), step];
        for (const invalid of [[], fullPlan.slice(1), replaceFinal({ ...planStep, step: -1 }), replaceFinal(fullPlan[0]),
            replaceFinal({ ...planStep, speedKmh: NaN }), replaceFinal({ ...planStep, action: { ...action, pedal: NaN } }),
            ...[0, DRIVING_MIN_GEAR - 1, DRIVING_FORWARD_TARGET + 1].map(gear => replaceFinal({ ...planStep, action: { ...action, gear } }))]) {
            let rejected = false;
            try { await trainRecorded(gpu, [recordedTransition(config, input, invalid)]); } catch { rejected = true; }
            assert(rejected, 'Invalid targets must be rejected');
        }
        compare(unchanged, await gpu.checkpointAsync(), 'Invalid targets preserve weights');
        assert(gpu.gpu.buffers.size === bufferCount, 'Invalid targets must not leak buffers');
        let pendingCheckpoint;
        await gpu.trainBatchAsync(async () => {
            const beforeReadbacks = readbacks;
            await trainMotion(gpu, input);
            pendingCheckpoint = gpu.checkpointAsync();
            await trainRecorded(gpu, [recordedTransition(config, input)]);
            await trainMotion(gpu, next, lateMotion);
            assert(readbacks === beforeReadbacks, 'Checkpoint waits until the batch is complete');
        });
        const checkpoint = await gpu.checkpointAsync();
        compare(checkpoint, await pendingCheckpoint, 'Whole-batch checkpoint');
        const restored = await create(config, checkpoint);
        close(planValues(await predict(gpu, input)), planValues(await predict(restored, input)), 'Full-plan checkpoint reload');
        restored.dispose();
        const timing = [];
        if (layout === 'default') {
            const samples = Array.from({ length: 7 }, (_, i) => makeInput(config, i, true, true));
            let warmedAllocations, warmedBuffers;
            for (let iteration = 0; iteration < 2; iteration++) {
                const start = performance.now(), beforeReadbacks = readbacks;
                await withoutReadbacks('Full training tick', () => gpu.trainBatchAsync(async () => {
                    await trainRecorded(gpu, [recordedTransition(config, samples[0])]);
                    for (const sample of samples.slice(1)) await trainMotion(gpu, sample);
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
        for (const operation of [() => gpu.decideAsync(input, false), () => trainMotion(gpu, input)]) {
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
    // isolate the return scale, minimum, elapsed discount, terminal mask and Polyak step.
    const sacConfig = cloneConfig(config);
    sacConfig.learning.entropyTemperature = 1e-12;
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
    for (const [reward, terminal] of [[-600, true], [-900, true], [25, false]]) {
        const policy = await create(sacConfig, sacSeed), before = await policy.checkpointAsync();
        await withoutReadbacks('SAC Bellman target', () => directSac(policy, terminal ? undefined : sacNext, terminal, [sacCredit], reward));
        const after = await policy.checkpointAsync();
        const discount = sacConfig.learning.discount ** (0.4 / sacConfig.learning.discountIntervalSeconds);
        const target = reward * DRIVING_CRITIC_RETURN_SCALE + (terminal ? 0 : discount * 2);
        for (let q = 0; q < 2; q++) {
            const weights = after.model.sac.criticWeights[q], expected = sacConfig.learning.criticRate * target;
            close(weights.slice(-1), [expected], `SAC twin critic ${q} Bellman oracle (reward=${reward}, terminal=${terminal})`, 0.0000002);
            close(after.model.sac.targetCriticWeights[q], before.model.sac.targetCriticWeights[q].map((old, i) =>
                old * (1 - sacConfig.learning.targetTau) + weights[i] * sacConfig.learning.targetTau), 'Polyak critic targets', 0.000001);
        }
        close(before.model.outputWeights.flat(), after.model.outputWeights.flat(), 'Reward does not directly weight old actor actions', 1e-10);
        close(before.model.sac.logStds, after.model.sac.logStds, 'Zero Q and entropy leave actor deviation unchanged', 1e-10);
        finite(after); policy.dispose();
    }

    // Different behavior actions change Q regression, while fresh-policy actor
    // gradients are identical for the same current state, weights and noise.
    const actionSeed = JSON.parse(JSON.stringify(sacSeed));
    actionSeed.model.outputWeights[0][sacConfig.network.hiddenUnits] = 0.5;
    actionSeed.model.sac.criticWeights.forEach(row => {
        row[sacConfig.network.hiddenUnits] = 0.4;
        row[sacConfig.network.hiddenUnits * (sacConfig.network.hiddenUnits + actionOutputs + 1)] = 0.7 * DRIVING_CRITIC_RETURN_SCALE;
    });
    const lowAction = await create(sacConfig, actionSeed), highAction = await create(sacConfig, actionSeed);
    await directSac(lowAction, sacNext, true, [{ ...sacCredit, action: { ...sacAction, pedal: 0.1 } }]);
    await directSac(highAction, sacNext, true, [{ ...sacCredit, action: { ...sacAction, pedal: 0.9 } }]);
    const lowAfter = await lowAction.checkpointAsync(), highAfter = await highAction.checkpointAsync();
    close(lowAfter.model.outputWeights.flat(), highAfter.model.outputWeights.flat(), 'Actor uses current samples independent of replay action', 1e-9);
    close(lowAfter.model.sac.logStds, highAfter.model.sac.logStds, 'SAC deviation gradient uses current samples', 1e-9);
    assert(changed(actionSeed.model.outputWeights, lowAfter.model.outputWeights), 'Current actor sample exercises Q policy improvement');
    assert(changed(lowAfter.model.sac.criticWeights, highAfter.model.sac.criticWeights), 'Critics consume actual replay controls');

    const recordedConfig = unnormalizedConfig();
    recordedConfig.network.hiddenUnits = 2;
    recordedConfig.network.cameraProjectionUnits = 8;
    recordedConfig.learning.demonstrationRate = 0.05;
    recordedConfig.learning.explorationMode = 'random';
    recordedConfig.learning.randomExplorationEnabled = false;
    const recordedSeed = new DrivingPolicy({ game: 'acc', car: 'GT3', map: 'monza' }, drivingObservationInputs(recordedConfig),
        () => 0.6, recordedConfig).checkpoint();
    const recordedInput = makeInput(recordedConfig), hidden = recordedConfig.network.hiddenUnits;
    const statesPerStep = planStride - actionOutputs;
    recordedSeed.model.outputWeights[motionRows(0)[0]][hidden] = 0.25;
    const brakeUntil = 27, lastStep = recordedConfig.actions.planTimesSeconds.length - 1;
    const maneuver = (hold, exitSteering) => recordedPlan(recordedConfig).map(target => ({ ...target,
        action: { gear: 1, pedal: target.step < brakeUntil || hold && target.step < 40 ? -0.7 : 0.45,
            steering: target.step < brakeUntil ? -0.3 : exitSteering },
    }));
    const preferred = maneuver(true, -0.15);
    const sample = recordedTransition(recordedConfig, recordedInput, preferred);
    const first = await create(recordedConfig, recordedSeed);
    first.gpu.device.pushErrorScope('validation');
    const fresh = await first.checkpointAsync();
    let checks = 0;
    await withoutReadbacks('Interrupted first imitation', async () => {
        assert(!await first.trainRecordedImitationAsync([sample], () => ++checks < 3), 'Canceled imitation discards the batch');
    });
    compare(fresh, await first.checkpointAsync(), 'Canceled first batch has no recorded plan head');
    await withoutReadbacks('Full-horizon imitation', () => first.trainBatchAsync(async () => {
        assert(await trainRecorded(first, [sample]), 'Full measured maneuver imitates controls and motion');
    }));
    const learned = await first.checkpointAsync();
    assert(learned.algorithm === 'direct-imitation' && learned.model.steps === 1, 'Imitation checkpoints count each measured maneuver');
    assert(learned.model.recordedMotionWeights.length === drivingMotionControlWeightRows(recordedConfig),
        'Learned checkpoint carries a separate recorded motion head across the full plan');
    assert(changed(learned.model.gruWeights, fresh.model.gruWeights), 'Direct imitation trains the observation encoder');
    assert(JSON.stringify(learned.model.sac) === JSON.stringify(fresh.model.sac), 'Recorded demonstration preserves SAC critics, target encoder and spread');
    for (let step = 0; step <= lastStep; step++) {
        const motion = learned.model.recordedMotionWeights.slice(step * statesPerStep, (step + 1) * statesPerStep);
        assert(motion.every(row => row[hidden] !== 0), `Demonstration trains all observed motion targets at step ${step}`);
        const [start, end] = controlRows(step);
        for (let row = start; row < end; row++) {
            assert(learned.model.outputWeights[row][hidden] !== fresh.model.outputWeights[row][hidden],
                `Demonstration trains shared control ${row - start} at step ${step}`);
        }
        close(learned.model.outputWeights.slice(...motionRows(step)).flat(), fresh.model.outputWeights.slice(...motionRows(step)).flat(),
            `Demonstration preserves separate live motion weights at step ${step}`, 1e-10);
    }
    assert((await first.predictRecordedPlanAsync(recordedInput)).length === 51, 'Recorded prediction returns the full plan');
    const firstValidation = await first.gpu.device.popErrorScope();
    assert(!firstValidation, firstValidation?.message);
    finite(learned); first.dispose();

    const restored = await create(recordedConfig, learned);
    const initialPlan = await restored.predictRecordedPlanAsync(recordedInput);
    const horizons = [0, 1, 2].map(band => preferred.slice(Math.floor(band * preferred.length / 3), Math.floor((band + 1) * preferred.length / 3)));
    const error = (plan, targets) => targets.reduce((sum, { step, action }) => sum
        + Math.abs(plan[step].action.pedal - action.pedal) + Math.abs(plan[step].action.steering - action.steering), 0) / targets.length;
    const short = { input: recordedInput, plan: preferred.slice(0, 5) };
    const prefixPolicy = await create(recordedConfig, learned);
    await withoutReadbacks('Five measured steps', async () => {
        assert(await trainRecorded(prefixPolicy, [short]), 'A measured prefix contributes to the learned plan');
    });
    const afterPrefix = await prefixPolicy.checkpointAsync();
    const unmeasuredStart = short.plan.length * planStride;
    const unmeasuredMotionStart = short.plan.length * statesPerStep;
    assert(changed(afterPrefix.model.outputWeights.slice(0, unmeasuredStart), learned.model.outputWeights.slice(0, unmeasuredStart)),
        'The prefix updates shared controls on measured steps');
    close(afterPrefix.model.outputWeights.slice(unmeasuredStart).flat(), learned.model.outputWeights.slice(unmeasuredStart).flat(),
        'The prefix gives no control gradient to unmeasured steps', 1e-10);
    close(afterPrefix.model.recordedMotionWeights.slice(unmeasuredMotionStart).flat(), learned.model.recordedMotionWeights.slice(unmeasuredMotionStart).flat(),
        'The prefix gives no recorded motion gradient to unmeasured steps', 1e-10);
    assert((await prefixPolicy.predictRecordedPlanAsync(recordedInput)).length === 51, 'Prefix training preserves all forecast steps');
    prefixPolicy.dispose();
    await withoutReadbacks('Direct full-plan fitting', () => restored.trainBatchAsync(async () => {
        for (let iteration = 0; iteration < 48; iteration++) {
            assert(await trainRecorded(restored, [sample]), 'A complete plan updates the direct head');
        }
    }));
    const trained = await restored.checkpointAsync();
    const trainedPlan = await restored.predictRecordedPlanAsync(recordedInput);
    const fixedPlan = (await predict(restored, recordedInput)).plan;
    horizons.forEach((targets, band) => {
        assert(error(trainedPlan, targets) < error(initialPlan, targets) * 0.5, `Imitation improves controls in horizon third ${band + 1}`);
    });
    assert(trainedPlan[35].action.pedal < 0 && trainedPlan[lastStep].action.pedal > 0,
        'The direct plan learns braking in the corner and throttle at the exit');
    assert(trainedPlan[lastStep].action.steering < 0, 'The forecast learns exit steering at the final step');
    let initialMotionError = 0, trainedMotionError = 0;
    trainedPlan.forEach((actual, step) => {
        const fixed = fixedPlan[step], target = preferred[step];
        close([actual.action.pedal, actual.action.steering, actual.action.gear, actual.speedKmh, ...actual.localVelocity],
            [fixed.action.pedal, fixed.action.steering, fixed.action.gear, fixed.speedKmh, ...fixed.localVelocity], `Fixed/replay plan step ${step}`);
        initialMotionError += Math.abs(initialPlan[step].speedKmh - target.speedKmh);
        trainedMotionError += Math.abs(actual.speedKmh - target.speedKmh);
    });
    assert(trainedMotionError < initialMotionError * 0.5, 'Learned speed forecasts improve across the horizon');
    close(learned.model.recordedPlanCalibration, trained.model.recordedPlanCalibration, 'Resumed training keeps the head calibration');
    for (const key of encoderWeightKeys) {
        if (trained.model[key]) close(trained.model[key].flat(), learned.model[key].flat(), `Loaded encoder stays frozen/${key}`);
    }
    const reloaded = await create(recordedConfig, trained);
    close(planValues(await predict(restored, recordedInput)), planValues(await predict(reloaded, recordedInput)),
        'The complete direct plan round-trips from a checkpoint');
    const controlValues = ({ action }) => [action.pedal, action.steering, action.gear];
    const livePlan = await reloaded.decideAsync(recordedInput, true);
    close(livePlan.plan.flatMap(controlValues), trainedPlan.flatMap(controlValues), 'Live SAC starts from the full imitated plan');
    const liveSteps = [0, Math.floor(lastStep / 2), lastStep];
    await withoutReadbacks('SAC with imitated controls', () => reloaded.learnAsync(livePlan, 0.25, recordedInput, 0.1, credits(livePlan, liveSteps), true));
    reloaded.releaseDecision(livePlan);
    const liveUpdated = await reloaded.checkpointAsync();
    close(liveUpdated.model.recordedMotionWeights.flat(), trained.model.recordedMotionWeights.flat(),
        'SAC preserves the separate recorded motion weights', 1e-10);
    for (const step of liveSteps) {
        const rows = controlRows(step);
        assert(changed(liveUpdated.model.outputWeights.slice(...rows), trained.model.outputWeights.slice(...rows)),
            `SAC updates shared controls at step ${step}`);
    }
    const updatedReplay = await reloaded.predictRecordedPlanAsync(recordedInput);
    const updatedLive = await reloaded.decideAsync(recordedInput, true);
    reloaded.releaseDecision(updatedLive);
    close(updatedLive.plan.flatMap(controlValues), updatedReplay.flatMap(controlValues), 'Recorded replay uses the SAC-updated controls across the plan');
    finite(trained);
    reloaded.dispose(); restored.dispose();

    const forecastSeed = JSON.parse(JSON.stringify(recordedSeed));
    const finalVelocity = lastStep * statesPerStep + 1;
    const finalControl = lastStep * actionOutputs;
    const controls = (lastStep + 1) * actionOutputs;
    forecastSeed.model.motionControlWeights = Array.from({ length: (lastStep + 1) * statesPerStep }, () => Array(controls).fill(0));
    forecastSeed.model.outputWeights.forEach(row => row.fill(0));
    forecastSeed.model.outputWeights[0][hidden] = 0.4;
    forecastSeed.model.motionControlWeights[finalVelocity][0] = 0.5;
    forecastSeed.model.motionControlWeights[0][finalControl + gearRow(1)] = 0.5;
    const forecastPolicy = await create(recordedConfig, forecastSeed);
    const expectedMotion = [0, 0.5 * Math.tanh(0.4) * recordedConfig.observation.velocityScale];
    for (const forecast of [(await predict(forecastPolicy, recordedInput)).plan, await forecastPolicy.predictRecordedPlanAsync(recordedInput)]) {
        close([forecast[0].speedKmh, forecast[lastStep].localVelocity[0]], expectedMotion, 'Legacy motion forecasts use the generated causal plan');
    }
    forecastPolicy.dispose();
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
            row[h * (h + actionOutputs + 1)] = DRIVING_CRITIC_RETURN_SCALE;
            row[row.length - 1] = (offset + q * 0.25) * DRIVING_CRITIC_RETURN_SCALE;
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
    const entropyTemperature = 0.2;
    entropySeed.configuration.learning.entropyTemperature = entropyTemperature;
    entropySeed.model.outputWeights.forEach(row => row.fill(0));
    // Replace the one speed scalar with a single car bit. Only that bit drives the first
    // GRU candidate. Its update gate is 1/2, so both cars' hidden states are known.
    entropySeed.configuration.observation.features = ['vision', 'car', 'centerline'];
    entropySeed.configuration.observation.categoryBits = 1;
    entropySeed.model.gruWeights.forEach(row => row.fill(0));
    entropySeed.model.gruWeights[2 * sacConfig.network.hiddenUnits][2 + drivingCameraInputs(sacConfig)] = 0.8;
    entropySeed.model.sac.logStdWeights = entropySeed.model.sac.logStds.map((_, i) => [(i + 1) / 2, 0]);
    const setCarBit = frame => ({ ...frame, features: [1, ...frame.features.slice(1)] });
    const otherCar = { ...setCarBit(sacInput), history: sacInput.history.map(setCarBit) };
    const entropyPolicy = await create(entropySeed.configuration, entropySeed);
    const sigmas = [sacConfig.learning.pedalExplorationSigma, sacConfig.learning.steeringExplorationSigma];
    const recurrentGain = 1 - 0.5 ** (otherCar.history.length + 1);
    const otherHidden = recurrentGain * Math.tanh(0.8);
    const otherSigmas = entropySeed.model.sac.logStdWeights.map(([w], i) => sigmas[i % DRIVING_ANALOG_AXES] * Math.exp(w * otherHidden));
    for (const [input, expected] of [[sacInput, entropySeed.model.sac.logStds.map((_, i) => sigmas[i % DRIVING_ANALOG_AXES])],
        [otherCar, otherSigmas]]) {
        const decision = await predict(entropyPolicy, input);
        close(decision.plan.flatMap(step => step.variances.map(Math.sqrt)), expected, 'Car-conditioned spread at every step', 1e-6);
    }
    const entropyReward = 25;
    await directSac(entropyPolicy, otherCar, false, [sacCredit], entropyReward);
    const entropyAfter = await entropyPolicy.checkpointAsync();
    const perturbations = sigmas.map(sigma => sigma * noise);
    const nextSigmas = otherSigmas.slice(0, DRIVING_ANALOG_AXES);
    const logProbability = nextSigmas.reduce((sum, sigma) =>
        sum - 0.5 * noise ** 2 - Math.log(sigma * Math.sqrt(2 * Math.PI) * (1 - Math.tanh(sigma * noise) ** 2)), 0);
    const samples = await entropyPolicy.gpu.download([entropyPolicy.gpu.training.get('sacSamples')]);
    close(samples.slice(0, DRIVING_ANALOG_AXES), perturbations.map(Math.tanh), 'SAC samples the current observation');
    close(samples.slice(sacPolicySampleFloats, sacPolicySampleFloats + DRIVING_ANALOG_AXES),
        nextSigmas.map(sigma => Math.tanh(sigma * noise)), 'SAC bootstraps from the next observation');
    const entropyDiscount = sacConfig.learning.discount ** (0.4 / sacConfig.learning.discountIntervalSeconds);
    const entropyTarget = entropyReward * DRIVING_CRITIC_RETURN_SCALE
        + entropyDiscount * (2 - entropyTemperature * DRIVING_CRITIC_RETURN_SCALE * logProbability);
    const entropyBias = sacConfig.learning.criticRate * entropyTarget;
    close(entropyAfter.model.sac.criticWeights.map(row => row.at(-1)), [entropyBias, entropyBias],
        'SAC Bellman entropy uses the same units as the return', 2e-7);
    const expectedLogStds = perturbations.map((perturbation, axis) => entropySeed.model.sac.logStds[axis]
        + sacConfig.learning.actorRate * entropyTemperature * (1 - 2 * Math.tanh(perturbation) * perturbation));
    close(entropyAfter.model.sac.logStds.slice(0, DRIVING_ANALOG_AXES), expectedLogStds,
        'SAC actor keeps the configured entropy strength', 3e-7);
    const candidateBias = recurrentGain * expectedLogStds.reduce((sum, value, axis) =>
        sum + (value - entropySeed.model.sac.logStds[axis]) * entropySeed.model.sac.logStdWeights[axis][0], 0);
    close([entropyAfter.model.gruWeights[2 * sacConfig.network.hiddenUnits].at(-1)], [candidateBias],
        'The spread gradient reaches the encoder even with zero mean and critic weights', 1e-7);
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
    distributionGpu.dispatch(sampleCommands, 'sacSample',
        [distributionOutputs, distributionOutputs, distributionStds, distributionTransition, distributionSamples, distributionStds], 2);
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
    // The configured pedal scale doubles its spread, putting 1.9 above the upper log bound.
    const rows = distributionConfig.actions.planTimesSeconds.length * DRIVING_ANALOG_AXES;
    distributionGpu.device.queue.writeBuffer(distributionStds, 0, new Float32Array([1.9, -24]));
    const spreadGradient = distributionGpu.upload(Array(rows).fill(1));
    const hiddenGradient = distributionGpu.buffer(distributionConfig.network.hiddenUnits * 4);
    const spreadCommands = distributionGpu.device.createCommandEncoder();
    distributionGpu.dispatch(spreadCommands, 'sacSpreadBackward',
        [distributionGpu.logStdWeights, distributionStds, spreadGradient, hiddenGradient], 1);
    close(await distributionGpu.download([spreadGradient], spreadCommands), [0, 0, ...Array(rows - 2).fill(1)],
        'Clamping after configured scaling masks only the saturated spread gradients');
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
        optimistic[h * (h + actionOutputs + 1)] = DRIVING_CRITIC_RETURN_SCALE;
        optimistic[optimistic.length - 1] = 3 * DRIVING_CRITIC_RETURN_SCALE;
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

    const pedalSeed = new DrivingPolicy({ game: 'acc', car: 'GT3', map: 'monza' }, drivingObservationInputs(config), () => 0.6, config).checkpoint();
    pedalSeed.model.outputWeights.forEach(row => row.fill(0));
    const pedalInput = makeInput(config);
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

    if (targetGearsOnly) {
        assert(errors.length === 0, errors.join('\n'));
        return { adapter: { vendor: adapter.info.vendor, architecture: adapter.info.architecture },
            checks: 'Reverse and forward distributions, live critic targets, full-plan imitation, plan and per-step QR-SAC and IQL, and legacy motion conditioning passed', results };
    }

    // Give every input column in the first GRU row the same synthetic gradient.
    const inputGradients = new Float32Array(drivingPolicyInputs(DEFAULT_DRIVING_CONFIG)).fill(1);
    const inputBytes = inputGradients.byteLength;
    const unityPolicy = await create(cloneConfig());
    const unityGpu = unityPolicy.gpu;
    const gruParameter = unityGpu.liveParameters().find(({ weights }) => weights === unityGpu.gruWeights);
    const beforeGru = await unityGpu.download([gruParameter.weights], undefined, inputBytes);
    unityGpu.device.queue.writeBuffer(gruParameter.gradient, 0, inputGradients);
    const unityCommands = unityGpu.device.createCommandEncoder();
    const unityStats = unityGpu.applyGradients(unityCommands, unityGpu.liveParameters(), 1);
    unityGpu.updateTargets(unityCommands, unityStats, unityGpu.criticWeights, unityGpu.targetCriticWeights);
    unityGpu.device.queue.submit([unityCommands.finish()]);
    const gruDiagnostics = await unityGpu.trainingDiagnostics();
    close([gruDiagnostics.gradientNorm], [Math.sqrt(inputGradients.length)], 'GRU gradients use unit gains before clipping');
    const afterGru = await unityGpu.download([gruParameter.weights], undefined, inputBytes);
    const gruStep = gruDiagnostics.learningRate * gruDiagnostics.clipScale;
    close(afterGru.map((weight, i) => weight - beforeGru[i]), inputGradients.map(() => gruStep),
        'SAC applies a unit gain to every GRU input column', 1e-7);
    unityPolicy.dispose();

    // Compare reused storage with a newly restored GPU for every update. Vary
    // history length and capture sharing to expose stale state/gradient contents.
    const reused = await create(config);
    for (let iteration = 0; iteration < 4; iteration++) {
        const sample = makeInput(config, iteration, iteration % 2 === 0, iteration === 2);
        const fresh = await create(config, await reused.checkpointAsync());
        const held = await reused.decideAsync(sample, false), expected = await fresh.decideAsync(sample, false);
        const replay = makeInput(config, iteration + 1, true, true);
        await trainMotion(reused, replay);
        await trainMotion(fresh, replay);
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
    const forecastTargets = motionTargets(config);
    const objective = () => motionObjective(gpu, input, forecastTargets);
    const before = await gpu.checkpointAsync(), coordinates = [];
    const kernelPixels = DRIVING_CAMERA_KERNEL_SIZE ** 2;
    const directlyDrivableChannel = classNames.indexOf('directly drivable');
    for (const row of [0, DRIVING_CAMERA_FILTERS - 1]) {
        for (const column of [0, directlyDrivableChannel * kernelPixels, DRIVING_CAMERA_CONV_INPUTS - 1, DRIVING_CAMERA_CONV_INPUTS]) coordinates.push({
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
    // Check representative complete heads across the horizon and all shared layers.
    for (const step of [0, Math.floor(forecastTargets.length / 2), forecastTargets.length - 1]) {
        for (let row = step * planStride; row < (step + 1) * planStride; row++) {
            for (const column of [0, h]) coordinates.push({ key: 'outputWeights', row, column,
                buffer: gpu.gpu.outputWeights, index: row * (h + 1) + column, value: before.model.outputWeights[row][column] });
        }
    }
    for (const coordinate of coordinates) {
        const epsilon = 0.01;
        gpu.gpu.device.queue.writeBuffer(coordinate.buffer, coordinate.index * 4, new Float32Array([coordinate.value + epsilon]));
        const plus = await objective();
        gpu.gpu.device.queue.writeBuffer(coordinate.buffer, coordinate.index * 4, new Float32Array([coordinate.value - epsilon]));
        const minus = await objective();
        gpu.gpu.device.queue.writeBuffer(coordinate.buffer, coordinate.index * 4, new Float32Array([coordinate.value]));
        coordinate.derivative = (plus - minus) / (2 * epsilon);
    }
    await withoutReadbacks('Full-plan motion finite-difference update', () => trainMotion(gpu, input, forecastTargets));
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
    const directlyDrivablePixel = directlyDrivableChannel * DRIVING_VISION_WIDTH * DRIVING_VISION_HEIGHT;
    const spatialColumns = [0, DRIVING_VISION_WIDTH - 1, DRIVING_VISION_INPUTS - 1, directlyDrivablePixel];
    const kernelSize = DRIVING_CAMERA_KERNEL_SIZE;
    const filterPixels = DRIVING_CAMERA_CONV_WIDTH * DRIVING_CAMERA_CONV_HEIGHT;
    const encodedColumns = [0, DRIVING_CAMERA_CONV_WIDTH - 1, 2 * filterPixels - 1, 2 * filterPixels];
    spatialSeed.model.cameraConvolutionWeights.forEach(row => row.fill(0));
    spatialSeed.model.cameraConvolutionWeights[0][0] = 1;
    spatialSeed.model.cameraConvolutionWeights[0][kernelSize - 1] = 1;
    spatialSeed.model.cameraConvolutionWeights[1][DRIVING_CAMERA_CONV_INPUTS - 1] = 1;
    spatialSeed.model.cameraConvolutionWeights[2][directlyDrivableChannel * kernelPixels] = 1;
    spatialSeed.model.cameraProjectionWeights.forEach(row => row.fill(0));
    encodedColumns.forEach((column, row) => { spatialSeed.model.cameraProjectionWeights[row][column] = 1; });
    const spatial = await create(spatialConfig, spatialSeed);
    const projectedVision = async (column) => {
        const sample = makeInput(spatialConfig, 0, false), features = new Float32Array(DRIVING_VISION_INPUTS);
        features[column] = 0.75;
        sample.vision = { classNames, features };
        const { pass } = await spatial.gpu.forward(sample);
        try { return (await spatial.gpu.download([pass.features])).slice(2, 2 + encodedColumns.length); }
        finally { spatial.gpu.release(pass); }
    };
    const projectedCell = Math.tanh(0.75);
    close(await projectedVision(spatialColumns[0]), [projectedCell, 0, 0, 0], 'Left asphalt cell reaches its learned projection');
    close(await projectedVision(spatialColumns[1]), [0, projectedCell, 0, 0], 'The same class on the right is distinguished from the left');
    close(await projectedVision(spatialColumns[2]), [0, 0, projectedCell, 0], 'Relative depth reaches its learned projection');
    close(await projectedVision(spatialColumns[3]), [0, 0, 0, projectedCell], 'Directly drivable coverage has its own learned projection');
    // The candidate reads projected asphalt and driving-use coverage plus each frame's speed with update = 0.5.
    spatialSeed.model.gruWeights.forEach(row => row.fill(0));
    spatialSeed.model.gruWeights[2 * h][2] = 1;
    spatialSeed.model.gruWeights[2 * h][2 + encodedColumns.length - 1] = 1;
    spatialSeed.model.gruWeights[2 * h][2 + drivingCameraInputs(config)] = 1;
    spatialSeed.model.outputWeights.forEach(row => row.fill(0));
    const pedalRows = spatialConfig.actions.planTimesSeconds.map((_, step) => step * planStride);
    pedalRows.forEach(row => { spatialSeed.model.outputWeights[row][0] = 1; });
    spatial.gpu.device.queue.writeBuffer(spatial.gpu.gruWeights, 0, new Float32Array(spatialSeed.model.gruWeights.flat()));
    spatial.gpu.device.queue.writeBuffer(spatial.gpu.outputWeights, 0, new Float32Array(spatialSeed.model.outputWeights.flat()));
    const advanceHidden = (previous, input) => (previous + Math.tanh(input)) / 2;
    const visionAt = value => {
        const features = new Float32Array(DRIVING_VISION_INPUTS);
        features[0] = value;
        return { classNames, features };
    };
    const speedFeatures = speed => Array.from({ length: drivingObservationInputs(spatialConfig) }, (_, i) => i === 0 ? speed : 0);
    const recurrentSample = (speed, pixels = [], speeds = []) => ({
        features: speedFeatures(speed), vision: visionAt(0),
        history: pixels.map((value, index) => ({
            capturedAt: (index + 1) * 100, features: speedFeatures(speeds[index]), vision: visionAt(value),
        })),
    });
    const liveOutputs = async sample => {
        const { pass, outputs } = await spatial.gpu.forward(sample);
        spatial.gpu.release(pass);
        return outputs;
    };
    const pedals = outputs => pedalRows.map(row => outputs[row]);
    const livePedals = async sample => pedals(await liveOutputs(sample));
    const layeredSample = recurrentSample(0);
    layeredSample.vision.features[directlyDrivablePixel] = 0.75;
    const layeredExpected = pedalRows.map(() => advanceHidden(0, projectedCell));
    for (const outputs of [await liveOutputs(layeredSample), await spatial.gpu.predictRecorded(layeredSample)]) {
        assert(outputs.length === drivingPlanOutputCount(spatialConfig), 'Layered inference returns the full plan');
        close(pedals(outputs), layeredExpected, 'Driving-use coverage reaches each step of the plan');
    }
    const checkReplay = async (sample, sequence, label) => {
        const pass = spatial.gpu.replay(sample);
        try {
            assert(pass.steps === sequence.length, `${label} processes the full replay sequence`);
            const [seed] = await spatial.gpu.download([pass.states]);
            const outputs = await spatial.gpu.download([pass.outputs]);
            const expected = sequence.reduce(advanceHidden, 0);
            close([seed, ...pedals(outputs)], [0, ...pedalRows.map(() => expected)], label);
        } finally { spatial.gpu.release(pass); }
    };
    await liveOutputs(recurrentSample(-0.6));
    const currentSpeed = 0.4, priorPixels = [0.7, 0.2, 0.1], priorSpeeds = [0.15, 0.65, 0.5];
    const recurrentFeatures = [...priorPixels.map((pixel, i) => Math.tanh(pixel) + priorSpeeds[i]), currentSpeed];
    const supplied = recurrentSample(currentSpeed, priorPixels, priorSpeeds);
    const expected = recurrentFeatures.reduce(advanceHidden, 0);
    close(await livePedals(supplied), pedalRows.map(() => expected), 'Paired vision and telemetry history reaches each plan step');
    const reorderedVision = await livePedals(recurrentSample(currentSpeed, [...priorPixels].reverse(), priorSpeeds));
    const reorderedSpeed = await livePedals(recurrentSample(currentSpeed, priorPixels, [...priorSpeeds].reverse()));
    assert(reorderedVision.every(value => Math.abs(value - expected) > 0.001), 'Vision history order affects the full plan');
    assert(reorderedSpeed.every(value => Math.abs(value - expected) > 0.001), 'Telemetry history order affects the full plan');
    await checkReplay(supplied, recurrentFeatures, 'Replay uses the same bounded history as inference');
    close(await livePedals(recurrentSample(0.9)), pedalRows.map(() => advanceHidden(0, 0.9)), 'A new prediction starts with zero hidden state');
    close(pedals(await spatial.gpu.predictRecorded(supplied)), pedalRows.map(() => expected),
        'Held-out evaluation uses the same paired frames as live prediction');
    await checkReplay(recurrentSample(0.8), [0.8], 'Replay with empty history uses the current observation');
    spatial.dispose();

    for (const withHistory of [true, false]) {
        const c = cloneConfig(config);
        const policy = await create(c), sample = makeInput(c, 0, withHistory);
        sample.vision = { classNames, features: new Float32Array(DRIVING_VISION_INPUTS) };
        sample.features[0] = 0;
        sample.history.forEach((frame, i) => { frame.features[0] = (i + 1) / 4; });
        await trainMotion(policy, sample);
        const start = await policy.checkpointAsync();
        await trainMotion(policy, sample);
        const finish = await policy.checkpointAsync();
        for (const key of ['cameraConvolutionWeights', 'cameraProjectionWeights']) {
            assert(changed(start.model[key].map(row => row.slice(0, -1)),
                finish.model[key].map(row => row.slice(0, -1))) === withHistory, `${key} uses historical vision gradients when present`);
        }
        const speedColumn = 2 + drivingCameraInputs(c);
        const speedChanged = start.model.gruWeights.some((row, i) => row[speedColumn] !== finish.model.gruWeights[i][speedColumn]);
        assert(speedChanged === withHistory, 'Only historical speeds can train the speed column when current speed is zero');
        policy.dispose();
    }
    for (const variant of ['zero-rates', 'large-logits']) {
        const c = cloneConfig(config);
        if (variant === 'zero-rates') { c.learning.actorRate = c.learning.criticRate = c.learning.demonstrationRate = 0; }
        else c.learning.weightLimit = 2000;
        const document = new DrivingPolicy(seed.model.context, drivingObservationInputs(c), () => 0.6, c).checkpoint();
        const gear = -1;
        if (variant === 'large-logits') {
            for (const { step } of motionTargets(c)) {
                const row = document.model.outputWeights[step * planStride + gearRow(gear)];
                row.fill(0);
                row[c.network.hiddenUnits] = 1000;
            }
        }
        const policy = await create(c, document), sample = makeInput(c), start = await policy.checkpointAsync();
        const decision = await predict(policy, sample);
        if (variant === 'large-logits') assert(decision.plan.every(step => step.gearProbabilities[gearIndex(gear)] === 1),
            'Large logits remain stable throughout the plan');
        await policy.learnAsync(decision, 2, sample, 0.2, credits(decision));
        await trainMotion(policy, sample);
        const finish = await policy.checkpointAsync(); finite(finish);
        if (variant === 'zero-rates') {
            for (const key of allWeightKeys) if (start.model[key])
                close(start.model[key].flat(2), finish.model[key].flat(2), 'Zero learning rates', 1e-12);
            assert(finish.model.steps === 2, 'Count completed transitions with zero rates');
        } else {
            for (const { step } of motionTargets(c)) {
                const rows = controlRows(step, DRIVING_ANALOG_AXES);
                close(start.model.outputWeights.slice(...rows).flat(), finish.model.outputWeights.slice(...rows).flat(),
                    `Stable large logits at slot ${step}`);
            }
        }
        policy.dispose();
    }
    // Independent CPU forward oracle and numerical derivatives exercise both
    // normalizers through the production GPU path, including paired vision and telemetry history.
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
    const observations = [...normalizedInput.history, normalizedInput];
    let oracleHidden = new Array(normH).fill(0);
    for (let t = 0; t < normalizedPass.pass.steps; t++) {
        const features = normalizedFeatures.slice(t * normInputs, (t + 1) * normInputs);
        close(features.slice(2 + drivingCameraInputs(normalizedConfig)), observations[t].features, `Telemetry at step ${t}`);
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
    const normalizedTargets = motionTargets(normalizedConfig);
    const normalizedObjective = () => motionObjective(normalizedPolicy, normalizedInput, normalizedTargets);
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
    addCoordinates('outputWeights', normBefore.model.outputWeights, normalizedPolicy.gpu.outputWeights,
        normalizedTargets.flatMap(({ step }) => [step * planStride, ...Array.from({ length: planStride - actionOutputs },
            (_, axis) => motionRows(step)[0] + axis)]), [0, normH]);
    for (const coordinate of normCoordinates) {
        const epsilon = 0.002;
        normalizedPolicy.gpu.device.queue.writeBuffer(coordinate.buffer, coordinate.index * 4, new Float32Array([coordinate.value + epsilon]));
        const plus = await normalizedObjective();
        normalizedPolicy.gpu.device.queue.writeBuffer(coordinate.buffer, coordinate.index * 4, new Float32Array([coordinate.value - epsilon]));
        const minus = await normalizedObjective();
        normalizedPolicy.gpu.device.queue.writeBuffer(coordinate.buffer, coordinate.index * 4, new Float32Array([coordinate.value]));
        coordinate.derivative = (plus - minus) / (2 * epsilon);
    }
    await withoutReadbacks('Normalized motion finite-difference update', () => trainMotion(normalizedPolicy, normalizedInput, normalizedTargets));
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
    for (const key of [...encoderWeightKeys, 'outputWeights']) {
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
    close(planValues(await predict(normalizedPolicy, normalizedInput)),
        planValues(await predict(normalizedReload, normalizedInput)), 'Normalized full-plan checkpoint reload');
    normalizedReload.dispose(); normalizedPolicy.dispose();

    const flattenWeights = checkpoint => [...allWeightKeys.flatMap(key => checkpoint.model[key]?.flat(2) ?? []),
        ...checkpoint.model.sac.criticWeights.flat(), ...checkpoint.model.sac.logStds, ...spreadWeights(checkpoint).flat()];
    const normOf = values => Math.sqrt(values.reduce((sum, value) => sum + value * value, 0));
    const deltaFrom = (before, after) => {
        const initial = flattenWeights(before);
        return flattenWeights(after).map((value, i) => value - initial[i]);
    };
    const clippingSeed = JSON.parse(JSON.stringify(normBefore));
    clippingSeed.configuration.learning.gradientNormLimit = 0.05;
    const clipped = await create(clippingSeed.configuration, clippingSeed);
    await withoutReadbacks('Global clipped motion update', () => trainMotion(clipped, normalizedInput, normalizedTargets));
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
        clipSequence.push({ startedAt: i * 100, endedAt: (i + 1) * 100, reward: 3 / DRIVING_CRITIC_RETURN_SCALE,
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
    const equalTargets = motionTargets(normalizedConfig);
    await trainMotion(oneHead, normalizedInput, equalTargets.slice(0, 1));
    await trainMotion(allHeads, normalizedInput, equalTargets);
    const oneHeadAfter = await oneHead.checkpointAsync(), allHeadsAfter = await allHeads.checkpointAsync();
    for (const key of encoderWeightKeys) {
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
    const invalidGpu = invalidGradientPolicy.gpu, invalidParameters = invalidGpu.liveParameters();
    for (const invalid of [Infinity, -Infinity, NaN, 0]) {
        const clear = invalidGpu.device.createCommandEncoder();
        invalidParameters.forEach(({ gradient }) => clear.clearBuffer(gradient));
        invalidGpu.device.queue.submit([clear.finish()]);
        invalidGpu.device.queue.writeBuffer(invalidParameters[0].gradient, 0, new Float32Array([invalid]));
        if (invalid !== 0) invalidGpu.device.queue.writeBuffer(invalidParameters[1].gradient, 0, new Float32Array([1]));
        const apply = invalidGpu.device.createCommandEncoder();
        const invalidStats = invalidGpu.applyGradients(apply, invalidParameters, 1);
        invalidGpu.updateTargets(apply, invalidStats, invalidGpu.criticWeights, invalidGpu.targetCriticWeights);
        invalidGpu.device.queue.submit([apply.finish()]);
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
    await withoutReadbacks('Zero-variance normalization backward', () => trainMotion(constantPolicy, normalizedInput, normalizedTargets));
    const constantAfter = await constantPolicy.checkpointAsync(); finite(constantAfter);
    assert(changed(constantSeed.model.gruNormWeights, constantAfter.model.gruNormWeights), 'Zero-variance gates retain trainable bias gradients');
    constantPolicy.dispose();

    const productionConfig = cloneConfig(), productionPolicy = await create(productionConfig);
    const productionSample = makeInput(productionConfig), productionBefore = await productionPolicy.checkpointAsync();
    await withoutReadbacks('Default 256-feature normalized training', async () => {
        await trainMotion(productionPolicy, productionSample);
        await trainMotion(productionPolicy, productionSample);
    });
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
            assert([decision.value, ...planValues(decision), ...decision.plan.flatMap(step => [...step.latent,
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
                    await policy.learnAsync(decision, (iteration % 21) - 10, next, 0.2, credits(decision), iteration % 17 === 0,
                        bothDirections, sample, 1, motionTargets(c));
                    await trainRecorded(policy, [recordedTransition(c, sample, recordedPlan(c, target))]);
                }));
            } finally { policy.releaseDecision(decision); }
            if ((iteration + 1) % 100 === 0) {
                const checkpoint = await policy.checkpointAsync(); finite(checkpoint);
                assert(checkpoint.model.steps === (iteration + 1) * 2, 'Every soak cycle records both learning steps');
                if ((iteration + 1) % 500 === 0) {
                    const restored = await create(c, JSON.parse(JSON.stringify(checkpoint)));
                    close(planValues(await predict(policy, next)), planValues(await predict(restored, next)), 'Full-plan soak checkpoint reload');
                    policy.dispose(); policy = restored; checkpointReloads++;
                }
                console.log(`Training soak ${variant}: ${iteration + 1}/${soakIterations} cycles, finite predictions and weights`);
            }
        }
        policy.releaseDecision(await checkDecision(samples[0]));
        const final = await policy.checkpointAsync(); finite(final);
        if (variant === 'default') assertTrained(initial, final, 'Default soak trains every layer');
        else assert(changed(initial.model.outputWeights, final.model.outputWeights), 'Saturated model continues learning');
        soak.push({ variant, cycles: soakIterations, trainingUpdates: soakIterations * 2, checkedDecisions, checkpointReloads,
            maxCameraFeature, maxHidden, seconds: (performance.now() - started) / 1000 });
        policy.dispose();
    }
    assert(errors.length === 0, errors.join('\n'));
    return { adapter: { vendor: adapter.info.vendor, architecture: adapter.info.architecture },
        checks: 'GPU-only prediction and learning, zero intermediate readbacks, convolution/projection/GRU/output finite differences, spatial and semantic input ordering, all layers and gates train, historical vision and telemetry gradients, masks, terminal/clipped transitions, delayed plans, checkpoint reload/synchronization, custom layouts/rates, allocation-free warmed ticks, reused versus fresh workspaces, bounded buffers and device loss passed',
        activationCases, sequenceChecks: 'Three-frame history for inference and replay, independent predictions, adjacent-state replay, clipped double-Q Bellman targets, elapsed discount, terminal masks, Polyak targets, current-policy actor samples, learned entropy, and interrupted-batch rollback passed',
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
