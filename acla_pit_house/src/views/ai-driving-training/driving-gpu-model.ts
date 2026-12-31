import { drivingCameraConvInputs, DRIVING_CAMERA_CONV_OUTPUTS, DRIVING_CAMERA_FILTERS, type DrivingVisionFrame } from './driving-vision-frame';
import { DRIVING_SEQUENCE_STEPS, type DrivingPolicyInput } from './driving-memory';
import { DRIVING_ANALOG_AXES, DRIVING_FORWARD_TARGET, DRIVING_GEAR_COUNT, DRIVING_GRU_GATES, DrivingModelConfig, drivingCameraInputs, drivingGearIndex, drivingPolicyInputs } from './driving-model-config';
import { drivingGruDeltaWidth, drivingGruShaders, drivingGruStateWidth } from './driving-gru-shaders';
import { drivingCameraShaders } from './driving-camera-shaders';
import { drivingLearningShaders, drivingPlanStateTargetStride } from './driving-learning-shaders';
import { drivingSacShaders, sacCurrentGearLimitOffset, sacPolicySampleFloats } from './driving-sac-shaders';
import { drivingPolicyNoise } from './driving-exploration';
import { drivingQrSacShaders, QR_SAMPLE_FLOATS } from './driving-qr-sac-shaders';
import { drivingIqlShaders, iqlHiddenFloats } from './driving-iql-shaders';
import { drivingPlanCriticShaders } from './driving-plan-critic-shaders';
import { drivingPlanOrigin, highGearReverseCost, planCostTiming } from './driving-plan-costs';
import { steeringPedalRate } from './driving-reward-settings';
import { drivingRecordedImitationShaders } from './driving-recorded-imitation-shaders';
import { drivingNormalizationShaders } from './driving-normalization-shaders';
import { drivingUpdateShaders } from './driving-update-shaders';
import type { DrivingPlanStateTarget, GearAvailability, PlanStepCredit, PolicyModelState, PolicyWeights, RecordedImitationTransition, RecordedRewardedTransition } from './driving-policy';
import { DRIVING_PLAN_STATE_OUTPUTS, drivingMotionControlWeightRows, drivingPlanControlCount, drivingPlanOutputCount, drivingPlanStepOutputCount,
    DRIVING_QR_QUANTILES, drivingIqlWeightCount, drivingQrCriticWeightCount, drivingQrPlanCriticWeightCount, drivingQrStepUnits,
    encodeDrivingPlanState, recordedPlanOrigin, type RecordedPlanCalibration } from './driving-plan-state';
import { assembleDrivingInput } from './driving-policy-input';
import type { DrivingAction } from './driving-observation';

type VisionProjection = { input: GPUBuffer; encoded: GPUBuffer; output: GPUBuffer; normalizationCache?: GPUBuffer };
type ForwardOptions = { target?: boolean; recordedPlan?: boolean; spread?: boolean };
type AssembledInput = ReturnType<typeof assembleDrivingInput>;

export interface GpuPolicyPass {
    features: GPUBuffer;
    states: GPUBuffer;
    count: GPUBuffer;
    outputs: GPUBuffer;
    logStds?: GPUBuffer;
    recordedMotionOutputs?: GPUBuffer;
    gateCache?: GPUBuffer;
    vision: { offset: GPUBuffer; projection: VisionProjection }[];
    lengths: Uint32Array;
    steps: number;
    released: boolean;
}

type GpuWorkspace = Map<string, GPUBuffer>;
type IqlBuffers = { online: GPUBuffer; targets: GPUBuffer };
type GradientBatch = { samples: number; mode: 'live' }
    | { samples: number; mode: 'recorded-imitation'; trainEncoder: boolean; pending: RecordedImitationTransition[] }
    | { samples: number; mode: 'iql'; iql: IqlBuffers; pending: RecordedRewardedTransition[] }
    | { samples: number; mode: 'qr-sac'; critics: GPUBuffer; targets: GPUBuffer; pending: RecordedRewardedTransition[] };
type GradientBatchMode = GradientBatch['mode'];
type RecordedBatch = Exclude<GradientBatch, { mode: 'live' }>;
type GradientParameter = { weights: GPUBuffer; gradient: GPUBuffer; apply: string };
type SacTransitionTarget = {
    reward: number;
    elapsedSeconds: number;
    terminal: boolean;
    actions: (PlanStepCredit & { action: DrivingAction })[];
    nextGears: GearAvailability;
    originInput?: DrivingPolicyInput;
    planStates?: readonly DrivingPlanStateTarget[];
    sampleWeight?: number;
};

/** GPU projection of Track Vision features and GRU backpropagation through replayed sequences. */
export class DrivingGpuModel {
    private pipelines: Record<string, GPUComputePipeline> = {};
    private buffers = new Set<GPUBuffer>();
    private bufferIds = new WeakMap<GPUBuffer, number>();
    private nextBufferId = 0;
    private bindGroups = new Map<string, GPUBindGroup>();
    private idlePasses: GpuWorkspace[] = [];
    private passWorkspaces = new WeakMap<GpuPolicyPass, GpuWorkspace>();
    private training: GpuWorkspace = new Map();
    // Recorded training reuses packed buffers. Live decisions need their own single-sample leases.
    private recordedCurrent: GpuWorkspace = new Map();
    private recordedOriginTarget: GpuWorkspace = new Map();
    private sequence?: GradientBatch;
    private readbacks = new Map<number, GPUBuffer>();
    private failure?: string;
    private disposed = false;
    private gruWeights: GPUBuffer;
    private outputWeights: GPUBuffer;
    private cameraConvolutionWeights: GPUBuffer;
    private cameraProjectionWeights: GPUBuffer;
    private cameraNormWeights?: GPUBuffer;
    private gruNormWeights?: GPUBuffer;
    private logStdWeights: GPUBuffer;
    private criticWeights: GPUBuffer;
    private targetCriticWeights: GPUBuffer;
    private iql?: IqlBuffers;
    private recordedMotionWeights?: GPUBuffer;
    private recordedCalibration?: RecordedPlanCalibration;
    private recordedScales?: GPUBuffer;
    private costTiming?: { intervals: ReturnType<typeof planCostTiming>[]; buffer: GPUBuffer };
    private recordedAdamMode?: GradientBatchMode;
    private recordedPlanTrained = false;
    private motionControlWeights?: GPUBuffer;
    private targetEncoder: { cameraConvolutionWeights: GPUBuffer; cameraProjectionWeights: GPUBuffer;
        gruWeights: GPUBuffer; cameraNormWeights?: GPUBuffer; gruNormWeights?: GPUBuffer };
    private times: GPUBuffer[];
    private readonly inputs: number;
    private readonly hidden: number;
    private readonly outputs: number;
    private readonly cameraInputs: number;

    private constructor(private device: GPUDevice, private config: DrivingModelConfig, state: PolicyModelState,
        private readonly random: () => number) {
        this.inputs = drivingPolicyInputs(config);
        this.hidden = config.network.hiddenUnits;
        this.outputs = drivingPlanOutputCount(config);
        this.cameraInputs = drivingCameraInputs(config);
        this.cameraConvolutionWeights = this.upload(state.cameraConvolutionWeights.flat());
        this.cameraProjectionWeights = this.upload(state.cameraProjectionWeights.flat());
        this.gruWeights = this.upload(state.gruWeights.flat());
        this.outputWeights = this.upload(state.outputWeights.flat());
        if (config.network.cameraLayerNorm) this.cameraNormWeights = this.upload(state.cameraNormWeights!.flat());
        if (config.network.gruLayerNorm) this.gruNormWeights = this.upload(state.gruNormWeights!.flat());
        // Reuse the dense readout and its backward pass. Legacy spreads are the
        // biases of a zero projection until SAC learns observation dependence.
        const zeros = new Array(this.hidden).fill(0);
        this.logStdWeights = this.upload(state.sac.logStds.flatMap((bias, row) =>
            [...(state.sac.logStdWeights?.[row] ?? zeros), bias]));
        this.criticWeights = this.upload(state.sac.criticWeights.flat());
        this.targetCriticWeights = this.upload(state.sac.targetCriticWeights.flat());
        if (state.iql) {
            const { qWeights, targetQWeights, valueWeights } = state.iql;
            this.iql = { online: this.upload([...qWeights, ...valueWeights].flat()), targets: this.upload(targetQWeights.flat()) };
        }
        if (state.recordedMotionWeights && state.recordedPlanCalibration) {
            this.recordedMotionWeights = this.upload(state.recordedMotionWeights.flat());
            this.recordedCalibration = [...state.recordedPlanCalibration];
            this.recordedScales = this.upload([...this.recordedCalibration]);
            this.recordedPlanTrained = true;
        }
        if (state.motionControlWeights) this.motionControlWeights = this.upload(state.motionControlWeights.flat());
        const target = state.sac.targetEncoder;
        this.targetEncoder = { cameraConvolutionWeights: this.upload(target.cameraConvolutionWeights.flat()),
            cameraProjectionWeights: this.upload(target.cameraProjectionWeights.flat()),
            gruWeights: this.upload(target.gruWeights.flat()),
            ...(target.cameraNormWeights && { cameraNormWeights: this.upload(target.cameraNormWeights.flat()) }),
            ...(target.gruNormWeights && { gruNormWeights: this.upload(target.gruNormWeights.flat()) }) };
        this.times = Array.from({ length: DRIVING_SEQUENCE_STEPS },
            (_, t) => this.upload(new Uint32Array([t])));
        device.lost.then((info) => { if (!this.disposed) this.failure = `Training GPU lost: ${info.message || info.reason}. Restart training.`; });
        device.addEventListener('uncapturederror', (event) => { this.failure = `Training GPU error: ${event.error.message}`; });
    }

    static async create(config: DrivingModelConfig, state: PolicyModelState, random = Math.random): Promise<DrivingGpuModel> {
        if (!config.segmentationLabels.length) throw new Error('Waiting for multilayer segmentation labels before starting the driving policy.');
        const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
        if (!adapter || adapter.info?.isFallbackAdapter) {
            throw new Error('AI driving requires a hardware WebGPU device for policy inference and training. Enable GPU acceleration and restart the desktop app.');
        }
        const device = await adapter.requestDevice();
        let model: DrivingGpuModel | undefined;
        try {
            model = new DrivingGpuModel(device, config, state, random);
            await model.compile();
            model.assertReady();
            return model;
        } catch (error) { if (model) model.dispose(); else device.destroy(); throw error; }
    }

    private assertReady() {
        if (this.disposed) throw new Error('The training GPU has been released.');
        if (this.failure) throw new Error(this.failure);
    }

    private buffer(size: number, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST) {
        const buffer = this.device.createBuffer({ size, usage });
        this.buffers.add(buffer);
        this.bufferIds.set(buffer, this.nextBufferId++);
        return buffer;
    }
    private destroy(buffer: GPUBuffer) {
        if (!this.buffers.delete(buffer)) return;
        buffer.destroy();
        // Eviction is rare; drop bindings so none retain retired resources.
        this.bindGroups.clear();
    }
    private scratch(workspace: GpuWorkspace, name: string, size: number) {
        let buffer = workspace.get(name);
        if (!buffer || buffer.size < size) {
            const next = this.buffer(size);
            if (buffer) this.destroy(buffer);
            workspace.set(name, next);
            buffer = next;
        }
        return buffer;
    }
    private recycle(workspace: GpuWorkspace) {
        if (this.disposed) return;
        // SAC replays the state, next policy and target encoder concurrently.
        // Active decisions keep exclusive workspaces regardless of this limit.
        if (!this.failure && this.idlePasses.length < 3) this.idlePasses.push(workspace);
        else workspace.forEach((buffer) => this.destroy(buffer));
    }
    private upload(values: number[] | Uint32Array) {
        const data = values instanceof Uint32Array ? values : new Float32Array(values);
        const buffer = this.buffer(data.byteLength);
        this.device.queue.writeBuffer(buffer, 0, data);
        return buffer;
    }
    private dispatch(encoder: GPUCommandEncoder, name: string, buffers: GPUBuffer[], x: number, y = 1) {
        const pipeline = this.pipelines[name], pass = encoder.beginComputePass();
        const key = `${name}:${buffers.map((buffer) => this.bufferIds.get(buffer)).join(',')}`;
        let group = this.bindGroups.get(key);
        if (!group) {
            group = this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
                entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) });
            this.bindGroups.set(key, group);
        }
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(x, y);
        pass.end();
    }

    private async compile() {
        const shaders = { ...drivingGruShaders(this.config), ...drivingCameraShaders(this.config),
            ...drivingLearningShaders(this.config), ...drivingSacShaders(this.config), ...drivingUpdateShaders(this.config),
            ...drivingRecordedImitationShaders(this.config), ...drivingQrSacShaders(this.config), ...drivingIqlShaders(this.config),
            ...drivingPlanCriticShaders(this.config),
            ...(this.cameraNormWeights ? drivingNormalizationShaders(this.config) : {}) };
        if (!this.motionControlWeights) {
            delete shaders.planForecastActions;
            delete shaders.planMotionForecast;
        }
        if (!this.gruNormWeights) {
            ['gateSums', 'normalizedForward', 'candidateNormBackward', 'gateNormBackward'].forEach((name) => { delete shaders[name]; });
        } else delete shaders.forward;
        await Promise.all(Object.entries(shaders).map(async ([name, shader]) => {
            try {
                this.pipelines[name] = await this.device.createComputePipelineAsync({ label: `Driving ${name}`, layout: 'auto',
                    compute: { module: this.device.createShaderModule({ code: shader }), entryPoint: 'main' } });
            } catch (error) { throw new Error(`Driving ${name}: ${(error as Error).message || String(error)}`); }
        }));
    }

    private projectVision(frames: DrivingVisionFrame[], commands: GPUCommandEncoder,
        workspace: GpuWorkspace, index: number, target: boolean, sharedInput?: GPUBuffer): VisionProjection {
        const weights = target ? this.targetEncoder : { cameraConvolutionWeights: this.cameraConvolutionWeights,
            cameraProjectionWeights: this.cameraProjectionWeights,
            cameraNormWeights: this.cameraNormWeights };
        const samples = frames.length;
        const buffer = (name: string, size: number) => this.scratch(workspace, `vision${index}/${name}`, samples * size);
        const frameBytes = frames[0].features.byteLength;
        if (samples * frameBytes > this.device.limits.maxStorageBufferBindingSize) {
            throw new Error('The GPU batch exceeds the device’s buffer limit. Reduce GPU batch size.');
        }
        const input = sharedInput ?? buffer('input', frameBytes);
        const encoded = buffer('encoded', DRIVING_CAMERA_CONV_OUTPUTS * 4);
        const projected = buffer('projected', this.cameraInputs * 4);
        if (!sharedInput) frames.forEach((frame, sample) => this.device.queue.writeBuffer(input, sample * frameBytes, frame.features));
        this.dispatch(commands, 'cameraConvolve', [input, weights.cameraConvolutionWeights, encoded],
            Math.ceil(DRIVING_CAMERA_CONV_OUTPUTS / 64), samples);
        this.dispatch(commands, 'cameraProject', [encoded, weights.cameraProjectionWeights, projected], this.cameraInputs, samples);
        if (!weights.cameraNormWeights) return { input, encoded, output: projected };
        const normalizationCache = buffer('normalizationCache', (this.cameraInputs + 1) * 4);
        const output = buffer('normalized', this.cameraInputs * 4);
        this.dispatch(commands, 'cameraNormalize', [projected, weights.cameraNormWeights, output, normalizationCache], 1, samples);
        return { input, encoded, output, normalizationCache };
    }

    async forward(input: DrivingPolicyInput, recordedPlan = false): Promise<{ pass: GpuPolicyPass; outputs: number[]; logStds: number[] }> {
        if (recordedPlan && !this.recordedPlanTrained) throw new Error('The recorded plan model has not been trained.');
        const pass = this.forwardPass(input, { forecastMotion: true, recordedPlan });
        try {
            const values = await this.download([pass.outputs, pass.logStds!]);
            if (!values.every(Number.isFinite)) throw new Error('The training GPU produced invalid model outputs.');
            return { pass, outputs: Array.from(values.subarray(0, this.outputs)), logStds: Array.from(values.subarray(this.outputs)) };
        } catch (error) { this.release(pass); throw error; }
    }

    /** Score the actual proposed controls, including any exploration, at this observation. */
    async planConsequence(pass: GpuPolicyPass, plan: readonly { action: DrivingAction }[], method: 'iql' | 'qr-sac'): Promise<number> {
        this.assertReady();
        const workspace = this.passWorkspaces.get(pass);
        if (!workspace || pass.released) throw new Error('The GPU prediction was already released.');
        if (plan.length !== this.config.actions.planTimesSeconds.length) throw new Error('Plan scoring requires all control steps.');
        const weights = method === 'iql' ? this.iql?.online : this.criticWeights;
        if (!weights || (method === 'qr-sac' && weights.size !== 8 * drivingQrCriticWeightCount(this.config)
            && weights.size !== 8 * drivingQrPlanCriticWeightCount(this.config))) throw new Error('Missing recorded plan critics.');
        const controls = new Float32Array(drivingPlanControlCount(this.config));
        plan.forEach(({ action: { pedal, steering, gear } }, step) => {
            controls.set([pedal, steering, Number(gear !== DRIVING_FORWARD_TARGET), Number(gear === DRIVING_FORWARD_TARGET)], step * 4);
        });
        const stateBytes = this.hidden * 4;
        const features = this.scratch(workspace, 'planFeatures', stateBytes + controls.byteLength);
        const means = this.scratch(workspace, 'planMeans', 2 * 4);
        const commands = this.device.createCommandEncoder();
        commands.copyBufferToBuffer(pass.states, pass.steps * drivingGruStateWidth * stateBytes, features, 0, stateBytes);
        this.device.queue.writeBuffer(features, stateBytes, controls);
        this.dispatch(commands, method === 'iql' ? 'iqlPlanScore' : 'qrPlanScore', [weights, features, means], 2);
        const values = await this.download([means], commands);
        if (!values.every(Number.isFinite)) throw new Error('The GPU produced an invalid plan score.');
        return Math.min(values[0], values[1]);
    }

    /** Evaluate a held-out plan from its own recorded history and a fresh recurrent state. */
    async predictRecorded(input: DrivingPolicyInput, recordedPlan = false): Promise<Float32Array> {
        if (recordedPlan && !this.recordedPlanTrained) throw new Error('The recorded plan model has not been trained.');
        const pass = this.forwardPass(input, { forecastMotion: true, recordedPlan, spread: false });
        try {
            const outputs = await this.download([pass.outputs]);
            if (!outputs.every(Number.isFinite)) throw new Error('The training GPU produced invalid model outputs.');
            return outputs;
        } finally { this.release(pass); }
    }

    private forwardPass(input: DrivingPolicyInput, options: ForwardOptions & { forecastMotion?: boolean } = {}): GpuPolicyPass {
        this.assertReady();
        const workspace = this.idlePasses.pop() ?? new Map<string, GPUBuffer>();
        try {
            const commands = this.device.createCommandEncoder();
            const pass = this.encodeForward(commands, workspace, [assembleDrivingInput(input, this.config)], options);
            if (options.forecastMotion) this.forecastMotion(commands, workspace, pass, input);
            this.device.queue.submit([commands.finish()]);
            this.passWorkspaces.set(pass, workspace);
            return pass;
        } catch (error) { workspace.forEach((buffer) => this.destroy(buffer)); throw error; }
    }

    /** Each sample owns a full history slot. Its count selects the last real state, even for a short history. */
    private encodeForward(commands: GPUCommandEncoder, workspace: GpuWorkspace, assembled: AssembledInput[],
        { target = false, recordedPlan = false, spread = true }: ForwardOptions = {}, sharedVision?: GpuPolicyPass): GpuPolicyPass {
        const weights = target ? this.targetEncoder : { gruWeights: this.gruWeights, gruNormWeights: this.gruNormWeights };
        const samples = assembled.length, capacity = this.times.length;
        const lengths = Uint32Array.from(assembled, row => row.steps);
        const longest = assembled.reduce((a, b) => a.steps > b.steps ? a : b);
        const steps = longest.steps;
        const buffer = (name: string, size: number) => this.scratch(workspace, name, samples * size);
        const pass: GpuPolicyPass = {
            features: buffer('features', capacity * this.inputs * 4),
            states: buffer('states', (capacity + 1) * drivingGruStateWidth * this.hidden * 4),
            // Reduction kernels use arrayLength(&count), including for the last, smaller GPU batch.
            count: buffer(`count${samples}`, 4), lengths, steps, released: false,
            outputs: buffer('outputs', this.outputs * 4), vision: [],
        };
        if (this.gruNormWeights) pass.gateCache = buffer('gateCache', capacity * DRIVING_GRU_GATES * (this.hidden + 1) * 4);
        const features = new Float32Array(samples * capacity * this.inputs);
        assembled.forEach((row, index) => features.set(row.features, index * capacity * this.inputs));
        this.device.queue.writeBuffer(pass.features, 0, features);
        this.device.queue.writeBuffer(pass.count, 0, lengths);
        if (samples === 1) commands.clearBuffer(pass.states, 0, this.hidden * 4);
        else commands.clearBuffer(pass.states);
        const projected = new Map<DrivingVisionFrame, VisionProjection>();
        for (let t = 0; t < steps; t++) {
            // Right padding is ignored by both the readout and backpropagation.
            const frames = assembled.map(row => row.visionFrames[Math.min(t, row.steps - 1)].frame);
            const offset = longest.visionFrames[t].offset;
            const cached = samples === 1 && projected.get(frames[0]);
            const projection = cached || this.projectVision(frames, commands, workspace, t, target, sharedVision?.vision[t].projection.input);
            if (samples === 1) projected.set(frames[0], projection);
            const location = this.scratch(workspace, `offset${t}`, 4);
            this.device.queue.writeBuffer(location, 0, new Uint32Array([offset]));
            pass.vision.push({ offset: location, projection });
            for (let i = 0; i < samples; i++) {
                commands.copyBufferToBuffer(projection.output, i * this.cameraInputs * 4, pass.features,
                    (i * capacity * this.inputs + offset) * 4, this.cameraInputs * 4);
            }
        }
        for (let t = 0; t < steps; t++) {
            if (weights.gruNormWeights) {
                this.dispatch(commands, 'gateSums', [weights.gruWeights, pass.features, pass.states, this.times[t], pass.gateCache!], this.hidden, samples);
                this.dispatch(commands, 'normalizedForward', [pass.gateCache!, weights.gruNormWeights, pass.states, this.times[t]], 1, samples);
            } else this.dispatch(commands, 'forward', [weights.gruWeights, pass.features, pass.states, this.times[t]], this.hidden, samples);
        }
        if (target) return pass;
        if (spread) {
            const rows = this.config.actions.planTimesSeconds.length * DRIVING_ANALOG_AXES;
            pass.logStds = buffer('logStds', rows * 4);
            this.dispatch(commands, 'output', [this.logStdWeights, pass.states, pass.count, pass.logStds], Math.ceil(rows / 64), samples);
        }
        this.dispatch(commands, 'output', [this.outputWeights, pass.states, pass.count, pass.outputs], Math.ceil(this.outputs / 64), samples);
        if (recordedPlan) {
            const rows = drivingMotionControlWeightRows(this.config);
            pass.recordedMotionOutputs = buffer('recordedMotionOutputs', rows * 4);
            this.dispatch(commands, 'output', [this.recordedMotionWeights!, pass.states, pass.count, pass.recordedMotionOutputs],
                Math.ceil(rows / 64), samples);
        }
        return pass;
    }

    private forecastMotion(commands: GPUCommandEncoder, workspace: GpuWorkspace, pass: GpuPolicyPass, input: DrivingPolicyInput) {
        if (pass.recordedMotionOutputs) {
            const origin = this.scratch(workspace, 'recordedPlanOrigin', DRIVING_PLAN_STATE_OUTPUTS * 4);
            this.device.queue.writeBuffer(origin, 0, new Float32Array(recordedPlanOrigin(this.config, input.features)));
            this.dispatch(commands, 'decodeRecordedPlan', [pass.recordedMotionOutputs, origin, this.recordedScales!, pass.outputs],
                Math.ceil(this.outputs / 64));
        } else if (this.motionControlWeights) {
            const count = drivingPlanControlCount(this.config);
            const controls = this.scratch(workspace, 'forecastControls', count * 4);
            this.dispatch(commands, 'planForecastActions', [pass.outputs, controls], Math.ceil(count / 64));
            this.dispatch(commands, 'planMotionForecast', [controls, this.motionControlWeights, pass.outputs],
                Math.ceil(drivingMotionControlWeightRows(this.config) / 64));
        }
    }

    /** Rebuild the policy projection and recurrent state from stored observations. */
    replay(input: DrivingPolicyInput) { return this.forwardPass(input); }

    beginSequence(_next?: DrivingPolicyInput) {
        this.beginGradientBatch({ mode: 'live', samples: 0 });
    }

    private seedRecordedNetworks(count: number, size: number, planOutputs: number, stepUnits = 0) {
        const initial = new Array<number>(count * size);
        const limit = this.config.learning.weightLimit;
        let offset = 0;
        const layer = (inputs: number, outputs: number) => {
            const scale = Math.min(limit, Math.sqrt(3 / inputs));
            for (let row = 0; row < outputs; row++) {
                for (let i = 0; i < inputs; i++) initial[offset++] = (this.random() * 2 - 1) * scale;
                initial[offset++] = 0;
            }
        };
        for (let network = 0; network < count; network++) {
            layer(this.hidden + drivingPlanControlCount(this.config), this.hidden);
            layer(this.hidden, planOutputs);
            if (stepUnits) {
                for (let k = 1; k <= this.config.actions.planTimesSeconds.length; k++) {
                    layer(this.hidden + k * this.config.actions.outputs.length, stepUnits);
                    layer(stepUnits, DRIVING_QR_QUANTILES);
                }
            }
        }
        return initial;
    }

    private createIql(): IqlBuffers {
        const size = drivingIqlWeightCount(this.config);
        const initial = this.seedRecordedNetworks(3, size, 1 + this.config.actions.planTimesSeconds.length);
        // Only the two Q networks have Polyak targets. V follows them by expectile regression.
        return { online: this.upload(initial), targets: this.upload(initial.slice(0, 2 * size)) };
    }

    beginRecordedIqlSequence(calibration: RecordedPlanCalibration) {
        this.configureRecordedPlan(calibration);
        this.beginGradientBatch({ mode: 'iql', samples: 0, iql: this.iql ?? this.createIql(), pending: [] });
    }

    beginRecordedQrSacSequence(calibration: RecordedPlanCalibration) {
        this.configureRecordedPlan(calibration);
        const size = drivingQrCriticWeightCount(this.config);
        let critics = this.criticWeights, targets = this.targetCriticWeights;
        if (critics.size !== 2 * size * 4) {
            const initial = this.seedRecordedNetworks(2, size, DRIVING_QR_QUANTILES, drivingQrStepUnits(this.config));
            critics = this.upload(initial);
            targets = this.upload(initial);
            // Upgrade a plan-only QR checkpoint on the GPU. Keep both originals intact until commit.
            const planBytes = drivingQrPlanCriticWeightCount(this.config) * 4;
            if (this.criticWeights.size === 2 * planBytes) {
                const commands = this.device.createCommandEncoder();
                for (let twin = 0; twin < 2; twin++) {
                    commands.copyBufferToBuffer(this.criticWeights, twin * planBytes, critics, twin * size * 4, planBytes);
                    commands.copyBufferToBuffer(this.targetCriticWeights, twin * planBytes, targets, twin * size * 4, planBytes);
                }
                this.device.queue.submit([commands.finish()]);
            }
        }
        this.beginGradientBatch({ mode: 'qr-sac', samples: 0, critics, targets, pending: [] });
    }

    beginRecordedImitationSequence(calibration: RecordedPlanCalibration, trainEncoder: boolean) {
        this.configureRecordedPlan(calibration);
        this.beginGradientBatch({ mode: 'recorded-imitation', samples: 0, trainEncoder, pending: [] });
    }

    private configureRecordedPlan(calibration: RecordedPlanCalibration) {
        this.assertReady();
        if (this.sequence) throw new Error('A training sequence is already being updated.');
        if (calibration.some((scale, axis) => scale !== this.recordedCalibration?.[axis])) {
            if (this.recordedPlanTrained) throw new Error('A trained recorded plan must keep its saved calibration.');
            this.recordedCalibration = [...calibration];
            if (this.recordedScales) this.device.queue.writeBuffer(this.recordedScales, 0, new Float32Array(calibration));
            else this.recordedScales = this.upload([...calibration]);
        }
    }

    private parameters(batch: GradientBatch) {
        if (batch.mode === 'live') return this.liveParameters();
        if (batch.mode === 'recorded-imitation') return this.recordedPlanParameters(batch.trainEncoder);
        if (batch.mode === 'iql') return [...this.recordedPlanParameters(true), this.parameter('iqlCriticGradient', batch.iql.online)];
        return [...this.recordedPlanParameters(true), this.parameter('qrCriticGradient', batch.critics),
            this.spreadParameter()];
    }

    private beginGradientBatch(batch: GradientBatch) {
        this.assertReady();
        if (this.sequence) throw new Error('A training sequence is already being updated.');
        const commands = this.device.createCommandEncoder();
        const parameters = this.parameters(batch);
        parameters.forEach(({ gradient }) => commands.clearBuffer(gradient));
        this.device.queue.submit([commands.finish()]);
        this.sequence = batch;
    }

    endSequence(commit: boolean) {
        const sequence = this.sequence;
        if (!sequence) return;
        if (commit && sequence.mode !== 'live' && sequence.pending.length) this.submitRecordedBatch(sequence);
        this.sequence = undefined;
        if (!commit || !sequence.samples) {
            if (sequence.mode === 'iql' && sequence.iql !== this.iql) {
                this.destroy(sequence.iql.online);
                this.destroy(sequence.iql.targets);
            }
            if (sequence.mode === 'qr-sac' && sequence.critics !== this.criticWeights) {
                this.destroy(sequence.critics);
                this.destroy(sequence.targets);
            }
            return;
        }
        this.assertReady();
        const commands = this.device.createCommandEncoder();
        const stats = this.applyGradients(commands, this.parameters(sequence), sequence.samples, sequence.mode);
        if (sequence.mode === 'iql') {
            // IQL has its own target critics and leaves the SAC checkpoint untouched.
            const { online, targets } = sequence.iql;
            this.dispatch(commands, 'sacTargetUpdate', [online, targets, stats], Math.ceil(targets.size / (4 * 64)));
        } else if (sequence.mode !== 'recorded-imitation') {
            const [critics, targets] = sequence.mode === 'qr-sac'
                ? [sequence.critics, sequence.targets] : [this.criticWeights, this.targetCriticWeights];
            this.updateTargets(commands, stats, critics, targets);
        }
        this.device.queue.submit([commands.finish()]);
        if (sequence.mode === 'iql') this.iql = sequence.iql;
        if (sequence.mode === 'qr-sac' && sequence.critics !== this.criticWeights) {
            this.destroy(this.criticWeights);
            this.destroy(this.targetCriticWeights);
            this.criticWeights = sequence.critics;
            this.targetCriticWeights = sequence.targets;
        }
        if (sequence.mode !== 'live') this.recordedPlanTrained = true;
    }

    private parameter(name: string, weights: GPUBuffer, apply = 'applyGradient'): GradientParameter {
        return { weights, apply, gradient: this.scratch(this.training, name, weights.size) };
    }

    private encoderParameters() {
        const parameters = [this.parameter('convolutionGradient', this.cameraConvolutionWeights),
            this.parameter('projectionGradient', this.cameraProjectionWeights),
            this.parameter('gruGradient', this.gruWeights)];
        if (this.cameraNormWeights) parameters.push(this.parameter('cameraNormGradient', this.cameraNormWeights, 'applyNormGradient'));
        if (this.gruNormWeights) parameters.push(this.parameter('gruNormGradient', this.gruNormWeights, 'applyNormGradient'));
        return parameters;
    }

    private liveParameters() {
        return [...this.encoderParameters(), this.parameter('headGradient', this.outputWeights),
            this.parameter('criticGradient', this.criticWeights), this.spreadParameter()];
    }

    private spreadParameter() {
        return this.parameter('logStdWeightGradient', this.logStdWeights, 'sacApplyLogStd');
    }

    private recordedPlanParameters(trainEncoder: boolean) {
        return [...(trainEncoder ? this.encoderParameters() : []), this.parameter('headGradient', this.outputWeights),
            this.recordedMotionParameter()];
    }

    private recordedMotionParameter() {
        const rows = drivingMotionControlWeightRows(this.config);
        this.recordedMotionWeights ??= this.buffer(rows * (this.hidden + 1) * 4);
        return this.parameter('recordedMotionWeightGradient', this.recordedMotionWeights);
    }

    private applyGradients(commands: GPUCommandEncoder, parameters: GradientParameter[], samples: number, mode: GradientBatchMode = 'live') {
        const recorded = mode !== 'live';
        const group = mode === 'recorded-imitation' ? 'RecordedImitation' : recorded ? 'RecordedRl' : '';
        const count = this.scratch(this.training, `gradientSamples${group}`, 4);
        const stats = this.scratch(this.training, 'gradientStats', 6 * 4);
        const partialCount = parameters.reduce((sum, { gradient }) => sum + Math.ceil(gradient.size / (4 * 256)), 0);
        const partials = this.scratch(this.training, `gradientPartials${group}`, partialCount * 4);
        this.device.queue.writeBuffer(count, 0, new Uint32Array([samples]));
        let offset = 0;
        const reductions = parameters.map(({ gradient }, i) => {
            const position = this.scratch(this.training, `gradientOffset${group}${i}`, 4);
            this.device.queue.writeBuffer(position, 0, new Uint32Array([offset]));
            const groups = Math.ceil(gradient.size / (4 * 256));
            offset += groups;
            return { gradient, position, groups };
        });
        const reduce = () => {
            if (partials.size > partialCount * 4) commands.clearBuffer(partials);
            reductions.forEach(({ gradient, position, groups }) => {
                this.dispatch(commands, 'gradientPartialNorm', [gradient, partials, position], groups);
            });
        };
        reduce();
        this.dispatch(commands, `gradientGlobalNorm${group}`, [partials, count, stats], 1);
        if (recorded) {
            // Shared weights can change training method. Keep each objective's momentum separate.
            const decay = this.scratch(this.training, 'recordedAdamDecay', 8);
            const reset = this.recordedAdamMode !== mode;
            if (reset) this.device.queue.writeBuffer(decay, 0, new Float32Array([1, 1]));
            this.dispatch(commands, 'advanceRecordedAdam', [stats, decay], 1);
            parameters.forEach(({ weights, gradient, apply }) => {
                const id = this.bufferIds.get(weights);
                const first = this.scratch(this.training, `recordedAdamFirst${id}`, weights.size);
                const second = this.scratch(this.training, `recordedAdamSecond${id}`, weights.size);
                if (reset && this.recordedAdamMode) {
                    commands.clearBuffer(first);
                    commands.clearBuffer(second);
                }
                let optimizer = 'applyRecordedAdam';
                if (weights === this.outputWeights) optimizer = mode === 'recorded-imitation' ? 'applyRecordedControlsAdam' : 'applyRecordedActorAdam';
                else if (mode === 'qr-sac' && weights === this.logStdWeights) optimizer = 'applyQrSpreadAdam';
                else if (apply === 'applyNormGradient') optimizer = 'applyRecordedAdamNorm';
                this.dispatch(commands, optimizer, [weights, gradient, stats, first, second, decay], Math.ceil(weights.size / (4 * 64)));
            });
            this.recordedAdamMode = mode;
            reduce();
            this.dispatch(commands, 'recordedAdamStepNorm', [partials, stats], 1);
        } else {
            parameters.forEach(({ weights, gradient, apply }) => this.dispatch(commands, apply,
                [weights, gradient, stats], Math.ceil(weights.size / (4 * 64))));
        }
        return stats;
    }

    private updateTargets(commands: GPUCommandEncoder, stats: GPUBuffer, critics: GPUBuffer, targetCritics: GPUBuffer) {
        const targets: [GPUBuffer, GPUBuffer][] = [
            [this.cameraConvolutionWeights, this.targetEncoder.cameraConvolutionWeights],
            [this.cameraProjectionWeights, this.targetEncoder.cameraProjectionWeights],
            [this.gruWeights, this.targetEncoder.gruWeights],
            [critics, targetCritics],
        ];
        if (this.cameraNormWeights) targets.push([this.cameraNormWeights, this.targetEncoder.cameraNormWeights!]);
        if (this.gruNormWeights) targets.push([this.gruNormWeights, this.targetEncoder.gruNormWeights!]);
        targets.forEach(([weights, target]) => this.dispatch(commands, 'sacTargetUpdate', [weights, target, stats], Math.ceil(weights.size / (4 * 64))));
    }

    /** Optional diagnostic readback. Normal training keeps all gradients on the GPU. */
    async trainingDiagnostics() {
        const stats = this.training.get('gradientStats');
        if (!stats) return undefined;
        const [gradientNorm, clipScale, updateNorm, learningRate, samples, valid] = Array.from(await this.download([stats]));
        return { gradientNorm, clipScale, updateNorm, learningRate, samples, finite: valid === 1 };
    }

    learnRecordedImitation(sample: RecordedImitationTransition) {
        if (this.sequence?.mode !== 'recorded-imitation') throw new Error('Begin a recorded imitation batch before training.');
        this.queueRecordedSample(this.sequence, sample);
    }

    learnRecordedQrSac(sample: RecordedRewardedTransition) {
        if (this.sequence?.mode !== 'qr-sac') throw new Error('Begin a recorded QR-SAC batch before training.');
        this.queueRecordedSample(this.sequence, sample);
    }

    learnRecordedIql(sample: RecordedRewardedTransition) {
        if (this.sequence?.mode !== 'iql') throw new Error('Begin a recorded IQL batch before training.');
        this.queueRecordedSample(this.sequence, sample);
    }

    private queueRecordedSample<T extends RecordedImitationTransition>(sequence: RecordedBatch & { pending: T[] }, sample: T) {
        if (!sample.plan.length || sample.plan.length > this.config.actions.planTimesSeconds.length) {
            throw new Error('Recorded training requires measured steps within the plan.');
        }
        // Keep collecting across CPU decode chunks, but never across optimizer updates.
        sequence.pending.push(sample);
        let capacity = this.config.recordedGpuBatchSize;
        if (sequence.mode === 'iql') {
            const bytes = iqlHiddenFloats(this.config) * 4;
            capacity = Math.min(capacity, Math.floor(this.device.limits.maxStorageBufferBindingSize / bytes));
        }
        if (sequence.pending.length >= capacity) this.submitRecordedBatch(sequence);
    }

    private recordedTargets(batch: readonly RecordedImitationTransition[], calibration: RecordedPlanCalibration) {
        // Each row starts with its measured length, followed by the full plan with a zero-padded tail.
        const stride = drivingPlanStepOutputCount(this.config);
        const measured = new Float32Array(batch.length * this.outputs);
        batch.forEach(({ input, plan }, index) => {
            const origin = recordedPlanOrigin(this.config, input.features);
            const start = index * this.outputs;
            measured[start] = plan.length;
            plan.forEach((step, i) => {
                const offset = start + 1 + i * stride;
                const { pedal, steering, gear } = step.action;
                measured.set([pedal, steering, Number(gear !== DRIVING_FORWARD_TARGET), Number(gear === DRIVING_FORWARD_TARGET)], offset);
                encodeDrivingPlanState(this.config, step).forEach((value, axis) => {
                    measured[offset + 4 + axis] = (value - origin[axis]) / calibration[DRIVING_ANALOG_AXES + axis];
                });
            });
        });
        const targets = this.scratch(this.training, 'recordedPlanTargets', measured.byteLength);
        this.device.queue.writeBuffer(targets, 0, measured);
        return targets;
    }

    private submitRecordedBatch(sequence: RecordedBatch) {
        this.assertReady();
        const samples = sequence.pending.length;
        const commands = this.device.createCommandEncoder();
        const inputs = sequence.pending.map(sample => assembleDrivingInput(sample.input, this.config));
        const pass = this.encodeForward(commands, this.recordedCurrent, inputs, { recordedPlan: true, spread: sequence.mode === 'qr-sac' });
        const motionRows = drivingMotionControlWeightRows(this.config);
        const targets = this.recordedTargets(sequence.pending, this.recordedCalibration!);
        const controlOutputGradient = this.scratch(this.training, 'recordedControlOutputGradient', samples * this.outputs * 4);
        const motionOutputGradient = this.scratch(this.training, 'recordedMotionOutputGradient', samples * motionRows * 4);
        const control = this.parameter('headGradient', this.outputWeights);
        const motion = this.recordedMotionParameter();
        this.dispatch(commands, 'recordedMotionGradient', [pass.recordedMotionOutputs!, targets,
            motionOutputGradient], Math.ceil(motionRows / 64), samples);
        commands.clearBuffer(controlOutputGradient);
        if (sequence.mode === 'recorded-imitation') {
            this.dispatch(commands, 'recordedImitationGradient', [pass.outputs, targets,
                this.recordedScales!, controlOutputGradient], Math.ceil(this.outputs / 64), samples);
        }
        const criticGradient = sequence.mode === 'qr-sac' ? this.qrGradients(commands, pass, sequence, targets, controlOutputGradient, inputs)
            : sequence.mode === 'iql' ? this.iqlGradients(commands, pass, sequence, targets, controlOutputGradient) : undefined;
        if (sequence.mode !== 'recorded-imitation' || sequence.trainEncoder) {
            const upstream = this.scratch(this.training, 'upstream', samples * this.hidden * 4);
            this.dispatch(commands, 'recordedPlanHiddenGradient', [control.weights, motion.weights,
                controlOutputGradient, motionOutputGradient, upstream], Math.ceil(this.hidden / 64), samples);
            if (criticGradient) this.dispatch(commands, criticGradient.shader,
                [criticGradient.critics, criticGradient.deltas, upstream], Math.ceil(this.hidden / 64), samples);
            if (sequence.mode === 'qr-sac') this.accumulateSpreadGradient(commands, pass, upstream);
            this.accumulateEncoderGradient(commands, pass, upstream);
        }
        this.accumulateHeadGradient(commands, pass, controlOutputGradient, control.gradient);
        this.accumulateHeadGradient(commands, pass, motionOutputGradient, motion.gradient);
        this.device.queue.submit([commands.finish()]);
        sequence.samples += samples;
        sequence.pending.length = 0;
    }

    private copyRecordedStates(commands: GPUCommandEncoder, states: GPUBuffer, ...passes: GpuPolicyPass[]) {
        const bytes = this.hidden * 4;
        passes.forEach((pass, slot) => pass.lengths.forEach((length, i) => {
            const base = i * (this.times.length + 1);
            commands.copyBufferToBuffer(pass.states, (base + length) * drivingGruStateWidth * bytes,
                states, (passes.length * i + slot) * bytes, bytes);
        }));
    }

    private packRecordedReturns(stride: number, pending: readonly RecordedRewardedTransition[]) {
        const data = new Float32Array(pending.length * stride);
        pending.forEach(({ reward, stepRewards, stepDiscounts }, index) => {
            const start = index * stride;
            // Each head gets [reward, discount]. Only interior steps have a successor.
            data[start] = reward;
            stepRewards.forEach((r, step) => {
                data[start + 2 + step * 2] = r;
                if (step + 1 < stepRewards.length) data[start + 3 + step * 2] = stepDiscounts[step];
            });
        });
        return data;
    }

    private planCostInputs(pending: readonly RecordedRewardedTransition[]) {
        if (!this.costTiming) {
            const intervals = this.config.actions.planTimesSeconds.map((time, i, times) => planCostTiming(this.config, time, times[i - 1]));
            this.costTiming = { intervals, buffer: this.upload(intervals.flatMap(({ elapsedMs, factor }) => [elapsedMs, factor])) };
        }
        const { intervals, buffer } = this.costTiming;
        // Match CostOrigin in both actor shaders. Unmeasured steps stay zero.
        const stride = 4 + intervals.length;
        const overlapRate = steeringPedalRate(this.config.aggression);
        const data = new Float32Array(stride * pending.length);
        pending.forEach(({ input, plan }, index) => {
            const origin = drivingPlanOrigin(this.config, input.features);
            const start = stride * index;
            data.set([origin?.pedal ?? 0, origin?.steering ?? 0, plan.length, overlapRate], start);
            plan.forEach(({ measuredGear }, i) => {
                const { elapsedMs, factor } = intervals[i];
                data[start + 4 + i] = factor * highGearReverseCost(measuredGear ?? origin?.gear, elapsedMs);
            });
        });
        const origins = this.scratch(this.training, 'planCostOrigins', data.byteLength);
        this.device.queue.writeBuffer(origins, 0, data);
        return [origins, buffer];
    }

    private iqlGradients(commands: GPUCommandEncoder, pass: GpuPolicyPass,
        { iql, pending }: Extract<GradientBatch, { mode: 'iql' }>, measured: GPUBuffer, control: GPUBuffer) {
        const { online, targets } = iql;
        const steps = this.config.actions.planTimesSeconds.length, heads = 1 + steps, samples = pending.length;
        const buffer = (name: string, count: number) => this.scratch(this.training, name, samples * count * 4);
        const states = buffer('iqlStates', this.hidden);
        const policy = buffer('iqlPolicyPlan', steps * 4);
        const hidden = buffer('iqlHidden', iqlHiddenFloats(this.config));
        const values = buffer('iqlValues', 7 * heads);
        const errors = buffer('iqlErrors', 5 * heads);
        const deltas = buffer('iqlDeltas', 5 * heads * this.hidden);
        const transition = buffer('iqlTransition', 2 * heads);
        this.device.queue.writeBuffer(transition, 0, this.packRecordedReturns(2 * heads, pending));
        this.copyRecordedStates(commands, states, pass);
        this.dispatch(commands, 'iqlPolicyPlan', [pass.outputs, measured, policy], Math.ceil(steps / 64), samples);
        this.dispatch(commands, 'iqlHidden', [online, targets, states, measured, policy, hidden], Math.ceil(7 * this.hidden / 64), samples);
        this.dispatch(commands, 'iqlValues', [online, targets, hidden, values], Math.ceil(7 * heads / 64), samples);
        this.dispatch(commands, 'iqlLoss', [values, transition, measured, errors], Math.ceil(heads / 64), samples);
        this.dispatch(commands, 'iqlDeltas', [online, hidden, errors, deltas], Math.ceil(5 * this.hidden / 64), samples);
        this.dispatch(commands, 'iqlCriticGradient', [states, measured, hidden, errors, deltas,
            this.parameter('iqlCriticGradient', online).gradient, pass.count], Math.ceil(online.size / (64 * 4)));
        this.dispatch(commands, 'iqlActorGradient', [online, policy, deltas, control, ...this.planCostInputs(pending)], Math.ceil(steps / 64), samples);
        return { critics: online, deltas, shader: 'iqlEncoderGradient' };
    }

    private qrGradients(commands: GPUCommandEncoder, pass: GpuPolicyPass,
        { critics, targets, pending }: Extract<GradientBatch, { mode: 'qr-sac' }>, measured: GPUBuffer, control: GPUBuffer,
        inputs: AssembledInput[]) {
        const steps = this.config.actions.planTimesSeconds.length, samples = pending.length;
        const heads = steps + 1, units = this.hidden + steps * drivingQrStepUnits(this.config);
        const buffer = (name: string, count: number) => this.scratch(this.training, name, samples * count * 4);
        const states = buffer('qrStates', this.hidden * 2);
        const plans = buffer('qrPlans', steps * QR_SAMPLE_FLOATS * 2);
        const hidden = buffer('qrHidden', 6 * units);
        const values = buffer('qrValues', heads * 6 * DRIVING_QR_QUANTILES);
        const errors = buffer('qrErrors', heads * (2 * DRIVING_QR_QUANTILES + 2));
        const deltas = buffer('qrDeltas', 3 * units);
        const stride = 2 * heads + 3 * steps;
        const data = this.packRecordedReturns(stride, pending);
        for (let index = 0; index < samples; index++) {
            const start = index * stride + 2 * heads;
            for (let step = 0; step < pending[index].plan.length; step++) {
                const [a, b] = drivingPolicyNoise(this.random);
                data.set([a, b, this.random()], start + step * 3);
            }
        }
        const transition = buffer('qrTransition', stride);
        this.device.queue.writeBuffer(transition, 0, data);
        // Interior steps use the target encoder on the same observation and replay prefix.
        const origin = pending.some(sample => sample.plan.length > 1)
            ? this.encodeForward(commands, this.recordedOriginTarget, inputs, { target: true }, pass) : pass;
        this.copyRecordedStates(commands, states, pass, origin);
        this.dispatch(commands, 'qrSample', [pass.outputs, pass.logStds!, measured, transition, plans], 1, samples);
        this.dispatch(commands, 'qrHidden', [critics, targets, states, plans, hidden], Math.ceil(6 * units / 64), samples);
        this.dispatch(commands, 'qrValues', [critics, targets, hidden, values], Math.ceil(heads * 6 * DRIVING_QR_QUANTILES / 64), samples);
        this.dispatch(commands, 'qrLoss', [values, plans, transition, errors, measured], heads, samples);
        this.dispatch(commands, 'qrDeltas', [critics, hidden, errors, deltas, measured], Math.ceil(3 * units / 64), samples);
        // Each network owns one dispatch row. Larger networks loop over additional tiles.
        this.dispatch(commands, 'qrCriticGradient', [states, plans, hidden, errors, deltas,
            this.parameter('qrCriticGradient', critics).gradient, pass.count], Math.ceil(critics.size / (64 * 4 * 2 * heads)), 2 * heads);
        // Keep the spread gradient paired with this sample's recurrent state.
        const spread = buffer('logStdGradient', steps * DRIVING_ANALOG_AXES);
        this.dispatch(commands, 'qrActorGradient', [critics, plans, errors, deltas, control, spread, ...this.planCostInputs(pending)], 1, samples);
        return { critics, deltas, shader: 'qrEncoderGradient' };
    }

    learnTransition(pass: GpuPolicyPass, next: DrivingPolicyInput, target: SacTransitionTarget) {
        this.assertReady();
        if (this.sequence && this.sequence.mode !== 'live') throw new Error('Recorded training batches require recorded action targets.');
        this.learnSacTransition(pass, next, target);
    }

    private writePlanStateTarget(planStates: readonly DrivingPlanStateTarget[] | undefined, weight: number) {
        if (!planStates?.length) return undefined;
        const values = new Float32Array(this.config.actions.planTimesSeconds.length * drivingPlanStateTargetStride);
        for (const state of planStates) {
            values.set([weight, ...encodeDrivingPlanState(this.config, state)], state.step * drivingPlanStateTargetStride);
        }
        const buffer = this.scratch(this.training, 'planStateTarget', values.byteLength);
        this.device.queue.writeBuffer(buffer, 0, values);
        return buffer;
    }

    private learnSacTransition(pass: GpuPolicyPass, next: DrivingPolicyInput, target: SacTransitionTarget) {
        if (pass.released) throw new Error('The GPU training sample was already released.');
        const actions = target.actions.filter(({ weight, gearWeight = weight }) => weight > 0 || gearWeight > 0);
        const planStates = this.config.learning.demonstrationRate ? target.planStates : undefined;
        if (!actions.length && !planStates?.length) return;
        const localSequence = !this.sequence;
        if (localSequence) this.beginSequence();
        let commit = false;
        let nextPolicy: GpuPolicyPass | undefined, nextTarget: GpuPolicyPass | undefined;
        try {
            if (actions.length && !target.terminal) {
                nextPolicy = this.forwardPass(next);
                nextTarget = this.forwardPass(next, { target: true });
            }
            const analogWeight = actions.reduce((sum, { weight }) => sum + weight, 0);
            const weightSum = analogWeight || actions.reduce((sum, { weight, gearWeight = weight }) => sum + gearWeight, 0);
            const sampleWeight = target.sampleWeight ?? 1;
            const commandGears = actions.find(({ weight, gearWeight = weight }) => gearWeight > 0)?.gears;
            const transitions = actions.map(({ step, weight, gearWeight = weight, action, gears }, index) => {
                const samplingGears = commandGears ?? gears;
                const criticShare = (analogWeight ? weight : gearWeight) / weightSum;
                const data = new Float32Array([target.reward, target.elapsedSeconds, Number(target.terminal), 0,
                    weight * sampleWeight, gearWeight * sampleWeight, criticShare * sampleWeight,
                    drivingGearIndex(samplingGears.max) + 1, drivingGearIndex(target.nextGears.max) + 1,
                    action.pedal, action.steering, drivingGearIndex(action.gear),
                    ...drivingPolicyNoise(this.random), ...drivingPolicyNoise(this.random)]);
                const values = this.scratch(this.training, `sacTransition${index}`, data.byteLength);
                this.device.queue.writeBuffer(values, 0, data);
                return { values, step, gears };
            });
            const features = this.scratch(this.training, 'sacFeatures', this.hidden * 2 * 4);
            if (transitions.length) this.update(pass, (commands, outputGradient, criticHidden) => {
                const stateBytes = this.hidden * 4, stateStride = drivingGruStateWidth * stateBytes;
                commands.copyBufferToBuffer(pass.states, pass.steps * stateStride, features, 0, stateBytes);
                const endpoint = nextTarget ?? pass;
                commands.copyBufferToBuffer(endpoint.states, endpoint.steps * stateStride, features, stateBytes, stateBytes);
                for (const { values } of transitions) {
                    this.sacGradients(commands, pass, features, values, outputGradient, criticHidden, nextPolicy);
                }
            });
            if (nextPolicy) { this.release(nextPolicy); nextPolicy = undefined; }
            if (nextTarget) { this.release(nextTarget); nextTarget = undefined; }
            const future = transitions.filter(({ step }) => step > 0);
            if (future.length || planStates?.length) {
                // Sample each credited head from its original plan input. Score its actions
                // with the critics at the state reached when that step controlled the car.
                const origin = target.originInput ? this.forwardPass(target.originInput) : pass;
                try {
                    for (const { values, step, gears } of future) {
                        this.device.queue.writeBuffer(values, 3 * 4, new Float32Array([step]));
                        this.device.queue.writeBuffer(values, sacCurrentGearLimitOffset * 4, new Float32Array([drivingGearIndex(gears.max) + 1]));
                    }
                    // Measured motion trains its own heads at the original plan input, not the execution state.
                    const stateTarget = this.writePlanStateTarget(planStates, sampleWeight);
                    this.update(origin, (commands, outputGradient) => {
                        for (const { values } of future) this.sacGradients(commands, origin, features, values, outputGradient);
                        if (stateTarget) this.dispatch(commands, 'planStateGradient', [origin.outputs, stateTarget, outputGradient], Math.ceil(this.outputs / 64));
                    }, !transitions.length);
                } finally { if (origin !== pass) this.release(origin); }
            }
            commit = true;
        } finally {
            if (nextPolicy) this.release(nextPolicy);
            if (nextTarget) this.release(nextTarget);
            if (localSequence) this.endSequence(commit);
        }
    }

    private sacGradients(commands: GPUCommandEncoder, actor: GpuPolicyPass, features: GPUBuffer, transition: GPUBuffer,
        outputGradient: GPUBuffer, criticHidden?: GPUBuffer, nextPolicy?: GpuPolicyPass) {
        const buffer = (name: string, size: number) => this.scratch(this.training, name, size);
        const currentEvaluations = 2 * (1 + DRIVING_GEAR_COUNT);
        const allEvaluations = currentEvaluations + 2 * DRIVING_GEAR_COUNT;
        const samples = buffer('sacSamples', 2 * sacPolicySampleFloats * 4);
        const activations = buffer('sacActivations', allEvaluations * this.hidden * 4);
        const values = buffer('sacValues', allEvaluations * 4), errors = buffer('sacErrors', 2 * 4);
        this.dispatch(commands, 'sacSample', [actor.outputs, nextPolicy?.outputs ?? actor.outputs, actor.logStds!, transition, samples,
            (nextPolicy ?? actor).logStds!], criticHidden ? 2 : 1);
        this.dispatch(commands, 'sacCriticForward', [this.criticWeights, this.targetCriticWeights, features, transition, samples, activations, values],
            criticHidden ? allEvaluations : currentEvaluations);
        this.dispatch(commands, 'sacLoss', [transition, samples, values, errors, outputGradient,
            buffer('logStdGradient', actor.logStds!.size), this.criticWeights, activations], 1);
        if (criticHidden) {
            this.sacCriticWeightGradient(commands, features, transition, activations, errors);
            this.dispatch(commands, 'sacCriticHiddenGradient', [this.criticWeights, activations, errors, criticHidden], Math.ceil(this.hidden / 64));
        }
    }

    private sacCriticWeightGradient(commands: GPUCommandEncoder, features: GPUBuffer, transition: GPUBuffer,
        activations: GPUBuffer, errors: GPUBuffer) {
        const gradient = this.scratch(this.training, 'criticGradient', this.criticWeights.size);
        this.dispatch(commands, 'sacCriticWeightGradient', [this.criticWeights, features, transition, activations, errors, gradient],
            Math.ceil(this.criticWeights.size / (4 * 64)));
    }

    private update(pass: GpuPolicyPass,
        sac: (commands: GPUCommandEncoder, outputGradient: GPUBuffer, criticHidden: GPUBuffer) => void, countSample = true) {
        this.assertReady();
        if (pass.released) throw new Error('The GPU training sample was already released.');
        // This method encodes and submits synchronously. Later writes/clears on
        // the same queue execute after this update, even while it is in flight.
        const buffer = (name: string, size: number) => this.scratch(this.training, name, size);
        const commands = this.device.createCommandEncoder(), outputGradient = buffer('outputGradient', this.outputs * 4);
        const upstream = buffer('upstream', this.hidden * 4);
        if (!this.sequence) this.liveParameters().forEach(({ gradient }) => commands.clearBuffer(gradient));
        const criticHidden = buffer('criticHidden', this.hidden * 4);
        commands.clearBuffer(outputGradient);
        commands.clearBuffer(buffer('logStdGradient', pass.logStds!.size));
        commands.clearBuffer(criticHidden);
        sac(commands, outputGradient, criticHidden);
        this.dispatch(commands, 'hiddenGradient', [this.outputWeights, outputGradient, upstream], Math.ceil(this.hidden / 64));
        this.dispatch(commands, 'sacAddHidden', [criticHidden, upstream], Math.ceil(this.hidden / 64));
        this.accumulateSpreadGradient(commands, pass, upstream);
        this.accumulateEncoderGradient(commands, pass, upstream);
        this.accumulateHeadGradient(commands, pass, outputGradient, buffer('headGradient', this.outputWeights.size));
        if (this.sequence) { if (countSample) this.sequence.samples++; }
        else this.updateTargets(commands, this.applyGradients(commands, this.liveParameters(), 1),
            this.criticWeights, this.targetCriticWeights);
        this.device.queue.submit([commands.finish()]);
    }

    private accumulateSpreadGradient(commands: GPUCommandEncoder, pass: GpuPolicyPass, upstream: GPUBuffer) {
        const gradient = this.scratch(this.training, 'logStdGradient', pass.logStds!.size);
        this.dispatch(commands, 'sacSpreadBackward', [this.logStdWeights, pass.logStds!, gradient, upstream], 1, pass.lengths.length);
        this.accumulateHeadGradient(commands, pass, gradient, this.spreadParameter().gradient);
    }

    private accumulateEncoderGradient(commands: GPUCommandEncoder, pass: GpuPolicyPass, upstream: GPUBuffer) {
        const samples = pass.lengths.length;
        const buffer = (name: string, size: number) => this.scratch(this.training, name, size);
        const deltas = buffer('deltas', samples * this.times.length * drivingGruDeltaWidth * this.hidden * 4);
        const reductions: [GPUBuffer, GPUBuffer][] = [];
        const normPartials = (name: string, weights: GPUBuffer) => {
            const gradient = buffer(name, weights.size);
            if (samples === 1) return gradient;
            const partials = buffer(name + 'Partials', samples * weights.size);
            commands.clearBuffer(partials);
            reductions.push([partials, gradient]);
            return partials;
        };
        const normWeights = this.gruNormWeights;
        const normGradient = normWeights && normPartials('gruNormGradient', normWeights);
        const cameraNormGradient = this.cameraNormWeights && normPartials('cameraNormGradient', this.cameraNormWeights);
        const convolutionGradient = buffer('convolutionGradient', this.cameraConvolutionWeights.size);
        const convolutionDelta = buffer('convolutionDelta', samples * DRIVING_CAMERA_CONV_OUTPUTS * 4);
        const projectionGradient = buffer('projectionGradient', this.cameraProjectionWeights.size);
        const projectionDelta = buffer('projectionDelta', samples * this.cameraInputs * 4);
        const hiddenGroups = Math.ceil(this.hidden / 64);
        for (let t = pass.steps - 1; t >= 0; t--) {
            const time = this.times[t];
            const normBuffers = normWeights && normGradient && [pass.gateCache!, normWeights, deltas, time, normGradient];
            this.dispatch(commands, 'gateGradient', [pass.states, upstream, deltas, time, pass.count], hiddenGroups, samples);
            if (normBuffers) this.dispatch(commands, 'candidateNormBackward', normBuffers, 1, samples);
            this.dispatch(commands, 'resetGradient', [pass.states, deltas, time], hiddenGroups, samples);
            if (normBuffers) this.dispatch(commands, 'gateNormBackward', normBuffers, 2, samples);
            if (t > 0) this.dispatch(commands, 'recurrentGradient', [this.gruWeights, deltas, upstream, time], hiddenGroups, samples);
        }
        for (const { offset, projection } of pass.vision) {
            this.dispatch(commands, 'cameraGradient', [this.gruWeights, deltas, offset, projectionDelta],
                Math.ceil(this.cameraInputs / 64), samples);
            if (cameraNormGradient && projection.normalizationCache) this.dispatch(commands, 'cameraNormalizeBackward',
                [projection.normalizationCache, this.cameraNormWeights!, projectionDelta, cameraNormGradient], 1, samples);
            this.dispatch(commands, 'cameraProjectionWeightGradient', [projection.encoded, projectionDelta, projectionGradient, pass.count],
                Math.ceil(projectionGradient.size / (4 * 64)));
            this.dispatch(commands, 'cameraConvolutionDelta',
                [this.cameraProjectionWeights, projectionDelta, projection.encoded, convolutionDelta],
                Math.ceil(DRIVING_CAMERA_CONV_OUTPUTS / 64), samples);
            this.dispatch(commands, 'cameraConvolutionWeightGradient', [projection.input, convolutionDelta, convolutionGradient, pass.count],
                Math.ceil(convolutionGradient.size / (4 * 64)));
        }
        for (const [partials, gradient] of reductions) {
            this.dispatch(commands, 'reduceSampleGradients', [partials, gradient, pass.count], Math.ceil(gradient.size / (4 * 64)));
        }
        // History sums follow BPTT's chain rule. Replay samples accumulate into
        // a mean gradient, clipped only when the entire batch is committed.
        this.dispatch(commands, 'gruWeightGradient', [buffer('gruGradient', this.gruWeights.size), pass.features, pass.states, deltas, pass.count],
            Math.ceil(this.gruWeights.size / (4 * 64)));
    }

    private accumulateHeadGradient(commands: GPUCommandEncoder, pass: GpuPolicyPass, outputGradient: GPUBuffer, gradient: GPUBuffer) {
        this.dispatch(commands, 'outputWeightGradient', [gradient, pass.states, outputGradient, pass.count],
            Math.ceil(gradient.size / (4 * 64)));
    }

    release(pass: GpuPolicyPass) {
        if (pass.released) return;
        pass.released = true;
        const workspace = this.passWorkspaces.get(pass);
        this.passWorkspaces.delete(pass);
        // A fresh pass object is issued for every lease, so a delayed duplicate
        // release cannot return a workspace that now belongs to another decision.
        if (workspace) this.recycle(workspace);
    }

    /** Bound queued work even during human driving, which has no control readback.
     * One completion wait per batch transfers no predictions or gradients. */
    async finishTraining() {
        this.assertReady();
        await this.device.queue.onSubmittedWorkDone();
        this.assertReady();
    }

    private async download(buffers: GPUBuffer[], pendingCommands?: GPUCommandEncoder, readBytes?: number) {
        this.assertReady();
        const capacity = buffers.reduce((total, buffer) => total + buffer.size, 0);
        const size = readBytes ?? capacity;
        const staging = this.readbacks.get(capacity) ?? this.buffer(capacity, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
        this.readbacks.delete(capacity);
        let reusable = false;
        try {
            const commands = pendingCommands ?? this.device.createCommandEncoder(); let offset = 0;
            for (const buffer of buffers) {
                const bytes = Math.min(buffer.size, size - offset);
                if (!bytes) break;
                commands.copyBufferToBuffer(buffer, 0, staging, offset, bytes);
                offset += bytes;
            }
            this.device.queue.submit([commands.finish()]);
            await staging.mapAsync(GPUMapMode.READ, 0, size);
            this.assertReady();
            const values = new Float32Array(staging.getMappedRange(0, size), 0, size / 4).slice();
            staging.unmap();
            reusable = true;
            return values;
        } finally {
            // Pending/mapped readbacks are exclusive until copied and unmapped.
            // Keep one idle buffer per size; retire failed or excess readbacks.
            if (reusable && !this.disposed && !this.failure && !this.readbacks.has(capacity)) this.readbacks.set(capacity, staging);
            else this.destroy(staging);
        }
    }

    async weights(): Promise<PolicyWeights> {
        const target = this.targetEncoder;
        const recordedMotionWeights = this.recordedPlanTrained ? this.recordedMotionWeights : undefined;
        const iql = this.iql;
        const values = await this.download([this.cameraConvolutionWeights, this.cameraProjectionWeights, this.gruWeights, this.outputWeights,
            ...(this.cameraNormWeights ? [this.cameraNormWeights] : []), ...(this.gruNormWeights ? [this.gruNormWeights] : []),
            ...(this.motionControlWeights ? [this.motionControlWeights] : []), ...(recordedMotionWeights ? [recordedMotionWeights] : []),
            ...(iql ? [iql.online, iql.targets] : []), this.logStdWeights, this.criticWeights, this.targetCriticWeights,
            target.cameraConvolutionWeights, target.cameraProjectionWeights, target.gruWeights,
            ...(target.cameraNormWeights ? [target.cameraNormWeights] : []), ...(target.gruNormWeights ? [target.gruNormWeights] : [])]);
        if (!values.every(Number.isFinite)) throw new Error('Invalid GPU model weights; the checkpoint was not saved.');
        let offset = 0;
        const matrix = (rows: number, columns: number, limit = this.config.learning.weightLimit) => Array.from({ length: rows }, () => {
            const row = Array.from(values.subarray(offset, offset + columns), (value) => Math.max(-limit, Math.min(limit, value)));
            offset += columns; return row;
        });
        const convolutionColumns = drivingCameraConvInputs(this.config.segmentationLabels.length) + 1;
        const encoder = { cameraConvolutionWeights: matrix(DRIVING_CAMERA_FILTERS, convolutionColumns),
            cameraProjectionWeights: matrix(this.cameraInputs, DRIVING_CAMERA_CONV_OUTPUTS + 1),
            gruWeights: matrix(DRIVING_GRU_GATES * this.hidden, this.inputs + this.hidden + 1),
            outputWeights: matrix(this.outputs, this.hidden + 1),
            ...(this.cameraNormWeights ? { cameraNormWeights: matrix(2, this.cameraInputs, Math.max(1, this.config.learning.weightLimit)) } : {}),
            ...(this.gruNormWeights ? { gruNormWeights: matrix(2, DRIVING_GRU_GATES * this.hidden, Math.max(1, this.config.learning.weightLimit)) } : {}) };
        const motionControlWeights = this.motionControlWeights
            ? matrix(drivingMotionControlWeightRows(this.config), drivingPlanControlCount(this.config)) : undefined;
        const recordedMotion = recordedMotionWeights ? matrix(drivingMotionControlWeightRows(this.config), this.hidden + 1) : undefined;
        const iqlSize = drivingIqlWeightCount(this.config);
        const iqlWeights = iql && { qWeights: matrix(2, iqlSize), valueWeights: matrix(1, iqlSize), targetQWeights: matrix(2, iqlSize) };
        const logStds: number[] = [];
        const limit = this.config.learning.weightLimit;
        const logStdWeights = Array.from({ length: this.config.actions.planTimesSeconds.length * DRIVING_ANALOG_AXES }, () => {
            // As with the other matrices, undo f32 rounding at a custom weight limit.
            const row = Array.from(values.subarray(offset, offset + this.hidden), value => Math.max(-limit, Math.min(limit, value)));
            offset += this.hidden;
            logStds.push(values[offset++]);
            return row;
        });
        const criticSize = this.criticWeights.size / 8;
        return { ...encoder, ...(motionControlWeights && { motionControlWeights }), ...(iqlWeights && { iql: iqlWeights }),
            ...(recordedMotion && this.recordedCalibration && {
                recordedMotionWeights: recordedMotion, recordedPlanCalibration: [...this.recordedCalibration] as const,
            }),
            sac: { logStds, ...(logStdWeights.some(row => row.some(value => value !== 0)) && { logStdWeights }),
                criticWeights: matrix(2, criticSize), targetCriticWeights: matrix(2, criticSize),
                targetEncoder: { cameraConvolutionWeights: matrix(DRIVING_CAMERA_FILTERS, convolutionColumns),
                    cameraProjectionWeights: matrix(this.cameraInputs, DRIVING_CAMERA_CONV_OUTPUTS + 1),
                    gruWeights: matrix(DRIVING_GRU_GATES * this.hidden, this.inputs + this.hidden + 1),
                    ...(target.cameraNormWeights ? { cameraNormWeights: matrix(2, this.cameraInputs, Math.max(1, limit)) } : {}),
                    ...(target.gruNormWeights ? { gruNormWeights: matrix(2, DRIVING_GRU_GATES * this.hidden, Math.max(1, limit)) } : {}) } } };
    }

    dispose() {
        if (this.disposed) return;
        this.disposed = true;
        this.buffers.forEach((buffer) => buffer.destroy()); this.buffers.clear();
        this.bindGroups.clear(); this.idlePasses = []; this.training.clear(); this.readbacks.clear();
        this.recordedCurrent.clear(); this.recordedOriginTarget.clear();
        this.passWorkspaces = new WeakMap();
        this.sequence = undefined;
        this.device.destroy();
    }
}
