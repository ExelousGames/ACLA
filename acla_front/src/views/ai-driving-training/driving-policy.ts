import { DrivingAction, DrivingObservation } from './driving-observation';
import { DrivingPolicyInput } from './driving-memory';
import { cloneConfig, DEFAULT_DRIVING_CONFIG, DRIVING_ANALOG_AXES, DRIVING_FORWARD_TARGET, DRIVING_GRU_GATES, DRIVING_MIN_GEAR, DrivingModelConfig, drivingCameraInputs, drivingExplorationSigmas, drivingFeatureEncoding, drivingGearFromIndex, drivingGearIndex, drivingObservationInputs, drivingPolicyInputs, isDrivingTargetGear, readDrivingConfig, recordedForecastTimes, validateDrivingConfig } from './driving-model-config';
import { DrivingExploration, DrivingExplorationSample, gearExplorationBucket } from './driving-exploration';
import { DrivingGpuModel, GpuPolicyPass } from './driving-gpu-model';
import { DrivingRolloutInterval, drivingSequenceTargets } from './driving-rollout';
import { DRIVING_CAMERA_CONV_OUTPUTS, drivingCameraConvInputs, DRIVING_CAMERA_FILTERS,
    sameDrivingVisionLabels, validDrivingVisionLabels } from './driving-vision-frame';
import { DrivingDynamicsModel, readDrivingDynamicsState, type DrivingDynamicsObservation, type DrivingDynamicsState,
    type DrivingDynamicsCommand, type DrivingMpcLimits } from './driving-mpc';
import { decodeDrivingPlanState, drivingPlanOutputCount, drivingPlanStepOutputCount, encodeDrivingPlanState,
    type DrivingPlanState } from './driving-plan-state';

type ObservationLayout = Pick<DrivingObservation, 'features' | 'featureEncoding'> & Partial<Pick<DrivingObservation, 'vision'>>;

/** Largest available direction: -1 for reverse only or 1 for both directions. */
export interface GearAvailability { max: number }
const allGears: GearAvailability = { max: DRIVING_FORWARD_TARGET };
const LIVE_REPLAY_SLICE_MS = 8;
export interface PlannedAction extends DrivingPlanState {
    timeSeconds: number;
    action: DrivingAction;
}
interface ActionDecision extends PlannedAction {
    means: number[];
    latent: number[];
    /** Sampling variances for exploration diagnostics. */
    variances?: number[];
    /** Categorical probabilities in direction order: reverse, then forward. */
    gearProbabilities: number[];
    gears: GearAvailability;
}
export interface PolicyDecision {
    gpu: GpuPolicyPass;
    input: DrivingPolicyInput;
    value: number;
    plan: ActionDecision[];
    /** Target for this plan's gear interval, measured from its first applied command. */
    explorationGearAt?: (elapsedSeconds: number) => number | undefined;
    /** The learned MPC model assessed this SAC plan. */
    mpcPlan?: true;
}
export interface DrivingPlanStateTarget extends DrivingPlanState {
    step: number;
}
export interface PlannedActionTarget extends DrivingPlanStateTarget {
    action: DrivingAction;
    gearWeight?: number;
}
export interface RecordedPlanTarget {
    input: DrivingPolicyInput;
    targets: PlannedActionTarget[];
}
interface RecordedCriticSample {
    input: DrivingPolicyInput;
    action: DrivingAction;
}
export interface RecordedCriticTransition extends RecordedCriticSample {
    reward: number;
    elapsedSeconds: number;
    /** Omitted at a recording boundary, where the target uses only the observed reward. */
    next?: RecordedCriticSample;
}
export interface DrivingDynamicsTransition {
    input: Pick<DrivingPolicyInput, 'features'>;
    action: DrivingAction;
    next: Pick<DrivingPolicyInput, 'features'>;
    reward: number;
    elapsedSeconds: number;
}
export interface DrivingDynamicsSequence extends Omit<DrivingDynamicsTransition, 'action'> {
    spans: readonly DrivingDynamicsCommand[];
    currentGear?: number;
    nextGear?: number;
}
export interface RecordedDynamicsTransition extends Omit<DrivingDynamicsTransition, 'input' | 'next'> {
    input: DrivingDynamicsObservation;
    next: DrivingDynamicsObservation;
}
export type DrivingImitationObjective = 'standard' | 'recorded';
export type DrivingTrainingTarget = 'standard' | 'dynamics-only';
export interface PlanStepCredit {
    step: number;
    weight: number;
    /** Interpolated analog endpoints can contribute without executing a gear choice. */
    gearWeight?: number;
    gear: number;
    gears: GearAvailability;
    action?: DrivingAction;
    appliedAt?: number;
}
export interface PolicyModelState {
    /** Game, car and map used when training started. */
    context: DrivingObservation['context'];
    inputs: number;
    steps: number;
    criticPretrainingSteps?: number;
    /** One row per filter, with input-channel-major kernel values followed by a bias. */
    cameraConvolutionWeights: number[][];
    cameraProjectionWeights: number[][];
    /** LayerNorm rows are [gain, bias] and are present when enabled. */
    cameraNormWeights?: number[][];
    gruNormWeights?: number[][];
    /** Update, reset and candidate rows, with input columns, recurrent columns and bias. */
    gruWeights: number[][];
    outputWeights: number[][];
    sac: DrivingSacWeights;
    dynamics?: DrivingDynamicsState;
}

export type DrivingEncoderWeights = Pick<PolicyModelState, 'cameraConvolutionWeights' | 'cameraProjectionWeights'
    | 'cameraNormWeights' | 'gruNormWeights' | 'gruWeights'>;
export interface DrivingSacWeights {
    /** Learned log spread at reference sigma 0.05; configured exploration scales it. */
    logStds: number[];
    criticWeights: number[][];
    targetCriticWeights: number[][];
    targetEncoder: DrivingEncoderWeights;
}

interface TrainingTransition {
    input: DrivingPolicyInput;
    originInput: DrivingPolicyInput;
    next: DrivingPolicyInput;
    reward: number;
    elapsedSeconds: number;
    terminal: boolean;
    nextGears: GearAvailability;
    actions: (PlanStepCredit & { action: DrivingAction })[];
    planStates?: readonly DrivingPlanStateTarget[];
}

type ReplayTransition = TrainingTransition & { appliedAt: number };

export interface DrivingTrainingDocument {
    format: 'kestrel-self-driving-model';
    algorithm: 'soft-actor-critic';
    configuration: DrivingModelConfig;
    model: PolicyModelState | null;
}
export interface PolicyCheckpoint extends DrivingTrainingDocument { model: PolicyModelState }
export type PolicyWeights = DrivingEncoderWeights & Pick<PolicyModelState, 'outputWeights' | 'sac'>;

export function emptyTrainingDocument(configuration = DEFAULT_DRIVING_CONFIG): DrivingTrainingDocument {
    return { format: 'kestrel-self-driving-model', algorithm: 'soft-actor-critic', configuration: cloneConfig(configuration), model: null };
}

export function readTrainingDocument(value: unknown): DrivingTrainingDocument {
    const data = value as DrivingTrainingDocument;
    if (!data || data.format !== 'kestrel-self-driving-model' || data.algorithm !== 'soft-actor-critic'
        || Object.keys(data).some((key) => !['format', 'algorithm', 'configuration', 'model'].includes(key))
        || !Object.prototype.hasOwnProperty.call(data, 'model')) throw new Error('Invalid or incompatible self-driving model checkpoint.');
    if (data.model !== null) return DrivingPolicy.restore(data).checkpoint();
    return emptyTrainingDocument(readDrivingConfig(data.configuration, { allowLegacyBlank: true }));
}

/** Hybrid SAC with Track Vision frame history and a signed pedal action plan. */
export class DrivingPolicy {
    private dynamics: DrivingDynamicsModel;
    private initialWeights?: PolicyWeights;
    private gpu?: DrivingGpuModel;
    private gpuInitialization?: Promise<void>;
    private gpuBatch?: Promise<void>;
    private disposed = false;
    private exploration: DrivingExploration;
    private explorationRevision = 0;
    private replayBuffer: ReplayTransition[] = [];
    private latestReplayActionAt = -Infinity;
    readonly inputs: number;
    steps = 0;
    criticPretrainingSteps = 0;
    get dynamicsTrainingSteps() { return this.dynamics.steps; }
    readonly configuration: DrivingModelConfig;
    private get actionOutputs() { return this.configuration.actions.outputs.length; }
    private get planStepOutputs() { return drivingPlanStepOutputCount(this.configuration); }
    private get criticOutput() { return drivingPlanOutputCount(this.configuration) - 1; }
    /** Execution offsets after live control takes over, not offsets from a recorded observation. */
    get planTimes() { return this.configuration.actions.planTimesSeconds; }
    /** Recorded targets begin after the input by the configured replay lead time. */
    readonly recordedForecastTimes: readonly number[];
    constructor(readonly context: DrivingObservation['context'], readonly observationInputs: number,
        private random: () => number = Math.random, configuration = DEFAULT_DRIVING_CONFIG, restoredWeights?: PolicyWeights,
        restoredDynamics?: DrivingDynamicsState) {
        validateDrivingConfig(configuration);
        this.configuration = cloneConfig(configuration);
        this.recordedForecastTimes = recordedForecastTimes(this.configuration);
        this.dynamics = new DrivingDynamicsModel(this.configuration, restoredDynamics);
        this.exploration = new DrivingExploration(this.configuration, () => this.random());
        this.context = { game: context.game, car: context.car, map: context.map };
        const inputs = this.inputs = drivingPolicyInputs(this.configuration);
        if (observationInputs !== drivingObservationInputs(this.configuration)
            || !Number.isSafeInteger(inputs) || inputs < 1) {
            throw new Error('The self-driving model input layout is too large or invalid.');
        }
        // A validated SAC checkpoint already includes online and target weights.
        // Avoid allocating and randomizing a second full model before restoring it.
        if (restoredWeights) { this.initialWeights = restoredWeights; return; }
        const units = configuration.network.hiddenUnits, limit = configuration.learning.weightLimit;
        // These SAC arrays only seed or restore the GPU model.
        const projected = drivingCameraInputs(configuration);
        const cameraConvolutionWeights = this.seedCameraConvolutions(configuration.segmentationLabels.length);
        const cameraProjectionWeights = this.seedVisualWeights(projected, DRIVING_CAMERA_CONV_OUTPUTS,
            Math.sqrt(6 / (DRIVING_CAMERA_CONV_OUTPUTS + projected)));
        const gruRows = DRIVING_GRU_GATES * units;
        const gruWeights = Array.from({ length: gruRows }, (_, row) =>
            Array.from({ length: inputs + units + 1 }, (_, column) => {
                const value = column === inputs + units ? Number(!configuration.network.gruLayerNorm && row < units)
                    : (random() * 2 - 1) / Math.sqrt(inputs + units);
                return Math.max(-limit, Math.min(limit, value));
            }));
        // Preserve the public scalar output as zero; SAC values live in private Q networks.
        const { criticOutput, planStepOutputs } = this;
        const outputWeights = Array.from({ length: criticOutput + 1 }, (_, i) => {
            const component = i % planStepOutputs;
            if (i === criticOutput || component >= this.actionOutputs) return Array(units + 1).fill(0);
            return Array.from({ length: units + 1 }, (_, j) => j === units ? configuration.network.initialActionBias[component]
                : (random() * 2 - 1) * configuration.network.initialOutputWeightScale);
        });
        const encoder: DrivingEncoderWeights = { cameraConvolutionWeights, cameraProjectionWeights, gruWeights };
        if (configuration.network.cameraLayerNorm) {
            encoder.cameraNormWeights = [Array(projected).fill(1), Array(projected).fill(0)];
        }
        if (configuration.network.gruLayerNorm) {
            encoder.gruNormWeights = [Array(gruRows).fill(1),
                Array.from({ length: gruRows }, (_, row) => Number(row < units))];
        }
        const columns = units + this.actionOutputs + 1;
        const criticWeights = Array.from({ length: 2 }, () => Array.from({ length: units * columns + units + 1 }, (_, i) =>
            i < units * columns && i % columns === columns - 1 || i === units * columns + units ? 0
                : Math.max(-limit, Math.min(limit, (random() * 2 - 1) / Math.sqrt(columns - 1)))));
        this.initialWeights = { ...encoder, outputWeights, sac: {
            logStds: new Array(this.planTimes.length * DRIVING_ANALOG_AXES).fill(Math.log(0.05)),
            criticWeights, targetCriticWeights: criticWeights.map((weights) => weights.slice()),
            targetEncoder: JSON.parse(JSON.stringify(encoder)),
        } };
    }

    private seedVisualWeights(rows: number, columns: number, scale: number): number[][] {
        const { weightLimit } = this.configuration.learning;
        return Array.from({ length: rows }, () => Array.from({ length: columns + 1 }, (_, column) => column === columns ? 0
            : Math.max(-weightLimit, Math.min(weightLimit, (this.random() * 2 - 1) * scale))));
    }

    private seedCameraConvolutions(classCount: number): number[][] {
        const inputs = drivingCameraConvInputs(classCount);
        return this.seedVisualWeights(DRIVING_CAMERA_FILTERS, inputs, Math.sqrt(3 / inputs));
    }

    /** Bind a fresh or dynamics-only policy to the model's ordered class names before camera training. */
    bindSegmentationLabels(labels: readonly string[]): void {
        if (!labels.length || !validDrivingVisionLabels(labels)) throw new Error('Invalid driving segmentation model labels.');
        if (this.disposed) throw new Error('The driving model has been released.');
        const existing = this.configuration.segmentationLabels;
        if (sameDrivingVisionLabels(existing, labels)) return;
        if (existing.length) throw new Error('Segmentation model labels differ from the saved driving model.');
        if (!this.initialWeights || this.gpuInitialization || this.steps || this.criticPretrainingSteps) {
            throw new Error('Segmentation model labels must be set before training the driving policy.');
        }
        const convolution = this.seedCameraConvolutions(labels.length);
        this.initialWeights.cameraConvolutionWeights = convolution;
        this.initialWeights.sac.targetEncoder.cameraConvolutionWeights = convolution.map((row) => row.slice());
        this.configuration.segmentationLabels = [...labels];
    }

    matches(observation: ObservationLayout): boolean {
        return this.inputMismatches(observation).length === 0;
    }

    inputMismatches(observation: ObservationLayout): string[] {
        const differences: string[] = [];
        // Game, car and map are observation features, not model compatibility constraints.
        if (this.observationInputs !== observation.features.length) {
            differences.push(`Input count: saved ${this.observationInputs}; live ${observation.features.length}.`);
        }
        if (observation.featureEncoding !== drivingFeatureEncoding(this.configuration)) {
            differences.push('Input encoding differs from the model JSON. Read live inputs using this model’s configuration.');
        }
        const { segmentationLabels } = this.configuration;
        if (observation.vision && segmentationLabels.length && !sameDrivingVisionLabels(segmentationLabels, observation.vision.classNames)) {
            differences.push('Segmentation model labels differ from the saved driving model.');
        }
        return differences;
    }

    /** SAC inference and learning require the hardware GPU. */
    initializeGpu(...samplingRandom: [random?: () => number]): Promise<void> {
        if (this.disposed) return Promise.reject(new Error('The driving model has been released.'));
        if (!this.gpuInitialization) this.gpuInitialization = DrivingGpuModel.create(this.configuration, this.checkpoint().model, ...samplingRandom).then((gpu) => {
            if (this.disposed) { gpu.dispose(); throw new Error('The driving model has been released.'); }
            this.gpu = gpu;
            this.initialWeights = undefined;
        }).catch((error) => { this.gpuInitialization = undefined; throw error; });
        return this.gpuInitialization;
    }

    async decideAsync(input: DrivingPolicyInput, explore: boolean, gears: GearAvailability = allGears,
        limits: Omit<DrivingMpcLimits, 'interpolate'> = {}): Promise<PolicyDecision> {
        if (!explore) this.resetExploration();
        const revision = this.explorationRevision;
        const gpu = this.requireGpu();
        const { pass, outputs, logStds } = await gpu.forward(input);
        try {
            const current = revision === this.explorationRevision;
            const { explorationMode, randomExplorationEnabled, gearExplorationUpdateHz } = this.configuration.learning;
            const useMpc = current && (!explore || explorationMode === 'mpc') && this.dynamics.ready;
            const samples = explore && current && explorationMode === 'random' && randomExplorationEnabled
                ? this.exploration.plan(input, Date.now()) : undefined;
            const gearTargets = new Map<number, number>();
            const plan = this.planTimes.map((timeSeconds, step) => this.actionDecision(
                outputs.slice(step * this.planStepOutputs, (step + 1) * this.planStepOutputs), timeSeconds,
                samples?.[step], logStds.slice(step * DRIVING_ANALOG_AXES, (step + 1) * DRIVING_ANALOG_AXES), gears, gearTargets));
            const decision: PolicyDecision = { input, gpu: pass, value: outputs[this.criticOutput], plan,
                explorationGearAt: samples ? (elapsed) => gearTargets.get(gearExplorationBucket(elapsed, gearExplorationUpdateHz)) : undefined };
            if (useMpc) {
                const active = () => !this.disposed && revision === this.explorationRevision;
                const actions = explore ? await this.dynamics.planTrainingAsync(input, plan, limits, active)
                    : this.dynamics.plan(input, plan, limits);
                if (active()) {
                    if (actions) decision.plan = plan.map((step, index) => ({ ...step, action: actions[index] ?? step.action }));
                    decision.mpcPlan = true;
                }
            }
            return decision;
        } catch (error) {
            gpu.release(pass);
            throw error;
        }
    }

    async predictRecordedPlanAsync(input: DrivingPolicyInput): Promise<PlannedAction[]> {
        await this.gpuBatch;
        const outputs = await this.requireGpu().predictRecorded(input);
        return this.recordedForecastTimes.map((timeSeconds, step) => {
            const offset = step * this.planStepOutputs;
            const gearLogits = Array.from(outputs.subarray(offset + DRIVING_ANALOG_AXES, offset + this.actionOutputs));
            return { timeSeconds,
                action: { pedal: Math.tanh(outputs[offset]), steering: Math.tanh(outputs[offset + 1]),
                    gear: this.chooseGear(this.gearProbabilities(gearLogits, allGears)) },
                ...decodeDrivingPlanState(this.configuration, outputs, offset + this.actionOutputs) };
        });
    }

    resetExploration() {
        this.explorationRevision++;
        this.exploration.reset();
    }

    private requireGpu(): DrivingGpuModel {
        if (this.disposed) throw new Error('The driving model has been released.');
        if (!this.gpu) throw new Error('Initialize the training GPU before prediction or learning.');
        return this.gpu;
    }

    releaseDecision(decision?: PolicyDecision) { if (decision?.gpu) this.gpu?.release(decision.gpu); }

    private actionDecision(outputs: number[], timeSeconds: number, exploration: DrivingExplorationSample | undefined,
        logStds: number[], gears: GearAvailability, gearTargets: Map<number, number>): ActionDecision {
        const means = outputs.slice(0, DRIVING_ANALOG_AXES);
        const initialSigmas = drivingExplorationSigmas(this.configuration);
        const sigmas = logStds.map((value, axis) => Math.exp(value) * initialSigmas[axis] / 0.05);
        const latent = means.map((mean, axis) => mean + (exploration ? sigmas[axis] * exploration.axes[axis] : 0));
        // The execution mask is also retained with the off-policy transition.
        const gearLogits = outputs.slice(DRIVING_ANALOG_AXES, this.actionOutputs);
        const gearProbabilities = this.gearProbabilities(gearLogits, gears);
        const heldGear = exploration ? gearTargets.get(exploration.gearBucket) : undefined;
        const gear = heldGear ?? this.chooseGear(gearProbabilities, exploration?.gear);
        if (exploration && heldGear === undefined) gearTargets.set(exploration.gearBucket, gear);
        const action = { pedal: Math.tanh(latent[0]), steering: Math.tanh(latent[1]), gear };
        return { timeSeconds, means, latent, variances: sigmas.map((sigma, axis) => sigma * sigma
            * (exploration ? exploration.variances[axis] / initialSigmas[axis] ** 2 : 1)),
            gearProbabilities, gears: { ...gears }, action, ...decodeDrivingPlanState(this.configuration, outputs, this.actionOutputs) };
    }

    private chooseGear(probabilities: number[], draw?: number): number {
        if (draw === undefined) return drivingGearFromIndex(probabilities.indexOf(Math.max(...probabilities)));
        let cumulative = 0, gear = DRIVING_MIN_GEAR;
        for (let index = 0; index < probabilities.length; index++) {
            const probability = probabilities[index];
            cumulative += probability;
            if (probability > 0) gear = drivingGearFromIndex(index);
            if (draw < cumulative) break;
        }
        return gear;
    }

    private gearProbabilities(values: number[], gears: GearAvailability): number[] {
        const maxIndex = drivingGearIndex(gears.max);
        const logits = values.map((logit, i) => i <= maxIndex ? logit : -Infinity);
        const maximum = Math.max(...logits);
        // Concentrate exploration around the learned gear choice without changing its argmax.
        const weights = logits.map((logit) => Math.exp((logit - maximum) / this.configuration.learning.shiftTemperature));
        const total = weights.reduce((sum, weight) => sum + weight, 0);
        return weights.map((weight) => weight / total);
    }

    /** Re-encode replay data using current weights. Behavior actions train Q only;
     * the GPU samples the current actor independently for its SAC objective. */
    async learnAsync(decision: Pick<PolicyDecision, 'input' | 'plan'>, reward: number, next: DrivingPolicyInput, elapsedSeconds: number,
        credits: PlanStepCredit[], terminal = false, nextGears: GearAvailability = allGears, originInput = decision.input,
        sampleWeight = 1, planStates?: readonly DrivingPlanStateTarget[]): Promise<void> {
        const gpu = this.requireGpu();
        const transition = this.transition(decision, reward, next, elapsedSeconds, credits, terminal, nextGears, originInput, planStates);
        if (!transition.actions.length && !transition.planStates?.length) return;
        const pass = gpu.replay(transition.input);
        try {
            gpu.learnTransition(pass, next, { ...transition, sampleWeight });
        } finally { gpu.release(pass); }
        this.steps++;
    }

    private transition(decision: Pick<PolicyDecision, 'input' | 'plan'>, reward: number, next: DrivingPolicyInput, elapsedSeconds: number,
        credits: PlanStepCredit[], terminal: boolean, nextGears: GearAvailability, originInput = decision.input,
        planStates?: readonly DrivingPlanStateTarget[]): TrainingTransition {
        if (!Number.isFinite(reward) || !Number.isFinite(elapsedSeconds) || elapsedSeconds <= 0) throw new Error('Invalid training transition.');
        const actions = credits.map((credit) => {
            if (!Number.isFinite(credit.weight) || credit.weight < 0 || !Number.isFinite(credit.gearWeight ?? credit.weight)
                || (credit.gearWeight ?? credit.weight) < 0) throw new Error('Invalid training transition credit.');
            const source = credit.action ?? decision.plan[credit.step]?.action;
            if (!source) throw new Error('Missing executed training action.');
            return { ...credit, gears: { ...credit.gears }, action: { ...source, gear: credit.gear } };
        });
        for (const { step, action } of actions) {
            this.validatePlanStep(step);
            this.validateAction(action);
        }
        const motion = planStates?.map((state): DrivingPlanStateTarget => {
            this.validatePlanStep(state.step);
            this.validatePlanState(state);
            return { ...state, localVelocity: [...state.localVelocity] };
        });
        return { input: decision.input, originInput, next, reward, elapsedSeconds, actions, terminal, nextGears: { ...nextGears },
            ...(motion?.length && { planStates: motion }) };
    }

    /** Bounded off-policy replay stores multi-step returns with CPU observations
     * and executed controls, without retaining behavior activations. */
    async learnSequenceAsync(sequence: DrivingRolloutInterval[], next: DrivingPolicyInput, active = () => true): Promise<void> {
        const startedAt = performance.now();
        const gpu = this.requireGpu(), steps = this.steps;
        const targets = drivingSequenceTargets(sequence, this.configuration.learning, next);
        if (!targets.length || !active()) return;
        const incoming = targets.flatMap((target) => {
            const endpoint = target.next ?? (target.terminal ? target.input : undefined);
            if (!endpoint) return [];
            const transition = this.transition({ input: target.input, plan: target.decision.plan },
                target.reward, endpoint, target.elapsedSeconds, target.credits, target.terminal,
                target.nextGears ?? allGears, target.decision.input, target.planStates);
            return { ...transition, appliedAt: target.appliedAt };
        }).filter((target) => target.actions.length || target.planStates?.length);
        const replay = [...this.replayBuffer, ...incoming].slice(-this.configuration.learning.replayCapacity);
        // Consequences can arrive out of execution order. Keep the clock advancing across evictions.
        const newestActionAt = incoming.reduce((latest, { appliedAt }) => Math.max(latest, appliedAt), this.latestReplayActionAt);
        const halfLifeMs = this.configuration.learning.sequenceSeconds * 1000;
        const indices = replay.map((_, index) => index);
        const batch: ReplayTransition[] = [];
        while (indices.length && batch.length < this.configuration.learning.replayBatchSize) {
            const index = Math.min(indices.length - 1, Math.max(0, Math.floor(this.random() * indices.length)));
            batch.push(replay[indices.splice(index, 1)[0]]);
        }
        if (!batch.length) return;
        gpu.beginSequence(next);
        let sliceMs = performance.now() - startedAt;
        let commit = false;
        try {
            for (const target of batch) {
                // WebGPU command encoding is synchronous. Yield a task so the controller
                // can poll between replay samples without splitting the optimizer batch.
                if (sliceMs >= LIVE_REPLAY_SLICE_MS) {
                    await new Promise<void>((resolve) => setTimeout(resolve, 0));
                    sliceMs = 0;
                }
                if (!active()) return;
                const sampleStartedAt = performance.now();
                const sampleWeight = 0.5 ** ((newestActionAt - target.appliedAt) / halfLifeMs);
                const learning = this.learnAsync({ input: target.input, plan: [] }, target.reward, target.next, target.elapsedSeconds,
                    target.actions, target.terminal, target.nextGears, target.originInput, sampleWeight, target.planStates);
                sliceMs += performance.now() - sampleStartedAt;
                await learning;
            }
            commit = active();
        } finally {
            gpu.endSequence(commit);
            if (!commit) this.steps = steps;
            else {
                this.replayBuffer = replay;
                this.latestReplayActionAt = newestActionAt;
            }
        }
    }

    async learnDemonstrationAsync(input: DrivingPolicyInput, target: Omit<PlannedActionTarget, 'step'>,
        objective: DrivingImitationObjective = 'standard'): Promise<void> {
        await this.learnTargetsAsync(input, [{ ...target, step: 0 }], true, objective);
    }

    async learnRecordedPlanAsync(input: DrivingPolicyInput, targets: PlannedActionTarget[]): Promise<void> {
        await this.learnTargetsAsync(input, targets, true, 'recorded');
    }

    async learnRecordedBatchAsync(batch: readonly RecordedPlanTarget[], active: () => boolean): Promise<boolean> {
        if (!batch.length || !active()) return false;
        const gpu = this.requireGpu(), steps = this.steps;
        gpu.beginRecordedSequence();
        let commit = false;
        try {
            for (const { input, targets } of batch) {
                if (!active()) return false;
                await this.learnRecordedPlanAsync(input, targets);
            }
            if (!active()) return false;
            gpu.endSequence(true);
            commit = true;
            return true;
        } finally {
            if (!commit) {
                this.steps = steps;
                gpu.endSequence(false);
            }
        }
    }

    async pretrainRecordedCriticsAsync(batch: readonly RecordedCriticTransition[], active: () => boolean): Promise<boolean> {
        if (!batch.length || !active()) return false;
        if (!this.configuration.learning.criticRate) throw new Error('Set a positive critic learning rate before pretraining.');
        const steps = this.criticPretrainingSteps + batch.length;
        if (!Number.isSafeInteger(steps)) throw new Error('The critic pretraining step limit has been reached.');
        if (!this.applyRecordedTransitions(batch, active, 'critic')) return false;
        this.criticPretrainingSteps = steps;
        return true;
    }

    /** Replay human controls into the critics and improve the current actor from its own action samples. */
    async trainRecordedSacAsync(batch: readonly RecordedCriticTransition[], active: () => boolean): Promise<boolean> {
        if (!batch.length || !active()) return false;
        const { actorRate, criticRate } = this.configuration.learning;
        if (!actorRate || !criticRate) throw new Error('Set positive actor and critic learning rates before SAC training.');
        const steps = this.steps + batch.length;
        if (!Number.isSafeInteger(steps)) throw new Error('The SAC learning step limit has been reached.');
        if (!this.applyRecordedTransitions(batch, active, 'SAC')) return false;
        this.steps = steps;
        return true;
    }

    private applyRecordedTransitions(batch: readonly RecordedCriticTransition[], active: () => boolean, method: 'critic' | 'SAC') {
        const gpu = this.requireGpu();
        if (method === 'SAC') gpu.beginRecordedSacSequence();
        else gpu.beginRecordedCriticSequence();
        let commit = false;
        try {
            for (const transition of batch) {
                if (!active()) return false;
                const { action, next, reward, elapsedSeconds } = transition;
                if (!Number.isFinite(Math.fround(reward)) || !Number.isFinite(Math.fround(elapsedSeconds)) || Math.fround(elapsedSeconds) <= 0) {
                    throw new Error(`Invalid recorded ${method} transition.`);
                }
                this.validateAction(action);
                if (method === 'SAC') gpu.learnRecordedSacTransition(transition);
                else {
                    if (next) this.validateAction(next.action);
                    gpu.learnRecordedCriticTransition(transition);
                }
            }
            if (!active()) return false;
            gpu.endSequence(true);
            commit = true;
            return true;
        } finally {
            if (!commit) gpu.endSequence(false);
        }
    }

    observeDynamicsSequence({ input, spans, next, reward, elapsedSeconds, currentGear, nextGear }: DrivingDynamicsSequence): void {
        if (this.disposed) throw new Error('The driving model has been released.');
        if (!Number.isFinite(elapsedSeconds) || elapsedSeconds <= 0 || elapsedSeconds > this.configuration.runtime.maxTransitionSeconds) return;
        this.dynamics.observeCommands(input, spans, next, reward, currentGear, nextGear);
    }

    encodeDynamicsObservation(input: Pick<DrivingPolicyInput, 'features'>, gear?: number) { return this.dynamics.encode(input, gear); }

    async trainRecordedDynamicsAsync(batch: readonly RecordedDynamicsTransition[], active: () => boolean): Promise<boolean> {
        if (this.disposed) throw new Error('The driving model has been released.');
        if (!batch.length || !active()) return false;
        const updated = new DrivingDynamicsModel(this.configuration, this.dynamics.checkpoint());
        for (const { input, action, next, reward, elapsedSeconds } of batch) {
            if (!active()) return false;
            updated.observeEncoded(input, action, next, reward, elapsedSeconds);
        }
        if (!active()) return false;
        if (updated.steps !== this.dynamics.steps) this.dynamics = updated;
        return true;
    }

    async learnPlannedActionsAsync(input: DrivingPolicyInput, targets: PlannedActionTarget[],
        objective: DrivingImitationObjective = 'standard'): Promise<void> {
        await this.learnTargetsAsync(input, targets, false, objective);
    }

    private async learnTargetsAsync(input: DrivingPolicyInput, targets: PlannedActionTarget[], countStep: boolean,
        objective: DrivingImitationObjective = 'standard') {
        const gpu = this.requireGpu();
        if (!targets.length) return;
        this.validateTargets(targets);
        gpu.learnTargets(input, targets, objective);
        if (countStep) this.steps++;
    }

    private validateTargets(targets: PlannedActionTarget[]) {
        for (const target of targets) {
            this.validatePlanStep(target.step);
            this.validateAction(target.action);
            this.validatePlanState(target);
        }
    }

    private validatePlanStep(step: number) {
        if (!Number.isInteger(step) || step < 0 || step >= this.planTimes.length) throw new Error('Invalid action plan step.');
    }

    private validatePlanState(state: DrivingPlanState) {
        const { speedKmh, localVelocity } = state;
        if (!Number.isFinite(speedKmh) || speedKmh < 0 || !Array.isArray(localVelocity) || localVelocity.length !== 3
            || !Number.isFinite(localVelocity[0]) || !Number.isFinite(localVelocity[1]) || !Number.isFinite(localVelocity[2])
            || !encodeDrivingPlanState(this.configuration, state).every((value) => Number.isFinite(Math.fround(value)))) {
            throw new Error('Invalid action plan motion target.');
        }
    }

    private validateAction(action: DrivingAction) {
        if (![action.pedal, action.steering].every(Number.isFinite) || Math.abs(action.pedal) > 1
            || Math.abs(action.steering) > 1 || !isDrivingTargetGear(action.gear)) {
            throw new Error('Invalid demonstration action.');
        }
    }

    /** Keep a checkpoint from observing only part of a training batch. */
    async trainBatchAsync(train: () => Promise<void>, onSubmitted?: () => void): Promise<void> {
        const gpu = this.requireGpu();
        let finish!: () => void;
        this.gpuBatch = new Promise<void>((resolve) => { finish = resolve; });
        try {
            await train();
            onSubmitted?.();
            await gpu.finishTraining();
        }
        finally { this.gpuBatch = undefined; finish(); }
    }

    /** Explicit measurement only; optimizer diagnostics are not stored in checkpoints. */
    async trainingDiagnosticsAsync() {
        await this.gpuBatch;
        return this.gpu ? this.requireGpu().trainingDiagnostics() : undefined;
    }

    /** Serialize seed/restored weights before upload; trained weights require checkpointAsync. */
    checkpoint(): PolicyCheckpoint {
        if (!this.initialWeights) throw new Error('GPU checkpoints must be awaited.');
        return { ...emptyTrainingDocument(this.configuration), model: {
            context: { ...this.context }, inputs: this.inputs, steps: this.steps,
            ...(this.criticPretrainingSteps > 0 && { criticPretrainingSteps: this.criticPretrainingSteps }),
            ...(this.dynamicsTrainingSteps > 0 && { dynamics: this.dynamics.checkpoint() }),
            cameraConvolutionWeights: this.initialWeights.cameraConvolutionWeights.map((row) => row.slice()),
            cameraProjectionWeights: this.initialWeights.cameraProjectionWeights.map((row) => row.slice()),
            ...(this.initialWeights.cameraNormWeights && { cameraNormWeights: this.initialWeights.cameraNormWeights.map((row) => row.slice()) }),
            ...(this.initialWeights.gruNormWeights && { gruNormWeights: this.initialWeights.gruNormWeights.map((row) => row.slice()) }),
            gruWeights: this.initialWeights.gruWeights.map((row) => row.slice()), outputWeights: this.initialWeights.outputWeights.map((row) => row.slice()),
            sac: JSON.parse(JSON.stringify(this.initialWeights.sac)) } };
    }

    async checkpointAsync(): Promise<PolicyCheckpoint> {
        if (!this.gpu) return this.checkpoint();
        await this.gpuBatch;
        const { steps, criticPretrainingSteps } = this;
        const dynamics = this.dynamicsTrainingSteps > 0 ? this.dynamics.checkpoint() : undefined;
        const document = emptyTrainingDocument(this.configuration);
        const weights = await this.gpu.weights();
        return { ...document, model: { context: { ...this.context }, inputs: this.inputs, steps,
            ...(criticPretrainingSteps > 0 && { criticPretrainingSteps }), ...(dynamics && { dynamics }), ...weights } };
    }

    dispose() { this.disposed = true; this.resetExploration(); this.replayBuffer = []; this.gpu?.dispose(); }

    static restore(value: unknown, random = Math.random): DrivingPolicy {
        const document = value as PolicyCheckpoint;
        const invalid = () => { throw new Error('Invalid or incompatible self-driving model checkpoint.'); };
        if (!document || document.format !== 'kestrel-self-driving-model' || document.algorithm !== 'soft-actor-critic'
            || Object.keys(document).some((key) => !['format', 'algorithm', 'configuration', 'model'].includes(key))) return invalid();
        const config = readDrivingConfig(document.configuration), data = document.model;
        const matrix = (rows: unknown, height: number, width: number, limit = config.learning.weightLimit) => Array.isArray(rows) && rows.length === height
            && rows.every((row) => Array.isArray(row) && row.length === width && row.every((v) => typeof v === 'number' && Number.isFinite(v) && Math.abs(v) <= limit));
        const gruRows = DRIVING_GRU_GATES * config.network.hiddenUnits;
        const encoderKeys = ['cameraConvolutionWeights', 'cameraProjectionWeights', 'cameraNormWeights', 'gruNormWeights', 'gruWeights'];
        const validEncoder = (encoder: DrivingEncoderWeights) => encoder
            && matrix(encoder.cameraConvolutionWeights, DRIVING_CAMERA_FILTERS, drivingCameraConvInputs(config.segmentationLabels.length) + 1)
            && matrix(encoder.cameraProjectionWeights, drivingCameraInputs(config), DRIVING_CAMERA_CONV_OUTPUTS + 1)
            && matrix(encoder.gruWeights, gruRows, drivingPolicyInputs(config) + config.network.hiddenUnits + 1)
            && (config.network.cameraLayerNorm ? matrix(encoder.cameraNormWeights, 2, drivingCameraInputs(config), Math.max(1, config.learning.weightLimit)) : encoder.cameraNormWeights === undefined)
            && (config.network.gruLayerNorm ? matrix(encoder.gruNormWeights, 2, gruRows, Math.max(1, config.learning.weightLimit)) : encoder.gruNormWeights === undefined);
        const units = config.network.hiddenUnits, actionCount = config.actions.outputs.length;
        const criticSize = units * (units + actionCount + 1) + units + 1;
        if (!data || Object.keys(data).some((key) => !['context', 'inputs', 'steps', 'criticPretrainingSteps', 'outputWeights', 'sac', 'dynamics', ...encoderKeys].includes(key))
            || !Number.isInteger(data.inputs) || data.inputs < 1
            || !Number.isSafeInteger(data.steps) || data.steps < 0
            || (data.criticPretrainingSteps !== undefined && (!Number.isSafeInteger(data.criticPretrainingSteps) || data.criticPretrainingSteps < 0))
            || !data.context || !['game', 'car', 'map'].every((key) => typeof (data.context as any)[key] === 'string' && (data.context as any)[key].length > 0)
            || Object.keys(data.context).some((key) => !['game', 'car', 'map'].includes(key))
            || data.inputs !== drivingPolicyInputs(config)
            || !validEncoder(data)
            || !matrix(data.outputWeights, drivingPlanOutputCount(config), units + 1)
            || !data.sac || Object.keys(data.sac).some((key) => !['logStds', 'criticWeights', 'targetCriticWeights', 'targetEncoder'].includes(key))
            || !Array.isArray(data.sac.logStds) || data.sac.logStds.length !== config.actions.planTimesSeconds.length * DRIVING_ANALOG_AXES
            || !data.sac.logStds.every((v) => typeof v === 'number' && Number.isFinite(v) && v >= -7 && v <= 1)
            || !matrix(data.sac.criticWeights, 2, criticSize) || !matrix(data.sac.targetCriticWeights, 2, criticSize)
            || !validEncoder(data.sac.targetEncoder)
            || Object.keys(data.sac.targetEncoder).some((key) => !encoderKeys.includes(key))) return invalid();
        const dynamics = data.dynamics === undefined ? undefined : readDrivingDynamicsState(data.dynamics, config);
        const policy = new DrivingPolicy(data.context, drivingObservationInputs(config), random, config, {
            cameraConvolutionWeights: data.cameraConvolutionWeights.map((row) => row.slice()),
            cameraProjectionWeights: data.cameraProjectionWeights.map((row) => row.slice()),
            ...(data.cameraNormWeights && { cameraNormWeights: data.cameraNormWeights.map((row) => row.slice()) }),
            ...(data.gruNormWeights && { gruNormWeights: data.gruNormWeights.map((row) => row.slice()) }),
            gruWeights: data.gruWeights.map((row) => row.slice()),
            outputWeights: data.outputWeights.map((row) => row.slice()),
            sac: JSON.parse(JSON.stringify(data.sac)),
        }, dynamics);
        policy.steps = data.steps;
        policy.criticPretrainingSteps = data.criticPretrainingSteps ?? 0;
        return policy;
    }
}
