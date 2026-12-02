import { DrivingAction, DrivingObservation } from './driving-observation';
import { DrivingPolicyInput } from './driving-memory';
import { cloneConfig, DEFAULT_DRIVING_CONFIG, DRIVING_ANALOG_AXES, DRIVING_GRU_GATES, DRIVING_MAX_GEAR, DRIVING_MIN_GEAR, DrivingModelConfig, drivingCameraInputs, drivingCameraLayers, drivingCameraPooledInputs, drivingExplorationSigmas, drivingFeatureEncoding, drivingGearFromIndex, drivingGearIndex, drivingObservationInputs, drivingPolicyInputs, isDrivingGear, readDrivingConfig, validateDrivingConfig } from './driving-model-config';
import { DrivingExploration, DrivingExplorationSample, gearExplorationBucket } from './driving-exploration';
import { DrivingGpuModel, GpuPolicyPass } from './driving-gpu-model';
import { DrivingRolloutInterval, drivingSequenceTargets } from './driving-rollout';
import type { PolicyCameraImage } from 'views/live-session/live-session-recording/policy-camera';
import type { DrivingCameraInspection } from './driving-camera-inspection';
import { DrivingDynamicsModel, readDrivingDynamicsState, type DrivingDynamicsObservation, type DrivingDynamicsState,
    type DrivingDynamicsCommand, type DrivingMpcLimits } from './driving-mpc';

/** Largest allowed target gear; reverse and neutral remain available below a forward cap. */
export interface GearAvailability { max: number }
const allGears: GearAvailability = { max: DRIVING_MAX_GEAR };
export interface PlannedAction {
    timeSeconds: number;
    action: DrivingAction;
}
interface ActionDecision extends PlannedAction {
    means: number[];
    latent: number[];
    /** Sampling variances for exploration diagnostics. */
    variances?: number[];
    /** Categorical probabilities in gear order: reverse, neutral, then the forward gears. */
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
export interface PlannedActionTarget {
    step: number;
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
    /** Creation context retained for checkpoint compatibility; not a restriction on live inputs. */
    context: DrivingObservation['context'];
    inputs: number;
    steps: number;
    criticPretrainingSteps?: number;
    cameraWeights: number[][][];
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

export type DrivingEncoderWeights = Pick<PolicyModelState, 'cameraWeights' | 'cameraProjectionWeights'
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
}

type ReplayTransition = TrainingTransition & { appliedAt: number };

export interface DrivingTrainingDocument {
    format: 'kestrel-self-driving-model';
    algorithm: 'soft-actor-critic';
    configuration: DrivingModelConfig;
    model: PolicyModelState | null;
}
export interface PolicyCheckpoint extends DrivingTrainingDocument { model: PolicyModelState }
export type PolicyWeights = Pick<PolicyModelState, 'cameraWeights' | 'cameraProjectionWeights' | 'cameraNormWeights'
    | 'gruNormWeights' | 'gruWeights' | 'outputWeights' | 'sac'>;

export function emptyTrainingDocument(configuration = DEFAULT_DRIVING_CONFIG): DrivingTrainingDocument {
    return { format: 'kestrel-self-driving-model', algorithm: 'soft-actor-critic', configuration: cloneConfig(configuration), model: null };
}

export function readTrainingDocument(value: unknown): DrivingTrainingDocument {
    const data = value as DrivingTrainingDocument;
    if (!data || data.format !== 'kestrel-self-driving-model' || data.algorithm !== 'soft-actor-critic'
        || Object.keys(data).some((key) => !['format', 'algorithm', 'configuration', 'model'].includes(key))
        || !Object.prototype.hasOwnProperty.call(data, 'model')) throw new Error('Invalid or incompatible self-driving model checkpoint.');
    const configuration = readDrivingConfig(data.configuration);
    if (data.model !== null) return DrivingPolicy.restore({ ...data, configuration }).checkpoint();
    return emptyTrainingDocument(configuration);
}

/** Hybrid SAC with the existing camera/history inputs and signed pedal action plan. */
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
    private get criticOutput() { return this.planTimes.length * this.actionOutputs; }
    get planTimes() { return this.configuration.actions.planTimesSeconds; }
    constructor(readonly context: DrivingObservation['context'], readonly observationInputs: number,
        private random: () => number = Math.random, configuration = DEFAULT_DRIVING_CONFIG, restoredWeights?: PolicyWeights,
        restoredDynamics?: DrivingDynamicsState) {
        validateDrivingConfig(configuration);
        this.configuration = cloneConfig(configuration);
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
        const cameraWeights = drivingCameraLayers(configuration).map((layer) => Array.from({ length: layer.channels }, () =>
            Array.from({ length: layer.columns }, (_, i) => i === layer.columns - 1 ? 0
                : Math.max(-limit, Math.min(limit, (random() * 2 - 1) * Math.sqrt(6 / (layer.columns - 1)))))));
        const pooled = drivingCameraPooledInputs(configuration), projected = drivingCameraInputs(configuration);
        const cameraProjectionWeights = Array.from({ length: projected }, () =>
            Array.from({ length: pooled + 1 }, (_, i) => i === pooled ? 0
                : Math.max(-limit, Math.min(limit, (random() * 2 - 1) * Math.sqrt(6 / (pooled + projected))))));
        const gruRows = DRIVING_GRU_GATES * units;
        const gruWeights = Array.from({ length: gruRows }, (_, row) =>
            Array.from({ length: inputs + units + 1 }, (_, column) => {
                const value = column === inputs + units ? Number(!configuration.network.gruLayerNorm && row < units)
                    : (random() * 2 - 1) / Math.sqrt(inputs + units);
                return Math.max(-limit, Math.min(limit, value));
            }));
        // Preserve the public scalar output as zero; SAC values live in private Q networks.
        const outputWeights = Array.from({ length: this.criticOutput + 1 }, (_, i) => Array.from({ length: this.configuration.network.hiddenUnits + 1 },
            (_, j) => i === this.criticOutput ? 0 : j === this.configuration.network.hiddenUnits ? this.configuration.network.initialActionBias[i % this.actionOutputs]
                : (random() * 2 - 1) * this.configuration.network.initialOutputWeightScale));
        const encoder: DrivingEncoderWeights = { cameraWeights, cameraProjectionWeights, gruWeights };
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

    matches(observation: DrivingObservation): boolean {
        return this.inputMismatches(observation).length === 0;
    }

    inputMismatches(observation: DrivingObservation): string[] {
        const differences: string[] = [];
        // Game, car and map are observation features, not model compatibility constraints.
        if (this.observationInputs !== observation.features.length) {
            differences.push(`Input count: saved ${this.observationInputs}; live ${observation.features.length}.`);
        }
        if (observation.featureEncoding !== drivingFeatureEncoding(this.configuration)) {
            differences.push('Input encoding differs from the model JSON. Read live inputs using this model’s configuration.');
        }
        return differences;
    }

    /** SAC inference and learning require the hardware GPU. */
    initializeGpu(): Promise<void> {
        if (this.disposed) return Promise.reject(new Error('The driving model has been released.'));
        if (!this.gpuInitialization) this.gpuInitialization = DrivingGpuModel.create(this.configuration, this.checkpoint().model).then((gpu) => {
            if (this.disposed) { gpu.dispose(); throw new Error('The driving model has been released.'); }
            this.gpu = gpu;
            this.initialWeights = undefined;
        }).catch((error) => { this.gpuInitialization = undefined; throw error; });
        return this.gpuInitialization;
    }

    async decideAsync(input: DrivingPolicyInput, explore: boolean, gears: GearAvailability = allGears,
        limits?: Omit<DrivingMpcLimits, 'maxGear' | 'interpolate'>): Promise<PolicyDecision> {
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
                outputs.slice(step * this.actionOutputs, (step + 1) * this.actionOutputs), timeSeconds,
                samples?.[step], logStds.slice(step * DRIVING_ANALOG_AXES, (step + 1) * DRIVING_ANALOG_AXES), gears, gearTargets));
            const decision: PolicyDecision = { input, gpu: pass, value: outputs[this.criticOutput], plan,
                explorationGearAt: samples ? (elapsed) => gearTargets.get(gearExplorationBucket(elapsed, gearExplorationUpdateHz)) : undefined };
            if (useMpc) {
                const mpcLimits = { maxGear: gears.max, ...limits };
                const active = () => !this.disposed && revision === this.explorationRevision;
                const actions = explore ? await this.dynamics.planTrainingAsync(input, plan, mpcLimits, active)
                    : this.dynamics.plan(input, plan, mpcLimits);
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
        return this.planTimes.map((timeSeconds, step) => {
            const offset = step * this.actionOutputs;
            const gearLogits = Array.from(outputs.subarray(offset + DRIVING_ANALOG_AXES, offset + this.actionOutputs));
            return { timeSeconds, action: {
                pedal: Math.tanh(outputs[offset]),
                steering: Math.tanh(outputs[offset + 1]),
                gear: this.chooseGear(this.gearProbabilities(gearLogits, allGears)),
            } };
        });
    }

    resetExploration() {
        this.explorationRevision++;
        this.exploration.reset();
    }

    async inspectCameraAsync(image: PolicyCameraImage): Promise<DrivingCameraInspection> {
        await this.initializeGpu();
        await this.gpuBatch;
        return this.requireGpu().inspectCamera(image);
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
        const gearLogits = outputs.slice(DRIVING_ANALOG_AXES);
        const gearProbabilities = this.gearProbabilities(gearLogits, gears);
        const heldGear = exploration ? gearTargets.get(exploration.gearBucket) : undefined;
        const gear = heldGear ?? this.chooseGear(gearProbabilities, exploration?.gear);
        if (exploration && heldGear === undefined) gearTargets.set(exploration.gearBucket, gear);
        const action = { pedal: Math.tanh(latent[0]), steering: Math.tanh(latent[1]), gear };
        return { timeSeconds, means, latent, variances: sigmas.map((sigma, axis) => sigma * sigma
            * (exploration ? exploration.variances[axis] / initialSigmas[axis] ** 2 : 1)),
            gearProbabilities, gears: { ...gears }, action };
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
        sampleWeight = 1): Promise<void> {
        const gpu = this.requireGpu();
        const transition = this.transition(decision, reward, next, elapsedSeconds, credits, terminal, nextGears, originInput);
        if (!transition.actions.length) return;
        const pass = gpu.replay(transition.input);
        try {
            gpu.learnTransition(pass, next, { ...transition, sampleWeight });
        } finally { gpu.release(pass); }
        this.steps++;
    }

    private transition(decision: Pick<PolicyDecision, 'input' | 'plan'>, reward: number, next: DrivingPolicyInput, elapsedSeconds: number,
        credits: PlanStepCredit[], terminal: boolean, nextGears: GearAvailability, originInput = decision.input): TrainingTransition {
        if (!Number.isFinite(reward) || !Number.isFinite(elapsedSeconds) || elapsedSeconds <= 0) throw new Error('Invalid training transition.');
        const actions = credits.map((credit) => {
            if (!Number.isFinite(credit.weight) || credit.weight < 0 || !Number.isFinite(credit.gearWeight ?? credit.weight)
                || (credit.gearWeight ?? credit.weight) < 0) throw new Error('Invalid training transition credit.');
            const source = credit.action ?? decision.plan[credit.step]?.action;
            if (!source) throw new Error('Missing executed training action.');
            return { ...credit, gears: { ...credit.gears }, action: { ...source, gear: credit.gear } };
        });
        this.validateTargets(actions);
        return { input: decision.input, originInput, next, reward, elapsedSeconds, actions, terminal, nextGears: { ...nextGears } };
    }

    /** Bounded off-policy replay stores multi-step returns with CPU observations
     * and executed controls, without retaining behavior activations. */
    async learnSequenceAsync(sequence: DrivingRolloutInterval[], next: DrivingPolicyInput, active = () => true): Promise<void> {
        const gpu = this.requireGpu(), steps = this.steps;
        const targets = drivingSequenceTargets(sequence, this.configuration.learning, next);
        if (!targets.length || !active()) return;
        const incoming = targets.flatMap((target) => {
            const endpoint = target.next ?? (target.terminal ? target.input : undefined);
            if (!endpoint) return [];
            const transition = this.transition({ input: target.input, plan: target.decision.plan },
                target.reward, endpoint, target.elapsedSeconds, target.credits, target.terminal,
                target.nextGears ?? allGears, target.decision.input);
            return { ...transition, appliedAt: target.appliedAt };
        }).filter((target) => target.actions.length);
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
        let commit = false;
        try {
            for (const target of batch) {
                if (!active()) return;
                const sampleWeight = 0.5 ** ((newestActionAt - target.appliedAt) / halfLifeMs);
                await this.learnAsync({ input: target.input, plan: [] }, target.reward, target.next, target.elapsedSeconds,
                    target.actions, target.terminal, target.nextGears, target.originInput, sampleWeight);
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

    async learnDemonstrationAsync(input: DrivingPolicyInput, action: DrivingAction,
        objective: DrivingImitationObjective = 'standard'): Promise<void> {
        await this.learnTargetsAsync(input, [{ step: 0, action }], true, objective);
    }

    observeDemonstration(input: DrivingPolicyInput) {
        this.requireGpu().observeDemonstration(input);
    }

    async learnRecordedPlanAsync(input: DrivingPolicyInput, targets: PlannedActionTarget[]): Promise<void> {
        // The replay has already advanced its recurrent state while collecting these targets.
        await this.learnTargetsAsync(input, targets, true, 'recorded', false);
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
        const gpu = this.requireGpu();
        gpu.beginRecordedCriticSequence();
        let commit = false;
        try {
            for (const transition of batch) {
                if (!active()) return false;
                const { action, next, reward, elapsedSeconds } = transition;
                if (!Number.isFinite(Math.fround(reward)) || !Number.isFinite(Math.fround(elapsedSeconds)) || Math.fround(elapsedSeconds) <= 0) {
                    throw new Error('Invalid recorded critic transition.');
                }
                this.validateAction(action);
                if (next) this.validateAction(next.action);
                gpu.learnRecordedCriticTransition(transition);
            }
            if (!active()) return false;
            gpu.endSequence(true);
            this.criticPretrainingSteps = steps;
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
        objective: DrivingImitationObjective = 'standard', rememberState = countStep) {
        const gpu = this.requireGpu();
        if (!targets.length) return;
        this.validateTargets(targets);
        gpu.learnTargets(input, targets, rememberState, objective);
        if (countStep) this.steps++;
    }

    private validateTargets(targets: PlannedActionTarget[]) {
        for (const { step, action } of targets) {
            if (!Number.isInteger(step) || step < 0 || step >= this.planTimes.length) throw new Error('Invalid action plan step.');
            this.validateAction(action);
        }
    }

    private validateAction(action: DrivingAction) {
        if (![action.pedal, action.steering].every(Number.isFinite) || Math.abs(action.pedal) > 1
            || Math.abs(action.steering) > 1 || !isDrivingGear(action.gear)) {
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
            cameraWeights: this.initialWeights.cameraWeights.map((rows) => rows.map((row) => row.slice())),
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

    static restore(value: unknown): DrivingPolicy {
        const document = value as PolicyCheckpoint;
        const invalid = () => { throw new Error('Invalid or incompatible self-driving model checkpoint.'); };
        if (!document || document.format !== 'kestrel-self-driving-model' || document.algorithm !== 'soft-actor-critic'
            || Object.keys(document).some((key) => !['format', 'algorithm', 'configuration', 'model'].includes(key))) return invalid();
        const config = readDrivingConfig(document.configuration), data = document.model;
        const matrix = (rows: unknown, height: number, width: number, limit = config.learning.weightLimit) => Array.isArray(rows) && rows.length === height
            && rows.every((row) => Array.isArray(row) && row.length === width && row.every((v) => typeof v === 'number' && Number.isFinite(v) && Math.abs(v) <= limit));
        const gruRows = DRIVING_GRU_GATES * config.network.hiddenUnits;
        const validEncoder = (encoder: DrivingEncoderWeights) => encoder
            && !Object.keys(encoder).some((key) => !['cameraWeights', 'cameraProjectionWeights', 'cameraNormWeights', 'gruNormWeights', 'gruWeights'].includes(key))
            && Array.isArray(encoder.cameraWeights) && encoder.cameraWeights.length === config.network.cameraLayers.length
            && drivingCameraLayers(config).every((layer, i) => matrix(encoder.cameraWeights[i], layer.channels, layer.columns))
            && matrix(encoder.cameraProjectionWeights, drivingCameraInputs(config), drivingCameraPooledInputs(config) + 1)
            && matrix(encoder.gruWeights, gruRows, drivingPolicyInputs(config) + config.network.hiddenUnits + 1)
            && (config.network.cameraLayerNorm ? matrix(encoder.cameraNormWeights, 2, drivingCameraInputs(config), Math.max(1, config.learning.weightLimit)) : encoder.cameraNormWeights === undefined)
            && (config.network.gruLayerNorm ? matrix(encoder.gruNormWeights, 2, gruRows, Math.max(1, config.learning.weightLimit)) : encoder.gruNormWeights === undefined);
        const criticSize = config.network.hiddenUnits * (config.network.hiddenUnits + config.actions.outputs.length + 1) + config.network.hiddenUnits + 1;
        // Allow retired fitted controls and maneuver experience when loading older checkpoints.
        if (!data || Object.keys(data).some((key) => !['context', 'inputs', 'steps', 'criticPretrainingSteps', 'cameraWeights', 'cameraProjectionWeights', 'cameraNormWeights', 'gruNormWeights', 'gruWeights', 'outputWeights', 'recordedControlHeads', 'recordedShiftHeads', 'sac', 'maneuverExperience', 'dynamics'].includes(key))
            || !Number.isInteger(data.inputs) || data.inputs < 1
            || !Number.isSafeInteger(data.steps) || data.steps < 0
            || (data.criticPretrainingSteps !== undefined && (!Number.isSafeInteger(data.criticPretrainingSteps) || data.criticPretrainingSteps < 0))
            || !data.context || !['game', 'car', 'map'].every((key) => typeof (data.context as any)[key] === 'string' && (data.context as any)[key].length > 0)
            || Object.keys(data.context).some((key) => !['game', 'car', 'map'].includes(key))
            || data.inputs !== drivingPolicyInputs(config)
            || !Array.isArray(data.cameraWeights) || data.cameraWeights.length !== config.network.cameraLayers.length
            || drivingCameraLayers(config).some((layer, i) => !matrix(data.cameraWeights[i], layer.channels, layer.columns))
            || !matrix(data.cameraProjectionWeights, drivingCameraInputs(config), drivingCameraPooledInputs(config) + 1)
            || (config.network.cameraLayerNorm ? !matrix(data.cameraNormWeights, 2, drivingCameraInputs(config), Math.max(1, config.learning.weightLimit))
                : data.cameraNormWeights !== undefined)
            || (config.network.gruLayerNorm ? !matrix(data.gruNormWeights, 2, gruRows, Math.max(1, config.learning.weightLimit))
                : data.gruNormWeights !== undefined)
            || !matrix(data.gruWeights, gruRows, data.inputs + config.network.hiddenUnits + 1)
            || !matrix(data.outputWeights, config.actions.planTimesSeconds.length * config.actions.outputs.length + 1, config.network.hiddenUnits + 1)
            || !data.sac || Object.keys(data.sac).some((key) => !['logStds', 'criticWeights', 'targetCriticWeights', 'targetEncoder'].includes(key))
            || !Array.isArray(data.sac.logStds) || data.sac.logStds.length !== config.actions.planTimesSeconds.length * DRIVING_ANALOG_AXES
            || !data.sac.logStds.every((v) => typeof v === 'number' && Number.isFinite(v) && v >= -7 && v <= 1)
            || !matrix(data.sac.criticWeights, 2, criticSize) || !matrix(data.sac.targetCriticWeights, 2, criticSize)
            || !validEncoder(data.sac.targetEncoder)) return invalid();
        const dynamics = data.dynamics === undefined ? undefined : readDrivingDynamicsState(data.dynamics, config);
        const policy = new DrivingPolicy(data.context, drivingObservationInputs(config), Math.random, config, {
            cameraWeights: data.cameraWeights.map((rows) => rows.map((row) => row.slice())),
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
