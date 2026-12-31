import { DrivingAction, DrivingObservation } from './driving-observation';
import { DrivingPolicyInput } from './driving-memory';
import type { RecordedTrainingMethod } from './driving-prepare-recorded-training';
import { cloneConfig, DEFAULT_DRIVING_CONFIG, DRIVING_ANALOG_AXES, DRIVING_CRITIC_RETURN_SCALE, DRIVING_FORWARD_TARGET, DRIVING_GRU_GATES, DRIVING_MIN_GEAR, DrivingModelConfig, drivingCameraInputs, drivingFeatureEncoding, drivingGearFromIndex, drivingGearIndex, drivingObservationInputs, drivingPolicyInputs, isDrivingTargetGear, readDrivingConfig, recordedForecastTimes, validateDrivingConfig } from './driving-model-config';
import { drivingAnalogDecision, drivingLogStdOffsets, gearExplorationBucket, MAX_LOG_STD, MIN_LOG_STD, REFERENCE_SIGMA,
    type DrivingSamplingMode } from './driving-exploration';
import { DrivingGpuModel, GpuPolicyPass } from './driving-gpu-model';
import { drivingPlanOrigin, drivingPlanScore, type DrivingPlanScore } from './driving-plan-costs';
import { DrivingRolloutInterval, drivingSequenceTargets } from './driving-rollout';
import { DRIVING_CAMERA_CONV_OUTPUTS, drivingCameraConvInputs, DRIVING_CAMERA_FILTERS,
    sameDrivingVisionLabels, validDrivingVisionLabels } from './driving-vision-frame';
import { DrivingDynamicsModel, readDrivingDynamicsState, type DrivingDynamicsState,
    type DrivingDynamicsCommand, type DrivingMpcLimits } from './driving-mpc';
import { calibrateRecordedPlan, decodeDrivingPlanState, drivingMotionControlWeightRows, drivingPlanControlCount, drivingPlanOutputCount, drivingPlanStepOutputCount,
    drivingIqlWeightCount, drivingQrCriticWeightCount, drivingQrPlanCriticWeightCount, drivingRecordedCriticWeightCount,
    encodeDrivingPlanState, validRecordedPlanCalibration, type DrivingPlanState, type RecordedPlanCalibration } from './driving-plan-state';

type ObservationLayout = Pick<DrivingObservation, 'features' | 'featureEncoding'> & Partial<Pick<DrivingObservation, 'vision'>>;

/** Largest available direction: -1 for reverse only or 1 for both directions. */
export interface GearAvailability { max: number }
const allGears: GearAvailability = { max: DRIVING_FORWARD_TARGET };
const REPLAY_SLICE_MS = 8;
const LEGACY_RECORDED_PLAN_MODES = 4;
export const RECORDED_PLAN_RETRAINING_REQUIRED = 'This checkpoint uses the old recorded plan head. Retrain it on prepared samples before running the model.';
export interface PlannedAction extends DrivingPlanState {
    timeSeconds: number;
    action: DrivingAction;
}
interface ActionDecision extends PlannedAction {
    means: number[];
    latent: number[];
    /** Latent Gaussian variances, or control-space variances during uniform warm-up. */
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
    planScore?: DrivingPlanScore;
    /** Time from the paired observation to the first forecast action, if trained with a lead. */
    forecastLeadMs?: number;
    /** Target for this plan's gear interval, measured from its first forecast action. */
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
export interface RecordedManeuverStep extends DrivingPlanStateTarget {
    action: DrivingAction;
    /** Gear at the start of this interval, used only for the actor's control cost. */
    measuredGear?: number;
}
export interface RecordedImitationTransition {
    input: DrivingPolicyInput;
    plan: readonly RecordedManeuverStep[];
}
export interface RecordedRewardedTransition extends RecordedImitationTransition {
    /** Discounted consequences only, through the last measured action. */
    reward: number;
    /** Always zero. Every recorded sample ends its own horizon. */
    discount: number;
    /** Local rewards and discounts to the next measured step, ending with a zero discount. */
    stepRewards: readonly number[];
    stepDiscounts: readonly number[];
}
export type RecordedQrSacTransition = RecordedRewardedTransition;
export type RecordedIqlTransition = RecordedRewardedTransition;
type RemainingRecorded<T> = () => AsyncIterable<readonly T[]>;
export interface DrivingDynamicsSequence {
    input: Pick<DrivingPolicyInput, 'features'>;
    next: Pick<DrivingPolicyInput, 'features'>;
    reward: number;
    elapsedSeconds: number;
    spans: readonly DrivingDynamicsCommand[];
    currentGear?: number;
    nextGear?: number;
}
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
    /** Historical count retained when opening models trained with recorded SAC. */
    criticPretrainingSteps?: number;
    /** One row per filter, with input-channel-major kernel values followed by a bias. */
    cameraConvolutionWeights: number[][];
    cameraProjectionWeights: number[][];
    /** LayerNorm rows are [gain, bias] and are present when enabled. */
    cameraNormWeights?: number[][];
    gruNormWeights?: number[][];
    /** Update, reset and candidate rows, with input columns, recurrent columns and bias. */
    gruWeights: number[][];
    /** Shared full-plan control rows, interleaved with live motion forecast rows. */
    outputWeights: number[][];
    /** Historical four-mode plan kept for recorded retraining. */
    recordedPlanWeights?: number[][];
    /** Recorded speed and local-velocity forecast rows, in plan order. */
    recordedMotionWeights?: number[][];
    recordedPlanCalibration?: RecordedPlanCalibration;
    /** Other recorded methods retain a previous QR-SAC run's quantile critics. */
    retainedQrCritics?: true;
    iql?: DrivingIqlWeights;
    /** Historical recorded SAC weights kept when reopening an older checkpoint. */
    recordedCriticWeights?: number[][];
    /** Legacy plan control coefficients used by the original recorded motion forecast. */
    motionControlWeights?: number[][];
    sac: DrivingSacWeights;
    dynamics?: DrivingDynamicsState;
}

export type DrivingEncoderWeights = Pick<PolicyModelState, 'cameraConvolutionWeights' | 'cameraProjectionWeights'
    | 'cameraNormWeights' | 'gruNormWeights' | 'gruWeights'>;
interface TwinQWeights {
    qWeights: number[][];
    targetQWeights: number[][];
}

export interface DrivingIqlWeights extends TwinQWeights {
    valueWeights: number[][];
}

function copyIql({ qWeights, targetQWeights, valueWeights }: DrivingIqlWeights): DrivingIqlWeights {
    return { qWeights: qWeights.map(row => row.slice()), targetQWeights: targetQWeights.map(row => row.slice()),
        valueWeights: valueWeights.map(row => row.slice()) };
}

export interface DrivingSacWeights {
    /** One log standard deviation bias per plan step and analog axis. */
    logStds: number[];
    /** Projection of the current GRU state. Older checkpoints have zero weights. */
    logStdWeights?: number[][];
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

type DrivingLearningAlgorithm = RecordedTrainingMethod | 'soft-actor-critic';

export interface DrivingTrainingDocument {
    format: 'kestrel-self-driving-model';
    algorithm: DrivingLearningAlgorithm;
    configuration: DrivingModelConfig;
    model: PolicyModelState | null;
}
export interface PolicyCheckpoint extends DrivingTrainingDocument { model: PolicyModelState }
export type PolicyWeights = DrivingEncoderWeights & Pick<PolicyModelState,
    'outputWeights' | 'recordedMotionWeights' | 'recordedPlanCalibration' | 'motionControlWeights' | 'sac' | 'iql'>;

export function emptyTrainingDocument(configuration = DEFAULT_DRIVING_CONFIG,
    algorithm: DrivingLearningAlgorithm = 'qr-sac'): DrivingTrainingDocument {
    return { format: 'kestrel-self-driving-model', algorithm, configuration: cloneConfig(configuration), model: null };
}

const invalidCheckpoint = (): never => { throw new Error('Invalid or incompatible self-driving model checkpoint.'); };

function readTrainingHeader(value: unknown) {
    const data = value as Omit<DrivingTrainingDocument, 'algorithm' | 'model'> & {
        algorithm: DrivingLearningAlgorithm | 'cql';
        model: (PolicyModelState & { cql?: TwinQWeights }) | null;
    };
    if (!data || data.format !== 'kestrel-self-driving-model'
        || !['qr-sac', 'cql', 'iql', 'soft-actor-critic', 'direct-imitation'].includes(data.algorithm)
        || Object.keys(data).some((key) => !['format', 'algorithm', 'configuration', 'model'].includes(key))
        || !Object.prototype.hasOwnProperty.call(data, 'model')) return invalidCheckpoint();
    return data;
}

export function readTrainingDocument(value: unknown): DrivingTrainingDocument {
    const data = readTrainingHeader(value);
    if (data.model !== null) return DrivingPolicy.restore(data).checkpoint();
    return emptyTrainingDocument(readDrivingConfig(data.configuration, { allowLegacyBlank: true }),
        data.algorithm === 'cql' ? 'iql' : data.algorithm);
}

/** Full action plans from paired Track Vision and telemetry history. */
export class DrivingPolicy {
    private readonly dynamics: DrivingDynamicsModel;
    private initialWeights?: PolicyWeights;
    private gpu?: DrivingGpuModel;
    private gpuInitialization?: Promise<void>;
    private gpuBatch?: Promise<void>;
    private disposed = false;
    private explorationRevision = 0;
    private replayBuffer: ReplayTransition[] = [];
    private latestReplayActionAt = -Infinity;
    private algorithm: DrivingLearningAlgorithm = 'soft-actor-critic';
    private hasQrCritics = false;
    private recordedPlanCalibration?: RecordedPlanCalibration;
    private recordedEncoderTrainable?: boolean;
    /** Kept for checkpoint round-trips and replaced by the first committed full-plan training batch. */
    private legacyRecordedPlanWeights?: number[][];
    private legacyRecordedCritics?: number[][];
    get requiresRecordedPlanRetraining() { return this.legacyRecordedPlanWeights !== undefined; }
    private get hasRecordedPlan() { return this.recordedPlanCalibration !== undefined; }
    readonly inputs: number;
    steps = 0;
    criticPretrainingSteps = 0;
    get dynamicsTrainingSteps() { return this.dynamics.steps; }
    readonly configuration: DrivingModelConfig;
    private get actionOutputs() { return this.configuration.actions.outputs.length; }
    private get planStepOutputs() { return drivingPlanStepOutputCount(this.configuration); }
    private get criticOutput() { return drivingPlanOutputCount(this.configuration) - 1; }
    /** Offsets within the full plan, relative to its first forecast action. */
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
        this.context = { game: context.game, car: context.car, map: context.map };
        const inputs = this.inputs = drivingPolicyInputs(this.configuration);
        if (observationInputs !== drivingObservationInputs(this.configuration)
            || !Number.isSafeInteger(inputs) || inputs < 1) {
            throw new Error('The self-driving model input layout is too large or invalid.');
        }
        // A validated SAC checkpoint already includes online and target weights.
        // Avoid allocating and randomizing a second full model before restoring it.
        if (restoredWeights) {
            this.initialWeights = restoredWeights;
            const width = restoredWeights.sac.criticWeights[0].length;
            this.hasQrCritics = width === drivingQrCriticWeightCount(configuration) || width === drivingQrPlanCriticWeightCount(configuration);
            this.recordedPlanCalibration = restoredWeights.recordedPlanCalibration;
            return;
        }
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
        const readoutStart = units * columns;
        const criticWeights = Array.from({ length: 2 }, () => Array.from({ length: readoutStart + units + 1 }, (_, i) => {
            const readout = i >= readoutStart;
            if (readout ? i === readoutStart + units : i % columns === columns - 1) return 0;
            const weight = Math.max(-limit, Math.min(limit, (random() * 2 - 1) / Math.sqrt(columns - 1)));
            return readout ? weight * DRIVING_CRITIC_RETURN_SCALE : weight;
        }));
        this.initialWeights = { ...encoder, outputWeights, sac: {
            logStds: new Array(this.planTimes.length * DRIVING_ANALOG_AXES).fill(Math.log(REFERENCE_SIGMA)),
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

    /** Bind a fresh or dynamics-only policy to the ordered classes of all segmentation layers before camera training. */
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

    /** Inference and learning require the hardware GPU. */
    initializeGpu(...samplingRandom: [random?: () => number]): Promise<void> {
        if (this.disposed) return Promise.reject(new Error('The driving model has been released.'));
        if (!this.gpuInitialization) {
            const { model } = this.checkpoint();
            if (this.requiresRecordedPlanRetraining) delete model.recordedPlanWeights;
            this.gpuInitialization = DrivingGpuModel.create(this.configuration, model, ...samplingRandom).then((gpu) => {
                if (this.disposed) { gpu.dispose(); throw new Error('The driving model has been released.'); }
                this.gpu = gpu;
                this.initialWeights = undefined;
            }).catch((error) => { this.gpuInitialization = undefined; throw error; });
        }
        return this.gpuInitialization;
    }

    async decideAsync(input: DrivingPolicyInput, explore: boolean | 'random', gears: GearAvailability = allGears,
        limits: Omit<DrivingMpcLimits, 'interpolate'> = {}): Promise<PolicyDecision> {
        // Both live modes use the recorded forecast head. Only legacy training uses boolean true.
        if (explore !== true && this.requiresRecordedPlanRetraining) throw new Error(RECORDED_PLAN_RETRAINING_REQUIRED);
        if (!explore) this.resetExploration();
        const revision = this.explorationRevision;
        const gpu = this.requireGpu();
        const recordedPlan = this.hasRecordedPlan;
        const useRecordedMotion = explore !== true && recordedPlan;
        const { pass, outputs, logStds } = await (useRecordedMotion ? gpu.forward(input, true) : gpu.forward(input));
        try {
            const current = revision === this.explorationRevision;
            const { explorationMode, randomExplorationEnabled, gearExplorationUpdateHz } = this.configuration.learning;
            const useMpc = !useRecordedMotion && current && (explore === false || (explore === true && explorationMode === 'mpc'))
                && this.dynamics.ready;
            const random = explore === 'random' || (explore === true && explorationMode === 'random' && randomExplorationEnabled);
            // Live weights are frozen. A blank model collects uniform examples until the
            // first recorded training run. Legacy SAC replay samples its current actor.
            const sampling = !current || !random ? undefined : explore === 'random' && !this.steps ? 'uniform' : 'policy';
            const offsets = drivingLogStdOffsets(this.configuration);
            const gearTargets = new Map<number, number>();
            const plan = this.planTimes.map((timeSeconds, step) => this.actionDecision(
                outputs.slice(step * this.planStepOutputs, (step + 1) * this.planStepOutputs), timeSeconds,
                sampling, logStds.slice(step * DRIVING_ANALOG_AXES, (step + 1) * DRIVING_ANALOG_AXES), offsets, gears, gearTargets));
            // Keep the time offset the shared controls learned from recorded targets in both modes.
            const decision: PolicyDecision = { input, gpu: pass, value: outputs[this.criticOutput], plan,
                ...(recordedPlan && { forecastLeadMs: this.recordedForecastTimes[0] * 1000 }),
                explorationGearAt: sampling ? (elapsed) => gearTargets.get(gearExplorationBucket(elapsed, gearExplorationUpdateHz)) : undefined };
            if (useMpc) {
                const active = () => !this.disposed && revision === this.explorationRevision;
                const actions = explore ? await this.dynamics.planTrainingAsync(input, plan, limits, active)
                    : this.dynamics.plan(input, plan, limits);
                if (active()) {
                    if (actions) decision.plan = plan.map((step, index) => ({ ...step, action: actions[index] ?? step.action }));
                    decision.mpcPlan = true;
                }
            }
            // Only legacy training consumes a scored decision. Both live modes use the plan directly.
            if (explore !== true) return decision;
            const learned = this.algorithm === 'iql' || this.algorithm === 'qr-sac'
                ? await gpu.planConsequence(pass, decision.plan, this.algorithm) : undefined;
            // An explicitly unavailable reading overrides any encoded gear feature.
            const measuredGear = 'currentGear' in limits ? limits.currentGear ?? 0 : undefined;
            decision.planScore = drivingPlanScore(decision.plan, this.configuration,
                drivingPlanOrigin(this.configuration, input.features, measuredGear), learned);
            if (decision.planScore.expectedReturn !== undefined) decision.value = decision.planScore.expectedReturn;
            return decision;
        } catch (error) {
            gpu.release(pass);
            throw error;
        }
    }

    async predictRecordedPlanAsync(input: DrivingPolicyInput, onScore?: (score: DrivingPlanScore) => void): Promise<PlannedAction[]> {
        await this.gpuBatch;
        if (this.requiresRecordedPlanRetraining) throw new Error(RECORDED_PLAN_RETRAINING_REQUIRED);
        const gpu = this.requireGpu();
        const method = this.algorithm;
        // Keep the encoder state only when evaluating a trained plan critic.
        const forward = onScore && (method === 'iql' || method === 'qr-sac') ? await gpu.forward(input, true) : undefined;
        try {
            const outputs = forward?.outputs ?? await (this.hasRecordedPlan ? gpu.predictRecorded(input, true) : gpu.predictRecorded(input));
            const plan = this.decodeRecordedPlan(outputs);
            if (onScore) {
                const learned = forward && (method === 'iql' || method === 'qr-sac')
                    ? await gpu.planConsequence(forward.pass, plan, method) : undefined;
                onScore(drivingPlanScore(plan, this.configuration, drivingPlanOrigin(this.configuration, input.features), learned));
            }
            // The public timeline includes capture lead. Costs start at the first control interval.
            const times = this.recordedForecastTimes;
            plan.forEach((step, index) => { step.timeSeconds = times[index]; });
            return plan;
        } finally { if (forward) gpu.release(forward.pass); }
    }

    private decodeRecordedPlan(outputs: number[] | Float32Array): PlannedAction[] {
        return this.planTimes.map((timeSeconds, step) => {
            const offset = step * this.planStepOutputs;
            const gearLogits = Array.from(outputs.slice(offset + DRIVING_ANALOG_AXES, offset + this.actionOutputs));
            return { timeSeconds,
                action: { pedal: Math.tanh(outputs[offset]), steering: Math.tanh(outputs[offset + 1]),
                    gear: this.chooseGear(this.gearProbabilities(gearLogits, allGears)) },
                ...decodeDrivingPlanState(this.configuration, outputs, offset + this.actionOutputs) };
        });
    }

    resetExploration() {
        this.explorationRevision++;
    }

    private requireGpu(): DrivingGpuModel {
        if (this.disposed) throw new Error('The driving model has been released.');
        if (!this.gpu) throw new Error('Initialize the training GPU before prediction or learning.');
        return this.gpu;
    }

    releaseDecision(decision?: PolicyDecision) { if (decision?.gpu) this.gpu?.release(decision.gpu); }

    private actionDecision(outputs: number[], timeSeconds: number, sampling: DrivingSamplingMode,
        logStds: number[], offsets: number[], gears: GearAvailability, gearTargets: Map<number, number>): ActionDecision {
        const means = outputs.slice(0, DRIVING_ANALOG_AXES);
        const { controls, latent, variances } = drivingAnalogDecision(means, logStds, offsets, sampling, this.random);
        // The execution mask is also retained with the off-policy transition.
        const gearLogits = outputs.slice(DRIVING_ANALOG_AXES, this.actionOutputs);
        const gearProbabilities = this.gearProbabilities(gearLogits, gears);
        const bucket = gearExplorationBucket(timeSeconds, this.configuration.learning.gearExplorationUpdateHz);
        const gear = gearTargets.get(bucket) ?? this.chooseGear(gearProbabilities, sampling ? this.random() : undefined);
        if (sampling) gearTargets.set(bucket, gear);
        const action = { pedal: controls[0], steering: controls[1], gear };
        return { timeSeconds, means, latent, variances,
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
        if (this.hasQrCritics) throw new Error('QR-SAC requires a recorded plan batch.');
        if (this.algorithm === 'iql') throw new Error('IQL requires a recorded plan batch.');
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
                if (sliceMs >= REPLAY_SLICE_MS) {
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

    async trainRecordedQrSacAsync(batch: readonly RecordedQrSacTransition[], active: () => boolean,
        remaining?: RemainingRecorded<RecordedQrSacTransition>, calibration?: RecordedPlanCalibration): Promise<boolean> {
        return this.trainRecordedBatch(batch, active, 'qr-sac', remaining, calibration,
            (gpu, transition) => gpu.learnRecordedQrSac(this.validateRecordedReturn(transition, 'QR-SAC')));
    }

    async trainRecordedIqlAsync(batch: readonly RecordedIqlTransition[], active: () => boolean,
        remaining?: RemainingRecorded<RecordedIqlTransition>, calibration?: RecordedPlanCalibration): Promise<boolean> {
        return this.trainRecordedBatch(batch, active, 'iql', remaining, calibration,
            (gpu, transition) => gpu.learnRecordedIql(this.validateRecordedReturn(transition, 'IQL')));
    }

    private validateRecordedReturn(transition: RecordedRewardedTransition, method: string): RecordedRewardedTransition {
        const { input, plan, reward, discount, stepRewards, stepDiscounts } = transition;
        if (!Number.isFinite(reward) || !Number.isFinite(Math.fround(reward)) || discount !== 0) {
            throw new Error(`Invalid recorded ${method} transition.`);
        }
        if (!Array.isArray(stepRewards) || stepRewards.length !== plan.length
            || !Array.isArray(stepDiscounts) || stepDiscounts.length !== plan.length
            || stepDiscounts[plan.length - 1] !== 0
            || plan.some(({ step }) => !Number.isFinite(stepRewards[step]) || !Number.isFinite(Math.fround(stepRewards[step]))
                || !Number.isFinite(stepDiscounts[step]) || stepDiscounts[step] < 0 || stepDiscounts[step] > 1)) {
            throw new Error(`Invalid recorded ${method} step returns.`);
        }
        return { input, plan, reward, discount, stepRewards, stepDiscounts };
    }

    async trainRecordedImitationAsync(batch: readonly RecordedImitationTransition[], active: () => boolean,
        remaining?: RemainingRecorded<RecordedImitationTransition>, calibration?: RecordedPlanCalibration): Promise<boolean> {
        if (!this.configuration.learning.demonstrationRate) throw new Error('Set a positive demonstration learning rate before training recorded plans.');
        return this.trainRecordedBatch(batch, active, 'direct-imitation', remaining, calibration,
            (gpu, transition) => gpu.learnRecordedImitation(transition));
    }

    private async trainRecordedBatch<T extends RecordedImitationTransition>(batch: readonly T[], active: () => boolean,
        method: RecordedTrainingMethod, remaining: RemainingRecorded<T> | undefined, measuredCalibration: RecordedPlanCalibration | undefined,
        learn: (gpu: DrivingGpuModel, transition: T) => void): Promise<boolean> {
        const { actorRate, criticRate } = this.configuration.learning;
        if (method !== 'direct-imitation' && (!actorRate || !criticRate)) {
            throw new Error(`${method.toUpperCase()} needs positive actor and critic learning rates.`);
        }
        if (!batch.length || !active()) return false;
        const gpu = this.requireGpu();
        const calibration = this.recordedPlanCalibration ?? measuredCalibration ?? calibrateRecordedPlan(this.configuration,
            batch.map(({ input, plan }) => {
                this.validateRecordedManeuver(plan);
                return { features: input.features, plan };
            }));
        if (!validRecordedPlanCalibration(calibration)) throw new Error('Invalid recorded plan target scales.');
        const trainEncoder = method !== 'direct-imitation' || (this.recordedEncoderTrainable
            ?? (!this.hasRecordedPlan && !this.requiresRecordedPlanRetraining && this.steps === 0));
        let steps = this.legacyRecordedPlanWeights ? 0 : this.steps;
        let sliceStartedAt = performance.now();
        const apply = async (transitions: readonly T[]) => {
            for (const transition of transitions) {
                if (performance.now() - sliceStartedAt >= REPLAY_SLICE_MS) {
                    await new Promise<void>((resolve) => setTimeout(resolve, 0));
                    sliceStartedAt = performance.now();
                }
                if (!active()) return false;
                this.validateRecordedManeuver(transition.plan);
                if (!Number.isSafeInteger(++steps)) throw new Error('The learning step limit has been reached.');
                learn(gpu, transition);
            }
            return true;
        };
        if (method === 'qr-sac') gpu.beginRecordedQrSacSequence(calibration);
        else if (method === 'iql') gpu.beginRecordedIqlSequence(calibration);
        else gpu.beginRecordedImitationSequence(calibration, trainEncoder);
        let commit = false;
        try {
            if (!await apply(batch)) return false;
            if (remaining) {
                for await (const chunk of remaining()) {
                    if (!await apply(chunk)) return false;
                }
            }
            if (!active()) return false;
            gpu.endSequence(true);
            commit = true;
            this.steps = steps;
            this.algorithm = method;
            this.hasQrCritics ||= method === 'qr-sac';
            this.legacyRecordedPlanWeights = undefined;
            this.recordedPlanCalibration = calibration;
            this.recordedEncoderTrainable = trainEncoder;
            return true;
        } finally {
            if (!commit) gpu.endSequence(false);
        }
    }

    private validateRecordedManeuver(plan: readonly RecordedManeuverStep[]) {
        if (!Array.isArray(plan) || !plan.length || plan.length > this.planTimes.length
            || plan.some((target, index) => target?.step !== index)) {
            throw new Error('Recorded training requires consecutive measured controls from the first plan step.');
        }
        this.validateTargets(plan);
    }

    observeDynamicsSequence({ input, spans, next, reward, elapsedSeconds, currentGear, nextGear }: DrivingDynamicsSequence): void {
        if (this.disposed) throw new Error('The driving model has been released.');
        if (!Number.isFinite(elapsedSeconds) || elapsedSeconds <= 0 || elapsedSeconds > this.configuration.runtime.maxTransitionSeconds) return;
        this.dynamics.observeCommands(input, spans, next, reward, currentGear, nextGear);
    }

    private validateTargets(targets: readonly PlannedActionTarget[]) {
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
            throw new Error('Invalid training action.');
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
        const recordedMotion = this.initialWeights.recordedMotionWeights;
        return { ...emptyTrainingDocument(this.configuration, this.algorithm), model: {
            context: { ...this.context }, inputs: this.inputs, steps: this.steps,
            ...(this.hasQrCritics && this.algorithm !== 'qr-sac' && { retainedQrCritics: true }),
            ...(this.initialWeights.iql && { iql: copyIql(this.initialWeights.iql) }),
            ...(this.criticPretrainingSteps > 0 && { criticPretrainingSteps: this.criticPretrainingSteps }),
            ...(this.dynamicsTrainingSteps > 0 && { dynamics: this.dynamics.checkpoint() }),
            cameraConvolutionWeights: this.initialWeights.cameraConvolutionWeights.map((row) => row.slice()),
            cameraProjectionWeights: this.initialWeights.cameraProjectionWeights.map((row) => row.slice()),
            ...(this.initialWeights.cameraNormWeights && { cameraNormWeights: this.initialWeights.cameraNormWeights.map((row) => row.slice()) }),
            ...(this.initialWeights.gruNormWeights && { gruNormWeights: this.initialWeights.gruNormWeights.map((row) => row.slice()) }),
            gruWeights: this.initialWeights.gruWeights.map((row) => row.slice()), outputWeights: this.initialWeights.outputWeights.map((row) => row.slice()),
            ...(this.legacyRecordedPlanWeights && { recordedPlanWeights: this.legacyRecordedPlanWeights.map((row) => row.slice()) }),
            ...(recordedMotion && { recordedMotionWeights: recordedMotion.map((row) => row.slice()) }),
            ...(this.recordedPlanCalibration && { recordedPlanCalibration: [...this.recordedPlanCalibration] as const }),
            ...(this.legacyRecordedCritics && { recordedCriticWeights: this.legacyRecordedCritics.map((row) => row.slice()) }),
            ...(this.initialWeights.motionControlWeights && { motionControlWeights: this.initialWeights.motionControlWeights.map((row) => row.slice()) }),
            sac: JSON.parse(JSON.stringify(this.initialWeights.sac)) } };
    }

    async checkpointAsync(): Promise<PolicyCheckpoint> {
        if (!this.gpu) return this.checkpoint();
        await this.gpuBatch;
        const { steps, criticPretrainingSteps } = this;
        const dynamics = this.dynamicsTrainingSteps > 0 ? this.dynamics.checkpoint() : undefined;
        const document = emptyTrainingDocument(this.configuration, this.algorithm);
        const retainedQrCritics = this.hasQrCritics && this.algorithm !== 'qr-sac';
        const legacyRecordedPlanWeights = this.legacyRecordedPlanWeights;
        const weights = await this.gpu.weights();
        return { ...document, model: { context: { ...this.context }, inputs: this.inputs, steps,
            ...(retainedQrCritics && { retainedQrCritics: true }),
            ...(criticPretrainingSteps > 0 && { criticPretrainingSteps }),
            ...(this.legacyRecordedCritics && { recordedCriticWeights: this.legacyRecordedCritics.map((row) => row.slice()) }),
            ...(legacyRecordedPlanWeights && { recordedPlanWeights: legacyRecordedPlanWeights.map((row) => row.slice()) }),
            ...(dynamics && { dynamics }), ...weights } };
    }

    dispose() { this.disposed = true; this.resetExploration(); this.replayBuffer = []; this.gpu?.dispose(); }

    static restore(value: unknown, random = Math.random): DrivingPolicy {
        const document = readTrainingHeader(value);
        const algorithm = document.algorithm === 'cql' ? 'iql' : document.algorithm;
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
        const qrCritics = document.algorithm === 'qr-sac' || data?.retainedQrCritics === true;
        const criticSizes = qrCritics ? [drivingQrCriticWeightCount(config), drivingQrPlanCriticWeightCount(config)]
            : [units * (units + actionCount + 1) + units + 1];
        const iqlSize = drivingIqlWeightCount(config);
        const validTwinQ = (weights: TwinQWeights) =>
            matrix(weights.qWeights, 2, iqlSize) && matrix(weights.targetQWeights, 2, iqlSize);
        const calibration = data?.recordedPlanCalibration;
        const legacyRecordedPlan = data?.recordedMotionWeights === undefined && calibration === undefined
            && matrix(data?.recordedPlanWeights, LEGACY_RECORDED_PLAN_MODES * drivingPlanOutputCount(config), units + 1);
        const sharedRecordedPlan = data?.recordedPlanWeights === undefined && validRecordedPlanCalibration(calibration)
            && matrix(data?.recordedMotionWeights, drivingMotionControlWeightRows(config), units + 1);
        const weightKeys = ['outputWeights', 'recordedPlanWeights', 'recordedMotionWeights', 'recordedPlanCalibration',
            'recordedCriticWeights', 'motionControlWeights', 'sac', 'cql', 'iql', 'retainedQrCritics', ...encoderKeys];
        if (!data || Object.keys(data).some((key) => !['context', 'inputs', 'steps', 'criticPretrainingSteps', 'dynamics', ...weightKeys].includes(key))
            || !Number.isInteger(data.inputs) || data.inputs < 1
            || !Number.isSafeInteger(data.steps) || data.steps < 0
            || (data.criticPretrainingSteps !== undefined && (!Number.isSafeInteger(data.criticPretrainingSteps) || data.criticPretrainingSteps < 0))
            || !data.context || !['game', 'car', 'map'].every((key) => typeof (data.context as any)[key] === 'string' && (data.context as any)[key].length > 0)
            || Object.keys(data.context).some((key) => !['game', 'car', 'map'].includes(key))
            || data.inputs !== drivingPolicyInputs(config)
            || !validEncoder(data)
            || !matrix(data.outputWeights, drivingPlanOutputCount(config), units + 1)
            || (data.retainedQrCritics !== undefined && (data.retainedQrCritics !== true
                || document.algorithm === 'qr-sac' || !sharedRecordedPlan))
            || (document.algorithm === 'cql' && !data.cql)
            || (data.cql !== undefined && (!sharedRecordedPlan || !data.cql
                || Object.keys(data.cql).some(key => !['qWeights', 'targetQWeights'].includes(key))
                || !validTwinQ(data.cql)))
            || (document.algorithm === 'iql' && !data.iql)
            || (data.iql !== undefined && (!sharedRecordedPlan || !data.iql || data.cql !== undefined
                || Object.keys(data.iql).some(key => !['qWeights', 'targetQWeights', 'valueWeights'].includes(key))
                || !validTwinQ(data.iql) || !matrix(data.iql.valueWeights, 1, iqlSize)))
            || (algorithm === 'qr-sac' || algorithm === 'iql' ? !sharedRecordedPlan : algorithm === 'direct-imitation'
                ? !legacyRecordedPlan && !sharedRecordedPlan
                : data.recordedPlanWeights !== undefined || data.recordedMotionWeights !== undefined || calibration !== undefined)
            || (data.recordedCriticWeights !== undefined && !matrix(data.recordedCriticWeights, 2, drivingRecordedCriticWeightCount(config)))
            || (data.motionControlWeights !== undefined && !matrix(data.motionControlWeights, drivingMotionControlWeightRows(config), drivingPlanControlCount(config)))
            || !data.sac || Object.keys(data.sac).some((key) => !['logStds', 'logStdWeights', 'criticWeights', 'targetCriticWeights', 'targetEncoder'].includes(key))
            || !Array.isArray(data.sac.logStds) || data.sac.logStds.length !== config.actions.planTimesSeconds.length * DRIVING_ANALOG_AXES
            || !data.sac.logStds.every((v) => typeof v === 'number' && Number.isFinite(v) && v >= MIN_LOG_STD && v <= MAX_LOG_STD)
            || (data.sac.logStdWeights !== undefined && !matrix(data.sac.logStdWeights, data.sac.logStds.length, units))
            || !criticSizes.some(size => matrix(data.sac.criticWeights, 2, size) && matrix(data.sac.targetCriticWeights, 2, size))
            || !validEncoder(data.sac.targetEncoder)
            || Object.keys(data.sac.targetEncoder).some((key) => !encoderKeys.includes(key))) return invalidCheckpoint();
        // Checkpoints with the retired residual cap stored Q in raw reward units.
        const legacyCritics = Object.prototype.hasOwnProperty.call(document.configuration.learning, 'criticGradientLimit');
        const copyCritics = (weights: number[][]) => weights.map((row) => {
            const copy = row.slice();
            if (legacyCritics && !qrCritics) {
                for (let i = copy.length - units - 1; i < copy.length; i++) copy[i] *= DRIVING_CRITIC_RETURN_SCALE;
            }
            return copy;
        });
        const dynamics = data.dynamics === undefined ? undefined : readDrivingDynamicsState(data.dynamics, config);
        // Legacy CQL used the same projection and readouts. Seed V from a target Q
        // so the existing controls and both pairs of critics survive the switch.
        const iql = data.iql ?? (data.cql && { ...data.cql, valueWeights: [data.cql.targetQWeights[0]] });
        const policy = new DrivingPolicy(data.context, drivingObservationInputs(config), random, config, {
            cameraConvolutionWeights: data.cameraConvolutionWeights.map((row) => row.slice()),
            cameraProjectionWeights: data.cameraProjectionWeights.map((row) => row.slice()),
            ...(data.cameraNormWeights && { cameraNormWeights: data.cameraNormWeights.map((row) => row.slice()) }),
            ...(data.gruNormWeights && { gruNormWeights: data.gruNormWeights.map((row) => row.slice()) }),
            gruWeights: data.gruWeights.map((row) => row.slice()),
            outputWeights: data.outputWeights.map((row) => row.slice()),
            ...(iql && { iql: copyIql(iql) }),
            ...(data.recordedMotionWeights && data.recordedPlanCalibration && {
                recordedMotionWeights: data.recordedMotionWeights.map((row) => row.slice()),
                recordedPlanCalibration: [...data.recordedPlanCalibration] as const,
            }),
            ...(data.motionControlWeights && { motionControlWeights: data.motionControlWeights.map((row) => row.slice()) }),
            sac: { logStds: data.sac.logStds.slice(), criticWeights: copyCritics(data.sac.criticWeights),
                ...(data.sac.logStdWeights && { logStdWeights: data.sac.logStdWeights.map(row => row.slice()) }),
                targetCriticWeights: copyCritics(data.sac.targetCriticWeights), targetEncoder: JSON.parse(JSON.stringify(data.sac.targetEncoder)) },
        }, dynamics);
        policy.algorithm = algorithm;
        policy.steps = data.steps;
        if (legacyRecordedPlan) policy.legacyRecordedPlanWeights = data.recordedPlanWeights!.map((row) => row.slice());
        policy.criticPretrainingSteps = data.criticPretrainingSteps ?? 0;
        policy.legacyRecordedCritics = data.recordedCriticWeights && copyCritics(data.recordedCriticWeights);
        return policy;
    }
}
