import { RECORDED_LABEL_DIMENSIONS, RECORDED_LABEL_OPTIONS, RECORDED_LABEL_TITLES } from './recorded-clip-labels';
import defaults from './driving-model-defaults.json';
import { validDrivingVisionLabels } from './driving-vision-frame';

// Sampling keys are persisted in a flat map, so blank fields need distinct names.
export const RECORDED_SAMPLING_GROUPS = RECORDED_LABEL_DIMENSIONS.map(dimension => {
    const title = RECORDED_LABEL_TITLES[dimension];
    const unspecified = `Unspecified ${title.toLowerCase()}`;
    return { dimension, title, unspecified, labels: [...RECORDED_LABEL_OPTIONS[dimension], unspecified] };
});
export const RECORDED_SAMPLING_CATEGORIES: readonly string[] = RECORDED_SAMPLING_GROUPS.flatMap(group => group.labels);
const legacySamplingCategories = [...Object.values(RECORDED_LABEL_OPTIONS).flat(), 'Unlabeled'];
export const MAX_RECORDED_EPOCH_COUNT = 1_000;
export const MAX_RECORDED_BATCH_SIZE = 256;
export const MAX_INFERENCE_PLAN_TOLERANCE = 2; // Difference between two controls in [-1, 1].
export type RecordedSamplingCategory = typeof RECORDED_SAMPLING_CATEGORIES[number];
export type RecordedSamplingWeights = Record<RecordedSamplingCategory, number>;
export type DrivingExplorationMode = 'random' | 'mpc';
export type DrivingModelConfig = Omit<typeof defaults, 'segmentationLabels' | 'learning'> & {
    /** Class names in segmentation layer order, then class ID order within each layer. Empty until bound. */
    segmentationLabels: string[];
    recordedSamplingWeights: RecordedSamplingWeights;
    learning: Omit<typeof defaults.learning, 'explorationMode'> & { explorationMode: DrivingExplorationMode };
};

export const emptyRecordedSamplingWeights = (): RecordedSamplingWeights =>
    Object.fromEntries(RECORDED_SAMPLING_CATEGORIES.map(label => [label, 0]));

function migrateActionPercentages(saved: RecordedSamplingWeights): RecordedSamplingWeights {
    // The original percentage format only distinguished actions. Other fields
    // must stay neutral so a single action keeps its original sampling weight.
    const weights = emptyRecordedSamplingWeights();
    let unassigned = 0;
    for (const [label, percentage] of Object.entries(saved)) {
        if (Object.prototype.hasOwnProperty.call(weights, label)) weights[label] = percentage;
        else unassigned += percentage;
    }
    for (const { dimension, unspecified } of RECORDED_SAMPLING_GROUPS) {
        weights[unspecified] = dimension === 'action' ? Math.min(100, unassigned) : 1;
    }
    return weights;
}

export const DEFAULT_DRIVING_CONFIG: DrivingModelConfig = {
    ...defaults, recordedSamplingWeights: Object.fromEntries(RECORDED_SAMPLING_CATEGORIES.map(label => [label, 1])),
    learning: { ...defaults.learning, explorationMode: defaults.learning.explorationMode as DrivingExplorationMode },
};
export const cloneConfig = (config = DEFAULT_DRIVING_CONFIG): DrivingModelConfig => JSON.parse(JSON.stringify(config));

export function validRecordedBatchSize(value: unknown): value is number {
    return typeof value === 'number' && Number.isSafeInteger(value) && value >= 1 && value <= MAX_RECORDED_BATCH_SIZE;
}

export function validRecordedEpochCount(value: unknown): value is number {
    return typeof value === 'number' && Number.isSafeInteger(value) && value >= 1 && value <= MAX_RECORDED_EPOCH_COUNT;
}

function validSamplingWeight(value: unknown): value is number {
    return typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 100;
}

export function validRecordedRankWeights(value: unknown): value is number[] {
    return Array.isArray(value) && value.length === defaults.recordedRankWeights.length
        && defaults.recordedRankWeights.every((_, index) => validSamplingWeight(value[index]))
        && value.some(weight => weight > 0);
}

function validSamplingPercentages(values: unknown[]): values is number[] {
    return values.every(validSamplingWeight)
        && Math.abs(values.reduce((sum, value) => sum + value, 0) - 100) < 1e-9;
}

function validWeightMap(weights: Record<string, unknown>, labels: readonly string[]): weights is RecordedSamplingWeights {
    const values = labels.map(label => weights[label]);
    return Object.keys(weights).length === values.length && values.every(validSamplingWeight) && values.some(value => value > 0);
}

export function validRecordedSamplingWeights(weights: Record<string, unknown>): weights is RecordedSamplingWeights {
    return validWeightMap(weights, RECORDED_SAMPLING_CATEGORIES);
}

function migrateRecordedSamplingWeights(value: unknown): RecordedSamplingWeights | undefined {
    if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined;
    const saved = value as Record<string, unknown>;
    if (validRecordedSamplingWeights(saved)) return saved;
    if (Object.prototype.hasOwnProperty.call(saved, 'Unlabeled')) {
        if (RECORDED_SAMPLING_GROUPS.some(({ unspecified }) => unspecified in saved)) return undefined;
        // The previous multiplier map applied Unlabeled only to entirely blank
        // clips. Copying it to each field could exclude partially labeled clips.
        if (validWeightMap(saved, legacySamplingCategories)) {
            const { Unlabeled: _, ...named } = saved;
            return { ...DEFAULT_DRIVING_CONFIG.recordedSamplingWeights, ...named };
        }
        if (!validSamplingPercentages(Object.values(saved))) return undefined;
        return migrateActionPercentages(saved as RecordedSamplingWeights);
    }

    // The original grouped format stored General, Cornering and Shifting separately.
    if (Object.keys(saved).length !== 3) return undefined;
    const percentages = [saved.general, saved.cornering, saved.shifting];
    if (!validSamplingPercentages(percentages)) return undefined;
    const [general, cornering, shifting] = percentages;
    // General originally assigned 4 of 60 parts to each of these ten actions.
    const generalLabels = ['Warmup', 'Overtake', 'Defend', 'Traffic', 'Recover from wall contact',
        'Recover off track', 'Avoid wall', 'Reverse back', 'Pit entry', 'Pit exit'];
    const weights = emptyRecordedSamplingWeights();
    let remaining = general;
    for (const label of generalLabels) {
        const share = Number((general / 15).toPrecision(3));
        weights[label] = Math.min(remaining, share);
        remaining -= weights[label];
    }
    return migrateActionPercentages({ ...weights, Unlabeled: Number(remaining.toPrecision(15)) + cornering + shifting });
}

export const DRIVING_ANALOG_AXES = 2;
/** Convert accumulated rewards to the units used by the live and recorded critics. */
export const DRIVING_CRITIC_RETURN_SCALE = 0.01;
export const DRIVING_GRU_GATES = 3;
export const DRIVING_HISTORY_FRAMES = 3;
export const DRIVING_MIN_GEAR = -1;
export const DRIVING_MAX_GEAR = 10;
export const DRIVING_FORWARD_TARGET = 1;
export const DRIVING_GEAR_COUNT = 2; // Reverse and forward.
export const MAX_DRIVING_PLAN_STEPS = 64;
export const MIN_REVERSE_EXPLORATION_DURATION_SECONDS = 0.1;
export const MAX_REVERSE_EXPLORATION_DURATION_SECONDS = 10;
export const isDrivingGear = (gear: number): boolean => Number.isInteger(gear) && gear >= DRIVING_MIN_GEAR && gear <= DRIVING_MAX_GEAR;
export type DrivingTargetGear = -1 | 1;
export const isDrivingTargetGear = (gear: number): gear is DrivingTargetGear => gear === DRIVING_MIN_GEAR || gear === DRIVING_FORWARD_TARGET;
/** Convert measured gear to the direction controlled by an automatic driving plan. */
export function drivingTargetGear(gear: number): DrivingTargetGear | undefined {
    if (!isDrivingGear(gear) || gear === 0) return undefined;
    return gear < 0 ? DRIVING_MIN_GEAR : DRIVING_FORWARD_TARGET;
}
export function drivingGearIndex(gear: number): number {
    if (!isDrivingTargetGear(gear)) throw new Error('Invalid driving target gear.');
    return gear === DRIVING_MIN_GEAR ? 0 : gear;
}
export const drivingGearFromIndex = (index: number): DrivingTargetGear => index === 0 ? DRIVING_MIN_GEAR : DRIVING_FORWARD_TARGET;

export const recordedReplayIntervalMs = (controlIntervalMs: number): number => Math.max(100, controlIntervalMs);

export function recordedForecastTimes({ runtime, actions }: DrivingModelConfig): number[] {
    const leadMs = recordedReplayIntervalMs(runtime.controlIntervalMs);
    return actions.planTimesSeconds.map(time => (leadMs + time * 1000) / 1000);
}

/** Match the signed pedal and steering output order. */
export const drivingExplorationSigmas = (config: DrivingModelConfig): [number, number] =>
    [config.learning.pedalExplorationSigma, config.learning.steeringExplorationSigma];

const compatibleLearningKeys = ['throttleExplorationSpeedLimitKmh', 'explorationMode', 'randomExplorationEnabled',
    'reverseExplorationEnabled', 'reverseExplorationDurationSeconds', 'reverseSteeringExploration'] as const;
const retiredLearningKeys = ['cqlAlpha', 'explorationPlanIntervalSeconds', 'pedalExplorationUpdateHz', 'steeringExplorationUpdateHz',
    'directedExplorationEnabled', 'directedSteeringMin', 'directedSteeringMax',
    'directedSteeringSamples', 'directedPedalMin', 'directedPedalMax', 'directedPedalSamples',
    'maneuverExplorationEnabled', 'planTargetToleranceMs', 'actionEpsilon', 'criticGradientLimit'] as const;

export function readDrivingConfig(value: unknown, { allowLegacyBlank = false } = {}): DrivingModelConfig {
    const outputs = (value as Partial<DrivingModelConfig> | null)?.actions?.outputs;
    if (Array.isArray(outputs) && outputs.includes('throttle-tanh')) {
        throw new Error('This checkpoint uses separate throttle and brake outputs. Create a new model file to train the signed pedal policy.');
    }
    if (Array.isArray(outputs) && outputs.includes('hold-logit')) {
        throw new Error('This checkpoint uses relative shift outputs. Create a new model file to train the target gear policy.');
    }
    if (Array.isArray(outputs) && (outputs.includes('gear-neutral-logit') || outputs.includes('gear-1-logit'))) {
        throw new Error('This checkpoint predicts individual gears. Choose New model to train with reverse and forward directions.');
    }
    const saved = value as { observation?: { cameraEncoding?: unknown; centerlineEncoding?: unknown; visionEncoding?: unknown; features?: unknown };
        memory?: { encoding?: unknown; intervalMs?: unknown; windowMs?: unknown; features?: unknown };
        network?: { type?: unknown } } | null;
    const visionEncoding = saved?.observation?.visionEncoding;
    if (typeof visionEncoding === 'string' && visionEncoding.startsWith('track-vision-segmentation-depth-')) {
        throw new Error('This Kestrel model configuration uses single-layer segmentation. Choose New model to train with multilayer segmentation and depth.');
    }
    if (saved?.observation?.cameraEncoding === 'rgb-bytes-cnn' || saved?.network?.type === 'cnn-gru') {
        throw new Error('This checkpoint uses the retired camera CNN. Create a new model file to train with segmentation and depth.');
    }
    const usesMapBinCenterline = saved?.observation?.centerlineEncoding === 'fixed-map-resolution-relative-xyz';
    if (saved?.observation?.centerlineEncoding === 'map-resolution-relative-xyz' || (usesMapBinCenterline && !allowLegacyBlank)) {
        throw new Error('This checkpoint uses the previous centerline encoding. Create a new model file to train with distance-based centerline samples.');
    }
    if (usesMapBinCenterline) {
        // Blank files contain settings only. Learned weights depend on the original sample spacing.
        value = { ...value as object, observation: { ...(value as DrivingModelConfig).observation,
            centerlineEncoding: defaults.observation.centerlineEncoding, centerlineStepMeters: defaults.observation.centerlineStepMeters } };
    }
    const observationFeatures = saved?.observation?.features;
    if (Array.isArray(observationFeatures) && observationFeatures.includes('referenceSpeed')) {
        if (!allowLegacyBlank) {
            throw new Error('This checkpoint uses reference speed. Choose New model to train with the circuit centerline alone.');
        }
        value = { ...value as object, observation: { ...(value as DrivingModelConfig).observation,
            features: observationFeatures.filter(name => name !== 'referenceSpeed') } };
    }
    const memory = saved?.memory;
    if (memory?.encoding === 'newest-per-bin-presence-age') {
        const { intervalMs, windowMs, features } = memory;
        const validTiming = (ms: unknown): ms is number =>
            typeof ms === 'number' && Number.isInteger(ms) && ms >= 1 && ms <= 30000;
        if (Object.keys(memory).length !== 4 || !validTiming(intervalMs) || !validTiming(windowMs)
            || intervalMs > windowMs || windowMs > intervalMs * DRIVING_HISTORY_FRAMES
            || !Array.isArray(observationFeatures) || !Array.isArray(features) || !features.length
            || features.some((feature) => !observationFeatures.includes(feature)) || new Set(features).size !== features.length) {
            throw new Error('Invalid or unsupported self-driving model configuration.');
        }
    }
    if (memory?.encoding === 'consecutive-vision-frames' || memory?.encoding === 'consecutive-frames'
        || memory?.encoding === 'newest-per-bin-presence-age') {
        if (memory.encoding !== 'newest-per-bin-presence-age' && Object.keys(memory).length !== 1) {
            throw new Error('Invalid or unsupported self-driving model configuration.');
        }
        if (!allowLegacyBlank) {
            throw new Error('This checkpoint uses an older input history. Choose New model to train with paired vision and telemetry.');
        }
        value = { ...value as object, memory: { ...defaults.memory } };
    }
    if (value && typeof value === 'object' && !Array.isArray(value)) {
        if ('recordedBatchCount' in value) {
            throw new Error('This checkpoint uses fixed recorded batches. Create a new model file to train with recorded epochs.');
        }
        const weights = 'recordedSamplingWeights' in value ? migrateRecordedSamplingWeights(value.recordedSamplingWeights)
            : DEFAULT_DRIVING_CONFIG.recordedSamplingWeights;
        if (weights) {
            const configuration: Record<string, unknown> = {
                ...value,
                recordedSamplingWeights: { ...weights },
                recordedRankWeights: 'recordedRankWeights' in value ? value.recordedRankWeights : defaults.recordedRankWeights.slice(),
                recordedBatchSize: 'recordedBatchSize' in value ? value.recordedBatchSize : defaults.recordedBatchSize,
                recordedGpuBatchSize: 'recordedGpuBatchSize' in value ? value.recordedGpuBatchSize : defaults.recordedGpuBatchSize,
            };
            delete configuration.recordedSuccessPercent;
            delete configuration.recordedBatchesPerEpoch;
            value = configuration;
        }
    }
    const learning = (value as { learning?: Record<string, unknown> } | null)?.learning;
    if (learning && typeof learning === 'object' && !Array.isArray(learning)
        && (learning.explorationMode === 'directed' || compatibleLearningKeys.some((key) => !(key in learning))
            || retiredLearningKeys.some((key) => key in learning))) {
        const settings = { ...learning };
        for (const key of retiredLearningKeys) delete settings[key];
        for (const key of compatibleLearningKeys) {
            if (!(key in learning)) settings[key] = defaults.learning[key];
        }
        if (settings.explorationMode === 'directed') settings.explorationMode = 'mpc';
        value = { ...value as object, learning: settings };
    }
    const runtime = (value as { runtime?: Record<string, unknown> } | null)?.runtime;
    if (runtime && typeof runtime === 'object' && !Array.isArray(runtime)
        && (!('inferencePlanTolerance' in runtime) || !('inferencePlanSwapIntervalSeconds' in runtime))) {
        const { inferencePlanTolerance, inferencePlanSwapIntervalSeconds } = defaults.runtime;
        value = { ...value as object, runtime: { inferencePlanTolerance, inferencePlanSwapIntervalSeconds, ...runtime } };
    }
    if (value && typeof value === 'object' && 'reward' in value) {
        // Legacy files bundled the target-speed input encoding with their scoring settings.
        const { reward, ...configuration } = value as { reward?: { referenceTiming?: unknown } };
        if (reward?.referenceTiming !== undefined && reward.referenceTiming !== 'live-phrase-speed-profile') {
            throw new Error('Unsupported target speed encoding in self-driving model configuration.');
        }
        value = configuration;
    }
    validateDrivingConfig(value);
    return value;
}

export function drivingFeatureEncoding(config = DEFAULT_DRIVING_CONFIG): string {
    const observation = config.observation;
    return JSON.stringify(Object.keys(observation).sort().map((key) =>
        [key, observation[key as keyof typeof observation]]));
}

/** Scalar feature sizes. Segmentation and depth travel separately until projection.
 * Feature names, order and preprocessing are part of the saved model, not a version number. */
export function drivingFeatureSizes(config = DEFAULT_DRIVING_CONFIG): Record<string, number> {
    const o = config.observation;
    return { localVelocity: 3, speed: 1, game: o.categoryBits, car: o.categoryBits, map: o.categoryBits,
        position: 2, controls: 3, gear: 1, rpm: 1, yawRate: 1, gForce: 3,
        vision: 0, centerline: o.centerlineStepsPerSide * 2 * 3, aggression: 1 };
}

export function drivingCameraInputs(config = DEFAULT_DRIVING_CONFIG): number {
    return config.network.cameraProjectionUnits;
}

/** All paired observations use the same GRU timestep width. */
export function drivingPolicyInputs(config = DEFAULT_DRIVING_CONFIG): number {
    const sizes: Record<string, number> = { ...drivingFeatureSizes(config), vision: drivingCameraInputs(config) };
    return 2 + config.observation.features.reduce((sum, name) => sum + sizes[name], 0);
}

export function drivingObservationInputs(config = DEFAULT_DRIVING_CONFIG): number {
    const sizes = drivingFeatureSizes(config);
    return config.observation.features.reduce((sum, name) => sum + sizes[name], 0);
}

/** Reject missing/unknown settings rather than silently substituting today's defaults. */
export function validateDrivingConfig(value: unknown): asserts value is DrivingModelConfig {
    const invalid = () => { throw new Error('Invalid or unsupported self-driving model configuration.'); };
    const shape = (actual: any, expected: any, path = ''): void => {
        if (path === 'segmentationLabels') {
            if (!validDrivingVisionLabels(actual)) invalid();
            return;
        }
        if (Array.isArray(expected)) {
            if (!Array.isArray(actual) || !actual.length) return invalid();
            if (path === 'recordedRankWeights') {
                if (!validRecordedRankWeights(actual)) invalid();
            } else if (path === 'observation.features') {
                if (actual.some((name) => !defaults.observation.features.includes(name)) || new Set(actual).size !== actual.length) invalid();
            } else if (path === 'actions.planTimesSeconds') {
                if (actual.length > MAX_DRIVING_PLAN_STEPS || actual[0] !== 0 || actual.some((n, i) => typeof n !== 'number'
                    || !Number.isFinite(n) || n < 0 || n > 30 || (i > 0 && n <= actual[i - 1]))) invalid();
            } else if (path === 'network.initialActionBias') {
                if (actual.length !== expected.length || actual.some((n) => typeof n !== 'number' || !Number.isFinite(n))) invalid();
            } else if (JSON.stringify(actual) !== JSON.stringify(expected)) invalid();
        } else if (expected && typeof expected === 'object') {
            if (!actual || typeof actual !== 'object' || Array.isArray(actual)
                || Object.keys(actual).length !== Object.keys(expected).length) return invalid();
            Object.keys(expected).forEach((key) => shape(actual[key], expected[key], path ? `${path}.${key}` : key));
        } else if (typeof expected === 'number') {
            if (typeof actual !== 'number' || !Number.isFinite(actual) || actual < 0 || actual > 1e6) invalid();
        } else if (typeof expected === 'boolean') {
            if (typeof actual !== 'boolean') invalid();
        } else if (path === 'learning.explorationMode') {
            if (actual !== 'random' && actual !== 'mpc') invalid();
        } else if (actual !== expected) invalid();
    };
    shape(value, DEFAULT_DRIVING_CONFIG);
    const c = value as DrivingModelConfig, o = c.observation, l = c.learning;
    const integer = (n: number, min: number, max: number) => Number.isSafeInteger(n) && n >= min && n <= max;
    if (!integer(c.network.cameraProjectionUnits, 1, 256)
        || c.network.layerNormEpsilon < 1e-9 || c.network.layerNormEpsilon > 0.01) return invalid();
    if (!validRecordedBatchSize(c.recordedBatchSize) || !validRecordedBatchSize(c.recordedGpuBatchSize)
        || !validRecordedEpochCount(c.recordedEpochCount)
        || !validRecordedSamplingWeights(c.recordedSamplingWeights)
        || !integer(c.network.hiddenUnits, 1, 256) || !integer(o.categoryBits, 1, 32)
        || DRIVING_GRU_GATES * c.network.hiddenUnits * (drivingPolicyInputs(c) + c.network.hiddenUnits + 1) > 2000000
        || !o.features.includes('vision') || !o.features.includes('centerline')
        || o.centerlineStepsPerSide !== defaults.observation.centerlineStepsPerSide
        || o.centerlineStepMeters !== defaults.observation.centerlineStepMeters
        || ![o.velocityScale, o.speedScale, o.gearScale, o.rpmScale, o.yawRateScale, o.gForceScale, o.centerlineScale,
            l.discountIntervalSeconds, l.weightLimit, l.policyGradientLimit,
            l.demonstrationGradientLimit, l.gradientNormLimit].every((n) => n > 0)
        || c.aggression > 100 || l.discount > 1 || drivingExplorationSigmas(c).some((sigma) => sigma < 1e-6)
        || l.entropyTemperature <= 0 || l.targetTau <= 0 || l.targetTau > 1
        || !integer(l.replayCapacity, 1, 2048) || !integer(l.replayBatchSize, 1, 64) || l.replayBatchSize > l.replayCapacity
        || l.shiftTemperature < 0.001 || l.shiftTemperature > 1
        || !integer(l.throttleExplorationSpeedLimitKmh, 0, defaults.learning.throttleExplorationSpeedLimitKmh)
        || l.gearExplorationUpdateHz < 0.1 || l.gearExplorationUpdateHz > 10
        || l.reverseExplorationDurationSeconds < MIN_REVERSE_EXPLORATION_DURATION_SECONDS
        || l.reverseExplorationDurationSeconds > MAX_REVERSE_EXPLORATION_DURATION_SECONDS
        || l.reverseSteeringExploration > 1
        || l.sequenceSeconds <= 0 || l.sequenceSeconds > 30
        || c.network.initialActionBias.some((n) => Math.abs(n) > l.weightLimit)
        || c.network.initialOutputWeightScale > l.weightLimit
        || !integer(c.actions.shiftPulseMs, 1, 1000)
        || c.actions.planAgreementTolerance > 1
        || c.runtime.inferencePlanSwapIntervalSeconds > c.actions.planTimesSeconds[c.actions.planTimesSeconds.length - 1]
        || c.runtime.inferencePlanTolerance > MAX_INFERENCE_PLAN_TOLERANCE
        || !integer(c.runtime.saveEverySteps, 1, 1000000)
        || ![c.runtime.telemetryMaxAgeMs, c.runtime.visionMaxAgeMs, c.runtime.maxTransitionSeconds,
            c.runtime.controlIntervalMs, c.runtime.manualControlIntervalMs].every((n) => n > 0)
        || c.runtime.controlIntervalMs > 250 || c.runtime.manualControlIntervalMs > 250
        || c.runtime.maxPositionJump <= 0 || c.runtime.maxPositionJump > 0.5) invalid();
}
