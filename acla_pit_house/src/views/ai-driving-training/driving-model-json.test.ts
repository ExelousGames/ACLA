import trainingLabels from 'data/recorded-training-labels.json';
import { mockDrivingGpu } from './driving-gpu-test-model';
import { cloneConfig, DEFAULT_DRIVING_CONFIG, DRIVING_ANALOG_AXES, DRIVING_MAX_GEAR, drivingCameraInputs,
    drivingGearIndex, drivingObservationInputs, drivingPolicyInputs, emptyRecordedSamplingWeights,
    RECORDED_SAMPLING_CATEGORIES, validateDrivingConfig } from './driving-model-config';
import { DRIVING_PLAN_STATE_OUTPUTS, drivingPlanOutputCount, drivingPlanStepOutputCount } from './driving-plan-state';
import { DrivingMemory } from './driving-memory';
import { DrivingGpuModel } from './driving-gpu-model';
import { DRIVING_CAMERA_CONV_OUTPUTS, drivingCameraConvInputs, DRIVING_CAMERA_FILTERS, DRIVING_VISION_HEIGHT, DRIVING_VISION_WIDTH } from './driving-vision-frame';
import { DrivingPolicy, emptyTrainingDocument, readTrainingDocument, RECORDED_PLAN_RETRAINING_REQUIRED, type PolicyCheckpoint } from './driving-policy';
import { drivingReward, readDrivingObservation, NEUTRAL } from './driving-observation';
import { RecordedPlanAlignment } from './driving-plan-training';
import { DrivingTrainingLoop } from './driving-training-loop';
import { DrivingControlOutput } from './driving-control-output';
import { trainingFixture } from './training-fixtures';


beforeEach(() => { mockDrivingGpu(); });
afterEach(() => { jest.restoreAllMocks(); });

const defaultSamplingWeights = DEFAULT_DRIVING_CONFIG.recordedSamplingWeights;
const neutralCorners = { 'Unspecified corner type': 1, 'Unspecified corner angle': 1 };

it('replaces legacy outcome percentages with ten neutral rank weights and preserves other settings', () => {
    const blank = emptyTrainingDocument();
    expect(blank.algorithm).toBe('qr-sac');
    blank.configuration.recordedSamplingWeights.Hairpin = 2.5;
    expect(blank.configuration.recordedRankWeights).toEqual(Array(10).fill(1));
    const old = JSON.parse(JSON.stringify(blank));
    delete old.configuration.recordedRankWeights;
    old.algorithm = 'soft-actor-critic';
    expect(readTrainingDocument(old).configuration).toEqual(blank.configuration);
    old.configuration.recordedSuccessPercent = 85;
    expect(readTrainingDocument(old).configuration).toEqual(blank.configuration);
    expect(old.configuration.recordedSuccessPercent).toBe(85);
    expect(old.configuration).not.toHaveProperty('recordedRankWeights');
});

it('saves independent rank weights in order, including zero and fractional multipliers', () => {
    const blank = emptyTrainingDocument();
    blank.configuration.recordedRankWeights = [0, 0.25, 0.5, 1, 1, 2, 2, 3, 5, 100];
    expect(readTrainingDocument(JSON.parse(JSON.stringify(blank)))).toEqual(blank);
});

it.each([null, {}, Array(9).fill(1), Array(11).fill(1), Array(10).fill(0),
    ...[-1, 101, NaN, Infinity, '1', null].map(weight => [weight, ...Array(9).fill(1)]),
].map(recordedRankWeights => ({ recordedRankWeights })))('rejects invalid rank weights %#', ({ recordedRankWeights }) => {
    const blank = emptyTrainingDocument();
    expect(() => readTrainingDocument({ ...blank,
        configuration: { ...blank.configuration, recordedRankWeights } })).toThrow(/configuration/);
});

it('saves IQL models without a penalty setting', () => {
    const document = emptyTrainingDocument(cloneConfig(), 'iql');
    expect(document.configuration.learning).not.toHaveProperty('cqlAlpha');
    expect(readTrainingDocument(JSON.parse(JSON.stringify(document)))).toEqual(document);
});

it.each([0, 0.25, 2, -0.1, Infinity, NaN, '1', null])('drops legacy CQL penalty %s and preserves other learning settings', (cqlAlpha) => {
    const document = emptyTrainingDocument(cloneConfig(), 'iql');
    document.configuration.learning.actorRate = 0.0005;
    const learning = { ...document.configuration.learning, cqlAlpha };
    const restored = readTrainingDocument({ ...document, algorithm: 'cql', configuration: { ...document.configuration, learning } });
    expect(restored.configuration.learning).not.toHaveProperty('cqlAlpha');
    expect(restored).toEqual(document);
    expect(learning.cqlAlpha).toBe(cqlAlpha);
});

it('defaults older model files to zero plan difference tolerance and preserves a saved tolerance', () => {
    const document = emptyTrainingDocument();
    const legacy = JSON.parse(JSON.stringify(document));
    delete legacy.configuration.runtime.inferencePlanTolerance;

    const restored = readTrainingDocument(legacy);
    expect(restored.configuration.runtime.inferencePlanTolerance).toBe(0);
    expect(restored).toEqual(document);
    expect(legacy.configuration.runtime).not.toHaveProperty('inferencePlanTolerance');

    restored.configuration.runtime.inferencePlanTolerance = 0.25;
    expect(readTrainingDocument(JSON.parse(JSON.stringify(restored)))).toEqual(restored);
});

it.each([-0.01, 2.01, '0.4', NaN])('rejects an invalid plan difference tolerance %s', (inferencePlanTolerance) => {
    const document = emptyTrainingDocument();
    const runtime = { ...document.configuration.runtime, inferencePlanTolerance };
    expect(() => readTrainingDocument({ ...document, configuration: { ...document.configuration, runtime } })).toThrow(/configuration/);
});

it('keeps timed swaps off for existing models and accepts fractional intervals through the plan horizon', () => {
    const document = emptyTrainingDocument();
    document.configuration.actions.planTimesSeconds = [0, 0.2, 0.4];
    document.configuration.runtime.inferencePlanTolerance = 0.25;
    const legacy = JSON.parse(JSON.stringify(document));
    delete legacy.configuration.runtime.inferencePlanSwapIntervalSeconds;
    const restored = readTrainingDocument(legacy);
    expect(restored).toEqual(document);
    expect(restored.configuration.runtime.inferencePlanSwapIntervalSeconds).toBe(0);
    expect(legacy.configuration.runtime).not.toHaveProperty('inferencePlanSwapIntervalSeconds');

    restored.configuration.runtime.inferencePlanSwapIntervalSeconds = 0.4;
    expect(readTrainingDocument(JSON.parse(JSON.stringify(restored)))).toEqual(restored);
});

it.each([-0.01, 0.41, '0.3', NaN, Infinity])('rejects an invalid plan swap interval %s', (inferencePlanSwapIntervalSeconds) => {
    const document = emptyTrainingDocument();
    document.configuration.actions.planTimesSeconds = [0, 0.2, 0.4];
    const runtime = { ...document.configuration.runtime, inferencePlanSwapIntervalSeconds };
    expect(() => readTrainingDocument({ ...document, configuration: { ...document.configuration, runtime } })).toThrow(/configuration/);
});

it.each([false, true])('rejects old actor-critic documents instead of migrating weights (trained=%s)', (trained) => {
    const config = cloneConfig();
    config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;
    const { observation } = trainingFixture();
    const document: any = trained ? new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint()
        : emptyTrainingDocument(config);
    document.algorithm = 'online-actor-critic';
    expect(() => readTrainingDocument(document)).toThrow(/incompatible/);
});

it('preserves a legacy recorded checkpoint for retraining without uploading or predicting from the old head', async () => {
    const config = cloneConfig();
    config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;
    const { observation } = trainingFixture();
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint();
    checkpoint.algorithm = 'direct-imitation';
    checkpoint.model.steps = 31890;
    checkpoint.model.recordedPlanWeights = Array.from({ length: 4 * drivingPlanOutputCount(config) }, () => [0, 0, 0]);
    expect(readTrainingDocument(JSON.parse(JSON.stringify(checkpoint)))).toEqual(checkpoint);

    const restored = DrivingPolicy.restore(checkpoint);
    const input = new DrivingMemory(config).encode(observation);
    expect(restored.requiresRecordedPlanRetraining).toBe(true);
    await expect(restored.predictRecordedPlanAsync(input)).rejects.toThrow(RECORDED_PLAN_RETRAINING_REQUIRED);
    await expect(restored.decideAsync(input, false)).rejects.toThrow(RECORDED_PLAN_RETRAINING_REQUIRED);
    await restored.initializeGpu();
    const { recordedPlanWeights, ...seed } = checkpoint.model;
    expect(DrivingGpuModel.create).toHaveBeenCalledWith(restored.configuration, seed);
    expect(await restored.checkpointAsync()).toEqual(checkpoint);

    const plan = config.actions.planTimesSeconds.map((_, step) => ({ step,
        action: { gear: 1, pedal: 0.3 - step / 100, steering: step / 200 }, speedKmh: 108 + step,
        localVelocity: [0, 30 + step / 3.6, 0] as [number, number, number] }));
    const transition = { plan, input };
    let active = true;
    async function* cancelAfterFirstExample() {
        active = false;
        yield [transition];
    }
    await expect(restored.trainRecordedImitationAsync([transition], () => active, cancelAfterFirstExample)).resolves.toBe(false);
    expect(await restored.checkpointAsync()).toEqual(checkpoint);

    await expect(restored.trainRecordedImitationAsync([transition], () => true)).resolves.toBe(true);
    expect(restored.requiresRecordedPlanRetraining).toBe(false);
    const migrated = await restored.checkpointAsync();
    expect(migrated.algorithm).toBe(checkpoint.algorithm);
    expect(migrated.model.steps).toBe(1);
    expect(migrated.model.gruWeights).toEqual(checkpoint.model.gruWeights);
    expect(migrated.model.recordedPlanWeights).toBeUndefined();
    expect(migrated.model.recordedMotionWeights).toHaveLength(config.actions.planTimesSeconds.length * DRIVING_PLAN_STATE_OUTPUTS);
    expect(migrated.model.recordedPlanCalibration).toHaveLength(DRIVING_ANALOG_AXES + DRIVING_PLAN_STATE_OUTPUTS);
    expect(readTrainingDocument(JSON.parse(JSON.stringify(migrated)))).toEqual(migrated);
    await expect(restored.predictRecordedPlanAsync(input)).resolves.toHaveLength(config.actions.planTimesSeconds.length);
});

it('requires a calibrated motion weight matrix for new recorded checkpoints', () => {
    const config = cloneConfig();
    config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;
    const { observation } = trainingFixture();
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint();
    checkpoint.algorithm = 'direct-imitation';
    const rows = config.actions.planTimesSeconds.length * DRIVING_PLAN_STATE_OUTPUTS;
    const model: PolicyCheckpoint['model'] = { ...checkpoint.model,
        recordedMotionWeights: Array.from({ length: rows }, () => [0, 0, 0]),
        recordedPlanCalibration: [0.5, 0.1, 0.3, 0.02, 0.1, 0.005] };
    const document = { ...checkpoint, model };
    expect(readTrainingDocument(JSON.parse(JSON.stringify(document)))).toEqual(document);
    expect(DrivingPolicy.restore(document).requiresRecordedPlanRetraining).toBe(false);

    for (const recordedPlanCalibration of [undefined, [], [0, 1, 1, 1, 1, 1], [1e-50, 1, 1, 1, 1, 1], [Infinity, 1, 1, 1, 1, 1]]) {
        expect(() => readTrainingDocument({ ...document, model: { ...model, recordedPlanCalibration } })).toThrow(/incompatible/);
    }
    const shortened = { ...model, recordedMotionWeights: model.recordedMotionWeights!.slice(0, -1) };
    expect(() => readTrainingDocument({ ...document, model: shortened })).toThrow(/incompatible/);
    expect(() => readTrainingDocument({ ...document, algorithm: 'soft-actor-critic' })).toThrow(/incompatible/);
    const recordedPlanWeights = Array.from({ length: config.actions.planTimesSeconds.length * drivingPlanStepOutputCount(config) },
        () => [0, 0, 0]);
    expect(() => readTrainingDocument({ ...document, model: { ...model, recordedPlanWeights } })).toThrow(/incompatible/);
});

it.each([false, true])('loads older model files with default sampling weights (trained=%s)', (trained) => {
    const config = cloneConfig();
    config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;
    const { observation } = trainingFixture();
    const document = trained ? new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint()
        : emptyTrainingDocument(config);
    const previous = JSON.parse(JSON.stringify(document));
    delete previous.configuration.recordedSamplingWeights;
    const restored = readTrainingDocument(previous);
    expect(restored.configuration.recordedSamplingWeights).toEqual(defaultSamplingWeights);
    expect(previous.configuration).not.toHaveProperty('recordedSamplingWeights');
    expect(restored.model).toEqual(document.model);

    const weights = { ...emptyRecordedSamplingWeights(), 'Recover off track': 62.5, Warmup: 12.5, Traffic: 25 };
    restored.configuration.recordedSamplingWeights = weights;
    expect(readTrainingDocument(restored).configuration.recordedSamplingWeights).toEqual(weights);

    const retiredWeights = { 'Recover off track': 45, 'Shift down': 12.5, Cornering: 10, Shifting: 15, 'Race pace': 7.5, Recovery: 2.5,
        'Save fuel': 5, Unlabeled: 2.5 };
    const migrated = readTrainingDocument({ ...restored, configuration: { ...restored.configuration, recordedSamplingWeights: retiredWeights } });
    expect(migrated.configuration.recordedSamplingWeights).toEqual({ ...emptyRecordedSamplingWeights(),
        ...neutralCorners, 'Recover off track': 45, 'Unspecified action': 55 });
    expect(migrated.model).toEqual(document.model);
});

it.each([false, true])('loads older model files with a recorded batch size of 8 (trained=%s)', (trained) => {
    const config = cloneConfig();
    config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;
    const { observation } = trainingFixture();
    const document = trained ? new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint()
        : emptyTrainingDocument(config);
    const legacy = JSON.parse(JSON.stringify(document));
    delete legacy.configuration.recordedBatchSize;
    const restored = readTrainingDocument(legacy);
    expect(restored.configuration.recordedBatchSize).toBe(8);
    expect(restored).toEqual(document);
    expect(legacy.configuration).not.toHaveProperty('recordedBatchSize');
});

it('keeps the update size when loading a model saved before GPU batching', () => {
    const document = emptyTrainingDocument({ ...cloneConfig(), recordedBatchSize: 48 });
    const { recordedGpuBatchSize, ...configuration } = document.configuration;
    expect(recordedGpuBatchSize).toBe(1);
    expect(readTrainingDocument({ ...document, configuration })).toEqual(document);
});

it.each([[1, 256], [24, 5], [256, 1]])('round-trips update size %s and GPU batch size %s independently', (recordedBatchSize, recordedGpuBatchSize) => {
    const document = emptyTrainingDocument({ ...cloneConfig(), recordedBatchSize, recordedGpuBatchSize });
    expect(readTrainingDocument(JSON.parse(JSON.stringify(document)))).toEqual(document);
});

it.each([0, -1, 1.5, 257, '8', null, undefined, Infinity, NaN])('rejects an invalid update or GPU batch size %s', (size) => {
    const document = emptyTrainingDocument();
    for (const key of ['recordedBatchSize', 'recordedGpuBatchSize']) {
        expect(() => readTrainingDocument({ ...document, configuration: { ...document.configuration, [key]: size } }))
            .toThrow(/configuration/);
    }
});

it('requires the epoch setting and rejects checkpoints with a legacy fixed batch count', () => {
    const document = emptyTrainingDocument({ ...cloneConfig(), recordedBatchSize: 48 });
    const { recordedEpochCount, ...configuration } = document.configuration;
    expect(recordedEpochCount).toBe(10);
    expect(() => readTrainingDocument({ ...document, configuration })).toThrow(/configuration/);
    expect(() => readTrainingDocument({ ...document, configuration: { ...configuration, recordedBatchCount: 100 } }))
        .toThrow(/create a new model file.*recorded epochs/i);
});

it.each([1, 250, 1_000])('round-trips a recorded epoch count of %s', (recordedEpochCount) => {
    const document = emptyTrainingDocument({ ...cloneConfig(), recordedEpochCount });
    expect(readTrainingDocument(JSON.parse(JSON.stringify(document)))).toEqual(document);
});

it.each([0, -1, 1.5, 1_001, '100', null, undefined, Infinity, NaN])(
    'rejects an invalid recorded epoch count %s', (recordedEpochCount) => {
        const document = emptyTrainingDocument();
        expect(() => readTrainingDocument({ ...document, configuration: { ...document.configuration, recordedEpochCount } }))
            .toThrow(/configuration/);
    });

it.each([1, 100, 1_000_000])('reads a checkpoint with the retired batches-per-epoch setting %s', (recordedBatchesPerEpoch) => {
    const document = emptyTrainingDocument({ ...cloneConfig(), recordedBatchSize: 12, recordedEpochCount: 4 });
    const legacy = { ...document, configuration: { ...document.configuration, recordedBatchesPerEpoch } };
    expect(readTrainingDocument(JSON.parse(JSON.stringify(legacy)))).toEqual(document);
});

it('combines weights from a wholly retired label set and accounts for rounding', () => {
    const document = emptyTrainingDocument();
    const retiredWeights = { 'Stint management': 79.1, 'Scrub tires': 20.9, Unlabeled: 1e-10 };
    const migrated = readTrainingDocument({ ...document, configuration: { ...document.configuration, recordedSamplingWeights: retiredWeights } });
    expect(migrated.configuration.recordedSamplingWeights).toEqual({ ...emptyRecordedSamplingWeights(),
        ...neutralCorners, 'Unspecified action': 100 });
});

it('defines one neutral unspecified weight for each maneuver category alongside the annotation labels', () => {
    const categories = [...trainingLabels.cornerType, 'Unspecified corner type', ...trainingLabels.cornerAngle,
        'Unspecified corner angle', ...trainingLabels.action, 'Unspecified action'];
    expect(new Set(categories).size).toBe(categories.length);
    expect(RECORDED_SAMPLING_CATEGORIES).toEqual(categories);
    expect(Object.keys(defaultSamplingWeights)).toEqual(categories);
    expect(defaultSamplingWeights).not.toHaveProperty('Cornering');
    expect(Object.values(defaultSamplingWeights).every(weight => weight === 1)).toBe(true);
});

it.each([0, 1, 24])('loads previous multipliers with an all-blank weight of %i without scaling partially labeled clips', Unlabeled => {
    const document = emptyTrainingDocument();
    const named = Object.fromEntries(Object.values(trainingLabels).flat().map(label => [label, 1]));
    const previous = { ...named, Hairpin: 0, Traffic: 2.5, Unlabeled };
    const restored = readTrainingDocument({ ...document, configuration: { ...document.configuration, recordedSamplingWeights: previous } });
    expect(restored.configuration.recordedSamplingWeights).toEqual({ ...defaultSamplingWeights, Hairpin: 0, Traffic: 2.5 });
    const updated = { ...restored.configuration.recordedSamplingWeights,
        'Unspecified corner type': 0, 'Unspecified corner angle': 0.25, 'Unspecified action': 8 };
    restored.configuration.recordedSamplingWeights = updated;
    expect(readTrainingDocument(restored).configuration.recordedSamplingWeights).toEqual(updated);
});

it('adds new labels to saved sampling weights without changing the saved percentages', () => {
    const document = emptyTrainingDocument();
    const savedWeights = { Warmup: 35, Traffic: 45, Unlabeled: 20 };
    const restored = readTrainingDocument({ ...document, configuration: { ...document.configuration, recordedSamplingWeights: savedWeights } });
    expect(restored.configuration.recordedSamplingWeights).toEqual({ ...emptyRecordedSamplingWeights(),
        ...neutralCorners, Warmup: 35, Traffic: 45, 'Unspecified action': 20 });
    expect(restored.configuration.recordedSamplingWeights.Hairpin).toBe(0);
});

it('migrates a custom grouped mix to independent annotation percentages', () => {
    const legacy = { general: 55.5, cornering: 10, shifting: 34.5 };
    const document = emptyTrainingDocument();
    const restored = readTrainingDocument({ ...document, configuration: { ...document.configuration, recordedSamplingWeights: legacy } });
    const weights = restored.configuration.recordedSamplingWeights;
    expect(weights).toMatchObject({ ...neutralCorners, Warmup: 3.7, 'Recover off track': 3.7, 'Unspecified action': 63 });
    expect(weights).not.toHaveProperty('Cornering');
    const formerGeneral = [...trainingLabels.action, 'Unspecified action'];
    expect(formerGeneral.reduce((sum, label) => sum + weights[label], 0) - legacy.shifting - legacy.cornering).toBeCloseTo(legacy.general);
});

it.each([
    emptyRecordedSamplingWeights(),
    { ...defaultSamplingWeights, Hairpin: -1 },
    { ...defaultSamplingWeights, Hairpin: 101 },
    { ...defaultSamplingWeights, Hairpin: NaN },
    { ...defaultSamplingWeights, Hairpin: '' },
    { ...defaultSamplingWeights, 'Unspecified action': 101 },
    { ...defaultSamplingWeights, 'Unspecified corner angle': NaN },
    { ...defaultSamplingWeights, 'Unspecified corner type': -1 },
    { ...defaultSamplingWeights, Unlabeled: 75 },
    { ...defaultSamplingWeights, Cornering: 20 },
    { ...defaultSamplingWeights, Warmup: -1, 'Shift down': 12.5 },
    { ...defaultSamplingWeights, Cornering: NaN },
    { ...defaultSamplingWeights, 'Save fuel': 1 },
    { ...defaultSamplingWeights, 'Save fuel': -1, Unlabeled: 17 },
    { ...defaultSamplingWeights, 'Save fuel': '0' },
    { Cornering: 100 },
    { general: 100, cornering: 0 },
])('rejects invalid recorded sampling weights %#', (weights) => {
    const document = emptyTrainingDocument();
    expect(() => readTrainingDocument({ ...document, configuration: { ...document.configuration,
        recordedSamplingWeights: weights } })).toThrow(/configuration/);
});

it.each([
    (c: any) => { delete c.model.cameraConvolutionWeights; },
    (c: any) => { c.model.cameraConvolutionWeights[0].pop(); },
    (c: any) => { c.model.cameraConvolutionWeights[0][0] = Infinity; },
    (c: any) => { delete c.model.sac; },
    (c: any) => { c.model.sac.logStds[0] = NaN; },
    (c: any) => { c.model.sac.logStds[0] = -21; },
    (c: any) => { c.model.sac.logStds[0] = 3; },
    (c: any) => { c.model.sac.logStds.pop(); },
    (c: any) => { c.model.sac.criticWeights.pop(); },
    (c: any) => { c.model.sac.targetCriticWeights[0].pop(); },
    (c: any) => { delete c.model.sac.targetEncoder; },
    (c: any) => { delete c.model.sac.targetEncoder.cameraConvolutionWeights; },
    (c: any) => { c.model.sac.targetEncoder.cameraConvolutionWeights.pop(); },
    (c: any) => { c.model.sac.targetEncoder.gruWeights[0][0] = Infinity; },
    (c: any) => { delete c.model.sac.targetEncoder.cameraNormWeights; },
])('requires complete valid SAC online and target weights %#', (change) => {
    const config = cloneConfig();
    config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;
    const { observation } = trainingFixture();
    const document = new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint();
    change(document);
    expect(() => readTrainingDocument(document)).toThrow(/checkpoint/);
});

it('round-trips a learned exploration spread for every axis and step and validates its weights', () => {
    const config = cloneConfig();
    config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;
    const { observation } = trainingFixture();
    const document = new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint();
    const { sac } = document.model;
    sac.logStds[0] = -20;
    sac.logStds[sac.logStds.length - 1] = 2;
    const weights = sac.logStds.map(() => [0.1, -0.2]);
    sac.logStdWeights = weights;
    expect(readTrainingDocument(document)).toEqual(document);
    for (const invalid of [weights.slice(1), [...weights.slice(1), [0]], [...weights.slice(1), [0, NaN]],
        [...weights.slice(1), [config.learning.weightLimit + 1, 0]]]) {
        sac.logStdWeights = invalid;
        expect(() => readTrainingDocument(document)).toThrow(/checkpoint/);
    }
    delete sac.logStdWeights;
    expect(readTrainingDocument(document)).toEqual(document);
});

function addLegacyRecordedWeights(document: PolicyCheckpoint) {
    const { configuration: config, model } = document;
    const controls = 51 * config.actions.outputs.length;
    const units = config.network.hiddenUnits;
    const criticSize = units * (units + controls + 1) + units + 1;
    const recordedCriticWeights = Array.from({ length: 2 }, () => new Array<number>(criticSize).fill(0));
    const motionControlWeights = Array.from({ length: 51 * DRIVING_PLAN_STATE_OUTPUTS }, () => new Array<number>(controls).fill(0));
    model.recordedCriticWeights = recordedCriticWeights;
    model.motionControlWeights = motionControlWeights;
    return { recordedCriticWeights, motionControlWeights };
}

it('round-trips legacy full-plan critics and motion control coefficients when present', async () => {
    const config = cloneConfig();
    config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;
    const { observation } = trainingFixture();
    config.segmentationLabels = [...observation.vision.classNames];
    const document = new DrivingPolicy(observation.context, observation.features.length, () => 0.6, config).checkpoint();
    expect(readTrainingDocument(document)).toEqual(document);
    const { recordedCriticWeights, motionControlWeights } = addLegacyRecordedWeights(document);
    recordedCriticWeights[0][0] = 0.123;
    recordedCriticWeights[1][0] = -0.456;
    motionControlWeights[0][0] = 0.789;

    const restored = DrivingPolicy.restore(document);
    await restored.initializeGpu();
    const saved = await restored.checkpointAsync();
    expect(saved.model.recordedCriticWeights).toEqual(document.model.recordedCriticWeights);
    expect(saved.model.motionControlWeights).toEqual(document.model.motionControlWeights);
    restored.dispose();
});

it('converts legacy critic readouts to scaled return units once', () => {
    const config = cloneConfig();
    config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;
    const { observation } = trainingFixture();
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, () => 0.6, config).checkpoint();
    addLegacyRecordedWeights(checkpoint);
    const legacy = { ...checkpoint, configuration: { ...config, learning: { ...config.learning, criticGradientLimit: 5 } } };
    const critics = ({ recordedCriticWeights, sac }: typeof checkpoint.model) =>
        [...(recordedCriticWeights ?? []), ...sac.criticWeights, ...sac.targetCriticWeights];
    for (const row of critics(legacy.model)) {
        row[0] = 0.75;
        row.splice(-3, 3, 2, -3, 4);
    }
    const before = JSON.stringify(legacy);

    const restored = DrivingPolicy.restore(legacy).checkpoint();

    expect(restored.configuration).toEqual(checkpoint.configuration);
    critics(restored.model).forEach((row, i) => {
        expect(row.slice(0, -3)).toEqual(critics(legacy.model)[i].slice(0, -3));
        expect(row.slice(-3)).toEqual([0.02, -0.03, 0.04]);
    });
    expect(restored.model.outputWeights).toEqual(checkpoint.model.outputWeights);
    expect(DrivingPolicy.restore(restored).checkpoint()).toEqual(restored);
    expect(JSON.stringify(legacy)).toBe(before);
});

it.each([
    (c: any) => { c.model.recordedCriticWeights.pop(); },
    (c: any) => { c.model.recordedCriticWeights[0].pop(); },
    (c: any) => { c.model.motionControlWeights.pop(); },
    (c: any) => { c.model.motionControlWeights[0].pop(); },
    (c: any) => { c.model.motionControlWeights[0][0] = Infinity; },
])('validates supplied legacy recorded critic and motion weights %#', (change) => {
    const config = cloneConfig();
    config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;
    const { observation } = trainingFixture();
    const document = new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint();
    addLegacyRecordedWeights(document);
    change(document);
    expect(() => readTrainingDocument(document)).toThrow(/checkpoint/);
});

it.each([
    (c: any) => { c.learning.entropyTemperature = 0; },
    (c: any) => { c.learning.targetTau = 0; },
    (c: any) => { c.learning.targetTau = 1.1; },
    (c: any) => { c.learning.replayCapacity = 0; },
    (c: any) => { c.learning.replayBatchSize = 1.5; },
    (c: any) => { c.learning.replayBatchSize = c.learning.replayCapacity + 1; },
    (c: any) => { c.learning.advantageLimit = 5; },
])('rejects unsupported or invalid SAC learning settings %#', (change) => {
    const config = cloneConfig();
    change(config);
    expect(() => validateDrivingConfig(config)).toThrow(/configuration/);
});

it('convolves all multilayer 64 × 36 segmentation channels and depth before projecting to 256 visual GRU inputs', () => {
    const config = cloneConfig();
    const { observation } = trainingFixture();
    config.segmentationLabels = [...observation.vision.classNames];
    expect(() => validateDrivingConfig(config)).not.toThrow();
    expect(drivingCameraInputs(config)).toBe(256);
    expect(drivingPolicyInputs(config)).toBe(drivingObservationInputs(config) + 256 + 2);
    const saved = new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint();
    expect([DRIVING_VISION_WIDTH, DRIVING_VISION_HEIGHT]).toEqual([64, 36]);
    expect(saved.model.cameraConvolutionWeights).toHaveLength(DRIVING_CAMERA_FILTERS);
    const columns = drivingCameraConvInputs(config.segmentationLabels.length) + 1;
    expect(saved.model.cameraConvolutionWeights.every((row) => row.length === columns)).toBe(true);
    expect(saved.model.sac.targetEncoder.cameraConvolutionWeights).toEqual(saved.model.cameraConvolutionWeights);
    expect(saved.model.cameraProjectionWeights).toHaveLength(256);
    expect(saved.model.cameraProjectionWeights.every((row) => row.length === DRIVING_CAMERA_CONV_OUTPUTS + 1)).toBe(true);
    expect(readTrainingDocument(JSON.parse(JSON.stringify(saved)))).toEqual(saved);
    saved.configuration.segmentationLabels.push('new class');
    expect(() => DrivingPolicy.restore(saved)).toThrow(/checkpoint/);
});

it.each(['track-vision-segmentation-depth-64x36-v2', 'track-vision-segmentation-depth-64x36-v3'])(
    'rejects single-layer configuration %s even when the class list matches', (visionEncoding) => {
        const config = cloneConfig();
        config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;
        const { observation } = trainingFixture();
        config.segmentationLabels = [...observation.vision.classNames];
        const blank = emptyTrainingDocument(config);
        const oldConfig = { ...config, observation: { ...config.observation, visionEncoding } };
        const saved = new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint();
        const retrain = /Choose New model to train with multilayer/;
        expect(() => readTrainingDocument({ ...blank, configuration: oldConfig })).toThrow(retrain);
        expect(() => readTrainingDocument({ ...saved, configuration: oldConfig })).toThrow(retrain);
        expect(() => DrivingPolicy.restore({ ...saved, configuration: oldConfig })).toThrow(retrain);
    });

it('binds ordered visual labels without replacing previously trained telemetry dynamics', () => {
    const config = cloneConfig();
    config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;
    const { observation } = trainingFixture();
    const policy = new DrivingPolicy(observation.context, observation.features.length, Math.random, config);
    const input = new DrivingMemory(config).encode(observation);
    const action = { pedal: 0.4, steering: 0.1, gear: 1 };
    policy.observeDynamicsSequence({ input, next: input, spans: [{ action, durationSeconds: 0.1 }],
        reward: 0.5, elapsedSeconds: 0.1, currentGear: action.gear, nextGear: action.gear });

    const unbound = DrivingPolicy.restore(policy.checkpoint());
    const before = unbound.checkpoint();
    expect(before.configuration.segmentationLabels).toEqual([]);
    expect(before.model.dynamics?.steps).toBe(1);
    const labels = observation.vision.classNames;
    unbound.bindSegmentationLabels(labels);
    expect(unbound.matches(observation)).toBe(true);
    const wrongOrder = [...labels].reverse();
    expect(unbound.matches({ ...observation, vision: { ...observation.vision, classNames: wrongOrder } })).toBe(false);
    expect(() => unbound.bindSegmentationLabels(wrongOrder)).toThrow(/labels differ/);

    const saved = unbound.checkpoint();
    expect(saved.configuration.segmentationLabels).toEqual(labels);
    expect(saved.model.dynamics).toEqual(before.model.dynamics);
    expect(saved.model.outputWeights).toEqual(before.model.outputWeights);
    expect(readTrainingDocument(saved)).toEqual(saved);
});

it('starts fresh normalization parameters and round-trips their learned values', async () => {
    const config = cloneConfig();
    config.network.hiddenUnits = 3;
    config.network.cameraProjectionUnits = 4;
    const { observation } = trainingFixture();
    const policy = new DrivingPolicy(observation.context, observation.features.length, () => 0.6, config);
    const initial = policy.checkpoint();
    expect(initial.configuration.network).toMatchObject({ cameraLayerNorm: true, gruLayerNorm: true, layerNormEpsilon: 0.00001 });
    expect(initial.model.cameraNormWeights).toEqual([[1, 1, 1, 1], [0, 0, 0, 0]]);
    expect(initial.model.gruNormWeights).toEqual([Array(9).fill(1), [1, 1, 1, 0, 0, 0, 0, 0, 0]]);
    expect(initial.model.gruWeights.every((row) => row[row.length - 1] === 0)).toBe(true);
    initial.model.cameraConvolutionWeights[0][0] = 0.15;
    initial.model.sac.targetEncoder.cameraConvolutionWeights[0][0] = -0.25;
    initial.model.cameraNormWeights![0][0] = 1.2;
    initial.model.gruNormWeights![1][0] = -0.1;
    expect(policy.checkpoint().model.cameraNormWeights![0][0]).toBe(1);
    const restored = DrivingPolicy.restore(initial);
    expect(restored.checkpoint()).toEqual(initial);
    await restored.initializeGpu();
    expect(await restored.checkpointAsync()).toEqual(initial);
    restored.dispose();
});

it('rejects legacy checkpoints missing normalization settings without changing the source', () => {
    const config = cloneConfig();
    config.network.cameraLayerNorm = false;
    config.network.gruLayerNorm = false;
    config.network.hiddenUnits = 3;
    config.network.cameraProjectionUnits = 4;
    const { observation } = trainingFixture();
    const legacy: any = new DrivingPolicy(observation.context, observation.features.length, () => 0.6, config).checkpoint();
    delete legacy.configuration.network.cameraLayerNorm;
    delete legacy.configuration.network.gruLayerNorm;
    delete legacy.configuration.network.layerNormEpsilon;
    delete legacy.configuration.learning.gradientNormLimit;
    const before = JSON.stringify(legacy);
    expect(() => readTrainingDocument(legacy)).toThrow(/configuration/);
    expect(JSON.stringify(legacy)).toBe(before);
});

it.each([
    (c: any) => { delete c.model.cameraNormWeights; },
    (c: any) => { delete c.model.gruNormWeights; },
    (c: any) => { c.model.cameraNormWeights[0].pop(); },
    (c: any) => { c.model.gruNormWeights[1][0] = NaN; },
    (c: any) => { c.configuration.network.cameraLayerNorm = false; },
    (c: any) => { c.configuration.network.gruLayerNorm = false; },
])('rejects checkpoint normalization parameters inconsistent with its computation %#', (change) => {
    const config = cloneConfig();
    config.network.hiddenUnits = 3;
    config.network.cameraProjectionUnits = 4;
    const { observation } = trainingFixture();
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint();
    change(checkpoint);
    expect(() => DrivingPolicy.restore(checkpoint)).toThrow(/checkpoint/);
});

it.each([
    (c: any) => { c.network.cameraLayerNorm = 'true'; },
    (c: any) => { delete c.network.gruLayerNorm; },
    (c: any) => { c.network.layerNormEpsilon = 0; },
    (c: any) => { c.network.layerNormEpsilon = 1; },
    (c: any) => { c.learning.gradientNormLimit = 0; },
    (c: any) => { c.learning.gradientNormLimit = NaN; },
])('rejects invalid normalization and clipping configuration %#', (change) => {
    const document = emptyTrainingDocument();
    change(document.configuration);
    expect(() => readTrainingDocument(document)).toThrow(/configuration/);
});

it('rebuilds the observation, network and plan from a non-default JSON document', () => {
    const config = cloneConfig();
    config.observation.features.reverse();
    config.observation.velocityScale = 50;
    config.observation.categoryBits = 8;
    config.network.cameraProjectionUnits = 8;
    config.network.hiddenUnits = 7;
    config.actions.planTimesSeconds = [0, 0.3, 1.2];
    config.aggression = 75;
    const fixture = trainingFixture();
    const observation = readDrivingObservation(fixture.live, fixture.vision, fixture.circuitMap, config.aggression, 1000, config).observation!;
    expect(observation.features).toHaveLength(drivingObservationInputs(config));
    expect(observation.features.slice(-3)).toEqual([0.02, 0.6, 0]);
    const memory = new DrivingMemory(config);
    memory.encode(observation);
    const input = memory.encode({ ...observation, capturedAt: 1300 });
    expect(input.features).toEqual(observation.features);
    expect(input.history).toEqual([{ capturedAt: observation.capturedAt, features: observation.features, vision: observation.vision }]);
    const original = new DrivingPolicy(observation.context, observation.features.length, () => 0.6, config);
    const json = JSON.stringify(original.checkpoint());
    const restored = DrivingPolicy.restore(JSON.parse(json));
    expect(restored.matches(observation)).toBe(true);
    expect(restored.checkpoint().model.gruWeights).toHaveLength(3 * 7);
    expect(restored.checkpoint().model.outputWeights).toHaveLength(3 * drivingPlanStepOutputCount(config) + 1);
    expect(restored.planTimes).toEqual([0, 0.3, 1.2]);
    expect(restored.checkpoint()).toEqual(JSON.parse(json));
    expect(restored.checkpoint()).not.toHaveProperty('version');
});

it.each([
    { encoding: 'consecutive-vision-frames' },
    { encoding: 'consecutive-frames' },
    { encoding: 'newest-per-bin-presence-age', intervalMs: 300, windowMs: 600, features: ['speed', 'vision'] },
])('upgrades blank documents and rejects weights with older observation histories (%j)', (memory) => {
    const { observation } = trainingFixture();
    const config = cloneConfig();
    config.network.hiddenUnits = 2;
    const blank = emptyTrainingDocument(config);
    const legacy = { ...blank, configuration: { ...blank.configuration, memory } };
    const stored = JSON.stringify(legacy);
    expect(readTrainingDocument(legacy)).toEqual(blank);
    expect(JSON.stringify(legacy)).toBe(stored);
    const { model } = new DrivingPolicy(observation.context, observation.features.length, () => 0.6, config).checkpoint();
    expect(() => readTrainingDocument({ ...legacy, model })).toThrow(/New model.*paired vision and telemetry/);
    expect(() => DrivingPolicy.restore({ ...legacy, model })).toThrow(/New model.*paired vision and telemetry/);
});

it.each([
    { windowMs: 0 }, { intervalMs: 0 }, { intervalMs: 901 }, { intervalMs: 299 },
    { features: ['referenceOffset'] }, { features: ['speed', 'speed'] }, { extra: true },
])('rejects malformed legacy memory settings %#', (overrides) => {
    const document = JSON.parse(JSON.stringify(emptyTrainingDocument()));
    document.configuration.memory = {
        encoding: 'newest-per-bin-presence-age', intervalMs: 300, windowMs: 900, features: ['speed'], ...overrides,
    };
    expect(() => readTrainingDocument(document)).toThrow(/configuration/);
});

it('detects different feature meaning or ordering even when the vector length is unchanged', () => {
    const fixture = trainingFixture();
    const policy = new DrivingPolicy(fixture.observation.context, fixture.observation.features.length);
    for (const change of ['order', 'scale'] as const) {
        const config = cloneConfig();
        if (change === 'order') config.observation.features.reverse();
        else config.observation.yawRateScale = 10;
        const observation = readDrivingObservation(fixture.live, fixture.vision, fixture.circuitMap, 50, 1000, config).observation!;
        expect(observation.features).toHaveLength(fixture.observation.features.length);
        expect(policy.matches(observation)).toBe(false);
        expect(policy.inputMismatches(observation)).toContain('Input encoding differs from the model JSON. Read live inputs using this model’s configuration.');
    }
});

it.each([20, 50, 100, 500])('drops the retired %i ms recorded target tolerance when loading a model', (planTargetToleranceMs) => {
    const document = emptyTrainingDocument();
    const legacy = { ...document, configuration: { ...document.configuration,
        learning: { ...document.configuration.learning, planTargetToleranceMs } } };
    expect(readTrainingDocument(legacy)).toEqual(document);
    expect(legacy.configuration.learning.planTargetToleranceMs).toBe(planTargetToleranceMs);
});

it('drops the retired action imitation epsilon while preserving an existing checkpoint', () => {
    const { observation } = trainingFixture();
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length).checkpoint();
    const legacy = { ...checkpoint, configuration: { ...checkpoint.configuration,
        learning: { ...checkpoint.configuration.learning, actionEpsilon: 0.001 } } };
    expect(readTrainingDocument(legacy)).toEqual(checkpoint);
    expect(legacy.configuration.learning.actionEpsilon).toBe(0.001);
});

it('uses saved plan spacing and the fixed 100 ms late tolerance for future targets', () => {
    const { observation } = trainingFixture();
    const config = cloneConfig();
    config.actions.planTimesSeconds = [0, 0.3, 1.2];
    const policy = DrivingPolicy.restore(new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint());
    expect(policy.recordedForecastTimes).toEqual([0.1, 0.4, 1.3]);
    const training = new RecordedPlanAlignment();
    const features = new DrivingMemory(config).encode(observation);
    const motion = { speedKmh: observation.speed, localVelocity: observation.localVelocity };
    const target = { action: { pedal: 0, steering: 0, gear: 1 }, ...motion };
    expect(training.record(policy, features, { action: { pedal: 1, steering: -1, gear: -1 }, ...motion }, 1000)).toEqual([]);
    expect(training.record(policy, undefined, target, 1200)).toEqual([]);
    expect(training.record(policy, undefined, target, 1400)).toEqual([]);
    expect(training.record(policy, undefined, target, 2401)).toMatchObject([
        { origin: features, targets: [{ step: 0, ...target }, { step: 1, ...target }] },
    ]);
});

it('ignores a legacy checkpoint’s speed penalty and applies the steering and pedal penalty', () => {
    const document = emptyTrainingDocument();
    const configuration = { ...document.configuration, reward: { timingWeight: 3, speedTolerance: 20 } };
    const saved = readTrainingDocument({ ...document, configuration }).configuration;
    const { observation: before } = trainingFixture();
    const after = { ...before, capturedAt: 1200, measuredAt: 1200, normalizedPosition: 0.255, speed: 106,
        controls: { ...NEUTRAL, steering: 0.5, brake: 0.8 } };
    const reward = drivingReward(before, after, saved);
    expect(reward.steeringPedal).toBeCloseTo(-0.04);
    expect(reward.total).toBe(drivingReward(before, { ...after, speed: 200 }, saved).total);
});

it('accepts delayed pairs with legacy age settings', () => {
    const fixture = trainingFixture();
    const config = cloneConfig();
    config.runtime.visionMaxAgeMs = 50;
    config.runtime.telemetryMaxAgeMs = 50;
    const before = fixture.observation;
    const saved = readTrainingDocument(emptyTrainingDocument(config)).configuration;
    expect(saved.runtime).toEqual(config.runtime);
    expect(readDrivingObservation(fixture.live, fixture.vision, fixture.circuitMap, 50, 1100, saved).observation).toEqual(before);
});

it('supports a configuration-only JSON and isolates exported values from the running model', () => {
    const document = emptyTrainingDocument();
    document.configuration.aggression = 80;
    expect(readTrainingDocument(JSON.parse(JSON.stringify(document)))).toEqual(document);
    const { observation } = trainingFixture();
    const policy = new DrivingPolicy(observation.context, observation.features.length);
    const exported = policy.checkpoint();
    exported.configuration.network.hiddenUnits = 99;
    exported.model.context.car = 'modified';
    exported.model.gruWeights[0][0] = 4;
    expect(policy.configuration.network.hiddenUnits).toBe(128);
    expect(policy.context.car).toEqual(observation.context.car);
    expect(policy.checkpoint().model.gruWeights[0][0]).not.toBe(4);
});

it('starts fresh models with five-second plans and five-second consequence windows', () => {
    const document = emptyTrainingDocument();
    expect(document.configuration.actions.planTimesSeconds).toEqual(Array.from({ length: 51 }, (_, index) => index / 10));
    expect(document.configuration.actions.planAgreementTolerance).toBe(0.05);
    expect(document.configuration.learning.sequenceSeconds).toBe(5);
    expect(() => validateDrivingConfig(document.configuration)).not.toThrow();
});

it.each([false, true])('requires explicit consequence and agreement settings without migrating old models (trained=%s)', (trained) => {
    const { observation } = trainingFixture(), config = cloneConfig();
    config.learning.sequenceSeconds = 3;
    const current = trained ? new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint()
        : emptyTrainingDocument(config);
    expect(readTrainingDocument(current).configuration.learning.sequenceSeconds).toBe(3);
    const legacy = JSON.parse(JSON.stringify(current));
    delete legacy.configuration.learning.sequenceSeconds;
    const before = JSON.stringify(legacy);
    expect(() => readTrainingDocument(legacy)).toThrow(/configuration/);
    expect(JSON.stringify(legacy)).toBe(before);
    legacy.configuration.learning.sequenceSeconds = 3;
    delete legacy.configuration.actions.planAgreementTolerance;
    expect(() => readTrainingDocument(legacy)).toThrow(/configuration/);
});

it.each([-1, 1.01, Infinity, NaN, '0.05', null])('rejects an invalid plan agreement tolerance %s', (tolerance) => {
    const config: any = cloneConfig();
    config.actions.planAgreementTolerance = tolerance;
    expect(() => validateDrivingConfig(config)).toThrow(/configuration/);
});

it.each([0, -1, 30.1, Infinity, NaN, '4', null])('rejects an invalid sequence duration %s', (seconds) => {
    const config: any = cloneConfig();
    config.learning.sequenceSeconds = seconds;
    expect(() => validateDrivingConfig(config)).toThrow(/configuration/);
});

it.each([false, true])('rejects shared exploration from older models without migration (trained=%s)', (trained) => {
    const { observation } = trainingFixture(), config = cloneConfig();
    config.network.hiddenUnits = 3;
    config.network.cameraProjectionUnits = 2;
    const legacy: any = trained ? new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint()
        : emptyTrainingDocument(config);
    legacy.configuration.learning.explorationSigma = 0.25;
    delete legacy.configuration.learning.pedalExplorationSigma;
    delete legacy.configuration.learning.steeringExplorationSigma;
    delete legacy.configuration.learning.gearExplorationUpdateHz;
    const before = JSON.stringify(legacy);
    expect(() => readTrainingDocument(legacy)).toThrow(/configuration/);
    if (trained) expect(() => DrivingPolicy.restore(legacy)).toThrow(/configuration/);
    expect(JSON.stringify(legacy)).toBe(before);
    delete legacy.configuration.learning.shiftTemperature;
    expect(() => readTrainingDocument(legacy)).toThrow(/configuration/);
});

it('preserves explicit exploration settings and rejects missing settings', () => {
    const current: any = emptyTrainingDocument();
    current.configuration.learning.pedalExplorationSigma = 0.15;
    current.configuration.learning.steeringExplorationSigma = 0.35;
    current.configuration.learning.shiftTemperature = 0.5;
    current.configuration.learning.gearExplorationUpdateHz = 5;
    expect(readTrainingDocument(current)).toEqual(current);
    for (const key of ['pedalExplorationSigma', 'steeringExplorationSigma', 'shiftTemperature']) {
        const missing = JSON.parse(JSON.stringify(current));
        delete missing.configuration.learning[key];
        expect(() => readTrainingDocument(missing)).toThrow(/configuration/);
        missing.configuration.learning.explorationSigma = 0.12;
        expect(() => readTrainingDocument(missing)).toThrow(/configuration/);
    }
    current.configuration.learning.explorationUpdateHz = 2;
    expect(() => readTrainingDocument(current)).toThrow(/configuration/);
});

it.each(['pedalExplorationSigma', 'steeringExplorationSigma', 'explorationSigma'])
('rejects invalid exploration values for %s', (key) => {
    for (const value of [0, -1, Number.MIN_VALUE, 1e6 + 1, Infinity, NaN, '0.25', null]) {
        const document: any = emptyTrainingDocument();
        if (key === 'explorationSigma') {
            delete document.configuration.learning.pedalExplorationSigma;
            delete document.configuration.learning.steeringExplorationSigma;
        }
        document.configuration.learning[key] = value;
        expect(() => readTrainingDocument(document)).toThrow(/configuration/);
    }
});

it.each([false, true])('rejects old shared exploration frequencies instead of filling defaults (trained=%s)', (trained) => {
    const { observation } = trainingFixture(), config = cloneConfig();
    config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;
    const document: any = trained ? new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint()
        : emptyTrainingDocument(config);
    delete document.configuration.learning.gearExplorationUpdateHz;
    for (const frequency of [undefined, 0.1, 2.5, 10]) {
        if (frequency !== undefined) document.configuration.learning.explorationUpdateHz = frequency;
        const before = JSON.stringify(document);
        expect(() => readTrainingDocument(document)).toThrow(/configuration/);
        if (trained) expect(() => DrivingPolicy.restore(document)).toThrow(/configuration/);
        expect(JSON.stringify(document)).toBe(before);
    }
});

it.each(['gearExplorationUpdateHz', 'explorationUpdateHz'])('rejects invalid exploration frequencies for %s', (key) => {
    for (const frequency of [0, -1, 0.01, 10.1, Infinity, NaN, '2', null, undefined]) {
        const document: any = emptyTrainingDocument();
        if (key === 'explorationUpdateHz') delete document.configuration.learning.gearExplorationUpdateHz;
        document.configuration.learning[key] = frequency;
        expect(() => readTrainingDocument(document)).toThrow(/configuration/);
    }
});

it.each([0, -1, 0.0001, 1.1, Infinity, NaN, '0.25', null])('rejects an invalid shift temperature %s', (temperature) => {
    const config: any = cloneConfig();
    config.learning.shiftTemperature = temperature;
    expect(() => validateDrivingConfig(config)).toThrow(/configuration/);
});

it('rejects old pedal-target models', () => {
    const legacy: any = emptyTrainingDocument();
    legacy.configuration.observation.features.splice(-1, 1, 'targetPedals');
    expect(() => readTrainingDocument(legacy)).toThrow(/unsupported/);
});

it.each([false, true])('rejects obsolete learning settings alongside ignored reward settings (trained=%s)', (trained) => {
    const { observation } = trainingFixture(), config = cloneConfig();
    config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;
    const document = trained ? new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint()
        : emptyTrainingDocument(config);
    for (const steeringSmoothnessWeight of [0, 0.1]) {
        const learning = { ...config.learning, steeringSmoothnessWeight };
        const legacy = { ...document, configuration: { ...document.configuration, learning, reward: { steeringChangeWeight: 0.05 } } };
        expect(() => readTrainingDocument(legacy)).toThrow(/configuration/);
        expect(legacy.configuration.learning.steeringSmoothnessWeight).toBe(steeringSmoothnessWeight);
    }
});

it.each([false, true])('omits driving rewards from saved models and drops old settings on load (trained=%s)', (trained) => {
    const { observation } = trainingFixture(), config = cloneConfig();
    config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;
    config.aggression = 75;
    config.learning.discount = 0.95;
    const current = trained ? new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint()
        : emptyTrainingDocument(config);
    expect(current.configuration).not.toHaveProperty('reward');
    expect(current.configuration.learning).not.toHaveProperty('cqlAlpha');
    expect(readTrainingDocument(JSON.parse(JSON.stringify(current)))).toEqual(current);
    for (const reward of [
        { referenceTiming: 'live-phrase-speed-profile', timingWeight: 1, speedTolerance: 20, progressWeight: 100,
            progressLimit: 0.02, steeringChangeWeight: 0.05, pedalChangeWeight: 0.05, pedalReversalWindowMs: 500, totalLimit: 10 },
        { speedTolerance: 20, accelerationTolerance: 3, timingWeight: 175 },
        { throttleChangeWeight: 0.175, brakeChangeWeight: 0.25, timingWeight: 0 },
        { speedWeight: 1, pedalWeight: 100, yawWindowMs: 1000, yawDeadband: 0.05, yawPenalty: 0.4 },
        { proximityScale: 3, lineWeight: 100, lineDistanceTolerance: 10, lineSmoothingMs: 500 },
        { timingWeight: 'invalid', speedTolerance: 0, steeringChangeWeight: -1, pedalReversalWindowMs: null, customPenalty: 100 },
        null,
    ]) {
        const learning = { ...current.configuration.learning, cqlAlpha: 0.25 };
        const legacy = { ...current, configuration: { ...current.configuration, learning, reward } };
        const before = JSON.stringify(legacy);
        const migrated = readTrainingDocument(legacy);
        expect(migrated.configuration).not.toHaveProperty('reward');
        expect(migrated).toEqual(current);
        expect(JSON.stringify(legacy)).toBe(before);
    }
});

it.each([false, true])('loads a model saved before the throttle exploration speed limit (trained=%s)', (trained) => {
    const { observation } = trainingFixture(), config = cloneConfig();
    config.network.hiddenUnits = 2;
    config.network.cameraProjectionUnits = 2;
    const checkpoint = trained ? new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint()
        : emptyTrainingDocument(config);
    const { throttleExplorationSpeedLimitKmh, ...learning } = checkpoint.configuration.learning;
    const legacy = { ...checkpoint, configuration: { ...checkpoint.configuration, learning } };
    const restored = readTrainingDocument(legacy);
    expect(restored.configuration.learning.throttleExplorationSpeedLimitKmh).toBe(throttleExplorationSpeedLimitKmh);
    expect(restored.model).toEqual(checkpoint.model);
});

it.each([-1, 120.5, 401, '120', null])('rejects an invalid throttle exploration speed limit %s', (limit) => {
    const document = emptyTrainingDocument();
    const learning = { ...document.configuration.learning, throttleExplorationSpeedLimitKmh: limit };
    expect(() => readTrainingDocument({ ...document, configuration: { ...document.configuration, learning } })).toThrow(/configuration/);
});

it('rejects a manual gear exploration limit in the automatic model', () => {
    const document = emptyTrainingDocument();
    const learning = { ...document.configuration.learning, maxExplorationGear: 3 };
    expect(() => readTrainingDocument({ ...document, configuration: { ...document.configuration, learning } })).toThrow(/configuration/);
});

it.each([false, true])('removes retired exploration settings while preserving random exploration settings and weights (trained=%s)', (trained) => {
    const { observation } = trainingFixture(), config = cloneConfig();
    config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;
    config.learning.randomExplorationEnabled = false;
    config.learning.gearExplorationUpdateHz = 5;
    const checkpoint = trained ? new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint()
        : emptyTrainingDocument(config);
    const learning = { ...checkpoint.configuration.learning, explorationPlanIntervalSeconds: 0.75,
        pedalExplorationUpdateHz: 2.5, steeringExplorationUpdateHz: 0.5,
        maneuverExplorationEnabled: true, directedExplorationEnabled: false,
        directedSteeringMin: -0.65, directedSteeringMax: 1, directedSteeringSamples: 7,
        directedPedalMin: -1, directedPedalMax: 1, directedPedalSamples: 9 };
    const legacy = { ...checkpoint, configuration: { ...checkpoint.configuration, learning } };
    expect(readTrainingDocument(JSON.parse(JSON.stringify(legacy)))).toEqual(checkpoint);
});

it.each([false, true])('loads exploration defaults into older model files without changing weights (trained=%s)', (trained) => {
    const { observation } = trainingFixture(), config = cloneConfig();
    config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;
    const checkpoint = trained ? new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint()
        : emptyTrainingDocument(config);
    const learning: Partial<typeof config.learning> = { ...checkpoint.configuration.learning };
    delete learning.explorationMode;
    delete learning.randomExplorationEnabled;
    delete learning.reverseExplorationEnabled;
    delete learning.reverseExplorationDurationSeconds;
    delete learning.reverseSteeringExploration;
    const restored = readTrainingDocument({ ...checkpoint, configuration: { ...checkpoint.configuration, learning } });
    expect(restored.configuration.learning.explorationMode).toBe('mpc');
    expect(restored).toEqual(checkpoint);
});

it.each([
    ['random', true], ['random', false], ['directed', true], ['directed', false],
] as const)('loads legacy %s exploration with random exploration %s without changing the actor', (explorationMode, randomExplorationEnabled) => {
    const { observation } = trainingFixture(), config = cloneConfig();
    config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint();
    const learning = { ...checkpoint.configuration.learning, explorationMode, randomExplorationEnabled };
    const restored = readTrainingDocument({ ...checkpoint, configuration: { ...checkpoint.configuration, learning } });
    expect(restored.configuration.learning).toEqual({ ...checkpoint.configuration.learning,
        explorationMode: explorationMode === 'directed' ? 'mpc' : explorationMode, randomExplorationEnabled });
    expect(restored.model).toEqual(checkpoint.model);
});

it.each([
    { explorationMode: 'mpc', randomExplorationEnabled: false,
        reverseExplorationEnabled: true, reverseExplorationDurationSeconds: 0.1, reverseSteeringExploration: 0 },
    { explorationMode: 'random', randomExplorationEnabled: true,
        reverseExplorationEnabled: false, reverseExplorationDurationSeconds: 10, reverseSteeringExploration: 1 },
])('round-trips live exploration settings %j', (settings) => {
    const document = emptyTrainingDocument();
    Object.assign(document.configuration.learning, settings);
    expect(readTrainingDocument(JSON.parse(JSON.stringify(document)))).toEqual(document);
});

it.each([{ randomExplorationEnabled: 0 }, { explorationMode: 'none' }, { explorationMode: null },
    { reverseExplorationEnabled: 1 }, { reverseExplorationDurationSeconds: 0.09 }, { reverseExplorationDurationSeconds: 10.01 },
    { reverseSteeringExploration: -0.01 }, { reverseSteeringExploration: 1.01 }])(
    'rejects invalid live exploration settings %j', (settings) => {
        const document = emptyTrainingDocument();
        Object.assign(document.configuration.learning, settings);
        expect(() => readTrainingDocument(document)).toThrow(/configuration/);
    });

it('starts new models with two continuous controls and two direction logits', () => {
    const document = emptyTrainingDocument();
    expect(document.configuration.actions.outputs).toEqual(['pedal-tanh', 'steering-tanh', 'gear-reverse-logit', 'gear-forward-logit']);
    expect(document.configuration.network.initialActionBias).toEqual([0, 0, 0, 1]);
    expect(readTrainingDocument(document)).toEqual(document);
});

it.each([false, true])('requires a new file when the saved action layout predicts individual gears (neutral=%s)', (neutral) => {
    const config = cloneConfig();
    config.network.hiddenUnits = config.network.cameraProjectionUnits = 2;
    const { observation } = trainingFixture();
    const document = new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint();
    const manualGearOutputs = Array.from({ length: DRIVING_MAX_GEAR }, (_, index) => `gear-${index + 1}-logit`);
    document.configuration.actions.outputs.splice(DRIVING_ANALOG_AXES + 1, 1,
        ...(neutral ? ['gear-neutral-logit', ...manualGearOutputs] : manualGearOutputs));
    expect(() => readTrainingDocument(document)).toThrow('Choose New model to train with reverse and forward directions.');
});

it('requires retraining a model that used relative shift outputs', () => {
    const document = emptyTrainingDocument();
    document.configuration.actions.outputs = ['pedal-tanh', 'steering-tanh', 'hold-logit', 'up-logit', 'down-logit'];
    expect(() => readTrainingDocument(document)).toThrow(/Create a new model file to train the target gear policy/);
});

it('requires a new file when loading a model that only predicted numbered forward gears', () => {
    const document = emptyTrainingDocument();
    document.configuration.actions.outputs.splice(DRIVING_ANALOG_AXES, 2, 'gear-1-logit', 'gear-2-logit');
    expect(() => readTrainingDocument(document)).toThrow(/Choose New model to train with reverse and forward directions/);
});

it.each([false, true])('rejects separate-pedal model layouts without migration (trained=%s)', (trained) => {
    const { observation } = trainingFixture(), config = cloneConfig();
    config.network.hiddenUnits = 3;
    config.network.cameraProjectionUnits = 2;
    const document = trained ? new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint()
        : emptyTrainingDocument(config);
    document.configuration.actions.outputs = ['throttle-tanh', 'brake-tanh', 'steering-tanh', 'hold-logit', 'up-logit', 'down-logit'];
    document.configuration.network.initialActionBias = [0, 0, 0, 1, 0, 0];
    const original = JSON.stringify(document);
    expect(() => readTrainingDocument(document)).toThrow(/Create a new model file/);
    expect(JSON.stringify(document)).toBe(original);
});

it.each([false, true])('rejects legacy shift cooldown settings (trained=%s)', (trained) => {
    const { observation } = trainingFixture(), config = cloneConfig();
    config.network.hiddenUnits = 3;
    config.network.cameraProjectionUnits = 2;
    const document = trained ? new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint()
        : emptyTrainingDocument(config);
    Object.assign(document.configuration.actions, { shiftCooldownMs: 300 });
    expect(() => readTrainingDocument(document)).toThrow(/configuration/);
});

it.each(['speed-window', 'pedal-event-speed-profile', null])('rejects an incompatible legacy speed encoding %s', (referenceTiming) => {
    const document = emptyTrainingDocument();
    const configuration = { ...document.configuration, reward: { referenceTiming } };
    expect(() => readTrainingDocument({ ...document, configuration })).toThrow(/configuration/);
});

it.each([
    (c: any) => { c.observation.features.push('referenceOffset'); },
    (c: any) => { c.memory.features = ['referenceOffset']; },
    (c: any) => { c.observation.referenceFrame = 'car-local-right-forward-up'; },
    (c: any) => { c.observation.referenceOffsetScale = 20; },
])('rejects removed reference-error model settings without migration %#', (change) => {
    const document = emptyTrainingDocument();
    expect(document.configuration.observation.features).not.toContain('referenceOffset');
    change(document.configuration);
    const original = JSON.stringify(document);
    expect(() => readTrainingDocument(document)).toThrow(/configuration/);
    expect(JSON.stringify(document)).toBe(original);
});

it.each([
    (c: any) => { delete c.learning.discount; },
    (c: any) => { c.network.activation = 'relu'; },
    (c: any) => { c.observation.categoryEncoding = 'unknown'; },
    (c: any) => { c.observation.features[0] = 'unknown'; },
    (c: any) => { c.observation.features[0] = c.observation.features[1]; },
    (c: any) => { c.segmentationLabels = ['track', 'track']; },
    (c: any) => { c.segmentationLabels = ['']; },
    (c: any) => { delete c.segmentationLabels; },
    (c: any) => { c.observation.gForceScale = 0; },
    (c: any) => { c.network.type = 'lstm'; },
    (c: any) => { c.network.type = 'track-vision-gru'; },
    (c: any) => { c.network.cameraProjectionUnits = 0; },
    (c: any) => { c.network.cameraProjectionUnits = 257; },
    (c: any) => { c.network.cameraProjectionUnits = 1.5; },
    (c: any) => { c.observation.visionEncoding = 'unsupported'; },
    (c: any) => { c.observation.visionEncoding = 'track-vision-segmentation-depth-12x6-v1'; },
    (c: any) => { c.network.hiddenUnits = 0; },
    (c: any) => { c.memory.encoding = 'unsupported'; },
    (c: any) => { c.memory.windowMs = 900; },
    (c: any) => { c.actions.planTimesSeconds = [0, 1, 0.5]; },
    (c: any) => { c.actions.outputs.reverse(); },
    (c: any) => { c.learning.pedalExplorationSigma = 0; },
    (c: any) => { c.learning.steeringExplorationSigma = Number.MIN_VALUE; },
    (c: any) => { c.learning.actorRate = NaN; },
    (c: any) => { c.aggression = 101; },
    (c: any) => { c.extra = true; },
])('rejects missing, unsupported or inconsistent configuration %#', (change) => {
    const document = emptyTrainingDocument();
    change(document.configuration);
    expect(() => readTrainingDocument(document)).toThrow(/configuration/);
});

it('rejects weights that do not match the declared layout without relying on a version', () => {
    const { observation } = trainingFixture();
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length).checkpoint();
    checkpoint.configuration.network.cameraProjectionUnits = 8;
    expect(() => validateDrivingConfig(checkpoint.configuration)).not.toThrow();
    expect(() => DrivingPolicy.restore(checkpoint)).toThrow(/checkpoint/);
    expect(() => DrivingPolicy.restore({ version: 13, ...checkpoint.model })).toThrow(/checkpoint/);
});

it('initializes weights within a small JSON weight limit', () => {
    const { observation } = trainingFixture();
    const config = cloneConfig();
    config.learning.weightLimit = 0.0001;
    config.network.initialActionBias.fill(0);
    config.network.initialOutputWeightScale = 0.00001;
    const policy = new DrivingPolicy(observation.context, observation.features.length, () => 0.9, config);
    expect(() => DrivingPolicy.restore(policy.checkpoint())).not.toThrow();
});

it('runs the control loop with the saved pulse duration', async () => {
    jest.useFakeTimers();
    const config = cloneConfig();
    config.actions.shiftPulseMs = 50;
    config.runtime.controlIntervalMs = 50;
    let now = 1000;
    let observation = { ...trainingFixture(now).observation, gear: -1 };
    const checkpoint = new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint();
    const targetGear = 1;
    config.actions.planTimesSeconds.forEach((_, step) => {
        const row = checkpoint.model.outputWeights[step * drivingPlanStepOutputCount(config) + DRIVING_ANALOG_AXES + drivingGearIndex(targetGear)];
        row.fill(0);
        row[config.network.hiddenUnits] = 4;
    });
    const policy = DrivingPolicy.restore(checkpoint);
    expect(policy.configuration.actions).not.toHaveProperty('shiftCooldownMs');
    expect(policy.checkpoint().configuration.actions).not.toHaveProperty('shiftCooldownMs');
    const decide = jest.spyOn(policy, 'decideAsync');
    const initialize = jest.spyOn(policy, 'initializeGpu');
    const controller = { connect: jest.fn(), disconnect: jest.fn(), apply: jest.fn().mockResolvedValue(undefined) };
    const read = () => ({ observation, historicalObservations: [150, 100, 50].map((age) => ({
        ...observation, capturedAt: observation.capturedAt - age, measuredAt: observation.measuredAt - age,
    })) });
    const loop = new DrivingTrainingLoop(new DrivingControlOutput(controller), read, () => undefined, () => now);
    const flush = async () => { for (let i = 0; i < 40; i++) await Promise.resolve(); };
    try {
        await loop.start(policy, false); await flush();
        expect(loop.state.action.shiftUp).toBe(true);
        expect(decide.mock.calls[0][0].features).toEqual(observation.features);
        expect(decide.mock.calls[0][0].history.map(({ capturedAt }) => capturedAt)).toEqual([850, 900, 950]);
        now = 1050;
        jest.advanceTimersByTime(50); await flush();
        expect(loop.state.action.shiftUp).toBe(false);
        now = 1200;
        observation = { ...observation, gear: 0, capturedAt: now, measuredAt: now };
        jest.advanceTimersByTime(150); await flush();
        expect(loop.state.action.shiftUp).toBe(true);
        now = 1400;
        observation = { ...observation, gear: 3, capturedAt: now, measuredAt: now };
        jest.advanceTimersByTime(200); await flush();
        expect(loop.state.action.shiftUp).toBe(false);
        expect(loop.state.action.shiftDown).toBe(false);
    } finally {
        await loop.stop();
        initialize.mockRestore();
        jest.useRealTimers();
    }
});
