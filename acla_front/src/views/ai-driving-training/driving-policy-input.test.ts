import { cloneConfig, drivingCameraInputs, drivingFeatureSizes, drivingPolicyInputs } from './driving-model-config';
import { DrivingMemory } from './driving-memory';
import { assembleDrivingInput } from './driving-policy-input';
import { DrivingPolicy, emptyTrainingDocument, readTrainingDocument } from './driving-policy';
import { trainingFixture, withFixtureVision } from './training-fixtures';

it('processes earlier vision frames in chronological order and uses telemetry at the current step', () => {
    const config = withFixtureVision();
    const { observation } = trainingFixture();
    const memory = new DrivingMemory(config);
    const frame = (capturedAt: number, speed: number) => {
        const features = observation.features.slice(); features[3] = speed;
        features.splice(60, 3, speed, -speed, speed * 2);
        const vision = { ...observation.vision, features: observation.vision.features.slice() };
        vision.features[0] = speed;
        return { ...observation, capturedAt, features, vision };
    };
    memory.encode(frame(1000, 0.1));
    memory.encode(frame(1400, 0.2));
    const sample = memory.encode(frame(1600, 0.3));
    const input = assembleDrivingInput({ ...sample, history: sample.history.map((historyFrame) => ({
        ...historyFrame, features: observation.features,
    })) }, config);
    const width = drivingPolicyInputs(config);
    expect(input.steps).toBe(3);
    expect([input.features[5], input.features[width + 5], input.features[2 * width + 5]]).toEqual([0, 0, 0.3]);
    expect(Array.from({ length: input.steps }, (_, i) => input.features.slice(i * width + 62, i * width + 65)))
        .toEqual([[0, 0, 0], [0, 0, 0], [0.3, -0.3, 0.6]]);
    expect(Array.from({ length: input.steps }, (_, index) => input.features.slice(index * width, index * width + 2)))
        .toEqual([[1, 0], [1, 0], [1, 0]]);
    expect(input.features.slice(2, width)).toEqual(new Array(width - 2).fill(0));
    expect(input.features.slice(width + 2, 2 * width)).toEqual(new Array(width - 2).fill(0));
    expect(input.features.slice(2 * width + 2, 2 * width + 5)).toEqual(observation.features.slice(0, 3));
    expect(input.visionFrames.map(({ offset }) => offset)).toEqual([65, width + 65, 2 * width + 65]);
    expect(input.visionFrames.map(({ frame }) => frame.features[0])).toEqual([0.1, 0.2, 0.3].map(Math.fround));
    memory.reset();
    expect(assembleDrivingInput(memory.encode(frame(1800, 0.4)), config).steps).toBe(1);
});

it('assembles three earlier captures and the current observation into four chronological GRU steps', () => {
    const config = withFixtureVision(), { observation } = trainingFixture();
    const memory = new DrivingMemory(config);
    for (const capturedAt of [1000, 1040, 1065, 1080]) memory.encode({ ...observation, capturedAt });
    const input = assembleDrivingInput(memory.encode({ ...observation, capturedAt: 1110 }), config);
    const width = drivingPolicyInputs(config);
    expect(input.steps).toBe(4);
    expect(input.visionFrames).toHaveLength(4);
    expect(input.visionFrames.map(({ offset }) => offset)).toEqual([65, width + 65, 2 * width + 65, 3 * width + 65]);
});

it('passes the current centerline through custom feature layouts and keeps reserved slots at zero', () => {
    const config = withFixtureVision(), { observation } = trainingFixture();
    config.observation.features = ['position', 'speed', 'vision', 'centerline', 'targetSpeed', 'gear', 'referenceSpeed'];
    const memory = new DrivingMemory(config);
    const cameraInputs = drivingCameraInputs(config), centerlineWidth = drivingFeatureSizes(config).centerline;
    const makeFrame = (capturedAt: number, speed: number, gear: number, route: number) => ({
        ...observation, capturedAt, features: [route, -route, speed, ...new Array(centerlineWidth).fill(route), route, gear, -route],
    });
    const expected = (speed: number, gear: number, route: number) => [1, 0, 0, 0, speed,
        ...new Array(cameraInputs).fill(0), ...new Array(centerlineWidth).fill(route), 0, gear, 0];
    memory.encode(makeFrame(1000, 0.3, 0.1, 0.8));
    const input = memory.encode(makeFrame(1200, 0.5, 0.2, -0.9));
    const assembled = assembleDrivingInput(input, config);
    expect(assembled.steps).toBe(2);
    expect(assembled.features).toEqual([...expected(0, 0, 0), ...expected(0.5, 0.2, -0.9)]);
    expect(assembled.visionFrames.map(({ offset }) => offset)).toEqual([5, drivingPolicyInputs(config) + 5]);
});

it('rejects old configurations and missing or malformed projection or GRU weights without migration', () => {
    const { observation } = trainingFixture(), config = cloneConfig();
    config.network.hiddenUnits = 2;
    const saved = new DrivingPolicy(observation.context, observation.features.length, Math.random, config).checkpoint();
    for (const gruWeights of [undefined, [], [[NaN]], saved.model.gruWeights.slice(1), saved.model.gruWeights.map((row) => row.slice(1))]) {
        expect(() => DrivingPolicy.restore({ ...saved, model: { ...saved.model, gruWeights } })).toThrow(/checkpoint/);
    }
    expect(() => DrivingPolicy.restore({ ...saved, model: { ...saved.model, cameraWeights: [] } })).toThrow(/checkpoint/);
    for (const cameraProjectionWeights of [undefined, [], [[NaN]], saved.model.cameraProjectionWeights.slice(1),
        saved.model.cameraProjectionWeights.map((row) => row.slice(1))]) {
        expect(() => DrivingPolicy.restore({ ...saved, model: { ...saved.model, cameraProjectionWeights } })).toThrow(/checkpoint/);
    }
    const cnn: any = emptyTrainingDocument();
    cnn.configuration.network.type = 'cnn-gru';
    expect(() => readTrainingDocument(cnn)).toThrow(/retired camera CNN/);
    expect(() => DrivingPolicy.restore({ ...saved, configuration: cnn.configuration })).toThrow(/Track Vision/);
    const old: any = emptyTrainingDocument();
    old.configuration.network.type = 'cnn-lstm';
    expect(() => readTrainingDocument(old)).toThrow(/configuration/);
    expect(() => DrivingPolicy.restore({ ...saved, configuration: old.configuration })).toThrow(/configuration/);
    old.configuration.network.type = 'lstm';
    old.configuration.observation.cameraEncoding = 'rgb-bytes-average-pool';
    expect(() => readTrainingDocument(old)).toThrow(/configuration/);
});

it.each(['length', 'nonfinite vision', 'range', 'nonfinite telemetry'])('rejects malformed GPU input: %s', (fault) => {
    const { observation } = trainingFixture(), config = withFixtureVision();
    const input = new DrivingMemory(config).encode(observation);
    const { vision: frame } = input;
    if (fault === 'nonfinite telemetry') input.features[0] = NaN;
    else if (fault === 'length') frame.features = new Float32Array(3);
    else frame.features[0] = fault === 'range' ? 1.1 : NaN;
    expect(() => assembleDrivingInput(input, config)).toThrow(/observation/);
});

it('rejects equal-sized vision histories with reordered segmentation labels', () => {
    const { observation } = trainingFixture();
    const config = withFixtureVision();
    const memory = new DrivingMemory(config);
    const different = { ...observation.vision, classNames: [...observation.vision.classNames].reverse() };
    memory.encode({ ...observation, vision: different });
    const input = memory.encode({ ...observation, capturedAt: observation.capturedAt + 100 });
    expect(() => assembleDrivingInput(input, config)).toThrow(/labels or their order/);
});

it('rejects unordered, repeated, and oversized observation histories', () => {
    const { observation } = trainingFixture();
    const config = withFixtureVision();
    const memory = new DrivingMemory(config);
    for (const capturedAt of [1000, 1040, 1065]) memory.encode({ ...observation, capturedAt });
    const input = memory.encode({ ...observation, capturedAt: 1080 });
    expect(() => assembleDrivingInput({ ...input, history: [...input.history].reverse() }, config)).toThrow(/observation history/);
    expect(() => assembleDrivingInput({ ...input, history: [input.history[0], input.history[0]] }, config)).toThrow(/observation history/);
    expect(() => assembleDrivingInput({ ...input, history: [...input.history, input.history[2]] }, config)).toThrow(/observation history/);
});
