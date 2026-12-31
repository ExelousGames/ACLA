import type { CircuitMapDto } from 'views/circuit-maps/circuit-map-types';
import { drivingCenterlineInput } from './driving-centerline';
import { cloneConfig, drivingFeatureSizes, drivingObservationInputs, drivingPolicyInputs } from './driving-model-config';
import { DrivingMemory } from './driving-memory';
import { assembleDrivingInput } from './driving-policy-input';
import { readDrivingObservation } from './driving-observation';
import { emptyTrainingDocument, readTrainingDocument } from './driving-policy';
import { parseRecordedDrivingSession, readRecordedDrivingObservation } from './recorded-driving-session';
import { circuitMapFixture, trainingFixture } from './training-fixtures';

it.each(['acc', 'ac', 'iracing'] as const)('encodes 50 five-meter steps on each side in relative map XYZ for %s', (game) => {
    const map = circuitMapFixture();
    map.game = game;
    // The sparse and unordered samples define a long diagonal section through all three axes.
    map.samples.middle_line = map.samples.middle_line!.filter((p) => p.bin % 250 === 0).reverse()
        .map((p) => ({ ...p, x: 1000 + 2 * p.x, y: 500 + 4 * p.x + p.y, z: -100 + 4 * p.x }));
    const config = cloneConfig();
    config.observation.centerlineScale = 200;
    const features = drivingCenterlineInput(map, game, 'monza', 0.1255, config)!;
    expect(features).toHaveLength(300);
    const steps = [...Array.from({ length: 50 }, (_, i) => i - 50), ...Array.from({ length: 50 }, (_, i) => i + 1)];
    steps.forEach((step, i) => {
        [1 / 3, 2 / 3, 2 / 3].forEach((axisRatio, axis) =>
            expect(features[i * 3 + axis]).toBeCloseTo(step * 5 * axisRatio / 200, 10));
    });
    const translated: CircuitMapDto = { ...map, samples: { middle_line: map.samples.middle_line!.map((p) =>
        ({ ...p, x: p.x + 8000, y: p.y - 7000, z: p.z + 4000 })) } };
    drivingCenterlineInput(translated, game, 'monza', 0.1255, config)!.forEach((value, i) =>
        expect(value).toBeCloseTo(features[i], 10));
});

it.each([0, 1])('wraps both sides at lap position %s without a duplicate origin', (position) => {
    const map = circuitMapFixture();
    map.samples.middle_line = map.samples.middle_line!.filter(({ bin }) => bin % 250 === 0)
        .map((point) => ({ ...point, x: 10 * point.x, y: 10 * point.y }));
    const features = drivingCenterlineInput(map, 'acc', 'monza', position)!;
    for (let i = 0; i < 50; i++) {
        expect(features[i * 3]).toBeCloseTo(0, 10);
        expect(features[i * 3 + 1]).toBeCloseTo((50 - i) * 0.05, 10);
        expect(features[(50 + i) * 3]).toBeCloseTo((i + 1) * 0.05, 10);
        expect(features[(50 + i) * 3 + 1]).toBeCloseTo(0, 10);
    }
    expect(features.every(Number.isFinite)).toBe(true);
});

it('accumulates 3D distance through corners even when lap progress is unevenly spaced', () => {
    const map = circuitMapFixture();
    const positions = [0, 0.1, 0.6, 0.9];
    map.samples.middle_line = map.samples.middle_line!.filter(({ bin }) => bin % 250 === 0)
        .map((point, i) => ({ ...point, normalized_position: positions[i], y: point.y * 1.8, z: point.y * 2.4 }));
    const [start] = map.samples.middle_line;
    map.samples.middle_line.push({ ...start, normalized_position: 1, bin: 1000 });

    const features = drivingCenterlineInput(map, 'acc', 'monza', 0.08)!;
    for (let i = 0; i < 50; i++) {
        const behind = (50 - i) * 5;
        const ahead = (i + 1) * 5;
        const beyondStart = Math.max(0, behind - 80);
        const beyondCorner = Math.max(0, ahead - 20);
        const forward = (50 + i) * 3;
        expect(features[i * 3]).toBeCloseTo(-Math.min(80, behind) / 100, 10);
        expect(features[i * 3 + 1]).toBeCloseTo(beyondStart * 0.6 / 100, 10);
        expect(features[i * 3 + 2]).toBeCloseTo(beyondStart * 0.8 / 100, 10);
        expect(features[forward]).toBeCloseTo(Math.min(20, ahead) / 100, 10);
        expect(features[forward + 1]).toBeCloseTo(beyondCorner * 0.6 / 100, 10);
        expect(features[forward + 2]).toBeCloseTo(beyondCorner * 0.8 / 100, 10);
    }
});

it('ignores map resolution and preserves offsets larger than the input scale', () => {
    const map = circuitMapFixture();
    const config = cloneConfig();
    config.observation.centerlineScale = 1;
    const features = drivingCenterlineInput(map, 'acc', 'monza', 0.1255, config);
    for (const resolution of [0, 2000]) {
        expect(drivingCenterlineInput({ ...map, resolution }, 'acc', 'monza', 0.1255, config)).toEqual(features);
    }
    expect(features?.[147]).toBeCloseTo(-5, 10);
    expect(features?.[150]).toBeCloseTo(5, 10);
});

it('uses each capture’s lap progress to encode its own centerline window', () => {
    const { live, vision, circuitMap } = trainingFixture();
    const config = cloneConfig();
    config.segmentationLabels = [...vision.vision!.classNames];
    const read = () => readDrivingObservation(live, vision, circuitMap, 50, vision.capturedAt, config).observation!;
    // The live telemetry can be newer than the sample paired with the capture.
    live.currentTelemetry = { ...live.currentTelemetry, Graphics_normalized_car_position: 0.75,
        Graphics_car_coordinates: [{ x: 10000, y: -10000, z: 2000 }], Physics_speed_kmh: 200 };
    const before = read();
    const expectedBefore = drivingCenterlineInput(circuitMap, 'acc', 'monza', 0.25)!;
    expect(before.features.slice(63, 363)).toEqual(expectedBefore);
    vision.telemetry!.currentTelemetry = { ...vision.telemetry!.currentTelemetry,
        Graphics_car_coordinates: [{ x: -5600, y: 8400, z: 1230 }] };
    expect(read().features).toEqual(before.features);
    vision.telemetry!.currentTelemetry = { ...vision.telemetry!.currentTelemetry, Physics_speed_kmh: 0 };
    const stopped = read();
    expect(stopped.speed).toBe(0);
    expect(stopped.features.slice(63, 363)).toEqual(expectedBefore);
    const memory = new DrivingMemory(config);
    memory.encode(before);
    vision.capturedAt = live.receivedAt = vision.telemetry!.receivedAt = 1200;
    vision.telemetry!.currentTelemetry = { ...vision.telemetry!.currentTelemetry, Graphics_normalized_car_position: 0.26,
        Physics_speed_kmh: 54 };
    const after = read();
    const expectedAfter = drivingCenterlineInput(circuitMap, 'acc', 'monza', 0.26)!;
    expect(after.features.slice(63, 363)).toEqual(expectedAfter);
    expect(expectedAfter).not.toEqual(expectedBefore);
    const input = assembleDrivingInput(memory.encode(after), config);
    const offset = 2 + 63 + config.network.cameraProjectionUnits;
    expect(input.steps).toBe(2);
    expect(input.features.slice(offset, offset + 300)).toEqual(expectedBefore);
    expect(input.features.slice(drivingPolicyInputs(config) + offset, drivingPolicyInputs(config) + offset + 300)).toEqual(expectedAfter);
    expect(drivingFeatureSizes(config).centerline).toBe(300);
    expect(drivingObservationInputs(config)).toBe(364);
    expect(drivingPolicyInputs(config)).toBe(622);
});

it('uses the same centerline window at different recorded speeds', () => {
    const { live, observation, circuitMap } = trainingFixture();
    const rows = [0, 72].map((speed, i) => JSON.stringify({ ...live.currentTelemetry,
        Physics_speed_kmh: speed, Graphics_analyst_session_time: i }));
    const recording = parseRecordedDrivingSession(rows.join('\n'), 'acc');
    const read = (index: number) => readRecordedDrivingObservation(recording, recording.rows[index], observation.vision,
        circuitMap, 50, cloneConfig()).observation!;
    const stopped = read(0), moving = read(1);
    expect(stopped.speed).toBe(0);
    expect(moving.speed).toBe(72);
    expect(stopped.features.slice(63, 363)).toEqual(observation.features.slice(63, 363));
    expect(moving.features.slice(63, 363)).toEqual(observation.features.slice(63, 363));
});

it.each(['missing', 'empty', 'single', 'collapsed', 'invalid coordinates', 'wrong game', 'wrong circuit'])(
    'requires a usable matching centerline for %s map data', (fault) => {
        const { live, vision } = trainingFixture();
        let map: CircuitMapDto | null = circuitMapFixture();
        if (fault === 'missing') map = null;
        if (fault === 'empty') map!.samples.middle_line = [];
        if (fault === 'single') map!.samples.middle_line = map!.samples.middle_line!.slice(0, 1);
        if (fault === 'collapsed') map!.samples.middle_line = map!.samples.middle_line!.map((p) => ({ ...p, x: 10, y: 20, z: 30 }));
        if (fault === 'invalid coordinates') map!.samples.middle_line!.forEach((p) => { p.x = NaN; });
        if (fault === 'wrong game') map!.game = 'iracing';
        if (fault === 'wrong circuit') map!.source_track_key = 'spa';
        const result = readDrivingObservation(live, vision, map, 50, 1000);
        expect(result.error).toMatch(/centerline/);
        expect(result.observation).toBeUndefined();
        expect(result.telemetry?.speed).toBe(108);
    });

it('uses the centerline without a reference lap, track boundaries or a position prediction', () => {
    const { live, vision, circuitMap } = trainingFixture();
    delete vision.position;
    const { observation } = readDrivingObservation(live, vision, circuitMap, 50, 1000);
    expect(observation?.features.slice(63, 363)).toEqual(drivingCenterlineInput(circuitMap, 'acc', 'monza', 0.25));
    expect(observation).not.toHaveProperty('reference');
    expect(observation).not.toHaveProperty('referenceSpeed');
    expect(observation?.offTrack).toBeNull();
});

it('removes reference speed from blank models and explains incompatible learned weights', () => {
    const current = emptyTrainingDocument();
    const legacy = emptyTrainingDocument();
    legacy.configuration.observation.features.unshift('referenceSpeed');
    expect(readTrainingDocument(legacy)).toEqual(current);
    expect(legacy.configuration.observation.features[0]).toBe('referenceSpeed');
    expect(() => readTrainingDocument({ ...legacy, model: { steps: 1 } })).toThrow(/reference speed.*New model/i);
});

it('matches ACC display names and reads an updated selected centerline', () => {
    const map = circuitMapFixture();
    delete map.source_track_key;
    map.circuit_name = 'Autodromo Nazionale Monza';
    const before = drivingCenterlineInput(map, 'acc', 'monza', 0.25)!;
    const changed: CircuitMapDto = { ...map, samples: { middle_line: map.samples.middle_line!.map((p) => ({ ...p, x: p.x + p.y })) } };
    const after = drivingCenterlineInput(changed, 'acc', 'monza', 0.25)!;
    expect(before).toHaveLength(300);
    expect(before[150]).toBeCloseTo(0, 10);
    expect(before[151]).toBeCloseTo(0.05, 10);
    expect(after[150]).toBeCloseTo(0.05 / Math.SQRT2, 10);
    expect(after[151]).toBeCloseTo(0.05 / Math.SQRT2, 10);
});

it.each(['old layout', 'missing feature', 'wrong encoding', 'wrong steps', 'wrong spacing', 'zero scale'])(
    'rejects %s model configuration without migration', (fault) => {
        const document = emptyTrainingDocument();
        const observation: any = document.configuration.observation;
        if (fault === 'old layout' || fault === 'missing feature') {
            observation.features = observation.features.filter((name: string) => name !== 'centerline');
        }
        if (fault === 'old layout') {
            delete observation.centerlineEncoding;
            delete observation.centerlineStepsPerSide;
            delete observation.centerlineStepMeters;
            delete observation.centerlineScale;
        }
        if (fault === 'wrong encoding') observation.centerlineEncoding = 'absolute-xyz';
        if (fault === 'wrong steps') observation.centerlineStepsPerSide = 49;
        if (fault === 'wrong spacing') observation.centerlineStepMeters = 2.5;
        if (fault === 'zero scale') observation.centerlineScale = 0;
        const original = JSON.stringify(document);
        expect(() => readTrainingDocument(document)).toThrow(/configuration/);
        expect(JSON.stringify(document)).toBe(original);
    });

it('upgrades the previous centerline encoding on blank documents and rejects trained checkpoints', () => {
    const current = emptyTrainingDocument();
    current.configuration.aggression = 75;
    const { centerlineStepMeters, ...observation } = current.configuration.observation;
    const document = { ...current, configuration: { ...current.configuration,
        observation: { ...observation, centerlineEncoding: 'fixed-map-resolution-relative-xyz' } } };
    const original = JSON.stringify(document);
    const restored = readTrainingDocument(document);
    expect(restored).toEqual(current);
    expect(restored.configuration.observation.centerlineStepMeters).toBe(centerlineStepMeters);
    expect(() => readTrainingDocument({ ...document, model: { steps: 1 } }))
        .toThrow(/previous centerline encoding.*Create a new model file/);
    expect(JSON.stringify(document)).toBe(original);
});

it('requires a new model file for the earlier map-resolution encoding', () => {
    const document = emptyTrainingDocument();
    document.configuration.observation.centerlineEncoding = 'map-resolution-relative-xyz';
    expect(() => readTrainingDocument(document)).toThrow(/previous centerline encoding.*Create a new model file/);
});
