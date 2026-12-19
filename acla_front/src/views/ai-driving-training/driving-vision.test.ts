import { VisionModel } from 'common/vision/vision-model';
import { readDepthWeights, readSegmentationWeights } from 'common/vision/vision-weights';
import type { SegmentResult, VisionResult } from 'common/vision/vision-types';
import { DRIVING_VISION_HEIGHT, DRIVING_VISION_WIDTH, drivingVisionInputs, encodeDrivingVisionFrame,
    isDrivingVisionFrame, loadRecordedVisionWeights, RecordedDrivingVision } from './driving-vision';
import { archiveRecordedVisionFrame, restoreRecordedVisionFrame } from './driving-recorded-input-archive';

jest.mock('common/vision/vision-model', () => ({ VisionModel: { load: jest.fn() } }));
jest.mock('common/vision/vision-weights', () => ({ readDepthWeights: jest.fn(), readSegmentationWeights: jest.fn() }));

const capture = (segment: VisionResult, depth: VisionResult) => ({ width: 640, height: 320, detections: { segment, depth } });
const surfaceLabels = ['Car pack', 'ASPHALT', 'Fence'];
const drivingUseLabels = ['alternative road', 'directly drivable'];
const segment: Extract<VisionResult, SegmentResult> = {
    task: 'segment', width: 128, height: 144, classNames: [...surfaceLabels, ...drivingUseLabels], inferenceMs: 0, instances: [],
    segmentationLayers: [{ name: 'road-surface', classNames: surfaceLabels }, { name: 'driving-use', classNames: drivingUseLabels }],
};
const withLabels = (surface: string[], companion = drivingUseLabels) => ({
    ...segment, classNames: [...surface, ...companion],
    segmentationLayers: [{ name: 'road-surface', classNames: surface }, { name: 'driving-use', classNames: companion }],
});
const depth: VisionResult & { values: Float32Array } = { task: 'depth', width: 12, height: 12, scale: 'relative', classNames: [], inferenceMs: 0,
    values: new Float32Array(144).fill(0.5) };

beforeEach(() => {
    jest.resetAllMocks();
    (readSegmentationWeights as jest.Mock).mockResolvedValue({ task: 'segment',
        graphs: [{ bytes: new ArrayBuffer(16) }, { bytes: new ArrayBuffer(24) }] });
    (readDepthWeights as jest.Mock).mockResolvedValue({ task: 'depth', graphs: [{ bytes: new ArrayBuffer(8) }] });
});

it('aligns segmentation and depth to the capture and preserves overlapping classes from different layers', () => {
    const instance = (classId: number, pixels: number[]): SegmentResult['instances'][number] => {
        const mask = new Uint8Array(segment.width * segment.height);
        for (const pixel of pixels) mask[pixel] = 1;
        return { classId, confidence: 0.8, box: [0, 0, 1, 1], mask };
    };
    const { width, height } = segment, top = height / 4, pixel = top * width;
    const car = instance(0, [pixel]);
    const road = instance(1, [pixel, pixel + 1, pixel + width, pixel + width + 1]);
    const fenceInPadding = instance(2, [0]);
    const alternative = instance(3, [pixel + 2, pixel + 3, pixel + width + 2, pixel + width + 3]);
    const directlyDrivable = instance(4, [pixel, pixel + 1]);
    const depths = new Float32Array(64 * 72).fill(0.5);
    // Use the depth model's rectangle even though it differs from segmentation's letterbox.
    depths[64 * 12] = 0.25;
    depths[64 * 12 + 1] = NaN;
    const frame = encodeDrivingVisionFrame(capture({ ...segment, instances: [car, car, road, fenceInPadding, alternative, directlyDrivable] }, {
        ...depth, width: 64, height: 72, values: depths, imageRect: [0, 1 / 6, 1, 0.5],
    }));
    const plane = DRIVING_VISION_WIDTH * DRIVING_VISION_HEIGHT;
    const channel = (index: number, cell = 0) => frame.features[index * plane + cell];
    expect(isDrivingVisionFrame(frame)).toBe(true);
    expect(frame.classNames).toEqual(['Car pack', 'ASPHALT', 'Fence', 'alternative road', 'directly drivable']);
    expect(channel(1)).toBe(1);
    expect(channel(0)).toBe(0.25);
    expect(channel(0, 1)).toBe(0);
    expect(channel(2)).toBe(0);
    expect(channel(3)).toBe(0);
    expect(channel(3, 1)).toBe(1);
    expect(channel(4)).toBe(0.5);
    expect(channel(4, 1)).toBe(0);
    expect(channel(5)).toBe(0.25);
    expect(channel(5, 1)).toBe(0);
    expect(channel(5, 2)).toBe(0.5);
});

it('fills all 64 × 36 pixels of both inputs when the source predictions are smaller', () => {
    const mask = new Uint8Array(4).fill(1);
    const frame = encodeDrivingVisionFrame(capture({
        ...withLabels(['Track']), width: 2, height: 2, imageRect: [0, 0, 1, 1],
        instances: [{ mask, classId: 0, confidence: 1, box: [0, 0, 1, 1] }],
    }, {
        ...depth, width: 2, height: 2, values: new Float32Array([0.25, 0.5, 0.75, 1]), imageRect: [0, 0, 1, 1],
    }));
    const pixels = 64 * 36;
    expect(frame.features.slice(0, pixels).every(value => value === 1)).toBe(true);
    const depthPlane = frame.features.slice(frame.classNames.length * pixels);
    expect(depthPlane).toHaveLength(pixels);
    expect(depthPlane.every((value, i) => {
        const bottom = Math.floor(i / 64) >= 18, right = i % 64 >= 32;
        return value === 0.25 + 0.5 * Number(bottom) + 0.25 * Number(right);
    })).toBe(true);
});

it('rejects a capture missing relative depth instead of populating a synthetic vision frame', () => {
    expect(() => encodeDrivingVisionFrame({ width: 640, height: 320, detections: { segment } })).toThrow('same capture');
    expect(() => encodeDrivingVisionFrame(capture(segment, { ...depth, scale: 'metric' }))).toThrow('relative depth');
    expect(() => encodeDrivingVisionFrame(capture(segment, { ...depth, values: undefined }))).toThrow('waiting');
    expect(() => encodeDrivingVisionFrame(capture(segment, { ...depth, values: new Float32Array(144) }))).toThrow('No usable');
});

it('keeps every model label in class-ID order and ignores predictions for undeclared IDs', () => {
    const labels = ['fence', 'Outfield asphalt road', 'car', 'curb', 'other', 'track', 'grass', 'car pack', 'sand', 'CAR  INTERIOR',
        ...Array.from({ length: 27 }, (_, i) => `Model class ${i + 10}`)];
    const instance = (classId: number, column: number): SegmentResult['instances'][number] => {
        const mask = new Uint8Array(segment.width * segment.height);
        mask[segment.height / 4 * segment.width + column * 2] = 1;
        return { classId, confidence: 0.9, box: [0, 0, 1, 1], mask };
    };
    const instances = labels.map((_, classId) => instance(classId, classId));
    instances.push(instance(32, 0), instance(37, 37), instance(-1, 37), instance(1.5, 37));
    const frame = encodeDrivingVisionFrame(capture({ ...withLabels(labels.slice(0, 32), labels.slice(32)), instances }, depth));
    const plane = DRIVING_VISION_WIDTH * DRIVING_VISION_HEIGHT;
    expect(frame.classNames).toEqual(labels);
    expect(frame.classNames).not.toBe(labels);
    expect(frame.features).toHaveLength(drivingVisionInputs(labels.length));
    labels.forEach((_, classId) => {
        expect(frame.features[classId * plane + classId]).toBe(0.25);
        expect(frame.features[classId * plane + 37]).toBe(0);
    });
    expect(frame.features[32 * plane]).toBe(0.25);
    expect(frame.features[32]).toBe(0);
    expect(frame.features[labels.length * plane]).toBe(0.5);
});

it('requires declared model labels even when the capture has no detections', () => {
    for (const classNames of [[], ['   '], ['track', 'track'], Array<string>(2)]) {
        expect(() => encodeDrivingVisionFrame(capture({ ...segment, classNames }, depth))).toThrow('valid labels');
    }
    const frame = encodeDrivingVisionFrame(capture(segment, depth));
    expect(frame.classNames).toEqual(segment.classNames);
    const depthOffset = segment.classNames.length * DRIVING_VISION_WIDTH * DRIVING_VISION_HEIGHT;
    expect(frame.features.subarray(0, depthOffset).every((value) => value === 0)).toBe(true);
});

it('rejects old unlayered results, partial layer sets, and class names out of layer order', () => {
    for (const segmentationLayers of [undefined, segment.segmentationLayers!.slice(0, 1), [...segment.segmentationLayers!].reverse(),
        segment.segmentationLayers!.map((layer) => ({ ...layer, name: 'road-surface' }))]) {
        expect(() => encodeDrivingVisionFrame(capture({ ...segment, segmentationLayers }, depth))).toThrow('complete segmentation layer set');
    }
});

it('archives the literal model labels and feature planes together', async () => {
    const frame = encodeDrivingVisionFrame(capture(withLabels(['Asphalt road', 'Bordúre', '道路']), depth));
    const archive = archiveRecordedVisionFrame(frame);
    expect(archive.classNames).toBe(frame.classNames);
    await expect(restoreRecordedVisionFrame(archive)).resolves.toEqual(frame);
});

const mockLoadedModel = (result: VisionResult) => ({ detect: jest.fn().mockResolvedValue(result), dispose: jest.fn().mockResolvedValue(undefined) });

it('creates fresh segmentation and depth sessions for every worker from the same snapshot', async () => {
    const first = [mockLoadedModel(segment), mockLoadedModel(depth)];
    const second = [mockLoadedModel(segment), mockLoadedModel(depth)];
    for (const model of [...first, ...second]) (VisionModel.load as jest.Mock).mockResolvedValueOnce(model);
    const snapshot = await loadRecordedVisionWeights();
    expect(snapshot.segmentation.graphs.map(graph => graph.bytes.size)).toEqual([16, 24]);
    expect(snapshot.depth.graphs[0].bytes).toBeInstanceOf(Blob);
    const [a, b] = await Promise.all([RecordedDrivingVision.create(snapshot), RecordedDrivingVision.create(snapshot)]);
    expect(readSegmentationWeights).toHaveBeenCalledTimes(1);
    expect(readDepthWeights).toHaveBeenCalledTimes(1);
    expect(jest.mocked(VisionModel.load).mock.calls.map(([model]) => model.task))
        .toEqual(['segment', 'depth', 'segment', 'depth']);

    await a.dispose();
    const source = { width: 640, height: 320 } as OffscreenCanvas;
    await b.detect(source);
    for (const model of first) {
        expect(model.dispose).toHaveBeenCalledTimes(1);
        expect(model.detect).not.toHaveBeenCalled();
    }
    for (const model of second) {
        expect(model.dispose).not.toHaveBeenCalled();
        expect(model.detect).toHaveBeenCalledWith(source, 0.5);
    }
    await b.dispose();
    for (const model of second) expect(model.dispose).toHaveBeenCalledTimes(1);
});

it('runs independent recorded model sessions on the same source and releases their results', async () => {
    const frameReleased = jest.fn().mockResolvedValue(undefined);
    const segmentModel = mockLoadedModel({ ...segment, gpu: { dispose: frameReleased } as unknown as SegmentResult['gpu'], readbackMs: 0 });
    const depthModel = mockLoadedModel(depth);
    const secondSegmentModel = mockLoadedModel(segment);
    const secondDepthModel = mockLoadedModel(depth);
    (VisionModel.load as jest.Mock).mockResolvedValueOnce(segmentModel).mockResolvedValueOnce(depthModel)
        .mockResolvedValueOnce(secondSegmentModel).mockResolvedValueOnce(secondDepthModel);
    const first = await RecordedDrivingVision.create();
    const second = await RecordedDrivingVision.create();
    const source = document.createElement('canvas');
    source.width = 640;
    source.height = 320;

    await expect(first.detect(source)).resolves.toMatchObject({ classNames: segment.classNames, features: expect.any(Float32Array) });
    expect(readSegmentationWeights).toHaveBeenCalledTimes(2);
    expect(readDepthWeights).toHaveBeenNthCalledWith(2, 'depth');
    expect(segmentModel.detect).toHaveBeenCalledWith(source, 0.5);
    expect(depthModel.detect).toHaveBeenCalledWith(source, 0.5);
    expect(secondSegmentModel.detect).not.toHaveBeenCalled();
    expect(frameReleased).toHaveBeenCalledTimes(1);
    depthModel.detect.mockRejectedValueOnce(new Error('Model failed'));
    await expect(first.detect(source)).rejects.toThrow('Model failed');
    expect(frameReleased).toHaveBeenCalledTimes(2);

    await first.dispose();
    expect(depthModel.dispose).toHaveBeenCalledTimes(1);
    expect(segmentModel.dispose).toHaveBeenCalledTimes(1);
    expect(secondDepthModel.dispose).not.toHaveBeenCalled();
    await second.dispose();
});
