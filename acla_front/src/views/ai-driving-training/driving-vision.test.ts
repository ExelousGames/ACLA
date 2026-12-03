import { TrackVisionModel } from 'views/live-session/track-vision/track-vision-model';
import type { SegmentResult, VisionResult } from 'views/live-session/track-vision/track-vision-types';
import { DRIVING_VISION_HEIGHT, DRIVING_VISION_LABELS, DRIVING_VISION_WIDTH, encodeDrivingVisionFrame,
    isDrivingVisionFrame, RecordedDrivingVision } from './driving-vision';

jest.mock('views/live-session/track-vision/track-vision-model', () => ({
    TrackVisionModel: { loadBackend: jest.fn(), loadBuiltin: jest.fn() },
}));

const capture = (segment: VisionResult, depth: VisionResult) => ({ width: 640, height: 320, detections: { segment, depth } });
const segment: Extract<VisionResult, SegmentResult> = {
    task: 'segment', width: 24, height: 24, classNames: ['Car pack', 'ASPHALT', 'Fence'], inferenceMs: 0, instances: [],
};
const depth: VisionResult & { values: Float32Array } = { task: 'depth', width: 12, height: 12, scale: 'relative', classNames: [], inferenceMs: 0,
    values: new Float32Array(144).fill(0.5) };

beforeEach(() => jest.resetAllMocks());

it('aligns both result grids to the capture and preserves independent overlapping semantic coverage', () => {
    const instance = (classId: number, pixels: number[]): SegmentResult['instances'][number] => {
        const mask = new Uint8Array(segment.width * segment.height);
        for (const pixel of pixels) mask[pixel] = 1;
        return { classId, confidence: 0.8, box: [0, 0, 1, 1], mask };
    };
    const width = 24, top = 6, pixel = top * width;
    const car = instance(0, [pixel]);
    const road = instance(1, [pixel, pixel + 1, pixel + width, pixel + width + 1]);
    const fenceInPadding = instance(2, [0]);
    const depths = new Float32Array(depth.values);
    // Use the depth model's rectangle even though it differs from segmentation's letterbox.
    depths[24] = 0.25;
    depths[25] = NaN;
    const frame = encodeDrivingVisionFrame(capture({ ...segment, instances: [car, car, road, fenceInPadding] }, {
        ...depth, values: depths, imageRect: [0, 1 / 6, 1, 0.5],
    }));
    const plane = DRIVING_VISION_WIDTH * DRIVING_VISION_HEIGHT;
    const channel = (label: typeof DRIVING_VISION_LABELS[number], cell = 0) =>
        frame.features[DRIVING_VISION_LABELS.indexOf(label) * plane + cell];
    expect(isDrivingVisionFrame(frame)).toBe(true);
    expect(channel('Track')).toBe(1);
    expect(channel('Traffic')).toBe(0.25);
    expect(channel('Traffic', 1)).toBe(0);
    expect(channel('Barrier')).toBe(0);
    expect(channel('Relative depth')).toBe(0.25);
    expect(channel('Relative depth', 1)).toBe(0);
    expect(channel('Relative depth', 2)).toBe(0.5);
});

it('rejects a capture missing relative depth instead of populating a synthetic vision frame', () => {
    expect(() => encodeDrivingVisionFrame({ width: 640, height: 320, detections: { segment } })).toThrow('same capture');
    expect(() => encodeDrivingVisionFrame(capture(segment, { ...depth, scale: 'metric' }))).toThrow('relative depth');
    expect(() => encodeDrivingVisionFrame(capture(segment, { ...depth, values: undefined }))).toThrow('waiting');
    expect(() => encodeDrivingVisionFrame(capture(segment, { ...depth, values: new Float32Array(144) }))).toThrow('No usable');
});

it('keeps a fixed policy channel for every Track Vision label regardless of catalogue order', () => {
    const labels = ['fence', 'Outfield asphalt road', 'car', 'curb', 'other', 'track', 'grass', 'car pack', 'sand', 'CAR  INTERIOR'];
    const channels = ['Barrier', 'Runoff', 'Traffic', 'Curb', 'Other', 'Track', 'Runoff', 'Traffic', 'Runoff', 'Interior'] as const;
    const instances = labels.map((_, classId): SegmentResult['instances'][number] => {
        const mask = new Uint8Array(segment.width * segment.height);
        mask[6 * segment.width + classId * 2] = 1;
        return { classId, confidence: 0.9, box: [0, 0, 1, 1], mask };
    });
    const { features } = encodeDrivingVisionFrame(capture({ ...segment, classNames: labels, instances }, depth));
    const plane = DRIVING_VISION_WIDTH * DRIVING_VISION_HEIGHT;
    channels.forEach((label, column) => {
        expect(features[DRIVING_VISION_LABELS.indexOf(label) * plane + column]).toBe(0.25);
    });
});

it('runs independent recorded model sessions on the same source and releases their results', async () => {
    const mockLoadedModel = (result: VisionResult) => ({ detect: jest.fn().mockResolvedValue(result), dispose: jest.fn().mockResolvedValue(undefined) });
    const frameReleased = jest.fn().mockResolvedValue(undefined);
    const segmentModel = mockLoadedModel({ ...segment, gpu: { dispose: frameReleased } as unknown as SegmentResult['gpu'], readbackMs: 0 });
    const depthModel = mockLoadedModel(depth);
    const secondSegmentModel = mockLoadedModel(segment);
    const secondDepthModel = mockLoadedModel(depth);
    (TrackVisionModel.loadBackend as jest.Mock).mockResolvedValueOnce(segmentModel).mockResolvedValueOnce(secondSegmentModel);
    (TrackVisionModel.loadBuiltin as jest.Mock).mockResolvedValueOnce(depthModel).mockResolvedValueOnce(secondDepthModel);
    const first = await RecordedDrivingVision.create();
    const second = await RecordedDrivingVision.create();
    const source = document.createElement('canvas');
    source.width = 640;
    source.height = 320;

    await expect(first.detect(source)).resolves.toMatchObject({ features: expect.any(Float32Array) });
    expect(TrackVisionModel.loadBackend).toHaveBeenCalledTimes(2);
    expect(TrackVisionModel.loadBuiltin).toHaveBeenNthCalledWith(2, 'depth');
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
