import { countLabelsWithDepth, filteredFrame, filteredMasks } from './pipeline-visuals';
import type { AmodalMask } from './amodal-masks';
import type { TrackVisionFrame } from './track-vision-types';

it('retains cockpit masks and their depth for downstream filtering without mutating detections', () => {
    const track = { classId: 0, confidence: 0.9, box: [0, 0, 1, 1] as [number, number, number, number], mask: new Uint8Array(16).fill(1) };
    const interior = { ...track, classId: 1, confidence: 0.5, mask: Uint8Array.from({ length: 16 }, (_, i) => Number(i % 4 === 0)) };
    const rejected = { ...track, classId: 2, confidence: 0.6 };
    const depth = Float32Array.from([10, NaN, 0, 201, 10, 20, 30, 40, 10, 20, 30, 40, 10, 20, 30, 40]);
    const frame: TrackVisionFrame = { capturedAt: 0, width: 640, height: 640, detections: {
        segment: { task: 'segment', width: 4, height: 4, classNames: ['track', 'car interior', 'grass'],
            inferenceMs: 1, instances: [track, interior, rejected] },
        depth: { task: 'depth', width: 4, height: 4, classNames: [], inferenceMs: 1, values: depth },
    } };
    const masks = filteredMasks(frame);
    expect(masks).toHaveLength(2);
    expect(masks.find(({ label }) => label === 'track')!.mask).toEqual(track.mask);
    expect(masks.find(({ label }) => label === 'car interior')!.mask).toEqual(interior.mask);
    expect(countLabelsWithDepth(masks)).toBe(2);
    const filtered = filteredFrame(frame, masks).detections.segment;
    expect(filtered?.task === 'segment' && filtered.instances.find(({ classId }) => classId === 0)!.box).toEqual([0, 0, 1, 1]);
    expect(track.mask).toEqual(new Uint8Array(16).fill(1));
    expect(frame.detections.segment?.task === 'segment' && frame.detections.segment.instances).toHaveLength(3);
    expect(frame.detections.depth?.task === 'depth' && frame.detections.depth.values).toBe(depth);
    const lowerConfidenceFrame: TrackVisionFrame = { ...frame, detections: { ...frame.detections,
        segment: { task: 'segment', width: 4, height: 4, classNames: ['track', 'car interior', 'grass'],
            inferenceMs: 1, instances: [interior, rejected] },
    } };
    expect(filteredMasks(lowerConfidenceFrame).map(({ label }) => label)).toEqual(['car interior']);
    expect(filteredMasks({ ...lowerConfidenceFrame, filterConfidence: 0.6 }).map(({ label }) => label).sort())
        .toEqual(['car interior', 'grass']);
    expect(filteredMasks({ ...frame, filterConfidence: 0.95 }).map(({ label }) => label)).toEqual(['car interior']);
});

it('counts each label once and excludes labels with only hidden or invalid depth samples', () => {
    const mask = (classId: number, values: number[], hidden = [0, 0, 0, 0]): AmodalMask => ({
        classId, label: `label ${classId}`, confidence: 0.9, box: [0, 0, 1, 1], bounds: [0, 0, 2, 2],
        mask: new Uint8Array(4).fill(1), depths: Float32Array.from(values), hiddenMask: Uint8Array.from(hidden),
        visibleMask: Uint8Array.from(hidden, (value) => 1 - value),
    });
    expect(countLabelsWithDepth([
        mask(0, [10, 20, 0, 0]),
        mask(0, [30, 40, 0, 0]),
        mask(1, [0, NaN, Infinity, 201]),
        mask(2, [50, 0, 0, 0], [1, 0, 0, 0]),
    ])).toBe(1);
    expect(countLabelsWithDepth([])).toBe(0);
    expect(filteredMasks(null)).toEqual([]);
});
