import type { TrackVisionHandle } from 'views/live-session/track-vision/LiveTrackVision';
import type { TrackVisionDetection } from 'views/live-session/track-vision/track-vision-types';
import { LiveDrivingVisionReader } from './live-driving-vision';
import { trainingFixture, withFixtureVision } from './training-fixtures';

function publicationSource() {
    let current: TrackVisionDetection | null = null;
    const listeners = new Set<() => void>();
    const source: TrackVisionHandle = {
        getComponentName: () => 'track-vision',
        getLatestDetection: () => current,
        getTimingSnapshot: () => null,
        requestDepthValues: async () => undefined,
        subscribeDetection: (listener) => {
            listeners.add(listener);
            return () => { listeners.delete(listener); };
        },
    };
    const publish = (frame: TrackVisionDetection | null) => {
        current = frame;
        listeners.forEach((listener) => listener());
    };
    return { publish, source, listeners };
}

it('keeps the three consecutive publications immediately preceding the latest frame between reads', () => {
    const reader = new LiveDrivingVisionReader();
    const { publish, source } = publicationSource();
    expect(reader.read(source)).toBeNull();
    const { vision } = trainingFixture();
    for (const capturedAt of [1000, 1175, 1380, 1590, 1790]) publish({ ...vision, capturedAt });

    expect(reader.read(source)?.capturedAt).toBe(1790);
    expect(reader.getHistory().map(({ capturedAt }) => capturedAt)).toEqual([1175, 1380, 1590]);
    expect(reader.getHistory().every((frame) => !('position' in frame))).toBe(true);
});

it('updates a late depth readback in place and clears history when the source stops or changes', () => {
    const reader = new LiveDrivingVisionReader();
    const { publish, source, listeners } = publicationSource();
    const { vision } = trainingFixture();
    reader.read(source);
    publish({ ...vision, detections: { segment: vision.detections.segment } });
    expect(reader.read(source)?.vision).toBeUndefined();
    publish(vision);
    const encoded = reader.read(source)?.vision;
    expect(encoded).toBeDefined();
    expect(reader.getHistory()).toEqual([]);
    publish({ ...vision, capturedAt: 1200 });
    expect(reader.getHistory()).toEqual([expect.objectContaining({ capturedAt: 1000, vision: encoded })]);

    publish(null);
    publish({ ...vision, capturedAt: 1400 });
    expect(reader.getHistory()).toEqual([]);
    expect(reader.read(publicationSource().source)).toBeNull();
    expect(listeners.size).toBe(0);
    expect(reader.getHistory()).toEqual([]);
});

it('publishes the same layered feature grid for a live Kestrel observation and does not accept an unlayered capture', () => {
    const reader = new LiveDrivingVisionReader();
    const { publish, source } = publicationSource();
    const { vision } = trainingFixture();
    const segment = vision.detections.segment!;
    expect(segment.task).toBe('segment');
    if (segment.task !== 'segment') throw new Error('Missing fixture segmentation.');

    reader.read(source);
    publish({ ...vision, detections: { ...vision.detections, segment: { ...segment, segmentationLayers: undefined } } });
    expect(reader.read(source)).toMatchObject({ visionError: expect.stringContaining('complete segmentation layer set') });
    expect(reader.read(source)?.vision).toBeUndefined();

    publish(vision);
    expect(reader.read(source)?.vision).toEqual(vision.vision);
    expect(reader.read(source)?.vision?.classNames).toEqual(['road', 'car', 'alternative road', 'directly drivable']);
});

it('reuses paired vision and telemetry across polls and rejects invalid captures', () => {
    const reader = new LiveDrivingVisionReader();
    const { publish, source } = publicationSource();
    const { vision, observation, circuitMap } = trainingFixture();
    const config = withFixtureVision();
    reader.read(source);
    publish(vision);
    publish({ ...vision, capturedAt: 1200, telemetry: { ...vision.telemetry!, receivedAt: 1220 } });
    publish({ ...vision, capturedAt: 1400 });

    const [original, invalid] = reader.readHistory(circuitMap, 50, config);
    expect(original).toEqual({
        capturedAt: 1000, measuredAt: 1000, vision: observation.vision, features: observation.features, session: expect.any(String),
        centerlineKey: observation.centerlineKey, context: expect.any(Object), normalizedPosition: expect.any(Number),
    });
    expect(invalid).toBeNull();
    expect(reader.readHistory(circuitMap, 50, config)[0]).toBe(original);
    expect(reader.readHistory(null, 50, config)).toEqual([null, null]);

    const updatedMap = { ...circuitMap, updated_at: '2026-01-01T00:00:00Z' };
    const [updated] = reader.readHistory(updatedMap, 50, config);
    expect(updated!.centerlineKey).not.toBe(original!.centerlineKey);
    config.segmentationLabels = [...config.segmentationLabels].reverse();
    expect(reader.readHistory(updatedMap, 50, config)).toEqual([null, null]);
});
