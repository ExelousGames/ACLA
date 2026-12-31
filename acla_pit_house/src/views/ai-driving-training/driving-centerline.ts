import type { CircuitMapBinSample, CircuitMapDto } from 'views/circuit-maps/circuit-map-types';
import { getLiveMapMiddleLine, getLiveMapSegment } from 'views/live-session/live-map-data';
import { getAccTelemetryTrackKey } from 'views/session-shared/visualization/charts/circuitTrackLayout';
import { DEFAULT_DRIVING_CONFIG } from './driving-model-config';

type CenterlinePoint = CircuitMapBinSample & { distance: number };
const middleLines = new WeakMap<CircuitMapDto, { points: CenterlinePoint[]; length: number } | null>();

const segmentLength = (a: CircuitMapBinSample, b: CircuitMapBinSample) => Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z);

function prepareCenterline(map: CircuitMapDto) {
    const line = getLiveMapMiddleLine(map);
    if (line.length < 2) return null;
    let distance = 0;
    const points = line.map((point, index) => {
        if (index > 0) distance += segmentLength(line[index - 1], point);
        return { ...point, distance };
    });
    const length = distance + segmentLength(line[line.length - 1], line[0]);
    return Number.isFinite(length) && length > 0 ? { points, length } : null;
}

/** Anchor on the centerline at capture-time lap progress and sample by distance along the closed line. */
export function drivingCenterlineInput(map: CircuitMapDto | null, game: string, track: string,
    position: number, config = DEFAULT_DRIVING_CONFIG): number[] | null {
    const trackKey = (value: string) => game === 'acc' ? getAccTelemetryTrackKey(value) || value.trim() : value.trim();
    if (!map || map.game !== game || trackKey(map.source_track_key || map.circuit_name) !== trackKey(track)) return null;
    let line = middleLines.get(map);
    if (line === undefined) {
        line = prepareCenterline(map);
        middleLines.set(map, line);
    }
    if (!line) return null;
    const { points, length } = line;
    const anchor = getLiveMapSegment(points, position, (point) => point.normalized_position, 1);
    if (!anchor) return null;
    const { previous, next, fraction, point: origin } = anchor;
    const endDistance = next.distance < previous.distance ? length : next.distance;
    const distance = previous.distance + (endDistance - previous.distance) * fraction;

    const { centerlineStepsPerSide: steps, centerlineStepMeters: spacing, centerlineScale: scale } = config.observation;
    const distanceOf = (point: CenterlinePoint) => point.distance;
    const features: number[] = [];
    for (let step = -steps; step <= steps; step++) {
        if (step === 0) continue;
        const offset = (distance + step * spacing) % length;
        const wrappedDistance = offset < 0 ? offset + length : offset;
        const sample = getLiveMapSegment(points, wrappedDistance, distanceOf, length);
        if (!sample) return null;
        const { point } = sample;
        features.push((point.x - origin.x) / scale, (point.y - origin.y) / scale, (point.z - origin.z) / scale);
    }
    return features.every(Number.isFinite) ? features : null;
}
