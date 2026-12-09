import type { CircuitMapBinSample, CircuitMapDto } from 'views/circuit-maps/circuit-map-types';
import type { Vec3 } from 'views/session-shared/visualization/charts/mapTelemetry';
import type { StandardTelemetrySample } from './live-session-types';

export type LiveMapCar = {
    key: string;
    isPlayer: boolean;
    position: Vec3;
};

const isNormalizedPosition = (value: unknown): value is number => (
    typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1
);

export const getLiveMapMiddleLine = (map: CircuitMapDto | null): CircuitMapBinSample[] => (
    (map?.samples.middle_line || [])
        .filter((sample) => isNormalizedPosition(sample.normalized_position)
            && [sample.x, sample.y, sample.z].every((value) => typeof value === 'number' && Number.isFinite(value)))
        .sort((left, right) => left.normalized_position - right.normalized_position)
        .filter((sample, index, samples) => index === 0
            || sample.normalized_position !== samples[index - 1].normalized_position)
);

// Resolve a point on the closed line using lap progress or cumulative track distance.
export function getLiveMapSegment<T extends Vec3>(line: readonly T[], offset: number,
    offsetOf: (point: T) => number, period: number) {
    if (line.length < 2 || !Number.isFinite(offset) || offset < 0 || offset > period) return null;

    let low = 0;
    let high = line.length;
    while (low < high) {
        const mid = Math.floor((low + high) / 2);
        if (offsetOf(line[mid]) < offset) low = mid + 1;
        else high = mid;
    }
    const next = line[low % line.length];
    if (offsetOf(next) === offset) {
        return { previous: next, next, fraction: 0, point: { x: next.x, y: next.y, z: next.z } };
    }

    const previous = line[(low + line.length - 1) % line.length];
    const start = offsetOf(previous) - (low === 0 ? period : 0);
    const end = offsetOf(next) + (low === line.length ? period : 0);
    const fraction = (offset - start) / (end - start);
    const point = {
        x: previous.x + (next.x - previous.x) * fraction,
        y: previous.y + (next.y - previous.y) * fraction,
        z: previous.z + (next.z - previous.z) * fraction,
    };
    return { previous, next, fraction, point };
}

export const getLiveMapPosition = (middleLine: (Vec3 & { normalized_position: number })[], position: number): Vec3 | null =>
    getLiveMapSegment(middleLine, position, (point) => point.normalized_position, 1)?.point ?? null;

export const getLiveMapCars = (sample: StandardTelemetrySample, middleLine: CircuitMapBinSample[]): LiveMapCar[] => {
    const playerId = sample.Graphics_player_car_id;
    const playerKey = typeof playerId === 'number' && Number.isSafeInteger(playerId) && playerId >= 0
        ? String(playerId) : null;
    const positions = new Map(Object.entries(sample.Graphics_normalized_positions || {}));
    if (isNormalizedPosition(sample.Graphics_normalized_car_position)) {
        positions.set(playerKey ?? 'player', sample.Graphics_normalized_car_position);
    }

    const cars: LiveMapCar[] = [];
    positions.forEach((normalizedPosition, key) => {
        const position = getLiveMapPosition(middleLine, normalizedPosition);
        if (position) cars.push({ key, isPlayer: key === playerKey || key === 'player', position });
    });
    return cars;
};
