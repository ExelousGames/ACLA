import { fetchCircuitMapById, fetchCircuitMapList } from 'services/circuitMapService';
import type { CircuitMapDto } from 'views/circuit-maps/circuit-map-types';
import { getAccTelemetryTrackKey } from 'views/session-shared/visualization/charts/circuitTrackLayout';
import type { RecordedDrivingSession } from './recorded-driving-session';

export type RecordedDrivingMaps = Map<string, CircuitMapDto>;

export const recordedTrackKey = (game: string, track: string) => game === 'acc'
    ? getAccTelemetryTrackKey(track) || track.trim() : track.trim();

export async function loadRecordedDrivingMaps(session: RecordedDrivingSession): Promise<RecordedDrivingMaps> {
    const game = session.game;
    const summaries = await fetchCircuitMapList(game);
    const tracks = new Set(session.rows.map(({ sample }) => recordedTrackKey(game, sample.Static_track || '')));
    const maps = new Map<string, CircuitMapDto>();
    for (const track of Array.from(tracks)) {
        const summary = summaries.find((candidate) => candidate.game === game
            && recordedTrackKey(game, candidate.source_track_key || candidate.circuit_name) === track);
        if (summary) maps.set(track, await fetchCircuitMapById(summary.id, game));
    }
    return maps;
}
