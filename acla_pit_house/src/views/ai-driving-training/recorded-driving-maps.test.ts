import { fetchCircuitMapById, fetchCircuitMapList } from 'services/circuitMapService';
import { loadTopLapReferenceModel } from 'services/topLapReferenceService';
import { parseRecordedDrivingSession, readRecordedDrivingObservation } from './recorded-driving-session';
import { loadRecordedDrivingMaps, recordedTrackKey } from './recorded-driving-maps';
import { circuitMapFixture, trainingFixture } from './training-fixtures';

jest.mock('services/circuitMapService', () => ({ fetchCircuitMapById: jest.fn(), fetchCircuitMapList: jest.fn() }));
jest.mock('services/topLapReferenceService', () => ({ loadTopLapReferenceModel: jest.fn() }));
const list = fetchCircuitMapList as jest.MockedFunction<typeof fetchCircuitMapList>;
const fetchMap = fetchCircuitMapById as jest.MockedFunction<typeof fetchCircuitMapById>;
beforeEach(() => { jest.resetAllMocks(); });

it('loads only distinct matching recorded tracks for the simulator without requesting reference laps', async () => {
    const session = parseRecordedDrivingSession([
        { Graphics_analyst_session_time: 0, Static_track: 'monza' },
        { Graphics_analyst_session_time: 1, Static_track: 'monza' },
        { Graphics_analyst_session_time: 2, Static_track: 'spa' },
    ].map((sample) => JSON.stringify(sample)).join('\n'), 'acc');
    const map = circuitMapFixture();
    list.mockResolvedValue([
        { id: 'wrong-game', game: 'iracing', circuit_name: 'Monza', source_track_key: 'monza' },
        { id: 'monza-map', game: 'acc', circuit_name: 'Monza', source_track_key: 'monza' },
        { id: 'other-map', game: 'acc', circuit_name: 'Brands Hatch', source_track_key: 'brands_hatch' },
    ]);
    fetchMap.mockResolvedValue(map);
    const result = await loadRecordedDrivingMaps(session);
    expect(list).toHaveBeenCalledWith('acc');
    expect(fetchMap).toHaveBeenCalledTimes(1);
    expect(fetchMap).toHaveBeenCalledWith('monza-map', 'acc');
    expect(loadTopLapReferenceModel).not.toHaveBeenCalled();
    expect(result.get('monza')).toBe(map);
    expect(result.has('spa')).toBe(false);
});

it('matches circuit names when the map has no source track key', async () => {
    const session = parseRecordedDrivingSession('{"Graphics_analyst_session_time":0,"Static_track":"monza"}', 'acc');
    const map = circuitMapFixture();
    list.mockResolvedValue([{ id: map.id, game: 'acc', circuit_name: 'Autodromo Nazionale Monza' }]);
    fetchMap.mockResolvedValue(map);
    expect((await loadRecordedDrivingMaps(session)).get('monza')).toBe(map);
});

it('preserves iRacing layout identities while normalizing ACC aliases', () => {
    expect(recordedTrackKey('iracing', ' spa - grand prix ')).toBe('spa - grand prix');
    expect(recordedTrackKey('iracing', 'spa - endurance')).not.toBe(recordedTrackKey('iracing', 'spa - grand prix'));
    expect(recordedTrackKey('acc', 'Autodromo Nazionale Monza')).toBe('monza');
});

it('propagates a circuit map download failure and permits a fresh retry', async () => {
    const session = parseRecordedDrivingSession('{"Graphics_analyst_session_time":0,"Static_track":"monza"}', 'acc');
    list.mockRejectedValueOnce(new Error('Map download failed.')).mockResolvedValueOnce([]);
    await expect(loadRecordedDrivingMaps(session)).rejects.toThrow('Map download failed.');
    await expect(loadRecordedDrivingMaps(session)).resolves.toEqual(new Map());
    expect(list).toHaveBeenCalledTimes(2);
});

it('uses the exact Assetto Corsa layout for recorded observations without a lap model', async () => {
    const { live, observation, circuitMap } = trainingFixture();
    const track = 'ks_monza66 - road';
    const session = parseRecordedDrivingSession(JSON.stringify({ ...live.currentTelemetry,
        Static_track: track, Graphics_analyst_session_time: 0 }), 'ac');
    const map = { ...circuitMap, game: session.game, source_track_key: track };
    list.mockResolvedValue([{ ...map, id: 'other', source_track_key: 'ks_monza66 - full' }, map]);
    fetchMap.mockResolvedValue(map);
    const maps = await loadRecordedDrivingMaps(session);
    expect(fetchMap).toHaveBeenCalledWith(map.id, 'ac');
    expect(loadTopLapReferenceModel).not.toHaveBeenCalled();
    const result = readRecordedDrivingObservation(session, session.rows[0], observation.vision, maps.get(track)!);
    expect(result.observation?.context).toMatchObject({ game: 'ac', map: track });
    expect(result.observation?.features.slice(63, 363)).toEqual(observation.features.slice(63, 363));
});
