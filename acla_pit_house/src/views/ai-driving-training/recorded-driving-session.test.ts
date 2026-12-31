import { ReadableStream as NodeReadableStream } from 'stream/web';
import { liveTelemetryStore } from 'views/live-session/live-telemetry-store';
import { findRecordedFrameTelemetry, findRecordedGearShifts, findRecordedTelemetryAtTime, parseRecordedDrivingSession,
    parseRecordedDrivingSessionStream, projectRecordedReplayRow, readRecordedDrivingHistory, readRecordedDrivingObservation } from './recorded-driving-session';
import { cloneConfig } from './driving-model-config';
import { drivingReward } from './driving-observation';
import { trainingFixture } from './training-fixtures';

const jsonl = (...rows: object[]) => rows.map((row) => JSON.stringify(row)).join('\n');
const sample = (time: number, overrides = {}) => ({ ...trainingFixture().live.currentTelemetry,
    Graphics_analyst_session_time: time, ...overrides });

it('reads paired video timestamps from desktop JSONL with a BOM and blank lines', () => {
    const session = parseRecordedDrivingSession(`\uFEFF${jsonl(sample(0), sample(0.1))}\r\n\r\n`, 'acc');
    expect(session.game).toBe('acc');
    expect(session.durationSeconds).toBe(0.1);
    expect(session.rows.map(({ timeSeconds }) => timeSeconds)).toEqual([0, 0.1]);
});

it('infers the simulator from source frame envelopes and uses the paired video clock', () => {
    const session = parseRecordedDrivingSession(jsonl({ game: 'iracing', sample: { Graphics_analyst_session_time: 0, Graphics_game_time: 4 } },
        { game: 'iracing', sample: { Graphics_analyst_session_time: 1, Graphics_game_time: 4.9 } }), 'acc');
    expect(session.game).toBe('iracing');
    expect(session.durationSeconds).toBe(1);
});

const byteStream = (text: string) => {
    const bytes = new TextEncoder().encode(text).values();
    return new NodeReadableStream<Uint8Array>({ pull(controller) {
        const next = bytes.next();
        if (next.done) controller.close();
        else controller.enqueue(Uint8Array.of(next.value));
    } }) as unknown as ReadableStream<Uint8Array>;
};

it('imports split UTF-8, BOM, CRLF, blank lines and an unterminated final line from a stream', async () => {
    const car = 'Porschè 🏁';
    const row = (time: number, gear: number) => JSON.stringify({ game: 'acc',
        sample: sample(time, { Static_car_model: car, Physics_gear: gear }) });
    const stream = byteStream(`\uFEFF${row(0, 2)}\r\n\r\n${row(0.1, 1)}\r\n${row(0.2, 3)}`);
    const session = await parseRecordedDrivingSessionStream(stream, 'ac');
    expect(session).toMatchObject({ game: 'acc', durationSeconds: 0.2 });
    expect(session.rows.map(({ sample: entry }) => [entry.Static_car_model, entry.Physics_gear])).toEqual([
        [car, 2], [car, 1], [car, 3],
    ]);
    expect(stream.locked).toBe(false);
});

it('keeps replay telemetry and stores only the player’s trajectory point separately', async () => {
    const text = jsonl({
        Graphics_analyst_session_time: 0,
        Graphics_game_time: 7,
        Graphics_session_time_left: 64000,
        Graphics_status: 2,
        Graphics_player_car_id: 3,
        Graphics_car_id: Array.from({ length: 60 }, (_, slot) => slot + 1),
        Graphics_car_coordinates: Array.from({ length: 60 }, (_, slot) => slot === 2
            ? { x: 1, y: 2, z: 3 } : { x: 10, y: 20, z: 30 }),
        Physics_heading: 0.1,
        Physics_pitch: 0,
        Physics_roll: -0.1,
        Physics_fuel: 18.125,
        Physics_ignition_on: true,
        Physics_gear: 3,
    });
    const replay = await parseRecordedDrivingSessionStream(byteStream(text), 'acc');
    expect(replay.rows[0].sample).toEqual({ Graphics_session_time_left: 64000, Graphics_status: 2, Physics_gear: 3 });
    expect(replay.rows[0].trajectory).toEqual({ playerId: 3, position: { x: 1, y: 2, z: 3 }, heading: 0.1, pitch: 0, roll: -0.1 });
    const source = await parseRecordedDrivingSessionStream(byteStream(text), 'acc', undefined, { fullRows: true });
    expect(source.rows[0].sample).toEqual(JSON.parse(text));
    expect(projectRecordedReplayRow(source.rows[0], source.game)).toEqual(replay.rows[0]);
});

it.each([
    ['\uFEFF\r\n\t', /no samples/],
    ['{"Graphics_analyst_session_time":0}\r\n\r\n{bad}', /line 3: invalid JSON/],
    ['{"Graphics_analyst_session_time":0,"Physics_heading":"invalid"}', /line 1: Invalid value.*Physics_heading/],
    ['{"Graphics_analyst_session_time":0}\n{"Graphics_analyst_session_time":0}', /line 2: paired video timestamps must strictly increase/],
])('keeps JSONL diagnostics for streamed input %s', async (value, error) => {
    const stream = byteStream(value);
    await expect(parseRecordedDrivingSessionStream(stream, 'acc')).rejects.toThrow(error);
    expect(stream.locked).toBe(false);
});

it('cancels a pending telemetry read and releases its stream reader', async () => {
    const cancellation = new AbortController();
    const cancel = jest.fn();
    let readStarted!: () => void;
    const reading = new Promise<void>((resolve) => { readStarted = resolve; });
    const stream = new NodeReadableStream<Uint8Array>({ pull: readStarted, cancel },
        { highWaterMark: 0 }) as unknown as ReadableStream<Uint8Array>;
    const result = parseRecordedDrivingSessionStream(stream, 'acc', cancellation.signal);
    await reading;
    cancellation.abort();
    await expect(result).rejects.toMatchObject({ name: 'AbortError' });
    expect(cancel).toHaveBeenCalledTimes(1);
    expect(stream.locked).toBe(false);
});

it.each([
    ['', /no samples/],
    ['{bad}', /line 1: invalid JSON/],
    ['[]', /telemetry object/],
    [jsonl({ Physics_speed_kmh: 80 }), /timestamp in seconds is required/],
    [jsonl({ Graphics_game_time: 0 }), /Graphics_analyst_session_time video timestamp/],
    [jsonl(sample(-1)), /non-negative/],
    [jsonl(sample(0, { Physics_speed_kmh: '80' })), /Invalid value/],
    [jsonl(sample(0, { random_field: 1 })), /Unknown live telemetry/],
    [jsonl(sample(1)), /first paired video timestamp must be zero/],
    [jsonl(sample(0), sample(1), sample(0)), /paired video timestamps must strictly increase/],
    [jsonl(sample(0), { Graphics_game_time: 2 }), /Graphics_analyst_session_time/],
    [jsonl(sample(0, { game: 'invalid' })), /unknown simulator/],
    [jsonl(sample(0, { game: 'acc' }), sample(1, { game: 'iracing' })), /simulator changed/],
])('rejects unusable recorded telemetry (%s)', (text, error) => {
    expect(() => parseRecordedDrivingSession(text, 'acc')).toThrow(error);
});

it('matches only the decoded frame timestamp, allowing for MP4 clock rounding', () => {
    const session = parseRecordedDrivingSession(jsonl(sample(0), sample(0.033333), sample(2)), 'acc');
    expect(findRecordedFrameTelemetry(session, 0)).toBe(session.rows[0]);
    expect(findRecordedFrameTelemetry(session, 1 / 30)).toBe(session.rows[1]);
    expect(findRecordedFrameTelemetry(session, 0.033332)).toBe(session.rows[1]);
    expect(findRecordedFrameTelemetry(session, 0.033335)).toBeNull();
    expect(findRecordedFrameTelemetry(session, 0.1)).toBeNull();
    expect(findRecordedFrameTelemetry(session, 2)).toBe(session.rows[2]);
    expect(findRecordedFrameTelemetry(session, -1)).toBeNull();
    expect(findRecordedFrameTelemetry(session, NaN)).toBeNull();
});

it('finds the frame covering a playhead position, including the last frame', () => {
    const session = parseRecordedDrivingSession(jsonl(sample(0), sample(0.2), sample(2)), 'acc');
    expect(findRecordedTelemetryAtTime(session, 0.19)).toBe(session.rows[0]);
    expect(findRecordedTelemetryAtTime(session, 0.2)).toBe(session.rows[1]);
    expect(findRecordedTelemetryAtTime(session, 1.9)).toBe(session.rows[1]);
    expect(findRecordedTelemetryAtTime(session, 2.01)).toBe(session.rows[2]);
    expect(findRecordedTelemetryAtTime(session, -1)).toBeNull();
    expect(findRecordedTelemetryAtTime(session, NaN)).toBeNull();
});

it('detects single gear changes through brief neutral and ignores discontinuities', () => {
    const gear = (time: number, value: number, overrides = {}) => sample(time, { Physics_gear: value, ...overrides });
    const session = parseRecordedDrivingSession(jsonl(
        gear(0, 3), gear(0.0625, 1), gear(0.125, 4), gear(0.25, 3),
        gear(0.3125, 1), gear(0.375, 3), // A same-gear return after neutral.
        gear(0.4375, 6), // Multiple gears in one sample.
        gear(0.5, 5, { Static_track: 'spa' }), gear(1.125, 4, { Static_track: 'spa' }), // New segment, then a long gap.
        gear(1.1875, 4, { Static_track: 'spa', Graphics_status: 1 }), gear(1.25, 3, { Static_track: 'spa' }),
        gear(1.3125, 1, { Static_track: 'spa' }), gear(1.75, 1, { Static_track: 'spa' }), gear(1.875, 4, { Static_track: 'spa' }),
    ), 'acc');
    expect(findRecordedGearShifts(session, 0.5)).toEqual([
        { direction: 'up', before: 0, after: 0.125 },
        { direction: 'down', before: 0.125, after: 0.25 },
    ]);
});

it('builds an observation at the paired presentation timestamp and leaves live data untouched', async () => {
    const fixture = trainingFixture();
    const session = await parseRecordedDrivingSessionStream(byteStream(jsonl(sample(0), sample(0.2))), 'acc');
    const before = liveTelemetryStore.getSnapshot();
    const result = readRecordedDrivingObservation(session, session.rows[1], fixture.observation.vision, fixture.circuitMap);
    expect(result.observation?.features).toEqual(fixture.observation.features);
    expect(result.observation?.vision).toBe(fixture.observation.vision);
    expect(result.observation?.capturedAt).toBe(200);
    expect(result.observation?.measuredAt).toBe(200);
    expect(result.observation?.session).toContain(session.id);
    expect(liveTelemetryStore.getSnapshot()).toBe(before);
    expect(readRecordedDrivingObservation(session, null, fixture.observation.vision, fixture.circuitMap).error).toMatch(/No telemetry is paired/);
});

it('scores four tyres out in AC replay without changing model features', async () => {
    const { observation, circuitMap } = trainingFixture();
    const text = jsonl(sample(0), sample(0.2, { Physics_number_of_tyres_out: 4 }), sample(0.4, { Physics_number_of_tyres_out: 3 }));
    const session = await parseRecordedDrivingSessionStream(byteStream(text), 'ac');
    const map = { ...circuitMap, game: session.game };
    const [unknown, outside, back] = session.rows.map(row =>
        readRecordedDrivingObservation(session, row, observation.vision, map).observation!);
    expect(unknown.offTrack).toBeNull();
    expect(drivingReward(unknown, outside)).toMatchObject({ offTrack: -1, offTrackDetected: true, onTrack: 0 });
    expect(drivingReward(outside, back)).toMatchObject({ offTrack: 0, offTrackDetected: false });
    expect(outside.features).toEqual(unknown.features);
    expect(back.features).toEqual(unknown.features);
});

it('encodes recorded predecessors like plan origins and rejects incomplete paired telemetry', () => {
    const { observation, circuitMap } = trainingFixture();
    const config = cloneConfig();
    config.aggression = 75;
    config.observation.features.reverse();
    const session = parseRecordedDrivingSession(jsonl(sample(0, { Physics_speed_kmh: 64, Physics_gas: 0.8 }),
        sample(0.025, { Physics_speed_kmh: undefined })), 'acc');
    const read = (index: number) => readRecordedDrivingHistory(session, session.rows[index], observation.vision, circuitMap, config);
    const origin = readRecordedDrivingObservation(session, session.rows[0], observation.vision,
        circuitMap, config.aggression, config).observation!;
    expect(read(0).observation?.features).toEqual(origin.features);
    expect(read(1).error).toMatch(/speed/);
});

it('collects aligned telemetry metadata without needing segmentation or depth', () => {
    const fixture = trainingFixture();
    const session = parseRecordedDrivingSession(jsonl(sample(0)), 'acc');
    const metadata = readRecordedDrivingObservation(session, session.rows[0], undefined, fixture.circuitMap,
        50, cloneConfig(), { requireVision: false });
    expect(metadata.observation).toBeDefined();
    expect(metadata.observation).not.toHaveProperty('vision');
    const standard = readRecordedDrivingObservation(session, session.rows[0], undefined, fixture.circuitMap);
    expect(standard.observation).toBeUndefined();
    expect(standard.error).toMatch(/segmentation.*depth/i);
});

it('separates imported sessions and context changes so replay learning cannot cross them', () => {
    const rows = jsonl(sample(0), sample(0.1, { Static_number_of_session: 2 }), sample(0.2, { Static_track: 'spa' }));
    const session = parseRecordedDrivingSession(rows, 'acc');
    expect(session.rows.map((row) => row.segment)).toEqual([0, 1, 2]);
    expect(parseRecordedDrivingSession(rows, 'acc').id).not.toBe(session.id);
    const fixture = trainingFixture();
    const first = readRecordedDrivingObservation(session, session.rows[0], fixture.observation.vision, fixture.circuitMap);
    const second = readRecordedDrivingObservation(session, session.rows[1], fixture.observation.vision, fixture.circuitMap);
    expect(first.observation?.session).not.toBe(second.observation?.session);
});

it('rejects paused or incomplete recorded observations and requires a matching centerline', () => {
    const fixture = trainingFixture();
    const paused = parseRecordedDrivingSession(jsonl(sample(0, { Graphics_status: 3 })), 'acc');
    expect(readRecordedDrivingObservation(paused, paused.rows[0], fixture.observation.vision, fixture.circuitMap).error).toMatch(/not marked as running/);
    const missing = parseRecordedDrivingSession(jsonl({ Graphics_analyst_session_time: 0, Graphics_status: 2 }), 'acc');
    expect(readRecordedDrivingObservation(missing, missing.rows[0], fixture.observation.vision, fixture.circuitMap).error).toMatch(/Game, car and map/);
    const valid = parseRecordedDrivingSession(jsonl(sample(0)), 'acc');
    const wrongMap = { ...fixture.circuitMap, source_track_key: 'spa' };
    expect(readRecordedDrivingObservation(valid, valid.rows[0], fixture.observation.vision, wrongMap).error).toMatch(/centerline/);
    expect(readRecordedDrivingObservation(valid, valid.rows[0], undefined, null, 50, cloneConfig(), { requireVision: false }).error).toMatch(/centerline/);
});
