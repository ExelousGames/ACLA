import type { RecordedDrivingSession } from './recorded-driving-session';
import { createRecordedOcrMatcher, parseRecordedTimerPart, recordedOcrMilliseconds,
    type RecordedOcrTelemetryField, type RecordedTimerPart } from './recorded-ocr-timing';

function recording(values: [time: number, value: number | undefined][],
    field: RecordedOcrTelemetryField = 'Graphics_current_time', game: RecordedDrivingSession['game'] = 'acc'): RecordedDrivingSession {
    return {
        id: 'clock-recording',
        game,
        timestampField: 'Graphics_analyst_session_time',
        startTimeSeconds: 20,
        durationSeconds: values[values.length - 1][0],
        rows: values.map(([timeSeconds, value], index) => ({ timeSeconds, index, segment: 0, sample: { [field]: value } })),
    };
}

it('combines three separately recognized fields into a telemetry clock', () => {
    const minutes = parseRecordedTimerPart('minutes', '01')!;
    const seconds = parseRecordedTimerPart('seconds', '02')!;
    const milliseconds = parseRecordedTimerPart('milliseconds', '003')!;
    expect([minutes, seconds, milliseconds]).toEqual([1, 2, 3]);
    expect(recordedOcrMilliseconds({ minutes, seconds, milliseconds })).toBe(62003);
});

it.each<[RecordedTimerPart, string | null]>([
    ['minutes', null], ['minutes', '-1'], ['minutes', '1:23.456'], ['minutes', '1000'],
    ['seconds', '60'], ['seconds', '005'], ['milliseconds', '45'], ['milliseconds', '4567'], ['milliseconds', 'LAP'],
])('rejects invalid %s crop result %j', (part, digits) => expect(parseRecordedTimerPart(part, digits)).toBeNull(),
);

it('pairs the image clock with the closest telemetry value on either side of the reading', () => {
    const session = recording([[0, 803], [0.1, 920], [0.2, 1004], [0.3, 1120]]);
    const matcher = createRecordedOcrMatcher(session, 'Graphics_current_time');
    expect(matcher.match(982, 20.1)).toEqual({
        row: session.rows[2], telemetrySeconds: 20.2, differenceMs: 22, telemetryValueMs: 1004,
    });
    expect(matcher.match(970, 20.2, { maxDifferenceMs: 30 })).toBeNull();
});

it('disambiguates repeated lap timers by the estimated recording time', () => {
    const session = recording([[0, 1002], [1, 2000], [90, 1000], [91, 2005]]);
    const matcher = createRecordedOcrMatcher(session, 'Graphics_current_time');
    expect(matcher.match(1000, 20)?.row).toBe(session.rows[0]);
    expect(matcher.match(1000, 110)?.row).toBe(session.rows[2]);
    expect(matcher.match(1000, 65)).toBeNull();
    expect(matcher.match(2000, 21, { minimumRowIndex: 2 })?.row).toBe(session.rows[3]);
    expect(matcher.match(1000, 110, { minimumRowIndex: 2, maxTimeOffsetSeconds: 1 })?.row).toBe(session.rows[2]);
    expect(matcher.match(1000, 95, { maxTimeOffsetSeconds: 1 })).toBeNull();
});

it('chooses the nearest timestamp when a timer is held and takes the latest duplicate row', () => {
    const session = recording([[0, 4100], [1, 4100], [2, 4100], [2, 4100]]);
    const matcher = createRecordedOcrMatcher(session, 'Graphics_current_time');
    expect(matcher.match(4100, 21.2)?.row).toBe(session.rows[1]);
    expect(matcher.match(4100, 22)?.row).toBe(session.rows[3]);
});

it('normalizes second-based clocks and matches without a timeline offset when the timer is unique', () => {
    const session = recording([[0, 24.1], [0.1, 24.2]], 'Graphics_game_time');
    const matcher = createRecordedOcrMatcher(session, 'Graphics_game_time');
    expect(matcher.match(24201, 150)).toEqual({
        row: session.rows[1], telemetrySeconds: 20.1, differenceMs: 1, telemetryValueMs: 24200,
    });
});

it.each([
    ['acc', [20155, 20050]],
    ['ac', [20155, 20050]],
    ['iracing', [20.155, 20.05]],
] as const)('normalizes the %s countdown to milliseconds', (game, [first, second]) => {
    const field = 'Graphics_session_time_left';
    const session = recording([[0, first], [0.1, second]], field, game);
    expect(createRecordedOcrMatcher(session, field).match(20050, 20)?.row).toBe(session.rows[1]);
});

it('skips missing and invalid clock samples and rejects readings outside tolerance', () => {
    const session = recording([[0, undefined], [1, -1], [2, NaN], [3, 1200]]);
    const matcher = createRecordedOcrMatcher(session, 'Graphics_current_time');
    expect(matcher.size).toBe(1);
    expect(matcher.match(1099, 23)).toBeNull();
    expect(matcher.match(1100, 23)?.row).toBe(session.rows[3]);
    expect(matcher.match(1200, Infinity)).toBeNull();
});
