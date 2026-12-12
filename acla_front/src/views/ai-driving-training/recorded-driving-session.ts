import { ACC_STATUS } from 'data/live-analysis/live-map-data';
import { validateLiveTelemetryRow } from 'data/live-telemetry-dataset';
import { isDesktopGame, type DesktopGame } from 'contexts/DesktopGameContext';
import type { TopLapReferenceEntry } from 'services/topLapReferenceService';
import type { CircuitMapDto } from 'views/circuit-maps/circuit-map-types';
import type { LiveTelemetrySnapshot } from 'views/live-session/live-telemetry-store';
import type { StandardTelemetrySample } from 'views/live-session/live-session-types';
import type { DrivingHistoryCapture } from './driving-memory';
import { DEFAULT_DRIVING_CONFIG, type DrivingModelConfig } from './driving-model-config';
import { readDrivingObservation, readDrivingObservationMetadata, type ObservationMetadataResult, type ObservationResult } from './driving-observation';
import { inspectDrivingReference } from './driving-reference';
import { isDrivingVisionFrame, sameDrivingVisionLabels, type DrivingVisionFrame } from './driving-vision-frame';

export interface RecordedDrivingRow {
    sample: StandardTelemetrySample;
    /** Compact player pose for clip evaluation, separate from replay and model inputs. */
    trajectory?: RecordedTrajectoryPoint;
    index: number;
    /** Presentation timestamp of the paired video frame, in seconds. */
    timeSeconds: number;
    /** Changes when the car, circuit or simulator session changes. */
    segment: number;
}
export interface RecordedDrivingSession {
    id: string;
    game: DesktopGame;
    rows: RecordedDrivingRow[];
    durationSeconds: number;
}
export interface RecordedGearShift {
    direction: 'up' | 'down';
    before: number;
    after: number;
}
export type RecordedObservationResult = ObservationResult;
export type RecordedObservationMetadataResult = ObservationMetadataResult;
export type RecordedHistoryResult = { observation: DrivingHistoryCapture; error?: never } | { error: string; observation?: never };

let nextSessionId = 0;
const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);
const object = (value: unknown): value is Record<string, unknown> => Boolean(value) && typeof value === 'object' && !Array.isArray(value);

type RecordedTrajectoryPoint = {
    playerId: number;
    position: { x: number; y: number; z: number };
    heading?: number;
    pitch?: number;
    roll?: number;
};

function selectPlayerTrajectory(sample: StandardTelemetrySample): RecordedTrajectoryPoint | undefined {
    const { Graphics_player_car_id: playerId, Graphics_status: status } = sample;
    if (status !== ACC_STATUS.ACC_LIVE || playerId === undefined || playerId < 0) return undefined;
    const slot = sample.Graphics_car_id?.indexOf(playerId) ?? -1;
    const position = slot >= 0 ? sample.Graphics_car_coordinates?.[slot] : undefined;
    if (!position || !finite(position.x) || !finite(position.y) || !finite(position.z)) return undefined;
    return { playerId, position, heading: sample.Physics_heading, pitch: sample.Physics_pitch, roll: sample.Physics_roll };
}

export function recordedPlayerTrajectory({ trajectory, sample }: RecordedDrivingRow) {
    return trajectory ?? selectPlayerTrajectory(sample);
}

// Keep replay inputs and the lap clock used by the timeline.
const REPLAY_TELEMETRY_FIELDS = [
    'Graphics_current_time', 'Graphics_session_time_left',
    'Graphics_status', 'Graphics_normalized_car_position',
    'Graphics_track_grip_status', 'Graphics_player_track_surface', 'Static_car_model', 'Static_track', 'Static_number_of_session',
    'Physics_gas', 'Physics_brake', 'Physics_steer_angle', 'Physics_gear', 'Physics_rpm', 'Physics_speed_kmh',
    'Physics_local_velocity_x', 'Physics_local_velocity_y', 'Physics_local_velocity_z',
    'Physics_g_force_x', 'Physics_g_force_y', 'Physics_g_force_z',
    'Physics_local_angular_vel_y', 'Physics_local_angular_vel_z', 'Physics_autoshifter_on',
    'Physics_tyre_contact_point_front_left_x', 'Physics_tyre_contact_point_front_left_y',
    'Physics_tyre_contact_point_front_right_x', 'Physics_tyre_contact_point_front_right_y',
    'Physics_tyre_contact_point_rear_left_x', 'Physics_tyre_contact_point_rear_left_y',
    'Physics_tyre_contact_point_rear_right_x', 'Physics_tyre_contact_point_rear_right_y',
] as const satisfies readonly (keyof StandardTelemetrySample)[];

function selectReplayTelemetry(sample: StandardTelemetrySample): StandardTelemetrySample {
    return Object.fromEntries(REPLAY_TELEMETRY_FIELDS.filter((field) => sample[field] !== undefined)
        .map((field) => [field, sample[field]]));
}

function createRecordedDrivingParser(fallbackGame: DesktopGame, projectSample?: typeof selectReplayTelemetry) {
    if (!isDesktopGame(fallbackGame)) throw new Error('Choose the simulator used for this recording.');
    const rows: RecordedDrivingRow[] = [];
    let game: DesktopGame | undefined;
    let segment = 0, previousContext: string | undefined;
    let lineNumber = 0;

    const addLine = (line: string) => {
        if (++lineNumber === 1) line = line.replace(/^\uFEFF/, '');
        if (!line.trim()) return;
        const fail = (message: string): never => { throw new Error(`Telemetry JSONL line ${lineNumber}: ${message}`); };
        let parsed: unknown;
        try { parsed = JSON.parse(line); } catch { fail('invalid JSON.'); }
        if (!object(parsed)) return fail('expected a telemetry object.');
        // Source-frame exports may wrap the canonical row in { game, sample }.
        const source = object(parsed.sample) ? parsed.sample : parsed;
        let flatSample = source;
        let declaredGame: unknown = parsed.game ?? undefined;
        if (Object.prototype.hasOwnProperty.call(source, 'game')) {
            const { game: embeddedGame, ...fields } = source;
            declaredGame ??= embeddedGame;
            flatSample = fields;
        }
        if (declaredGame !== undefined && !isDesktopGame(declaredGame)) return fail('unknown simulator.');
        const rowGame = isDesktopGame(declaredGame) ? declaredGame : game ?? fallbackGame;
        if (game !== undefined && rowGame !== game) return fail('the simulator changed; import one simulator per recording.');
        game = rowGame;
        const validation = validateLiveTelemetryRow(flatSample);
        if (!validation.ok) return fail(validation.error!);
        const sample = flatSample as StandardTelemetrySample;
        const time = sample.Graphics_analyst_session_time;
        if (!finite(time) || time < 0) return fail('a non-negative Graphics_analyst_session_time video timestamp in seconds is required.');
        if (!rows.length && time !== 0) return fail('the first paired video timestamp must be zero.');
        if (rows.length && time <= rows[rows.length - 1].timeSeconds) return fail('paired video timestamps must strictly increase.');
        const context = JSON.stringify([sample.Static_car_model, sample.Static_track, sample.Static_number_of_session]);
        if (previousContext !== undefined && context !== previousContext) segment++;
        const trajectory = projectSample && rowGame === 'acc' ? selectPlayerTrajectory(sample) : undefined;
        rows.push({ sample: projectSample?.(sample) ?? sample, index: rows.length, timeSeconds: time, segment,
            ...(trajectory && { trajectory }) });
        previousContext = context;
    };
    const finish = (): RecordedDrivingSession => {
        if (!rows.length || !game) throw new Error('The telemetry JSONL file contains no samples.');
        return { id: `recorded-${++nextSessionId}`, game, rows, durationSeconds: rows[rows.length - 1].timeSeconds };
    };
    return { addLine, finish };
}

/** Imports flat telemetry JSONL already available as text. */
export function parseRecordedDrivingSession(text: string, fallbackGame: DesktopGame): RecordedDrivingSession {
    const parser = createRecordedDrivingParser(fallbackGame);
    text.split(/\r?\n/).forEach(parser.addLine);
    return parser.finish();
}

/** Imports buffered UTF-8 telemetry and retains the fields used for seeking and training. */
export async function parseRecordedDrivingSessionStream(stream: ReadableStream<Uint8Array>, fallbackGame: DesktopGame,
    signal?: AbortSignal): Promise<RecordedDrivingSession> {
    const checkAbort = () => {
        if (signal?.aborted) throw new DOMException('Recording operation cancelled.', 'AbortError');
    };
    checkAbort();
    const parser = createRecordedDrivingParser(fallbackGame, selectReplayTelemetry);
    // Keep BOM handling in the shared line parser.
    const decoder = new TextDecoder('utf-8', { ignoreBOM: true });
    const reader = stream.getReader();
    const cancel = () => { void reader.cancel().catch(() => undefined); };
    signal?.addEventListener('abort', cancel, { once: true });
    let pending = '';
    let exhausted = false;
    try {
        while (true) {
            const { done, value } = await reader.read();
            checkAbort();
            if (done) {
                exhausted = true;
                parser.addLine(pending + decoder.decode());
                return parser.finish();
            }
            const lines = (pending + decoder.decode(value, { stream: true })).split('\n');
            pending = lines.pop()!;
            lines.forEach(parser.addLine);
        }
    } finally {
        signal?.removeEventListener('abort', cancel);
        if (!exhausted && !signal?.aborted) cancel();
        reader.releaseLock();
    }
}

/** Finds single forward-gear changes bracketed by live samples on the recording clock. */
export function findRecordedGearShifts({ rows }: RecordedDrivingSession, maxSeconds: number): RecordedGearShift[] {
    const shifts: RecordedGearShift[] = [];
    let previous: { time: number; gear: number; segment: number } | undefined;
    for (const { sample, segment, timeSeconds } of rows) {
        if (previous?.segment !== segment) previous = undefined;
        const gear = sample.Physics_gear;
        if (sample.Graphics_status !== ACC_STATUS.ACC_LIVE || !finite(gear) || !Number.isInteger(gear) || gear < 1) {
            previous = undefined;
            continue;
        }
        if (gear === 1) continue; // Allow brief neutral between forward gears.
        if (previous) {
            const delta = gear - previous.gear;
            const elapsed = timeSeconds - previous.time;
            if (Math.abs(delta) === 1 && elapsed > 0 && elapsed <= maxSeconds + 1e-9) {
                shifts.push({ direction: delta > 0 ? 'up' : 'down', before: previous.time, after: timeSeconds });
            }
        }
        previous = { gear, segment, time: timeSeconds };
    }
    return shifts;
}

function firstFrameAfter(rows: RecordedDrivingRow[], seconds: number) {
    let low = 0, high = rows.length;
    while (low < high) {
        const middle = Math.floor((low + high) / 2);
        if (rows[middle].timeSeconds <= seconds) low = middle + 1;
        else high = middle;
    }
    return low;
}

/** Finds the pair for a decoded media timestamp, allowing one microsecond of clock rounding. */
export function findRecordedFrameTelemetry({ rows }: RecordedDrivingSession, videoSeconds: number): RecordedDrivingRow | null {
    if (!finite(videoSeconds) || videoSeconds < 0) return null;
    const next = firstFrameAfter(rows, videoSeconds);
    const before = rows[next - 1], after = rows[next];
    const beforeGap = before ? videoSeconds - before.timeSeconds : Infinity;
    const afterGap = after ? after.timeSeconds - videoSeconds : Infinity;
    const toleranceSeconds = 1e-6 + 1e-9;
    if (beforeGap <= afterGap && beforeGap <= toleranceSeconds) return before;
    return afterGap <= toleranceSeconds ? after : null;
}

/** Finds the paired frame covering a playhead position inside the video. */
export function findRecordedTelemetryAtTime({ rows }: RecordedDrivingSession, videoSeconds: number): RecordedDrivingRow | null {
    if (!finite(videoSeconds) || videoSeconds < 0) return null;
    return rows[firstFrameAfter(rows, videoSeconds + 1e-9) - 1] ?? null;
}

const recordedSessionKey = (session: RecordedDrivingSession, row: RecordedDrivingRow): string =>
    JSON.stringify([session.id, row.segment, session.game, row.sample.Static_car_model, row.sample.Static_track]);
const recordedError = (error: string): string => error.replace(/Live Map/g, 'Reference map').replace(/in Live Session/g, 'for this recording');

/** Read a paired video predecessor with the metadata needed to detect sequence boundaries. */
export function readRecordedDrivingHistory(session: RecordedDrivingSession, row: RecordedDrivingRow | null, vision: DrivingVisionFrame | undefined,
    referenceLap: TopLapReferenceEntry | null, config: DrivingModelConfig, circuitMap: CircuitMapDto | null): RecordedHistoryResult {
    if (!row) return { error: 'No telemetry is paired with this recorded frame. Choose another frame.' };
    const { Static_car_model: car, Static_track: map, Graphics_status: status } = row.sample;
    if (status !== ACC_STATUS.ACC_LIVE) {
        return { error: 'This recorded telemetry sample is not marked as running (Graphics_status = 2).' };
    }
    if (!car || !map) return { error: 'Game, car and map are required.' };
    if (!isDrivingVisionFrame(vision)) return { error: 'Invalid segmentation and depth features.' };
    if (config.segmentationLabels.length && !sameDrivingVisionLabels(config.segmentationLabels, vision.classNames)) {
        return { error: 'Track Vision segmentation labels or their order differ from this Kestrel checkpoint.' };
    }
    const { reference, error } = inspectDrivingReference(referenceLap, circuitMap);
    if (!reference) return { error: recordedError(error) };
    const capturedAt = row.timeSeconds * 1000;
    return { observation: { capturedAt, measuredAt: capturedAt, session: recordedSessionKey(session, row), reference,
        context: { game: session.game, car, map }, vision } };
}

/** Uses the recording's clock and vision features without touching the live telemetry store. */
export function readRecordedDrivingObservation(session: RecordedDrivingSession, row: RecordedDrivingRow | null, vision: DrivingVisionFrame | undefined,
    referenceLap: TopLapReferenceEntry | null, aggression: number, config: DrivingModelConfig, circuitMap: CircuitMapDto | null,
    options: { requireVision: false }): RecordedObservationMetadataResult;
export function readRecordedDrivingObservation(session: RecordedDrivingSession, row: RecordedDrivingRow | null, vision: DrivingVisionFrame | undefined,
    referenceLap: TopLapReferenceEntry | null, aggression?: number, config?: DrivingModelConfig, circuitMap?: CircuitMapDto | null): RecordedObservationResult;
export function readRecordedDrivingObservation(session: RecordedDrivingSession, row: RecordedDrivingRow | null, vision: DrivingVisionFrame | undefined,
    referenceLap: TopLapReferenceEntry | null, aggression = DEFAULT_DRIVING_CONFIG.aggression,
    config: DrivingModelConfig = DEFAULT_DRIVING_CONFIG, circuitMap: CircuitMapDto | null = null,
    { requireVision = true }: { requireVision?: boolean } = {}): RecordedObservationMetadataResult {
    if (!row) return { error: 'No telemetry is paired with this recorded frame. Choose another frame.' };
    const sample = row.sample;
    if (sample.Graphics_status !== ACC_STATUS.ACC_LIVE) {
        return { error: 'This recorded telemetry sample is not marked as running (Graphics_status = 2).' };
    }
    const capturedAt = row.timeSeconds * 1000;
    const snapshot: LiveTelemetrySnapshot = {
        game: session.game, receivedAt: capturedAt,
        currentTelemetry: sample, graphicsTelemetry: sample, physicsTelemetry: sample,
        sampleIndex: row.index, committedSampleCount: session.rows.length,
        telemetryStatus: ACC_STATUS.ACC_LIVE, sessionGeneration: row.segment, streamGeneration: 0,
    };
    const frame = { capturedAt, vision, telemetry: snapshot };
    const readObservation = requireVision ? readDrivingObservation : readDrivingObservationMetadata;
    const result = readObservation(snapshot, frame, referenceLap, aggression, capturedAt, config, circuitMap);
    if (!result.observation) return { error: recordedError(result.error) };
    return { ...result, observation: { ...result.observation, session: recordedSessionKey(session, row) } };
}
