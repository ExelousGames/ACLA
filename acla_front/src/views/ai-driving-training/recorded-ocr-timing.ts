import type { RecordedDrivingRow, RecordedDrivingSession } from './recorded-driving-session';

export const RECORDED_OCR_TELEMETRY_FIELDS = [
    { field: 'Graphics_current_time', label: 'Current lap time' },
    { field: 'Graphics_game_time', label: 'Game session time' },
    { field: 'Graphics_analyst_session_time', label: 'Telemetry recording time' },
    { field: 'Graphics_session_time_left', label: 'Session time remaining' },
] as const;

export type RecordedOcrTelemetryField = typeof RECORDED_OCR_TELEMETRY_FIELDS[number]['field'];
export const DEFAULT_RECORDED_OCR_TOLERANCE_MS = 100;

export const RECORDED_TIMER_PARTS = ['minutes', 'seconds', 'milliseconds'] as const;
export type RecordedTimerPart = typeof RECORDED_TIMER_PARTS[number];
export type RecordedOcrTime = Record<RecordedTimerPart, number>;

export const recordedOcrMilliseconds = ({ minutes, seconds, milliseconds }: RecordedOcrTime) =>
    (minutes * 60 + seconds) * 1000 + milliseconds;

/** Validate the digits from one crop before combining the three fields. */
export function parseRecordedTimerPart(part: RecordedTimerPart, digits: string | null): number | null {
    if (digits === null || !/^\d{1,3}$/.test(digits)) return null;
    const value = Number(digits);
    if (part === 'seconds' && (digits.length > 2 || value >= 60)) return null;
    if (part === 'milliseconds' && digits.length !== 3) return null;
    return value;
}

export interface RecordedOcrTelemetryMatch {
    row: RecordedDrivingRow;
    /** Absolute time on the recording clock, independent of the chosen display clock. */
    telemetrySeconds: number;
    telemetryValueMs: number;
    differenceMs: number;
}

export interface RecordedOcrMatchOptions {
    maxDifferenceMs?: number;
    /** Inclusive. Readings from earlier rows cannot match after an earlier frame is aligned. */
    minimumRowIndex?: number;
    /** Optional bound around the estimated recording time after video and telemetry are anchored. */
    maxTimeOffsetSeconds?: number;
}

interface ClockReading {
    row: RecordedDrivingRow;
    valueMs: number;
    run: number;
}

interface Candidate {
    reading: ClockReading;
    differenceMs: number;
    timeOffset: number;
}

const TIME_EPSILON = 1e-9;
const TIMER_EPSILON_MS = 1e-6;

function hasPriority(candidate: Candidate, other: Candidate) {
    const timerDifference = candidate.differenceMs - other.differenceMs;
    if (Math.abs(timerDifference) > TIMER_EPSILON_MS) return timerDifference < 0;
    const timeDifference = candidate.timeOffset - other.timeOffset;
    if (Math.abs(timeDifference) > TIME_EPSILON) return timeDifference < 0;
    const rowTimeDifference = candidate.reading.row.timeSeconds - other.reading.row.timeSeconds;
    if (Math.abs(rowTimeDifference) > TIME_EPSILON) return rowTimeDifference < 0;
    return candidate.reading.row.index > other.reading.row.index;
}

export function createRecordedOcrMatcher(session: RecordedDrivingSession, field: RecordedOcrTelemetryField) {
    const countsDown = field === 'Graphics_session_time_left';
    // Lap timing and the raw Assetto Corsa countdown use milliseconds. The normalized
    // game/recording clocks and iRacing's SessionTimeRemain are in seconds.
    const scale = field === 'Graphics_current_time' || (countsDown && session.game !== 'iracing') ? 1 : 1000;
    const readings: ClockReading[] = [];
    let run = 0;
    let previous: ClockReading | undefined;
    for (const row of session.rows) {
        const value = row.sample[field];
        if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) continue;
        const valueMs = value * scale;
        if (valueMs > Number.MAX_SAFE_INTEGER) continue;
        if (previous) {
            const change = valueMs - previous.valueMs;
            const reset = (countsDown ? change : -change) > 1;
            if (reset || row.segment !== previous.row.segment) run++;
        }
        previous = { row, valueMs, run };
        readings.push(previous);
    }
    readings.sort((a, b) => a.valueMs - b.valueMs);

    return {
        size: readings.length,
        match(totalMilliseconds: number, estimatedTelemetrySeconds: number, {
            maxDifferenceMs = DEFAULT_RECORDED_OCR_TOLERANCE_MS,
            minimumRowIndex = 0,
            maxTimeOffsetSeconds = Infinity,
        }: RecordedOcrMatchOptions = {}): RecordedOcrTelemetryMatch | null {
            if (!Number.isSafeInteger(totalMilliseconds) || totalMilliseconds < 0
                || !Number.isFinite(estimatedTelemetrySeconds) || !Number.isFinite(maxDifferenceMs) || maxDifferenceMs < 0
                || !Number.isSafeInteger(minimumRowIndex) || minimumRowIndex < 0 || !(maxTimeOffsetSeconds >= 0)) return null;
            const estimatedElapsed = estimatedTelemetrySeconds - session.startTimeSeconds;
            const lowerValue = totalMilliseconds - maxDifferenceMs - TIMER_EPSILON_MS;
            const upperValue = totalMilliseconds + maxDifferenceMs + TIMER_EPSILON_MS;
            let low = 0, high = readings.length;
            while (low < high) {
                const middle = Math.floor((low + high) / 2);
                if (readings[middle].valueMs < lowerValue) low = middle + 1;
                else high = middle;
            }

            const matchingRuns = new Map<number, { nearest: Candidate; timeOffset: number }>();
            for (let index = low; index < readings.length && readings[index].valueMs <= upperValue; index++) {
                const reading = readings[index];
                const timeOffset = Math.abs(reading.row.timeSeconds - estimatedElapsed);
                if (reading.row.index < minimumRowIndex || timeOffset > maxTimeOffsetSeconds + TIME_EPSILON) continue;
                const candidate = { reading, differenceMs: Math.abs(reading.valueMs - totalMilliseconds), timeOffset };
                const group = matchingRuns.get(reading.run);
                if (group) {
                    if (hasPriority(candidate, group.nearest)) group.nearest = candidate;
                    group.timeOffset = Math.min(group.timeOffset, timeOffset);
                } else {
                    matchingRuns.set(reading.run, { nearest: candidate, timeOffset });
                }
            }

            // A lap timer can repeat on every lap. Use the recording estimate to choose
            // the occurrence first, then use the closest timer value in that occurrence.
            let nearest: Candidate | undefined;
            let minOffset = Infinity;
            let ambiguous = false;
            for (const { timeOffset, nearest: candidate } of Array.from(matchingRuns.values())) {
                if (timeOffset < minOffset - TIME_EPSILON) {
                    minOffset = timeOffset;
                    nearest = candidate;
                    ambiguous = false;
                } else if (Math.abs(timeOffset - minOffset) <= TIME_EPSILON) {
                    ambiguous = true;
                }
            }
            if (!nearest || ambiguous) return null;
            const { row, valueMs } = nearest.reading;
            return { row, telemetrySeconds: session.startTimeSeconds + row.timeSeconds,
                telemetryValueMs: valueMs, differenceMs: nearest.differenceMs };
        },
    };
}
