import { shuffleRecordedSamples } from './recorded-driving-balance';

export type RecordedEpochPartition = 'train' | 'validation';

export interface MeasuredRecordedEpochFrame {
    sourceId: string;
    videoSeconds: number;
    telemetrySourceId?: string;
    /** Timestamp of the matched telemetry row in milliseconds. */
    telemetrySampleTime?: number;
    /** True when the preceding collected frame forms an aligned example with this frame. */
    consecutive: boolean;
    /** True when that example's origin category has a positive sampling weight. */
    trainable: boolean;
}

export interface RecordedEpochExample {
    /** Inclusive frame indexes for the history, origin and first usable target. */
    first: number;
    last: number;
    /** Last usable target, used when a chronological cut can preserve full examples. */
    preferredLast?: number;
    trainable: boolean;
}

const VALIDATION_FRACTION = 0.2;
type FrameBounds = { start: number; end: number };

class FrameGroups {
    private readonly parents: number[];

    constructor(count: number) {
        this.parents = Array.from({ length: count }, (_, index) => index);
    }

    find(index: number): number {
        while (this.parents[index] !== index) {
            this.parents[index] = this.parents[this.parents[index]];
            index = this.parents[index];
        }
        return index;
    }

    link(first: number, second: number) {
        this.parents[this.find(second)] = this.find(first);
    }
}

function linkFrames<Key>(groups: FrameGroups, seen: Map<Key, number>, key: Key, index: number) {
    const match = seen.get(key);
    if (match === undefined) seen.set(key, index);
    else groups.link(match, index);
}

function wholeSources(frames: readonly MeasuredRecordedEpochFrame[], examples: readonly RecordedEpochExample[],
    target: number, totalTrainable: number, random?: () => number) {
    const groups = new FrameGroups(frames.length);
    const videos = new Map<string, number>();
    const telemetry = new Map<string, number>();
    frames.forEach(({ sourceId, telemetrySourceId }, index) => {
        linkFrames(groups, videos, sourceId, index);
        if (telemetrySourceId !== undefined) linkFrames(groups, telemetry, telemetrySourceId, index);
    });

    const counts = new Map<number, { examples: number; trainable: number }>();
    frames.forEach((_, index) => {
        const root = groups.find(index);
        if (!counts.has(root)) counts.set(root, { examples: 0, trainable: 0 });
    });
    for (const { first, last, trainable } of examples) {
        const root = groups.find(first);
        if (groups.find(last) !== root) continue;
        const count = counts.get(root)!;
        count.examples++;
        if (trainable) count.trainable++;
    }

    const chosen = new Set<number>();
    let heldOut = 0;
    let trainable = totalTrainable;
    // Start from selected-file order so temporary media URLs do not affect seeded ties.
    const eligible = Array.from(counts).filter(([, count]) => count.examples > 0);
    const candidates = random ? shuffleRecordedSamples(eligible, random) : eligible;
    while (heldOut < target) {
        let best: typeof candidates[number] | undefined;
        let distance = chosen.size ? Math.abs(target - heldOut) : Infinity;
        for (const candidate of candidates) {
            const [root, count] = candidate;
            const difference = Math.abs(target - heldOut - count.examples);
            if (!chosen.has(root) && count.trainable < trainable && difference < distance) {
                best = candidate;
                distance = difference;
            }
        }
        if (!best) break;
        chosen.add(best[0]);
        heldOut += best[1].examples;
        trainable -= best[1].trainable;
    }

    if (chosen.size) {
        return frames.map((_, index): RecordedEpochPartition => chosen.has(groups.find(index)) ? 'validation' : 'train');
    }
    return undefined;
}

function timeSplit(frames: readonly MeasuredRecordedEpochFrame[], examples: readonly RecordedEpochExample[], target: number,
    random?: () => number) {
    const groups = new FrameGroups(frames.length);
    const videoFrames = new Map<string, Map<number, number>>();
    const telemetrySamples = new Map<string, Map<number, number>>();
    const linkAtTime = (sources: Map<string, Map<number, number>>, source: string, time: number, index: number) => {
        const seen = sources.get(source) ?? new Map<number, number>();
        sources.set(source, seen);
        linkFrames(groups, seen, time, index);
    };
    frames.forEach(({ sourceId, videoSeconds, telemetrySourceId, telemetrySampleTime }, index) => {
        linkAtTime(videoFrames, sourceId, videoSeconds, index);
        if (telemetrySampleTime !== undefined) {
            linkAtTime(telemetrySamples, telemetrySourceId ?? sourceId, telemetrySampleTime, index);
        }
    });

    const bounds = new Map<number, FrameBounds>();
    frames.forEach(({ videoSeconds }, index) => {
        const root = groups.find(index);
        const span = bounds.get(root) ?? { start: videoSeconds, end: videoSeconds };
        span.start = Math.min(span.start, videoSeconds);
        span.end = Math.max(span.end, videoSeconds);
        bounds.set(root, span);
    });

    const frameBounds = (index: number) => bounds.get(groups.find(index))!;
    const hasLaterTargets = examples.some(({ last, preferredLast }) => preferredLast !== undefined && preferredLast > last);
    const preferValidationSuffix = random ? random() >= 0.5 : true;
    const best = (hasLaterTargets ? chronologicalCut(examples, target, frameBounds, true, preferValidationSuffix) : undefined)
        ?? chronologicalCut(examples, target, frameBounds, false, preferValidationSuffix);
    if (!best) return undefined;
    const { time, validationSuffix } = best;
    return frames.map((_, index): RecordedEpochPartition | undefined => {
        const { start, end } = frameBounds(index);
        if (end <= time) return validationSuffix ? 'train' : 'validation';
        if (start > time) return validationSuffix ? 'validation' : 'train';
        // This raw frame or telemetry sample is reused at times on both sides.
        return undefined;
    });
}

function chronologicalCut(examples: readonly RecordedEpochExample[], target: number,
    frameBounds: (index: number) => FrameBounds, preferFullExamples: boolean, preferValidationSuffix: boolean) {
    // Each example can enter the prefix once its latest linked frame passes the cut.
    // It leaves the suffix as soon as its earliest linked frame reaches the cut.
    type Counts = { prefix: number; trainablePrefix: number; suffix: number; trainableSuffix: number };
    const events = new Map<number, Counts>();
    const at = (time: number) => {
        const event = events.get(time) ?? { prefix: 0, trainablePrefix: 0, suffix: 0, trainableSuffix: 0 };
        events.set(time, event);
        return event;
    };
    const totals: Counts = { prefix: 0, trainablePrefix: 0, suffix: 0, trainableSuffix: 0 };
    for (const { first, last, preferredLast, trainable } of examples) {
        let start = Infinity;
        let end = -Infinity;
        const endIndex = preferFullExamples ? preferredLast ?? last : last;
        for (let index = first; index <= endIndex; index++) {
            const span = frameBounds(index);
            start = Math.min(start, span.start);
            end = Math.max(end, span.end);
        }
        const firstEvent = at(start);
        const lastEvent = at(end);
        firstEvent.suffix--;
        lastEvent.prefix++;
        totals.suffix++;
        if (trainable) {
            firstEvent.trainableSuffix--;
            lastEvent.trainablePrefix++;
            totals.trainableSuffix++;
        }
    }

    let best: { time: number; validationSuffix: boolean; distance: number; trainable: number } | undefined;
    const consider = (time: number, validationSuffix: boolean, validation: number, trainable: number) => {
        if (!trainable || !validation) return;
        const distance = Math.abs(target - validation);
        const addsTraining = best && trainable > best.trainable;
        const prefersValidationSide = best && trainable === best.trainable
            && validationSuffix === preferValidationSuffix && best.validationSuffix !== preferValidationSuffix;
        if (!best || distance < best.distance || (distance === best.distance && (addsTraining || prefersValidationSide))) {
            best = { time, validationSuffix, distance, trainable };
        }
    };
    for (const [time, event] of Array.from(events).sort(([a], [b]) => a - b)) {
        totals.prefix += event.prefix;
        totals.trainablePrefix += event.trainablePrefix;
        totals.suffix += event.suffix;
        totals.trainableSuffix += event.trainableSuffix;
        consider(time, true, totals.suffix, totals.trainablePrefix);
        consider(time, false, totals.prefix, totals.trainableSuffix);
    }

    return best;
}

/** Assign collected frames to fixed training and validation partitions. */
export function splitRecordedEpochs(frames: readonly MeasuredRecordedEpochFrame[],
    examples: readonly RecordedEpochExample[] = frames.flatMap(({ consecutive, trainable }, index) =>
        index > 0 && consecutive ? [{ first: index - 1, last: index, trainable }] : []),
    random?: () => number): (RecordedEpochPartition | undefined)[] {
    const trainable = examples.reduce((count, example) => count + Number(example.trainable), 0);
    if (examples.length && !trainable) {
        throw new Error('The recording has no examples with a positive sampling weight. Adjust the sampling weights or select different annotations.');
    }
    const target = Math.max(1, Math.round(examples.length * VALIDATION_FRACTION));
    const partitions = wholeSources(frames, examples, target, trainable, random) ?? timeSplit(frames, examples, target, random);
    if (!partitions) {
        throw new Error('Select more aligned footage to provide separate consecutive samples for training and validation.');
    }
    return partitions;
}
