export type RecordedEpochPartition = 'train' | 'validation';

export interface MeasuredRecordedEpochFrame {
    sourceId: string;
    videoSeconds: number;
    telemetrySourceId?: string;
    /** Timestamp of the matched telemetry row in milliseconds. */
    telemetrySampleTime?: number;
    /** True when the preceding measured frame forms an aligned example with this frame. */
    consecutive: boolean;
    /** True when that example's origin category has a positive sampling weight. */
    trainable: boolean;
}

const VALIDATION_FRACTION = 0.2;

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

function wholeSources(frames: readonly MeasuredRecordedEpochFrame[], target: number, totalTrainable: number) {
    const groups = new FrameGroups(frames.length);
    const videos = new Map<string, number>();
    const telemetry = new Map<string, number>();
    frames.forEach(({ sourceId, telemetrySourceId }, index) => {
        linkFrames(groups, videos, sourceId, index);
        if (telemetrySourceId !== undefined) linkFrames(groups, telemetry, telemetrySourceId, index);
    });

    const counts = new Map<number, { examples: number; trainable: number }>();
    frames.forEach((frame, index) => {
        const root = groups.find(index);
        const count = counts.get(root) ?? { examples: 0, trainable: 0 };
        if (frame.consecutive && index > 0 && groups.find(index - 1) === root) {
            count.examples++;
            if (frame.trainable) count.trainable++;
        }
        counts.set(root, count);
    });

    const chosen = new Set<number>();
    let examples = 0;
    let trainable = totalTrainable;
    // Follow selected-file order when counts tie, independent of temporary media URLs.
    const candidates = Array.from(counts).filter(([, count]) => count.examples > 0);
    while (examples < target) {
        let best: typeof candidates[number] | undefined;
        let distance = chosen.size ? Math.abs(target - examples) : Infinity;
        for (const candidate of candidates) {
            const [root, count] = candidate;
            const difference = Math.abs(target - examples - count.examples);
            if (!chosen.has(root) && count.trainable < trainable && difference < distance) {
                best = candidate;
                distance = difference;
            }
        }
        if (!best) break;
        chosen.add(best[0]);
        examples += best[1].examples;
        trainable -= best[1].trainable;
    }

    if (chosen.size) {
        return frames.map((_, index): RecordedEpochPartition => chosen.has(groups.find(index)) ? 'validation' : 'train');
    }
    return undefined;
}

function timeSplit(frames: readonly MeasuredRecordedEpochFrame[], target: number) {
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

    const bounds = new Map<number, { start: number; end: number }>();
    frames.forEach(({ videoSeconds }, index) => {
        const root = groups.find(index);
        const span = bounds.get(root) ?? { start: videoSeconds, end: videoSeconds };
        span.start = Math.min(span.start, videoSeconds);
        span.end = Math.max(span.end, videoSeconds);
        bounds.set(root, span);
    });

    // Each pair can enter the prefix once its latest linked frame passes the cut.
    // It leaves the suffix as soon as its earliest linked frame reaches the cut.
    type Counts = { prefix: number; trainablePrefix: number; suffix: number; trainableSuffix: number };
    const events = new Map<number, Counts>();
    const at = (time: number) => {
        const event = events.get(time) ?? { prefix: 0, trainablePrefix: 0, suffix: 0, trainableSuffix: 0 };
        events.set(time, event);
        return event;
    };
    const totals: Counts = { prefix: 0, trainablePrefix: 0, suffix: 0, trainableSuffix: 0 };
    frames.forEach(({ consecutive, trainable }, index) => {
        if (!consecutive || index === 0) return;
        const previous = bounds.get(groups.find(index - 1))!;
        const current = bounds.get(groups.find(index))!;
        const first = at(Math.min(previous.start, current.start));
        const last = at(Math.max(previous.end, current.end));
        first.suffix--;
        last.prefix++;
        totals.suffix++;
        if (trainable) {
            first.trainableSuffix--;
            last.trainablePrefix++;
            totals.trainableSuffix++;
        }
    });

    let best: { time: number; validationSuffix: boolean; distance: number; trainable: number } | undefined;
    const consider = (time: number, validationSuffix: boolean, validation: number, trainable: number) => {
        if (!trainable || !validation) return;
        const distance = Math.abs(target - validation);
        const addsTraining = best && trainable > best.trainable;
        const prefersLaterValidation = best && trainable === best.trainable && validationSuffix && !best.validationSuffix;
        if (!best || distance < best.distance || (distance === best.distance && (addsTraining || prefersLaterValidation))) {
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

    if (!best) return undefined;
    const { time, validationSuffix } = best;
    return frames.map((_, index): RecordedEpochPartition | undefined => {
        const { start, end } = bounds.get(groups.find(index))!;
        if (end <= time) return validationSuffix ? 'train' : 'validation';
        if (start > time) return validationSuffix ? 'validation' : 'train';
        // This raw frame or telemetry sample is reused at times on both sides.
        return undefined;
    });
}

/** Assign media to fixed training and validation partitions before collecting model inputs. */
export function splitRecordedEpochs(frames: readonly MeasuredRecordedEpochFrame[]): (RecordedEpochPartition | undefined)[] {
    let examples = 0;
    let trainable = 0;
    frames.forEach((frame, index) => {
        if (index === 0 || !frame.consecutive) return;
        examples++;
        if (frame.trainable) trainable++;
    });
    if (examples && !trainable) {
        throw new Error('The recording has no examples with a positive sampling weight. Adjust the sampling weights or select different annotations.');
    }
    const target = Math.max(1, Math.round(examples * VALIDATION_FRACTION));
    const partitions = wholeSources(frames, target, trainable) ?? timeSplit(frames, target);
    if (!partitions) {
        throw new Error('Select more aligned footage to provide separate consecutive samples for training and validation.');
    }
    return partitions;
}
