import { shuffleRecordedSamples } from './recorded-driving-balance';

export type RecordedEpochPartition = 'train' | 'validation';

export interface MeasuredRecordedEpochFrame {
    sourceId: string;
    videoSeconds: number;
    /** Decoded presentation timestamp in seconds, when available. */
    videoSampleTime?: number;
    telemetrySourceId?: string;
    /** Timestamp of the matched telemetry row in milliseconds. */
    telemetrySampleTime?: number;
}

export interface RecordedPlanEpochExample {
    /** Inclusive frame indexes for the history, origin and first usable target. */
    first: number;
    last: number;
    /** Last usable target, used when a chronological cut can preserve full examples. */
    preferredLast?: number;
    /** Number of aligned forecast steps and the frame used for each of them. */
    targetCount?: number;
    targetFrames?: readonly number[];
    trainable: boolean;
    clipLabel: string | null;
}

const VALIDATION_FRACTION = 0.2;
type FrameBounds = { start: number; end: number };
type EpochSplit = { partitions: (RecordedEpochPartition | undefined)[]; longest: number };

function exampleLength({ targetCount, targetFrames }: RecordedPlanEpochExample) {
    return targetCount ?? targetFrames?.length ?? 1;
}

function longestExample(examples: readonly RecordedPlanEpochExample[]) {
    return examples.reduce((longest, example) => Math.max(longest, exampleLength(example)), 0);
}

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

function wholeSources(frames: readonly MeasuredRecordedEpochFrame[], examples: readonly RecordedPlanEpochExample[],
    target: number, totalTrainable: number, random?: () => number): EpochSplit | undefined {
    const groups = new FrameGroups(frames.length);
    const videos = new Map<string, number>();
    const telemetry = new Map<string, number>();
    frames.forEach(({ sourceId, telemetrySourceId }, index) => {
        linkFrames(groups, videos, sourceId, index);
        if (telemetrySourceId !== undefined) linkFrames(groups, telemetry, telemetrySourceId, index);
    });

    const counts = new Map<number, { examples: number; trainable: number; longest: number }>();
    frames.forEach((_, index) => {
        const root = groups.find(index);
        if (!counts.has(root)) counts.set(root, { examples: 0, trainable: 0, longest: 0 });
    });
    for (const example of examples) {
        const { first, last, trainable } = example;
        const root = groups.find(first);
        if (groups.find(last) !== root) continue;
        const count = counts.get(root)!;
        count.examples++;
        const length = groups.find(example.preferredLast ?? last) === root ? exampleLength(example) : 1;
        count.longest = Math.max(count.longest, length);
        if (trainable) count.trainable++;
    }

    const chosen = new Set<number>();
    let heldOut = 0;
    let trainable = totalTrainable;
    let longest = 0;
    // Start from selected-file order so temporary media URLs do not affect seeded ties.
    const eligible = Array.from(counts).filter(([, count]) => count.examples > 0);
    const candidates = random ? shuffleRecordedSamples(eligible, random) : eligible;
    while (heldOut < target) {
        let best: typeof candidates[number] | undefined;
        let distance = chosen.size ? Math.abs(target - heldOut) : Infinity;
        for (const candidate of candidates) {
            const [root, count] = candidate;
            const difference = Math.abs(target - heldOut - count.examples);
            if (chosen.has(root) || count.trainable >= trainable) continue;
            const length = Math.max(longest, count.longest);
            const bestLength = Math.max(longest, best?.[1].longest ?? 0);
            if (length > bestLength || (length === bestLength && difference < distance)) {
                best = candidate;
                distance = difference;
            }
        }
        if (!best) break;
        chosen.add(best[0]);
        heldOut += best[1].examples;
        trainable -= best[1].trainable;
        longest = Math.max(longest, best[1].longest);
    }

    if (chosen.size) {
        const partitions = frames.map((_, index): RecordedEpochPartition => chosen.has(groups.find(index)) ? 'validation' : 'train');
        return { partitions, longest };
    }
    return undefined;
}

function groupSharedSamples(frames: readonly MeasuredRecordedEpochFrame[]) {
    const groups = new FrameGroups(frames.length);
    const videoFrames = new Map<string, Map<number, number>>();
    const telemetrySamples = new Map<string, Map<number, number>>();
    const linkAtTime = (sources: Map<string, Map<number, number>>, source: string, time: number, index: number) => {
        const seen = sources.get(source) ?? new Map<number, number>();
        sources.set(source, seen);
        linkFrames(groups, seen, time, index);
    };
    frames.forEach(({ sourceId, videoSeconds, videoSampleTime, telemetrySourceId, telemetrySampleTime }, index) => {
        linkAtTime(videoFrames, sourceId, videoSampleTime ?? videoSeconds, index);
        if (telemetrySampleTime !== undefined) {
            linkAtTime(telemetrySamples, telemetrySourceId ?? sourceId, telemetrySampleTime, index);
        }
    });
    return groups;
}

function timeSplit(frames: readonly MeasuredRecordedEpochFrame[], examples: readonly RecordedPlanEpochExample[], target: number,
    longestAvailable: number, random?: () => number): EpochSplit | undefined {
    const groups = groupSharedSamples(frames);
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
    const fullTraining = hasLaterTargets ? chronologicalCut(examples, target, frameBounds, true, preferValidationSuffix) : undefined;
    const partialTraining = !fullTraining || fullTraining.longest < longestAvailable
        ? chronologicalCut(examples, target, frameBounds, false, preferValidationSuffix) : undefined;
    const best = partialTraining && (!fullTraining || partialTraining.longest > fullTraining.longest) ? partialTraining : fullTraining;
    if (!best) return undefined;
    const { time, validationSuffix } = best;
    const partitions = frames.map((_, index): RecordedEpochPartition | undefined => {
        const { start, end } = frameBounds(index);
        if (end <= time) return validationSuffix ? 'train' : 'validation';
        if (start > time) return validationSuffix ? 'validation' : 'train';
        // This raw frame or telemetry sample is reused at times on both sides.
        return undefined;
    });
    return { partitions, longest: best.longest };
}

function chronologicalCut(examples: readonly RecordedPlanEpochExample[], target: number,
    frameBounds: (index: number) => FrameBounds, preferFullExamples: boolean, preferValidationSuffix: boolean) {
    // Each example can enter the prefix once its latest linked frame passes the cut.
    // It leaves the suffix as soon as its earliest linked frame reaches the cut.
    const emptyCounts = () => ({ prefix: 0, trainablePrefix: 0, suffix: 0, trainableSuffix: 0, longestPrefix: 0, longestSuffix: 0 });
    type Counts = ReturnType<typeof emptyCounts>;
    const events = new Map<number, Counts>();
    const at = (time: number) => {
        const event = events.get(time) ?? emptyCounts();
        events.set(time, event);
        return event;
    };
    const rank = (start: number, end: number, length: number) => {
        const firstEvent = at(start), lastEvent = at(end);
        firstEvent.longestSuffix = Math.max(firstEvent.longestSuffix, length);
        lastEvent.longestPrefix = Math.max(lastEvent.longestPrefix, length);
    };
    const totals = emptyCounts();
    for (const example of examples) {
        const { first, last, preferredLast = last, targetFrames, trainable } = example;
        const hasLength = example.targetCount !== undefined || targetFrames !== undefined;
        const trainingEnd = preferFullExamples ? preferredLast : last;
        const validationEnd = hasLength ? last : trainingEnd;
        let start = Infinity;
        let end = -Infinity;
        let scoredTargets = 0;
        const endIndex = hasLength ? Math.max(preferredLast, trainingEnd) : trainingEnd;
        for (let index = first; index <= endIndex; index++) {
            const span = frameBounds(index);
            start = Math.min(start, span.start);
            end = Math.max(end, span.end);
            if (index === validationEnd) {
                at(start).suffix--;
                at(end).prefix++;
                totals.suffix++;
                rank(start, end, 1);
            }
            if (targetFrames && targetFrames[scoredTargets] === index) {
                do { scoredTargets++; } while (targetFrames[scoredTargets] === index);
                rank(start, end, scoredTargets);
            } else if (!targetFrames && hasLength && index === preferredLast) {
                rank(start, end, exampleLength(example));
            }
            if (trainable && index === trainingEnd) {
                at(start).trainableSuffix--;
                at(end).trainablePrefix++;
                totals.trainableSuffix++;
            }
        }
    }

    let best: { time: number; validationSuffix: boolean; distance: number; trainable: number; longest: number } | undefined;
    const consider = (time: number, validationSuffix: boolean, validation: number, trainable: number, longest: number) => {
        if (!trainable || !validation) return;
        const distance = Math.abs(target - validation);
        const addsTraining = best && trainable > best.trainable;
        const prefersValidationSide = best && trainable === best.trainable
            && validationSuffix === preferValidationSuffix && best.validationSuffix !== preferValidationSuffix;
        if (!best || longest > best.longest || (longest === best.longest
            && (distance < best.distance || (distance === best.distance && (addsTraining || prefersValidationSide))))) {
            best = { time, validationSuffix, distance, trainable, longest };
        }
    };
    const ordered = Array.from(events).sort(([a], [b]) => a - b);
    // A cut at a slot's earliest frame excludes that slot from the suffix.
    let longestSuffix = 0;
    for (let index = ordered.length - 1; index >= 0; index--) {
        const event = ordered[index][1];
        const longer = Math.max(longestSuffix, event.longestSuffix);
        event.longestSuffix = longestSuffix;
        longestSuffix = longer;
    }
    for (const [time, event] of ordered) {
        totals.prefix += event.prefix;
        totals.trainablePrefix += event.trainablePrefix;
        totals.suffix += event.suffix;
        totals.trainableSuffix += event.trainableSuffix;
        totals.longestPrefix = Math.max(totals.longestPrefix, event.longestPrefix);
        consider(time, true, totals.suffix, totals.trainablePrefix, event.longestSuffix);
        consider(time, false, totals.prefix, totals.trainableSuffix, totals.longestPrefix);
    }

    return best;
}

function trySplitRecordedEpochs(frames: readonly MeasuredRecordedEpochFrame[], examples: readonly RecordedPlanEpochExample[],
    random?: () => number) {
    const trainable = examples.reduce((count, example) => count + Number(example.trainable), 0);
    if (!trainable) return undefined;
    const target = Math.max(1, Math.round(examples.length * VALIDATION_FRACTION));
    const longest = longestExample(examples);
    const sourceSplit = wholeSources(frames, examples, target, trainable, random);
    if (sourceSplit?.longest === longest) return sourceSplit.partitions;
    const chronological = timeSplit(frames, examples, target, longest, random);
    return chronological && (!sourceSplit || chronological.longest > sourceSplit.longest)
        ? chronological.partitions : sourceSplit?.partitions;
}

/** Assign recorded plans to fixed training and validation partitions. */
export function splitRecordedPlanEpochs(frames: readonly MeasuredRecordedEpochFrame[], examples: readonly RecordedPlanEpochExample[],
    random?: () => number, allowTrainingOnly = false): (RecordedEpochPartition | undefined)[] {
    if (examples.length && !examples.some(({ trainable }) => trainable)) {
        throw new Error('Recorded SAC needs consecutive samples with a valid drive direction and a positive sampling weight. Adjust the weights or select more footage.');
    }
    const partitions = trySplitRecordedEpochs(frames, examples, random);
    if (!partitions && allowTrainingOnly && examples.length) return frames.map(() => 'train');
    if (!partitions) throw new Error('Select more aligned footage to provide separate consecutive samples for training and validation.');
    const assigned = partitions;
    const hasPartition = ({ first, last }: RecordedPlanEpochExample, partition: RecordedEpochPartition) => {
        for (let index = first; index <= last; index++) {
            if (assigned[index] !== partition) return false;
        }
        return true;
    };
    const heldOutLabels = new Set(examples.filter(example => hasPartition(example, 'validation')).map(({ clipLabel }) => clipLabel));
    const missingLabels = new Map<string | null, RecordedPlanEpochExample[]>();
    for (const example of examples) {
        if (heldOutLabels.has(example.clipLabel)) continue;
        const candidates = missingLabels.get(example.clipLabel) ?? [];
        candidates.push(example);
        missingLabels.set(example.clipLabel, candidates);
    }
    if (!missingLabels.size) return partitions;

    // Moving a sample into validation also moves any reuse of its video frame or telemetry row.
    const groups = groupSharedSamples(frames);
    const roots = frames.map((_, index) => groups.find(index));
    const trainingByGroup = new Map<number, RecordedPlanEpochExample[]>();
    const trainingCounts = new Map<string | null, number>();
    const retainedTraining = new Set<RecordedPlanEpochExample>();
    for (const example of examples) {
        if (!example.trainable || !hasPartition(example, 'train')) continue;
        retainedTraining.add(example);
        trainingCounts.set(example.clipLabel, (trainingCounts.get(example.clipLabel) ?? 0) + 1);
        for (const root of Array.from(new Set(roots.slice(example.first, example.last + 1)))) {
            const dependents = trainingByGroup.get(root) ?? [];
            dependents.push(example);
            trainingByGroup.set(root, dependents);
        }
    }

    const inspectSpan = (first: number, last: number) => {
        const checked = new Set<number>();
        const affected = new Set<RecordedPlanEpochExample>();
        const lostByLabel = new Map<string | null, number>();

        const canHoldOutGroup = (root: number) => {
            if (assigned[root] === undefined) return false;
            for (const plan of trainingByGroup.get(root) ?? []) {
                if (!retainedTraining.has(plan) || affected.has(plan)) continue;
                const lost = (lostByLabel.get(plan.clipLabel) ?? 0) + 1;
                // Keep a usable training example for every label already represented in training.
                if (lost === trainingCounts.get(plan.clipLabel)) return false;
                affected.add(plan);
                lostByLabel.set(plan.clipLabel, lost);
            }
            return true;
        };

        let index = first;
        for (; index <= last; index++) {
            const root = roots[index];
            if (checked.has(root)) continue;
            if (!canHoldOutGroup(root)) break;
            checked.add(root);
        }
        return { last: index - 1, checked, affected, lostByLabel };
    };

    missingLabels.forEach(candidates => {
        let best: { first: number; last: number; length: number } | undefined;
        for (const example of candidates) {
            if (best && exampleLength(example) <= best.length) continue;
            const { first, last, preferredLast = last, targetFrames } = example;
            const available = inspectSpan(first, preferredLast).last;
            if (available < last) continue;
            const length = targetFrames ? targetFrames.filter(index => index <= available).length
                : available === preferredLast ? exampleLength(example) : 1;
            if (!best || length > best.length) {
                const end = targetFrames?.[length - 1] ?? (available === preferredLast ? preferredLast : last);
                best = { first, last: end, length };
            }
        }
        if (!best) return;
        const { checked, affected, lostByLabel } = inspectSpan(best.first, best.last);
        checked.forEach(root => { assigned[root] = 'validation'; });
        affected.forEach(plan => retainedTraining.delete(plan));
        lostByLabel.forEach((lost, label) => trainingCounts.set(label, trainingCounts.get(label)! - lost));
    });
    return roots.map(root => assigned[root]);
}
