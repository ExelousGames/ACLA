import { DEFAULT_DRIVING_CONFIG, RECORDED_SAMPLING_CATEGORIES, UNLABELED_RECORDED_SAMPLING_CATEGORY, validRecordedSuccessPercent,
    type RecordedSamplingCategory, type RecordedSamplingWeights } from './driving-model-config';
import type { RecordedClipOutcome } from './recorded-driving-session';

type RecordedTrainingSample = { category: RecordedSamplingCategory; clipId?: string; clipOutcome?: RecordedClipOutcome };

const normalize = (label: string | undefined) => label?.trim().toLowerCase() ?? '';
const categoriesByLabel = new Map(RECORDED_SAMPLING_CATEGORIES.map((category) => [normalize(category), category] as const));
export const recordedSamplingCategory = (label?: string): RecordedSamplingCategory =>
    categoriesByLabel.get(normalize(label)) ?? UNLABELED_RECORDED_SAMPLING_CATEGORY;

type LabelSample = { category: RecordedSamplingCategory; clipId: string };
export type RecordedLabelBalance = {
    category: RecordedSamplingCategory;
    clips: number;
    samples: number;
    eligible: number | null;
    status: 'excluded' | 'missing' | 'low' | 'ok' | 'unavailable';
}[];

/** Count each aligned training plan once, before any repeated draws or epochs. */
export function recordedLabelBalance(candidates: readonly LabelSample[], selected: readonly LabelSample[] | undefined,
    weights: RecordedSamplingWeights): RecordedLabelBalance {
    const counts = new Map(RECORDED_SAMPLING_CATEGORIES.map(category =>
        [category, { clips: new Set<string>(), samples: 0, eligible: 0 }]));
    for (const { category, clipId } of candidates) {
        const count = counts.get(category)!;
        count.clips.add(clipId);
        count.samples++;
    }
    let largest = 0;
    for (const { category } of selected ?? []) {
        const count = counts.get(category)!;
        count.eligible++;
        largest = Math.max(largest, count.eligible);
    }
    return Array.from(counts, ([category, { clips, samples, eligible }]) => ({
        category, clips: clips.size, samples, eligible: selected ? eligible : null,
        status: !weights[category] ? 'excluded' : !selected ? 'unavailable'
            : !eligible ? 'missing' : eligible * 2 < largest ? 'low' : 'ok',
    }));
}

export function shuffleRecordedSamples<T>(items: readonly T[], random: () => number): T[] {
    const result = items.slice();
    for (let i = result.length - 1; i > 0; i--) {
        const j = Math.floor(random() * (i + 1));
        [result[i], result[j]] = [result[j], result[i]];
    }
    return result;
}

function* shuffledClipSamples<T>(clips: T[][], random: () => number) {
    const cycle = shuffleRecordedSamples(clips, random).map(clip => shuffleRecordedSamples(clip, random));
    while (cycle.length) {
        let remaining = 0;
        for (const clip of cycle) {
            yield clip.pop()!;
            if (clip.length) cycle[remaining++] = clip;
        }
        cycle.length = remaining;
    }
}

/** An epoch has one draw per eligible plan. Labels with zero weight never contribute. */
export function eligibleRecordedSamples<T extends RecordedTrainingSample>(samples: readonly T[],
    weights: RecordedSamplingWeights, successPercent: number): T[] {
    if (!validRecordedSuccessPercent(successPercent)) {
        throw new Error('Set the success percentage to a whole number from 0 to 100.');
    }
    if (!samples.length) return [];
    const weighted = samples.filter(({ category }) => weights[category] > 0);
    if (!samples.some(({ clipOutcome }) => clipOutcome !== undefined)) {
        // Archives prepared before outcomes were available carry no success/failure signal.
        if (successPercent !== DEFAULT_DRIVING_CONFIG.recordedSuccessPercent) {
            throw new Error('Label the clips as success or failed and prepare them again before changing the outcome percentages.');
        }
        return weighted;
    }
    const selected = weighted.filter(({ clipOutcome }) =>
        (clipOutcome === 'success' && successPercent > 0) || (clipOutcome === 'failed' && successPercent < 100));
    for (const outcome of ['success', 'failed'] as const) {
        const percent = outcome === 'success' ? successPercent : 100 - successPercent;
        if (percent && !selected.some(({ clipOutcome }) => clipOutcome === outcome)) {
            throw new Error(`No eligible ${outcome} clips for training. Set this outcome to 0%, adjust the label weights, or label more clips and prepare them again.`);
        }
    }
    return selected;
}

/** Interleave shuffled clips by category weight, without replacement within a pass. */
function* interleaveByLabel<T extends RecordedTrainingSample>(
    samples: readonly T[], weights: RecordedSamplingWeights, random: () => number,
) {
    const pools = new Map<RecordedSamplingCategory, Map<string | undefined, T[]>>();
    for (const sample of samples) {
        let pool = pools.get(sample.category);
        if (!pool) pools.set(sample.category, pool = new Map());
        let clip = pool.get(sample.clipId);
        if (!clip) pool.set(sample.clipId, clip = []);
        clip.push(sample);
    }
    const groups = shuffleRecordedSamples(Array.from(pools), random).map(([category, clips]) => {
        const queue = shuffledClipSamples(Array.from(clips.values()), random);
        return { queue, next: queue.next(), weight: weights[category], credit: 0 };
    });
    let totalWeight = groups.reduce((total, group) => total + group.weight, 0);
    while (groups.length) {
        let selected = groups[0];
        for (const group of groups) {
            group.credit += group.weight;
            if (group.credit > selected.credit) selected = group;
        }
        selected.credit -= totalWeight;
        if (!selected.next.done) yield selected.next.value;
        selected.next = selected.queue.next();
        if (selected.next.done) {
            totalWeight -= selected.weight;
            groups.splice(groups.indexOf(selected), 1);
        }
    }
}

function drawFromClips<T extends RecordedTrainingSample>(samples: readonly T[], weights: RecordedSamplingWeights, random: () => number) {
    let queue = interleaveByLabel(samples, weights, random);
    return () => {
        const next = queue.next();
        if (!next.done) return next.value;
        // A small outcome pool can be exhausted several times within one epoch.
        queue = interleaveByLabel(samples, weights, random);
        return queue.next().value!;
    };
}

/** Apply the requested mix to draws from clips, independent of their durations. */
export function* interleaveRecordedSamples<T extends RecordedTrainingSample>(samples: readonly T[], weights: RecordedSamplingWeights,
    random: () => number, successPercent = DEFAULT_DRIVING_CONFIG.recordedSuccessPercent, epochIndex = 0) {
    const selected = eligibleRecordedSamples(samples, weights, successPercent);
    if (!selected.length) return;
    if (!selected[0].clipOutcome || successPercent === 0 || successPercent === 100) {
        const draw = drawFromClips(selected, weights, random);
        for (let i = 0; i < selected.length; i++) yield draw();
        return;
    }
    const success = drawFromClips(selected.filter(sample => sample.clipOutcome === 'success'), weights, random);
    const failed = drawFromClips(selected.filter(sample => sample.clipOutcome === 'failed'), weights, random);
    // Carry fractional draws across batches and epochs, including runs with only a few clips.
    const start = epochIndex * selected.length;
    const successes = (draws: number) => Math.round(draws * successPercent / 100);
    for (let i = start; i < start + selected.length; i++) {
        yield successes(i + 1) > successes(i) ? success() : failed();
    }
}
