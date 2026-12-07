import { RECORDED_SAMPLING_CATEGORIES, UNLABELED_RECORDED_SAMPLING_CATEGORY,
    type RecordedSamplingCategory, type RecordedSamplingWeights } from './driving-model-config';

const normalize = (label: string | undefined) => label?.trim().toLowerCase() ?? '';
const categoriesByLabel = new Map(RECORDED_SAMPLING_CATEGORIES.map((category) => [normalize(category), category] as const));
export const recordedSamplingCategory = (label?: string): RecordedSamplingCategory =>
    categoriesByLabel.get(normalize(label)) ?? UNLABELED_RECORDED_SAMPLING_CATEGORY;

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

/** Interleave shuffled clips by category weight. Callers pass only samples with positive weights. */
export function* interleaveRecordedSamples<T extends { category: RecordedSamplingCategory; clipId?: string }>(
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
