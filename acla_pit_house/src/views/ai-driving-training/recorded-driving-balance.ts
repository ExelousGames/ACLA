import { DEFAULT_DRIVING_CONFIG, RECORDED_SAMPLING_CATEGORIES, RECORDED_SAMPLING_GROUPS,
    type DrivingModelConfig, type RecordedSamplingCategory } from './driving-model-config';
import { recordedClipLabels, type RecordedClipLabels } from './recorded-clip-labels';

type SamplingConfig = Pick<DrivingModelConfig, 'recordedSamplingWeights' | 'recordedRankWeights'>;
type RecordedTrainingSample = { categories: readonly RecordedSamplingCategory[]; rank: number; clipId: string };

export function recordedSamplingCategories(labels?: RecordedClipLabels, legacy?: string | null): RecordedSamplingCategory[] {
    const values = recordedClipLabels(labels, legacy);
    return RECORDED_SAMPLING_GROUPS.map(({ dimension, unspecified }) => values[dimension] ?? unspecified);
}

const rankCount = DEFAULT_DRIVING_CONFIG.recordedRankWeights.length;

/** Rank all training plans before filtering. Blank fields must not outweigh an actual maneuver label. */
export function rankRecordedSamples<T extends { score: number; categories: readonly string[] }>(samples: readonly T[]) {
    const groups = new Map<string, number[]>();
    const sums = samples.map(() => 0);
    const counts = samples.map(() => 0);
    samples.forEach(({ categories }, index) => {
        const labels = categories.filter((label, i) => label !== RECORDED_SAMPLING_GROUPS[i].unspecified);
        if (!labels.length) labels.push('Unlabeled');
        for (const label of labels) {
            const indices = groups.get(label) ?? [];
            indices.push(index);
            groups.set(label, indices);
        }
        counts[index] = labels.length;
    });
    groups.forEach(indices => {
        indices.sort((a, b) => samples[a].score - samples[b].score);
        for (let start = 0; start < indices.length;) {
            let end = start + 1;
            while (end < indices.length && samples[indices[end]].score === samples[indices[start]].score) end++;
            // Midpoint percentile keeps ties together. A singleton has no peers and gets the middle rank.
            const percentile = indices.length === 1 ? 0.5 : (start + end - 1) / (2 * (indices.length - 1));
            const rank = Math.max(1, Math.ceil(rankCount * percentile));
            for (let i = start; i < end; i++) sums[indices[i]] += rank;
            start = end;
        }
    });
    return samples.map((sample, i) => ({ ...sample, rank: Math.round(sums[i] / counts[i]) }));
}

export const recordedSampleWeight = ({ categories, rank }: Pick<RecordedTrainingSample, 'categories' | 'rank'>,
    { recordedSamplingWeights, recordedRankWeights }: SamplingConfig) =>
    categories.reduce((weight, label) => weight * recordedSamplingWeights[label], recordedRankWeights[rank - 1]);

type PlanCounts = { clips: number; samples: number; eligible: number };
type LabelCount = PlanCounts & {
    category: string;
    status: 'excluded' | 'unused' | 'missing' | 'filtered' | 'low' | 'ok';
};
export type RecordedLabelBalance = PlanCounts & {
    groups: { title: string; rows: LabelCount[] }[];
};

function countGroup(title: string, rows: LabelCount[]) {
    const largest = Math.max(...rows.map(row => row.eligible));
    for (const row of rows) {
        if (row.status === 'ok' && row.eligible * 2 < largest) row.status = 'low';
    }
    rows.sort((a, b) => b.eligible - a.eligible || b.samples - a.samples
        || Number(a.status === 'excluded') - Number(b.status === 'excluded'));
    return { title, rows };
}

/** Count each plan once per category and once by its final rank, before any repeated draws or epochs. */
export function recordedLabelBalance(candidates: readonly RecordedTrainingSample[], selected: readonly RecordedTrainingSample[],
    { recordedSamplingWeights, recordedRankWeights }: SamplingConfig): RecordedLabelBalance {
    const emptyCount = () => ({ clips: new Set<string>(), samples: 0, eligible: 0 });
    const counts = new Map(RECORDED_SAMPLING_CATEGORIES.map(category => [category, emptyCount()]));
    const ranks = recordedRankWeights.map(emptyCount);
    const clips = new Set<string>();
    for (const { categories, clipId, rank } of candidates) {
        clips.add(clipId);
        ranks[rank - 1].clips.add(clipId);
        ranks[rank - 1].samples++;
        for (const category of categories) {
            const count = counts.get(category)!;
            count.clips.add(clipId);
            count.samples++;
        }
    }
    for (const { categories, rank } of selected) {
        ranks[rank - 1].eligible++;
        for (const category of categories) counts.get(category)!.eligible++;
    }
    function row(category: string, count: ReturnType<typeof emptyCount>, weight: number, rank = false): LabelCount {
        const { clips, samples, eligible } = count;
        return { category, clips: clips.size, samples, eligible,
            status: !weight ? 'excluded' : !samples ? (rank ? 'unused' : 'missing') : !eligible ? 'filtered' : 'ok' };
    }
    const groups = RECORDED_SAMPLING_GROUPS.map(({ title, labels }) => countGroup(title,
        labels.map(label => row(label, counts.get(label)!, recordedSamplingWeights[label]))));
    groups.push({ title: 'Sample rank', rows: ranks.map((count, i) => row(`Rank ${i + 1}`, count, recordedRankWeights[i], true)) });
    return { clips: clips.size, samples: candidates.length, eligible: selected.length, groups };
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

export function eligibleRecordedSamples<T extends RecordedTrainingSample>(samples: readonly T[], config: SamplingConfig): T[] {
    return samples.filter(sample => recordedSampleWeight(sample, config) > 0);
}

/** One draw per eligible plan. Equal rank weights share a pool to preserve clip interleaving. */
export function* interleaveRecordedSamples<T extends RecordedTrainingSample>(samples: readonly T[], config: SamplingConfig,
    random: () => number) {
    let draws = 0;
    const pools = new Map<string, { clips: Map<string, T[]>; size: number; weight: number }>();
    for (const sample of samples) {
        const weight = recordedSampleWeight(sample, config);
        if (!weight) continue;
        draws++;
        const key = sample.categories.join('\0') + '\0' + weight;
        let pool = pools.get(key);
        if (!pool) {
            pool = { clips: new Map(), size: 0, weight };
            pools.set(key, pool);
        }
        pool.size++;
        let clip = pool.clips.get(sample.clipId);
        if (!clip) pool.clips.set(sample.clipId, clip = []);
        clip.push(sample);
    }
    if (!draws) return;
    // Round cumulative quotas with a seeded offset so small nonzero weights have
    // a chance in short epochs and the quotas always sum to the epoch size.
    const ordered = shuffleRecordedSamples(Array.from(pools.values()), random);
    const total = ordered.reduce((sum, pool) => sum + pool.size * pool.weight, 0);
    const offset = random();
    let cumulative = 0, assigned = 0;
    const groups = ordered.flatMap(({ clips, size, weight }, index) => {
        cumulative += size * weight;
        const through = index === ordered.length - 1 ? draws : Math.floor(draws * (cumulative / total) + offset);
        const quota = through - assigned;
        assigned = through;
        if (!quota) return [];
        const items = Array.from(clips.values());
        return [{ items, queue: shuffledClipSamples(items, random), quota, credit: 0 }];
    });
    for (let i = 0; i < draws; i++) {
        let group = groups[0];
        for (const candidate of groups) {
            candidate.credit += candidate.quota;
            if (candidate.credit > group.credit) group = candidate;
        }
        group.credit -= draws;
        let next = group.queue.next();
        if (next.done) {
            group.queue = shuffledClipSamples(group.items, random);
            next = group.queue.next();
        }
        yield next.value!;
    }
}
