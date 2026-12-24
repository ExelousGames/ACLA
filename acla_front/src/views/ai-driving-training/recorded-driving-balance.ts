import { DEFAULT_DRIVING_CONFIG, RECORDED_SAMPLING_CATEGORIES, RECORDED_SAMPLING_GROUPS, validRecordedSuccessPercent,
    type RecordedSamplingCategory, type RecordedSamplingWeights } from './driving-model-config';
import type { RecordedClipOutcome } from './recorded-driving-session';
import { recordedClipLabels, type RecordedClipLabels } from './recorded-clip-labels';

type RecordedTrainingSample = { categories: readonly RecordedSamplingCategory[]; clipId?: string; clipOutcome?: RecordedClipOutcome };

export function recordedSamplingCategories(labels?: RecordedClipLabels, legacy?: string | null): RecordedSamplingCategory[] {
    const values = recordedClipLabels(labels, legacy);
    return RECORDED_SAMPLING_GROUPS.map(({ dimension, unspecified }) => values[dimension] ?? unspecified);
}

export const recordedSampleWeight = ({ categories }: RecordedTrainingSample, weights: RecordedSamplingWeights) =>
    categories.reduce((weight, label) => weight * weights[label], 1);

type LabelSample = RecordedTrainingSample & { clipId: string };
type PlanCounts = {
    clips: number;
    samples: number;
    eligible: number | null;
};
type LabelCount = PlanCounts & {
    category: string;
    status: 'excluded' | 'unused' | 'missing' | 'filtered' | 'low' | 'ok' | 'unavailable';
};
export type RecordedLabelBalance = PlanCounts & {
    groups: { title: string; rows: LabelCount[] }[];
};

function countGroup(title: string, rows: LabelCount[]) {
    const largest = Math.max(...rows.map(row => row.eligible ?? 0));
    for (const row of rows) {
        if (row.status === 'ok' && row.eligible !== null && row.eligible * 2 < largest) row.status = 'low';
    }
    rows.sort((a, b) => (b.eligible ?? 0) - (a.eligible ?? 0) || b.samples - a.samples
        || Number(a.status === 'excluded') - Number(b.status === 'excluded'));
    return { title, rows };
}

/** Count each plan once per category, before any repeated draws or epochs. */
export function recordedLabelBalance(candidates: readonly LabelSample[], selected: readonly LabelSample[] | undefined,
    weights: RecordedSamplingWeights, successPercent: number): RecordedLabelBalance {
    const emptyCount = () => ({ clips: new Set<string>(), samples: 0, eligible: 0 });
    const counts = new Map(RECORDED_SAMPLING_CATEGORIES.map(category => [category, emptyCount()]));
    const outcomes = { success: emptyCount(), failed: emptyCount(), unspecified: emptyCount() };
    const clips = new Set<string>();
    for (const { categories, clipId, clipOutcome } of candidates) {
        clips.add(clipId);
        const outcome = outcomes[clipOutcome ?? 'unspecified'];
        outcome.clips.add(clipId);
        outcome.samples++;
        for (const category of categories) {
            const count = counts.get(category)!;
            count.clips.add(clipId);
            count.samples++;
        }
    }
    for (const { categories, clipOutcome } of selected ?? []) {
        outcomes[clipOutcome ?? 'unspecified'].eligible++;
        for (const category of categories) counts.get(category)!.eligible++;
    }
    function row(category: string, count: ReturnType<typeof emptyCount>, status?: LabelCount['status']): LabelCount {
        const { clips, samples, eligible } = count;
        return { category, clips: clips.size, samples, eligible: selected ? eligible : null,
            status: status ?? (!selected ? 'unavailable' : !samples ? 'missing' : !eligible ? 'filtered' : 'ok') };
    }
    const groups = RECORDED_SAMPLING_GROUPS.map(({ title, labels }) => countGroup(title,
        labels.map(label => row(label, counts.get(label)!, weights[label] ? undefined : 'excluded'))));

    // A legacy archive can train without any outcome annotations at the default mix.
    const unmarked = outcomes.unspecified.samples === candidates.length;
    const legacy = unmarked && successPercent === DEFAULT_DRIVING_CONFIG.recordedSuccessPercent;
    const outcomeRows = (['success', 'failed'] as const).map(outcome => {
        const count = outcomes[outcome];
        const percent = outcome === 'success' ? successPercent : 100 - successPercent;
        const label = outcome === 'success' ? 'Success' : 'Failed';
        if (legacy) return row(label, count, 'unused');
        if (!percent) return row(label, count, 'excluded');
        // Selection can fail precisely because a requested outcome has no usable plans.
        if (!count.samples) return row(label, count, 'missing');
        if (!selected && !candidates.some(sample => sample.clipOutcome === outcome && recordedSampleWeight(sample, weights) > 0)) {
            return row(label, count, 'filtered');
        }
        return row(label, count);
    });
    if (outcomes.unspecified.samples) {
        outcomeRows.push(row('Unspecified', outcomes.unspecified, legacy ? undefined : 'excluded'));
    }
    groups.push(countGroup('Clip outcome', outcomeRows));

    return { clips: clips.size, samples: candidates.length, eligible: selected?.length ?? null, groups };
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
    const weighted = samples.filter(sample => recordedSampleWeight(sample, weights) > 0);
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

/** Allocate one pool per combination. A plan with three labels still gets one draw at neutral weights. */
function drawFromClips<T extends RecordedTrainingSample>(
    samples: readonly T[], weights: RecordedSamplingWeights, random: () => number, draws: number,
) {
    const pools = new Map<string, { clips: Map<string | undefined, T[]>; size: number; weight: number }>();
    for (const sample of samples) {
        const key = sample.categories.join('\0');
        let pool = pools.get(key);
        if (!pool) {
            pool = { clips: new Map(), size: 0, weight: recordedSampleWeight(sample, weights) };
            pools.set(key, pool);
        }
        pool.size++;
        let clip = pool.clips.get(sample.clipId);
        if (!clip) pool.clips.set(sample.clipId, clip = []);
        clip.push(sample);
    }
    // Round cumulative quotas with a seeded offset so small nonzero weights have
    // a chance in short epochs and the quotas always sum to the outcome budget.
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
    return () => {
        let selected = groups[0];
        for (const group of groups) {
            group.credit += group.quota;
            if (group.credit > selected.credit) selected = group;
        }
        selected.credit -= draws;
        const next = selected.queue.next();
        if (!next.done) return next.value;
        selected.queue = shuffledClipSamples(selected.items, random);
        return selected.queue.next().value!;
    };
}

/** Apply the requested mix to draws from clips, independent of their durations. */
export function* interleaveRecordedSamples<T extends RecordedTrainingSample>(samples: readonly T[], weights: RecordedSamplingWeights,
    random: () => number, successPercent = DEFAULT_DRIVING_CONFIG.recordedSuccessPercent, epochIndex = 0) {
    const selected = eligibleRecordedSamples(samples, weights, successPercent);
    if (!selected.length) return;
    if (!selected[0].clipOutcome || successPercent === 0 || successPercent === 100) {
        const draw = drawFromClips(selected, weights, random, selected.length);
        for (let i = 0; i < selected.length; i++) yield draw();
        return;
    }
    // Carry fractional draws across batches and epochs, including runs with only a few clips.
    const start = epochIndex * selected.length;
    const successes = (draws: number) => Math.round(draws * successPercent / 100);
    const successDraws = successes(start + selected.length) - successes(start);
    const success = drawFromClips(selected.filter(sample => sample.clipOutcome === 'success'), weights, random, successDraws);
    const failed = drawFromClips(selected.filter(sample => sample.clipOutcome === 'failed'), weights, random, selected.length - successDraws);
    for (let i = start; i < start + selected.length; i++) {
        yield successes(i + 1) > successes(i) ? success() : failed();
    }
}
