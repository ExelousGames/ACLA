import { DRIVING_HISTORY_FRAMES, recordedForecastTimes, type DrivingModelConfig } from './driving-model-config';
import type { RecordedEpochPartition } from './driving-recorded-epochs';
import type { RecordedClipLabels } from './recorded-clip-labels';
import { recordedSamplingCategories } from './recorded-driving-balance';
import { isConsecutiveRecordedTiming, RECORDED_SAMPLE_STRIDE_SECONDS, recordedSampleWindows, type RecordedPlanOrigin } from './recorded-driving-replay';
import { recordedFrameRequests, type RecordedClipOutcome, type RecordedDrivingRow } from './recorded-driving-session';

export type ClipSplit = { prefix: RecordedEpochPartition; cut?: number };
type TimedRow = Pick<RecordedDrivingRow, 'index' | 'timeSeconds' | 'segment'> & {
    normalizedPosition?: number | null;
    live?: boolean;
    vision: boolean;
};

export interface RecordedSplitClip {
    sourceId: string;
    telemetrySourceId: string;
    label: string | null;
    clipLabels?: RecordedClipLabels;
    outcome?: RecordedClipOutcome;
    startSeconds: number;
    endSeconds: number;
    rows: TimedRow[];
}

const HOLDOUT_FRACTION = 0.2;

// Use the replay clock and target alignment before loading a model or any reference laps.
// A long range alone does not guarantee a usable history or a complete forecast.
function measuredSteps(clip: RecordedSplitClip, config: DrivingModelConfig, from = -Infinity, to = Infinity): number {
    const rows = from === -Infinity && to === Infinity ? clip.rows
        : clip.rows.filter(row => row.timeSeconds >= from && row.timeSeconds < to);
    if (rows.length < DRIVING_HISTORY_FRAMES + 2) return 0;
    const start = clip.startSeconds < from ? rows[0].timeSeconds : clip.startSeconds;
    const end = clip.endSeconds >= to ? rows[rows.length - 1].timeSeconds : clip.endSeconds;
    const origins: RecordedPlanOrigin[] = [];
    let previous: { capturedAt: number; measuredAt: number; normalizedPosition: number | null; segment: number } | undefined;
    for (const request of recordedFrameRequests({ rows }, start, end)) {
        if (request.replayRole !== 'origin') continue;
        const index = request.rowIndex - rows[0].index;
        const row = rows[index];
        if (!row.vision) { previous = undefined; continue; }
        const capturedAt = row.timeSeconds * 1000;
        const timing = { capturedAt, measuredAt: capturedAt, normalizedPosition: row.normalizedPosition ?? null, segment: row.segment };
        const first = index - DRIVING_HISTORY_FRAMES;
        const hasHistory = first >= 0 && rows.slice(first, index).every(prior => prior.vision && prior.segment === row.segment);
        origins.push({ replayRole: 'origin', sampleSeconds: request.sampleSeconds, videoSeconds: row.timeSeconds, observation: timing,
            clipStartSeconds: start, clipEndSeconds: end, historyStart: hasHistory ? first : null,
            consecutive: previous?.segment === row.segment && isConsecutiveRecordedTiming(previous, timing, config) });
        previous = timing;
    }
    return recordedSampleWindows(origins, config).reduce((best, window) => Math.max(best, window.targets.length), 0);
}

type Entry = {
    clip: RecordedSplitClip;
    index: number;
    categories: string[];
    steps: number;
    start: number;
    end: number;
};

function sourceGroups(clips: readonly Entry[]): Entry[][] {
    const parents = clips.map((_, index) => index);
    const root = (index: number) => {
        while (parents[index] !== index) {
            parents[index] = parents[parents[index]];
            index = parents[index];
        }
        return index;
    };
    const videos = new Map<string, number>();
    const telemetry = new Map<string, number>();
    const link = (sources: Map<string, number>, source: string, index: number) => {
        const earlier = sources.get(source);
        if (earlier === undefined) sources.set(source, index);
        else parents[root(index)] = root(earlier);
    };
    clips.forEach(({ clip }, index) => {
        link(videos, clip.sourceId, index);
        link(telemetry, clip.telemetrySourceId, index);
    });
    const groups = new Map<number, Entry[]>();
    clips.forEach((clip, index) => {
        const key = root(index);
        const group = groups.get(key);
        if (group) group.push(clip);
        else groups.set(key, [clip]);
    });
    return Array.from(groups.values());
}

// A shared source can have several independent ranges. Keep intersecting annotations
// together, including chains of overlaps and clips with no usable observations.
function timeBlocks(group: Entry[]) {
    const blocks: { entries: Entry[]; start: number; end: number }[] = [];
    for (const entry of group.slice().sort((a, b) => a.start - b.start)) {
        const last = blocks[blocks.length - 1];
        if (last && entry.start <= last.end) {
            last.entries.push(entry);
            last.end = Math.max(last.end, entry.end);
        } else blocks.push({ entries: [entry], start: entry.start, end: entry.end });
    }
    return blocks.filter(block => block.entries.some(entry => entry.steps));
}

type Block = ReturnType<typeof timeBlocks>[number];

// Adjacent maneuvers may share endpoint frames. Alternate partitions along
// the common timeline, allowing at most one cut through any archived clip.
function consecutiveCuts({ entries }: Block) {
    const cuts: number[] = [];
    let through = -Infinity;
    for (const entry of entries) {
        const cut = (entry.start + entry.end) / 2;
        if (!entry.steps || cut <= through) continue;
        cuts.push(cut);
        for (const other of entries) {
            if (other.start < cut) through = Math.max(through, other.end);
        }
    }
    return cuts;
}

function cutOptions({ entries, start, end }: Block, config: DrivingModelConfig) {
    const forecast = recordedForecastTimes(config);
    const cuts = new Set([start + (end - start) * HOLDOUT_FRACTION, end - (end - start) * HOLDOUT_FRACTION]);
    for (const entry of entries) {
        if (!entry.steps) continue;
        const { rows } = entry.clip;
        // Place the boundary between paired rows. Try leaving history plus the
        // entire horizon on either side, then fall back to a shorter plan.
        const firstVision = rows.findIndex(row => row.vision);
        let lastVision = rows.length - 1;
        while (!rows[lastVision].vision) lastVision--;
        const lastTime = rows[lastVision].timeSeconds;
        cuts.add((rows[firstVision].timeSeconds + lastTime) / 2);
        const horizon = forecast[forecast.length - 1];
        for (const lead of [forecast[0], horizon, horizon + RECORDED_SAMPLE_STRIDE_SECONDS]) {
            const afterHistory = rows[firstVision + DRIVING_HISTORY_FRAMES].timeSeconds;
            const target = rows.findIndex(row => row.timeSeconds >= afterHistory + lead - 1e-7);
            if (target >= 0 && target + 1 < rows.length) cuts.add((rows[target].timeSeconds + rows[target + 1].timeSeconds) / 2);
            const origin = rows.findIndex(row => row.timeSeconds > lastTime - lead + 1e-7) - 1;
            const first = origin - DRIVING_HISTORY_FRAMES;
            if (first > 0) cuts.add((rows[first - 1].timeSeconds + rows[first].timeSeconds) / 2);
        }
    }
    return Array.from(cuts);
}

/** Prefer independent recordings, then fill gaps with disjoint ranges or a common time cut. */
export function splitRecordedClips(clips: readonly RecordedSplitClip[], random: () => number, config: DrivingModelConfig): ClipSplit[] {
    const horizon = config.actions.planTimesSeconds.length;
    const splits = clips.map((): ClipSplit => ({ prefix: 'train' }));
    const entries = clips.map((clip, index): Entry => ({
        clip, index, categories: recordedSamplingCategories(clip.clipLabels, clip.label), steps: measuredSteps(clip, config),
        start: clip.rows[0]?.timeSeconds ?? clip.startSeconds,
        end: clip.rows[clip.rows.length - 1]?.timeSeconds ?? clip.endSeconds,
    }));
    const sources = sourceGroups(entries).map(group => {
        const blocks = timeBlocks(group);
        const duration = blocks.reduce((sum, block) => sum + block.end - block.start, 0);
        return { group, blocks, duration, tie: random() };
    }).filter(source => source.blocks.length);
    const target = sources.reduce((sum, source) => sum + source.duration, 0) * HOLDOUT_FRACTION;
    const training = new Map<string, number>();
    const evaluated = new Map<string, number>();
    const categories = new Set<string>();
    const keys = ({ categories, clip }: Entry) => clip.outcome ? [...categories, clip.outcome] : categories;
    for (const entry of entries) {
        if (!entry.steps) continue;
        for (const category of entry.categories) categories.add(category);
        for (const key of keys(entry)) training.set(key, (training.get(key) ?? 0) + 1);
    }

    // Successful and legacy demonstrations contribute to imitation error. Failed
    // examples have a separate comparison in the evaluation summary.
    const quality = (entry: Entry, steps: number) => steps + Number(steps === horizon && entry.clip.outcome !== 'failed');
    function candidate(group: Entry[], prefix: RecordedEpochPartition, cuts: number[] = []) {
        const lost = new Map<string, number>();
        const coverage = new Map<string, number>();
        const assignments = new Map<number, ClipSplit>();
        let retainedSteps = 0;
        for (const entry of group) {
            const split: ClipSplit = { prefix };
            for (const cut of cuts) {
                if (cut > entry.end) break;
                if (cut > entry.start) { split.cut = cut; break; }
                split.prefix = split.prefix === 'train' ? 'validation' : 'train';
            }
            assignments.set(entry.index, split);
            if (!entry.steps) continue;
            let validation = entry.steps, train = 0;
            if (split.cut !== undefined) {
                const before = measuredSteps(entry.clip, config, -Infinity, split.cut);
                const after = measuredSteps(entry.clip, config, split.cut);
                [validation, train] = split.prefix === 'validation' ? [before, after] : [after, before];
            } else if (split.prefix === 'train') {
                retainedSteps += entry.steps;
                continue;
            }
            retainedSteps += train;
            if (validation) {
                for (const key of keys(entry)) coverage.set(key, Math.max(coverage.get(key) ?? 0, quality(entry, validation)));
            }
            if (!train) {
                for (const key of keys(entry)) {
                    const count = (lost.get(key) ?? 0) + 1;
                    if (count >= training.get(key)!) return;
                    lost.set(key, count);
                }
            }
        }
        if (!coverage.size || (cuts.length && !retainedSteps)) return;
        return { assignments, lost, coverage, retainedSteps };
    }

    type Choice = NonNullable<ReturnType<typeof candidate>>;
    function assign({ assignments, lost, coverage }: Choice) {
        assignments.forEach((split, index) => { splits[index] = split; });
        lost.forEach((count, key) => training.set(key, training.get(key)! - count));
        coverage.forEach((score, category) => evaluated.set(category, Math.max(evaluated.get(category) ?? 0, score)));
    }

    // Aim for 20% of non-overlapping time. Prefer sources adding new labels and
    // complete plans, retaining at least two independent sources for training.
    const remaining = sources.slice();
    let needed = target;
    while (remaining.length > 2 && needed > 0) {
        const budget = needed;
        const choices = remaining.flatMap(source => {
            const choice = candidate(source.group, 'validation');
            if (!choice) return [];
            const distance = Math.abs(source.duration - budget);
            if (budget < target && distance >= budget) return [];
            const maneuvers = Array.from(choice.coverage).filter(([label]) => categories.has(label));
            const labels = maneuvers.filter(([label]) => !evaluated.has(label)).length;
            const full = maneuvers.filter(([label, score]) => score >= horizon && (evaluated.get(label) ?? 0) < horizon).length;
            const addsOutcome = (evaluated.has('success') && !evaluated.has('failed') && choice.coverage.has('failed'))
                || (evaluated.has('failed') && !evaluated.has('success') && choice.coverage.has('success'));
            return [{ source, choice, labels, full, addsOutcome, distance }];
        });
        if (!choices.length) break;
        const [best] = choices.sort((a, b) => Number(a.distance >= budget) - Number(b.distance >= budget)
            || b.labels - a.labels || Number(b.addsOutcome) - Number(a.addsOutcome) || b.full - a.full
            || a.distance - b.distance || a.source.tie - b.source.tie);
        assign(best.choice);
        needed -= best.source.duration;
        remaining.splice(remaining.indexOf(best.source), 1);
    }

    // Resolve the rarest labels first. A single recording may contain several
    // short, non-overlapping examples, or only one long example of a maneuver.
    const blocks = remaining.flatMap(source => source.blocks.map(block => ({ ...block, source, tie: random() })));
    const used = new Set<Block>();
    function cover(label: string) {
        const current = evaluated.get(label) ?? 0;
        if (current > horizon) return;
        let bestPossible = current;
        const relevant = blocks.filter(block => {
            if (used.has(block)) return false;
            let possible = 0;
            for (const entry of block.entries) {
                if (keys(entry).includes(label)) possible = Math.max(possible, quality(entry, entry.steps));
            }
            bestPossible = Math.max(bestPossible, possible);
            return possible > current;
        });
        type Option = { block: Block; choice: Choice; score: number; newLabels: number; duration: number; distance: number; tie: number };
        const options: Option[] = [];
        const consider = (block: typeof blocks[number], prefix: RecordedEpochPartition, cuts: number[] = []) => {
            const choice = candidate(block.entries, prefix, cuts);
            const score = choice?.coverage.get(label) ?? 0;
            // A longer partial comparison is useful if available as a separate
            // range. Do not cut into a training plan just to extend a partial one.
            if (!choice || score <= current || (cuts.length && current && score < horizon)) return;
            const newLabels = Array.from(choice.coverage.keys()).filter(key => categories.has(key) && !evaluated.has(key)).length;
            let duration = 0, start = block.start, validation = prefix === 'validation';
            for (const end of [...cuts, block.end]) {
                if (validation) duration += end - start;
                validation = !validation;
                start = end;
            }
            options.push({ block, choice, score, newLabels, duration, distance: Math.abs(duration - Math.max(0, needed)), tie: block.tie });
        };
        for (const block of relevant) {
            if (block.source.blocks.length > 1 || remaining.length > 2) {
                consider(block, 'validation');
            }
        }
        if ((!current || bestPossible >= horizon) && !options.some(option => option.score >= bestPossible)) {
            for (const block of relevant) {
                for (const cut of cutOptions(block, config)) {
                    consider(block, 'train', [cut]);
                    consider(block, 'validation', [cut]);
                }
                const chain = consecutiveCuts(block);
                if (chain.length > 1) {
                    consider(block, 'train', chain);
                    consider(block, 'validation', chain);
                }
            }
        }
        // With two sources, prefer keeping some of each in training. Two short
        // recordings of the same maneuver can still be split one per side.
        if (remaining.length === 2 && categories.has(label) && !options.some(option => option.score >= bestPossible)) {
            for (const block of relevant) consider(block, 'validation');
        }
        const best = options.sort((a, b) => b.newLabels - a.newLabels || b.score - a.score
            || b.choice.retainedSteps - a.choice.retainedSteps || a.distance - b.distance || a.tie - b.tie)[0];
        if (!best) return;
        assign(best.choice);
        used.add(best.block);
        needed -= best.duration;
    }
    Array.from(categories).sort((a, b) => training.get(a)! - training.get(b)!).forEach(cover);
    // Where the holdout contains annotated outcomes, keep both comparisons available.
    if (evaluated.has('success') !== evaluated.has('failed')) cover(evaluated.has('success') ? 'failed' : 'success');
    return splits;
}
