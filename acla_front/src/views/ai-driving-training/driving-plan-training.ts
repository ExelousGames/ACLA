import { emptyRecordedSamplingWeights, UNLABELED_RECORDED_SAMPLING_CATEGORY,
    type RecordedSamplingCategory, type RecordedSamplingWeights } from './driving-model-config';
import type { DrivingPolicy, PlannedActionTarget, RecordedPlanTarget } from './driving-policy';
import type { DrivingPolicyInput } from './driving-memory';
import { RecordedInputArchive, type RecordedInputReads } from './driving-recorded-input-archive';

type ObservedAction = Omit<PlannedActionTarget, 'step'>;
type PendingPlan<Origin> = { origin: Origin; capturedAt: number; nextStep: number; targets: PlannedActionTarget[] };
type TrainingOrigin = { input: DrivingPolicyInput; category: RecordedSamplingCategory; clipId?: string };
type RetainedPlan = { category: RecordedSamplingCategory; clipId?: string;
    read: (reads: RecordedInputReads) => Promise<RecordedPlanTarget> };
const RECORDED_PLAN_READ_CHUNK = 8;
export const RECORDED_PLAN_TARGET_TOLERANCE_MS = 100;

/** Match each forecast slot to the first future recorded action within its timestamp tolerance. */
export class RecordedPlanAlignment<Origin> {
    private pending: PendingPlan<Origin>[] = [];

    record({ recordedForecastTimes }: Pick<DrivingPolicy, 'recordedForecastTimes'>, origin: Origin | undefined,
        target: ObservedAction, capturedAt: number) {
        for (const plan of this.pending) {
            if (capturedAt <= plan.capturedAt) continue;
            while (plan.nextStep < recordedForecastTimes.length) {
                const due = plan.capturedAt + recordedForecastTimes[plan.nextStep] * 1000;
                const delay = capturedAt - due;
                // Frame and slot timestamps reach the same time through different arithmetic.
                const roundoff = 4 * Number.EPSILON * Math.max(Math.abs(capturedAt), Math.abs(due));
                if (delay < -roundoff) break;
                if (delay <= RECORDED_PLAN_TARGET_TOLERANCE_MS + roundoff) {
                    plan.targets.push({ step: plan.nextStep, ...target });
                }
                plan.nextStep++;
            }
        }
        if (origin !== undefined) {
            this.pending.push({ origin, capturedAt, nextStep: 0, targets: [] });
        }
        return this.takeCompleted(recordedForecastTimes.length);
    }

    completeRange() { return this.takeCompleted(0); }

    private takeCompleted(slots: number) {
        const completed: PendingPlan<Origin>[] = [];
        while (this.pending.length && this.pending[0].nextStep >= slots) {
            const plan = this.pending.shift()!;
            if (plan.targets.length) completed.push(plan);
        }
        return completed;
    }
}

async function readBatch(batch: RetainedPlan[], active: () => boolean) {
    const reads: RecordedInputReads = new Map();
    const plans: RecordedPlanTarget[] = [];
    for (let offset = 0; offset < batch.length && active(); offset += RECORDED_PLAN_READ_CHUNK) {
        const chunk = batch.slice(offset, offset + RECORDED_PLAN_READ_CHUNK);
        plans.push(...await Promise.all(chunk.map(plan => plan.read(reads))));
    }
    return active() ? { plans, categories: batch.map(plan => plan.category) } : undefined;
}

function shuffle<T>(items: readonly T[], random: () => number): T[] {
    const result = items.slice();
    for (let i = result.length - 1; i > 0; i--) {
        const j = Math.floor(random() * (i + 1));
        [result[i], result[j]] = [result[j], result[i]];
    }
    return result;
}

function* shuffledClipPlans(clips: RetainedPlan[][], random: () => number) {
    const cycle = shuffle(clips, random).map(clip => shuffle(clip, random));
    while (cycle.length) {
        let remaining = 0;
        for (const clip of cycle) {
            yield clip.pop()!;
            if (clip.length) cycle[remaining++] = clip;
        }
        cycle.length = remaining;
    }
}

async function* readBatches(source: Iterable<RetainedPlan>, batchSize: number, active: () => boolean) {
    if (batchSize <= 0 || !active()) return;
    let pending: RetainedPlan[] = [];
    const iterator = source[Symbol.iterator]();
    for (let current = iterator.next(); !current.done && active(); current = iterator.next()) {
        pending.push(current.value);
        if (pending.length < batchSize) continue;
        const batch = await readBatch(pending, active);
        if (!batch) return;
        yield batch;
        pending = [];
    }
    if (pending.length && active()) {
        const batch = await readBatch(pending, active);
        if (batch) yield batch;
    }
}

/** Align labels over each contiguous range and archive the plans for repeated passes. */
export class DrivingPlanTraining {
    private alignment = new RecordedPlanAlignment<TrainingOrigin>();
    private retained: RetainedPlan[] = [];
    private clipOrigins = new Map<RecordedSamplingCategory, Map<string, Set<number>>>();
    private archive = new RecordedInputArchive();

    constructor(private weights: RecordedSamplingWeights = {
        ...emptyRecordedSamplingWeights(), [UNLABELED_RECORDED_SAMPLING_CATEGORY]: 100,
    }, private random = Math.random) {}

    get size() { return this.retained.length; }

    record(policy: Pick<DrivingPolicy, 'recordedForecastTimes'>, input: DrivingPolicyInput | undefined, target: ObservedAction,
        capturedAt: number, category: RecordedSamplingCategory = UNLABELED_RECORDED_SAMPLING_CATEGORY, clipId?: string) {
        let origin: TrainingOrigin | undefined;
        if (input && this.weights[category] > 0) {
            const vision = input.vision.slice();
            // Consecutive recorded history already owns the vision features used for these passes.
            if (input.recordedHistory) vision.fill(null, 0, vision.length - 1);
            origin = { input: { ...input, features: input.features.slice(), vision }, category, clipId };
        }
        this.retain(this.alignment.record(policy, origin, target, capturedAt));
    }

    completeRange() { this.retain(this.alignment.completeRange()); }

    private retain(completed: PendingPlan<TrainingOrigin>[]) {
        for (const { origin: { input, category, clipId }, targets, capturedAt } of completed) {
            if (clipId !== undefined) {
                let clips = this.clipOrigins.get(category);
                if (!clips) this.clipOrigins.set(category, clips = new Map());
                let origins = clips.get(clipId);
                if (!origins) clips.set(clipId, origins = new Set());
                if (origins.has(capturedAt)) continue;
                origins.add(capturedAt);
            }
            const readInput = this.archive.archive(input);
            this.retained.push({ category, clipId, read: async (reads) => ({ input: await readInput(reads), targets }) });
        }
    }

    /** Visit every eligible plan once, using category weights to interleave shuffled clips. */
    trainingBatches(batchSize: number, active = () => true) {
        this.completeRange();
        return readBatches(this.shuffledTrainingPlans(), batchSize, active);
    }

    private *shuffledTrainingPlans() {
        const pools = new Map<RecordedSamplingCategory, Map<string | undefined, RetainedPlan[]>>();
        for (const plan of this.retained) {
            let pool = pools.get(plan.category);
            if (!pool) pools.set(plan.category, pool = new Map());
            let clip = pool.get(plan.clipId);
            if (!clip) pool.set(plan.clipId, clip = []);
            clip.push(plan);
        }
        const groups = shuffle(Array.from(pools), this.random).map(([category, clips]) => {
            const queue = shuffledClipPlans(Array.from(clips.values()), this.random);
            return { queue, next: queue.next(), weight: this.weights[category], credit: 0 };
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

    /** Validation visits every archived example exactly once in collection order. */
    batches(batchSize: number, active = () => true) {
        this.completeRange();
        return readBatches(this.retained, batchSize, active);
    }
}
