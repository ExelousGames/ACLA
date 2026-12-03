import { emptyRecordedSamplingWeights, UNLABELED_RECORDED_SAMPLING_CATEGORY,
    type RecordedSamplingCategory, type RecordedSamplingWeights } from './driving-model-config';
import type { DrivingPolicy, PlannedActionTarget, RecordedPlanTarget } from './driving-policy';
import type { DrivingPolicyInput } from './driving-memory';
import { RecordedInputArchive, type RecordedInputReads } from './driving-recorded-input-archive';

type ObservedAction = Omit<PlannedActionTarget, 'step'>;
type PendingPlan = { input: DrivingPolicyInput; appliedAt: number; nextStep: number;
    targets: PlannedActionTarget[]; category: RecordedSamplingCategory; clipId?: string };
type RetainedPlan = { category: RecordedSamplingCategory; clipId?: string;
    read: (reads: RecordedInputReads) => Promise<RecordedPlanTarget> };
const RECORDED_PLAN_READ_CHUNK = 8;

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

function* replayQueue(clips: RetainedPlan[][], random: () => number): Generator<RetainedPlan, never> {
    while (true) {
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
}

function samplingQuotas(weights: number[], batchSize: number, minimum: number): number[] {
    let totalWeight = weights.reduce((sum, weight) => sum + weight, 0);
    let slots = batchSize;
    const quotas = Array<number>(weights.length).fill(0);
    // Reserve integer minimums before rescaling the remaining weights.
    if (minimum) {
        const ascending = weights.map((weight, index) => ({ weight, index })).sort((a, b) => a.weight - b.weight);
        for (const { weight, index } of ascending) {
            if (weight / totalWeight * slots >= minimum || slots <= minimum) break;
            quotas[index] = minimum;
            totalWeight -= weight;
            slots -= minimum;
        }
    }
    return weights.map((weight, index) => quotas[index] || Math.max(minimum, weight / totalWeight * slots));
}

/** Align labels over each contiguous range and archive the plans for repeated passes. */
export class DrivingPlanTraining {
    private pending: PendingPlan[] = [];
    private retained: RetainedPlan[] = [];
    private clipOrigins = new Map<RecordedSamplingCategory, Map<string, Set<number>>>();
    private archive = new RecordedInputArchive();

    constructor(private weights: RecordedSamplingWeights = {
        ...emptyRecordedSamplingWeights(), [UNLABELED_RECORDED_SAMPLING_CATEGORY]: 100,
    }, private random = Math.random) {}

    get size() { return this.retained.length; }

    record(policy: DrivingPolicy, input: DrivingPolicyInput | undefined, target: ObservedAction,
        appliedAt: number, category: RecordedSamplingCategory = UNLABELED_RECORDED_SAMPLING_CATEGORY, clipId?: string) {
        for (const plan of this.pending) {
            while (plan.nextStep < policy.planTimes.length) {
                const due = plan.appliedAt + policy.planTimes[plan.nextStep] * 1000;
                const delay = appliedAt - due;
                // Frame and slot timestamps reach the same time through different arithmetic.
                const roundoff = 4 * Number.EPSILON * Math.max(Math.abs(appliedAt), Math.abs(due));
                if (delay < -roundoff) break;
                if (delay <= policy.configuration.learning.planTargetToleranceMs + roundoff) {
                    plan.targets.push({ step: plan.nextStep, ...target });
                }
                plan.nextStep++;
            }
        }
        if (input && this.weights[category] > 0) {
            const vision = input.vision.slice();
            // Consecutive recorded history already owns the vision features used for these passes.
            if (input.recordedHistory) vision.fill(null, 0, vision.length - 1);
            this.pending.push({ input: { ...input, features: input.features.slice(), vision },
                appliedAt, nextStep: 1, targets: [{ step: 0, ...target }], category, clipId });
        }
        this.completePlans(policy.planTimes.length);
    }

    completeRange() { this.completePlans(0); }

    private completePlans(slots: number) {
        while (this.pending.length) {
            const { input, targets, nextStep, appliedAt, category, clipId } = this.pending[0];
            if (nextStep < slots) break;
            this.pending.shift();
            if (clipId !== undefined) {
                let clips = this.clipOrigins.get(category);
                if (!clips) this.clipOrigins.set(category, clips = new Map());
                let origins = clips.get(clipId);
                if (!origins) clips.set(clipId, origins = new Set());
                if (origins.has(appliedAt)) continue;
                origins.add(appliedAt);
            }
            const readInput = this.archive.archive(input);
            this.retained.push({ category, clipId, read: async (reads) => ({ input: await readInput(reads), targets }) });
        }
    }

    /** Keep weighted replay queues and fractional allocation credit across epoch boundaries. */
    trainingSampler(batchSize: number) {
        this.completeRange();
        const pools = new Map<RecordedSamplingCategory, Map<string | undefined, RetainedPlan[]>>();
        for (const plan of this.retained) {
            let pool = pools.get(plan.category);
            if (!pool) pools.set(plan.category, pool = new Map());
            let clip = pool.get(plan.clipId);
            if (!clip) pool.set(plan.clipId, clip = []);
            clip.push(plan);
        }
        const minimum = pools.size <= batchSize ? 1 : 0;
        const quotas = samplingQuotas(Array.from(pools.keys(), category => this.weights[category]), batchSize, minimum);
        const groups = Array.from(pools.values(), (pool, index) => ({ queue: replayQueue(Array.from(pool.values()), this.random),
            quota: quotas[index] - minimum, credit: 0 }));
        const drawBatch = () => {
            const batch: RetainedPlan[] = [];
            for (const group of groups) {
                group.credit += group.quota;
                if (minimum) batch.push(group.queue.next().value);
            }
            while (batch.length < batchSize) {
                const group = groups.reduce((best, candidate) => candidate.credit > best.credit ? candidate : best);
                group.credit--;
                batch.push(group.queue.next().value);
            }
            return batch;
        };

        let staged: RetainedPlan[] | undefined;
        return {
            async *batches(count: number, active = () => true) {
                if (!groups.length) return;
                for (let index = 0; index < count && active(); index++) {
                    // Retry the same draws if cancellation interrupts archive reads.
                    staged ??= drawBatch();
                    const batch = await readBatch(staged, active);
                    if (!batch) return;
                    staged = undefined;
                    yield batch;
                }
            },
        };
    }

    /** Validation visits every archived example exactly once in collection order. */
    async *batches(batchSize: number, active = () => true) {
        this.completeRange();
        for (let offset = 0; batchSize > 0 && offset < this.retained.length && active(); offset += batchSize) {
            const batch = await readBatch(this.retained.slice(offset, offset + batchSize), active);
            if (!batch) return;
            yield batch;
        }
    }
}
