import { emptyRecordedSamplingWeights, UNLABELED_RECORDED_SAMPLING_CATEGORY,
    type RecordedSamplingCategory, type RecordedSamplingWeights } from './driving-model-config';
import type { DrivingPolicy, PlannedActionTarget, RecordedPlanTarget } from './driving-policy';
import type { DrivingPolicyInput } from './driving-memory';
import { RecordedInputArchive, type RecordedInputReads } from './driving-recorded-input-archive';
import { interleaveRecordedSamples } from './recorded-driving-balance';

type ObservedAction = Omit<PlannedActionTarget, 'step'>;
type PendingPlan<Origin, Target = ObservedAction> = {
    origin: Origin; capturedAt: number; nextStep: number; targets: (Target & { step: number })[];
};
type ClipLabel = string | null;
type TrainingOrigin = { input: DrivingPolicyInput; category: RecordedSamplingCategory; clipId?: string; clipLabel?: ClipLabel };
type RetainedPlanTarget = RecordedPlanTarget & { clipLabels?: readonly ClipLabel[] };
type RetainedPlan = { category: RecordedSamplingCategory; clipId?: string; clipLabels?: ClipLabel[];
    read: (reads: RecordedInputReads) => Promise<RetainedPlanTarget> };
const RECORDED_PLAN_READ_CHUNK = 8;
export const RECORDED_PLAN_TARGET_TOLERANCE_MS = 100;

/** Match each forecast slot to the first future recorded action within its timestamp tolerance. */
export class RecordedPlanAlignment<Origin, Target extends object = ObservedAction> {
    private pending: PendingPlan<Origin, Target>[] = [];

    record({ recordedForecastTimes }: Pick<DrivingPolicy, 'recordedForecastTimes'>, origin: Origin | undefined,
        target: Target, capturedAt: number) {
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
        const completed: PendingPlan<Origin, Target>[] = [];
        while (this.pending.length && this.pending[0].nextStep >= slots) {
            const plan = this.pending.shift()!;
            if (plan.targets.length) completed.push(plan);
        }
        return completed;
    }
}

async function readBatch(batch: RetainedPlan[], active: () => boolean) {
    const reads: RecordedInputReads = new Map();
    const plans: RetainedPlanTarget[] = [];
    for (let offset = 0; offset < batch.length && active(); offset += RECORDED_PLAN_READ_CHUNK) {
        const chunk = batch.slice(offset, offset + RECORDED_PLAN_READ_CHUNK);
        plans.push(...await Promise.all(chunk.map(plan => plan.read(reads))));
    }
    return active() ? { plans, categories: batch.map(plan => plan.category) } : undefined;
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
    private clipOrigins = new Map<RecordedSamplingCategory, Map<string, Map<number, RetainedPlan>>>();
    private archive = new RecordedInputArchive();

    constructor(private weights: RecordedSamplingWeights = {
        ...emptyRecordedSamplingWeights(), [UNLABELED_RECORDED_SAMPLING_CATEGORY]: 100,
    }, private random = Math.random) {}

    get size() { return this.retained.length; }

    record(policy: Pick<DrivingPolicy, 'recordedForecastTimes'>, input: DrivingPolicyInput | undefined, target: ObservedAction,
        capturedAt: number, category: RecordedSamplingCategory = UNLABELED_RECORDED_SAMPLING_CATEGORY, clipId?: string,
        clipLabel?: ClipLabel) {
        let origin: TrainingOrigin | undefined;
        if (input && this.weights[category] > 0) {
            origin = { input: { ...input, features: input.features.slice() }, category, clipId, clipLabel };
        }
        this.retain(this.alignment.record(policy, origin, target, capturedAt));
    }

    completeRange() { this.retain(this.alignment.completeRange()); }

    private retain(completed: PendingPlan<TrainingOrigin>[]) {
        for (const { origin: { input, category, clipId, clipLabel }, targets, capturedAt } of completed) {
            const origins = clipId === undefined ? undefined : this.originsForClip(category, clipId);
            const duplicate = origins?.get(capturedAt);
            if (duplicate) {
                // The same clip can appear in several annotations with distinct labels.
                if (clipLabel !== undefined) {
                    const labels = duplicate.clipLabels ??= [];
                    if (!labels.includes(clipLabel)) labels.push(clipLabel);
                }
                continue;
            }
            const readInput = this.archive.archive(input);
            const retained: RetainedPlan = { category, clipId,
                async read(reads) {
                    const plan = { input: await readInput(reads), targets };
                    return this.clipLabels ? { ...plan, clipLabels: this.clipLabels.slice() } : plan;
                },
            };
            if (clipLabel !== undefined) retained.clipLabels = [clipLabel];
            this.retained.push(retained);
            origins?.set(capturedAt, retained);
        }
    }

    private originsForClip(category: RecordedSamplingCategory, clipId: string) {
        let clips = this.clipOrigins.get(category);
        if (!clips) this.clipOrigins.set(category, clips = new Map());
        let origins = clips.get(clipId);
        if (!origins) clips.set(clipId, origins = new Map());
        return origins;
    }

    /** Visit every eligible plan once, using category weights to interleave shuffled clips. */
    trainingBatches(batchSize: number, active = () => true) {
        this.completeRange();
        return readBatches(interleaveRecordedSamples(this.retained, this.weights, this.random), batchSize, active);
    }

    /** Validation visits every archived example exactly once in collection order. */
    batches(batchSize: number, active = () => true) {
        this.completeRange();
        return readBatches(this.retained, batchSize, active);
    }
}
