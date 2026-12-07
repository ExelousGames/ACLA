import { DrivingMemory } from './driving-memory';
import { DrivingObservation, type DrivingObservationMetadata, encodeDrivingAction } from './driving-observation';
import { DrivingPlanTraining, RECORDED_PLAN_TARGET_TOLERANCE_MS } from './driving-plan-training';
import { RecordedDrivingEvaluation, type RecordedPlanDiagnostics, type RecordedValidationMetrics } from './driving-recorded-evaluation';
import type { RecordedEpochPartition } from './driving-recorded-epochs';
import type { DrivingPolicy } from './driving-policy';
import { drivingTargetGear, recordedReplayIntervalMs, type DrivingModelConfig, type RecordedSamplingWeights } from './driving-model-config';
import { recordedSamplingCategory } from './recorded-driving-balance';
import type { RecordedObservationResult } from './recorded-driving-session';

export interface RecordedReplayProgress {
    samples: number;
    skipped: number;
    lastError?: string;
}

export interface RecordedEpochProgress {
    epoch: number;
    totalEpochs: number;
    completedBatches: number;
    totalBatches: number;
    phase: 'training' | 'validation' | 'complete';
    evaluation?: RecordedValidationMetrics;
    diagnostics?: RecordedPlanDiagnostics;
    best?: { epoch: number; evaluation: RecordedValidationMetrics; diagnostics?: RecordedPlanDiagnostics };
}

interface RecordedEpochCallbacks {
    onProgress?: (progress: RecordedEpochProgress) => void | Promise<void>;
    /** Called with the selected model still resident on the GPU. Await the checkpoint write before proceeding. */
    onBestCheckpoint?: (progress: RecordedEpochProgress) => void | Promise<void>;
}

export function isConsecutiveRecordedObservation(previous: DrivingObservationMetadata, current: DrivingObservationMetadata,
    { runtime }: DrivingModelConfig): boolean {
    const maxTransitionMs = runtime.maxTransitionSeconds * 1000;
    const maxCaptureGapMs = Math.min(maxTransitionMs, recordedReplayIntervalMs(runtime.controlIntervalMs) + RECORDED_PLAN_TARGET_TOLERANCE_MS);
    const elapsed = current.capturedAt - previous.capturedAt;
    const telemetryGap = current.measuredAt - previous.measuredAt;
    const roundoff = 4 * Number.EPSILON * Math.max(Math.abs(current.capturedAt), Math.abs(previous.capturedAt));
    const from = previous.normalizedPosition, to = current.normalizedPosition;
    const movement = from !== null && to !== null ? Math.abs(to - from) : undefined;
    return elapsed > 0 && elapsed <= maxCaptureGapMs + roundoff && telemetryGap > 0 && telemetryGap <= maxTransitionMs
        && current.measuredAt > previous.capturedAt && current.session === previous.session && current.reference === previous.reference
        && (movement === undefined || Math.min(movement, 1 - movement) <= runtime.maxPositionJump);
}

/** Fit demonstrations and score a fixed holdout after each epoch. */
export class RecordedDrivingReplay {
    readonly progress: RecordedReplayProgress = { samples: 0, skipped: 0 };
    private memory: DrivingMemory;
    private plans: DrivingPlanTraining;
    private validation = new DrivingPlanTraining();
    private partition: RecordedEpochPartition = 'train';
    private previous?: { observation: DrivingObservation; clipId?: string };

    constructor(private policy: DrivingPolicy, private samplingWeights?: RecordedSamplingWeights) {
        this.memory = new DrivingMemory(policy.configuration, true);
        this.plans = new DrivingPlanTraining(samplingWeights);
    }

    startRange(active = () => true) {
        if (!active()) return;
        this.plans.completeRange();
        this.validation.completeRange();
        this.memory.reset();
        this.previous = undefined;
    }

    async finish(active = () => true, { onProgress, onBestCheckpoint }: RecordedEpochCallbacks = {}) {
        if (!active()) return;
        this.startRange(active);
        if (!this.plans.size || !this.validation.size) {
            throw new Error('Recorded training needs separate consecutive samples for training and validation. Select more recorded driving footage.');
        }
        const { recordedEpochCount: totalEpochs, recordedBatchSize, actions } = this.policy.configuration;
        const totalBatches = Math.ceil(this.plans.size / recordedBatchSize);
        const trainingSteps = totalEpochs * this.plans.size;
        if (trainingSteps > Number.MAX_SAFE_INTEGER - this.policy.steps) {
            throw new Error('The recorded training run exceeds the model’s maximum learning step count. Reduce the epoch count or select less footage.');
        }
        let best: RecordedEpochProgress['best'];
        const evaluate = async (epoch: number, completedBatches: number) => {
            const status = { epoch, totalEpochs, completedBatches, totalBatches, best, phase: 'validation' } as const;
            await onProgress?.(status);
            const validation = new RecordedDrivingEvaluation(this.policy, actions.planAgreementTolerance);
            for await (const { plans } of this.validation.batches(8, active)) {
                for (const { input, targets } of plans) {
                    if (!active()) return;
                    await validation.consume(input, targets, active);
                }
                if (active()) await onProgress?.({ ...status, evaluation: validation.metrics });
            }
            if (!active()) return;
            const evaluation = validation.metrics;
            if (evaluation.score === null || !Number.isFinite(evaluation.score)) {
                throw new Error('Recorded validation did not produce a valid score.');
            }
            return { evaluation, diagnostics: validation.diagnostics, score: evaluation.score };
        };
        // Use the same holdout for a resumed model; never replace it with a worse or tied epoch.
        if (this.policy.steps > 0) {
            const result = await evaluate(0, 0);
            if (!result || !active()) return;
            const { evaluation, diagnostics } = result;
            best = { epoch: 0, evaluation, diagnostics };
            await onProgress?.({ epoch: 0, totalEpochs, completedBatches: 0, totalBatches, phase: 'complete', evaluation, diagnostics, best });
        }
        for (let epoch = 1; epoch <= totalEpochs && active(); epoch++) {
            let completedBatches = 0;
            await onProgress?.({ epoch, totalEpochs, completedBatches, totalBatches, phase: 'training', best });
            for await (const { plans } of this.plans.trainingBatches(recordedBatchSize, active)) {
                let committed = false;
                await this.policy.trainBatchAsync(async () => { committed = await this.policy.learnRecordedBatchAsync(plans, active); });
                if (!active()) return;
                if (!committed) throw new Error('Could not finish a recorded training batch.');
                completedBatches++;
                await onProgress?.({ epoch, totalEpochs, completedBatches, totalBatches, phase: 'training', best });
            }
            if (!active()) return;
            if (completedBatches !== totalBatches) throw new Error('Could not finish the recorded training epoch.');
            const result = await evaluate(epoch, completedBatches);
            if (!result || !active()) return;
            const { evaluation, diagnostics, score } = result;
            const status = { epoch, totalEpochs, completedBatches, totalBatches, phase: 'complete', evaluation, diagnostics } as const;
            if (score < (best?.evaluation.score ?? Infinity)) {
                const improved = { epoch, evaluation, diagnostics };
                await onBestCheckpoint?.({ ...status, best: improved });
                best = improved;
            }
            await onProgress?.({ ...status, best });
        }
    }

    async consume(result: RecordedObservationResult, active = () => true, clipLabel?: string, clipId?: string,
        partition: RecordedEpochPartition = 'train'): Promise<void> {
        if (!active()) return;
        if (partition !== this.partition) {
            this.startRange(active);
            this.partition = partition;
        }
        const observation = result.observation;
        if (!observation || !this.policy.matches(observation)) {
            this.progress.skipped++;
            this.progress.lastError = result.error || 'Recorded inputs do not match this model.';
            this.startRange(active);
            return;
        }
        if (this.previous && (this.previous.clipId !== clipId
            || !isConsecutiveRecordedObservation(this.previous.observation, observation, this.policy.configuration))) {
            this.startRange(active);
        }
        const input = this.memory.encode(observation);
        const hasPrevious = this.previous !== undefined;
        this.previous = { observation, clipId };

        // Neutral can occur between engaged gears. Its controls still provide analog targets.
        const direction = observation.gearAvailable === false ? undefined : drivingTargetGear(observation.gear);
        const action = encodeDrivingAction(observation.controls, direction ?? 1);
        const target = { action, gearWeight: direction === undefined ? 0 : 1 };
        const plans = partition === 'train' ? this.plans : this.validation;
        const category = partition === 'train' && this.samplingWeights ? recordedSamplingCategory(clipLabel) : undefined;
        plans.record(this.policy, input, target, observation.capturedAt, category, clipId);
        if (hasPrevious) this.progress.samples++;
    }
}
