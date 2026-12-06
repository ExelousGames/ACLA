import { DrivingMemory, DrivingPolicyInput } from './driving-memory';
import { DrivingObservation, type DrivingObservationMetadata, encodeDrivingAction } from './driving-observation';
import { DrivingPlanTraining, RecordedPlanAlignment } from './driving-plan-training';
import { RecordedDrivingEvaluation, type RecordedValidationMetrics } from './driving-recorded-evaluation';
import type { RecordedEpochPartition } from './driving-recorded-epochs';
import { DrivingPolicy, type PlannedAction } from './driving-policy';
import { isDrivingGear, type DrivingModelConfig, type RecordedSamplingWeights } from './driving-model-config';
import { recordedSamplingCategory } from './recorded-driving-balance';
import type { RecordedObservationResult } from './recorded-driving-session';

export interface RecordedReplayProgress {
    samples: number;
    skipped: number;
    /** Mean absolute error of the signed pedal command (0–2). */
    pedalError: number;
    steeringError: number;
    lastError?: string;
}

export interface RecordedEpochProgress {
    epoch: number;
    totalEpochs: number;
    completedBatches: number;
    totalBatches: number;
    phase: 'training' | 'validation' | 'complete';
    evaluation?: RecordedValidationMetrics;
    best?: { epoch: number; evaluation: RecordedValidationMetrics };
}

interface RecordedEpochCallbacks {
    onProgress?: (progress: RecordedEpochProgress) => void | Promise<void>;
    /** Called with the selected model still resident on the GPU. Await the checkpoint write before proceeding. */
    onBestCheckpoint?: (progress: RecordedEpochProgress) => void | Promise<void>;
}

export function isConsecutiveRecordedObservation(previous: DrivingObservationMetadata, current: DrivingObservationMetadata,
    { learning, runtime }: DrivingModelConfig): boolean {
    const maxTransitionMs = runtime.maxTransitionSeconds * 1000;
    const maxCaptureGapMs = Math.min(maxTransitionMs, Math.max(100, runtime.controlIntervalMs) + learning.planTargetToleranceMs);
    const elapsed = current.capturedAt - previous.capturedAt;
    const telemetryGap = current.measuredAt - previous.measuredAt;
    const roundoff = 4 * Number.EPSILON * Math.max(Math.abs(current.capturedAt), Math.abs(previous.capturedAt));
    const from = previous.normalizedPosition, to = current.normalizedPosition;
    const movement = from !== null && to !== null ? Math.abs(to - from) : undefined;
    return elapsed > 0 && elapsed <= maxCaptureGapMs + roundoff && telemetryGap > 0 && telemetryGap <= maxTransitionMs
        && current.measuredAt > previous.capturedAt && current.session === previous.session && current.reference === previous.reference
        && (movement === undefined || Math.min(movement, 1 - movement) <= runtime.maxPositionJump);
}

/** Offline demonstration learning/evaluation. This path has no controller dependency. */
export class RecordedDrivingReplay {
    readonly progress: RecordedReplayProgress = { samples: 0, skipped: 0, pedalError: 0, steeringError: 0 };
    private memory: DrivingMemory;
    private plans: DrivingPlanTraining;
    private validation = new DrivingPlanTraining();
    private evaluation?: { alignment: RecordedPlanAlignment<PlannedAction[]>; scorer: RecordedDrivingEvaluation };
    private partition: RecordedEpochPartition = 'train';
    private previous?: { observation: DrivingObservation; input: DrivingPolicyInput; clipLabel?: string; clipId?: string };

    constructor(private policy: DrivingPolicy, private train: boolean, private samplingWeights?: RecordedSamplingWeights) {
        this.memory = new DrivingMemory(policy.configuration, true);
        this.plans = new DrivingPlanTraining(samplingWeights);
        if (!train) {
            this.evaluation = {
                alignment: new RecordedPlanAlignment(),
                scorer: new RecordedDrivingEvaluation(policy, policy.configuration.actions.planAgreementTolerance),
            };
        }
    }

    get diagnostics() { return this.evaluation?.scorer.diagnostics; }

    startRange(active = () => true) {
        if (!active()) return;
        this.plans.completeRange();
        this.validation.completeRange();
        if (this.evaluation) {
            const { alignment, scorer } = this.evaluation;
            for (const { origin, targets } of alignment.completeRange()) scorer.scorePlan(origin, targets);
        }
        this.memory.reset();
        this.previous = undefined;
    }

    async finish(active = () => true, { onProgress, onBestCheckpoint }: RecordedEpochCallbacks = {}) {
        if (!active()) return;
        this.startRange(active);
        if (!this.train) return;
        if (!this.plans.size || !this.validation.size) {
            throw new Error('Recorded training needs separate consecutive samples for training and validation. Select more recorded driving footage.');
        }
        const { recordedEpochCount: totalEpochs, recordedBatchSize, recordedBatchesPerEpoch: totalBatches } = this.policy.configuration;
        const trainingSteps = totalEpochs * totalBatches * recordedBatchSize;
        if (trainingSteps > Number.MAX_SAFE_INTEGER - this.policy.steps) {
            throw new Error('The recorded training settings exceed the model’s maximum learning step count. Reduce the epoch count, batches per epoch, or batch size.');
        }
        const training = this.plans.trainingSampler(recordedBatchSize);
        let best: RecordedEpochProgress['best'];
        const evaluate = async (epoch: number, completedBatches: number) => {
            const status = { epoch, totalEpochs, completedBatches, totalBatches, best, phase: 'validation' } as const;
            await onProgress?.(status);
            const validation = new RecordedDrivingEvaluation(this.policy);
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
            return { evaluation, score: evaluation.score };
        };
        // Use the same holdout for a resumed model; never replace it with a worse or tied epoch.
        if (this.policy.steps > 0) {
            const result = await evaluate(0, 0);
            if (!result || !active()) return;
            best = { epoch: 0, evaluation: result.evaluation };
            await onProgress?.({ epoch: 0, totalEpochs, completedBatches: 0, totalBatches, phase: 'complete', evaluation: result.evaluation, best });
        }
        for (let epoch = 1; epoch <= totalEpochs && active(); epoch++) {
            let completedBatches = 0;
            await onProgress?.({ epoch, totalEpochs, completedBatches, totalBatches, phase: 'training', best });
            for await (const { plans } of training.batches(totalBatches, active)) {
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
            const { evaluation, score } = result;
            const status = { epoch, totalEpochs, completedBatches, totalBatches, phase: 'complete', evaluation } as const;
            if (score < (best?.evaluation.score ?? Infinity)) {
                const improved = { epoch, evaluation };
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
        if (this.previous && ((this.evaluation && this.previous.clipId !== clipId)
            || !isConsecutiveRecordedObservation(this.previous.observation, observation, this.policy.configuration))) {
            this.startRange(active);
        }
        const input = this.memory.encode(observation);
        const pending = this.previous;
        this.previous = { observation, input, clipLabel, clipId };
        if (!pending) return;

        // Keep the earlier observation as the plan origin and supervise it with
        // the next sample's controls and measured gear, including neutral and reverse.
        const knownGear = observation.gearAvailable !== false && isDrivingGear(observation.gear);
        const action = encodeDrivingAction(observation.controls, knownGear ? observation.gear : 1);
        const target = { action, gearWeight: knownGear ? 1 : 0 };
        if (this.evaluation) {
            const plan = await this.policy.predictRecordedPlanAsync(pending.input);
            if (!active()) return;
            const { alignment, scorer } = this.evaluation;
            for (const { origin, targets } of alignment.record(this.policy, plan, target, observation.capturedAt)) {
                scorer.scorePlan(origin, targets);
            }
            const predicted = plan[0].action;
            const count = this.progress.samples + 1;
            this.progress.pedalError += (Math.abs(predicted.pedal - action.pedal) - this.progress.pedalError) / count;
            this.progress.steeringError += (Math.abs(predicted.steering - action.steering) - this.progress.steeringError) / count;
        } else {
            const plans = partition === 'train' ? this.plans : this.validation;
            const category = partition === 'train' && this.samplingWeights ? recordedSamplingCategory(pending.clipLabel) : undefined;
            plans.record(this.policy, pending.input, target, observation.capturedAt, category, pending.clipId);
        }
        if (active()) this.progress.samples++;
    }
}
