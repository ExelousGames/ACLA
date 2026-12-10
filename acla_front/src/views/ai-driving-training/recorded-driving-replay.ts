import { DrivingMemory, type DrivingHistoryCapture } from './driving-memory';
import { DrivingObservation, type DrivingObservationMetadata, encodeDrivingAction } from './driving-observation';
import { DrivingPlanTraining, RecordedPlanAlignment, RECORDED_PLAN_TARGET_TOLERANCE_MS } from './driving-plan-training';
import { RecordedDrivingEvaluation, type RecordedPlanDiagnostics, type RecordedValidationMetrics } from './driving-recorded-evaluation';
import type { RecordedEpochExample, RecordedEpochPartition } from './driving-recorded-epochs';
import type { DrivingPolicy } from './driving-policy';
import { DRIVING_HISTORY_FRAMES, drivingTargetGear, recordedForecastTimes, recordedReplayIntervalMs,
    type DrivingModelConfig, type RecordedSamplingWeights } from './driving-model-config';
import { recordedSamplingCategory } from './recorded-driving-balance';
import type { RecordedObservationResult } from './recorded-driving-session';
import type { RecordedImitationRole } from './RecordedFrameViewer';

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

interface RecordedImitationFrame {
    observation: Pick<DrivingObservationMetadata, 'capturedAt' | 'session' | 'reference'>;
    consecutive: boolean;
    clipLabel?: string;
    clipId?: string;
    imitationRole?: RecordedImitationRole;
    telemetryIndex?: number;
}

/** Identify the paired observations a split needs to keep together for each forecast origin. */
export function recordedImitationExamples(frames: readonly RecordedImitationFrame[], config: DrivingModelConfig) {
    const policy = { recordedForecastTimes: recordedForecastTimes(config) };
    const alignment = new RecordedPlanAlignment<{ index: number; first: number; trainable: boolean }, { index: number }>();
    const examples: (RecordedEpochExample & { origin: number })[] = [];
    const retain = (plans: ReturnType<typeof alignment.completeRange>) => {
        for (const { origin, targets } of plans) {
            examples.push({ origin: origin.index, first: origin.first, last: targets[0].index,
                preferredLast: targets[targets.length - 1].index, trainable: origin.trainable });
        }
    };
    frames.forEach(({ observation, consecutive, clipLabel, imitationRole }, index) => {
        if (imitationRole === 'history') return;
        if (!consecutive) retain(alignment.completeRange());
        const origin = imitationRole === 'origin' ? { index, first: firstRecordedHistoryFrame(frames, index),
            trainable: config.recordedSamplingWeights[recordedSamplingCategory(clipLabel)] > 0 } : undefined;
        retain(alignment.record(policy, origin, { index }, observation.capturedAt));
    });
    retain(alignment.completeRange());
    return examples;
}

function firstRecordedHistoryFrame(frames: readonly RecordedImitationFrame[], origin: number): number {
    let first = origin;
    while (first > 0 && origin - first < DRIVING_HISTORY_FRAMES) {
        const before = frames[first - 1], next = frames[first];
        if (before.telemetryIndex === undefined || before.telemetryIndex + 1 !== next.telemetryIndex
            || before.clipId !== next.clipId || before.observation.session !== next.observation.session
            || before.observation.reference !== next.observation.reference) break;
        first--;
    }
    return first;
}

/** Fit demonstrations and score a fixed holdout after each epoch. */
export class RecordedDrivingReplay {
    readonly progress: RecordedReplayProgress = { samples: 0, skipped: 0 };
    private memory: DrivingMemory;
    private plans: DrivingPlanTraining;
    private validation = new DrivingPlanTraining();
    private partition: RecordedEpochPartition = 'train';
    private previous?: { observation: DrivingObservation; clipId?: string };

    constructor(private policy: DrivingPolicy, private samplingWeights?: RecordedSamplingWeights, random?: () => number) {
        this.memory = new DrivingMemory(policy.configuration);
        this.plans = new DrivingPlanTraining(samplingWeights, random);
    }

    get trainingPairs() { return this.plans.size; }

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
        const { recordedEpochCount: totalEpochs, recordedBatchSize, actions, observation } = this.policy.configuration;
        const totalBatches = Math.ceil(this.plans.size / recordedBatchSize);
        const trainingSteps = totalEpochs * this.plans.size;
        if (trainingSteps > Number.MAX_SAFE_INTEGER - this.policy.steps) {
            throw new Error('The recorded training run exceeds the model’s maximum learning step count. Reduce the epoch count or select less footage.');
        }
        let best: RecordedEpochProgress['best'];
        const evaluate = async (epoch: number, completedBatches: number) => {
            const status = { epoch, totalEpochs, completedBatches, totalBatches, best, phase: 'validation' } as const;
            await onProgress?.(status);
            const validation = new RecordedDrivingEvaluation(this.policy, observation, actions.planAgreementTolerance);
            for await (const { plans } of this.validation.batches(8, active)) {
                for (const { input, targets, clipLabels } of plans) {
                    if (!active()) return;
                    await validation.consume(input, targets, active, clipLabels);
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
        partition: RecordedEpochPartition = 'train', imitationRole: RecordedImitationRole = 'origin',
        preceding?: readonly DrivingHistoryCapture[]): Promise<void> {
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
        const input = this.memory.encode(observation, preceding, { historyByFrame: preceding !== undefined });
        const hasPrevious = this.previous !== undefined;
        this.previous = { observation, clipId };
        if (imitationRole === 'history') return;

        // Neutral can occur between engaged gears. Its controls still provide analog targets.
        const direction = observation.gearAvailable === false ? undefined : drivingTargetGear(observation.gear);
        const action = encodeDrivingAction(observation.controls, direction ?? 1);
        const target = {
            action, gearWeight: direction === undefined ? 0 : 1,
            speedKmh: observation.speed, localVelocity: observation.localVelocity,
        };
        const plans = partition === 'train' ? this.plans : this.validation;
        const category = partition === 'train' && this.samplingWeights ? recordedSamplingCategory(clipLabel) : undefined;
        plans.record(this.policy, imitationRole === 'origin' ? input : undefined, target, observation.capturedAt, category,
            clipId, partition === 'validation' ? clipLabel?.trim() || null : undefined);
        if (hasPrevious) this.progress.samples++;
    }
}
