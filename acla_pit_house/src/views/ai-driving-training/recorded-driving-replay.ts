import { signedPedalValue } from './driving-control-changes';
import { drivingControllerAction, type DrivingObservationMetadata } from './driving-observation';
import { RECORDED_PLAN_TARGET_TOLERANCE_MS } from './driving-plan-training';
import type { DrivingPolicy } from './driving-policy';
import type { RecordedClipLabels } from './recorded-clip-labels';
import { recordedForecastTimes, recordedReplayIntervalMs,
    type DrivingModelConfig } from './driving-model-config';

export interface RecordedEpochProgress {
    epoch: number;
    totalEpochs: number;
    completedBatches: number;
    totalBatches: number;
    phase: 'training' | 'complete';
}

interface RecordedTraining {
    readonly trainingSamples: number;
    trainEpoch(active: () => boolean,
        onBatch: (completedBatches: number) => void | Promise<void>): Promise<void>;
}

interface RecordedEpochOptions {
    onProgress?: (progress: RecordedEpochProgress) => void | Promise<void>;
    /** Save each completed epoch before training proceeds. */
    onCheckpoint?: (progress: RecordedEpochProgress) => void | Promise<void>;
}

export function isConsecutiveRecordedObservation(previous: DrivingObservationMetadata, current: DrivingObservationMetadata,
    config: DrivingModelConfig): boolean {
    return current.session === previous.session && current.centerlineKey === previous.centerlineKey
        && isConsecutiveRecordedTiming(previous, current, config);
}

type RecordedTiming = Pick<DrivingObservationMetadata, 'capturedAt' | 'measuredAt' | 'normalizedPosition'>;
export function isConsecutiveRecordedTiming(previous: RecordedTiming, current: RecordedTiming, config: DrivingModelConfig): boolean {
    const captureLimit = recordedReplayIntervalMs(config.runtime.controlIntervalMs) + RECORDED_PLAN_TARGET_TOLERANCE_MS;
    return validRecordedTransition(previous, current, config, captureLimit);
}

function validRecordedTransition(previous: RecordedTiming, current: RecordedTiming, { runtime }: DrivingModelConfig,
    captureLimit = Infinity): boolean {
    const maxTransitionMs = runtime.maxTransitionSeconds * 1000;
    const maxCaptureGapMs = Math.min(maxTransitionMs, captureLimit);
    const elapsed = current.capturedAt - previous.capturedAt;
    const telemetryGap = current.measuredAt - previous.measuredAt;
    const roundoff = 4 * Number.EPSILON * Math.max(Math.abs(current.capturedAt), Math.abs(previous.capturedAt));
    const from = previous.normalizedPosition, to = current.normalizedPosition;
    const movement = from !== null && to !== null ? Math.abs(to - from) : undefined;
    return elapsed > 0 && elapsed <= maxCaptureGapMs + roundoff && telemetryGap > 0 && telemetryGap <= maxTransitionMs
        && current.measuredAt > previous.capturedAt
        && (movement === undefined || Math.min(movement, 1 - movement) <= runtime.maxPositionJump);
}

export interface RecordedPlanOrigin {
    replayRole: 'origin';
    observation: Pick<DrivingObservationMetadata, 'capturedAt'>;
    consecutive: boolean;
    clipLabel?: string;
    clipLabels?: RecordedClipLabels;
    recordingId?: string;
    clipId?: string;
    videoSeconds?: number;
    sampleSeconds?: number;
    clipStartSeconds?: number;
    clipEndSeconds?: number;
    /** Only real captures with three consecutive predecessors can start a plan. */
    historyStart: number | null;
}

type RecordedReplayFrame = { replayRole: 'history' } | RecordedPlanOrigin;

const RECORDED_SAMPLE_SECONDS = 5;
export const RECORDED_SAMPLE_STRIDE_SECONDS = 0.1;
const SAMPLE_TIME_TOLERANCE_SECONDS = 1e-7;

type TrainingTarget = { sampleSeconds?: number; observation: DrivingObservationMetadata };

/** An empty list means no ticks were skipped. Null breaks the plan at an unfillable gap. */
export function interpolateRecordedTrainingTargets(from: TrainingTarget, to: TrainingTarget, config: DrivingModelConfig): TrainingTarget[] | null {
    const start = from.sampleSeconds, end = to.sampleSeconds;
    if (start === undefined || end === undefined || end - start <= RECORDED_SAMPLE_STRIDE_SECONDS + SAMPLE_TIME_TOLERANCE_SECONDS) return [];
    const a = from.observation, b = to.observation;
    if (a.session !== b.session || a.centerlineKey !== b.centerlineKey || !validRecordedTransition(a, b, config)
        || a.gearAvailable === false || b.gearAvailable === false) return null;

    const targets: TrainingTarget[] = [];
    const ticks = Math.round((end - start) / RECORDED_SAMPLE_STRIDE_SECONDS);
    const fromPedal = signedPedalValue(a.controls), toPedal = signedPedalValue(b.controls);
    for (let tick = 1; tick < ticks; tick++) {
        const sampleSeconds = start + tick * RECORDED_SAMPLE_STRIDE_SECONDS;
        const at = sampleSeconds * 1000;
        if (at <= a.measuredAt || at >= b.measuredAt) return null;
        const t = (at - a.measuredAt) / (b.measuredAt - a.measuredAt);
        // Cubic smoothstep stays between the measured endpoints. Blend the signed
        // pedal so a throttle-to-brake transition passes through coasting.
        const weight = t * t * (3 - 2 * t);
        const blend = (left: number, right: number) => left + (right - left) * weight;
        const vector = (left: number[], right: number[]): [number, number, number] =>
            [blend(left[0], right[0]), blend(left[1], right[1]), blend(left[2], right[2])];
        let normalizedPosition = null;
        if (a.normalizedPosition !== null && b.normalizedPosition !== null) {
            // Preserve the rate of lap progress through the start/finish line.
            let delta = b.normalizedPosition - a.normalizedPosition;
            if (Math.abs(delta) > 0.5) delta -= Math.sign(delta);
            normalizedPosition = a.normalizedPosition + delta * t;
            if (normalizedPosition < 0) normalizedPosition++;
            if (normalizedPosition >= 1) normalizedPosition--;
        }
        targets.push({ sampleSeconds, observation: {
            session: a.session, context: a.context, centerlineKey: a.centerlineKey, aggression: a.aggression,
            featureEncoding: a.featureEncoding, features: [],
            capturedAt: at, measuredAt: at, normalizedPosition,
            // Keep the last measured gear until an actual change is observed.
            gear: a.gear, gearAvailable: a.gearAvailable,
            controls: drivingControllerAction({ pedal: blend(fromPedal, toPedal), steering: blend(a.controls.steering, b.controls.steering) }),
            speed: blend(a.speed, b.speed), localVelocity: vector(a.localVelocity, b.localVelocity),
            gForce: vector(a.gForce, b.gForce), yawRate: blend(a.yawRate, b.yawRate), rpm: blend(a.rpm, b.rpm),
            offTrack: a.offTrack === b.offTrack ? a.offTrack : null,
        } });
    }
    return targets;
}

type WindowOrigin = { index: number; frame: RecordedPlanOrigin };
type RecordedSampleWindow = {
    index: number;
    historyStart: number;
    startSeconds: number;
    endSeconds: number;
    targets: { step: number; index: number }[];
};

const replaySeconds = ({ videoSeconds, observation }: RecordedPlanOrigin) => videoSeconds ?? observation.capturedAt / 1000;
const scheduledSeconds = (frame: RecordedPlanOrigin) => frame.sampleSeconds ?? replaySeconds(frame);

/** Choose plan origins and align forecast steps to measured targets within a replay range. */
export function recordedSampleWindows(frames: readonly RecordedReplayFrame[], config: DrivingModelConfig): RecordedSampleWindow[] {
    const clips: WindowOrigin[][] = [];
    for (let index = 0; index < frames.length; index++) {
        const frame = frames[index];
        if (frame.replayRole === 'history') continue;
        const clip = clips[clips.length - 1];
        const prior = clip?.[clip.length - 1].frame;
        if (!prior || frame.recordingId !== prior.recordingId || frame.clipId !== prior.clipId
            || frame.clipStartSeconds !== prior.clipStartSeconds || frame.clipEndSeconds !== prior.clipEndSeconds
            || (!frame.consecutive && frame.clipId === undefined && frame.clipStartSeconds === undefined)) {
            clips.push([{ index, frame }]);
        } else {
            clip.push({ index, frame });
        }
    }

    const forecastTimes = recordedForecastTimes(config);
    const sampleSeconds = Math.max(RECORDED_SAMPLE_SECONDS,
        config.actions.planTimesSeconds[config.actions.planTimesSeconds.length - 1]);
    const windows: RecordedSampleWindow[] = [];
    for (const clip of clips) {
        const first = clip[0].frame;
        const last = clip[clip.length - 1].frame;
        const clipStart = first.clipStartSeconds ?? scheduledSeconds(first);
        const clipEnd = last.clipEndSeconds ?? scheduledSeconds(last);
        // Footage starting with the recording may not have the model's preceding frames.
        const firstWithHistory = clip.find(({ frame }) => frame.historyStart !== null)?.frame;
        if (!firstWithHistory) continue;
        const startsAtClipBoundary = Math.abs(scheduledSeconds(first) - clipStart) <= SAMPLE_TIME_TOLERANCE_SECONDS;
        const rebase = startsAtClipBoundary ? first.historyStart === null : clipEnd - clipStart < sampleSeconds;
        const anchor = rebase ? scheduledSeconds(firstWithHistory) : clipStart;
        const shortClip = clipEnd - anchor < sampleSeconds - SAMPLE_TIME_TOLERANCE_SECONDS;
        const rangeEnds = new Array<number>(clip.length);
        let rangeEnd = clipEnd;
        for (let position = clip.length - 1; position >= 0; position--) {
            if (position + 1 < clip.length && !clip[position + 1].frame.consecutive) {
                rangeEnd = Math.min(clipEnd, scheduledSeconds(clip[position].frame));
            }
            rangeEnds[position] = rangeEnd;
        }

        const clipWindows: RecordedSampleWindow[] = [];
        const addWindow = (position: number, startSeconds: number) => {
            const { index, frame } = clip[position];
            if (frame.historyStart === null) return false;
            // Forecast slots begin after the current input by the recorded control lead.
            const targets = recordedWindowTargets(clip, position, forecastTimes, clipEnd);
            if (!targets.length) return false;
            const endSeconds = Math.min(rangeEnds[position], startSeconds + sampleSeconds);
            clipWindows.push({ index, historyStart: frame.historyStart, startSeconds, endSeconds, targets });
            return true;
        };
        for (let position = 0; position < clip.length; position++) {
            const { frame } = clip[position];
            if (frame.historyStart === null) continue;
            const seconds = scheduledSeconds(frame);
            const tick = Math.round((seconds - anchor) / RECORDED_SAMPLE_STRIDE_SECONDS);
            const startSeconds = anchor + tick * RECORDED_SAMPLE_STRIDE_SECONDS;
            if (tick < 0 || Math.abs(seconds - startSeconds) > SAMPLE_TIME_TOLERANCE_SECONDS
                || (shortClip ? tick !== 0 : startSeconds + sampleSeconds > clipEnd + SAMPLE_TIME_TOLERANCE_SECONDS)) continue;
            addWindow(position, startSeconds);
        }
        if (!clipWindows.length) {
            // A missing clip-start capture can leave no usable origin on the grid.
            clip.some(({ frame }, position) => addWindow(position, scheduledSeconds(frame)));
        }
        const fullWindows = clipWindows.filter(({ startSeconds, endSeconds }) =>
            endSeconds - startSeconds >= sampleSeconds - SAMPLE_TIME_TOLERANCE_SECONDS);
        if (fullWindows.length) {
            for (const window of fullWindows) windows.push(window);
        } else if (clipWindows.length) {
            windows.push(clipWindows.reduce((longest, window) => window.targets.length > longest.targets.length ? window : longest));
        }
    }
    return windows;
}

function recordedWindowTargets(clip: readonly WindowOrigin[], origin: number, forecastTimes: readonly number[], clipEnd: number) {
    const from = clip[origin].frame;
    const targets: RecordedSampleWindow['targets'] = [];
    let step = 0;
    for (let position = origin + 1; position < clip.length && step < forecastTimes.length; position++) {
        const { frame, index } = clip[position];
        if (!frame.consecutive || replaySeconds(frame) > clipEnd + SAMPLE_TIME_TOLERANCE_SECONDS) break;
        let capturedAt = from.observation.capturedAt;
        let targetAt = frame.observation.capturedAt;
        if (from.sampleSeconds !== undefined && frame.sampleSeconds !== undefined) {
            capturedAt = from.sampleSeconds * 1000;
            targetAt = frame.sampleSeconds * 1000;
        }
        const elapsed = targetAt - capturedAt;
        for (; step < forecastTimes.length; step++) {
            const due = forecastTimes[step] * 1000;
            const delay = elapsed - due;
            const roundoff = 4 * Number.EPSILON * Math.max(Math.abs(targetAt), Math.abs(capturedAt + due));
            if (delay < -roundoff) break;
            if (delay <= RECORDED_PLAN_TARGET_TOLERANCE_MS + roundoff) {
                targets.push({ step, index });
                step++;
                break;
            }
        }
    }
    return targets;
}

export async function trainRecordedEpochs(policy: Pick<DrivingPolicy, 'configuration' | 'steps'>, trainer: RecordedTraining,
    active = () => true, { onProgress, onCheckpoint }: RecordedEpochOptions = {}) {
    if (!active()) return;
    const { trainingSamples } = trainer;
    if (!trainingSamples) throw new Error('Recorded training needs consecutive aligned controls. Select more recorded driving footage.');
    const { recordedEpochCount: totalEpochs, recordedBatchSize } = policy.configuration;
    const totalBatches = Math.ceil(trainingSamples / recordedBatchSize);
    const trainingSteps = totalEpochs * trainingSamples;
    if (trainingSteps > Number.MAX_SAFE_INTEGER - policy.steps) {
        throw new Error('The recorded training run exceeds the model’s maximum learning step count. Reduce the epoch count or select less footage.');
    }
    for (let epoch = 1; epoch <= totalEpochs && active(); epoch++) {
        let completedBatches = 0;
        const status = { epoch, totalEpochs, totalBatches };
        await onProgress?.({ ...status, completedBatches, phase: 'training' });
        if (!active()) return;
        await trainer.trainEpoch(active, async (completed) => {
            if (!active()) return;
            completedBatches = completed;
            await onProgress?.({ ...status, completedBatches, phase: 'training' });
        });
        if (!active()) return;
        if (completedBatches !== totalBatches) throw new Error('Could not finish the recorded training epoch.');
        const checkpoint = { ...status, completedBatches, phase: 'complete' } as const;
        await onCheckpoint?.(checkpoint);
        if (active()) await onProgress?.(checkpoint);
    }
    return active();
}
