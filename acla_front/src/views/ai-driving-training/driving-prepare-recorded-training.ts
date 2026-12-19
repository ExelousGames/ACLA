import { DrivingBlockedMotionMonitor } from './driving-blocked-motion';
import { DrivingControlChanges } from './driving-control-changes';
import { type DrivingModelConfig, DRIVING_HISTORY_FRAMES } from './driving-model-config';
import { drivingReward, encodeDrivingAction } from './driving-observation';
import type { RecordedIqlTransition, RecordedManeuverStep } from './driving-policy';
import type { PreparedRecordedFrame, PreparedRecordedInput, PreparedRecordedSamples } from './driving-prepared-samples';
import { resolveRecordedDriveDirections } from './driving-recorded-directions';

export type RecordedTrainingMethod = 'direct-imitation' | 'qr-sac' | 'iql';

type PreparedDemonstration = {
    input: PreparedRecordedInput;
    plan: readonly RecordedManeuverStep[];
};
type PreparedRewardedManeuver = PreparedDemonstration & Pick<RecordedIqlTransition,
    'reward' | 'discount' | 'stepRewards' | 'stepDiscounts'> & {
    next?: PreparedRecordedInput;
};
export type PreparedRecordedManeuver = PreparedDemonstration | PreparedRewardedManeuver;

/** The critic uses the same native vision and telemetry history at the next state as the policy uses at the origin. */
function bootstrapInput(frames: PreparedRecordedSamples['frames'], partitions: PreparedRecordedSamples['partitions'],
    frame: number): PreparedRecordedInput | undefined {
    const end = frames[frame];
    if (frame < DRIVING_HISTORY_FRAMES || !end.vision || !end.observation) return;
    const history: number[] = [];
    let next: NonNullable<PreparedRecordedFrame['history']> = end.observation;
    for (let i = frame - 1; i >= frame - DRIVING_HISTORY_FRAMES; i--) {
        const prior = frames[i];
        const capture = prior.history ?? prior.observation;
        if (partitions[i] !== 'train' || frames[i + 1].startsRange || !prior.vision || !capture
            || prior.recordingId !== end.recordingId || prior.clipId !== end.clipId
            || capture.session !== end.observation.session || capture.reference !== end.observation.reference
            || capture.capturedAt >= next.capturedAt || capture.measuredAt > next.measuredAt
            || capture.context.game !== next.context.game || capture.context.car !== next.context.car || capture.context.map !== next.context.map
            || (end.telemetryIndex !== undefined && prior.telemetryIndex !== end.telemetryIndex - (frame - i))) return;
        history.unshift(i);
        next = capture;
    }
    return { frame, history };
}

/** Score only the consecutive transitions available to the training partition. */
function recordedRewards(frames: PreparedRecordedSamples['frames'], nextFrame: ReadonlyMap<number, number>, config: DrivingModelConfig) {
    const rewards = new Map<number, number>();
    const blocked = new DrivingBlockedMotionMonitor();
    let changes = new DrivingControlChanges();
    let previous: number | undefined;
    nextFrame.forEach((to, from) => {
        const prior = frames[from].observation!;
        const observation = frames[to].observation!;
        if (from !== previous) {
            blocked.reset();
            blocked.observe(prior);
            changes = new DrivingControlChanges();
        }
        const elapsed = observation.measuredAt - prior.measuredAt;
        blocked.observe(observation);
        const movement = changes.record(prior.controls, observation.controls, elapsed, config.reward.pedalReversalWindowMs);
        const penalty = blocked.penaltyBetween(prior.measuredAt, observation.measuredAt);
        rewards.set(to, drivingReward(prior, observation, config, undefined, movement, penalty).total);
        previous = to;
    });
    return rewards;
}

/** Reconstruct the measured plan and, for reward-based methods, its discounted return. */
export function prepareRecordedTraining(prepared: PreparedRecordedSamples, config: DrivingModelConfig,
    consecutive: ReadonlySet<number>, method: 'qr-sac' | 'iql'): PreparedRewardedManeuver[];
export function prepareRecordedTraining(prepared: PreparedRecordedSamples, config: DrivingModelConfig,
    consecutive: ReadonlySet<number>, method: RecordedTrainingMethod): PreparedRecordedManeuver[];
export function prepareRecordedTraining({ frames, partitions, samples }: PreparedRecordedSamples, config: DrivingModelConfig,
    consecutive: ReadonlySet<number>, method: RecordedTrainingMethod): PreparedRecordedManeuver[] {
    const directions = resolveRecordedDriveDirections(frames, consecutive, partitions);
    const nextFrame = new Map<number, number>();
    let previous: number | undefined;
    for (let frame = 0; frame < frames.length; frame++) {
        const { historyOnly, observation, startsRange } = frames[frame];
        if (startsRange || partitions[frame] !== 'train') previous = undefined;
        if (historyOnly) continue;
        if (partitions[frame] !== 'train' || !observation) {
            previous = undefined;
            continue;
        }
        const prior = previous === undefined ? undefined : frames[previous];
        if (previous !== undefined && prior?.observation && consecutive.has(frame)
            && prior.recordingId === frames[frame].recordingId && prior.clipId === frames[frame].clipId
            && prior.observation.session === observation.session && prior.observation.reference === observation.reference) {
            nextFrame.set(previous, frame);
        }
        previous = frame;
    }

    const rewards = method === 'direct-imitation' ? undefined : recordedRewards(frames, nextFrame, config);
    const maneuvers: PreparedRecordedManeuver[] = [];
    const stepCount = config.actions.planTimesSeconds.length;
    for (const { partition, input, targets } of samples) {
        if (partition !== 'train') continue;
        const origin = frames[input.frame];
        if (partitions[input.frame] !== 'train' || !origin.observation) continue;
        const plan: RecordedManeuverStep[] = [];
        let current = input.frame;
        for (const { step, frame } of targets) {
            const direction = directions.get(frame);
            if (step !== plan.length || step >= stepCount || frame <= current || direction === undefined) break;
            let reached = current;
            while (reached < frame) {
                const next = nextFrame.get(reached);
                if (next === undefined || next > frame) break;
                reached = next;
            }
            if (reached !== frame) break;
            const { controls, speed, localVelocity } = frames[frame].observation!;
            plan.push({ step, action: encodeDrivingAction(controls, direction), speedKmh: speed, localVelocity });
            current = frame;
        }
        if (!plan.length) continue;
        if (!rewards) {
            maneuvers.push({ input, plan });
            continue;
        }
        // Include all intermediate telemetry frames through the last measured plan step.
        const { discount, discountIntervalSeconds } = config.learning;
        let reward = 0;
        let factor = 1;
        const stepRewards: number[] = [];
        const stepDiscounts: number[] = [];
        let target = input.frame;
        for (const { step } of plan) {
            const start = frames[target].observation!.measuredAt;
            let subtotal = 0;
            let intervalFactor = 1;
            while (target < targets[step].frame) {
                target = nextFrame.get(target)!;
                subtotal += intervalFactor * rewards.get(target)!;
                const elapsed = frames[target].observation!.measuredAt - start;
                intervalFactor = discount ** (elapsed / (1000 * discountIntervalSeconds));
            }
            stepRewards.push(subtotal);
            stepDiscounts.push(intervalFactor);
            reward += factor * subtotal;
            factor *= intervalFactor;
        }
        const next = plan.length === stepCount && nextFrame.has(current) ? bootstrapInput(frames, partitions, current) : undefined;
        // The last measured interval earns its reward even when there is no following value to bootstrap.
        if (method === 'iql' && !next) stepDiscounts[plan.length - 1] = 0;
        maneuvers.push({ input, plan, reward, stepRewards, stepDiscounts, discount: next ? factor : 0, ...(next && { next }) });
    }
    return maneuvers;
}
