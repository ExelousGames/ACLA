import { DrivingBlockedMotionMonitor } from './driving-blocked-motion';
import type { DrivingModelConfig } from './driving-model-config';
import { drivingReward, encodeDrivingAction } from './driving-observation';
import type { RecordedManeuverStep, RecordedRewardedTransition } from './driving-policy';
import type { PreparedRecordedInput, PreparedRecordedSamples } from './driving-prepared-samples';
import { resolveRecordedDriveDirections } from './driving-recorded-directions';

export type RecordedTrainingMethod = 'direct-imitation' | 'qr-sac' | 'iql';

type PreparedDemonstration = {
    input: PreparedRecordedInput;
    plan: readonly RecordedManeuverStep[];
};
type PreparedRewardedManeuver = PreparedDemonstration & Pick<RecordedRewardedTransition,
    'reward' | 'discount' | 'stepRewards' | 'stepDiscounts'>;
export type PreparedRecordedManeuver = PreparedDemonstration | PreparedRewardedManeuver;

/** Critic labels contain only measured consequences. The actor pays the
 * calculated costs of its own proposal, independently of the recorded controls. */
function recordedRewards(frames: PreparedRecordedSamples['frames'], nextFrame: ReadonlyMap<number, number>, config: DrivingModelConfig) {
    const rewards = new Map<number, number>();
    const blocked = new DrivingBlockedMotionMonitor();
    let previous: number | undefined;
    nextFrame.forEach((to, from) => {
        const prior = frames[from].observation!;
        const observation = frames[to].observation!;
        if (from !== previous) {
            blocked.reset();
            blocked.observe(prior);
        }
        blocked.observe(observation);
        const penalty = blocked.penaltyBetween(prior.measuredAt, observation.measuredAt);
        rewards.set(to, drivingReward(prior, observation, config, undefined, undefined, penalty).outcome);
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
            const prior = frames[current].observation!;
            const measuredGear = prior.gearAvailable === false ? 0 : prior.gear;
            plan.push({ step, action: encodeDrivingAction(controls, direction), speedKmh: speed, localVelocity, measuredGear });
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
        // The last measured interval earns its reward and ends the return, even if the clip continues.
        stepDiscounts[plan.length - 1] = 0;
        maneuvers.push({ input, plan, reward, stepRewards, stepDiscounts, discount: 0 });
    }
    return maneuvers;
}
