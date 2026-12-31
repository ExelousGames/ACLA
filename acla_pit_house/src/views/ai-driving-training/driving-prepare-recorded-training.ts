import { DrivingBlockedMotionMonitor } from './driving-blocked-motion';
import { DrivingControlChanges } from './driving-control-changes';
import type { DrivingModelConfig } from './driving-model-config';
import { drivingReward, encodeDrivingAction } from './driving-observation';
import { highGearReverseCost } from './driving-plan-costs';
import type { RecordedManeuverStep, RecordedRewardedTransition } from './driving-policy';
import type { PreparedRecordedInput, PreparedRecordedSamples } from './driving-prepared-samples';
import { resolveRecordedDriveDirections } from './driving-recorded-directions';
import { rankRecordedSamples, recordedSamplingCategories } from './recorded-driving-balance';

export type RecordedTrainingMethod = 'direct-imitation' | 'qr-sac' | 'iql';

type ScoredPlan = {
    categories: string[];
    clipId: string;
    score: number;
    input: PreparedRecordedInput;
    plan: readonly RecordedManeuverStep[];
};
type RewardedPlan = ScoredPlan & Pick<RecordedRewardedTransition,
    'reward' | 'discount' | 'stepRewards' | 'stepDiscounts'>;
type PreparedRewardedManeuver = RewardedPlan & { rank: number };
export type PreparedRecordedManeuver = (ScoredPlan | RewardedPlan) & { rank: number };

/** Rank recorded controls with all costs. Only measured outcomes go to the critics,
 * since the actor pays the control costs of its own proposal. */
function recordedRewards(frames: PreparedRecordedSamples['frames'], nextFrame: ReadonlyMap<number, number>, config: DrivingModelConfig) {
    const rewards = new Map<number, { outcome: number; total: number }>();
    let controls = new DrivingControlChanges();
    const blocked = new DrivingBlockedMotionMonitor();
    let previous: number | undefined;
    nextFrame.forEach((to, from) => {
        const prior = frames[from].observation!;
        const observation = frames[to].observation!;
        if (from !== previous) {
            controls = new DrivingControlChanges();
            blocked.reset();
            blocked.observe(prior);
        }
        blocked.observe(observation);
        const penalty = blocked.penaltyBetween(prior.measuredAt, observation.measuredAt);
        const elapsed = observation.measuredAt - prior.measuredAt;
        const changes = controls.record(prior.controls, observation.controls, elapsed);
        const reverse = observation.gear < 0 && prior.gearAvailable !== false ? highGearReverseCost(prior.gear, elapsed) : 0;
        const { outcome, total } = drivingReward(prior, observation, config, undefined, changes, penalty, reverse);
        rewards.set(to, { outcome, total });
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
            && prior.observation.session === observation.session && prior.observation.centerlineKey === observation.centerlineKey) {
            nextFrame.set(previous, frame);
        }
        previous = frame;
    }

    const rewards = recordedRewards(frames, nextFrame, config);
    const maneuvers: (ScoredPlan | RewardedPlan)[] = [];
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
        // Include all intermediate telemetry frames through the last measured plan step.
        const { discount, discountIntervalSeconds } = config.learning;
        const started = origin.observation.measuredAt;
        const duration = (frames[current].observation!.measuredAt - started) / 1000;
        let total = 0, weightedRate = 0;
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
                const before = frames[target].observation!.measuredAt;
                target = nextFrame.get(target)!;
                const after = frames[target].observation!.measuredAt;
                const interval = rewards.get(target)!;
                total += interval.total;
                // Average net points per second with linearly increasing time weights (0 to 2).
                // The midpoint integrates each interval exactly, so rising rewards and fading
                // penalties beat the opposite trend at equal totals, even with unequal frame times.
                const midpoint = ((before - started) + (after - started)) / 2000;
                weightedRate += interval.total * (2 * midpoint / duration) / duration;
                if (method === 'direct-imitation') continue;
                subtotal += intervalFactor * interval.outcome;
                intervalFactor = discount ** ((after - start) / (1000 * discountIntervalSeconds));
            }
            if (method === 'direct-imitation') continue;
            stepRewards.push(subtotal);
            stepDiscounts.push(intervalFactor);
            reward += factor * subtotal;
            factor *= intervalFactor;
        }
        // Add one second of trend-weighted rate and ignore floating point noise when tying scores.
        const score = Math.round((total + weightedRate) * 1e9) / 1e9;
        const sample = { input, plan, score, clipId: origin.clipId ?? origin.recordingId,
            categories: recordedSamplingCategories(origin.clipLabels, origin.clipLabel) };
        if (method === 'direct-imitation') {
            maneuvers.push(sample);
            continue;
        }
        // The last measured interval earns its reward and ends the return, even if the clip continues.
        stepDiscounts[plan.length - 1] = 0;
        maneuvers.push({ ...sample, reward, stepRewards, stepDiscounts, discount: 0 });
    }
    return rankRecordedSamples(maneuvers);
}
