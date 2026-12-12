import { DrivingBlockedMotionMonitor } from './driving-blocked-motion';
import { DrivingControlChanges } from './driving-control-changes';
import { drivingTargetGear, type DrivingModelConfig } from './driving-model-config';
import { drivingReward, encodeDrivingAction, type DrivingAction, type DrivingObservationMetadata } from './driving-observation';
import type { PreparedRecordedInput, PreparedRecordedSac, PreparedRecordedSamples } from './driving-prepared-samples';

type ScoredTransition = {
    input: PreparedRecordedInput;
    targetFrame: number;
    action: DrivingAction;
    reward: number;
    elapsedSeconds: number;
};

function scoreTransitions({ frames, partitions }: PreparedRecordedSamples, config: DrivingModelConfig,
    inputs: ReadonlyMap<number, PreparedRecordedInput>, consecutive: ReadonlySet<number>) {
    const byInput = new Map<number, ScoredTransition>();
    const byTarget = new Map<number, ScoredTransition>();
    const blockedMotion = new DrivingBlockedMotionMonitor();
    let controlChanges = new DrivingControlChanges();
    let previous: { frame: number; observation: DrivingObservationMetadata } | undefined;

    frames.forEach(({ observation, historyOnly }, frame) => {
        if (historyOnly) return;
        if (partitions[frame] !== 'train' || !observation) {
            previous = undefined;
            return;
        }
        if (!previous || !consecutive.has(frame)) {
            previous = undefined;
            blockedMotion.reset();
            controlChanges = new DrivingControlChanges();
        }
        const prior = previous;
        previous = { frame, observation };
        blockedMotion.observe(observation);
        if (!prior) return;

        const origin = prior.observation;
        const elapsedMs = observation.measuredAt - origin.measuredAt;
        const changes = controlChanges.record(origin.controls, observation.controls, elapsedMs);
        const direction = observation.gearAvailable === false ? undefined : drivingTargetGear(observation.gear);
        const input = inputs.get(prior.frame);
        if (!input || direction === undefined) return;

        // The next measurement supplies the human action taken after the preceding input.
        const action = encodeDrivingAction(observation.controls, direction);
        const reward = drivingReward(origin, observation, config, undefined, changes,
            blockedMotion.penaltyBetween(origin.measuredAt, observation.measuredAt)).total;
        const transition = { input, action, reward, elapsedSeconds: elapsedMs / 1000, targetFrame: frame };
        byInput.set(prior.frame, transition);
        byTarget.set(frame, transition);
    });
    return { byInput, byTarget };
}

/** Score the chosen windows and attach their measured outputs before writing the archive. */
export function prepareRecordedSac(samples: PreparedRecordedSamples, config: DrivingModelConfig,
    inputs: ReadonlyMap<number, PreparedRecordedInput>, consecutive: ReadonlySet<number>) {
    const { byInput, byTarget } = scoreTransitions(samples, config, inputs, consecutive);
    const { discount, discountIntervalSeconds } = config.learning;
    for (const sample of samples.samples) {
        if (sample.partition !== 'train') continue;
        const origin = byInput.get(sample.input.frame);
        if (!origin) continue;
        const plan: PreparedRecordedSac['plan'] = [];
        for (const { step, frame } of sample.targets) {
            const transition = byTarget.get(frame);
            const observation = samples.frames[frame].observation;
            if (!transition || !observation) continue;
            plan.push({ step, input: transition.input, action: transition.action, speedKmh: observation.speed,
                localVelocity: observation.localVelocity });
        }
        if (!plan.length) continue;

        const finalInput = plan[plan.length - 1].input.frame;
        let elapsedSeconds = 0;
        let reward = 0;
        let weight = 1;
        let current: ScoredTransition | undefined = origin;
        let next: ScoredTransition | undefined;
        // A missing action ends the critic return. Actor targets after the gap can still be labeled.
        while (current) {
            reward += weight * current.reward;
            elapsedSeconds += current.elapsedSeconds;
            next = byInput.get(current.targetFrame);
            if (current.input.frame >= finalInput || !next) break;
            weight *= Math.pow(discount, current.elapsedSeconds / discountIntervalSeconds);
            current = next;
        }
        sample.sac = { action: origin.action, reward, elapsedSeconds, plan,
            ...(next && { next: { input: next.input, action: next.action } }) };
    }
}
