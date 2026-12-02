import type { DrivingPolicyInput } from './driving-memory';
import type { DrivingPolicy, PlannedActionTarget } from './driving-policy';

export interface RecordedValidationMetrics {
    samples: number;
    actionTargets: number;
    pedalError: number;
    steeringError: number;
    gearAccuracy: number | null;
    /** Mean normalized error over available pedal, steering, and gear labels. Lower is better. */
    score: number | null;
}

/** Scores completed plans against aligned recorded actions without training or exploration. */
export class RecordedDrivingEvaluation {
    private samples = 0;
    private actionTargets = 0;
    private pedalError = 0;
    private steeringError = 0;
    private gearWeight = 0;
    private gearErrors = 0;

    constructor(private readonly policy: Pick<DrivingPolicy, 'predictRecordedPlanAsync'>) {}

    get metrics(): RecordedValidationMetrics {
        const { samples, actionTargets, pedalError, steeringError, gearWeight, gearErrors } = this;
        return {
            samples, actionTargets,
            pedalError: actionTargets ? pedalError / actionTargets : 0,
            steeringError: actionTargets ? steeringError / actionTargets : 0,
            gearAccuracy: gearWeight ? 1 - gearErrors / gearWeight : null,
            score: actionTargets ? ((pedalError + steeringError) / 2 + gearErrors) / (2 * actionTargets + gearWeight) : null,
        };
    }

    async consume(input: DrivingPolicyInput, targets: readonly PlannedActionTarget[], active = () => true): Promise<void> {
        if (!targets.length || !active()) return;
        const plan = await this.policy.predictRecordedPlanAsync(input);
        if (!active()) return;

        for (const { step, action, gearWeight = 1 } of targets) {
            const predicted = plan[step].action;
            this.pedalError += Math.abs(predicted.pedal - action.pedal);
            this.steeringError += Math.abs(predicted.steering - action.steering);
            this.gearWeight += gearWeight;
            if (predicted.gear !== action.gear) this.gearErrors += gearWeight;
        }
        this.actionTargets += targets.length;
        this.samples++;
    }
}
