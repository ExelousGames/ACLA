import type { DrivingPolicyInput } from './driving-memory';
import { splitDrivingAction } from './driving-observation';
import type { DrivingPolicy, PlannedAction, PlannedActionTarget } from './driving-policy';

type ActionDiagnostics = {
    actionTargets: number;
    pedalError: number;
    pedalBias: number;
    steeringError: number;
    steeringBias: number;
    gearTargets: number;
    gearMatches: number;
    matchedActions: number;
};

export interface RecordedPlanDiagnostics {
    tolerance: number;
    totalPlans: number;
    completePlans: number;
    matchingPlans: number;
    totals: ActionDiagnostics;
    byStep: (ActionDiagnostics & { timeSeconds: number })[];
}

function emptyActionTotals(): ActionDiagnostics {
    return { actionTargets: 0, pedalError: 0, pedalBias: 0, steeringError: 0, steeringBias: 0,
        gearTargets: 0, gearMatches: 0, matchedActions: 0 };
}

function summarizeActions(totals: ActionDiagnostics): ActionDiagnostics {
    const samples = totals.actionTargets || 1;
    return { ...totals, pedalError: totals.pedalError / samples, pedalBias: totals.pedalBias / samples,
        steeringError: totals.steeringError / samples, steeringBias: totals.steeringBias / samples };
}

export interface RecordedValidationMetrics {
    samples: number;
    actionTargets: number;
    pedalError: number;
    steeringError: number;
    throttleError: number;
    brakeError: number;
    leftError: number;
    rightError: number;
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
    private throttleError = 0;
    private brakeError = 0;
    private leftError = 0;
    private rightError = 0;
    private gearWeight = 0;
    private gearErrors = 0;
    private totals = emptyActionTotals();
    private byStep: { timeSeconds: number; totals: ActionDiagnostics }[] = [];
    private completePlans = 0;
    private matchingPlans = 0;

    constructor(private readonly policy: Pick<DrivingPolicy, 'predictRecordedPlanAsync'>, private readonly tolerance?: number) {}

    get metrics(): RecordedValidationMetrics {
        const { samples, actionTargets, pedalError, steeringError, gearWeight, gearErrors } = this;
        const count = actionTargets || 1;
        return {
            samples, actionTargets,
            pedalError: pedalError / count,
            steeringError: steeringError / count,
            throttleError: this.throttleError / count,
            brakeError: this.brakeError / count,
            leftError: this.leftError / count,
            rightError: this.rightError / count,
            gearAccuracy: gearWeight ? 1 - gearErrors / gearWeight : null,
            score: actionTargets ? ((pedalError + steeringError) / 2 + gearErrors) / (2 * actionTargets + gearWeight) : null,
        };
    }

    get diagnostics(): RecordedPlanDiagnostics | undefined {
        if (this.tolerance === undefined) return undefined;
        return { tolerance: this.tolerance, totalPlans: this.samples, completePlans: this.completePlans,
            matchingPlans: this.matchingPlans, totals: summarizeActions(this.totals),
            byStep: this.byStep.map(({ timeSeconds, totals }) => ({ timeSeconds, ...summarizeActions(totals) })) };
    }

    async consume(input: DrivingPolicyInput, targets: readonly PlannedActionTarget[], active = () => true): Promise<void> {
        if (!targets.length || !active()) return;
        const plan = await this.policy.predictRecordedPlanAsync(input);
        if (active()) this.scorePlan(plan, targets);
    }

    scorePlan(plan: readonly PlannedAction[], targets: readonly PlannedActionTarget[]) {
        if (!targets.length) return;
        const { tolerance } = this;
        if (tolerance !== undefined && !this.byStep.length) {
            this.byStep = plan.map(({ timeSeconds }) => ({ timeSeconds, totals: emptyActionTotals() }));
        }
        const allSteps = tolerance !== undefined && targets.length === plan.length ? new Set<number>() : undefined;
        let planMatches = true;
        for (const { step, action, gearWeight = 1 } of targets) {
            const predicted = plan[step].action;
            const pedalBias = predicted.pedal - action.pedal, steeringBias = predicted.steering - action.steering;
            const pedalError = Math.abs(pedalBias), steeringError = Math.abs(steeringBias);
            const gearMatches = predicted.gear === action.gear;
            this.pedalError += pedalError;
            this.steeringError += steeringError;
            const predictedControls = splitDrivingAction(predicted);
            const recordedControls = splitDrivingAction(action);
            this.throttleError += Math.abs(predictedControls.throttle - recordedControls.throttle);
            this.brakeError += Math.abs(predictedControls.brake - recordedControls.brake);
            this.leftError += Math.abs(predictedControls.left - recordedControls.left);
            this.rightError += Math.abs(predictedControls.right - recordedControls.right);
            this.gearWeight += gearWeight;
            if (!gearMatches) this.gearErrors += gearWeight;
            if (tolerance !== undefined) {
                const knownGear = gearWeight > 0;
                const matched = knownGear && gearMatches && pedalError <= tolerance && steeringError <= tolerance;
                for (const totals of [this.totals, this.byStep[step].totals]) {
                    totals.actionTargets++;
                    totals.pedalError += pedalError;
                    totals.pedalBias += pedalBias;
                    totals.steeringError += steeringError;
                    totals.steeringBias += steeringBias;
                    totals.gearTargets += Number(knownGear);
                    totals.gearMatches += Number(knownGear && gearMatches);
                    totals.matchedActions += Number(matched);
                }
                if (knownGear) allSteps?.add(step);
                planMatches = planMatches && matched;
            }
        }
        if (allSteps?.size === plan.length) {
            this.completePlans++;
            if (planMatches) this.matchingPlans++;
        }
        this.actionTargets += targets.length;
        this.samples++;
    }
}
