import type { DrivingPolicyInput } from './driving-memory';
import type { DrivingPolicy, PlannedAction, PlannedActionTarget } from './driving-policy';

type ActionDiagnosticCounts = {
    actionTargets: number;
    pedalError: number;
    pedalBias: number;
    steeringError: number;
    steeringBias: number;
    gearTargets: number;
    gearMatches: number;
    matchedActions: number;
    brakeTargets: number;
    throttleOnBrake: number;
    coastTargets: number;
    throttleOnCoast: number;
    fullThrottleTargets: number;
};

type ActionDiagnosticTotals = ActionDiagnosticCounts & { fullThrottlePredictionSum: number };
type RecordedActionDiagnostics = ActionDiagnosticCounts & { fullThrottlePredictionMean: number | null };

export interface RecordedPlanDiagnostics {
    tolerance: number;
    totalPlans: number;
    completePlans: number;
    matchingPlans: number;
    totals: RecordedActionDiagnostics;
    byStep: (RecordedActionDiagnostics & { timeSeconds: number })[];
}

function emptyActionTotals(): ActionDiagnosticTotals {
    return { actionTargets: 0, pedalError: 0, pedalBias: 0, steeringError: 0, steeringBias: 0,
        gearTargets: 0, gearMatches: 0, matchedActions: 0, brakeTargets: 0, throttleOnBrake: 0,
        coastTargets: 0, throttleOnCoast: 0, fullThrottleTargets: 0, fullThrottlePredictionSum: 0 };
}

function summarizeActions({ fullThrottlePredictionSum, ...totals }: ActionDiagnosticTotals): RecordedActionDiagnostics {
    const samples = totals.actionTargets || 1;
    return { ...totals, pedalError: totals.pedalError / samples, pedalBias: totals.pedalBias / samples,
        steeringError: totals.steeringError / samples, steeringBias: totals.steeringBias / samples,
        fullThrottlePredictionMean: totals.fullThrottleTargets ? fullThrottlePredictionSum / totals.fullThrottleTargets : null };
}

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
    private totals = emptyActionTotals();
    private byStep: { timeSeconds: number; totals: ActionDiagnosticTotals }[] = [];
    private completePlans = 0;
    private matchingPlans = 0;

    constructor(private readonly policy: Pick<DrivingPolicy, 'predictRecordedPlanAsync'>, private readonly tolerance?: number) {}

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
            this.gearWeight += gearWeight;
            if (!gearMatches) this.gearErrors += gearWeight;
            if (tolerance !== undefined) {
                const knownGear = gearWeight > 0;
                const matched = knownGear && gearMatches && pedalError <= tolerance && steeringError <= tolerance;
                const brake = action.pedal < -tolerance, coast = Math.abs(action.pedal) <= tolerance;
                const throttle = predicted.pedal > tolerance, fullThrottle = action.pedal >= 1 - tolerance;
                for (const totals of [this.totals, this.byStep[step].totals]) {
                    totals.actionTargets++;
                    totals.pedalError += pedalError;
                    totals.pedalBias += pedalBias;
                    totals.steeringError += steeringError;
                    totals.steeringBias += steeringBias;
                    totals.gearTargets += Number(knownGear);
                    totals.gearMatches += Number(knownGear && gearMatches);
                    totals.matchedActions += Number(matched);
                    totals.brakeTargets += Number(brake);
                    totals.throttleOnBrake += Number(brake && throttle);
                    totals.coastTargets += Number(coast);
                    totals.throttleOnCoast += Number(coast && throttle);
                    totals.fullThrottleTargets += Number(fullThrottle);
                    if (fullThrottle) totals.fullThrottlePredictionSum += predicted.pedal;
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
