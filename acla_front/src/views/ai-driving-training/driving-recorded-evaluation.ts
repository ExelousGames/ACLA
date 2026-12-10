import type { DrivingPolicyInput } from './driving-memory';
import type { DrivingModelConfig } from './driving-model-config';
import { splitDrivingAction } from './driving-observation';
import type { DrivingPolicy, PlannedAction, PlannedActionTarget } from './driving-policy';

type MotionScales = Pick<DrivingModelConfig['observation'], 'speedScale' | 'velocityScale'>;
type LocalVelocityError = [number, number, number];

type ActionDiagnostics = {
    actionTargets: number;
    pedalError: number;
    pedalBias: number;
    steeringError: number;
    steeringBias: number;
    speedErrorKmh: number;
    localVelocityErrorMps: LocalVelocityError;
    gearTargets: number;
    gearMatches: number;
    matchedActions: number;
};

type ClipLabelPlanDiagnostics = {
    clipLabel: string | null;
    totalPlans: number;
    completePlans: number;
    matchingPlans: number;
    totals: ActionDiagnostics;
    byStep: (ActionDiagnostics & { timeSeconds: number })[];
};

export interface RecordedPlanDiagnostics {
    tolerance: number;
    byClipLabel: ClipLabelPlanDiagnostics[];
}

const UNLABELED_CLIP: readonly (string | null)[] = [null];

function emptyActionTotals(): ActionDiagnostics {
    return { actionTargets: 0, pedalError: 0, pedalBias: 0, steeringError: 0, steeringBias: 0,
        speedErrorKmh: 0, localVelocityErrorMps: [0, 0, 0],
        gearTargets: 0, gearMatches: 0, matchedActions: 0 };
}

function meanLocalVelocityError([x, y, z]: LocalVelocityError, samples: number): LocalVelocityError {
    return [x / samples, y / samples, z / samples];
}

function accumulateLocalVelocityError(totals: LocalVelocityError, [x, y, z]: LocalVelocityError) {
    totals[0] += x;
    totals[1] += y;
    totals[2] += z;
}

function summarizeActions(totals: ActionDiagnostics): ActionDiagnostics {
    const samples = totals.actionTargets || 1;
    return { ...totals, pedalError: totals.pedalError / samples, pedalBias: totals.pedalBias / samples,
        steeringError: totals.steeringError / samples, steeringBias: totals.steeringBias / samples,
        speedErrorKmh: totals.speedErrorKmh / samples, localVelocityErrorMps: meanLocalVelocityError(totals.localVelocityErrorMps, samples) };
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
    speedErrorKmh: number;
    /** Mean absolute errors in adapter-local X, Y and Z order. */
    localVelocityErrorMps: LocalVelocityError;
    gearAccuracy: number | null;
    /** Mean normalized error across forecast steps for controls, direction and each motion output. Lower is better. */
    score: number | null;
}

/** Scores completed plans against aligned recorded controls and motion without training or exploration. */
export class RecordedDrivingEvaluation {
    private samples = 0;
    private actionTargets = 0;
    private pedalError = 0;
    private steeringError = 0;
    private throttleError = 0;
    private brakeError = 0;
    private leftError = 0;
    private rightError = 0;
    private speedErrorKmh = 0;
    private localVelocityErrorMps: LocalVelocityError = [0, 0, 0];
    private gearWeight = 0;
    private gearErrors = 0;
    private byClipLabel = new Map<string | null, ClipLabelPlanDiagnostics>();

    constructor(private readonly policy: Pick<DrivingPolicy, 'predictRecordedPlanAsync'>, private readonly scales: MotionScales,
        private readonly tolerance?: number) {}

    get metrics(): RecordedValidationMetrics {
        const { samples, actionTargets, pedalError, steeringError, gearWeight, gearErrors } = this;
        const count = actionTargets || 1;
        const normalizedSpeedError = this.speedErrorKmh / this.scales.speedScale;
        const normalizedVelocityError = this.localVelocityErrorMps.reduce((sum, error) => sum + error, 0) / this.scales.velocityScale;
        return {
            samples, actionTargets,
            pedalError: pedalError / count,
            steeringError: steeringError / count,
            throttleError: this.throttleError / count,
            brakeError: this.brakeError / count,
            leftError: this.leftError / count,
            rightError: this.rightError / count,
            speedErrorKmh: this.speedErrorKmh / count,
            localVelocityErrorMps: meanLocalVelocityError(this.localVelocityErrorMps, count),
            gearAccuracy: gearWeight ? 1 - gearErrors / gearWeight : null,
            score: actionTargets ? ((pedalError + steeringError) / 2 + gearErrors + normalizedSpeedError + normalizedVelocityError)
                / (6 * actionTargets + gearWeight) : null,
        };
    }

    get diagnostics(): RecordedPlanDiagnostics | undefined {
        if (this.tolerance === undefined) return undefined;
        const byClipLabel = Array.from(this.byClipLabel.values())
            .sort((a, b) => Number(a.clipLabel === null) - Number(b.clipLabel === null)
                || (a.clipLabel ?? '').localeCompare(b.clipLabel ?? ''))
            .map(group => ({ ...group, totals: summarizeActions(group.totals),
                byStep: group.byStep.map(step => ({ timeSeconds: step.timeSeconds, ...summarizeActions(step) })) }));
        return { tolerance: this.tolerance, byClipLabel };
    }

    async consume(input: DrivingPolicyInput, targets: readonly PlannedActionTarget[], active = () => true,
        clipLabels?: readonly (string | null)[]): Promise<void> {
        if (!targets.length || !active()) return;
        const plan = await this.policy.predictRecordedPlanAsync(input);
        if (active()) this.scorePlan(plan, targets, clipLabels);
    }

    private diagnosticsFor(clipLabel: string | null, plan: readonly PlannedAction[]): ClipLabelPlanDiagnostics {
        let group = this.byClipLabel.get(clipLabel);
        if (!group) {
            group = { clipLabel, totalPlans: 0, completePlans: 0, matchingPlans: 0, totals: emptyActionTotals(),
                byStep: plan.map(({ timeSeconds }) => ({ timeSeconds, ...emptyActionTotals() })) };
            this.byClipLabel.set(clipLabel, group);
        }
        return group;
    }

    scorePlan(plan: readonly PlannedAction[], targets: readonly PlannedActionTarget[], clipLabels = UNLABELED_CLIP) {
        if (!targets.length) return;
        const { tolerance } = this;
        const groups = tolerance === undefined ? [] : clipLabels.map(label => this.diagnosticsFor(label, plan));
        const allSteps = tolerance !== undefined && targets.length === plan.length ? new Set<number>() : undefined;
        let planMatches = true;
        for (const { step, action, speedKmh, localVelocity, gearWeight = 1 } of targets) {
            const forecast = plan[step];
            const predicted = forecast.action;
            const pedalBias = predicted.pedal - action.pedal, steeringBias = predicted.steering - action.steering;
            const pedalError = Math.abs(pedalBias), steeringError = Math.abs(steeringBias);
            const speedError = Math.abs(forecast.speedKmh - speedKmh);
            const velocityError: LocalVelocityError = [
                Math.abs(forecast.localVelocity[0] - localVelocity[0]),
                Math.abs(forecast.localVelocity[1] - localVelocity[1]),
                Math.abs(forecast.localVelocity[2] - localVelocity[2]),
            ];
            const gearMatches = predicted.gear === action.gear;
            this.pedalError += pedalError;
            this.steeringError += steeringError;
            this.speedErrorKmh += speedError;
            accumulateLocalVelocityError(this.localVelocityErrorMps, velocityError);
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
                for (const group of groups) {
                    for (const totals of [group.totals, group.byStep[step]]) {
                        totals.actionTargets++;
                        totals.pedalError += pedalError;
                        totals.pedalBias += pedalBias;
                        totals.steeringError += steeringError;
                        totals.steeringBias += steeringBias;
                        totals.speedErrorKmh += speedError;
                        accumulateLocalVelocityError(totals.localVelocityErrorMps, velocityError);
                        totals.gearTargets += Number(knownGear);
                        totals.gearMatches += Number(knownGear && gearMatches);
                        totals.matchedActions += Number(matched);
                    }
                }
                if (knownGear) allSteps?.add(step);
                planMatches = planMatches && matched;
            }
        }
        for (const group of groups) {
            group.totalPlans++;
            if (allSteps?.size === plan.length) {
                group.completePlans++;
                if (planMatches) group.matchingPlans++;
            }
        }
        this.actionTargets += targets.length;
        this.samples++;
    }
}
