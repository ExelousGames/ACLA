import type { DrivingPolicy, PlannedActionTarget } from './driving-policy';

type ObservedAction = Omit<PlannedActionTarget, 'step'>;
type PendingPlan<Origin, Target = ObservedAction> = {
    origin: Origin; capturedAt: number; nextStep: number; targets: (Target & { step: number })[];
};
export const RECORDED_PLAN_TARGET_TOLERANCE_MS = 100;

/** Match each forecast slot to the first future recorded action within its timestamp tolerance. */
export class RecordedPlanAlignment<Origin, Target extends object = ObservedAction> {
    private pending: PendingPlan<Origin, Target>[] = [];

    record({ recordedForecastTimes }: Pick<DrivingPolicy, 'recordedForecastTimes'>, origin: Origin | undefined,
        target: Target, capturedAt: number) {
        for (const plan of this.pending) {
            if (capturedAt <= plan.capturedAt) continue;
            while (plan.nextStep < recordedForecastTimes.length) {
                const due = plan.capturedAt + recordedForecastTimes[plan.nextStep] * 1000;
                const delay = capturedAt - due;
                // Frame and slot timestamps reach the same time through different arithmetic.
                const roundoff = 4 * Number.EPSILON * Math.max(Math.abs(capturedAt), Math.abs(due));
                if (delay < -roundoff) break;
                if (delay <= RECORDED_PLAN_TARGET_TOLERANCE_MS + roundoff) {
                    plan.targets.push({ step: plan.nextStep, ...target });
                }
                plan.nextStep++;
            }
        }
        if (origin !== undefined) {
            this.pending.push({ origin, capturedAt, nextStep: 0, targets: [] });
        }
        return this.takeCompleted(recordedForecastTimes.length);
    }

    completeRange() { return this.takeCompleted(0); }

    private takeCompleted(slots: number) {
        const completed: PendingPlan<Origin, Target>[] = [];
        while (this.pending.length && this.pending[0].nextStep >= slots) {
            const plan = this.pending.shift()!;
            if (plan.targets.length) completed.push(plan);
        }
        return completed;
    }
}
