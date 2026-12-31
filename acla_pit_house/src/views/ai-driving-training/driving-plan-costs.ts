import { CONTROL_CHANGE_REFERENCE_MS, DrivingControlChanges, signedPedalValue } from './driving-control-changes';
import { DRIVING_MIN_GEAR, drivingFeatureSizes, isDrivingGear, recordedReplayIntervalMs, type DrivingModelConfig } from './driving-model-config';
import type { DrivingAction } from './driving-observation';
import { DRIVING_REWARD as r, steeringPedalRate } from './driving-reward-settings';

type PlanOrigin = Partial<DrivingAction>;
type ControlStep = { timeSeconds: number; action: DrivingAction; measuredGear?: number };

export interface DrivingPlanScore {
    costs: ReturnType<typeof drivingPlanCosts>;
    learned?: number;
    expectedReturn?: number;
}

/** Numeric gear and analog controls can be enabled independently in the observation. */
export function drivingPlanOrigin(config: DrivingModelConfig, features: readonly number[], measuredGear?: number): PlanOrigin {
    const sizes = drivingFeatureSizes(config);
    const origin: PlanOrigin = { gear: measuredGear };
    let offset = 0;
    for (const name of config.observation.features) {
        if (name === 'controls') {
            origin.pedal = signedPedalValue({ throttle: features[offset], brake: features[offset + 1] });
            origin.steering = features[offset + 2];
        } else if (name === 'gear' && measuredGear === undefined) {
            origin.gear = Math.round(features[offset] * config.observation.gearScale);
        }
        offset += sizes[name];
    }
    return origin;
}

export function highGearReverseCost(measuredGear: number | undefined, elapsedMs: number): number {
    return measuredGear !== undefined && isDrivingGear(measuredGear) && measuredGear > 1
        ? r.highGearReversePerSecond * elapsedMs / 1000 : 0;
}

/** The discount clock starts at the first interval. Use whole microseconds at window boundaries. */
export function planCostTiming(config: DrivingModelConfig, timeSeconds: number, previousSeconds?: number) {
    const { discount, discountIntervalSeconds } = config.learning;
    const elapsedMs = previousSeconds === undefined ? recordedReplayIntervalMs(config.runtime.controlIntervalMs)
        : Math.max(1, Math.round((timeSeconds - previousSeconds) * 1e6) / 1000);
    return { elapsedMs, factor: discount ** (timeSeconds / discountIntervalSeconds) };
}

/** Scale the existing movement cost by the average reversals per reference interval. */
export function steeringFrequencyMultiplier(reversalHz: number): number {
    return 1 + reversalHz * CONTROL_CHANGE_REFERENCE_MS / 1000;
}

/** Positive discounted deductions. Overlap applies even when both controls are held steady.
 * Keep this calculation aligned with the actor derivatives in driving-plan-cost-shaders. */
export function drivingPlanCosts(plan: readonly ControlStep[], config: DrivingModelConfig, origin?: PlanOrigin) {
    const movement = new DrivingControlChanges();
    const overlapRate = steeringPedalRate(config.aggression);
    let steeringChange = 0, pedalChange = 0, highGearReverse = 0, steeringPedal = 0;
    let lastTurn = 0, reversals = 0, duration = 0;
    let previous = origin;
    for (let i = 0; i < plan.length; i++) {
        const { action, timeSeconds, measuredGear } = plan[i];
        const { elapsedMs, factor } = planCostTiming(config, timeSeconds, plan[i - 1]?.timeSeconds);
        steeringPedal += factor * overlapRate * Math.abs(action.steering * action.pedal) * elapsedMs / 1000;
        // Live plans predict direction only. Hold the starting gear unless replay supplies an interval reading.
        if (action.gear === DRIVING_MIN_GEAR) {
            highGearReverse += factor * highGearReverseCost(measuredGear ?? origin?.gear, elapsedMs);
        }
        if (previous?.steering !== undefined && previous.pedal !== undefined) {
            const charge = movement.movement(previous.steering, action.steering, action.pedal - previous.pedal, elapsedMs);
            steeringChange += factor * r.steeringChangeWeight * charge.steering;
            pedalChange += factor * r.pedalChangeWeight * charge.pedal;
            // A pause contributes to elapsed time and preserves the last turn direction.
            const turn = Math.sign(action.steering - previous.steering);
            if (turn * lastTurn < 0) reversals++;
            if (turn) lastTurn = turn;
            duration += elapsedMs;
        }
        previous = action;
    }
    const reversalHz = duration ? reversals * 1000 / duration : 0;
    steeringChange *= steeringFrequencyMultiplier(reversalHz);
    return { steeringChange, pedalChange, highGearReverse, steeringPedal,
        total: steeringChange + pedalChange + highGearReverse + steeringPedal, reversals, reversalHz };
}

export function drivingPlanScore(plan: readonly ControlStep[], config: DrivingModelConfig, origin?: PlanOrigin,
    learned?: number): DrivingPlanScore {
    const costs = drivingPlanCosts(plan, config, origin);
    return learned === undefined ? { costs } : { costs, learned, expectedReturn: learned - costs.total };
}
