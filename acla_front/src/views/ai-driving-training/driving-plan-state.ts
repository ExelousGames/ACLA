import type { DrivingModelConfig } from './driving-model-config';

/** Predicted telemetry at the action's time, in the adapter's local velocity frame. */
export interface DrivingPlanState {
    speedKmh: number;
    localVelocity: [number, number, number];
}

export const DRIVING_PLAN_STATE_OUTPUTS = 4;

export function drivingPlanStepOutputCount(config: DrivingModelConfig): number {
    return config.actions.outputs.length + DRIVING_PLAN_STATE_OUTPUTS;
}

export function drivingPlanOutputCount(config: DrivingModelConfig): number {
    return config.actions.planTimesSeconds.length * drivingPlanStepOutputCount(config) + 1;
}

export function encodeDrivingPlanState(config: DrivingModelConfig, { speedKmh, localVelocity }: DrivingPlanState): [number, number, number, number] {
    const { speedScale, velocityScale } = config.observation;
    return [speedKmh / speedScale, localVelocity[0] / velocityScale, localVelocity[1] / velocityScale, localVelocity[2] / velocityScale];
}

export function decodeDrivingPlanState(config: DrivingModelConfig, outputs: ArrayLike<number>, offset: number): DrivingPlanState {
    const { speedScale, velocityScale } = config.observation;
    return {
        speedKmh: Math.max(0, outputs[offset] * speedScale),
        localVelocity: [outputs[offset + 1] * velocityScale, outputs[offset + 2] * velocityScale, outputs[offset + 3] * velocityScale],
    };
}
