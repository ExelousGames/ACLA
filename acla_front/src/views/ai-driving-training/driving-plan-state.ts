import { drivingFeatureSizes, type DrivingModelConfig } from './driving-model-config';

/** Predicted telemetry at the action's time, in the adapter's local velocity frame. */
export interface DrivingPlanState {
    speedKmh: number;
    localVelocity: [number, number, number];
}

export const DRIVING_PLAN_STATE_OUTPUTS = 4;

type PlanMotion = readonly [number, number, number, number];
/** Training-set standard deviations for signed pedal, steering and the four normalized motion changes. */
export type RecordedPlanCalibration = readonly [number, number, number, number, number, number];
const MIN_RECORDED_DEVIATION = 2 ** -23;

export function validRecordedPlanCalibration(value: unknown): value is RecordedPlanCalibration {
    return Array.isArray(value) && value.length === 6 && Array.from(value).every((scale) =>
        typeof scale === 'number' && Number.isFinite(Math.fround(scale)) && Math.fround(scale) >= MIN_RECORDED_DEVIATION);
}

export function recordedPlanOrigin(config: DrivingModelConfig, features: readonly number[]): PlanMotion {
    const sizes = drivingFeatureSizes(config);
    let cursor = 0;
    let speed = 0;
    let velocity: readonly [number, number, number] = [0, 0, 0];
    for (const name of config.observation.features) {
        if (name === 'speed') speed = features[cursor];
        if (name === 'localVelocity') velocity = [features[cursor], features[cursor + 1], features[cursor + 2]];
        cursor += sizes[name];
    }
    return [speed, ...velocity];
}

type MeasuredStep = DrivingPlanState & { action: { pedal: number; steering: number } };

/** Derive output scales over measured steps in the training partition. */
export function calibrateRecordedPlan(config: DrivingModelConfig,
    examples: readonly { features: readonly number[]; plan: readonly MeasuredStep[] }[]): RecordedPlanCalibration {
    const mean = new Float64Array(6);
    const variance = new Float64Array(6);
    let count = 0;
    for (const { features, plan } of examples) {
        const origin = recordedPlanOrigin(config, features);
        for (const step of plan) {
            const state = encodeDrivingPlanState(config, step);
            const values = [step.action.pedal, step.action.steering, ...state.map((value, index) => value - origin[index])];
            count++;
            for (let index = 0; index < values.length; index++) {
                const value = values[index];
                const delta = value - mean[index];
                mean[index] += delta / count;
                variance[index] += delta * (value - mean[index]);
            }
        }
    }
    const scale = (index: number) => {
        const deviation = Math.fround(Math.sqrt(variance[index] / count));
        return Number.isFinite(deviation) && deviation >= MIN_RECORDED_DEVIATION ? deviation : 1;
    };
    return [scale(0), scale(1), scale(2), scale(3), scale(4), scale(5)];
}

export function drivingPlanStepOutputCount(config: DrivingModelConfig): number {
    return config.actions.outputs.length + DRIVING_PLAN_STATE_OUTPUTS;
}

export function drivingPlanOutputCount(config: DrivingModelConfig): number {
    return config.actions.planTimesSeconds.length * drivingPlanStepOutputCount(config) + 1;
}

export function drivingPlanControlCount(config: DrivingModelConfig): number {
    return config.actions.planTimesSeconds.length * config.actions.outputs.length;
}

export const DRIVING_QR_QUANTILES = 32;

/** The original whole-plan network stays at the start of each online and target row. */
export function drivingQrPlanCriticWeightCount(config: DrivingModelConfig): number {
    const hidden = config.network.hiddenUnits;
    return hidden * (hidden + drivingPlanControlCount(config) + 1) + DRIVING_QR_QUANTILES * (hidden + 1);
}

/** Limit the size of the independent MLPs repeated across up to 64 plan steps. */
export function drivingQrStepUnits(config: DrivingModelConfig): number {
    return Math.min(config.network.hiddenUnits, 16);
}

export function drivingQrCriticWeightCount(config: DrivingModelConfig): number {
    const steps = config.actions.planTimesSeconds.length;
    const units = drivingQrStepUnits(config);
    // Step k sees the encoded observation and the first k actions. Store only those columns.
    const prefixControls = config.actions.outputs.length * steps * (steps + 1) / 2;
    return drivingQrPlanCriticWeightCount(config) + units * prefixControls
        + steps * (units * (config.network.hiddenUnits + 1) + DRIVING_QR_QUANTILES * (units + 1));
}

/** Each CQL network shares a prefix projection across the plan and all step readouts. */
export function drivingCqlWeightCount(config: DrivingModelConfig): number {
    const hidden = config.network.hiddenUnits;
    return hidden * (hidden + drivingPlanControlCount(config) + 1) + (1 + config.actions.planTimesSeconds.length) * (hidden + 1);
}

export function drivingRecordedCriticWeightCount(config: DrivingModelConfig): number {
    const hidden = config.network.hiddenUnits;
    return hidden * (hidden + drivingPlanControlCount(config) + 1) + hidden + 1;
}

export function drivingMotionControlWeightRows(config: DrivingModelConfig): number {
    return config.actions.planTimesSeconds.length * DRIVING_PLAN_STATE_OUTPUTS;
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
