import { DRIVING_ANALOG_AXES, type DrivingModelConfig } from './driving-model-config';
import { drivingLearningRate } from './driving-update-shaders';
import { DRIVING_PLAN_STATE_OUTPUTS, drivingPlanOutputCount, drivingPlanStepOutputCount } from './driving-plan-state';

export const drivingPlanStateTargetStride = 1 + DRIVING_PLAN_STATE_OUTPUTS;

/** Learning targets enter from the CPU; predictions and output gradients stay on the GPU. */
export function drivingLearningShaders(config: DrivingModelConfig): Record<string, string> {
    const l = config.learning;
    // Apply the motion learning rate relative to the shared SAC optimizer rate.
    const rate = drivingLearningRate(config) || 1;
    const planStateGradient = `
const ACTIONS = ${config.actions.outputs.length}u;
const PLAN_STRIDE = ${drivingPlanStepOutputCount(config)}u;
const CRITIC = ${drivingPlanOutputCount(config) - 1}u;
const MOTION_RATE = ${(l.demonstrationRate / rate).toExponential()}f;
const MOTION_GRADIENT_LIMIT = ${l.demonstrationGradientLimit.toExponential()}f;
@group(0) @binding(0) var<storage, read> outputs: array<f32>;
@group(0) @binding(1) var<storage, read> targets: array<f32>;
@group(0) @binding(2) var<storage, read_write> gradients: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= CRITIC) { return; }
    let axis = id.x % PLAN_STRIDE;
    if (axis < ACTIONS) { return; }
    let base = id.x / PLAN_STRIDE * ${drivingPlanStateTargetStride}u;
    let weight = targets[base];
    if (weight == 0.0) { return; }
    let residual = targets[base + 1u + axis - ACTIONS] - outputs[id.x];
    gradients[id.x] += MOTION_RATE * clamp(residual, -MOTION_GRADIENT_LIMIT, MOTION_GRADIENT_LIMIT) * weight;
}`;
    const planMotion = `
const ACTIONS = ${config.actions.outputs.length}u;
const STEPS = ${config.actions.planTimesSeconds.length}u;
const STATES = ${DRIVING_PLAN_STATE_OUTPUTS}u;
const PLAN_STRIDE = ACTIONS + STATES;
const CONTROLS = STEPS * ACTIONS;
fn outputIndex(row: u32) -> u32 {
    return row / STATES * PLAN_STRIDE + ACTIONS + row % STATES;
}
`;
    return { planStateGradient,
        planForecastActions: planMotion + `
const AXES = ${DRIVING_ANALOG_AXES}u;
@group(0) @binding(0) var<storage, read> outputs: array<f32>;
@group(0) @binding(1) var<storage, read_write> actions: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= CONTROLS) { return; }
    let axis = id.x % ACTIONS;
    let slot = id.x / ACTIONS * PLAN_STRIDE;
    if (axis < AXES) {
        actions[id.x] = tanh(clamp(outputs[slot + axis], -10.0, 10.0));
    } else {
        // As in deterministic inference, the first logit wins a tie.
        let gear = select(AXES, AXES + 1u, outputs[slot + AXES + 1u] > outputs[slot + AXES]);
        actions[id.x] = select(0.0, 1.0, axis == gear);
    }
}`,
        planMotionForecast: planMotion + `
@group(0) @binding(0) var<storage, read> controls: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> outputs: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let row = id.x;
    if (row >= STEPS * STATES) { return; }
    var correction = 0.0;
    let prefix = (row / STATES + 1u) * ACTIONS;
    for (var col = 0u; col < prefix; col++) {
        correction += weights[row * CONTROLS + col] * controls[col];
    }
    outputs[outputIndex(row)] += correction;
}`,
    };
}
